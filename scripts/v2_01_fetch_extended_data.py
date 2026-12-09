"""Unified resumable CSI 500 long-horizon data fetcher for TS-CSNet V2.0 (TS-T02).

STRICT SEPARATION NOTICE (T02-02):
  Run this script ONLY when your network environment has unrestricted access to
  BaoStock & AKShare CSIndex (e.g., VPN disconnected). All research, modeling, and
  validation scripts run 100% offline against the saved Parquet outputs.

Data Directories:
  - Extended research dataset (2009-01-01 .. 2025-12-31):
      D:\\QuantProjects\\tscs-alpha\\data\\v2_extended\\
  - Isolated 2026 holdout dataset (2026-01-01 .. 2026-12-08):
      D:\\QuantProjects\\tscs-alpha\\data\\v2_holdout_2026\\

Local Reuse (read-only):
  - D:\\QuantProjects\\csi500-alpha\\data\\raw   (2014-06 .. 2025-12 raw/hfq/val & 2015+ members)
  - D:\\QuantProjects\\dfl-csi-alpha\\data\\incremental\\industry_map.parquet (Shenwan L1 PIT)
  - D:\\QuantProjects\\tscs-alpha\\data\\paper_market (2026-04 .. 2026-12-08 bars & H00905)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import shutil
import socket
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

LEGACY_RAW_DIR = Path(r"D:\QuantProjects\csi500-alpha\data\raw")
LEGACY_INDUSTRY_PATH = Path(r"D:\QuantProjects\dfl-csi-alpha\data\incremental\industry_map.parquet")
PAPER_MARKET_DIR = PROJECT_ROOT / "data" / "paper_market"

DEFAULT_EXT_DIR = PROJECT_ROOT / "data" / "v2_extended"
DEFAULT_HOLDOUT_DIR = PROJECT_ROOT / "data" / "v2_holdout_2026"

BS_RAW_FIELDS = (
    "date,code,open,high,low,close,preclose,volume,amount,"
    "adjustflag,turn,tradestatus,pctChg,peTTM,pbMRQ,psTTM,isST"
)
BS_HFQ_FIELDS = "date,code,open,high,low,close,volume,amount,adjustflag,turn"


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def normalize_a_share_code(raw_code: str) -> str:
    code = str(raw_code).strip().lower()
    if code.startswith(("sh.", "sz.", "bj.")):
        return code
    digits = "".join(ch for ch in code if ch.isdigit()).zfill(6)
    if digits.startswith(("6", "9", "5")):
        return f"sh.{digits}"
    if digits.startswith(("0", "2", "3")):
        return f"sz.{digits}"
    if digits.startswith(("4", "8")):
        return f"bj.{digits}"
    return digits


class _BoundedSocket(socket.socket):
    def recv(self, *args):
        data = super().recv(*args)
        if not data:
            raise ConnectionError("BaoStock closed its connection")
        return data


class BaoSession:
    """Managed BaoStock session with bounded timeout, guarded send_msg & auto reconnect."""

    def __init__(self, timeout: float = 45.0) -> None:
        self.timeout = timeout
        self._orig_socket = None
        self._orig_timeout: Optional[float] = None
        self._orig_send_msg = None
        self._sock_util = None
        self.api = None
        self.context = None
        self.connected = False

    def __enter__(self) -> "BaoSession":
        import baostock as bs
        import baostock.common.context as context
        import baostock.util.socketutil as sock_util

        self.api = bs
        self.context = context
        self._sock_util = sock_util
        self._orig_socket = socket.socket
        self._orig_timeout = socket.getdefaulttimeout()
        self._orig_send_msg = sock_util.send_msg
        socket.socket = _BoundedSocket
        socket.setdefaulttimeout(self.timeout)
        session = self
        orig_send = self._orig_send_msg

        def _guarded_send(msg: str):
            resp = orig_send(msg)
            if resp is None or (isinstance(resp, str) and resp.strip() == ""):
                session.close()
                raise ConnectionError("BaoStock send_msg returned empty; reconnecting")
            return resp

        sock_util.send_msg = _guarded_send
        return self

    def close(self) -> None:
        if self.context is not None:
            conn = getattr(self.context, "default_socket", None)
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
        self.connected = False

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if self.connected and self.api is not None:
                try:
                    self.api.logout()
                except Exception:
                    pass
            self.close()
        finally:
            if self._sock_util is not None and self._orig_send_msg is not None:
                self._sock_util.send_msg = self._orig_send_msg
            if self._orig_socket is not None:
                socket.socket = self._orig_socket
            socket.setdefaulttimeout(self._orig_timeout)

    def query(self, method: str, label: str, *args, empty: bool = False, **kwargs) -> pd.DataFrame:
        for attempt in range(4):
            try:
                if not self.connected:
                    res = self.api.login()
                    if res.error_code != "0":
                        raise ConnectionError(f"BaoStock login failed: {res.error_code} {res.error_msg}")
                    self.connected = True
                rs = getattr(self.api, method)(*args, **kwargs)
                if rs.error_code != "0":
                    raise ValueError(f"{label}: {rs.error_code} {rs.error_msg}")
                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())
                if rs.error_code != "0":
                    raise ValueError(f"{label}: {rs.error_code} {rs.error_msg}")
                if not empty and not rows:
                    raise ValueError(f"{label}: empty response")
                return pd.DataFrame(rows, columns=rs.fields)
            except (ValueError, OSError, ConnectionError) as err:
                self.close()
                if attempt == 3:
                    raise RuntimeError(f"{label}: {err}") from err
                time.sleep(min(6, attempt + 1))


def _fetch_csindex_hist_chunked(sym: str, start_iso: str, end_iso: str) -> pd.DataFrame:
    """Fetch 000905 or H00905 via AKShare CSIndex in 4-year chunks to avoid truncation."""
    import akshare as ak

    s_yr = int(start_iso[:4])
    e_yr = int(end_iso[:4])
    parts: List[pd.DataFrame] = []
    cur = s_yr
    while cur <= e_yr:
        nxt = min(cur + 3, e_yr)
        c_start = start_iso if cur == s_yr else f"{cur}-01-01"
        c_end = end_iso if nxt == e_yr else f"{nxt}-12-31"
        last_err: Optional[Exception] = None
        for attempt in range(1, 5):
            try:
                df = ak.index_hist_csindex(
                    symbol=sym,
                    start_date=c_start.replace("-", ""),
                    end_date=c_end.replace("-", ""),
                )
                if df is None or df.empty:
                    raise RuntimeError(f"index_hist_csindex({sym}, {c_start}..{c_end}) empty")
                part = pd.DataFrame({
                    "date": pd.to_datetime(df["日期"]),
                    "open": pd.to_numeric(df["开盘"], errors="coerce"),
                    "high": pd.to_numeric(df["最高"], errors="coerce"),
                    "low": pd.to_numeric(df["最低"], errors="coerce"),
                    "close": pd.to_numeric(df["收盘"], errors="coerce"),
                }).dropna(subset=["date", "close"])
                parts.append(part)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                time.sleep(2 * attempt)
        if last_err is not None:
            raise RuntimeError(f"Failed CSIndex fetch for {sym} ({c_start}..{c_end}): {last_err}")
        cur = nxt + 1
        time.sleep(0.3)

    if not parts:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close"])
    out = pd.concat(parts, ignore_index=True).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    return out


def step_index(
    out_dir: Path,
    start_iso: str,
    end_iso: str,
    force: bool = False,
) -> None:
    """Fetch authoritative BaoStock trading calendar, 000905, H00905, and weekly schedule."""
    cal_path = out_dir / "calendar.parquet"
    idx_path = out_dir / "000905.parquet"
    tr_path = out_dir / "H00905.parquet"
    sched_path = out_dir / "schedule.parquet"

    if not force and all(p.exists() for p in (cal_path, idx_path, tr_path, sched_path)):
        cal_chk = pd.read_parquet(cal_path)
        h_chk = pd.read_parquet(tr_path)
        if (
            str(pd.to_datetime(cal_chk["date"]).min())[:10] <= start_iso[:4] + "-01-10"
            and str(pd.to_datetime(cal_chk["date"]).max())[:10] >= end_iso[:7]
            and len(h_chk) >= len(cal_chk) - 5
        ):
            print(f"[index] Using complete cached calendar/000905/H00905/schedule in {out_dir}")
            return

    print(f"[index] Fetching BaoStock trading calendar {start_iso} .. {end_iso}...")
    with BaoSession(timeout=45.0) as sess:
        td_df = sess.query(
            "query_trade_dates",
            f"trade_dates {start_iso}..{end_iso}",
            start_date=start_iso,
            end_date=end_iso,
        )
        td_df = td_df[td_df["is_trading_day"].astype(str) == "1"].copy()
        cal_days = pd.Series(pd.to_datetime(td_df["calendar_date"]).sort_values().unique(), name="date")
        # Double-check zero weekends
        cal_days = cal_days[cal_days.dt.day_of_week < 5].reset_index(drop=True)
        cal_df = pd.DataFrame({"date": cal_days})

        print("[index] Fetching 000905 price index & H00905 total return index via AKShare CSIndex...")
        try:
            df_000905 = _fetch_csindex_hist_chunked("000905", start_iso, end_iso)
        except Exception as exc:
            print(f"[index] CSIndex 000905 failed ({exc}); falling back to BaoStock sh.000905 for price index...")
            bs_idx = sess.query(
                "query_history_k_data_plus",
                f"sh.000905 {start_iso}..{end_iso}",
                "sh.000905",
                "date,open,high,low,close",
                start_date=start_iso,
                end_date=end_iso,
                frequency="d",
                adjustflag="3",
            )
            df_000905 = pd.DataFrame({
                "date": pd.to_datetime(bs_idx["date"]),
                "open": pd.to_numeric(bs_idx["open"], errors="coerce"),
                "high": pd.to_numeric(bs_idx["high"], errors="coerce"),
                "low": pd.to_numeric(bs_idx["low"], errors="coerce"),
                "close": pd.to_numeric(bs_idx["close"], errors="coerce"),
            }).dropna(subset=["date", "close"])

    df_h00905 = _fetch_csindex_hist_chunked("H00905", start_iso, end_iso)

    cal_set = set(pd.to_datetime(cal_df["date"]))
    df_000905 = df_000905[df_000905["date"].isin(cal_set)].sort_values("date").reset_index(drop=True)
    df_h00905 = df_h00905[df_h00905["date"].isin(cal_set)].sort_values("date").reset_index(drop=True)

    sched = pd.DataFrame({"signal_date": cal_days, "execution_date": cal_days.shift(-1)})
    sched = sched.loc[
        sched["execution_date"].notna()
        & sched["signal_date"].dt.to_period("W-SUN").ne(sched["execution_date"].dt.to_period("W-SUN"))
    ].reset_index(drop=True)

    _atomic_parquet(cal_df, cal_path)
    _atomic_parquet(df_000905, idx_path)
    _atomic_parquet(df_h00905, tr_path)
    _atomic_parquet(sched, sched_path)
    print(
        f"[index] Saved calendar={len(cal_df)} days, schedule={len(sched)} weeks, "
        f"000905={len(df_000905)}, H00905={len(df_h00905)}"
    )


def step_members(
    out_dir: Path,
    legacy_raw_dir: Optional[Path] = LEGACY_RAW_DIR,
    min_member_date: str = "2009-01-01",
    force: bool = False,
) -> None:
    """Copy existing weekly PIT members and fetch missing earlier/later dates via BaoStock."""
    mem_dir = out_dir / "members"
    mem_dir.mkdir(parents=True, exist_ok=True)
    sched_df = pd.read_parquet(out_dir / "schedule.parquet", columns=["signal_date"])
    sig_days = [
        pd.Timestamp(d)
        for d in pd.to_datetime(sched_df["signal_date"]).sort_values().unique()
        if pd.Timestamp(d) >= pd.Timestamp(min_member_date)
    ]

    copied = 0
    if legacy_raw_dir is not None and (legacy_raw_dir / "members").exists():
        for d in sig_days:
            tag = d.strftime("%Y-%m-%d")
            dst = mem_dir / f"{tag}.parquet"
            src = legacy_raw_dir / "members" / f"{tag}.parquet"
            if (force or not dst.exists()) and src.exists():
                df_src = pd.read_parquet(src)
                if not df_src.empty:
                    _atomic_parquet(df_src, dst)
                    copied += 1

    meta_path = mem_dir / "metadata.json"
    known_empty: set[str] = set()
    if meta_path.exists() and not force:
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            known_empty = set(old_meta.get("empty_dates", []))
        except Exception:
            known_empty = set()

    pending = [
        d for d in sig_days
        if (force or not (mem_dir / f"{d.strftime('%Y-%m-%d')}.parquet").exists())
        and d.strftime("%Y-%m-%d") not in known_empty
    ]

    empty_dates = sorted(known_empty)
    if pending:
        print(f"[members] Copied {copied} snapshots; querying BaoStock for {len(pending)} dates...")
        with BaoSession(timeout=45.0) as sess:
            for idx, d in enumerate(pending, 1):
                tag = d.strftime("%Y-%m-%d")
                df = sess.query("query_zz500_stocks", f"zz500 {tag}", date=tag, empty=True)
                if df.empty or len(df) < 100:
                    empty_dates.append(tag)
                else:
                    df["snapshot_date"] = d
                    df["updateDate"] = pd.to_datetime(df["updateDate"], errors="coerce")
                    df["code"] = df["code"].astype(str).map(normalize_a_share_code)
                    _atomic_parquet(df, mem_dir / f"{tag}.parquet")
                if idx % 50 == 0 or idx == len(pending):
                    print(f"  [members] progress {idx}/{len(pending)} (latest={tag}, empty={len(empty_dates)})", flush=True)
                time.sleep(0.02)

    valid_files = sorted(f.stem for f in mem_dir.glob("20*.parquet"))
    meta = {
        "source": "baostock",
        "pit_members": True,
        "frequency": "weekly",
        "valid_snapshots": len(valid_files),
        "earliest_valid_member_date": valid_files[0] if valid_files else None,
        "latest_valid_member_date": valid_files[-1] if valid_files else None,
        "empty_dates": sorted(set(empty_dates)),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[members] Ready {meta['valid_snapshots']} snapshots "
        f"({meta['earliest_valid_member_date']} .. {meta['latest_valid_member_date']}), "
        f"empty_dates={len(meta['empty_dates'])}"
    )


def _standardize_bs_raw(df: pd.DataFrame, code: str, end_iso: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw_cols = [
        "date", "code", "open", "close", "high", "low", "preclose",
        "volume", "amount", "turn", "change_amt", "pct_chg", "tradestatus", "is_st",
    ]
    val_cols = ["date", "code", "pe_ttm", "pb_mrq", "ps_ttm", "float_mv"]
    if df is None or df.empty:
        return pd.DataFrame(columns=raw_cols), pd.DataFrame(columns=val_cols)

    work = df.copy()
    if "adjustflag" in work.columns:
        work = work.loc[work["adjustflag"].astype(str).str.strip().eq("3")].copy()
    work["_dt"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.loc[work["_dt"].notna() & work["_dt"].le(pd.Timestamp(end_iso))]
    work = work.sort_values("_dt").drop_duplicates("_dt").reset_index(drop=True)
    if work.empty:
        return pd.DataFrame(columns=raw_cols), pd.DataFrame(columns=val_cols)

    def num(col: str) -> pd.Series:
        if col not in work.columns:
            return pd.Series(np.nan, index=work.index, dtype="float64")
        return pd.to_numeric(work[col], errors="coerce")

    close_s = num("close")
    preclose_s = num("preclose")
    amount_s = num("amount")
    turn_s = num("turn")
    float_mv_s = pd.Series(
        np.where(turn_s.gt(0) & turn_s.le(100) & amount_s.gt(0), amount_s / (turn_s / 100.0), np.nan),
        index=work.index,
        dtype="float64",
    )
    raw_out = pd.DataFrame({
        "date": work["_dt"],
        "code": code,
        "open": num("open"),
        "close": close_s,
        "high": num("high"),
        "low": num("low"),
        "preclose": preclose_s,
        "volume": num("volume"),
        "amount": amount_s,
        "turn": turn_s,
        "change_amt": close_s - preclose_s,
        "pct_chg": num("pctChg"),
        "tradestatus": num("tradestatus"),
        "is_st": num("isST"),
    })[raw_cols]
    val_out = pd.DataFrame({
        "date": work["_dt"],
        "code": code,
        "pe_ttm": num("peTTM"),
        "pb_mrq": num("pbMRQ"),
        "ps_ttm": num("psTTM"),
        "float_mv": float_mv_s,
    })[val_cols]
    return raw_out, val_out


def _standardize_bs_hfq(df: pd.DataFrame, code: str, end_iso: str) -> pd.DataFrame:
    cols = ["date", "code", "open", "close", "high", "low", "volume", "amount", "turn", "change_amt", "pct_chg"]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    work = df.copy()
    if "adjustflag" in work.columns:
        work = work.loc[work["adjustflag"].astype(str).str.strip().eq("1")].copy()
    work["_dt"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.loc[work["_dt"].notna() & work["_dt"].le(pd.Timestamp(end_iso))]
    work = work.sort_values("_dt").drop_duplicates("_dt").reset_index(drop=True)
    if work.empty:
        return pd.DataFrame(columns=cols)

    def num(col: str) -> pd.Series:
        if col not in work.columns:
            return pd.Series(np.nan, index=work.index, dtype="float64")
        return pd.to_numeric(work[col], errors="coerce")

    return pd.DataFrame({
        "date": work["_dt"],
        "code": code,
        "open": num("open"),
        "close": num("close"),
        "high": num("high"),
        "low": num("low"),
        "volume": num("volume"),
        "amount": num("amount"),
        "turn": num("turn"),
        "change_amt": np.nan,
        "pct_chg": np.nan,
    })[cols]


def _reconcile_raw_hfq(
    raw_df: pd.DataFrame,
    val_df: pd.DataFrame,
    hfq_df: pd.DataFrame,
    code: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[str]]:
    """Date-align raw and hfq bars without dropping constituent stocks on minor row differences."""
    warning: Optional[str] = None
    n_raw, n_hfq = len(raw_df), len(hfq_df)
    if n_raw == 0:
        return raw_df, val_df, hfq_df, f"{code}: empty raw bars"

    if n_raw != n_hfq:
        warning = f"{code}: raw/hfq row count aligned ({n_raw} vs {n_hfq})"

    # Align hfq onto raw dates; retain raw rows even if rare days lack hfq (will map cleanly to NaN)
    raw_dates = raw_df[["date"]].drop_duplicates("date")
    hfq_aligned = raw_dates.merge(hfq_df.drop_duplicates("date"), on="date", how="left")
    hfq_aligned["code"] = code
    val_aligned = raw_dates.merge(val_df.drop_duplicates("date"), on="date", how="left")
    val_aligned["code"] = code
    return raw_df.reset_index(drop=True), val_aligned.reset_index(drop=True), hfq_aligned.reset_index(drop=True), warning


def _year_chunks(s_iso: str, e_iso: str, max_years: int = 4) -> List[Tuple[str, str]]:
    s_ts, e_ts = pd.Timestamp(s_iso), pd.Timestamp(e_iso)
    chunks: List[Tuple[str, str]] = []
    cur = s_ts.year
    while cur <= e_ts.year:
        nxt = min(cur + max_years - 1, e_ts.year)
        lo = max(s_ts, pd.Timestamp(cur, 1, 1))
        hi = min(e_ts, pd.Timestamp(nxt, 12, 31))
        if lo <= hi:
            chunks.append((lo.strftime("%Y-%m-%d"), hi.strftime("%Y-%m-%d")))
        cur = nxt + 1
    return chunks


def _collect_member_spans(
    out_dir: Path,
    global_start_iso: str,
    global_end_iso: str,
    warmup_days: int = 420,
    tail_days: int = 60,
) -> Dict[str, Tuple[str, str]]:
    mem_dir = out_dir / "members"
    files = sorted(mem_dir.glob("20*.parquet"))
    if not files:
        raise FileNotFoundError(f"No valid PIT member snapshots in {mem_dir}")

    g_start = pd.Timestamp(global_start_iso)
    g_end = pd.Timestamp(global_end_iso)
    min_snap: Dict[str, pd.Timestamp] = {}
    max_snap: Dict[str, pd.Timestamp] = {}

    for f in files:
        df = pd.read_parquet(f, columns=["code"])
        snap = pd.Timestamp(f.stem)
        for c in df["code"].astype(str).unique():
            if c not in min_snap or snap < min_snap[c]:
                min_snap[c] = snap
            if c not in max_snap or snap > max_snap[c]:
                max_snap[c] = snap

    spans: Dict[str, Tuple[str, str]] = {}
    for c in sorted(min_snap):
        lo = max(g_start, min_snap[c] - pd.Timedelta(days=warmup_days))
        hi = min(g_end, max_snap[c] + pd.Timedelta(days=tail_days))
        if lo > hi:
            lo = g_start
        spans[c] = (lo.strftime("%Y-%m-%d"), hi.strftime("%Y-%m-%d"))
    return spans


def _is_bar_complete(out_dir: Path, code: str, need_start: str, need_end: str) -> bool:
    rf = out_dir / "bars_raw" / f"{code}.parquet"
    hf = out_dir / "bars_hfq" / f"{code}.parquet"
    vf = out_dir / "valuations" / f"{code}.parquet"
    if not (rf.exists() and hf.exists() and vf.exists()):
        return False
    try:
        r = pd.read_parquet(rf, columns=["date"])
        h = pd.read_parquet(hf, columns=["date"])
        if r.empty or len(r) != len(h):
            return False
        r_min = pd.Timestamp(r["date"].min())
        r_max = pd.Timestamp(r["date"].max())
        # Allow IPO after need_start only up to reasonable margin? Better: require explicit check in worker
        # Note: if IPO happened after need_start, marker file or metadata would know; here check within 20d unless already fetched
        return (r_min <= pd.Timestamp(need_start) + pd.Timedelta(days=20)) and (r_max >= pd.Timestamp(need_end) - pd.Timedelta(days=20))
    except Exception:
        return False


def _query_code_range(
    sess: BaoSession,
    code: str,
    s_iso: str,
    e_iso: str,
    end_clip: str,
    sleep_sec: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw_parts, hfq_parts = [], []
    for cs, ce in _year_chunks(s_iso, e_iso, max_years=4):
        d_raw = sess.query(
            "query_history_k_data_plus",
            f"{code} raw {cs}..{ce}",
            code,
            BS_RAW_FIELDS,
            start_date=cs,
            end_date=ce,
            frequency="d",
            adjustflag="3",
            empty=True,
        )
        if not d_raw.empty:
            raw_parts.append(d_raw)
        d_hfq = sess.query(
            "query_history_k_data_plus",
            f"{code} hfq {cs}..{ce}",
            code,
            BS_HFQ_FIELDS,
            start_date=cs,
            end_date=ce,
            frequency="d",
            adjustflag="1",
            empty=True,
        )
        if not d_hfq.empty:
            hfq_parts.append(d_hfq)
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    raw_df, val_df = _standardize_bs_raw(
        pd.concat(raw_parts, ignore_index=True) if raw_parts else pd.DataFrame(),
        code,
        end_clip,
    )
    hfq_df = _standardize_bs_hfq(
        pd.concat(hfq_parts, ignore_index=True) if hfq_parts else pd.DataFrame(),
        code,
        end_clip,
    )
    return raw_df, val_df, hfq_df


def _bars_worker(args) -> Tuple[List[Dict[str, str]], List[str]]:
    tasks, out_dir_str, legacy_dir_str, end_clip, sleep_sec, force, worker_id = args
    out_dir = Path(out_dir_str)
    legacy_dir = Path(legacy_dir_str) if legacy_dir_str else None
    failed: List[Dict[str, str]] = []
    warnings: List[str] = []
    prefix = f"[bars:w{worker_id}]"

    with BaoSession(timeout=45.0) as sess:
        for idx, (code, need_start, need_end) in enumerate(tasks, 1):
            try:
                rf_out = out_dir / "bars_raw" / f"{code}.parquet"
                hf_out = out_dir / "bars_hfq" / f"{code}.parquet"
                vf_out = out_dir / "valuations" / f"{code}.parquet"

                if not force and rf_out.exists() and hf_out.exists() and vf_out.exists():
                    # If file already exists in out_dir, only extend earlier or later if missing
                    r_cur = pd.read_parquet(rf_out)
                    v_cur = pd.read_parquet(vf_out)
                    h_cur = pd.read_parquet(hf_out)
                    if not r_cur.empty:
                        cur_min = pd.Timestamp(r_cur["date"].min()).strftime("%Y-%m-%d")
                        cur_max = pd.Timestamp(r_cur["date"].max()).strftime("%Y-%m-%d")
                        need_early = need_start < "2014-06-01" and cur_min >= "2014-05-20"
                        need_late = pd.Timestamp(cur_max) < pd.Timestamp(need_end) - pd.Timedelta(days=15)
                        if not need_early and not need_late:
                            continue

                # Try reusing legacy raw cache (2014-06..2025-12) when splice overlap HFQ matches
                used_splice = False
                if (
                    not force
                    and legacy_dir is not None
                    and (legacy_dir / "bars_raw" / f"{code}.parquet").exists()
                    and (legacy_dir / "bars_hfq" / f"{code}.parquet").exists()
                    and (legacy_dir / "valuations" / f"{code}.parquet").exists()
                    and pd.Timestamp(need_end) <= pd.Timestamp("2025-12-31")
                ):
                    r_leg = pd.read_parquet(legacy_dir / "bars_raw" / f"{code}.parquet")
                    h_leg = pd.read_parquet(legacy_dir / "bars_hfq" / f"{code}.parquet")
                    v_leg = pd.read_parquet(legacy_dir / "valuations" / f"{code}.parquet")
                    if not r_leg.empty and len(r_leg) == len(h_leg):
                        leg_min = pd.Timestamp(r_leg["date"].min())
                        leg_max = pd.Timestamp(r_leg["date"].max())
                        if leg_max >= pd.Timestamp(need_end) - pd.Timedelta(days=15):
                            if leg_min <= pd.Timestamp(need_start) + pd.Timedelta(days=15):
                                r_fin, v_fin, h_fin, warn = _reconcile_raw_hfq(r_leg, v_leg, h_leg, code)
                                _atomic_parquet(r_fin, rf_out)
                                _atomic_parquet(v_fin, vf_out)
                                _atomic_parquet(h_fin, hf_out)
                                if warn:
                                    warnings.append(warn)
                                used_splice = True
                            else:
                                # Fetch earlier prefix [need_start .. leg_min + 15d] and verify HFQ overlap scale
                                ov_end = min(pd.Timestamp(end_clip), leg_min + pd.Timedelta(days=15)).strftime("%Y-%m-%d")
                                r_pre, v_pre, h_pre = _query_code_range(sess, code, need_start, ov_end, ov_end, sleep_sec)
                                ov_dates = set(pd.to_datetime(h_pre["date"])) & set(pd.to_datetime(h_leg["date"]))
                                hfq_scale_ok = True
                                if ov_dates:
                                    m_pre = h_pre.set_index(pd.to_datetime(h_pre["date"]))["close"].loc[sorted(ov_dates)]
                                    m_leg = h_leg.set_index(pd.to_datetime(h_leg["date"]))["close"].loc[sorted(ov_dates)]
                                    ratio = (m_pre / m_leg.replace(0, np.nan)).dropna()
                                    if ratio.empty or np.max(np.abs(ratio - 1.0)) > 1e-3:
                                        hfq_scale_ok = False
                                if hfq_scale_ok:
                                    r_cat = pd.concat([r_pre, r_leg], ignore_index=True).drop_duplicates("date").sort_values("date")
                                    v_cat = pd.concat([v_pre, v_leg], ignore_index=True).drop_duplicates("date").sort_values("date")
                                    h_cat = pd.concat([h_pre, h_leg], ignore_index=True).drop_duplicates("date").sort_values("date")
                                    r_fin, v_fin, h_fin, warn = _reconcile_raw_hfq(r_cat, v_cat, h_cat, code)
                                    _atomic_parquet(r_fin, rf_out)
                                    _atomic_parquet(v_fin, vf_out)
                                    _atomic_parquet(h_fin, hf_out)
                                    if warn:
                                        warnings.append(warn)
                                    used_splice = True

                if not used_splice:
                    r_full, v_full, h_full = _query_code_range(sess, code, need_start, need_end, end_clip, sleep_sec)
                    r_fin, v_fin, h_full_aligned, warn = _reconcile_raw_hfq(r_full, v_full, h_full, code)
                    _atomic_parquet(r_fin, rf_out)
                    _atomic_parquet(v_fin, vf_out)
                    _atomic_parquet(h_full_aligned, hf_out)
                    if warn:
                        warnings.append(warn)
            except Exception as exc:
                failed.append({"code": code, "error": str(exc)})

            if idx % 25 == 0 or idx == len(tasks):
                print(f"{prefix} progress {idx}/{len(tasks)} (failed={len(failed)}, warnings={len(warnings)})", flush=True)

    return failed, warnings


def step_bars(
    out_dir: Path,
    start_iso: str,
    end_iso: str,
    legacy_raw_dir: Optional[Path] = LEGACY_RAW_DIR,
    workers: int = 4,
    sleep_sec: float = 0.01,
    force: bool = False,
) -> None:
    spans = _collect_member_spans(out_dir, start_iso, end_iso)
    codes = sorted(spans)
    print(f"[bars] Unique historical CSI 500 constituents in {out_dir.name}: {len(codes)}")

    # Pre-filter offline-complete codes if already written in out_dir and not needing earlier history
    tasks: List[Tuple[str, str, str]] = []
    for c in codes:
        ns, ne = spans[c]
        rf = out_dir / "bars_raw" / f"{c}.parquet"
        hf = out_dir / "bars_hfq" / f"{c}.parquet"
        vf = out_dir / "valuations" / f"{c}.parquet"
        if not force and rf.exists() and hf.exists() and vf.exists():
            try:
                r_dates = pd.read_parquet(rf, columns=["date"])["date"]
                h_dates = pd.read_parquet(hf, columns=["date"])["date"]
                if len(r_dates) > 0 and len(r_dates) == len(h_dates):
                    r_min = pd.Timestamp(r_dates.min()).strftime("%Y-%m-%d")
                    r_max = pd.Timestamp(r_dates.max()).strftime("%Y-%m-%d")
                    early_ok = not (ns < "2014-06-01" and r_min >= "2014-05-20")
                    late_ok = pd.Timestamp(r_max) >= pd.Timestamp(ne) - pd.Timedelta(days=15)
                    if early_ok and late_ok:
                        continue
            except Exception:
                pass
        tasks.append((c, ns, ne))

    if not tasks:
        print(f"[bars] All {len(codes)} constituents already present in {out_dir}")
        return

    print(f"[bars] Processing {len(tasks)} constituent stocks (workers={workers})...")
    n_workers = max(1, min(workers, len(tasks)))
    shards = [tasks[i::n_workers] for i in range(n_workers)]
    all_failed: List[Dict[str, str]] = []
    all_warnings: List[str] = []

    if n_workers == 1:
        f, w = _bars_worker((shards[0], str(out_dir), str(legacy_dir) if (legacy_dir := legacy_raw_dir) else "", end_iso, sleep_sec, force, 0))
        all_failed.extend(f)
        all_warnings.extend(w)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [
                pool.submit(
                    _bars_worker,
                    (sh, str(out_dir), str(legacy_raw_dir) if legacy_raw_dir else "", end_iso, sleep_sec, force, i + 1),
                )
                for i, sh in enumerate(shards)
            ]
            for fut in futs:
                f, w = fut.result()
                all_failed.extend(f)
                all_warnings.extend(w)

    if all_warnings:
        (out_dir / "bars_audit_warnings.csv").write_text("warning\n" + "\n".join(all_warnings), encoding="utf-8-sig")
    if all_failed:
        pd.DataFrame(all_failed).to_csv(out_dir / "bars_errors.csv", index=False, encoding="utf-8-sig")
        print(f"[bars] Completed with {len(all_failed)} errors logged to {out_dir / 'bars_errors.csv'}")
    else:
        err_p = out_dir / "bars_errors.csv"
        if err_p.exists():
            err_p.unlink()
        print(f"[bars] Successfully completed all {len(codes)} codes (reconciled warnings={len(all_warnings)}).")


def step_reference(out_dir: Path, force: bool = False) -> None:
    """Save PIT Shenwan L1 industry map, latest CSIndex weight snapshot (flagged non-PIT), & dividend audit sample."""
    import akshare as ak

    ref_dir = out_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)

    ind_dst = ref_dir / "industry_map_pit.parquet"
    if (force or not ind_dst.exists()) and LEGACY_INDUSTRY_PATH.exists():
        shutil.copy2(LEGACY_INDUSTRY_PATH, ind_dst)
        print(f"[reference] Copied PIT Shenwan L1 industry map -> {ind_dst}")

    wt_dst = ref_dir / "csindex_latest_weights.parquet"
    if force or not wt_dst.exists():
        try:
            wdf = ak.index_stock_cons_weight_csindex(symbol="000905")
            if wdf is not None and not wdf.empty:
                wdf = wdf.copy()
                wdf["pit_historical"] = False
                _atomic_parquet(wdf, wt_dst)
                print(f"[reference] Saved latest non-PIT CSIndex weights ({len(wdf)} rows) -> {wt_dst}")
        except Exception as exc:
            print(f"[reference] Warning: could not fetch csindex latest weights: {exc}")

    div_dst = ref_dir / "sample_dividends.parquet"
    if force or not div_dst.exists():
        sample_codes = [
            "sh.600369", "sh.600038", "sh.600056", "sh.600153", "sh.600271",
            "sh.600518", "sh.600704", "sz.000009", "sz.000513", "sz.002025",
        ]
        rows = []
        with BaoSession(timeout=45.0) as sess:
            for c in sample_codes:
                for yr in range(2010, 2026):
                    try:
                        df = sess.query(
                            "query_dividend_data",
                            f"div {c} {yr}",
                            code=c,
                            year=str(yr),
                            yearType="operate",
                            empty=True,
                        )
                        if not df.empty:
                            rows.append(df)
                    except Exception:
                        continue
        if rows:
            _atomic_parquet(pd.concat(rows, ignore_index=True), div_dst)
            print(f"[reference] Saved {len(rows)} sample dividend slices -> {div_dst}")


def step_holdout2026(
    holdout_dir: Path,
    end_iso: str = "2026-12-08",
    workers: int = 4,
    force: bool = False,
) -> None:
    """Build isolated 2026 holdout directory (with 2025 warmup) without contaminating <=2025 research."""
    holdout_dir.mkdir(parents=True, exist_ok=True)
    # Use 2025-01-01 start for warmup + 2026 OOS
    step_index(holdout_dir, "2025-01-01", end_iso, force=force)
    step_members(holdout_dir, legacy_raw_dir=None, min_member_date="2026-01-01", force=force)
    # Reuse legacy 2025 bars via legacy_raw_dir where possible, then fetch 2026 bars
    step_bars(holdout_dir, "2025-01-01", end_iso, legacy_raw_dir=None, workers=workers, force=force)

    manifest = {
        "purpose": "Isolated 2026 Holdout & V1.0 Paper Trading Boundary Check",
        "date_range": f"2025-01-01 (warmup) .. {end_iso}",
        "holdout_start": "2026-01-01",
        "holdout_end": end_iso,
        "contamination_notice": (
            "Dates >= 2026-11-24 have been inspected/acted upon by V1.0 Paper Trading; "
            "2026-01-01 .. 2026-11-23 remains untouched by model training."
        ),
    }
    (holdout_dir / "holdout_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[holdout2026] Ready isolated 2026 holdout in {holdout_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TS-T02 Unified Long-Horizon Extended Data Fetcher")
    parser.add_argument("--steps", default="all", help="Comma-separated: index,members,bars,reference,holdout2026, or all")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_EXT_DIR)
    parser.add_argument("--holdout-dir", type=Path, default=DEFAULT_HOLDOUT_DIR)
    parser.add_argument("--start-date", default="2009-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--holdout-end", default="2026-12-08")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    steps = {"index", "members", "bars", "reference", "holdout2026"} if args.steps == "all" else {
        s.strip().lower() for s in args.steps.split(",") if s.strip()
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if "index" in steps:
        step_index(args.out_dir, args.start_date, args.end_date, force=args.force)
    if "members" in steps:
        step_members(args.out_dir, legacy_raw_dir=LEGACY_RAW_DIR, min_member_date=args.start_date, force=args.force)
    if "bars" in steps:
        step_bars(args.out_dir, args.start_date, args.end_date, legacy_raw_dir=LEGACY_RAW_DIR, workers=args.workers, force=args.force)
    if "reference" in steps:
        step_reference(args.out_dir, force=args.force)
    if "holdout2026" in steps:
        step_holdout2026(args.holdout_dir, end_iso=args.holdout_end, workers=args.workers, force=args.force)

    print(f"\n[DONE] Finished steps={sorted(steps)} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
