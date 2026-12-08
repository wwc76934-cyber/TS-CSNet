"""Step 9: Unified incremental market data fetcher for TS-T01A Paper Trading.

Run locally ONLY when external financial data access (BaoStock + AKShare CSIndex)
is available (e.g., VPN disconnected):
  D:\\QuantProjects\\regime-factor\\.venv\\Scripts\\python.exe -B D:\\QuantProjects\\tscs-alpha\\scripts\\09_fetch_paper_market_data.py

What it fetches into data/paper_market/:
  0. Bootstraps existing 2026-04-01..2026-11-24 data from data/live_202611/ to avoid redownloading.
  1. Primary benchmark: CSI 500 Total Return Index H00905 (AKShare index_hist_csindex).
  2. Calendar & aux index: CSI 500 Price Index 000905 (BaoStock sh.000905).
  3. PIT CSI 500 constituent snapshots for all biweekly signal dates >= 2026-11-24.
  4. Incremental raw+hfq+valuation daily bars for union of historical constituents + held stocks.
  5. Corporate actions / dividend & bonus data (query_dividend_data, yearType="operate") for 2026+.
  6. Industry classification & fetch_meta.json.

Supports automatic resume, atomic writes, socket reset on timeout, and --force.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import akshare as ak
import baostock as bs
import baostock.util.socketutil as sock_util
import numpy as np
import pandas as pd

from tscs_alpha.paper_trading import (
    ANCHOR_SIGNAL_DATE,
    LocalMarketStore,
    REBALANCE_PERIOD_TRADING_DAYS,
)
from tscs_alpha.paper_trading.market_data import compute_scheduled_signal_dates

PAPER_MARKET_DIR = PROJECT_ROOT / "data" / "paper_market"
LIVE_BOOTSTRAP_DIR = PROJECT_ROOT / "data" / "live_202611"
PAPER_ACCOUNT_DIR = PROJECT_ROOT / "outputs" / "paper_trading" / "v1"

FULL_HISTORY_START = "2026-04-01"


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


class HardenedBaoSession:
    """Hardened BaoStock session resetting sockets on timeout or empty responses."""

    def __init__(self, timeout_sec: float = 40.0) -> None:
        self.timeout_sec = timeout_sec
        self._orig_send = sock_util.send_msg
        self._logged_in = False

    def _safe_send(self, msg: str) -> str:
        sock = getattr(sock_util, "sock", None)
        if sock is not None:
            try:
                sock.settimeout(self.timeout_sec)
            except Exception:
                pass
        res = self._orig_send(msg)
        if not res:
            try:
                sock_util.close_socket()
            except Exception:
                pass
            raise ConnectionError("BaoStock returned empty response or timed out")
        return res

    def login(self) -> None:
        sock_util.send_msg = self._safe_send
        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"BaoStock login failed: {lg.error_msg}")
        self._logged_in = True

    def reconnect(self) -> None:
        try:
            bs.logout()
        except Exception:
            pass
        try:
            sock_util.close_socket()
        except Exception:
            pass
        time.sleep(1.5)
        self.login()

    def logout(self) -> None:
        try:
            bs.logout()
        except Exception:
            pass
        sock_util.send_msg = self._orig_send
        self._logged_in = False


def _rs_to_df(rs) -> pd.DataFrame:
    if rs.error_code != "0":
        raise RuntimeError(f"BaoStock query error {rs.error_code}: {rs.error_msg}")
    rows: List[List[str]] = []
    while rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields)


def _fetch_with_retry(sess: HardenedBaoSession, fn, retries: int = 4) -> pd.DataFrame:
    last_err = None
    for attempt in range(retries):
        try:
            return _rs_to_df(fn())
        except Exception as exc:
            last_err = exc
            print(f"  [WARN] BaoStock retry {attempt + 1}/{retries}: {exc}", flush=True)
            sess.reconnect()
    raise RuntimeError(f"BaoStock failed after {retries} retries: {last_err}")


def fetch_h00905_index(start_date: str, end_date: str, out_path: Path) -> pd.DataFrame:
    """Fetch CSI 500 Total Return Index H00905 from CSIndex via AKShare."""
    s_compact = start_date.replace("-", "")
    e_compact = end_date.replace("-", "")
    last_err = None
    for attempt in range(1, 5):
        try:
            df = ak.index_hist_csindex(symbol="H00905", start_date=s_compact, end_date=e_compact)
            if df is None or df.empty:
                raise RuntimeError("index_hist_csindex(H00905) returned empty")
            out = (
                pd.DataFrame({
                    "date": pd.to_datetime(df["日期"]).dt.strftime("%Y-%m-%d"),
                    "open": pd.to_numeric(df["开盘"], errors="coerce"),
                    "high": pd.to_numeric(df["最高"], errors="coerce"),
                    "low": pd.to_numeric(df["最低"], errors="coerce"),
                    "close": pd.to_numeric(df["收盘"], errors="coerce"),
                })
                .dropna(subset=["date", "close"])
                .drop_duplicates("date")
                .sort_values("date")
                .reset_index(drop=True)
            )
            _atomic_parquet(out, out_path)
            return out
        except Exception as exc:
            last_err = exc
            print(f"  [WARN] AKShare H00905 retry {attempt}/4: {exc}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to fetch H00905 total return index: {last_err}")


def fetch_stock_bars_range(sess: HardenedBaoSession, code: str, start_date: str, end_date: str) -> pd.DataFrame:
    raw_fields = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,peTTM,pbMRQ,psTTM,isST"
    hfq_fields = "date,code,open,high,low,close"

    df_raw = _fetch_with_retry(
        sess,
        lambda: bs.query_history_k_data_plus(
            code, raw_fields, start_date=start_date, end_date=end_date, frequency="d", adjustflag="3"
        ),
    )
    df_hfq = _fetch_with_retry(
        sess,
        lambda: bs.query_history_k_data_plus(
            code, hfq_fields, start_date=start_date, end_date=end_date, frequency="d", adjustflag="1"
        ),
    )
    if df_raw.empty or df_hfq.empty:
        return pd.DataFrame()

    df_hfq = df_hfq.rename(columns={"open": "hfq_open", "high": "hfq_high", "low": "hfq_low", "close": "hfq_close"})
    df = df_raw.merge(df_hfq[["date", "hfq_open", "hfq_high", "hfq_low", "hfq_close"]], on="date", how="left")
    num_cols = [
        "open", "high", "low", "close", "preclose", "volume", "amount", "turn",
        "tradestatus", "pctChg", "peTTM", "pbMRQ", "psTTM", "isST",
        "hfq_open", "hfq_high", "hfq_low", "hfq_close",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    with np.errstate(divide="ignore", invalid="ignore"):
        fmv_amt = np.where((df["turn"] > 1e-6) & (df["amount"] > 0), df["amount"] / (df["turn"] / 100.0), np.nan)
        fmv_vol = np.where((df["turn"] > 1e-6) & (df["volume"] > 0) & (df["close"] > 0), df["close"] * df["volume"] / (df["turn"] / 100.0), np.nan)
    df["float_mv"] = np.where(np.isfinite(fmv_amt), fmv_amt, fmv_vol)
    return df.sort_values("date").reset_index(drop=True)


def fetch_stock_dividends(sess: HardenedBaoSession, code: str, years: List[int]) -> pd.DataFrame:
    dfs = []
    for y in years:
        d = _fetch_with_retry(
            sess,
            lambda yr=str(y): bs.query_dividend_data(code=code, year=yr, yearType="operate"),
        )
        if not d.empty:
            dfs.append(d)
    if not dfs:
        return pd.DataFrame(
            columns=["code", "dividOperateDate", "dividCashPsBeforeTax", "dividStocksPs", "dividReserveToStockPs"]
        )
    out = pd.concat(dfs, ignore_index=True)
    for col in ("dividCashPsBeforeTax", "dividStocksPs", "dividReserveToStockPs"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out.drop_duplicates().reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Incremental market data fetcher for TS-T01A Paper Trading.")
    parser.add_argument("--end-date", type=str, default=dt.date.today().strftime("%Y-%m-%d"))
    parser.add_argument("--force", action="store_true", help="Force full re-download ignoring incremental cache.")
    parser.add_argument("--force-dividends", action="store_true", help="Force refresh dividend cache.")
    args = parser.parse_args()

    end_date = args.end_date
    t0 = time.time()

    store = LocalMarketStore(PAPER_MARKET_DIR, live_bootstrap_dir=LIVE_BOOTSTRAP_DIR)
    copied = store.bootstrap_from_live_snapshot(overwrite=False)
    print(f"[0/6] Bootstrapped {copied} cached files from live_202611 -> {PAPER_MARKET_DIR}")

    print(f"[1/6] Fetching CSI 500 Total Return Index H00905 ({FULL_HISTORY_START}..{end_date})...")
    h_df = fetch_h00905_index(FULL_HISTORY_START, end_date, PAPER_MARKET_DIR / "index_H00905.parquet")
    print(f"  OK: H00905 rows={len(h_df)}, range={h_df['date'].min()} .. {h_df['date'].max()}")

    sess = HardenedBaoSession(timeout_sec=40.0)
    sess.login()
    try:
        print(f"[2/6] Fetching CSI 500 Price Index sh.000905 ({FULL_HISTORY_START}..{end_date})...")
        idx_df = _fetch_with_retry(
            sess,
            lambda: bs.query_history_k_data_plus(
                "sh.000905",
                "date,open,high,low,close,volume,amount,pctChg",
                start_date=FULL_HISTORY_START,
                end_date=end_date,
                frequency="d",
                adjustflag="3",
            ),
        )
        for c in ("open", "high", "low", "close", "volume", "amount", "pctChg"):
            idx_df[c] = pd.to_numeric(idx_df[c], errors="coerce")
        idx_df = idx_df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        _atomic_parquet(idx_df, PAPER_MARKET_DIR / "index_000905.parquet")
        latest_date = str(idx_df["date"].max())
        cal_dates = idx_df["date"].astype(str).tolist()
        print(f"  OK: 000905 rows={len(idx_df)}, latest trading date={latest_date}")

        print("[3/6] Fetching industry classification & PIT CSI 500 member snapshots...")
        ind_df = _fetch_with_retry(sess, lambda: bs.query_stock_industry())
        _atomic_parquet(ind_df, PAPER_MARKET_DIR / "industry.parquet")

        sig_dates = compute_scheduled_signal_dates(
            cal_dates=cal_dates,
            anchor_signal_date=ANCHOR_SIGNAL_DATE,
            period_days=REBALANCE_PERIOD_TRADING_DAYS,
            end_date=latest_date,
        )
        union_codes: Set[str] = set()
        for sd in sig_dates:
            mp = PAPER_MARKET_DIR / "members" / f"{sd}.parquet"
            if not mp.exists() or args.force:
                mem_df = _fetch_with_retry(sess, lambda s=sd: bs.query_zz500_stocks(date=s))
                if mem_df.empty:
                    raise RuntimeError(f"Empty PIT CSI 500 members returned for {sd}")
                _atomic_parquet(mem_df, mp)
                print(f"  Fetched members[{sd}]: {len(mem_df)} stocks (updateDate={mem_df['updateDate'].iloc[0]})")
            else:
                mem_df = pd.read_parquet(mp)
                print(f"  Cached members[{sd}]: {len(mem_df)} stocks")
            union_codes.update(mem_df["code"].astype(str).tolist())

        # Always include any held stocks or frozen 2026-11-24 planned stocks
        for extra_csv, col in [
            (PAPER_ACCOUNT_DIR / "positions.csv", "code"),
            (PAPER_ACCOUNT_DIR / "frozen_plan_20261124" / "frozen_plan_full.csv", "Code"),
        ]:
            if extra_csv.exists():
                edf = pd.read_csv(extra_csv, dtype={col: str})
                if not edf.empty and col in edf.columns:
                    union_codes.update(edf[col].dropna().astype(str).tolist())

        codes = sorted(union_codes)
        print(f"[4/6] Incrementally updating daily bars for {len(codes)} union stocks up to {latest_date}...")
        ok_bars, skip_bars = 0, 0
        err_bars: List[str] = []
        bars_dir = PAPER_MARKET_DIR / "bars"
        bars_dir.mkdir(parents=True, exist_ok=True)

        for i, code in enumerate(codes, start=1):
            bp = bars_dir / f"{code}.parquet"
            try:
                existing = pd.read_parquet(bp) if (bp.exists() and not args.force) else pd.DataFrame()
                if not existing.empty:
                    existing["date"] = existing["date"].astype(str)
                    cur_min = str(existing["date"].min())
                    cur_max = str(existing["date"].max())
                    if cur_min <= "2026-06-01" and cur_max >= latest_date:
                        skip_bars += 1
                        ok_bars += 1
                        continue
                    inc_start = (dt.date.fromisoformat(cur_max) - dt.timedelta(days=5)).isoformat() if cur_min <= "2026-06-01" else FULL_HISTORY_START
                else:
                    inc_start = FULL_HISTORY_START

                new_df = fetch_stock_bars_range(sess, code, inc_start, end_date)
                if existing.empty:
                    merged = new_df
                elif new_df.empty:
                    merged = existing
                else:
                    merged = (
                        pd.concat([existing, new_df], ignore_index=True)
                        .drop_duplicates("date", keep="last")
                        .sort_values("date")
                        .reset_index(drop=True)
                    )
                if not merged.empty:
                    _atomic_parquet(merged, bp)
                    ok_bars += 1
                else:
                    err_bars.append(code)
            except Exception as exc:
                print(f"  [ERR] bars {code}: {exc}", flush=True)
                err_bars.append(code)

            if i % 50 == 0 or i == len(codes):
                print(
                    f"  Bars {i}/{len(codes)} | ok={ok_bars} (cached={skip_bars}) | err={len(err_bars)} | {time.time() - t0:.1f}s",
                    flush=True,
                )

        print(f"[5/6] Fetching 2026+ corporate action / dividend records for {len(codes)} stocks...")
        div_dir = PAPER_MARKET_DIR / "dividends"
        div_dir.mkdir(parents=True, exist_ok=True)
        years = list(range(2026, max(2026, dt.date.fromisoformat(latest_date).year) + 1))
        ok_divs, skip_divs = 0, 0
        err_divs: List[str] = []

        for i, code in enumerate(codes, start=1):
            dp = div_dir / f"{code}.parquet"
            # Skip if already fetched after latest_date or within past 3 days unless forced
            if dp.exists() and not args.force and not args.force_dividends:
                mtime_date = dt.datetime.fromtimestamp(dp.stat().st_mtime).strftime("%Y-%m-%d")
                if mtime_date >= latest_date:
                    skip_divs += 1
                    ok_divs += 1
                    continue
            try:
                ddf = fetch_stock_dividends(sess, code, years)
                _atomic_parquet(ddf, dp)
                ok_divs += 1
            except Exception as exc:
                print(f"  [ERR] div {code}: {exc}", flush=True)
                err_divs.append(code)

            if i % 100 == 0 or i == len(codes):
                print(
                    f"  Divs {i}/{len(codes)} | ok={ok_divs} (cached={skip_divs}) | err={len(err_divs)} | {time.time() - t0:.1f}s",
                    flush=True,
                )

        meta = {
            "fetched_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "full_history_start": FULL_HISTORY_START,
            "requested_end_date": end_date,
            "latest_000905_date": latest_date,
            "latest_h00905_date": str(h_df["date"].max()) if not h_df.empty else None,
            "signal_dates_fetched": sig_dates,
            "union_stock_count": len(codes),
            "bars_ok": ok_bars,
            "bars_errors": err_bars,
            "divs_ok": ok_divs,
            "divs_errors": err_divs,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        (PAPER_MARKET_DIR / "fetch_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[6/6] Paper market fetch complete in {time.time() - t0:.1f}s -> {PAPER_MARKET_DIR}")
        print(json.dumps(meta, indent=2, ensure_ascii=False))
    finally:
        sess.logout()


if __name__ == "__main__":
    main()
