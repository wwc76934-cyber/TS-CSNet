"""Offline-only local market data store and integrity validator for Paper Trading."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .schemas import ANCHOR_SIGNAL_DATE, REBALANCE_PERIOD_TRADING_DAYS


class MarketDataMissingError(RuntimeError):
    """Raised when required local market data is missing or incomplete."""


@dataclass
class ValidationReport:
    ok_for_replay: bool
    ok_for_forward: bool
    latest_000905_date: Optional[str]
    latest_h00905_date: Optional[str]
    calendar_days_after_anchor: int
    h00905_covers_anchor_to_latest: bool
    missing_h00905_dates: List[str] = field(default_factory=list)
    rebalance_signal_dates: List[str] = field(default_factory=list)
    missing_member_snapshots: List[str] = field(default_factory=list)
    missing_bar_codes: List[str] = field(default_factory=list)
    stale_bar_codes: Dict[str, str] = field(default_factory=dict)
    missing_dividend_codes: List[str] = field(default_factory=list)
    needs_incremental_fetch: bool = False
    summary_messages: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _norm_dates_df(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")
    return out.drop_duplicates(subset=[col]).sort_values(col).reset_index(drop=True)


class LocalMarketStore:
    """Offline reader for data/paper_market/ (with read-only fallback to live_202611 up to anchor)."""

    def __init__(
        self,
        data_dir: Path,
        live_bootstrap_dir: Optional[Path] = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.bars_dir = self.data_dir / "bars"
        self.members_dir = self.data_dir / "members"
        self.dividends_dir = self.data_dir / "dividends"
        self.live_bootstrap_dir = Path(live_bootstrap_dir) if live_bootstrap_dir else None

        self._bar_cache: Dict[str, pd.DataFrame] = {}
        self._div_cache: Dict[str, pd.DataFrame] = {}

    def bootstrap_from_live_snapshot(self, overwrite: bool = False) -> int:
        """Copy existing 2026-04-01..2026-11-24 snapshot into data/paper_market/ to avoid redownloading."""
        if not self.live_bootstrap_dir or not self.live_bootstrap_dir.exists():
            return 0
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.bars_dir.mkdir(parents=True, exist_ok=True)
        self.members_dir.mkdir(parents=True, exist_ok=True)
        self.dividends_dir.mkdir(parents=True, exist_ok=True)

        copied = 0
        src_idx = self.live_bootstrap_dir / "index_000905.parquet"
        dst_idx = self.data_dir / "index_000905.parquet"
        if src_idx.exists() and (overwrite or not dst_idx.exists()):
            shutil.copy2(src_idx, dst_idx)
            copied += 1

        src_ind = self.live_bootstrap_dir / "industry.parquet"
        dst_ind = self.data_dir / "industry.parquet"
        if src_ind.exists() and (overwrite or not dst_ind.exists()):
            shutil.copy2(src_ind, dst_ind)
            copied += 1

        src_mem = self.live_bootstrap_dir / "members.parquet"
        dst_mem = self.members_dir / f"{ANCHOR_SIGNAL_DATE}.parquet"
        if src_mem.exists() and (overwrite or not dst_mem.exists()):
            shutil.copy2(src_mem, dst_mem)
            copied += 1

        src_bars = self.live_bootstrap_dir / "bars"
        if src_bars.exists():
            for p in src_bars.glob("*.parquet"):
                dst = self.bars_dir / p.name
                if overwrite or not dst.exists():
                    shutil.copy2(p, dst)
                    copied += 1
        return copied

    def _idx_000905_path(self) -> Optional[Path]:
        p = self.data_dir / "index_000905.parquet"
        if p.exists():
            return p
        if self.live_bootstrap_dir:
            lp = self.live_bootstrap_dir / "index_000905.parquet"
            if lp.exists():
                return lp
        return None

    def load_index_000905(self) -> pd.DataFrame:
        p = self._idx_000905_path()
        if p is None:
            raise MarketDataMissingError(f"Missing index_000905.parquet under {self.data_dir}")
        df = pd.read_parquet(p)
        df = _norm_dates_df(df)
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
        return df

    def has_h00905(self) -> bool:
        return (self.data_dir / "index_H00905.parquet").exists()

    def load_index_h00905(self) -> pd.DataFrame:
        p = self.data_dir / "index_H00905.parquet"
        if not p.exists():
            return pd.DataFrame(columns=["date", "open", "high", "low", "close"])
        df = pd.read_parquet(p)
        df = _norm_dates_df(df)
        for col in ("open", "high", "low", "close"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def get_trading_calendar(self) -> List[str]:
        idx = self.load_index_000905()
        return idx["date"].astype(str).tolist()

    def get_h00905_close_map(self) -> Dict[str, float]:
        df = self.load_index_h00905()
        if df.empty:
            return {}
        return {
            str(d): float(c)
            for d, c in zip(df["date"], df["close"])
            if pd.notna(c) and float(c) > 0
        }

    def get_000905_close_map(self) -> Dict[str, float]:
        df = self.load_index_000905()
        return {
            str(d): float(c)
            for d, c in zip(df["date"], df["close"])
            if pd.notna(c) and float(c) > 0
        }

    def member_snapshot_path(self, signal_date: str) -> Optional[Path]:
        p = self.members_dir / f"{signal_date}.parquet"
        if p.exists():
            return p
        if signal_date == ANCHOR_SIGNAL_DATE and self.live_bootstrap_dir:
            lp = self.live_bootstrap_dir / "members.parquet"
            if lp.exists():
                return lp
        return None

    def has_members_snapshot(self, signal_date: str) -> bool:
        return self.member_snapshot_path(signal_date) is not None

    def load_members(self, signal_date: str) -> pd.DataFrame:
        p = self.member_snapshot_path(signal_date)
        if p is None:
            raise MarketDataMissingError(f"Missing PIT CSI 500 members snapshot for {signal_date}")
        df = pd.read_parquet(p)
        df["code"] = df["code"].astype(str)
        return df.drop_duplicates("code").sort_values("code").reset_index(drop=True)

    def load_industry_map(self, shared_industry_path: Optional[Path] = None) -> Dict[str, str]:
        imap: Dict[str, str] = {}
        if shared_industry_path and shared_industry_path.exists():
            sdf = pd.read_parquet(shared_industry_path).sort_values("start_date")
            for code, ind in zip(sdf["code"], sdf["industry"]):
                clean = str(ind).split("_")[-1] if "_" in str(ind) else str(ind)
                imap[str(code)] = clean
        for p in [
            self.data_dir / "industry.parquet",
            self.live_bootstrap_dir / "industry.parquet" if self.live_bootstrap_dir else None,
        ]:
            if p is not None and p.exists():
                ldf = pd.read_parquet(p)
                for code, ind in zip(ldf["code"], ldf["industry"]):
                    c = str(code)
                    if c not in imap and pd.notna(ind) and str(ind).strip():
                        imap[c] = str(ind).strip()
        return imap

    def _bar_path(self, code: str) -> Optional[Path]:
        p = self.bars_dir / f"{code}.parquet"
        if p.exists():
            return p
        if self.live_bootstrap_dir:
            lp = self.live_bootstrap_dir / "bars" / f"{code}.parquet"
            if lp.exists():
                return lp
        return None

    def has_bar(self, code: str) -> bool:
        return self._bar_path(code) is not None

    def load_stock_bars(self, code: str, max_date: Optional[str] = None) -> pd.DataFrame:
        if code not in self._bar_cache:
            p = self._bar_path(code)
            if p is None:
                raise MarketDataMissingError(f"Missing stock bars parquet for {code}")
            df = pd.read_parquet(p)
            df = _norm_dates_df(df)
            num_cols = [
                "open", "high", "low", "close", "preclose", "volume", "amount", "turn",
                "tradestatus", "pctChg", "peTTM", "pbMRQ", "psTTM", "isST",
                "hfq_open", "hfq_high", "hfq_low", "hfq_close", "float_mv",
            ]
            for c in num_cols:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            self._bar_cache[code] = df

        df = self._bar_cache[code]
        if max_date is not None:
            return df[df["date"] <= max_date].reset_index(drop=True)
        return df

    def get_stock_day_row(self, code: str, trade_date: str) -> Optional[Dict[str, float]]:
        if not self.has_bar(code):
            return None
        df = self.load_stock_bars(code)
        sub = df[df["date"] == trade_date]
        if sub.empty:
            return None
        r = sub.iloc[0]
        return {
            "open": float(r["open"]) if pd.notna(r.get("open")) else float("nan"),
            "high": float(r["high"]) if pd.notna(r.get("high")) else float("nan"),
            "low": float(r["low"]) if pd.notna(r.get("low")) else float("nan"),
            "close": float(r["close"]) if pd.notna(r.get("close")) else float("nan"),
            "preclose": float(r["preclose"]) if pd.notna(r.get("preclose")) else float("nan"),
            "volume": float(r["volume"]) if pd.notna(r.get("volume")) else 0.0,
            "tradestatus": float(r["tradestatus"]) if pd.notna(r.get("tradestatus")) else 0.0,
            "isST": float(r["isST"]) if pd.notna(r.get("isST")) else 0.0,
        }

    def load_stock_dividends(self, code: str) -> pd.DataFrame:
        if code not in self._div_cache:
            p = self.dividends_dir / f"{code}.parquet"
            if not p.exists():
                self._div_cache[code] = pd.DataFrame(
                    columns=["code", "dividOperateDate", "dividCashPsBeforeTax", "dividStocksPs", "dividReserveToStockPs"]
                )
            else:
                df = pd.read_parquet(p)
                if not df.empty and "dividOperateDate" in df.columns:
                    df = df.copy()
                    df["dividOperateDate"] = df["dividOperateDate"].astype(str).str.slice(0, 10)
                    for col in ("dividCashPsBeforeTax", "dividStocksPs", "dividReserveToStockPs"):
                        if col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
                        else:
                            df[col] = 0.0
                self._div_cache[code] = df
        return self._div_cache[code]

    def get_corporate_actions_on_date(self, code: str, trade_date: str) -> Tuple[float, float]:
        """Return (cash_div_per_share_before_tax, bonus_plus_transfer_ratio_per_share) on ex-date."""
        df = self.load_stock_dividends(code)
        if df.empty or "dividOperateDate" not in df.columns:
            return 0.0, 0.0
        sub = df[df["dividOperateDate"] == trade_date]
        if sub.empty:
            return 0.0, 0.0
        cash_ps = float(sub["dividCashPsBeforeTax"].sum())
        stock_ratio = float((sub["dividStocksPs"] + sub["dividReserveToStockPs"]).sum())
        return max(0.0, cash_ps), max(0.0, stock_ratio)


def compute_scheduled_signal_dates(
    cal_dates: List[str],
    anchor_signal_date: str = ANCHOR_SIGNAL_DATE,
    period_days: int = REBALANCE_PERIOD_TRADING_DAYS,
    end_date: Optional[str] = None,
) -> List[str]:
    if anchor_signal_date not in cal_dates:
        return []
    anchor_idx = cal_dates.index(anchor_signal_date)
    limit_date = end_date or cal_dates[-1]
    out: List[str] = []
    for idx in range(anchor_idx, len(cal_dates), period_days):
        d = cal_dates[idx]
        if d <= limit_date:
            out.append(d)
    return out


def validate_market_data(
    store: LocalMarketStore,
    required_codes: Optional[Iterable[str]] = None,
    anchor_date: str = ANCHOR_SIGNAL_DATE,
    as_of_date: Optional[str] = None,
) -> ValidationReport:
    """Offline audit of local market data completeness for replay & forward paper trading."""
    msgs: List[str] = []
    try:
        idx_df = store.load_index_000905()
    except MarketDataMissingError as exc:
        return ValidationReport(
            ok_for_replay=False,
            ok_for_forward=False,
            latest_000905_date=None,
            latest_h00905_date=None,
            calendar_days_after_anchor=0,
            h00905_covers_anchor_to_latest=False,
            needs_incremental_fetch=True,
            summary_messages=[str(exc)],
        )

    cal_dates = idx_df["date"].astype(str).tolist()
    latest_000905 = cal_dates[-1] if cal_dates else None
    target_end = min(as_of_date, latest_000905) if (as_of_date and latest_000905) else latest_000905
    after_anchor = [d for d in cal_dates if d > anchor_date and (target_end is None or d <= target_end)]

    if not after_anchor:
        msgs.append(f"行情日历截至 {latest_000905}，尚无 {anchor_date} 之后的新增交易日数据，需要运行增量数据采集。")

    h_map = store.get_h00905_close_map()
    latest_h00905 = max(h_map.keys()) if h_map else None
    needed_bench_days = [d for d in cal_dates if anchor_date <= d <= (target_end or anchor_date)]
    missing_h = [d for d in needed_bench_days if d not in h_map]
    h_ok = len(needed_bench_days) > 0 and len(missing_h) == 0
    if not h_ok:
        msgs.append(
            f"缺少主基准 H00905 全收益指数（缺失 {len(missing_h)} 天，例如 {missing_h[:5]}）；绝不能用 000905 价格指数替代。"
        )

    sig_dates = compute_scheduled_signal_dates(cal_dates, anchor_date, REBALANCE_PERIOD_TRADING_DAYS, target_end)
    missing_members: List[str] = []
    universe_codes: Set[str] = set(required_codes or [])
    for sd in sig_dates:
        if not store.has_members_snapshot(sd):
            missing_members.append(sd)
        else:
            mem = store.load_members(sd)
            universe_codes.update(mem["code"].astype(str).tolist())

    if missing_members:
        msgs.append(f"缺少调仓日 PIT 成分股快照: {missing_members}")

    missing_bars: List[str] = []
    stale_bars: Dict[str, str] = {}
    missing_divs: List[str] = []

    for code in sorted(universe_codes):
        if not store.has_bar(code):
            missing_bars.append(code)
            continue
        bdf = store.load_stock_bars(code)
        max_d = str(bdf["date"].max()) if not bdf.empty else ""
        if target_end and max_d < target_end:
            stale_bars[code] = max_d
        if not (store.dividends_dir / f"{code}.parquet").exists():
            missing_divs.append(code)

    if missing_bars:
        msgs.append(f"缺少 {len(missing_bars)} 只股票日线文件（如 {missing_bars[:5]}）")
    if stale_bars:
        sample = list(stale_bars.items())[:5]
        msgs.append(f"有 {len(stale_bars)} 只股票日线尚未更新至 {target_end}（样例: {sample}）")
    if missing_divs:
        msgs.append(f"缺少 {len(missing_divs)} 只股票分红送转记录文件（如 {missing_divs[:5]}）")

    needs_fetch = bool(
        (not after_anchor)
        or (not h_ok)
        or missing_members
        or missing_bars
        or stale_bars
        or missing_divs
    )
    ok_replay = bool(after_anchor and (not missing_bars) and (not stale_bars))
    ok_forward = bool(after_anchor and h_ok and (not missing_members) and (not missing_bars) and (not stale_bars) and (not missing_divs))

    if not msgs:
        msgs.append(
            f"数据校验通过：000905/个股截至 {latest_000905}，H00905 截至 {latest_h00905}，"
            f"覆盖 {len(after_anchor)} 个交易日及 {len(sig_dates)} 个调仓信号日。"
        )

    return ValidationReport(
        ok_for_replay=ok_replay,
        ok_for_forward=ok_forward,
        latest_000905_date=latest_000905,
        latest_h00905_date=latest_h00905,
        calendar_days_after_anchor=len(after_anchor),
        h00905_covers_anchor_to_latest=h_ok,
        missing_h00905_dates=missing_h,
        rebalance_signal_dates=sig_dates,
        missing_member_snapshots=missing_members,
        missing_bar_codes=missing_bars,
        stale_bar_codes=stale_bars,
        missing_dividend_codes=missing_divs,
        needs_incremental_fetch=needs_fetch,
        summary_messages=msgs,
    )
