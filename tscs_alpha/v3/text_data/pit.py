"""PIT time model for text records (upgraded in TS-T07 A5 & E7).

Explicitly distinguishes three causal timestamps (all Beijing wall time, naive ISO strings):
  1. market_first_tradable_date:
     The earliest trading-day OPEN at which the market can react to the disclosed information.
       * Non-trading day disclosure (weekend / holiday): the NEXT trading day's open!
         (TS-T06 inadvertently applied close-only rolling to weekend disclosures, adding an
         extra +1 trading day delay relative to market awareness.)
       * Trading-day datetime disclosure:
         - before 09:30 -> same trading day open
         - 09:30 to 15:00 -> same trading day close / next trading day open
         - at/after 15:00 -> next trading day open
       * Trading-day date-only disclosure (00:00:00 placeholder):
         - date_only_rule="after_close" (conservative default): next trading day open
         - date_only_rule="pre_open" (sensitivity: exchange designated disclosure date,
           typically posted evening t-1 or 06:30 on t): same trading day open
  2. available_signal_date:
     Trading day whose signal snapshot is first permitted to consume the record:
       * pipeline_mode="close_only" (V2 legacy / conservative default): signals are computed
         only at trading-day close (15:00). For a Saturday announcement, the first close
         signal is Monday close -> traded Tuesday open.
       * pipeline_mode="pre_open_aware" (weekend/pre-market enabled): weekend/holiday
         disclosures are ingested before Monday 09:30 open, so they are executable at
         Monday open (signal generated before Monday open, i.e., effective before open).
  3. first_tradable_date:
     Earliest open at which the strategy system can execute a trade based on the record,
     with optional lag_days sensitivity (+1, +5 trading days).

Also provides strict label-end boundary checks so NO training/dev event has a return horizon
extending beyond the development cutoff date (TS-T07 A5).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import Dict, Optional, Sequence

import numpy as np


def time_precision(published_at: str) -> str:
    s = str(published_at or "")
    if len(s) <= 10 or s.endswith("00:00:00"):
        return "date"
    return "datetime"


def is_trading_day(date_str: str, trading_days: Sequence[str]) -> bool:
    d = str(date_str)[:10]
    i = bisect_left(trading_days, d)
    return i < len(trading_days) and trading_days[i] == d


def market_first_tradable_date(
    published_at: str,
    trading_days: Sequence[str],
    date_only_rule: str = "after_close",
) -> Optional[str]:
    """Earliest trading day OPEN when the market first knows the announcement.

    Parameters
    ----------
    date_only_rule : {"after_close", "pre_open"}
        Only affects date-only (00:00:00) records published ON a trading day:
          - "after_close" (conservative): cannot prove pre-open release -> next trading day open.
          - "pre_open" (exchange disclosure date sensitivity): assumed posted prior to 09:30 -> same day open.
        Non-trading-day disclosures (weekends/holidays) ALWAYS map to the very next trading day open
        because they are strictly public before that session's 09:30 open!
    """
    s = str(published_at or "")
    if len(s) < 10:
        return None
    d = s[:10]
    prec = time_precision(s)
    on_td = is_trading_day(d, trading_days)

    if not on_td:
        # Published on weekend or holiday -> known to market before the very next trading day open!
        i = bisect_left(trading_days, d)
        return trading_days[i] if i < len(trading_days) else None

    # Published on a trading day
    if prec == "datetime":
        hhmm = s[11:16]
        if hhmm < "09:30":
            i = bisect_left(trading_days, d)  # same trading day open
        else:
            i = bisect_right(trading_days, d)  # open already passed -> next trading day open
        return trading_days[i] if i < len(trading_days) else None

    # Date-only on a trading day
    if date_only_rule == "pre_open":
        i = bisect_left(trading_days, d)
    elif date_only_rule == "after_close":
        i = bisect_right(trading_days, d)
    else:
        raise ValueError(f"Unknown date_only_rule: {date_only_rule}")
    return trading_days[i] if i < len(trading_days) else None


def available_signal_date(
    published_at: str,
    trading_days: Sequence[str],
    lag_days: int = 0,
    pipeline_mode: str = "close_only",
) -> Optional[str]:
    """Trading day whose signal snapshot is the first allowed to use the record.

    * pipeline_mode="close_only" (backward-compatible with TS-T06):
      Signals run strictly at trading-day 15:00 close.
      - Trading day datetime >= 15:00 -> next trading day close.
      - Trading day datetime < 15:00 or date-only -> same trading day close.
      - Non-trading day -> next trading day close (so execution is next+1 open).
    * pipeline_mode="pre_open_aware":
      Weekend/holiday and pre-09:30 disclosures can be consumed before open of the
      first session; returns the PRIOR trading day's close index as the signal reference
      so that first_tradable_date lands on that very session's open (avoiding the extra +1 day
      weekend delay). If no prior trading day exists, returns None.
    """
    s = str(published_at or "")
    if len(s) < 10:
        return None
    d = s[:10]
    prec = time_precision(s)
    on_td = is_trading_day(d, trading_days)

    if pipeline_mode == "close_only":
        if prec == "datetime" and s[11:16] >= "15:00":
            i = bisect_right(trading_days, d)
        else:
            i = bisect_left(trading_days, d)
        i += int(lag_days)
        return trading_days[i] if 0 <= i < len(trading_days) else None

    if pipeline_mode == "pre_open_aware":
        # Determine target execution open first, then signal reference is the preceding close
        if not on_td:
            exec_i = bisect_left(trading_days, d) + int(lag_days)
        elif prec == "datetime" and s[11:16] < "09:30":
            exec_i = bisect_left(trading_days, d) + int(lag_days)
        elif prec == "datetime" and s[11:16] >= "15:00":
            exec_i = bisect_right(trading_days, d) + int(lag_days)
        else:
            # Conservative date-only or intraday on a trading day -> enters close of d, trades d+1 open
            exec_i = bisect_right(trading_days, d) + int(lag_days)
        sig_i = exec_i - 1
        return trading_days[sig_i] if 0 <= sig_i < len(trading_days) else None

    raise ValueError(f"Unknown pipeline_mode: {pipeline_mode}")


def first_tradable_date(
    published_at: str,
    trading_days: Sequence[str],
    lag_days: int = 0,
    pipeline_mode: str = "close_only",
    date_only_rule: str = "after_close",
) -> Optional[str]:
    """First trading day OPEN at which the strategy may execute a trade on this record."""
    if pipeline_mode == "close_only":
        if date_only_rule == "pre_open" and time_precision(published_at) == "date":
            base = market_first_tradable_date(published_at, trading_days, date_only_rule="pre_open")
            if base is None:
                return None
            i = bisect_left(trading_days, base) + int(lag_days)
            return trading_days[i] if 0 <= i < len(trading_days) else None
        sig = available_signal_date(published_at, trading_days, lag_days=lag_days, pipeline_mode="close_only")
        if sig is None:
            return None
        i = bisect_right(trading_days, sig)
        return trading_days[i] if i < len(trading_days) else None

    if pipeline_mode == "pre_open_aware":
        base = market_first_tradable_date(published_at, trading_days, date_only_rule=date_only_rule)
        if base is None:
            return None
        i = bisect_left(trading_days, base) + int(lag_days)
        return trading_days[i] if 0 <= i < len(trading_days) else None

    raise ValueError(f"Unknown pipeline_mode: {pipeline_mode}")


def label_end_date(
    t0_date: str,
    horizon_td: int,
    trading_days: Sequence[str],
) -> Optional[str]:
    """Return the calendar date of open(t0 + horizon_td) used as the end of an event return label."""
    if not t0_date:
        return None
    i = bisect_left(trading_days, str(t0_date)[:10])
    if i >= len(trading_days) or trading_days[i] != str(t0_date)[:10]:
        return None
    j = i + int(horizon_td)
    return trading_days[j] if 0 <= j < len(trading_days) else None


def is_label_within_boundary(
    t0_date: str,
    horizon_td: int,
    trading_days: Sequence[str],
    max_label_end_date: str,
) -> bool:
    """Strictly verify that the full return label ends on or before max_label_end_date."""
    end_d = label_end_date(t0_date, horizon_td, trading_days)
    return (end_d is not None) and (end_d <= str(max_label_end_date)[:10])


def first_executable_open_date(
    t0_date: str,
    stock_col: int,
    trading_days: Sequence[str],
    can_buy_open: np.ndarray,
    max_wait_days: int = 5,
) -> Optional[str]:
    """Find earliest executable buy open on/after t0_date accounting for suspension/limit-up."""
    i = bisect_left(trading_days, str(t0_date)[:10])
    if i >= len(trading_days) or trading_days[i] != str(t0_date)[:10]:
        return None
    for off in range(max_wait_days + 1):
        if i + off >= can_buy_open.shape[0]:
            return None
        if bool(can_buy_open[i + off, stock_col]):
            return trading_days[i + off]
    return None


def pit_fields(
    published_at: str,
    trading_days: Sequence[str],
    pipeline_mode: str = "close_only",
    date_only_rule: str = "after_close",
) -> Dict[str, Optional[str]]:
    """Return full 3-clock PIT metadata for a disclosure record."""
    prec = time_precision(published_at)
    mkt_d = market_first_tradable_date(published_at, trading_days, date_only_rule=date_only_rule)
    sig_d = available_signal_date(published_at, trading_days, lag_days=0, pipeline_mode=pipeline_mode)
    trd_d = first_tradable_date(
        published_at, trading_days, lag_days=0, pipeline_mode=pipeline_mode, date_only_rule=date_only_rule
    )
    trd_pre = first_tradable_date(
        published_at, trading_days, lag_days=0, pipeline_mode="pre_open_aware", date_only_rule="after_close"
    )
    trd_lag1 = first_tradable_date(
        published_at, trading_days, lag_days=1, pipeline_mode=pipeline_mode, date_only_rule=date_only_rule
    )
    return {
        "published_time_precision": prec,
        "is_non_trading_day_disclosure": str(not is_trading_day(published_at[:10], trading_days)),
        "market_first_tradable_at": f"{mkt_d} 09:30:00" if mkt_d else None,
        "available_at": f"{sig_d} 15:00:00" if sig_d else "",
        "first_tradable_at": f"{trd_d} 09:30:00" if trd_d else "",
        "first_tradable_preopen_aware_at": f"{trd_pre} 09:30:00" if trd_pre else None,
        "first_tradable_lag1_at": f"{trd_lag1} 09:30:00" if trd_lag1 else None,
    }
