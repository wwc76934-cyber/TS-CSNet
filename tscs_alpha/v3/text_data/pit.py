"""PIT time model for text records.

Times (all Beijing wall time, naive ISO strings):
  event_time        economic event time (unknown for most announcements -> None)
  report_period     period the document reports on (e.g. 2015-12-31), if any
  published_at      exchange / cninfo disclosure timestamp as given by the source
  published_time_precision  "datetime" if the source carries a real clock time,
                    "date" if the clock part is a 00:00:00 placeholder
  fetched_at        when THIS system downloaded the record (never back-filled)
  available_at      earliest time a signal may use the record (conservative rule below)
  first_tradable_at first open at which a trade based on the record may execute

Conservative rule (signals are computed after the close, orders fill at next open):
  * precision == "date": we do not know whether the text appeared before the open,
    during the session, or in the evening. The record may enter the signal computed at
    the CLOSE of the published trading day (or of the next trading day if published on
    a non-trading day). It first trades at the next trading day's open.
    Sensitivity variant "lag1": push both one more trading day.
  * precision == "datetime": if published before 15:00 on a trading day, same as above;
    if at/after 15:00, it enters the signal of that day's close only if the signal is
    computed after the timestamp -- we conservatively treat it as next trading day close.
No historical first_seen_at is ever invented: for back-filled history it stays None.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import Dict, Optional, Sequence


def time_precision(published_at: str) -> str:
    return "date" if published_at.endswith("00:00:00") else "datetime"


def available_signal_date(published_at: str, trading_days: Sequence[str], lag_days: int = 0) -> Optional[str]:
    """Trading day whose CLOSE is the first signal allowed to use the record."""
    d = published_at[:10]
    prec = time_precision(published_at)
    if prec == "datetime" and published_at[11:16] >= "15:00":
        i = bisect_right(trading_days, d)  # strictly after d
    else:
        i = bisect_left(trading_days, d)  # d itself if trading day, else next
    i += lag_days
    return trading_days[i] if i < len(trading_days) else None


def first_tradable_date(published_at: str, trading_days: Sequence[str], lag_days: int = 0) -> Optional[str]:
    sig = available_signal_date(published_at, trading_days, lag_days)
    if sig is None:
        return None
    i = bisect_right(trading_days, sig)
    return trading_days[i] if i < len(trading_days) else None


def pit_fields(published_at: str, trading_days: Sequence[str]) -> Dict[str, Optional[str]]:
    return {
        "published_time_precision": time_precision(published_at),
        "available_at": (available_signal_date(published_at, trading_days) or "") + " 15:00:00",
        "first_tradable_at": (first_tradable_date(published_at, trading_days) or "") + " 09:30:00",
    }
