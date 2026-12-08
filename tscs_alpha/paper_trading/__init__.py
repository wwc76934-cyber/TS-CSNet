"""Minimalist, audit-ready Paper Trading MVP package for TS-CSNet (TS-T01A).

Decoupled architecture:
  - schemas.py     : Data contracts & exact CSV/JSON column schemas
  - store.py       : Atomic multi-file JSON/CSV persistence & crash recovery
  - market_data.py : Offline-only market data store, corporate actions & validation
  - strategy_v1.py : Frozen V1.0 (TS-CSNet + EMA + Soft-Tilt) signal & target generator
  - engine.py      : Strategy-agnostic daily mark-to-market, corporate action & open matching engine
"""

from .engine import PaperTradingEngine
from .market_data import LocalMarketStore, MarketDataMissingError, ValidationReport, validate_market_data
from .schemas import (
    ANCHOR_SIGNAL_DATE,
    DATA_STATUS_BENCH_H00905_MISSING,
    DATA_STATUS_DELAYED,
    DATA_STATUS_INCOMPLETE_REPLAY_FIXED,
    DATA_STATUS_OK,
    INITIAL_CAPITAL,
    MODEL_VERSION,
    REBALANCE_PERIOD_TRADING_DAYS,
    RECORD_TYPE_FORWARD,
    RECORD_TYPE_REPLAY,
    STRATEGY_NAME,
    STRATEGY_VERSION,
    AccountState,
    Order,
    Position,
)
from .store import PaperAccountStore
from .strategy_v1 import (
    FreezeResult,
    compute_next_rebalance_date,
    freeze_initial_plan_20261124,
    generate_v1_rebalance_signals,
    get_biweekly_signal_dates,
    is_biweekly_signal_date,
)

__all__ = [
    "ANCHOR_SIGNAL_DATE",
    "AccountState",
    "DATA_STATUS_BENCH_H00905_MISSING",
    "DATA_STATUS_DELAYED",
    "DATA_STATUS_INCOMPLETE_REPLAY_FIXED",
    "DATA_STATUS_OK",
    "FreezeResult",
    "INITIAL_CAPITAL",
    "LocalMarketStore",
    "MODEL_VERSION",
    "MarketDataMissingError",
    "Order",
    "PaperAccountStore",
    "PaperTradingEngine",
    "Position",
    "REBALANCE_PERIOD_TRADING_DAYS",
    "RECORD_TYPE_FORWARD",
    "RECORD_TYPE_REPLAY",
    "STRATEGY_NAME",
    "STRATEGY_VERSION",
    "ValidationReport",
    "compute_next_rebalance_date",
    "freeze_initial_plan_20261124",
    "generate_v1_rebalance_signals",
    "get_biweekly_signal_dates",
    "is_biweekly_signal_date",
    "validate_market_data",
]
