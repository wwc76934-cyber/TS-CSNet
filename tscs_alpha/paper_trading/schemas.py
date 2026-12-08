"""Data contracts, schemas, and constants for the V1.0 Paper Trading MVP."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

STRATEGY_NAME = "中证500量价与基本面融合增强策略"
STRATEGY_VERSION = "V1.0"
MODEL_VERSION = "TS-CSNet_2025end_3seed"
INITIAL_CAPITAL = 10_000_000.0
ANCHOR_SIGNAL_DATE = "2026-11-24"
REBALANCE_PERIOD_TRADING_DAYS = 10

RECORD_TYPE_REPLAY = "HISTORICAL_REPLAY"
RECORD_TYPE_FORWARD = "FORWARD_PAPER"

DATA_STATUS_OK = "OK"
DATA_STATUS_BENCH_H00905_MISSING = "BENCH_H00905_MISSING"
DATA_STATUS_INCOMPLETE_REPLAY_FIXED = "INCOMPLETE_REPLAY_FIXED_HOLDINGS"
DATA_STATUS_DELAYED = "DATA_DELAYED"

POSITIONS_COLUMNS = [
    "code",
    "name",
    "industry",
    "shares",
    "buy_today_shares",
    "avg_cost",
    "last_price",
    "market_value",
    "weight",
    "unrealized_pnl",
    "unrealized_pnl_pct",
    "entry_date",
    "last_update_date",
    "in_csi500",
]

POSITIONS_HISTORY_COLUMNS = [
    "date",
    "code",
    "name",
    "industry",
    "shares",
    "buy_today_shares",
    "avg_cost",
    "last_price",
    "market_value",
    "weight",
    "in_csi500",
    "record_type",
]

ORDERS_COLUMNS = [
    "order_id",
    "signal_date",
    "scheduled_exec_date",
    "actual_exec_date",
    "code",
    "name",
    "side",
    "target_shares",
    "exec_shares",
    "limit_price_ref",
    "exec_price",
    "est_amount",
    "exec_amount",
    "est_fee",
    "actual_fee",
    "status",
    "reason",
    "record_type",
    "created_at",
    "updated_at",
]

TRADES_COLUMNS = [
    "trade_id",
    "order_id",
    "trade_date",
    "signal_date",
    "code",
    "name",
    "side",
    "shares",
    "price",
    "gross_amount",
    "fee",
    "net_cash_flow",
    "realized_pnl",
    "reason",
    "record_type",
    "executed_at",
]

SIGNALS_COLUMNS = [
    "signal_date",
    "data_cutoff_date",
    "scheduled_exec_date",
    "generated_at",
    "code",
    "name",
    "industry",
    "raw_score",
    "z_score",
    "ema_score",
    "gate_temporal",
    "rank",
    "bench_weight",
    "target_weight",
    "target_shares",
    "ref_price",
    "buyable",
    "in_csi500",
    "record_type",
]

DAILY_NAV_COLUMNS = [
    "date",
    "total_equity",
    "cash",
    "stock_market_value",
    "holdings_count",
    "stock_exposure",
    "daily_return",
    "bench_h00905_return",
    "nav",
    "bench_h00905_nav",
    "relative_nav",
    "cumulative_excess",
    "bench_000905_close",
    "bench_000905_nav",
    "cumulative_fees",
    "corporate_action_cash",
    "is_rebalance_day",
    "rebalance_executed",
    "data_status",
    "record_type",
    "updated_at",
]

RUN_LOG_COLUMNS = [
    "run_id",
    "timestamp",
    "command",
    "target_date",
    "data_latest_date",
    "status",
    "record_type",
    "message",
]


@dataclass
class Position:
    code: str
    name: str
    industry: str
    shares: int
    buy_today_shares: int
    avg_cost: float
    last_price: float
    market_value: float
    weight: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    entry_date: str
    last_update_date: str
    in_csi500: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Order:
    order_id: str
    signal_date: str
    scheduled_exec_date: str
    actual_exec_date: str
    code: str
    name: str
    side: str               # BUY or SELL
    target_shares: int
    exec_shares: int
    limit_price_ref: float
    exec_price: float
    est_amount: float
    exec_amount: float
    est_fee: float
    actual_fee: float
    status: str
    reason: str
    record_type: str
    created_at: str
    updated_at: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AccountState:
    strategy_name: str = STRATEGY_NAME
    strategy_version: str = STRATEGY_VERSION
    model_version: str = MODEL_VERSION
    anchor_signal_date: str = ANCHOR_SIGNAL_DATE
    initial_capital: float = INITIAL_CAPITAL
    cash: float = INITIAL_CAPITAL
    stock_market_value: float = 0.0
    total_equity: float = INITIAL_CAPITAL
    nav: float = 1.0
    cumulative_fees: float = 0.0
    cumulative_corp_action_cash: float = 0.0
    bench_h00905_base_close: Optional[float] = None
    bench_h00905_nav: Optional[float] = None
    bench_000905_base_close: Optional[float] = None
    bench_000905_nav: Optional[float] = None
    last_valuation_date: Optional[str] = None
    last_exec_date: Optional[str] = None
    last_signal_date: Optional[str] = None
    last_rebalance_date: Optional[str] = None
    next_rebalance_date: Optional[str] = None
    pending_signal_date: Optional[str] = None
    pending_execution_date: Optional[str] = None
    pending_record_type: Optional[str] = None
    ema_scores: Dict[str, float] = field(default_factory=dict)
    last_successful_run_time: Optional[str] = None
    initialized_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AccountState":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)
