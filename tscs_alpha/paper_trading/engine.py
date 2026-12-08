"""Strategy-agnostic daily valuation, corporate-action, and open-matching engine."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from tscs_alpha.config import ExperimentConfig

from .market_data import LocalMarketStore, MarketDataMissingError
from .schemas import (
    ANCHOR_SIGNAL_DATE,
    DAILY_NAV_COLUMNS,
    DATA_STATUS_BENCH_H00905_MISSING,
    DATA_STATUS_INCOMPLETE_REPLAY_FIXED,
    DATA_STATUS_OK,
    INITIAL_CAPITAL,
    MODEL_VERSION,
    ORDERS_COLUMNS,
    POSITIONS_HISTORY_COLUMNS,
    REBALANCE_PERIOD_TRADING_DAYS,
    RECORD_TYPE_FORWARD,
    RECORD_TYPE_REPLAY,
    SIGNALS_COLUMNS,
    STRATEGY_NAME,
    STRATEGY_VERSION,
    TRADES_COLUMNS,
    AccountState,
    Order,
    Position,
)
from .store import PaperAccountStore, now_bj_str
from .strategy_v1 import (
    compute_next_rebalance_date,
    freeze_initial_plan_20261124,
    generate_v1_rebalance_signals,
    is_biweekly_signal_date,
    load_frozen_tscsnet_ensemble,
)


def _next_weekday_str(date_str: str) -> str:
    d = dt.date.fromisoformat(date_str) + dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d.isoformat()


def _limit_ratio(code: str, is_st: int) -> float:
    if is_st == 1:
        return 0.05
    if code.startswith("sh.688") or code.startswith("sz.300") or code.startswith("sz.301"):
        return 0.20
    return 0.10


def _sell_fee_rate(trade_date: str, cfg: ExperimentConfig) -> float:
    if trade_date < cfg.stamp_cut_date:
        return cfg.sell_fee_before_stamp_cut
    return cfg.sell_fee_after_stamp_cut


SignalGeneratorCallable = Callable[
    [LocalMarketStore, str, str, float, Dict[str, float], List[str], str],
    Tuple[pd.DataFrame, Dict[str, float]],
]


class PaperTradingEngine:
    """Persistent V1.0 Paper Trading account and execution engine."""

    def __init__(
        self,
        project_root: Path,
        account_dir: Path,
        market_store: LocalMarketStore,
        cfg: Optional[ExperimentConfig] = None,
        signal_generator: Optional[SignalGeneratorCallable] = None,
    ) -> None:
        self.project_root = Path(project_root)
        self.store = PaperAccountStore(account_dir)
        self.market = market_store
        self.cfg = cfg or ExperimentConfig()
        self._custom_signal_gen = signal_generator
        self._v1_models = None
        self.shared_industry_path = Path(r"D:\QuantProjects\dfl-csi-alpha\data\incremental\industry_map.parquet")

    def _get_signal_generator(self) -> SignalGeneratorCallable:
        if self._custom_signal_gen is not None:
            return self._custom_signal_gen

        if self._v1_models is None:
            weights_path = self.store.frozen_dir / "live_tscsnet_2025end.pt"
            if not weights_path.exists():
                weights_path = self.project_root / "outputs" / "live_tscsnet_2025end.pt"
            self._v1_models = load_frozen_tscsnet_ensemble(weights_path, self.cfg)

        models = self._v1_models
        cfg = self.cfg
        shared_ind = self.shared_industry_path

        def _v1_gen(
            market: LocalMarketStore,
            signal_date: str,
            scheduled_exec_date: str,
            total_capital: float,
            prev_ema: Dict[str, float],
            held_codes: List[str],
            record_type: str,
        ) -> Tuple[pd.DataFrame, Dict[str, float]]:
            return generate_v1_rebalance_signals(
                market=market,
                models=models,
                cfg=cfg,
                signal_date=signal_date,
                scheduled_exec_date=scheduled_exec_date,
                total_capital=total_capital,
                prev_ema_scores=prev_ema,
                held_codes=held_codes,
                record_type=record_type,
                shared_industry_path=shared_ind,
            )

        return _v1_gen

    def init_account(self, force: bool = False) -> AccountState:
        """Freeze 2026-11-24 original plan and initialize V1.0 account + pending initial orders."""
        if self.store.exists() and not force:
            return self.store.load_account()

        freeze_res = freeze_initial_plan_20261124(
            project_root=self.project_root,
            frozen_dir=self.store.frozen_dir,
            force=False,
        )

        plan_df = pd.read_csv(self.store.frozen_dir / "frozen_plan_full.csv", dtype={"Code": str})
        univ_df = pd.read_csv(self.store.frozen_dir / "frozen_universe_scores.csv", dtype={"code": str})

        # Sort initial buy orders by Target_Weight descending so any cash tightening stays deterministic
        plan_df = plan_df.sort_values(["Target_Weight", "Code"], ascending=[False, True]).reset_index(drop=True)

        ema_scores: Dict[str, float] = {}
        for _, r in univ_df.iterrows():
            val = r.get("ema_score")
            if pd.notna(val):
                ema_scores[str(r["code"])] = float(val)

        cal_dates: List[str] = []
        try:
            cal_dates = self.market.get_trading_calendar()
        except MarketDataMissingError:
            cal_dates = []

        sched_exec = "2026-11-25"
        if ANCHOR_SIGNAL_DATE in cal_dates:
            idx_a = cal_dates.index(ANCHOR_SIGNAL_DATE)
            if idx_a + 1 < len(cal_dates):
                sched_exec = cal_dates[idx_a + 1]

        next_rebal = compute_next_rebalance_date(ANCHOR_SIGNAL_DATE, cal_dates) if cal_dates else "2026-12-08"

        h_map = self.market.get_h00905_close_map()
        i_map = self.market.get_000905_close_map()
        base_h = h_map.get(ANCHOR_SIGNAL_DATE)
        base_0 = i_map.get(ANCHOR_SIGNAL_DATE)

        ts = now_bj_str()
        account = AccountState(
            strategy_name=STRATEGY_NAME,
            strategy_version=STRATEGY_VERSION,
            model_version=MODEL_VERSION,
            anchor_signal_date=ANCHOR_SIGNAL_DATE,
            initial_capital=INITIAL_CAPITAL,
            cash=INITIAL_CAPITAL,
            stock_market_value=0.0,
            total_equity=INITIAL_CAPITAL,
            nav=1.0,
            cumulative_fees=0.0,
            cumulative_corp_action_cash=0.0,
            bench_h00905_base_close=base_h,
            bench_h00905_nav=1.0 if base_h is not None else None,
            bench_000905_base_close=base_0,
            bench_000905_nav=1.0 if base_0 is not None else None,
            last_valuation_date=None,
            last_exec_date=None,
            last_signal_date=ANCHOR_SIGNAL_DATE,
            last_rebalance_date=None,
            next_rebalance_date=next_rebal,
            pending_signal_date=ANCHOR_SIGNAL_DATE,
            pending_execution_date=sched_exec,
            pending_record_type=RECORD_TYPE_REPLAY,
            ema_scores=ema_scores,
            last_successful_run_time=ts,
            initialized_at=ts,
        )

        # Build initial 422 PENDING orders verbatim from frozen 2026-11-24 plan
        order_rows = []
        for idx, r in plan_df.iterrows():
            code = str(r["Code"])
            sh = int(r["Shares"])
            px = float(r["Ref_Price"])
            est_amt = sh * px
            est_fee = est_amt * self.cfg.buy_fee_rate
            order_rows.append(Order(
                order_id=f"ORD_20261124_{idx + 1:04d}_{code}",
                signal_date=ANCHOR_SIGNAL_DATE,
                scheduled_exec_date=sched_exec,
                actual_exec_date="",
                code=code,
                name=str(r.get("Name", "")),
                side="BUY",
                target_shares=sh,
                exec_shares=0,
                limit_price_ref=px,
                exec_price=0.0,
                est_amount=est_amt,
                exec_amount=0.0,
                est_fee=est_fee,
                actual_fee=0.0,
                status="PENDING",
                reason="Initial frozen 2026-11-24 plan pending execution",
                record_type=RECORD_TYPE_REPLAY,
                created_at=ts,
                updated_at=ts,
            ).to_dict())

        orders_df = pd.DataFrame(order_rows, columns=ORDERS_COLUMNS)
        signals_df = univ_df[SIGNALS_COLUMNS].copy()
        signals_df["record_type"] = RECORD_TYPE_REPLAY

        manifest = {
            "strategy_name": STRATEGY_NAME,
            "strategy_version": STRATEGY_VERSION,
            "model_version": MODEL_VERSION,
            "initialized_at": ts,
            "frozen_plan": freeze_res.manifest,
            "notes": [
                "2026-11-24 initial portfolio plan (422 stocks) frozen verbatim.",
                "Execution starts from 2026-11-25 raw open prices (HISTORICAL_REPLAY).",
                "Main benchmark is H00905 total return; 000905 is auxiliary only.",
            ],
        }

        self.store.commit_transaction(
            account=account,
            positions={},
            orders_df=orders_df,
            trades_df=pd.DataFrame(columns=TRADES_COLUMNS),
            signals_df=signals_df,
            daily_nav_df=pd.DataFrame(columns=DAILY_NAV_COLUMNS),
            positions_history_df=pd.DataFrame(columns=POSITIONS_HISTORY_COLUMNS),
            manifest=manifest,
        )
        self.store.append_run_log(
            command="init",
            target_date=ANCHOR_SIGNAL_DATE,
            data_latest_date=cal_dates[-1] if cal_dates else ANCHOR_SIGNAL_DATE,
            status="SUCCESS",
            record_type=RECORD_TYPE_REPLAY,
            message=f"Initialized V1.0 account with {len(orders_df)} frozen initial orders.",
        )
        return account

    def _current_csi500_set(self, as_of_date: str) -> Optional[set[str]]:
        if not self.market.members_dir.exists():
            if self.market.has_members_snapshot(ANCHOR_SIGNAL_DATE):
                return set(self.market.load_members(ANCHOR_SIGNAL_DATE)["code"].astype(str).tolist())
            return None
        snaps = sorted(p.stem for p in self.market.members_dir.glob("*.parquet") if p.stem <= as_of_date)
        if not snaps:
            if self.market.has_members_snapshot(ANCHOR_SIGNAL_DATE):
                return set(self.market.load_members(ANCHOR_SIGNAL_DATE)["code"].astype(str).tolist())
            return None
        latest_snap = snaps[-1]
        return set(self.market.load_members(latest_snap)["code"].astype(str).tolist())

    def _apply_corporate_actions(
        self,
        trade_date: str,
        account: AccountState,
        positions: Dict[str, Position],
    ) -> float:
        corp_cash_today = 0.0
        for code, pos in list(positions.items()):
            cash_ps, stock_ratio = self.market.get_corporate_actions_on_date(code, trade_date)
            if cash_ps <= 0.0 and stock_ratio <= 0.0:
                continue
            cash_div = pos.shares * cash_ps
            bonus_shares = int(math.floor(pos.shares * stock_ratio + 1e-6))
            new_shares = pos.shares + bonus_shares
            old_cost_total = pos.shares * pos.avg_cost
            new_cost_total = max(0.0, old_cost_total - cash_div)
            account.cash += cash_div
            account.cumulative_corp_action_cash += cash_div
            corp_cash_today += cash_div
            pos.shares = new_shares
            pos.avg_cost = (new_cost_total / new_shares) if new_shares > 0 else 0.0
        return corp_cash_today

    def _execute_open_orders_for_date(
        self,
        trade_date: str,
        record_type: str,
        account: AccountState,
        positions: Dict[str, Position],
        orders_df: pd.DataFrame,
        trades_df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, bool]:
        """Match due PENDING orders at trade_date raw open (strictly no close/volume lookahead)."""
        if orders_df.empty:
            return orders_df, trades_df, False

        pending_mask = (
            (orders_df["status"].astype(str) == "PENDING")
            & (orders_df["signal_date"].astype(str) < trade_date)
            & (orders_df["scheduled_exec_date"].astype(str) <= trade_date)
        )
        if not pending_mask.any():
            return orders_df, trades_df, False

        ts = now_bj_str()
        orders_out = orders_df.copy()
        new_trades: List[Dict[str, object]] = []
        trade_seq = len(trades_df)
        ind_map = self.market.load_industry_map(self.shared_industry_path)

        pending_indices = orders_out.index[pending_mask].tolist()
        sell_indices = [i for i in pending_indices if str(orders_out.at[i, "side"]) == "SELL"]
        buy_indices = [i for i in pending_indices if str(orders_out.at[i, "side"]) == "BUY"]
        # Deterministic priority for buys: larger target notional / code
        buy_indices.sort(key=lambda i: (-float(orders_out.at[i, "est_amount"] or 0.0), str(orders_out.at[i, "code"])))

        # Pass 1: Execute SELL orders first to free cash
        for idx in sell_indices:
            code = str(orders_out.at[idx, "code"])
            name = str(orders_out.at[idx, "name"])
            sig_date = str(orders_out.at[idx, "signal_date"])
            req_shares = int(float(orders_out.at[idx, "target_shares"]))
            o_rec_type = record_type

            pos = positions.get(code)
            if pos is None or pos.shares <= 0 or req_shares <= 0:
                orders_out.at[idx, "status"] = "CANCELLED"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "reason"] = "No held shares to sell"
                orders_out.at[idx, "updated_at"] = ts
                continue

            bar = self.market.get_stock_day_row(code, trade_date)
            if bar is None:
                orders_out.at[idx, "status"] = "SKIPPED_NO_MARKET_DATA"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "reason"] = f"No bar on {trade_date}"
                orders_out.at[idx, "updated_at"] = ts
                continue

            open_px = bar["open"]
            pre_px = bar["preclose"]
            tstat = int(bar["tradestatus"])
            is_st = int(bar["isST"])

            if tstat != 1 or not np.isfinite(open_px) or open_px <= 0:
                orders_out.at[idx, "status"] = "SKIPPED_SUSPENDED"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "reason"] = "Suspended or invalid open price"
                orders_out.at[idx, "updated_at"] = ts
                continue

            lim = _limit_ratio(code, is_st)
            if np.isfinite(pre_px) and pre_px > 0 and open_px <= round(pre_px * (1.0 - lim), 2) + 1e-4:
                orders_out.at[idx, "status"] = "SKIPPED_LIMIT_DOWN"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "exec_price"] = open_px
                orders_out.at[idx, "reason"] = "Limit-down at open; cannot sell"
                orders_out.at[idx, "updated_at"] = ts
                continue

            sellable = max(0, pos.shares - pos.buy_today_shares)
            if sellable == 0:
                orders_out.at[idx, "status"] = "SKIPPED_T_PLUS_1"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "reason"] = "T+1 restriction blocks selling shares bought today"
                orders_out.at[idx, "updated_at"] = ts
                continue

            cap_sell = min(req_shares, sellable)
            # Allow odd-lot full exit if closing the whole sellable position; otherwise 100-share lots
            if cap_sell == pos.shares:
                exec_sh = cap_sell
            else:
                exec_sh = (cap_sell // 100) * 100
            if exec_sh <= 0:
                orders_out.at[idx, "status"] = "SKIPPED_MIN_LOT"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "reason"] = "Sell quantity below 100-share lot for partial sell"
                orders_out.at[idx, "updated_at"] = ts
                continue

            fee_rate = _sell_fee_rate(trade_date, self.cfg)
            gross_amt = exec_sh * open_px
            fee = gross_amt * fee_rate
            net_cash = gross_amt - fee
            realized_pnl = (open_px - pos.avg_cost) * exec_sh - fee

            account.cash += net_cash
            account.cumulative_fees += fee
            pos.shares -= exec_sh
            if pos.shares == 0:
                del positions[code]

            trade_seq += 1
            status = "FILLED" if exec_sh == req_shares else "PARTIAL_FILLED"
            reason = "Executed at raw open" if status == "FILLED" else f"Reduced from {req_shares} to {exec_sh} (sellable limit)"
            orders_out.at[idx, "actual_exec_date"] = trade_date
            orders_out.at[idx, "exec_shares"] = exec_sh
            orders_out.at[idx, "exec_price"] = open_px
            orders_out.at[idx, "exec_amount"] = gross_amt
            orders_out.at[idx, "actual_fee"] = fee
            orders_out.at[idx, "status"] = status
            orders_out.at[idx, "reason"] = reason
            orders_out.at[idx, "record_type"] = o_rec_type
            orders_out.at[idx, "updated_at"] = ts

            new_trades.append({
                "trade_id": f"TRD_{trade_date.replace('-', '')}_{trade_seq:04d}",
                "order_id": str(orders_out.at[idx, "order_id"]),
                "trade_date": trade_date,
                "signal_date": sig_date,
                "code": code,
                "name": name,
                "side": "SELL",
                "shares": exec_sh,
                "price": open_px,
                "gross_amount": gross_amt,
                "fee": fee,
                "net_cash_flow": net_cash,
                "realized_pnl": realized_pnl,
                "reason": reason,
                "record_type": o_rec_type,
                "executed_at": ts,
            })

        # Pass 2: Execute BUY orders
        buy_fee_rate = self.cfg.buy_fee_rate
        for idx in buy_indices:
            code = str(orders_out.at[idx, "code"])
            name = str(orders_out.at[idx, "name"])
            sig_date = str(orders_out.at[idx, "signal_date"])
            req_shares = int(float(orders_out.at[idx, "target_shares"]))
            o_rec_type = record_type

            if req_shares <= 0:
                orders_out.at[idx, "status"] = "CANCELLED"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "reason"] = "Zero target shares"
                orders_out.at[idx, "updated_at"] = ts
                continue

            bar = self.market.get_stock_day_row(code, trade_date)
            if bar is None:
                orders_out.at[idx, "status"] = "SKIPPED_NO_MARKET_DATA"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "reason"] = f"No bar on {trade_date}"
                orders_out.at[idx, "updated_at"] = ts
                continue

            open_px = bar["open"]
            pre_px = bar["preclose"]
            tstat = int(bar["tradestatus"])
            is_st = int(bar["isST"])

            if tstat != 1 or not np.isfinite(open_px) or open_px <= 0:
                orders_out.at[idx, "status"] = "SKIPPED_SUSPENDED"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "reason"] = "Suspended or invalid open price"
                orders_out.at[idx, "updated_at"] = ts
                continue

            if is_st == 1:
                orders_out.at[idx, "status"] = "SKIPPED_ST"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "exec_price"] = open_px
                orders_out.at[idx, "reason"] = "ST stock excluded from buying"
                orders_out.at[idx, "updated_at"] = ts
                continue

            lim = _limit_ratio(code, is_st)
            if np.isfinite(pre_px) and pre_px > 0 and open_px >= round(pre_px * (1.0 + lim), 2) - 1e-4:
                orders_out.at[idx, "status"] = "SKIPPED_LIMIT_UP"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "exec_price"] = open_px
                orders_out.at[idx, "reason"] = "Limit-up at open; cannot buy"
                orders_out.at[idx, "updated_at"] = ts
                continue

            existing_sh = positions[code].shares if code in positions else 0
            min_lot = 200 if (code.startswith("sh.688") and existing_sh == 0) else 100

            if req_shares < min_lot:
                orders_out.at[idx, "status"] = "SKIPPED_MIN_LOT"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "exec_price"] = open_px
                orders_out.at[idx, "reason"] = f"Target {req_shares} below STAR/board min_lot={min_lot}"
                orders_out.at[idx, "updated_at"] = ts
                continue

            max_afford_raw = int(math.floor(account.cash / (open_px * (1.0 + buy_fee_rate)) + 1e-9))
            max_afford_lots = (max_afford_raw // 100) * 100
            desired_lots = (min(req_shares, max_afford_lots) // 100) * 100

            if desired_lots < min_lot:
                orders_out.at[idx, "status"] = "SKIPPED_INSUFFICIENT_CASH"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "exec_price"] = open_px
                orders_out.at[idx, "reason"] = f"Insufficient cash ({account.cash:.2f}) for min_lot={min_lot} at open {open_px:.2f}"
                orders_out.at[idx, "updated_at"] = ts
                continue

            exec_sh = desired_lots
            gross_amt = exec_sh * open_px
            fee = gross_amt * buy_fee_rate
            total_cost = gross_amt + fee
            # Guard against tiny floating-point rounding exceeding cash
            while total_cost > account.cash + 1e-8 and exec_sh >= 100:
                exec_sh -= 100
                gross_amt = exec_sh * open_px
                fee = gross_amt * buy_fee_rate
                total_cost = gross_amt + fee

            if exec_sh < min_lot or exec_sh <= 0:
                orders_out.at[idx, "status"] = "SKIPPED_INSUFFICIENT_CASH"
                orders_out.at[idx, "actual_exec_date"] = trade_date
                orders_out.at[idx, "exec_price"] = open_px
                orders_out.at[idx, "reason"] = f"Insufficient cash after fee rounding ({account.cash:.2f})"
                orders_out.at[idx, "updated_at"] = ts
                continue

            account.cash = max(0.0, account.cash - total_cost)
            account.cumulative_fees += fee

            if code in positions:
                pos = positions[code]
                new_sh = pos.shares + exec_sh
                pos.avg_cost = (pos.shares * pos.avg_cost + total_cost) / new_sh
                pos.shares = new_sh
                pos.buy_today_shares += exec_sh
                pos.last_price = open_px
            else:
                positions[code] = Position(
                    code=code,
                    name=name,
                    industry=ind_map.get(code, "其他"),
                    shares=exec_sh,
                    buy_today_shares=exec_sh,
                    avg_cost=total_cost / exec_sh,
                    last_price=open_px,
                    market_value=exec_sh * open_px,
                    weight=0.0,
                    unrealized_pnl=0.0,
                    unrealized_pnl_pct=0.0,
                    entry_date=trade_date,
                    last_update_date=trade_date,
                    in_csi500=True,
                )

            trade_seq += 1
            status = "FILLED" if exec_sh == req_shares else "PARTIAL_FILLED"
            reason = (
                "Executed at raw open"
                if status == "FILLED"
                else f"Reduced from {req_shares} to {exec_sh} due to open price/cash limit (open={open_px:.2f} vs ref={float(orders_out.at[idx, 'limit_price_ref']):.2f})"
            )
            orders_out.at[idx, "actual_exec_date"] = trade_date
            orders_out.at[idx, "exec_shares"] = exec_sh
            orders_out.at[idx, "exec_price"] = open_px
            orders_out.at[idx, "exec_amount"] = gross_amt
            orders_out.at[idx, "actual_fee"] = fee
            orders_out.at[idx, "status"] = status
            orders_out.at[idx, "reason"] = reason
            orders_out.at[idx, "record_type"] = o_rec_type
            orders_out.at[idx, "updated_at"] = ts

            new_trades.append({
                "trade_id": f"TRD_{trade_date.replace('-', '')}_{trade_seq:04d}",
                "order_id": str(orders_out.at[idx, "order_id"]),
                "trade_date": trade_date,
                "signal_date": sig_date,
                "code": code,
                "name": name,
                "side": "BUY",
                "shares": exec_sh,
                "price": open_px,
                "gross_amount": gross_amt,
                "fee": fee,
                "net_cash_flow": -total_cost,
                "realized_pnl": 0.0,
                "reason": reason,
                "record_type": o_rec_type,
                "executed_at": ts,
            })

        account.last_exec_date = trade_date
        account.last_rebalance_date = trade_date
        account.pending_signal_date = None
        account.pending_execution_date = None
        account.pending_record_type = None

        trades_out = (
            pd.concat([trades_df, pd.DataFrame(new_trades, columns=TRADES_COLUMNS)], ignore_index=True)
            if new_trades
            else trades_df
        )
        return orders_out, trades_out, True

    def _build_rebalance_orders(
        self,
        sig_df: pd.DataFrame,
        positions: Dict[str, Position],
        signal_date: str,
        scheduled_exec_date: str,
        record_type: str,
    ) -> pd.DataFrame:
        ts = now_bj_str()
        rows: List[Dict[str, object]] = []
        seq = 0
        tgt_map: Dict[str, pd.Series] = {str(r["code"]): r for _, r in sig_df.iterrows()}

        all_codes = sorted(set(positions.keys()) | set(tgt_map.keys()))
        for code in all_codes:
            cur_sh = positions[code].shares if code in positions else 0
            r = tgt_map.get(code)
            if r is None:
                tgt_sh = 0
                name = positions[code].name if code in positions else ""
                ref_px = positions[code].last_price if code in positions else 0.0
                reason = "Exited universe -> liquidate position"
            else:
                tgt_sh = int(r["target_shares"])
                name = str(r.get("name", "")) or (positions[code].name if code in positions else "")
                ref_px = float(r["ref_price"]) if pd.notna(r["ref_price"]) else (positions[code].last_price if code in positions else 0.0)
                reason = "Target weight rebalance" if bool(r.get("in_csi500", True)) else "Dropped from CSI 500 -> full exit"

            delta = tgt_sh - cur_sh
            if delta == 0:
                continue

            if delta < 0:
                # Full liquidation sells entire holding even if odd-lot; partial sells round to 100 lots
                sell_qty = cur_sh if tgt_sh == 0 else (abs(delta) // 100) * 100
                if sell_qty <= 0:
                    continue
                seq += 1
                est_amt = sell_qty * ref_px
                rows.append(Order(
                    order_id=f"ORD_{signal_date.replace('-', '')}_{seq:04d}_{code}",
                    signal_date=signal_date,
                    scheduled_exec_date=scheduled_exec_date,
                    actual_exec_date="",
                    code=code,
                    name=name,
                    side="SELL",
                    target_shares=sell_qty,
                    exec_shares=0,
                    limit_price_ref=ref_px,
                    exec_price=0.0,
                    est_amount=est_amt,
                    exec_amount=0.0,
                    est_fee=est_amt * _sell_fee_rate(signal_date, self.cfg),
                    actual_fee=0.0,
                    status="PENDING",
                    reason=reason,
                    record_type=record_type,
                    created_at=ts,
                    updated_at=ts,
                ).to_dict())
            else:
                buy_qty = (delta // 100) * 100
                min_lot = 200 if (code.startswith("sh.688") and cur_sh == 0) else 100
                if buy_qty < min_lot:
                    continue
                seq += 1
                est_amt = buy_qty * ref_px
                rows.append(Order(
                    order_id=f"ORD_{signal_date.replace('-', '')}_{seq:04d}_{code}",
                    signal_date=signal_date,
                    scheduled_exec_date=scheduled_exec_date,
                    actual_exec_date="",
                    code=code,
                    name=name,
                    side="BUY",
                    target_shares=buy_qty,
                    exec_shares=0,
                    limit_price_ref=ref_px,
                    exec_price=0.0,
                    est_amount=est_amt,
                    exec_amount=0.0,
                    est_fee=est_amt * self.cfg.buy_fee_rate,
                    actual_fee=0.0,
                    status="PENDING",
                    reason=reason,
                    record_type=record_type,
                    created_at=ts,
                    updated_at=ts,
                ).to_dict())

        df = pd.DataFrame(rows, columns=ORDERS_COLUMNS) if rows else pd.DataFrame(columns=ORDERS_COLUMNS)
        if not df.empty:
            df = df.sort_values(["side", "est_amount", "code"], ascending=[False, False, True]).reset_index(drop=True)
        return df

    def step_trading_day(
        self,
        trade_date: str,
        record_type: str = RECORD_TYPE_FORWARD,
        allow_incomplete_replay: bool = False,
        force_no_signal: bool = False,
        simulate_abort_after_account: bool = False,
    ) -> str:
        """Process one trading day: corporate actions -> open order matching -> EOD MTM -> rebalance check."""
        account = self.store.load_account()
        daily_nav_df = self.store.load_daily_nav_df()

        # Idempotent guard: already processed this trade_date
        if (account.last_valuation_date and trade_date <= account.last_valuation_date) or (
            not daily_nav_df.empty and trade_date in set(daily_nav_df["date"].astype(str).tolist())
        ):
            return "SKIPPED_ALREADY_PROCESSED"

        cal_dates = self.market.get_trading_calendar()
        if trade_date not in cal_dates:
            raise MarketDataMissingError(f"Trade date {trade_date} not in market trading calendar")

        positions = self.store.load_positions()
        orders_df = self.store.load_orders_df()
        trades_df = self.store.load_trades_df()
        signals_df = self.store.load_signals_df()
        pos_hist_df = self.store.load_positions_history_df()

        # Benchmark base close anchoring (on 2026-11-24 anchor close)
        h_map = self.market.get_h00905_close_map()
        i_map = self.market.get_000905_close_map()
        if account.bench_h00905_base_close is None and ANCHOR_SIGNAL_DATE in h_map:
            account.bench_h00905_base_close = h_map[ANCHOR_SIGNAL_DATE]
        if account.bench_000905_base_close is None and ANCHOR_SIGNAL_DATE in i_map:
            account.bench_000905_base_close = i_map[ANCHOR_SIGNAL_DATE]

        prev_equity = float(account.total_equity)
        prev_h_nav = account.bench_h00905_nav if account.bench_h00905_nav is not None else 1.0

        # Reset intraday buy_today_shares at start of new trading day
        if account.last_exec_date != trade_date:
            for pos in positions.values():
                pos.buy_today_shares = 0

        # 1. Corporate actions at ex-dividend open
        corp_cash = self._apply_corporate_actions(trade_date, account, positions)

        # 2. Match due PENDING orders at raw open
        orders_df, trades_df, rebalance_executed = self._execute_open_orders_for_date(
            trade_date=trade_date,
            record_type=record_type,
            account=account,
            positions=positions,
            orders_df=orders_df,
            trades_df=trades_df,
        )

        # 3. End-of-day mark-to-market valuation for ALL held stocks (including dropped-out stocks)
        csi_set = self._current_csi500_set(trade_date)
        stock_mv = 0.0
        for code, pos in positions.items():
            if not self.market.has_bar(code):
                raise MarketDataMissingError(f"Missing daily bar file for held stock {code} on {trade_date}")
            bar = self.market.get_stock_day_row(code, trade_date)
            if bar is not None and int(bar["tradestatus"]) == 1 and np.isfinite(bar["close"]) and bar["close"] > 0:
                pos.last_price = float(bar["close"])
            elif pos.last_price <= 0 or not np.isfinite(pos.last_price):
                raise MarketDataMissingError(f"No valid close price or prior price for held stock {code} on {trade_date}")
            pos.market_value = pos.shares * pos.last_price
            pos.last_update_date = trade_date
            if csi_set is not None:
                pos.in_csi500 = code in csi_set
            stock_mv += pos.market_value

        total_equity = account.cash + stock_mv
        for pos in positions.values():
            pos.weight = (pos.market_value / total_equity) if total_equity > 0 else 0.0
            cost_val = pos.shares * pos.avg_cost
            pos.unrealized_pnl = pos.market_value - cost_val
            pos.unrealized_pnl_pct = (pos.unrealized_pnl / cost_val) if cost_val > 0 else 0.0

        account.stock_market_value = stock_mv
        account.total_equity = total_equity
        account.nav = total_equity / account.initial_capital
        account.last_valuation_date = trade_date

        daily_ret = (total_equity / prev_equity - 1.0) if prev_equity > 0 else 0.0

        # Primary benchmark H00905 (never substitute 000905!)
        data_status = DATA_STATUS_OK
        h_close = h_map.get(trade_date)
        if account.bench_h00905_base_close is not None and h_close is not None:
            b_h_nav = float(h_close) / float(account.bench_h00905_base_close)
            b_h_ret = (b_h_nav / prev_h_nav - 1.0) if (account.bench_h00905_nav is not None and prev_h_nav > 0) else (b_h_nav - 1.0)
            rel_nav = account.nav / b_h_nav
            cum_ex = rel_nav - 1.0
            account.bench_h00905_nav = b_h_nav
        else:
            b_h_nav = float("nan")
            b_h_ret = float("nan")
            rel_nav = float("nan")
            cum_ex = float("nan")
            account.bench_h00905_nav = None
            data_status = DATA_STATUS_BENCH_H00905_MISSING

        i_close = i_map.get(trade_date)
        if account.bench_000905_base_close is not None and i_close is not None:
            b_0_nav = float(i_close) / float(account.bench_000905_base_close)
            account.bench_000905_nav = b_0_nav
        else:
            b_0_nav = float("nan")

        # 4. Check biweekly rebalance trigger after close of trade_date
        is_rebal = is_biweekly_signal_date(trade_date, cal_dates, account.anchor_signal_date, REBALANCE_PERIOD_TRADING_DAYS)
        if is_rebal and not force_no_signal and account.last_signal_date != trade_date:
            idx_t = cal_dates.index(trade_date)
            sched_exec = cal_dates[idx_t + 1] if (idx_t + 1 < len(cal_dates)) else _next_weekday_str(trade_date)

            can_rebal_sig = self.market.has_members_snapshot(trade_date)
            if can_rebal_sig:
                try:
                    sig_gen = self._get_signal_generator()
                    new_sig_df, new_ema = sig_gen(
                        self.market,
                        trade_date,
                        sched_exec,
                        total_equity,
                        dict(account.ema_scores),
                        sorted(positions.keys()),
                        record_type,
                    )
                    new_orders_df = self._build_rebalance_orders(
                        sig_df=new_sig_df,
                        positions=positions,
                        signal_date=trade_date,
                        scheduled_exec_date=sched_exec,
                        record_type=record_type,
                    )
                    account.ema_scores = new_ema
                    account.last_signal_date = trade_date
                    account.pending_signal_date = trade_date
                    account.pending_execution_date = sched_exec
                    account.pending_record_type = record_type
                    signals_df = pd.concat([signals_df, new_sig_df], ignore_index=True)
                    if not new_orders_df.empty:
                        orders_df = pd.concat([orders_df, new_orders_df], ignore_index=True)
                except MarketDataMissingError:
                    if not allow_incomplete_replay:
                        raise
                    data_status = DATA_STATUS_INCOMPLETE_REPLAY_FIXED
            else:
                if not allow_incomplete_replay:
                    raise MarketDataMissingError(f"Missing PIT CSI 500 members snapshot on rebalance signal date {trade_date}")
                data_status = DATA_STATUS_INCOMPLETE_REPLAY_FIXED

        account.next_rebalance_date = compute_next_rebalance_date(trade_date, cal_dates, account.anchor_signal_date, REBALANCE_PERIOD_TRADING_DAYS)
        ts = now_bj_str()
        account.last_successful_run_time = ts

        nav_row = {
            "date": trade_date,
            "total_equity": total_equity,
            "cash": account.cash,
            "stock_market_value": stock_mv,
            "holdings_count": len(positions),
            "stock_exposure": (stock_mv / total_equity) if total_equity > 0 else 0.0,
            "daily_return": daily_ret,
            "bench_h00905_return": b_h_ret,
            "nav": account.nav,
            "bench_h00905_nav": b_h_nav,
            "relative_nav": rel_nav,
            "cumulative_excess": cum_ex,
            "bench_000905_close": float(i_close) if i_close is not None else float("nan"),
            "bench_000905_nav": b_0_nav,
            "cumulative_fees": account.cumulative_fees,
            "corporate_action_cash": corp_cash,
            "is_rebalance_day": bool(is_rebal),
            "rebalance_executed": bool(rebalance_executed),
            "data_status": data_status,
            "record_type": record_type,
            "updated_at": ts,
        }
        daily_nav_out = pd.concat([daily_nav_df, pd.DataFrame([nav_row])], ignore_index=True)

        snap_rows = [
            {
                "date": trade_date,
                "code": p.code,
                "name": p.name,
                "industry": p.industry,
                "shares": p.shares,
                "buy_today_shares": p.buy_today_shares,
                "avg_cost": p.avg_cost,
                "last_price": p.last_price,
                "market_value": p.market_value,
                "weight": p.weight,
                "in_csi500": p.in_csi500,
                "record_type": record_type,
            }
            for p in sorted(positions.values(), key=lambda x: (-x.weight, x.code))
        ]
        pos_hist_out = (
            pd.concat([pos_hist_df, pd.DataFrame(snap_rows, columns=POSITIONS_HISTORY_COLUMNS)], ignore_index=True)
            if snap_rows
            else pos_hist_df
        )

        self.store.commit_transaction(
            account=account,
            positions=positions,
            orders_df=orders_df,
            trades_df=trades_df,
            signals_df=signals_df,
            daily_nav_df=daily_nav_out,
            positions_history_df=pos_hist_out,
            simulate_abort_after_account=simulate_abort_after_account,
        )
        return f"PROCESSED_{data_status}"

    def replay_history(
        self,
        end_date: Optional[str] = None,
        allow_incomplete_replay: bool = True,
    ) -> List[Tuple[str, str]]:
        """Replay historical days from after 2026-11-24 up to end_date (or latest available day)."""
        if not self.store.exists():
            self.init_account()

        account = self.store.load_account()
        cal_dates = self.market.get_trading_calendar()
        target_end = end_date or cal_dates[-1]
        start_after = account.last_valuation_date or ANCHOR_SIGNAL_DATE
        todo = [d for d in cal_dates if start_after < d <= target_end]
        results: List[Tuple[str, str]] = []
        for d in todo:
            st = self.step_trading_day(
                trade_date=d,
                record_type=RECORD_TYPE_REPLAY,
                allow_incomplete_replay=allow_incomplete_replay,
            )
            results.append((d, st))

        self.store.append_run_log(
            command="replay",
            target_date=target_end,
            data_latest_date=cal_dates[-1] if cal_dates else "",
            status="SUCCESS" if results else "NO_OP",
            record_type=RECORD_TYPE_REPLAY,
            message=f"Replayed {len(results)} trading days up to {target_end}.",
        )
        return results

    def run_daily(
        self,
        target_date: Optional[str] = None,
        record_type: str = RECORD_TYPE_FORWARD,
        allow_incomplete_replay: bool = False,
    ) -> List[Tuple[str, str]]:
        """Update any unprocessed trading days up to target_date (strictly forward-marked)."""
        if not self.store.exists():
            self.init_account()
        account = self.store.load_account()
        cal_dates = self.market.get_trading_calendar()
        target_end = target_date or cal_dates[-1]
        start_after = account.last_valuation_date or ANCHOR_SIGNAL_DATE
        todo = [d for d in cal_dates if start_after < d <= target_end]
        results: List[Tuple[str, str]] = []
        for d in todo:
            st = self.step_trading_day(
                trade_date=d,
                record_type=record_type,
                allow_incomplete_replay=allow_incomplete_replay,
            )
            results.append((d, st))

        self.store.append_run_log(
            command="run-daily",
            target_date=target_end,
            data_latest_date=cal_dates[-1] if cal_dates else "",
            status="SUCCESS" if results else "IDEMPOTENT_SKIP",
            record_type=record_type,
            message=f"Processed {len(results)} trading days up to {target_end}.",
        )
        return results

    def generate_signal_only(
        self,
        signal_date: Optional[str] = None,
        record_type: str = RECORD_TYPE_FORWARD,
    ) -> int:
        """Explicit CLI command to generate rebalance signal & pending orders for signal_date."""
        account = self.store.load_account()
        cal_dates = self.market.get_trading_calendar()
        sdate = signal_date or cal_dates[-1]
        if account.last_signal_date == sdate:
            return 0
        if sdate not in cal_dates:
            raise MarketDataMissingError(f"Signal date {sdate} not in trading calendar")

        idx_t = cal_dates.index(sdate)
        sched_exec = cal_dates[idx_t + 1] if (idx_t + 1 < len(cal_dates)) else _next_weekday_str(sdate)
        positions = self.store.load_positions()
        orders_df = self.store.load_orders_df()
        signals_df = self.store.load_signals_df()

        sig_gen = self._get_signal_generator()
        new_sig_df, new_ema = sig_gen(
            self.market,
            sdate,
            sched_exec,
            account.total_equity,
            dict(account.ema_scores),
            sorted(positions.keys()),
            record_type,
        )
        new_orders_df = self._build_rebalance_orders(
            sig_df=new_sig_df,
            positions=positions,
            signal_date=sdate,
            scheduled_exec_date=sched_exec,
            record_type=record_type,
        )
        account.ema_scores = new_ema
        account.last_signal_date = sdate
        account.pending_signal_date = sdate
        account.pending_execution_date = sched_exec
        account.pending_record_type = record_type
        account.last_successful_run_time = now_bj_str()

        signals_df = pd.concat([signals_df, new_sig_df], ignore_index=True)
        if not new_orders_df.empty:
            orders_df = pd.concat([orders_df, new_orders_df], ignore_index=True)

        self.store.commit_transaction(
            account=account,
            positions=positions,
            orders_df=orders_df,
            signals_df=signals_df,
        )
        self.store.append_run_log(
            command="generate-signal",
            target_date=sdate,
            data_latest_date=cal_dates[-1],
            status="SUCCESS",
            record_type=record_type,
            message=f"Generated {len(new_orders_df)} rebalance orders for {sched_exec}.",
        )
        return len(new_orders_df)
