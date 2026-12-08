"""Comprehensive offline test suite for TS-T01A Paper Trading MVP (12 core checks)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.config import ExperimentConfig
from tscs_alpha.paper_trading import (
    ANCHOR_SIGNAL_DATE,
    DATA_STATUS_BENCH_H00905_MISSING,
    DATA_STATUS_INCOMPLETE_REPLAY_FIXED,
    INITIAL_CAPITAL,
    RECORD_TYPE_FORWARD,
    RECORD_TYPE_REPLAY,
    AccountState,
    LocalMarketStore,
    PaperAccountStore,
    PaperTradingEngine,
    Position,
    compute_next_rebalance_date,
    freeze_initial_plan_20261124,
    get_biweekly_signal_dates,
    is_biweekly_signal_date,
)
from tscs_alpha.paper_trading.schemas import ORDERS_COLUMNS, POSITIONS_HISTORY_COLUMNS, SIGNALS_COLUMNS, TRADES_COLUMNS


def _write_synthetic_market(
    mkt_dir: Path,
    dates: List[str],
    codes: List[str],
    include_h00905: bool = True,
    price_map: Dict[str, Dict[str, Dict[str, float]]] | None = None,
    dividends_map: Dict[str, List[Dict[str, object]]] | None = None,
    members_by_date: Dict[str, List[str]] | None = None,
) -> None:
    mkt_dir.mkdir(parents=True, exist_ok=True)
    (mkt_dir / "bars").mkdir(exist_ok=True)
    (mkt_dir / "members").mkdir(exist_ok=True)
    (mkt_dir / "dividends").mkdir(exist_ok=True)

    # Index 000905
    idx0 = pd.DataFrame({
        "date": dates,
        "open": [6000.0 + i * 10.0 for i in range(len(dates))],
        "high": [6050.0 + i * 10.0 for i in range(len(dates))],
        "low": [5950.0 + i * 10.0 for i in range(len(dates))],
        "close": [6000.0 + i * 10.0 for i in range(len(dates))],
        "volume": [1e9] * len(dates),
        "amount": [1e10] * len(dates),
        "pctChg": [0.1] * len(dates),
    })
    idx0.to_parquet(mkt_dir / "index_000905.parquet", index=False)

    if include_h00905:
        idxh = pd.DataFrame({
            "date": dates,
            "open": [8000.0 + i * 20.0 for i in range(len(dates))],
            "high": [8050.0 + i * 20.0 for i in range(len(dates))],
            "low": [7950.0 + i * 20.0 for i in range(len(dates))],
            "close": [8000.0 + i * 20.0 for i in range(len(dates))],
        })
        idxh.to_parquet(mkt_dir / "index_H00905.parquet", index=False)

    ind_df = pd.DataFrame({"code": codes, "industry": ["电子"] * len(codes)})
    ind_df.to_parquet(mkt_dir / "industry.parquet", index=False)

    if members_by_date is None:
        members_by_date = {ANCHOR_SIGNAL_DATE: codes}
    for sd, mcodes in members_by_date.items():
        pd.DataFrame({
            "updateDate": [sd] * len(mcodes),
            "code": mcodes,
            "code_name": [f"Stock_{c[-6:]}" for c in mcodes],
        }).to_parquet(mkt_dir / "members" / f"{sd}.parquet", index=False)

    for c in codes:
        rows = []
        prev_c = 10.0
        for i, d in enumerate(dates):
            ov = (price_map or {}).get(c, {}).get(d, {})
            op = ov.get("open", prev_c)
            cl = ov.get("close", op)
            hi = ov.get("high", max(op, cl))
            lo = ov.get("low", min(op, cl))
            pre = ov.get("preclose", prev_c)
            vol = ov.get("volume", 1_000_000.0)
            amt = ov.get("amount", vol * cl)
            tstat = ov.get("tradestatus", 1)
            isst = ov.get("isST", 0)
            hfq_o = ov.get("hfq_open", op)
            hfq_c = ov.get("hfq_close", cl)
            rows.append({
                "date": d,
                "code": c,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "preclose": pre,
                "volume": vol,
                "amount": amt,
                "turn": ov.get("turn", 2.0),
                "tradestatus": tstat,
                "pctChg": (cl / pre - 1.0) * 100.0 if pre > 0 else 0.0,
                "peTTM": ov.get("peTTM", 20.0),
                "pbMRQ": ov.get("pbMRQ", 2.0),
                "psTTM": 2.0,
                "isST": isst,
                "hfq_open": hfq_o,
                "hfq_high": hi,
                "hfq_low": lo,
                "hfq_close": hfq_c,
                "float_mv": ov.get("float_mv", 1e10),
            })
            if tstat == 1 and cl > 0:
                prev_c = ov.get("next_preclose", cl)
        pd.DataFrame(rows).to_parquet(mkt_dir / "bars" / f"{c}.parquet", index=False)

        div_rows = (dividends_map or {}).get(c, [])
        if div_rows:
            pd.DataFrame(div_rows).to_parquet(mkt_dir / "dividends" / f"{c}.parquet", index=False)
        else:
            pd.DataFrame(
                columns=["code", "dividOperateDate", "dividCashPsBeforeTax", "dividStocksPs", "dividReserveToStockPs"]
            ).to_parquet(mkt_dir / "dividends" / f"{c}.parquet", index=False)


def _seed_frozen_account(
    acc_dir: Path,
    mkt_dir: Path,
    plan_rows: List[Tuple[str, str, int, float]],
    dates: List[str],
    signal_gen=None,
) -> PaperTradingEngine:
    """Create an initialized account directly from custom plan_rows in a temp dir."""
    store = PaperAccountStore(acc_dir)
    store.ensure_initialized_dirs()
    market = LocalMarketStore(mkt_dir)
    cfg = ExperimentConfig()
    eng = PaperTradingEngine(PROJECT_ROOT, acc_dir, market, cfg=cfg, signal_generator=signal_gen)

    h_map = market.get_h00905_close_map()
    i_map = market.get_000905_close_map()
    acc = AccountState(
        cash=INITIAL_CAPITAL,
        total_equity=INITIAL_CAPITAL,
        bench_h00905_base_close=h_map.get(ANCHOR_SIGNAL_DATE),
        bench_h00905_nav=1.0 if ANCHOR_SIGNAL_DATE in h_map else None,
        bench_000905_base_close=i_map.get(ANCHOR_SIGNAL_DATE),
        bench_000905_nav=1.0 if ANCHOR_SIGNAL_DATE in i_map else None,
        last_signal_date=ANCHOR_SIGNAL_DATE,
        pending_signal_date=ANCHOR_SIGNAL_DATE,
        pending_execution_date=dates[dates.index(ANCHOR_SIGNAL_DATE) + 1],
        pending_record_type=RECORD_TYPE_REPLAY,
        ema_scores={c: float(len(plan_rows) - i) for i, (c, _, _, _) in enumerate(plan_rows)},
    )
    orders = []
    for i, (code, name, sh, px) in enumerate(plan_rows, start=1):
        orders.append({
            "order_id": f"ORD_INIT_{i:03d}_{code}",
            "signal_date": ANCHOR_SIGNAL_DATE,
            "scheduled_exec_date": acc.pending_execution_date,
            "actual_exec_date": "",
            "code": code,
            "name": name,
            "side": "BUY",
            "target_shares": sh,
            "exec_shares": 0,
            "limit_price_ref": px,
            "exec_price": 0.0,
            "est_amount": sh * px,
            "exec_amount": 0.0,
            "est_fee": sh * px * cfg.buy_fee_rate,
            "actual_fee": 0.0,
            "status": "PENDING",
            "reason": "test_init",
            "record_type": RECORD_TYPE_REPLAY,
            "created_at": "2026-11-24 16:00:00",
            "updated_at": "2026-11-24 16:00:00",
        })
    store.commit_transaction(
        account=acc,
        positions={},
        orders_df=pd.DataFrame(orders, columns=ORDERS_COLUMNS),
        trades_df=pd.DataFrame(columns=TRADES_COLUMNS),
        signals_df=pd.DataFrame(columns=SIGNALS_COLUMNS),
        daily_nav_df=pd.read_csv(store.daily_nav_path),
        positions_history_df=pd.DataFrame(columns=POSITIONS_HISTORY_COLUMNS),
        manifest={"strategy_version": "V1.0", "test_seed": True},
    )
    return eng


class TestPaperTradingMVP(unittest.TestCase):
    def test_01_initial_build_capital_conservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26"]
            codes = ["sh.600001", "sz.000001", "sh.688001"]
            _write_synthetic_market(root / "mkt", dates, codes)
            eng = _seed_frozen_account(
                root / "acc",
                root / "mkt",
                [("sh.600001", "A", 300_000, 10.0), ("sz.000001", "B", 300_000, 10.0), ("sh.688001", "C", 200_000, 10.0)],
                dates,
            )
            eng.step_trading_day("2026-11-25", record_type=RECORD_TYPE_REPLAY)
            acc = eng.store.load_account()
            pos = eng.store.load_positions()
            self.assertEqual(sum(p.shares for p in pos.values()), 800_000)
            self.assertAlmostEqual(acc.stock_market_value, 8_000_000.0, places=2)
            self.assertAlmostEqual(acc.cumulative_fees, 8_000.0, places=2)
            self.assertAlmostEqual(acc.cash, 10_000_000.0 - 8_000_000.0 - 8_000.0, places=2)
            self.assertAlmostEqual(acc.total_equity + acc.cumulative_fees, INITIAL_CAPITAL, places=2)

    def test_02_buy_sell_trades_and_cash_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26"]
            codes = ["sh.600001", "sz.000001"]
            pmap = {
                "sh.600001": {"2026-11-26": {"open": 12.0, "close": 12.0, "preclose": 10.0}},  # Note: sh.600001 is sell
                "sz.000001": {"2026-11-26": {"open": 10.5, "close": 10.5, "preclose": 10.0}},  # Non-limit buy open
            }
            _write_synthetic_market(root / "mkt", dates, codes, price_map=pmap)
            eng = _seed_frozen_account(
                root / "acc",
                root / "mkt",
                [("sh.600001", "A", 100_000, 10.0)],
                dates,
            )
            eng.step_trading_day("2026-11-25", record_type=RECORD_TYPE_REPLAY)
            # Queue sell of sh.600001 & buy of sz.000001 for 2026-11-26 open
            acc = eng.store.load_account()
            pos = eng.store.load_positions()
            orders = eng.store.load_orders_df()
            sell_buy = pd.DataFrame([
                {
                    "order_id": "ORD_S1", "signal_date": "2026-11-25", "scheduled_exec_date": "2026-11-26",
                    "actual_exec_date": "", "code": "sh.600001", "name": "A", "side": "SELL",
                    "target_shares": 100_000, "exec_shares": 0, "limit_price_ref": 10.0, "exec_price": 0.0,
                    "est_amount": 1_000_000.0, "exec_amount": 0.0, "est_fee": 1500.0, "actual_fee": 0.0,
                    "status": "PENDING", "reason": "exit", "record_type": RECORD_TYPE_FORWARD,
                    "created_at": "2026-11-25 15:30:00", "updated_at": "2026-11-25 15:30:00",
                },
                {
                    "order_id": "ORD_B1", "signal_date": "2026-11-25", "scheduled_exec_date": "2026-11-26",
                    "actual_exec_date": "", "code": "sz.000001", "name": "B", "side": "BUY",
                    "target_shares": 200_000, "exec_shares": 0, "limit_price_ref": 10.0, "exec_price": 0.0,
                    "est_amount": 2_000_000.0, "exec_amount": 0.0, "est_fee": 2000.0, "actual_fee": 0.0,
                    "status": "PENDING", "reason": "enter", "record_type": RECORD_TYPE_FORWARD,
                    "created_at": "2026-11-25 15:30:00", "updated_at": "2026-11-25 15:30:00",
                },
            ], columns=ORDERS_COLUMNS)
            eng.store.commit_transaction(account=acc, positions=pos, orders_df=pd.concat([orders, sell_buy], ignore_index=True))
            eng.step_trading_day("2026-11-26", record_type=RECORD_TYPE_FORWARD)

            acc2 = eng.store.load_account()
            pos2 = eng.store.load_positions()
            trades = eng.store.load_trades_df()
            self.assertNotIn("sh.600001", pos2)
            self.assertEqual(pos2["sz.000001"].shares, 200_000)
            # Sell proceeds 1.2M * (1 - 0.0015) = 1,198,200; Buy cost 2.1M * 1.001 = 2,102,100
            expected_cash = (10_000_000.0 - 1_001_000.0) + 1_198_200.0 - 2_102_100.0
            self.assertAlmostEqual(acc2.cash, expected_cash, places=2)
            self.assertEqual(len(trades), 3)

    def test_03_limits_lots_t_plus_1_and_cash_shortfall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = ["2026-11-23", "2026-11-24", "2026-11-25"]
            codes = ["sh.600001", "sh.600002", "sh.688001", "sz.000001", "sz.000002"]
            pmap = {
                "sh.600001": {"2026-11-25": {"open": 10.0, "close": 10.0, "tradestatus": 0, "volume": 0.0}},  # Suspended
                "sh.600002": {"2026-11-25": {"open": 11.0, "close": 11.0, "preclose": 10.0}},                # Limit-up 10%
                "sh.688001": {"2026-11-25": {"open": 10.0, "close": 10.0}},                                  # STAR valid 200 lots
                "sz.000001": {"2026-11-25": {"open": 100.0, "close": 100.0, "preclose": 100.0}},             # Big order -> cash reduction
                "sz.000002": {"2026-11-25": {"open": 10.0, "close": 10.0, "isST": 1}},                       # ST excluded
            }
            _write_synthetic_market(root / "mkt", dates, codes, price_map=pmap)
            eng = _seed_frozen_account(
                root / "acc",
                root / "mkt",
                [
                    ("sz.000001", "CashBig", 150_000, 100.0),  # Requests 15M > 10M cash -> deterministically scaled down!
                    ("sh.600001", "Susp", 1_000, 10.0),
                    ("sh.600002", "LimUp", 1_000, 10.0),
                    ("sh.688001", "StarSmall", 100, 10.0),    # <200 STAR minimum -> SKIPPED_MIN_LOT
                    ("sz.000002", "STStock", 1_000, 10.0),
                ],
                dates,
            )
            eng.step_trading_day("2026-11-25", record_type=RECORD_TYPE_REPLAY)
            orders = eng.store.load_orders_df().set_index("code")
            self.assertEqual(orders.loc["sh.600001", "status"], "SKIPPED_SUSPENDED")
            self.assertEqual(orders.loc["sh.600002", "status"], "SKIPPED_LIMIT_UP")
            self.assertEqual(orders.loc["sh.688001", "status"], "SKIPPED_MIN_LOT")
            self.assertEqual(orders.loc["sz.000002", "status"], "SKIPPED_ST")
            self.assertEqual(orders.loc["sz.000001", "status"], "PARTIAL_FILLED")

            # Verify T+1 restriction & limit-down sell block directly in open execution pass
            acc = eng.store.load_account()
            pos = eng.store.load_positions()
            # Pretend sh.600001 was already bought today (`buy_today_shares == shares`) and try selling on 2026-11-25
            pos["sh.600099"] = Position(
                code="sh.600099", name="SameDayBuy", industry="电子", shares=500, buy_today_shares=500,
                avg_cost=10.0, last_price=10.0, market_value=5000.0, weight=0.0, unrealized_pnl=0.0,
                unrealized_pnl_pct=0.0, entry_date="2026-11-25", last_update_date="2026-11-25",
            )
            # Also add bar for sh.600099 & limit-down sh.600098
            _write_synthetic_market(
                root / "mkt2",
                dates,
                ["sh.600099", "sh.600098"],
                price_map={"sh.600098": {"2026-11-25": {"open": 9.0, "close": 9.0, "preclose": 10.0}}},
            )
            eng.market = LocalMarketStore(root / "mkt2")
            pos["sh.600098"] = Position(
                code="sh.600098", name="LimDn", industry="电子", shares=500, buy_today_shares=0,
                avg_cost=10.0, last_price=10.0, market_value=5000.0, weight=0.0, unrealized_pnl=0.0,
                unrealized_pnl_pct=0.0, entry_date="2026-11-24", last_update_date="2026-11-24",
            )
            test_orders = pd.DataFrame([
                {
                    "order_id": "T1", "signal_date": "2026-11-24", "scheduled_exec_date": "2026-11-25",
                    "actual_exec_date": "", "code": "sh.600099", "name": "SameDayBuy", "side": "SELL",
                    "target_shares": 500, "exec_shares": 0, "limit_price_ref": 10.0, "exec_price": 0.0,
                    "est_amount": 5000.0, "exec_amount": 0.0, "est_fee": 7.5, "actual_fee": 0.0,
                    "status": "PENDING", "reason": "", "record_type": RECORD_TYPE_FORWARD,
                    "created_at": "", "updated_at": "",
                },
                {
                    "order_id": "LD1", "signal_date": "2026-11-24", "scheduled_exec_date": "2026-11-25",
                    "actual_exec_date": "", "code": "sh.600098", "name": "LimDn", "side": "SELL",
                    "target_shares": 500, "exec_shares": 0, "limit_price_ref": 10.0, "exec_price": 0.0,
                    "est_amount": 5000.0, "exec_amount": 0.0, "est_fee": 7.5, "actual_fee": 0.0,
                    "status": "PENDING", "reason": "", "record_type": RECORD_TYPE_FORWARD,
                    "created_at": "", "updated_at": "",
                },
            ], columns=ORDERS_COLUMNS)
            o_res, _, _ = eng._execute_open_orders_for_date("2026-11-25", RECORD_TYPE_FORWARD, acc, pos, test_orders, pd.DataFrame(columns=TRADES_COLUMNS))
            o_res = o_res.set_index("order_id")
            self.assertEqual(o_res.loc["T1", "status"], "SKIPPED_T_PLUS_1")
            self.assertEqual(o_res.loc["LD1", "status"], "SKIPPED_LIMIT_DOWN")

    def test_04_corporate_actions_no_double_counting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26"]
            codes = ["sh.600001"]
            # Ex-dividend date 2026-11-26: 1.0 RMB cash dividend + 1.0 bonus share per share -> theoretical ex-px = (22 - 1)/2 = 10.5
            pmap = {
                "sh.600001": {
                    "2026-11-24": {"open": 22.0, "close": 22.0, "preclose": 22.0},
                    "2026-11-25": {"open": 22.0, "close": 22.0, "preclose": 22.0},
                    "2026-11-26": {"open": 10.5, "close": 10.5, "preclose": 22.0},
                }
            }
            divs = {
                "sh.600001": [{
                    "code": "sh.600001",
                    "dividOperateDate": "2026-11-26",
                    "dividCashPsBeforeTax": 1.0,
                    "dividStocksPs": 0.5,
                    "dividReserveToStockPs": 0.5,
                }]
            }
            _write_synthetic_market(root / "mkt", dates, codes, price_map=pmap, dividends_map=divs)
            eng = _seed_frozen_account(root / "acc", root / "mkt", [("sh.600001", "DivCo", 100_000, 22.0)], dates)
            eng.step_trading_day("2026-11-25", record_type=RECORD_TYPE_REPLAY)
            eq_before = eng.store.load_account().total_equity

            eng.step_trading_day("2026-11-26", record_type=RECORD_TYPE_REPLAY)
            acc_after = eng.store.load_account()
            pos_after = eng.store.load_positions()["sh.600001"]
            nav_df = eng.store.load_daily_nav_df()

            self.assertEqual(pos_after.shares, 200_000)
            self.assertAlmostEqual(acc_after.cumulative_corp_action_cash, 100_000.0, places=2)
            # Zero net economic return on pure theoretical ex-dividend drop (100k*22 = 200k*10.5 + 100k cash)
            self.assertAlmostEqual(acc_after.total_equity, eq_before, places=2)
            self.assertAlmostEqual(float(nav_df.iloc[-1]["daily_return"]), 0.0, places=6)

    def test_05_biweekly_rebalance_calendar(self) -> None:
        cal = pd.bdate_range("2026-11-24", periods=35).strftime("%Y-%m-%d").tolist()
        sigs = get_biweekly_signal_dates(cal, ANCHOR_SIGNAL_DATE, 10)
        self.assertEqual(sigs[0], "2026-11-24")
        self.assertEqual(sigs[1], cal[10])  # 2026-12-08
        self.assertEqual(sigs[2], cal[20])  # 2026-12-22
        self.assertFalse(is_biweekly_signal_date(cal[9], cal))
        self.assertTrue(is_biweekly_signal_date(cal[10], cal))
        self.assertEqual(compute_next_rebalance_date(cal[5], cal), cal[10])
        self.assertEqual(compute_next_rebalance_date(cal[10], cal), cal[20])

    def test_06_ema_state_inheritance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = pd.bdate_range("2026-04-01", "2026-12-10").strftime("%Y-%m-%d").tolist()
            # Ensure anchor date exact inclusion
            self.assertIn("2026-11-24", dates)
            anchor_i = dates.index("2026-11-24")
            rebal_d = dates[anchor_i + 10]
            exec_d = dates[anchor_i + 11]

            codes = [f"sh.6000{i:02d}" for i in range(1, 21)]
            new_stock = "sz.000999"
            all_codes = codes + [new_stock]
            members = {
                ANCHOR_SIGNAL_DATE: codes,
                rebal_d: codes[1:] + [new_stock],
            }
            _write_synthetic_market(root / "mkt", dates, all_codes, members_by_date=members)

            from tscs_alpha.paper_trading.strategy_v1 import generate_v1_rebalance_signals, load_frozen_tscsnet_ensemble

            cfg = ExperimentConfig()
            models = load_frozen_tscsnet_ensemble(PROJECT_ROOT / "outputs" / "live_tscsnet_2025end.pt", cfg)
            market = LocalMarketStore(root / "mkt")
            prev_ema = {c: 2.0 for c in codes}
            sig_df, new_ema = generate_v1_rebalance_signals(
                market=market,
                models=models,
                cfg=cfg,
                signal_date=rebal_d,
                scheduled_exec_date=exec_d,
                total_capital=INITIAL_CAPITAL,
                prev_ema_scores=prev_ema,
                held_codes=codes,
            )
            sub_keep = sig_df[sig_df["code"] == codes[1]].iloc[0]
            self.assertAlmostEqual(float(sub_keep["ema_score"]), 0.5 * float(sub_keep["z_score"]) + 0.5 * 2.0, places=5)
            sub_new = sig_df[sig_df["code"] == new_stock].iloc[0]
            self.assertAlmostEqual(float(sub_new["ema_score"]), float(sub_new["z_score"]), places=5)
            sub_drop = sig_df[sig_df["code"] == codes[0]].iloc[0]
            self.assertFalse(bool(sub_drop["in_csi500"]))
            self.assertEqual(int(sub_drop["target_shares"]), 0)
            self.assertAlmostEqual(new_ema[codes[1]], float(sub_keep["ema_score"]), places=6)

    def test_07_idempotent_rerun_same_day(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = ["2026-11-23", "2026-11-24", "2026-11-25"]
            codes = ["sh.600001"]
            _write_synthetic_market(root / "mkt", dates, codes)
            eng = _seed_frozen_account(root / "acc", root / "mkt", [("sh.600001", "A", 10_000, 10.0)], dates)
            st1 = eng.step_trading_day("2026-11-25", record_type=RECORD_TYPE_FORWARD)
            st2 = eng.step_trading_day("2026-11-25", record_type=RECORD_TYPE_FORWARD)
            self.assertTrue(st1.startswith("PROCESSED_"))
            self.assertEqual(st2, "SKIPPED_ALREADY_PROCESSED")
            self.assertEqual(len(eng.store.load_daily_nav_df()), 1)
            self.assertEqual(len(eng.store.load_trades_df()), 1)

    def test_08_crash_recovery_atomic_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26"]
            codes = ["sh.600001"]
            pmap = {"sh.600001": {"2026-11-26": {"open": 12.0, "close": 12.0, "preclose": 10.0}}}
            _write_synthetic_market(root / "mkt", dates, codes, price_map=pmap)
            eng = _seed_frozen_account(root / "acc", root / "mkt", [("sh.600001", "A", 10_000, 10.0)], dates)
            eng.step_trading_day("2026-11-25", record_type=RECORD_TYPE_REPLAY)
            eq_day1 = eng.store.load_account().total_equity

            with self.assertRaises(RuntimeError):
                eng.step_trading_day("2026-11-26", record_type=RECORD_TYPE_FORWARD, simulate_abort_after_account=True)

            # Re-open store simulating process restart -> automatic rollback restores 2026-11-25 consistent state
            store2 = PaperAccountStore(root / "acc")
            acc2 = store2.load_account()
            nav2 = store2.load_daily_nav_df()
            self.assertEqual(acc2.last_valuation_date, "2026-11-25")
            self.assertAlmostEqual(acc2.total_equity, eq_day1, places=4)
            self.assertEqual(len(nav2), 1)

    def test_09_no_future_leakage_strict_cutoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = pd.bdate_range("2026-04-01", "2026-12-10").strftime("%Y-%m-%d").tolist()
            sig_d = "2026-11-24"
            exec_d = "2026-11-25"
            future_d = "2026-12-02"
            codes = [f"sh.6000{i:02d}" for i in range(1, 21)]
            pmap_a = {c: {future_d: {"open": 10.0, "close": 10.0}, exec_d: {"open": 10.0, "close": 10.0, "volume": 100.0}} for c in codes}
            # Mutate future close after sig_d and close/volume on exec_d
            pmap_b = {c: {future_d: {"open": 99.0, "close": 99.0, "peTTM": 999.0}, exec_d: {"open": 10.0, "close": 15.0, "volume": 9e9}} for c in codes}
            _write_synthetic_market(root / "mkt_a", dates, codes, price_map=pmap_a, members_by_date={sig_d: codes})
            _write_synthetic_market(root / "mkt_b", dates, codes, price_map=pmap_b, members_by_date={sig_d: codes})

            from tscs_alpha.paper_trading.strategy_v1 import generate_v1_rebalance_signals, load_frozen_tscsnet_ensemble

            cfg = ExperimentConfig()
            models = load_frozen_tscsnet_ensemble(PROJECT_ROOT / "outputs" / "live_tscsnet_2025end.pt", cfg)
            s_a, _ = generate_v1_rebalance_signals(LocalMarketStore(root / "mkt_a"), models, cfg, sig_d, exec_d, INITIAL_CAPITAL)
            s_b, _ = generate_v1_rebalance_signals(LocalMarketStore(root / "mkt_b"), models, cfg, sig_d, exec_d, INITIAL_CAPITAL)
            self.assertTrue(np.allclose(s_a["raw_score"].to_numpy(), s_b["raw_score"].to_numpy(), atol=1e-7))
            self.assertTrue((s_a["target_shares"].to_numpy() == s_b["target_shares"].to_numpy()).all())

            # Open execution on exec_d ignores exec_d close & volume
            plan = [(c, c, 1000, 10.0) for c in codes[:3]]
            eng_a = _seed_frozen_account(root / "acc_a", root / "mkt_a", plan, dates)
            eng_b = _seed_frozen_account(root / "acc_b", root / "mkt_b", plan, dates)
            eng_a.step_trading_day(exec_d, record_type=RECORD_TYPE_FORWARD)
            eng_b.step_trading_day(exec_d, record_type=RECORD_TYPE_FORWARD)
            self.assertAlmostEqual(eng_a.store.load_account().cash, eng_b.store.load_account().cash, places=6)
            self.assertTrue(
                (eng_a.store.load_trades_df()["shares"].to_numpy() == eng_b.store.load_trades_df()["shares"].to_numpy()).all()
            )

    def test_10_replay_reproducibility_and_record_type_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal = pd.bdate_range("2026-11-24", periods=13).strftime("%Y-%m-%d").tolist()
            codes = ["sh.600001", "sz.000001"]
            # Notice omit rebalance PIT snapshot on day 10 to also check incomplete-replay marking
            _write_synthetic_market(root / "mkt", cal, codes, members_by_date={ANCHOR_SIGNAL_DATE: codes})
            eng1 = _seed_frozen_account(root / "acc1", root / "mkt", [("sh.600001", "A", 10_000, 10.0)], cal)
            eng2 = _seed_frozen_account(root / "acc2", root / "mkt", [("sh.600001", "A", 10_000, 10.0)], cal)

            eng1.replay_history(end_date=cal[10], allow_incomplete_replay=True)
            eng2.replay_history(end_date=cal[10], allow_incomplete_replay=True)
            nav1 = eng1.store.load_daily_nav_df()
            nav2 = eng2.store.load_daily_nav_df()
            self.assertTrue(np.allclose(nav1["nav"].to_numpy(), nav2["nav"].to_numpy()))
            self.assertTrue((nav1["record_type"] == RECORD_TYPE_REPLAY).all())
            self.assertEqual(nav1.iloc[-1]["data_status"], DATA_STATUS_INCOMPLETE_REPLAY_FIXED)

            # Subsequent live step marks FORWARD_PAPER
            eng1.run_daily(target_date=cal[11], record_type=RECORD_TYPE_FORWARD)
            nav_after = eng1.store.load_daily_nav_df()
            self.assertEqual(nav_after.iloc[-1]["record_type"], RECORD_TYPE_FORWARD)

    def test_11_nav_initial_fee_and_h00905_strict_separation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dates = ["2026-11-24", "2026-11-25"]
            codes = ["sh.600001"]
            _write_synthetic_market(root / "mkt_no_h", dates, codes, include_h00905=False)
            eng = _seed_frozen_account(root / "acc", root / "mkt_no_h", [("sh.600001", "A", 500_000, 10.0)], dates)
            eng.step_trading_day("2026-11-25", record_type=RECORD_TYPE_REPLAY)
            nav_df = eng.store.load_daily_nav_df()
            acc = eng.store.load_account()

            # Flat open=close=10.0, initial fee 5,000 RMB lowers Day 1 NAV below 1.0
            self.assertAlmostEqual(acc.nav, (10_000_000.0 - 5_000.0) / 10_000_000.0, places=6)
            # H00905 missing -> MUST stay NaN and flag BENCH_H00905_MISSING (000905 stored separately)
            self.assertEqual(nav_df.iloc[0]["data_status"], DATA_STATUS_BENCH_H00905_MISSING)
            self.assertTrue(pd.isna(nav_df.iloc[0]["bench_h00905_nav"]))
            self.assertTrue(pd.notna(nav_df.iloc[0]["bench_000905_nav"]))

    def test_12_frozen_plan_20261124_and_multiperiod_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            res = freeze_initial_plan_20261124(PROJECT_ROOT, tmp_dir / "frozen_plan_20261124", force=True)
            self.assertEqual(res.held_count, 422)
            self.assertEqual(res.unallocated_count, 78)
            self.assertEqual(res.total_universe_count, 500)
            self.assertTrue(res.exact_shares_match)
            self.assertLess(res.max_score_diff, 1e-5)

            # End-to-end 12-day multi-period rebalance in synthetic market using real TS-CSNet inference
            dates = pd.bdate_range("2026-04-01", "2026-12-11").strftime("%Y-%m-%d").tolist()
            anchor_i = dates.index(ANCHOR_SIGNAL_DATE)
            rebal1 = dates[anchor_i + 10]
            codes = [f"sh.6000{i:02d}" for i in range(1, 21)]
            new_c = "sz.000888"
            members = {ANCHOR_SIGNAL_DATE: codes, rebal1: codes[2:] + [new_c]}
            _write_synthetic_market(tmp_dir / "mkt", dates, codes + [new_c], include_h00905=True, members_by_date=members)

            eng = _seed_frozen_account(
                tmp_dir / "acc_e2e",
                tmp_dir / "mkt",
                [(c, c, 10_000, 10.0) for c in codes[:10]],
                dates,
            )
            eng.replay_history(end_date=rebal1, allow_incomplete_replay=False)
            eng.run_daily(target_date=dates[anchor_i + 11], record_type=RECORD_TYPE_FORWARD)

            pos = eng.store.load_positions()
            nav = eng.store.load_daily_nav_df()
            self.assertEqual(len(nav), 11)
            # First 2 stocks dropped from CSI 500 on rebal1 and were liquidated at anchor_i+11 open
            self.assertNotIn(codes[0], pos)
            self.assertNotIn(codes[1], pos)
            # All 9 required files exist cleanly
            for fname in [
                "account.json", "positions.csv", "positions_history.csv", "orders.csv",
                "trades.csv", "signals.csv", "daily_nav.csv", "run_log.csv", "manifest.json",
            ]:
                self.assertTrue((tmp_dir / "acc_e2e" / fname).exists(), f"Missing {fname}")


if __name__ == "__main__":
    unittest.main()
