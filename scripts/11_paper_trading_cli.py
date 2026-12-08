"""Step 11: Unified offline CLI entrypoint for TS-T01A V1.0 Paper Trading MVP."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from tscs_alpha.paper_trading import (
    ANCHOR_SIGNAL_DATE,
    DATA_STATUS_DELAYED,
    LocalMarketStore,
    PaperAccountStore,
    PaperTradingEngine,
    RECORD_TYPE_FORWARD,
    RECORD_TYPE_REPLAY,
    freeze_initial_plan_20261124,
    validate_market_data,
)


def _build_engine(data_dir: Path, account_dir: Path) -> PaperTradingEngine:
    market = LocalMarketStore(data_dir, live_bootstrap_dir=PROJECT_ROOT / "data" / "live_202611")
    return PaperTradingEngine(project_root=PROJECT_ROOT, account_dir=account_dir, market_store=market)


def _print_status(account_dir: Path) -> None:
    store = PaperAccountStore(account_dir)
    if not store.exists():
        print(f"[STATUS] Paper account not initialized at {account_dir}")
        return
    acc = store.load_account()
    pos = store.load_positions()
    nav_df = store.load_daily_nav_df()
    orders_df = store.load_orders_df()
    trades_df = store.load_trades_df()

    pending_cnt = int((orders_df["status"].astype(str) == "PENDING").sum()) if not orders_df.empty else 0
    print("=== TS-T01A V1.0 Paper Trading Account Status ===")
    print(f"Strategy / Version          : {acc.strategy_name} ({acc.strategy_version})")
    print(f"Model Version               : {acc.model_version}")
    print(f"Anchor Signal Date          : {acc.anchor_signal_date}")
    print(f"Last Valuation Date         : {acc.last_valuation_date or 'NOT_YET_STARTED'}")
    print(f"Last Signal / Next Rebalance: {acc.last_signal_date} -> {acc.next_rebalance_date}")
    print(f"Pending Execution Date      : {acc.pending_execution_date or 'NONE'} ({pending_cnt} PENDING orders)")
    print(f"Total Equity (RMB)          : {acc.total_equity:,.2f}  (NAV={acc.nav:.6f})")
    print(f"Cash / Stock MV (RMB)       : {acc.cash:,.2f} / {acc.stock_market_value:,.2f}")
    print(f"Positions / Trades          : {len(pos)} held / {len(trades_df)} cumulative trades")
    print(f"Cumulative Fees / CorpCash  : {acc.cumulative_fees:,.2f} / {acc.cumulative_corp_action_cash:,.2f}")
    if acc.bench_h00905_nav is not None:
        rel = acc.nav / acc.bench_h00905_nav
        print(f"H00905 NAV / Relative       : {acc.bench_h00905_nav:.6f} / {rel:.6f} ({(rel - 1)*100:+.2f}%)")
    else:
        print("H00905 NAV / Relative       : MISSING (not fetched or base unavailable)")
    if not nav_df.empty:
        print(f"Recorded NAV Days           : {len(nav_df)} ({nav_df['date'].iloc[0]} .. {nav_df['date'].iloc[-1]})")
        print("Record Types Breakdown      :", nav_df["record_type"].value_counts().to_dict())
    print(f"Last Successful Run         : {acc.last_successful_run_time}")


def main() -> int:
    parser = argparse.ArgumentParser(description="TS-T01A V1.0 Paper Trading CLI (Offline Execution).")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "paper_market")
    parser.add_argument("--account-dir", type=Path, default=PROJECT_ROOT / "outputs" / "paper_trading" / "v1")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_frz = sub.add_parser("freeze", help="Freeze & verify 2026-11-24 original portfolio plan.")
    p_frz.add_argument("--force", action="store_true")

    p_init = sub.add_parser("init", help="Initialize V1.0 simulated account & pending initial orders.")
    p_init.add_argument("--force", action="store_true")

    p_rep = sub.add_parser("replay", help="Replay historical days from 2026-11-25 onward.")
    p_rep.add_argument("--end-date", type=str, default=None)
    p_rep.add_argument("--strict", action="store_true", help="Fail instead of marking incomplete fixed holdings if rebalance PIT missing.")

    p_upd = sub.add_parser("update-daily", help="Update up to specified date or latest available calendar date.")
    p_upd.add_argument("--date", type=str, default=None)

    p_sig = sub.add_parser("generate-signal", help="Generate rebalance signals & pending orders for signal date.")
    p_sig.add_argument("--date", type=str, default=None)

    p_exe = sub.add_parser("execute-orders", help="Execute due pending orders & mark-to-market on trade date.")
    p_exe.add_argument("--date", type=str, required=True)

    p_run = sub.add_parser("run-daily", help="Offline daily automation: validate data -> execute pending & EOD -> signal if due.")
    p_run.add_argument("--date", type=str, default=None)
    p_run.add_argument("--record-type", choices=[RECORD_TYPE_REPLAY, RECORD_TYPE_FORWARD], default=RECORD_TYPE_FORWARD)
    p_run.add_argument("--allow-incomplete", action="store_true")

    sub.add_parser("status", help="Display current V1.0 paper trading account status.")

    args = parser.parse_args()

    if args.cmd == "freeze":
        res = freeze_initial_plan_20261124(
            project_root=PROJECT_ROOT,
            frozen_dir=args.account_dir / "frozen_plan_20261124",
            force=args.force,
        )
        print(f"Frozen 2026-11-24 archive OK: held={res.held_count}, unallocated={res.unallocated_count}, "
              f"total={res.total_universe_count}, exact_shares={res.exact_shares_match}, max_score_diff={res.max_score_diff:.2e}")
        return 0

    if args.cmd == "init":
        eng = _build_engine(args.data_dir, args.account_dir)
        acc = eng.init_account(force=args.force)
        print(f"Initialized V1.0 account at {args.account_dir} | cash={acc.cash:,.2f} | pending_exec={acc.pending_execution_date}")
        return 0

    if args.cmd == "status":
        _print_status(args.account_dir)
        return 0

    eng = _build_engine(args.data_dir, args.account_dir)
    if not eng.store.exists():
        eng.init_account()

    if args.cmd == "replay":
        rep = validate_market_data(eng.market, eng.store.load_positions().keys(), ANCHOR_SIGNAL_DATE, args.end_date)
        if not rep.ok_for_replay:
            eng.store.append_run_log(
                command="replay",
                target_date=args.end_date or "",
                data_latest_date=rep.latest_000905_date or "",
                status=DATA_STATUS_DELAYED,
                record_type=RECORD_TYPE_REPLAY,
                message="; ".join(rep.summary_messages),
            )
            print("[BLOCKED] Market data insufficient for replay:")
            for m in rep.summary_messages:
                print(f"  - {m}")
            return 2
        res = eng.replay_history(end_date=args.end_date, allow_incomplete_replay=not args.strict)
        print(f"Replay completed: {len(res)} trading days processed.")
        for d, st in res:
            print(f"  {d}: {st}")
        _print_status(args.account_dir)
        return 0

    if args.cmd == "update-daily":
        res = eng.run_daily(target_date=args.date, record_type=RECORD_TYPE_FORWARD, allow_incomplete_replay=False)
        print(f"update-daily processed {len(res)} days.")
        for d, st in res:
            print(f"  {d}: {st}")
        return 0

    if args.cmd == "generate-signal":
        n_ord = eng.generate_signal_only(signal_date=args.date, record_type=RECORD_TYPE_FORWARD)
        print(f"Generated {n_ord} orders for signal date {args.date or 'latest'}.")
        return 0

    if args.cmd == "execute-orders":
        st = eng.step_trading_day(trade_date=args.date, record_type=RECORD_TYPE_FORWARD, allow_incomplete_replay=False)
        print(f"execute-orders {args.date}: {st}")
        return 0

    if args.cmd == "run-daily":
        rep = validate_market_data(eng.market, eng.store.load_positions().keys(), ANCHOR_SIGNAL_DATE, args.date)
        if not rep.ok_for_forward and not (args.allow_incomplete and rep.ok_for_replay):
            eng.store.append_run_log(
                command="run-daily",
                target_date=args.date or "",
                data_latest_date=rep.latest_000905_date or "",
                status=DATA_STATUS_DELAYED,
                record_type=args.record_type,
                message="; ".join(rep.summary_messages),
            )
            print(f"[{DATA_STATUS_DELAYED}] Local market data not ready; no simulated trades or NAV fabricated:")
            for m in rep.summary_messages:
                print(f"  - {m}")
            return 2

        res = eng.run_daily(
            target_date=args.date,
            record_type=args.record_type,
            allow_incomplete_replay=args.allow_incomplete,
        )
        print(f"run-daily finished: {len(res)} trading day(s) updated.")
        for d, st in res:
            print(f"  {d}: {st}")
        _print_status(args.account_dir)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
