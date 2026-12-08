"""Step 10: Strictly offline market data completeness & boundary validator for TS-T01A."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Set

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from tscs_alpha.paper_trading import (
    ANCHOR_SIGNAL_DATE,
    LocalMarketStore,
    PaperAccountStore,
    validate_market_data,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline integrity check for TS-T01A paper trading market data.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "paper_market")
    parser.add_argument("--account-dir", type=Path, default=PROJECT_ROOT / "outputs" / "paper_trading" / "v1")
    parser.add_argument("--as-of", type=str, default=None, help="Optional target end date YYYY-MM-DD.")
    parser.add_argument("--json", action="store_true", help="Print JSON report.")
    args = parser.parse_args()

    market = LocalMarketStore(args.data_dir, live_bootstrap_dir=PROJECT_ROOT / "data" / "live_202611")
    acc_store = PaperAccountStore(args.account_dir)

    req_codes: Set[str] = set()
    if acc_store.exists():
        req_codes.update(acc_store.load_positions().keys())
    frozen_plan = acc_store.frozen_dir / "frozen_plan_full.csv"
    if frozen_plan.exists():
        fdf = pd.read_csv(frozen_plan, dtype={"Code": str})
        req_codes.update(fdf["Code"].astype(str).tolist())

    report = validate_market_data(
        store=market,
        required_codes=sorted(req_codes),
        anchor_date=ANCHOR_SIGNAL_DATE,
        as_of_date=args.as_of,
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        print("=== TS-T01A Offline Market Data Validation ===")
        print(f"Latest 000905 date          : {report.latest_000905_date}")
        print(f"Latest H00905 date          : {report.latest_h00905_date}")
        print(f"Trading days > {ANCHOR_SIGNAL_DATE}   : {report.calendar_days_after_anchor}")
        print(f"H00905 complete coverage    : {report.h00905_covers_anchor_to_latest}")
        print(f"Rebalance signal dates      : {report.rebalance_signal_dates}")
        print(f"Missing member snapshots    : {report.missing_member_snapshots}")
        print(f"Missing bar files           : {len(report.missing_bar_codes)}")
        print(f"Stale bar files             : {len(report.stale_bar_codes)}")
        print(f"Missing dividend files      : {len(report.missing_dividend_codes)}")
        print(f"Ready for Replay            : {report.ok_for_replay}")
        print(f"Ready for Forward Trading   : {report.ok_for_forward}")
        print("Messages:")
        for m in report.summary_messages:
            print(f"  - {m}")

    return 0 if report.ok_for_forward else 2


if __name__ == "__main__":
    raise SystemExit(main())
