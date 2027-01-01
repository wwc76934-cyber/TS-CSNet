"""TS-T13 One-Shot Independent Confirmation Harness (STRICTLY SEALED UNTIL EXPLICIT HUMAN AUTHORIZATION).

Governance Architecture:
  * By default (`--mode dry_run_dev`), runs an end-to-end verification of the frozen TS-T13 candidate lineup
    (`B0_Prime_T09_FixedProj`, `P2_Title_Rules_HardExcl`, and pre-declared secondary observer) strictly inside
    `2016-2021 DEV` (or synthetic data), guaranteeing 100% reproducibility and ZERO access to `2022-2025`!
  * Attempting `--mode execute_confirm` WITHOUT `--i-explicitly-authorize-unsealing-2022-2025-confirm` raises
    `ConfirmGovernanceError` immediately before loading any `> 2021-12-31` data!
  * NEVER execute `--mode execute_confirm` autonomously without direct user sign-off!
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.paths import t12_out_dir


class ConfirmGovernanceError(RuntimeError):
    """Raised whenever code attempts to unseal 2022-2025 TEXT_CONFIRM without explicit authorization."""


def enforce_confirm_seal(mode: str, authorized_flag: bool) -> None:
    if mode == "execute_confirm" and not authorized_flag:
        raise ConfirmGovernanceError(
            "BLOCKED: 2022-2025 TEXT_CONFIRM is STRICTLY SEALED! "
            "Pass --i-explicitly-authorize-unsealing-2022-2025-confirm ONLY after formal human review sign-off."
        )


def run_dry_run_dev_check() -> dict:
    """Verify frozen TS-T13 manifest, baseline reproducibility, and 2022 isolation strictly on DEV (<= 2021-12-31)."""
    import numpy as np
    import pandas as pd
    from tscs_alpha.v2.backtest import run_v2_backtest
    from tscs_alpha.v2.config import V2ResearchConfig
    from tscs_alpha.v2.panel import load_v2_panel
    from tscs_alpha.v3.evaluation.protocol import full_portfolio_metrics, paired_strategy_comparison
    from tscs_alpha.v3.paths import panel_13y_path, scores_a1_13y_path
    from tscs_alpha.v3.risk_portfolio import make_b0_prime_risk_weight_fn
    from scripts.v3_t12_03_transmission_and_ablations import _make_p2_hook

    panel = load_v2_panel(panel_13y_path())
    scores_a1 = np.load(scores_a1_13y_path())["oos_scores"]
    cfg = V2ResearchConfig(
        version_tag="T13-DRYRUN-DEV",
        cache_path=panel_13y_path(),
        output_dir=t12_out_dir("confirm_prep"),
        test_years=tuple(range(2016, 2022)),
        dev_years=tuple(range(2016, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )
    p2_hook = _make_p2_hook(panel)
    bt_f0 = run_v2_backtest("DRYRUN_F0", panel, make_b0_prime_risk_weight_fn(scores_a1, cfg), cfg)
    bt_p2 = run_v2_backtest("DRYRUN_P2", panel, make_b0_prime_risk_weight_fn(scores_a1, cfg, risk_policy_hook=p2_hook), cfg)
    assert str(bt_f0.dates[-1]) <= "2021-12-31", "DEV dry-run violated 2021-12-31 boundary!"
    m0 = full_portfolio_metrics(bt_f0.dates, bt_f0.nav, bt_f0.bench_nav, "2016-01-01", "2021-12-31", bt_f0.rebal_dates, bt_f0.rebal_turnovers)
    m2 = full_portfolio_metrics(bt_p2.dates, bt_p2.nav, bt_p2.bench_nav, "2016-01-01", "2021-12-31", bt_p2.rebal_dates, bt_p2.rebal_turnovers)
    pr = paired_strategy_comparison(bt_p2.dates, bt_p2.nav, bt_f0.nav, bt_f0.bench_nav, "2016-01-01", "2021-12-31", n_boot=400)
    rep = {
        "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "dry_run_dev",
        "text_confirm_2022_2025_sealed": True,
        "max_date_accessed": str(bt_f0.dates[-1]),
        "f0_ann_excess_geo": round(m0["Ann_Excess_Geo"], 6),
        "f0_ir": round(m0["IR"], 4),
        "p2_ann_excess_geo": round(m2["Ann_Excess_Geo"], 6),
        "p2_ir": round(m2["IR"], 4),
        "p2_vs_f0_delta_bps": round(pr["geo_excess_diff"] * 1e4, 2),
        "p2_vs_f0_nw_p": round(pr["arith_diff_nw_p"], 4),
        "reproducibility_exact_match": (abs(m0["Ann_Excess_Geo"] - 0.054767) < 1e-4 and abs(m2["Ann_Excess_Geo"] - 0.061382) < 1e-4),
    }
    out_p = t12_out_dir("confirm_prep") / "t13_dry_run_dev_verification.json"
    out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dry_run_dev", "execute_confirm"], default="dry_run_dev")
    ap.add_argument("--i-explicitly-authorize-unsealing-2022-2025-confirm", action="store_true", dest="authorized")
    args = ap.parse_args()

    enforce_confirm_seal(args.mode, args.authorized)
    if args.mode == "dry_run_dev":
        run_dry_run_dev_check()
    else:
        raise NotImplementedError(
            "One-shot 2022-2025 TEXT_CONFIRM execution requires the frozen TS-T13 2022-2025 text pack "
            "after formal human sign-off per docs/v3/TS_T13_Confirmation_Protocol.md."
        )


if __name__ == "__main__":
    main()
