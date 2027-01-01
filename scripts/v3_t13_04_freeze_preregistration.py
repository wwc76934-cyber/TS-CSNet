"""TS-T13-D: Freeze Final Pre-Registered Confirmation Manifest (STRICTLY BEFORE UNSEALING 2022-2025).

Generates `outputs/v3_research/t13/preregistration/t13_final_manifest.json` with exact SHA-256
fingerprints of all physically isolated inputs, frozen strategy specs, seeds, 7 formal gates,
and pre-registered R1-R12 overall acceptance criteria.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v3_t13_confirm_runner import (
    FORMAL_PLACEBO_SEEDS,
    SUPP_MATCHED_SEEDS_20,
    SUPP_RANDOM_SEEDS_200,
)
from tscs_alpha.v3.paths import t13_data_dir, t13_out_dir


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def main() -> None:
    out_dir = t13_out_dir("preregistration")
    conf_d = t13_data_dir("confirm")
    dev_d = t13_data_dir("dev")
    obs26_d = t13_data_dir("observed_2026")

    input_files = {
        "confirm_panel": conf_d / "panel_confirm_2015_2025.npz",
        "confirm_scores_a1": conf_d / "scores_a1_confirm_2015_2025.npz",
        "confirm_cninfo_raw": conf_d / "cninfo_risk_raw_confirm_2015_2025.parquet",
        "dev_panel": dev_d / "panel_dev_2009_2021.npz",
        "dev_scores_a1": dev_d / "scores_a1_dev_2009_2021.npz",
        "dev_cninfo_raw": dev_d / "cninfo_risk_raw_dev_2010_2021.parquet",
        "observed_2026_panel": obs26_d / "panel_observed_2026.npz",
        "observed_2026_scores_a1": obs26_d / "scores_a1_observed_2026.npz",
        "p2_producer_code": ROOT / "tscs_alpha" / "v3" / "risk_portfolio" / "p2_producer.py",
        "confirm_runner_code": ROOT / "scripts" / "v3_t13_confirm_runner.py",
        "audit_engine_code": ROOT / "tscs_alpha" / "v3" / "audit_engine.py",
        "turnover_opt_code": ROOT / "tscs_alpha" / "v3" / "portfolio" / "turnover_opt.py",
        "risk_analyzer_code": ROOT / "tscs_alpha" / "v3" / "event_risk" / "risk_analyzer.py",
    }
    fingerprints = {}
    for k, p in input_files.items():
        if not p.exists():
            raise FileNotFoundError(f"Required frozen input missing: {p}")
        fingerprints[k] = {"path": str(p), "sha256": _sha256_file(p), "size_bytes": int(p.stat().st_size)}

    manifest = {
        "protocol_id": "TS-T13-FINAL-CONFIRM-V1.0",
        "frozen_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "git_branch": "ts/v3-t13-final-validation-and-release",
        "pre_commit_git_head": _git_head(),
        "t12_preregistration_commit": "680e1a1d651c1d7604f31c7e3ce41865970409e8",
        "t12_decision_commit": "8828af7378f4c3c329b1b693f935de92b7ccb4f7",
        "status": "READY_FOR_CONFIRMATION_AWAITING_EXPLICIT_HUMAN_AUTHORIZATION",
        "seal_status": {
            "text_confirm_2022_2025_sealed": True,
            "observed_2026_excluded_from_confirm": True,
            "gpu_cu_budget_for_t13": 0.0,
        },
        "strategies_frozen": {
            "S0": {
                "id": "S0_Frozen_V2",
                "version": "V2.0_Final",
                "role": "Historical version comparison",
                "params": {"ema_alpha": 0.50, "orth_strength": 0.35, "tilt_mode": "exp", "gamma": 1.5, "cap_mult": 6.0, "tail_drop_pct": 0.50, "ind_dev_cap": 0.015, "max_stock_weight": 0.030},
            },
            "S1": {
                "id": "S1_B0_Prime_T09_FixedProj",
                "version": "V3.0_Quant_Baseline",
                "role": "Primary frozen pure-quant control",
                "params": {"ema_alpha": 0.30, "hyst_buy_pct": 0.65, "hyst_sell_pct": 0.35, "ntr_rel": 0.20, "beta_method": "ewma_shrunk", "beta_halflife": 40.0, "beta_bounds": [0.95, 1.05], "beta_ctrl_mode": "hard_qp", "exact_ind_projection": True, "ind_dev_cap": 0.015, "max_stock_weight": 0.030},
            },
            "S2": {
                "id": "S2_P2_Title_Rules_HardExcl",
                "version": "V3.0_Primary_Confirm_Candidate",
                "role": "Sole formal promotion candidate (P2 deterministic risk increment on S1)",
                "risk_producer_version": "p2_standalone_pure_pit_v1.0",
                "risk_categories": ["fxts", "tbclts", "cqdq", "bcgz"],
                "dedup_mode": "severity_priority",
                "pit_rule": {"pipeline_mode": "close_only", "date_only_rule": "after_close"},
                "lookback_td": 20,
                "action": "HARD_EXCLUDE",
            },
        },
        "model_and_feature_version": {
            "model_architecture": "M5_TSCSNet (GRU32 + Static32 + GatedFusion + 2HeadCSAttn + FFN, 14,977 params)",
            "training_protocol": "3-seed (42/102/202) rolling 3y train + 24w val + strict < purge gap on PIT residual label (Ind+MV+Vol+Beta)",
            "feature_version": "F0_Full14 (6x20d seq + 8 PIT static)",
            "reproducibility_status": "MODEL_REPRODUCIBLE_EXACT (verified live on 2021 fold: max_abs_diff=0.0, val_res_ic=0.07007)",
        },
        "universe_and_benchmark": {
            "universe": "Dynamic PIT CSI 500 constituents (500/week, zero survivorship bias)",
            "benchmark_return": "H00905 (CSI 500 Total Return Index)",
            "internal_weight_proxy": "raw_float_mv_cap2 (2% capped circulating MV; official daily CSI weights unavailable)",
        },
        "evaluation_protocol": {
            "sample_boundary_confirm": ["2022-01-01", "2025-12-31"],
            "sample_nature": "Reused Historical Evaluation for Quant (S0/S1); First-Time Unsealed Confirmation for P2 Text Increment (S2 - S1)",
            "rebalance_calendar": "Biweekly stride=2 continuous parity from 2016-01-01 through 2025-12-31",
            "warmup_rule_primary": "Continuous Warm-Start (2015 Beta warmup + 2016-2021 EMA/Hysteresis/Holdings/NTR/20td P2 state carried seamlessly into 2022-01-04; NAV rebased to 1.0 at 2021-12-31 close)",
            "warmup_rule_sensitivity": "Cold-Start fresh cash initialized on 2022-01-04",
            "execution_rule_primary": "open_prev_w_open_exec (exact continuity with frozen V2/T07-T12)",
            "execution_rule_sensitivity": ["close_prev_w_open_exec", "close_preorder_100lot_open_exec", "close_prev_w_close_exec"],
            "fee_schedule_primary": {"buy": 0.0010, "sell_pre_20230828": 0.0020, "sell_post_20230828": 0.0015},
            "stress_fee_scenarios": ["1.5x_flat_22.5bp", "2.0x_flat_30bp", "flat_20bp"],
            "annualization_days": 242,
            "newey_west_lag": 10,
            "bootstrap_params": {"method": "moving_block_bootstrap", "block_len": 10, "n_boot": 1000, "seed": 202607},
        },
        "primary_hypothesis": {
            "id": "H-T13-Primary",
            "statement": "S2_P2_Title_Rules_HardExcl delivers independent, economically meaningful, risk-controlled net active improvement over frozen S1_B0_Prime_T09_FixedProj on 2022-2025.",
            "decision_thresholds_all_7_required": {
                "G1_ann_excess_diff": "> 0 bps",
                "G2_delta_ir": "> 0",
                "G3_nw_onesided_p": "< 0.05 (lag=10, H1: S2 - S1 > 0)",
                "G4_rel_maxdd": "S2 >= S1 (negative drawdown; less severe / not worse)",
                "G5_active_cvar5": "S2 >= S1 (negative 5% left tail; less severe / not worse)",
                "G6_turnover_diff": "Turnover(S2) - Turnover(S1) <= +0.30x",
                "G7_formal20_placebo": "(1 + n_ge) / (1 + 20) < 0.05 on matched equal-count random exclusions (seeds 7001..7020)",
            },
            "allowed_verdicts": ["PASS", "NOT_CONFIRMED", "INVALIDATED"],
        },
        "placebo_design": {
            "formal_20_seeds": list(FORMAL_PLACEBO_SEEDS),
            "supplementary_200_random_seeds": [int(SUPP_RANDOM_SEEDS_200[0]), int(SUPP_RANDOM_SEEDS_200[-1]), len(SUPP_RANDOM_SEEDS_200)],
            "supplementary_matched_types": ["same_industry", "same_cap_liq", "same_a1_score", "matched_held_status", "turnover_matched", "persistent_event_level"],
            "supplementary_matched_seeds": list(SUPP_MATCHED_SEEDS_20),
        },
        "preregistered_r1_r12_acceptance_matrix": {
            "R1_Data_Credibility": "0 survivorship/future-universe violations; PIT industry verified; >=99.5% universe/CNINFO coverage; proxies disclosed",
            "R2_Temporal_Causality": "0 purge-gap violations; 0 feature/label/P2 lookahead; 50x future-price perturbation invariant",
            "R3_Model_Reproducibility": "Live fold retraining Pearson >= 0.99 vs cache (MODEL_REPRODUCIBLE_EXACT)",
            "R4_Alpha_Predictive_Power": "PASS: full & 2022-2025 A1 OOS biweekly RankIC > 3.0% & ICIR > 1.0; CONDITIONAL: > 1.5%; FAIL: <= 1.5%",
            "R5_Portfolio_Economic_Value": "PASS: 2016-2025 net excess >= 2.5% & IR >= 0.60 AND 2022-2025 net excess >= 1.0% & IR >= 0.25; CONDITIONAL: positive in both below target; FAIL: negative in 2022-2025",
            "R6_Cross_Period_Stability": "PASS: yearly win rate >= 70% full & >= 50% in 2022-2025, LOYO all > 0, ex-Top5 stocks > 0",
            "R7_Risk_Control": "PASS: ex-post Beta in [0.93, 1.07], TE <= 6.0%, Rel MaxDD >= -12%, 0 hard risk exclusion target leakage",
            "R8_Execution_Realism_Capacity": "PASS: turnover <= 5.0x, conservation < 1e-8, net positive under 1.5x cost & 100-lot pre-order & 10M RMB ADV < 2%",
            "R9_Statistical_Credibility": "PASS: full-period HAC p < 0.05 AND P2 passes all 7 confirm gates; CONDITIONAL: full-period valid but P2 NOT_CONFIRMED",
            "R10_Engineering_Integrity": "PASS: standalone P2, physical isolation, immutable archive, 100% unit tests passing, reproducible CLI",
            "R11_Forward_Paper_Trading": "PASS: live retrainable model, idempotent multi-account append-only hash-chained ledger, daily/rebal reports verified",
            "R12_Financial_Text_Research": "PASS: PIT multi-source corpus, contamination controls, honest attribution of negative LLM vs deterministic P2 results",
        },
        "input_fingerprints": fingerprints,
        "output_schema_required_files": [
            "run_input_fingerprint.json",
            "primary_daily_nav.csv",
            "full_continuous_daily_nav.csv",
            "s2_risk_triggers_audit.csv",
            "rebal_weights_archive.json",
            "stress_and_sensitivity.csv",
            "placebo_20_formal.csv",
            "placebos_all_results.csv",
            "yearly_comparison.csv",
            "final_verdict.json",
            "archive_sha256_manifest.json",
        ],
    }

    out_p = out_dir / "t13_final_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Frozen pre-registration manifest written to {out_p} (SHA-256={_sha256_file(out_p)[:16]})")


if __name__ == "__main__":
    main()
