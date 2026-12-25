"""TS-T07-H: Final Candidate Comparison (B0, B0-Clean, B0-Efficient, B0-Risk, B0-Prime),
Comprehensive Paired Statistical Synthesis, and True Forward Paper Trading Initialization.

Strict Rules:
  * B0-Prime is selected strictly from DEV (2013-2021) evidence, parameter stability, cost stress,
    and risk robustness — NEVER curve-fit on 2022-2025 or 2026!
  * Initializes isolated FORWARD_PAPER_V3 ledgers under outputs/paper_trading/v3_forward/
    WITHOUT modifying outputs/paper_trading/v1/ or v2/ and WITHOUT claiming any forward trade occurred.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v2 import V2ResearchConfig, get_oos_rebalance_indices_v2, load_v2_panel, run_v2_backtest
from tscs_alpha.v2.portfolio import compute_base_weights, make_soft_tilt_v2_weight_fn
from tscs_alpha.v3.evaluation.metrics import perf_slice
from tscs_alpha.v3.evaluation.protocol import full_portfolio_metrics, paired_strategy_comparison
from tscs_alpha.v3.experiments.forward_paper import ForwardPaperLedger
from tscs_alpha.v3.paths import (
    panel_13y_path,
    panel_2026_path,
    scores_a1_13y_path,
    scores_a1_2026_path,
    t07_out_dir,
)
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    t0 = time.time()
    out_dir = t07_out_dir("decisions")
    panel = load_v2_panel(panel_13y_path())
    panel26 = load_v2_panel(panel_2026_path())
    scores = np.load(scores_a1_13y_path())["oos_scores"]
    scores26 = np.load(scores_a1_2026_path())["oos_scores"]

    cfg = V2ResearchConfig(
        version_tag="T07-H",
        cache_path=panel_13y_path(),
        output_dir=out_dir,
        test_years=tuple(range(2013, 2026)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )
    cfg26 = replace(cfg, cache_path=panel_2026_path(), test_years=(2026,))

    # Inspect T07-C and T07-D DEV results to construct transparent, evidence-based candidates!
    # Candidates strictly defined from DEV-verified single mechanisms:
    #   1. B0            : Frozen V2.0 verbatim
    #   2. B0-Clean      : V2.0 + exact simplex/industry <=1.50% projection
    #   3. B0-Efficient  : DEV-selected turnover-efficient mechanism (EMA 0.30 + Rank Hysteresis 35/65 + Relative NTR 20%)
    #   4. B0-Risk       : DEV-selected Beta risk control (EWMA Beta + Soft/Hard Band [0.95, 1.05])
    #   5. B0-Prime-Cand1: Combined Efficient + Soft Beta Band [0.95, 1.05] (low turnover + controlled Beta)
    #   6. B0-Prime-Cand2: Combined EMA 0.30 + Hyst 35/65 + Hard EWMA Beta Band [0.96, 1.04]
    candidates: List[Tuple[str, Dict[str, Any], Any]] = [
        (
            "B0_Frozen_V2",
            {"type": "frozen_v2", "ema_alpha": 0.50, "tail_drop_pct": 0.50, "orth": 0.35, "ind_cap": 0.015, "exact_ind": False},
            lambda s, c: make_soft_tilt_v2_weight_fn(
                s, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
                orth_strength=0.35, tilt_mode="exp", gamma=1.5, cap_mult=6.0, tail_drop_pct=0.50,
                ind_dev_cap=0.015, max_stock_weight=0.030, apply_max_cap=True,
            ),
        ),
        (
            "B0_Clean",
            {"type": "b0_clean", "ema_alpha": 0.50, "tail_drop_pct": 0.50, "orth": 0.35, "ind_cap": 0.015, "exact_ind": True},
            lambda s, c: make_t07_portfolio_weight_fn(s, c, exact_ind_projection=True),
        ),
        (
            "B0_Efficient",
            {"type": "b0_efficient_dev_qualified", "ema_alpha": 0.30, "hyst_buy_pct": 0.65, "hyst_sell_pct": 0.35, "ntr_rel": 0.0, "exact_ind": True},
            lambda s, c: make_t07_portfolio_weight_fn(
                s, c, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, exact_ind_projection=True
            ),
        ),
        (
            "B0_Efficient_Deep",
            {"type": "b0_efficient_deep_ntr", "ema_alpha": 0.30, "hyst_buy_pct": 0.65, "hyst_sell_pct": 0.35, "ntr_rel": 0.20, "exact_ind": True},
            lambda s, c: make_t07_portfolio_weight_fn(
                s, c, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20, ntr_trade_to_edge=True, exact_ind_projection=True
            ),
        ),
        (
            "B0_Risk",
            {"type": "b0_risk", "ema_alpha": 0.50, "tail_drop_pct": 0.50, "beta_method": "ewma_shrunk", "beta_bounds": [0.95, 1.05], "beta_ctrl_mode": "hard_qp", "exact_ind": True},
            lambda s, c: make_t07_portfolio_weight_fn(
                s, c, beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp", exact_ind_projection=True
            ),
        ),
        (
            "B0_Prime_A_Hyst_HardBeta",
            {"type": "b0_prime_cand", "ema_alpha": 0.50, "hyst_buy_pct": 0.65, "hyst_sell_pct": 0.35, "ntr_rel": 0.0, "beta_method": "ewma_shrunk", "beta_bounds": [0.95, 1.05], "beta_ctrl_mode": "hard_qp", "exact_ind": True},
            lambda s, c: make_t07_portfolio_weight_fn(
                s, c, ema_alpha=0.50, hyst_buy_pct=0.65, hyst_sell_pct=0.35,
                beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp", exact_ind_projection=True,
            ),
        ),
        (
            "B0_Prime_B_MildEff_HardBeta",
            {"type": "b0_prime_cand", "ema_alpha": 0.30, "hyst_buy_pct": 0.65, "hyst_sell_pct": 0.35, "ntr_rel": 0.0, "beta_method": "ewma_shrunk", "beta_bounds": [0.95, 1.05], "beta_ctrl_mode": "hard_qp", "exact_ind": True},
            lambda s, c: make_t07_portfolio_weight_fn(
                s, c, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35,
                beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp", exact_ind_projection=True,
            ),
        ),
        (
            "B0_Prime_C_DeepEff_HardBeta",
            {"type": "b0_prime_cand", "ema_alpha": 0.30, "hyst_buy_pct": 0.65, "hyst_sell_pct": 0.35, "ntr_rel": 0.20, "beta_method": "ewma_shrunk", "beta_bounds": [0.95, 1.05], "beta_ctrl_mode": "hard_qp", "exact_ind": True},
            lambda s, c: make_t07_portfolio_weight_fn(
                s, c, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20, ntr_trade_to_edge=True,
                beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp", exact_ind_projection=True,
            ),
        ),
    ]

    bt_base = run_v2_backtest("B0_Frozen_V2", panel, candidates[0][2](scores, cfg), cfg)
    d13 = np.asarray(bt_base.dates).astype(str)
    rebal = get_oos_rebalance_indices_v2(panel, cfg)

    rows, yearly_all, paired_all = [], [], {}
    nav_df = pd.DataFrame({"date": d13, "bench": bt_base.bench_nav})
    cfg_map = {name: cdict for name, cdict, _ in candidates}

    for name, cdict, builder in candidates:
        bt = bt_base if name == "B0_Frozen_V2" else run_v2_backtest(name, panel, builder(scores, cfg), cfg)
        bt_g = run_v2_backtest(f"{name}_0bp", panel, builder(scores, cfg), cfg, flat_single_side_fee=0.0)
        bt_20 = run_v2_backtest(f"{name}_20bp", panel, builder(scores, cfg), cfg, flat_single_side_fee=0.0020)
        bt_30 = run_v2_backtest(f"{name}_30bp", panel, builder(scores, cfg), cfg, flat_single_side_fee=0.0030)
        bt26 = run_v2_backtest(f"{name}_26", panel26, builder(scores26, cfg26), cfg26)
        d26 = np.asarray(bt26.dates).astype(str)
        nav_df[name] = bt.nav

        m_dev = full_portfolio_metrics(d13, bt.nav, bt.bench_nav, "2013-01-01", "2021-12-31", bt.rebal_dates, bt.rebal_turnovers, gross_nav=bt_g.nav)
        m_cnf = full_portfolio_metrics(d13, bt.nav, bt.bench_nav, "2022-01-01", "2025-12-31", bt.rebal_dates, bt.rebal_turnovers, gross_nav=bt_g.nav)
        m_ful = full_portfolio_metrics(d13, bt.nav, bt.bench_nav, "2013-01-01", "2025-12-31", bt.rebal_dates, bt.rebal_turnovers, gross_nav=bt_g.nav)
        m_25 = full_portfolio_metrics(d13, bt.nav, bt.bench_nav, "2025-01-01", "2025-12-31", bt.rebal_dates, bt.rebal_turnovers)
        m_26 = full_portfolio_metrics(d26, bt26.nav, bt26.bench_nav, "2026-01-01", "2026-11-23", bt26.rebal_dates, bt26.rebal_turnovers)
        m_s20_f = perf_slice(d13, bt_20.nav, bt_20.bench_nav, "2013-01-01", "2025-12-31")
        m_s30_f = perf_slice(d13, bt_30.nav, bt_30.bench_nav, "2013-01-01", "2025-12-31")
        m_s30_d = perf_slice(d13, bt_30.nav, bt_30.bench_nav, "2013-01-01", "2021-12-31")
        m_s30_c = perf_slice(d13, bt_30.nav, bt_30.bench_nav, "2022-01-01", "2025-12-31")

        p_dev = paired_strategy_comparison(d13, bt.nav, bt_base.nav, bt_base.bench_nav, "2013-01-01", "2021-12-31", n_boot=1200)
        p_cnf = paired_strategy_comparison(d13, bt.nav, bt_base.nav, bt_base.bench_nav, "2022-01-01", "2025-12-31", n_boot=1200)
        p_ful = paired_strategy_comparison(d13, bt.nav, bt_base.nav, bt_base.bench_nav, "2013-01-01", "2025-12-31", n_boot=1200)
        paired_all[name] = {"DEV": p_dev, "REUSED_2022_2025": p_cnf, "FULL": p_ful}

        # Yearly Beta RMSE vs 1.0 on DEV & FULL
        yb_dev = [perf_slice(d13, bt.nav, bt.bench_nav, f"{y}-01-01", f"{y}-12-31")["Beta"] for y in range(2013, 2022)]
        yb_cnf = [perf_slice(d13, bt.nav, bt.bench_nav, f"{y}-01-01", f"{y}-12-31")["Beta"] for y in range(2022, 2026)]
        dev_b_rmse = float(np.sqrt(np.mean([(b - 1.0) ** 2 for b in yb_dev])))
        cnf_b_rmse = float(np.sqrt(np.mean([(b - 1.0) ** 2 for b in yb_cnf])))

        for y in range(2013, 2026):
            py = perf_slice(d13, bt.nav, bt.bench_nav, f"{y}-01-01", f"{y}-12-31")
            yearly_all.append({"Candidate": name, "Year": y, "Excess_Geo": py["Ann_Excess_Geo"], "IR": py["IR"], "Beta": py["Beta"], "Alpha": py["CAPM_Alpha_Ann"]})

        # Active share & realized ind dev
        acts, inds = [], []
        for k, wp_d in zip(rebal, bt.rebal_weights):
            vm = panel.valid_mask[int(k)]
            slots = np.where(vm)[0]
            sids = panel.member_idx[int(k), slots]
            wb = compute_base_weights(panel, int(k), vm, method="raw_float_mv_cap2", float_mv_cap=0.02)[slots]
            wp = np.array([wp_d.get(int(s), 0.0) for s in sids])
            wp = wp / max(wp.sum(), 1e-12)
            acts.append(float(0.5 * np.abs(wp - wb).sum()))
            ind_a = panel.industry_id[int(k), slots].astype(int)
            inds.append(max((abs(float(wp[ind_a == g].sum() - wb[ind_a == g].sum())) for g in np.unique(ind_a) if g >= 0), default=0.0))

        rows.append({
            "Candidate": name,
            "DEV_Gross_Excess": m_dev["Gross_Ann_Excess_Geo"],
            "DEV_Net_Excess": m_dev["Ann_Excess_Geo"],
            "DEV_Cost_Erosion": m_dev["Cost_Erosion_Ann_Geo"],
            "DEV_IR": m_dev["IR"], "DEV_Alpha": m_dev["CAPM_Alpha_Ann"],
            "DEV_Beta": m_dev["Beta"], "DEV_BetaRMSE": dev_b_rmse,
            "DEV_RelDD": m_dev["Rel_MaxDD"], "DEV_Turnover": m_dev["Ann_OneWay_Turnover"],
            "DEV_Pair_IR_Diff_vs_B0": p_dev["ir_diff"], "DEV_Pair_NW_t_vs_B0": p_dev["arith_diff_nw_t"],
            "REUSED_Gross_Excess": m_cnf["Gross_Ann_Excess_Geo"],
            "REUSED_Net_Excess": m_cnf["Ann_Excess_Geo"],
            "REUSED_Cost_Erosion": m_cnf["Cost_Erosion_Ann_Geo"],
            "REUSED_IR": m_cnf["IR"], "REUSED_Alpha": m_cnf["CAPM_Alpha_Ann"],
            "REUSED_Beta": m_cnf["Beta"], "REUSED_BetaRMSE": cnf_b_rmse,
            "REUSED_RelDD": m_cnf["Rel_MaxDD"], "REUSED_Turnover": m_cnf["Ann_OneWay_Turnover"],
            "REUSED_Pair_IR_Diff_vs_B0": p_cnf["ir_diff"], "REUSED_Pair_NW_t_vs_B0": p_cnf["arith_diff_nw_t"],
            "FULL_Net_Excess": m_ful["Ann_Excess_Geo"], "FULL_IR": m_ful["IR"], "FULL_RelDD": m_ful["Rel_MaxDD"],
            "FULL_Turnover": m_ful["Ann_OneWay_Turnover"], "FULL_CVaR5": m_ful["Active_Daily_CVaR_5pct"],
            "STRESS20_FULL_IR": m_s20_f["IR"], "STRESS30_DEV_IR": m_s30_d["IR"],
            "STRESS30_REUSED_IR": m_s30_c["IR"], "STRESS30_FULL_IR": m_s30_f["IR"],
            "STRESS30_FULL_Excess": m_s30_f["Ann_Excess_Geo"],
            "Y2025_Beta": m_25["Beta"], "Y2025_Excess": m_25["Ann_Excess_Geo"], "Y2025_Alpha": m_25["CAPM_Alpha_Ann"],
            "H26_Beta": m_26["Beta"], "H26_CumExcess": m_26["Total_Excess_Geo"], "H26_Alpha": m_26["CAPM_Alpha_Ann"],
            "Avg_Holdings": bt.diagnostics["Avg_Holdings"], "Active_Share": float(np.mean(acts)),
            "PostTrade_Avg_Max_Ind_Dev": float(np.mean(inds)),
        })
        print(f"  {name:26s} DEV_IR={m_dev['IR']:.3f} DEV_TO={m_dev['Ann_OneWay_Turnover']:.2f}x S30_DEV={m_s30_d['IR']:.3f} | REUSED_IR={m_cnf['IR']:+.3f} Y25_B={m_25['Beta']:.3f} H26_B={m_26['Beta']:.3f}", flush=True)

    df_h1 = pd.DataFrame(rows)
    df_h1.to_csv(out_dir / "h1_final_candidate_comparison.csv", index=False)
    pd.DataFrame(yearly_all).to_csv(out_dir / "h1_yearly_comparison.csv", index=False)
    nav_df.to_csv(out_dir / "h1_candidates_daily_nav_13y.csv", index=False)
    (out_dir / "h1_paired_comparisons_vs_b0.json").write_text(json.dumps(paired_all, ensure_ascii=False, indent=2), encoding="utf-8")

    # Select B0-Prime strictly by multi-objective DEV-grounded rule (combining DEV IR, 30bp stress IR, turnover reduction, and Beta control)
    b0_r = df_h1[df_h1.Candidate == "B0_Frozen_V2"].iloc[0]
    prime_cands = df_h1[df_h1.Candidate.str.startswith("B0_Prime_")].copy()
    # Strictly DEV scoring: reward DEV_IR, STRESS30_DEV_IR, turnover reduction vs B0, and lower DEV_BetaRMSE
    prime_cands["_dev_score"] = (
        1.0 * prime_cands["DEV_IR"]
        + 1.0 * prime_cands["STRESS30_DEV_IR"]
        + 0.08 * (b0_r["DEV_Turnover"] - prime_cands["DEV_Turnover"])
        - 2.0 * prime_cands["DEV_BetaRMSE"]
    )
    chosen_name = str(prime_cands.sort_values("_dev_score", ascending=False).iloc[0]["Candidate"])

    frozen_spec = {
        "selected_b0_prime": chosen_name,
        "selection_basis": "Strictly DEV (2013-2021) multi-objective trade-off (cost-stressed IR, turnover reduction, ex-ante Beta control, exact <=1.50% pre-trade industry cap); 2022-2025 & 2026 reported purely for transparent out-of-DEV verification.",
        "config": cfg_map[chosen_name],
        "git_commit": _git_head(),
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "b0_prime_frozen_config.json").write_text(json.dumps(frozen_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    # H3: Initialize isolated Forward Paper Trading V3 ledgers (B0 + B0_Prime) — ZERO historical replay records!
    fwd_root = PROJECT_ROOT / "outputs" / "paper_trading" / "v3_forward"
    for sid, cname in [("B0_Frozen_V2", "B0_Frozen_V2"), ("B0_Prime", chosen_name)]:
        led = ForwardPaperLedger(fwd_root, sid)
        led.initialize(strategy_version="TS-CSNet-V3-T07", config=cfg_map[cname], git_commit=_git_head(), initial_capital=1_000_000.0)
        ver = led.verify_commitment_chain()
        assert ver["valid"] and ver["n_commitments"] == 0

    print(f"\nT07-H finished in {time.time() - t0:.1f}s. Selected B0-Prime: {chosen_name}")
    print("Initialized isolated FORWARD_PAPER_V3 ledgers under:", fwd_root)


if __name__ == "__main__":
    main()
