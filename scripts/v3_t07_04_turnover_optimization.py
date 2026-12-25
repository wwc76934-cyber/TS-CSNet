"""TS-T07-C: Turnover Decomposition, Realized Trade-Value Analysis, and Pre-Registered Turnover Optimization.

Strict Research Discipline:
  * Frozen V2.0 A1 residual-label scores (no neural net retraining).
  * Pre-registered candidate set from outputs/v3_research/t07/baseline/preregistration_v1.json.
  * Selection STRICTLY on DEV (2013-2021) stability, cost stress, and neighbor sensitivity.
  * 2022-2025 is labeled REUSED_HISTORICAL_EVAL (descriptive verification only, never for selection).
  * 2026 is labeled PREVIOUSLY_OBSERVED (descriptive only).
  * Every candidate (including failures) is logged to outputs/v3_research/t07/experiment_ledger.csv.

Outputs -> outputs/v3_research/t07/turnover/
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v2 import V2ResearchConfig, load_v2_panel, run_v2_backtest
from tscs_alpha.v2.portfolio import compute_base_weights, make_qp_weight_fn, make_soft_tilt_v2_weight_fn
from tscs_alpha.v3.evaluation.event_study import holm_bonferroni_adjust
from tscs_alpha.v3.evaluation.independent_engine import capture_pretrade_targets_from_v2
from tscs_alpha.v3.evaluation.protocol import (
    append_experiment_ledger,
    full_portfolio_metrics,
    paired_strategy_comparison,
)
from tscs_alpha.v3.paths import (
    panel_13y_path,
    panel_2026_path,
    scores_a1_13y_path,
    scores_a1_2026_path,
    t07_out_dir,
)
from tscs_alpha.v3.portfolio.turnover_opt import (
    analyze_turnover_and_trade_value,
    make_t07_portfolio_weight_fn,
)


def make_b0_fn(scores: np.ndarray, cfg: V2ResearchConfig):
    """Original Frozen V2.0 (B0)."""
    return make_soft_tilt_v2_weight_fn(
        scores, cfg, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
        orth_strength=0.35, tilt_mode="exp", gamma=1.5, cap_mult=6.0, tail_drop_pct=0.50,
        ind_dev_cap=0.015, max_stock_weight=0.030, apply_max_cap=True,
    )


def build_registered_candidates(scores: np.ndarray, cfg: V2ResearchConfig) -> List[Tuple[str, str, Callable]]:
    """Return pre-registered (variant_id, family, weight_fn_builder) list matching preregistration_v1.json."""
    cands: List[Tuple[str, str, Callable]] = [
        ("B0_Frozen_V2", "Baseline", lambda s, c: make_b0_fn(s, c)),
        ("B0_Clean_ExactInd", "Baseline", lambda s, c: make_t07_portfolio_weight_fn(s, c, exact_ind_projection=True)),
        # Design-component turnover counterfactuals (C2 attribution)
        ("C2_Abl_NoOrth", "C2_Attribution", lambda s, c: make_t07_portfolio_weight_fn(s, c, beta_orth_strength=0.0, vol_orth_strength=0.0)),
        ("C2_Abl_NoIndCap", "C2_Attribution", lambda s, c: make_t07_portfolio_weight_fn(s, c, ind_dev_cap=None)),
        ("C2_Abl_LinearTilt", "C2_Attribution", lambda s, c: make_t07_portfolio_weight_fn(s, c, tilt_mode="linear", gamma=1.0, cap_mult=2.5, tail_drop_pct=None)),
        ("C2_Abl_NoTailDrop", "C2_Attribution", lambda s, c: make_t07_portfolio_weight_fn(s, c, tail_drop_pct=None)),
        # C3-1 Signal EMA Smoothing
        ("C1_EMA_030", "C3-1_EMA", lambda s, c: make_t07_portfolio_weight_fn(s, c, ema_alpha=0.30)),
        ("C1_EMA_020", "C3-1_EMA", lambda s, c: make_t07_portfolio_weight_fn(s, c, ema_alpha=0.20)),
        ("C1_EMA_015", "C3-1_EMA", lambda s, c: make_t07_portfolio_weight_fn(s, c, ema_alpha=0.15)),
        # C3-2 Rebalance Frequency & Staggered Tranches
        ("C2_Freq_4w", "C3-2_Cadence", lambda s, c: make_t07_portfolio_weight_fn(s, c, rebalance_stride=2)),
        ("C2_Freq_6w", "C3-2_Cadence", lambda s, c: make_t07_portfolio_weight_fn(s, c, rebalance_stride=3)),
        ("C2_Staggered_2tranche_4w", "C3-2_Cadence", lambda s, c: make_t07_portfolio_weight_fn(s, c, n_staggered_tranches=2)),
        # C3-3 Rank Hysteresis
        ("C3_Hyst_40_60", "C3-3_Hysteresis", lambda s, c: make_t07_portfolio_weight_fn(s, c, hyst_buy_pct=0.60, hyst_sell_pct=0.40)),
        ("C3_Hyst_35_65", "C3-3_Hysteresis", lambda s, c: make_t07_portfolio_weight_fn(s, c, hyst_buy_pct=0.65, hyst_sell_pct=0.35)),
        ("C3_NoDrop_G15", "C3-3_Hysteresis", lambda s, c: make_t07_portfolio_weight_fn(s, c, tail_drop_pct=None, gamma=1.5, cap_mult=6.0)),
        # C3-4 No-Trade Region (NTR)
        ("C4_NTR_05bp", "C3-4_NTR", lambda s, c: make_t07_portfolio_weight_fn(s, c, ntr_abs=0.0005, ntr_trade_to_edge=True)),
        ("C4_NTR_10bp", "C3-4_NTR", lambda s, c: make_t07_portfolio_weight_fn(s, c, ntr_abs=0.0010, ntr_trade_to_edge=True)),
        ("C4_NTR_25bp", "C3-4_NTR", lambda s, c: make_t07_portfolio_weight_fn(s, c, ntr_abs=0.0025, ntr_trade_to_edge=True)),
        ("C4_NTR_50bp", "C3-4_NTR", lambda s, c: make_t07_portfolio_weight_fn(s, c, ntr_abs=0.0050, ntr_trade_to_edge=True)),
        ("C4_NTR_Rel20pct", "C3-4_NTR", lambda s, c: make_t07_portfolio_weight_fn(s, c, ntr_rel=0.20, ntr_trade_to_edge=True)),
        ("C4_NTR_Rel30pct", "C3-4_NTR", lambda s, c: make_t07_portfolio_weight_fn(s, c, ntr_rel=0.30, ntr_trade_to_edge=True)),
        # C3-5 ADMM Barra-QP with L1 turnover penalty (uses actual drifted prev_w)
        ("C5_BarraQP_lam3_kap003", "C3-5_QP", lambda s, c: make_qp_weight_fn(
            s, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
            orth_strength=0.35, cov_mode="structured_barra", lam=3.0, kappa=0.03,
            ind_dev_cap=0.015, beta_bounds=None, max_stock_weight=0.030, active_stock_cap=0.020,
        )),
        ("C5_BarraQP_lam3_kap006", "C3-5_QP", lambda s, c: make_qp_weight_fn(
            s, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
            orth_strength=0.35, cov_mode="structured_barra", lam=3.0, kappa=0.06,
            ind_dev_cap=0.015, beta_bounds=None, max_stock_weight=0.030, active_stock_cap=0.020,
        )),
        # C3-6 Marginal Net Benefit vs Cost Gate
        ("C6_MarginalNetBenefit_Gate", "C3-6_MarginalGate", lambda s, c: make_t07_portfolio_weight_fn(s, c, marginal_benefit_mult=0.75)),
        # Principled Combinations (small fixed set)
        ("C_Combo_1_EMA030_Hyst35_65", "C_Combo", lambda s, c: make_t07_portfolio_weight_fn(
            s, c, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35
        )),
        ("C_Combo_2_EMA030_Hyst35_65_RelNTR20", "C_Combo", lambda s, c: make_t07_portfolio_weight_fn(
            s, c, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20, ntr_trade_to_edge=True
        )),
        ("C_Combo_3_Stagger2_Hyst35_65_RelNTR20", "C_Combo", lambda s, c: make_t07_portfolio_weight_fn(
            s, c, n_staggered_tranches=2, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20, ntr_trade_to_edge=True
        )),
        ("C_Combo_4_EMA025_Hyst40_60_RelNTR20", "C_Combo", lambda s, c: make_t07_portfolio_weight_fn(
            s, c, ema_alpha=0.25, hyst_buy_pct=0.60, hyst_sell_pct=0.40, ntr_rel=0.20, ntr_trade_to_edge=True
        )),
    ]
    return cands


def compute_active_share_and_ind_dev(panel, bt, cfg) -> Dict[str, float]:
    from tscs_alpha.v2.backtest import get_oos_rebalance_indices_v2
    rebal = get_oos_rebalance_indices_v2(panel, cfg)
    act_sh, ind_devs, top10s, n_holds = [], [], [], []
    for k, wp_dict in zip(rebal, bt.rebal_weights):
        k = int(k)
        vm = panel.valid_mask[k]
        slots = np.where(vm)[0]
        sids = panel.member_idx[k, slots]
        wb = compute_base_weights(panel, k, vm, method="raw_float_mv_cap2", float_mv_cap=0.02)[slots]
        wp = np.array([wp_dict.get(int(s), 0.0) for s in sids], dtype=np.float64)
        ws = float(wp.sum())
        if ws <= 1e-12:
            continue
        wp = wp / ws
        act_sh.append(float(0.5 * np.abs(wp - wb).sum()))
        top10s.append(float(np.sort(wp)[-10:].sum()))
        n_holds.append(int((wp > 1e-8).sum()))
        ind = panel.industry_id[k, slots].astype(int)
        md = max((abs(float(wp[ind == g].sum() - wb[ind == g].sum())) for g in np.unique(ind) if g >= 0), default=0.0)
        ind_devs.append(md)
    return {
        "Avg_Holdings": float(np.mean(n_holds)) if n_holds else 0.0,
        "Active_Share": float(np.mean(act_sh)) if act_sh else 0.0,
        "Top10_Weight": float(np.mean(top10s)) if top10s else 0.0,
        "PostTrade_Avg_Max_Ind_Dev": float(np.mean(ind_devs)) if ind_devs else 0.0,
    }


def main() -> None:
    t0 = time.time()
    out_dir = t07_out_dir("turnover")
    panel = load_v2_panel(panel_13y_path())
    panel26 = load_v2_panel(panel_2026_path())
    scores = np.load(scores_a1_13y_path())["oos_scores"]
    scores26 = np.load(scores_a1_2026_path())["oos_scores"]

    cfg = V2ResearchConfig(
        version_tag="T07-C",
        cache_path=panel_13y_path(),
        output_dir=out_dir,
        test_years=tuple(range(2013, 2026)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )
    cfg26 = replace(cfg, cache_path=panel_2026_path(), test_years=(2026,))

    # 1. Deep Turnover & Realized Trade-Value Decomposition on B0 (DEV 2013-2021 + REUSED 2022-2025)
    print("[1/5] Deep turnover & realized trade-value decomposition on Frozen V2.0 (B0)...", flush=True)
    bt_b0, _, prev_w_b0 = capture_pretrade_targets_from_v2("B0_Frozen_V2", panel, make_b0_fn(scores, cfg), cfg)
    bkt_dev, sig_dev, reb_dev = analyze_turnover_and_trade_value(panel, scores, bt_b0, prev_w_b0, cfg, "2013-01-01", "2021-12-31")
    bkt_cnf, sig_cnf, reb_cnf = analyze_turnover_and_trade_value(panel, scores, bt_b0, prev_w_b0, cfg, "2022-01-01", "2025-12-31")
    bkt_full, sig_full, _ = analyze_turnover_and_trade_value(panel, scores, bt_b0, prev_w_b0, cfg, "2013-01-01", "2025-12-31")

    bkt_dev.insert(0, "Period", "DEV_2013_2021")
    bkt_cnf.insert(0, "Period", "REUSED_2022_2025")
    bkt_full.insert(0, "Period", "FULL_2013_2025")
    pd.concat([bkt_dev, bkt_cnf, bkt_full], ignore_index=True).to_csv(out_dir / "c2_trade_value_by_bucket.csv", index=False)

    sig_dev.insert(0, "Period", "DEV_2013_2021")
    sig_cnf.insert(0, "Period", "REUSED_2022_2025")
    pd.concat([sig_dev, sig_cnf], ignore_index=True).to_csv(out_dir / "c2_trade_value_by_signal_zone.csv", index=False)
    reb_dev.to_csv(out_dir / "c2_rebalance_turnover_breakdown_dev.csv", index=False)
    print("\nB0 Trade Value by Bucket (DEV 2013-2021):")
    print(bkt_dev[["bucket", "ann_oneway_turnover", "turnover_share_pct", "ann_gross_bps", "ann_cost_bps", "ann_net_bps", "net_bps_per_1x_to"]].round(2).to_string(index=False))
    print("\nB0 Trade Value by Bucket (REUSED 2022-2025):")
    print(bkt_cnf[["bucket", "ann_oneway_turnover", "turnover_share_pct", "ann_gross_bps", "ann_cost_bps", "ann_net_bps", "net_bps_per_1x_to"]].round(2).to_string(index=False))

    # 2. Signal Autocorrelation & Decay under EMA smoothing (C3-1)
    print("\n[2/5] Computing signal autocorrelation & RankIC decay under EMA alphas...", flush=True)
    from tscs_alpha.v2.backtest import get_oos_rebalance_indices_v2
    from tscs_alpha.v3.evaluation.metrics import rank_ic
    rebal_idx = get_oos_rebalance_indices_v2(panel, cfg)
    ema_diag_rows = []
    for a_ema in (1.0, 0.50, 0.30, 0.20, 0.15, 0.10):
        ema_s: Dict[int, float] = {}
        prev_vec: Dict[int, float] = {}
        ac_list, ic10_dev, ic20_dev, ic60_dev, ic10_cnf = [], [], [], [], []
        for k in rebal_idx:
            k = int(k)
            d_str = str(panel.signal_dates[k])
            vm = panel.valid_mask[k] & np.isfinite(scores[k])
            slots = np.where(vm)[0]
            sids = panel.member_idx[k, slots]
            raw = scores[k, slots].astype(np.float64)
            cur = np.empty(len(slots), dtype=np.float64)
            for j, sid_r in enumerate(sids):
                sid = int(sid_r)
                val = a_ema * raw[j] + (1.0 - a_ema) * ema_s[sid] if (sid in ema_s and a_ema < 1.0) else raw[j]
                ema_s[sid] = val
                cur[j] = val
            if prev_vec:
                common = [j for j in range(len(slots)) if int(sids[j]) in prev_vec]
                if len(common) > 50:
                    c1 = np.array([cur[j] for j in common])
                    c0 = np.array([prev_vec[int(sids[j])] for j in common])
                    ac_list.append(rank_ic(c1, c0))
            prev_vec = {int(sids[j]): float(cur[j]) for j in range(len(slots))}
            e0 = int(panel.exec_cal_idx[k])
            p0 = panel.hfq_open[e0, sids].astype(np.float64)
            if k + 2 < len(panel.exec_cal_idx):
                p1 = panel.hfq_open[int(panel.exec_cal_idx[k + 2]), sids].astype(np.float64)
                y10 = np.where((p0 > 0) & (p1 > 0), p1 / p0 - 1.0, np.nan)
                ic = rank_ic(cur, y10)
                if d_str <= "2021-12-31":
                    ic10_dev.append(ic)
                else:
                    ic10_cnf.append(ic)
            if d_str <= "2021-12-31" and e0 + 20 < panel.hfq_open.shape[0]:
                p20 = panel.hfq_open[e0 + 20, sids].astype(np.float64)
                ic20_dev.append(rank_ic(cur, np.where((p0 > 0) & (p20 > 0), p20 / p0 - 1.0, np.nan)))
            if d_str <= "2021-12-31" and e0 + 60 < panel.hfq_open.shape[0]:
                p60 = panel.hfq_open[e0 + 60, sids].astype(np.float64)
                ic60_dev.append(rank_ic(cur, np.where((p0 > 0) & (p60 > 0), p60 / p0 - 1.0, np.nan)))
        ema_diag_rows.append({
            "ema_alpha": a_ema,
            "biweekly_rank_autocorr": float(np.nanmean(ac_list)),
            "dev_rankic_10d": float(np.nanmean(ic10_dev)),
            "dev_rankic_20d": float(np.nanmean(ic20_dev)),
            "dev_rankic_60d": float(np.nanmean(ic60_dev)),
            "reused_22_25_rankic_10d": float(np.nanmean(ic10_cnf)),
        })
    pd.DataFrame(ema_diag_rows).to_csv(out_dir / "c3_ema_autocorr_and_ic_decay.csv", index=False)

    # 3. Run ALL pre-registered turnover optimization candidates (net + gross 0bp)
    print("\n[3/5] Running pre-registered turnover optimization candidates (net + gross 0bp)...", flush=True)
    cands = build_registered_candidates(scores, cfg)
    bt_map: Dict[str, Any] = {}
    bt_gross_map: Dict[str, Any] = {}
    summary_rows: List[Dict[str, Any]] = []
    wf_rows: List[Dict[str, Any]] = []
    ledger_rows: List[Dict[str, Any]] = []

    # Run B0_Clean first as primary clean reference
    bt_clean_net = run_v2_backtest("B0_Clean_ExactInd", panel, cands[1][2](scores, cfg), cfg)
    bt_clean_gross = run_v2_backtest("B0_Clean_ExactInd_gross", panel, cands[1][2](scores, cfg), cfg, flat_single_side_fee=0.0)
    d_str = np.asarray(bt_clean_net.dates).astype(str)
    base_dev_gross = full_portfolio_metrics(d_str, bt_clean_gross.nav, bt_clean_gross.bench_nav, "2013-01-01", "2021-12-31")["Ann_Excess_Geo"]
    base_dev_to = full_portfolio_metrics(d_str, bt_clean_net.nav, bt_clean_net.bench_nav, "2013-01-01", "2021-12-31", bt_clean_net.rebal_dates, bt_clean_net.rebal_turnovers)["Ann_OneWay_Turnover"]

    bt_targets_map: Dict[str, Dict[int, Dict[int, float]]] = {}

    for vid, fam, builder in cands:
        t_v = time.time()
        if vid == "B0_Frozen_V2":
            bt_n = bt_b0
            bt_g = run_v2_backtest(f"{vid}_gross", panel, builder(scores, cfg), cfg, flat_single_side_fee=0.0)
        elif vid == "B0_Clean_ExactInd":
            bt_n = bt_clean_net
            bt_g = bt_clean_gross
        elif fam == "C3-5_QP":
            # Capture pre-trade targets once on base cost & replay at 0bp/stress to avoid redundant 10x QP solves!
            bt_n, tgts_qp, _ = capture_pretrade_targets_from_v2(vid, panel, builder(scores, cfg), cfg)
            bt_targets_map[vid] = tgts_qp
            bt_g = run_v2_backtest(
                f"{vid}_gross", panel,
                lambda k, sd, p, pw, st, _t=tgts_qp: dict(_t.get(int(p.exec_cal_idx[k]), {})),
                cfg, flat_single_side_fee=0.0,
            )
        else:
            bt_n = run_v2_backtest(vid, panel, builder(scores, cfg), cfg)
            bt_g = run_v2_backtest(f"{vid}_gross", panel, builder(scores, cfg), cfg, flat_single_side_fee=0.0)
        bt_map[vid] = bt_n
        bt_gross_map[vid] = bt_g

        # 2026 descriptive run (never for selection!)
        bt_26 = run_v2_backtest(f"{vid}_2026", panel26, builder(scores26, cfg26), cfg26)
        d26 = np.asarray(bt_26.dates).astype(str)
        m26 = full_portfolio_metrics(d26, bt_26.nav, bt_26.bench_nav, "2026-01-01", "2026-11-23", bt_26.rebal_dates, bt_26.rebal_turnovers)

        struct = compute_active_share_and_ind_dev(panel, bt_n, cfg)
        m_dev = full_portfolio_metrics(d_str, bt_n.nav, bt_n.bench_nav, "2013-01-01", "2021-12-31", bt_n.rebal_dates, bt_n.rebal_turnovers, gross_nav=bt_g.nav)
        m_cnf = full_portfolio_metrics(d_str, bt_n.nav, bt_n.bench_nav, "2022-01-01", "2025-12-31", bt_n.rebal_dates, bt_n.rebal_turnovers, gross_nav=bt_g.nav)
        m_full = full_portfolio_metrics(d_str, bt_n.nav, bt_n.bench_nav, "2013-01-01", "2025-12-31", bt_n.rebal_dates, bt_n.rebal_turnovers, gross_nav=bt_g.nav)

        # Paired comparison vs B0_Clean on DEV and REUSED
        pair_dev = paired_strategy_comparison(d_str, bt_n.nav, bt_clean_net.nav, bt_clean_net.bench_nav, "2013-01-01", "2021-12-31", n_boot=1000, seed=42)
        pair_cnf = paired_strategy_comparison(d_str, bt_n.nav, bt_clean_net.nav, bt_clean_net.bench_nav, "2022-01-01", "2025-12-31", n_boot=1000, seed=42)

        to_red_dev = base_dev_to - m_dev["Ann_OneWay_Turnover"]
        net_diff_dev_bps = pair_dev["geo_excess_diff"] * 1e4
        bps_per_1x = (net_diff_dev_bps / to_red_dev) if abs(to_red_dev) > 0.1 else float("nan")
        gross_ret_ratio_dev = m_dev["Gross_Ann_Excess_Geo"] / max(base_dev_gross, 1e-6)

        rec = {
            "Variant": vid,
            "Family": fam,
            "DEV_Gross_Excess": m_dev["Gross_Ann_Excess_Geo"],
            "DEV_Net_Excess": m_dev["Ann_Excess_Geo"],
            "DEV_Cost_Erosion": m_dev["Cost_Erosion_Ann_Geo"],
            "DEV_IR": m_dev["IR"],
            "DEV_TE": m_dev["TE"],
            "DEV_Beta": m_dev["Beta"],
            "DEV_Alpha": m_dev["CAPM_Alpha_Ann"],
            "DEV_RelDD": m_dev["Rel_MaxDD"],
            "DEV_Turnover": m_dev["Ann_OneWay_Turnover"],
            "DEV_Gross_Retention": gross_ret_ratio_dev,
            "DEV_Pair_NetDiff_Ann": pair_dev["arith_diff_ann"],
            "DEV_Pair_NW_t": pair_dev["arith_diff_nw_t"],
            "DEV_Pair_NW_p": pair_dev["arith_diff_nw_p"],
            "DEV_Pair_IR_Diff": pair_dev["ir_diff"],
            "DEV_Pair_IR_Boot_Lo": pair_dev["ir_diff_boot_lo"],
            "DEV_Pair_IR_Boot_Hi": pair_dev["ir_diff_boot_hi"],
            "DEV_Pair_IR_Boot_p": pair_dev["ir_diff_boot_p"],
            "DEV_NetBps_Per_1x_TO_Reduced": bps_per_1x,
            # Reused 2022-2025 (descriptive verification only!)
            "REUSED_Gross_Excess": m_cnf["Gross_Ann_Excess_Geo"],
            "REUSED_Net_Excess": m_cnf["Ann_Excess_Geo"],
            "REUSED_Cost_Erosion": m_cnf["Cost_Erosion_Ann_Geo"],
            "REUSED_IR": m_cnf["IR"],
            "REUSED_Beta": m_cnf["Beta"],
            "REUSED_Alpha": m_cnf["CAPM_Alpha_Ann"],
            "REUSED_RelDD": m_cnf["Rel_MaxDD"],
            "REUSED_Turnover": m_cnf["Ann_OneWay_Turnover"],
            "REUSED_Pair_NetDiff_Ann": pair_cnf["arith_diff_ann"],
            "REUSED_Pair_NW_t": pair_cnf["arith_diff_nw_t"],
            "REUSED_Pair_IR_Diff": pair_cnf["ir_diff"],
            # Full 13y & 2026 descriptive
            "FULL_Net_Excess": m_full["Ann_Excess_Geo"],
            "FULL_IR": m_full["IR"],
            "FULL_Turnover": m_full["Ann_OneWay_Turnover"],
            "H26_Obs_Excess": m26["Total_Excess_Geo"],
            "H26_Obs_Beta": m26["Beta"],
            "H26_Obs_Alpha": m26["CAPM_Alpha_Ann"],
            **struct,
            "Elapsed_s": round(time.time() - t_v, 1),
        }
        summary_rows.append(rec)

        # Rolling 3-year DEV walk-forward stability (2013-2015, 2016-2018, 2019-2021) + REUSED (2022-2025)
        for wname, ws, we in [("DEV_2013_2015", "2013-01-01", "2015-12-31"),
                              ("DEV_2016_2018", "2016-01-01", "2018-12-31"),
                              ("DEV_2019_2021", "2019-01-01", "2021-12-31"),
                              ("REUSED_2022_2025", "2022-01-01", "2025-12-31")]:
            mw = full_portfolio_metrics(d_str, bt_n.nav, bt_n.bench_nav, ws, we, bt_n.rebal_dates, bt_n.rebal_turnovers, gross_nav=bt_g.nav)
            pw = paired_strategy_comparison(d_str, bt_n.nav, bt_clean_net.nav, bt_clean_net.bench_nav, ws, we, n_boot=400, seed=42)
            wf_rows.append({
                "Variant": vid, "Family": fam, "Window": wname,
                "Net_Excess": mw["Ann_Excess_Geo"], "Gross_Excess": mw["Gross_Ann_Excess_Geo"],
                "IR": mw["IR"], "Beta": mw["Beta"], "Turnover": mw["Ann_OneWay_Turnover"],
                "Pair_IR_Diff_vs_Clean": pw["ir_diff"], "Pair_NetDiff_Ann": pw["arith_diff_ann"],
            })

        ledger_rows.append({
            "research_id": "T07-R1-TURNOVER",
            "experiment_id": vid,
            "family": fam,
            "status": "COMPLETED",
            "sample_split": "DEV_2013_2021",
            "primary_metric_name": "DEV_IR",
            "primary_metric_value": round(m_dev["IR"], 4),
            "delta_vs_baseline": round(pair_dev["ir_diff"], 4),
            "stat_test_value": round(pair_dev["arith_diff_nw_t"], 3),
            "p_value": round(pair_dev["arith_diff_nw_p"], 4),
            "turnover_ann": round(m_dev["Ann_OneWay_Turnover"], 3),
            "beta": round(m_dev["Beta"], 4),
            "notes": f"GrossRet={gross_ret_ratio_dev:.3f}; Reused22_25_IR={m_cnf['IR']:.3f}; Reused_TO={m_cnf['Ann_OneWay_Turnover']:.2f}",
        })
        print(f"  {vid:36s} DEV_IR={m_dev['IR']:+.3f} (d={pair_dev['ir_diff']:+.3f}) DEV_TO={m_dev['Ann_OneWay_Turnover']:.2f}x GrossRet={gross_ret_ratio_dev*100:.1f}% | REUSED_IR={m_cnf['IR']:+.3f} REUSED_Net={m_cnf['Ann_Excess_Geo']*100:+.2f}%", flush=True)

    sum_df = pd.DataFrame(summary_rows)
    # Apply Holm-Bonferroni correction across C3 single-factor ablations
    c3_mask = sum_df["Family"].str.startswith("C3-")
    sum_df["DEV_Pair_NW_p_Holm"] = np.nan
    sum_df.loc[c3_mask, "DEV_Pair_NW_p_Holm"] = holm_bonferroni_adjust(sum_df.loc[c3_mask, "DEV_Pair_NW_p"].tolist())
    sum_df.to_csv(out_dir / "c3_turnover_optimization_summary.csv", index=False)
    pd.DataFrame(wf_rows).to_csv(out_dir / "c3_walkforward_subperiods.csv", index=False)
    append_experiment_ledger(t07_out_dir() / "experiment_ledger.csv", ledger_rows)

    # 4. Cost Stress Tests (0, 10, 15, 20, 30 bp single-side) on B0, B0_Clean, and top representative candidates
    print("\n[4/5] Running cost stress tests (0/10/15/20/30bp) on key candidates...", flush=True)
    stress_ids = [
        "B0_Frozen_V2", "B0_Clean_ExactInd", "C1_EMA_030", "C1_EMA_020", "C2_Freq_4w", "C2_Staggered_2tranche_4w",
        "C3_Hyst_35_65", "C4_NTR_10bp", "C4_NTR_Rel20pct", "C4_NTR_Rel30pct", "C5_BarraQP_lam3_kap003",
        "C6_MarginalNetBenefit_Gate", "C_Combo_1_EMA030_Hyst35_65", "C_Combo_2_EMA030_Hyst35_65_RelNTR20",
        "C_Combo_3_Stagger2_Hyst35_65_RelNTR20",
    ]
    cand_dict = {vid: builder for vid, _, builder in cands}
    stress_rows = []
    for vid in stress_ids:
        b = cand_dict[vid]
        for fee_bp in (0, 10, 15, 20, 30):
            if vid in bt_targets_map:
                _t = bt_targets_map[vid]
                fn_use = lambda k, sd, p, pw, st, _tm=_t: dict(_tm.get(int(p.exec_cal_idx[k]), {}))
            else:
                fn_use = b(scores, cfg)
            bt_s = run_v2_backtest(f"{vid}_{fee_bp}bp", panel, fn_use, cfg, flat_single_side_fee=fee_bp / 1e4)
            md = full_portfolio_metrics(d_str, bt_s.nav, bt_s.bench_nav, "2013-01-01", "2021-12-31", bt_s.rebal_dates, bt_s.rebal_turnovers)
            mc = full_portfolio_metrics(d_str, bt_s.nav, bt_s.bench_nav, "2022-01-01", "2025-12-31", bt_s.rebal_dates, bt_s.rebal_turnovers)
            mf = full_portfolio_metrics(d_str, bt_s.nav, bt_s.bench_nav, "2013-01-01", "2025-12-31", bt_s.rebal_dates, bt_s.rebal_turnovers)
            stress_rows.append({
                "Variant": vid, "Single_Side_Fee_bp": fee_bp,
                "DEV_Net_Excess": md["Ann_Excess_Geo"], "DEV_IR": md["IR"], "DEV_Turnover": md["Ann_OneWay_Turnover"],
                "REUSED_Net_Excess": mc["Ann_Excess_Geo"], "REUSED_IR": mc["IR"],
                "FULL_Net_Excess": mf["Ann_Excess_Geo"], "FULL_IR": mf["IR"],
            })
    pd.DataFrame(stress_rows).to_csv(out_dir / "c5_cost_stress_matrix.csv", index=False)

    # 5. Neighbor Parameter Sensitivity around best DEV-selected combo (strictly selected on DEV!)
    # Select best DEV candidate meeting pre-registered rule: >=30% TO reduction & >=85% gross retention & highest DEV IR
    print("\n[5/5] Selecting DEV-qualified B0-Efficient candidate and checking neighbor stability...", flush=True)
    elig = sum_df[
        (~sum_df["Family"].isin(["Baseline", "C2_Attribution"]))
        & (sum_df["DEV_Turnover"] <= base_dev_to * 0.70)
        & (sum_df["DEV_Gross_Retention"] >= 0.85)
    ].sort_values("DEV_IR", ascending=False)
    best_vid = str(elig.iloc[0]["Variant"]) if len(elig) else "B0_Clean_ExactInd"

    # Neighbor grid around EMA + Hysteresis + Relative NTR (small local perturbation only, DEV evaluated)
    nb_rows = []
    for ema_a in (0.25, 0.30, 0.35):
        for h_band in ((0.60, 0.40), (0.65, 0.35), (0.70, 0.30)):
            for ntr_r in (0.0, 0.15, 0.25):
                fn_nb = make_t07_portfolio_weight_fn(
                    scores, cfg, ema_alpha=ema_a, hyst_buy_pct=h_band[0], hyst_sell_pct=h_band[1], ntr_rel=ntr_r
                )
                bt_nb = run_v2_backtest("nb", panel, fn_nb, cfg)
                md = full_portfolio_metrics(d_str, bt_nb.nav, bt_nb.bench_nav, "2013-01-01", "2021-12-31", bt_nb.rebal_dates, bt_nb.rebal_turnovers)
                mc = full_portfolio_metrics(d_str, bt_nb.nav, bt_nb.bench_nav, "2022-01-01", "2025-12-31", bt_nb.rebal_dates, bt_nb.rebal_turnovers)
                nb_rows.append({
                    "ema_alpha": ema_a, "hyst_buy": h_band[0], "hyst_sell": h_band[1], "ntr_rel_pct": int(ntr_r * 100),
                    "DEV_Net_Excess": md["Ann_Excess_Geo"], "DEV_IR": md["IR"], "DEV_Turnover": md["Ann_OneWay_Turnover"],
                    "REUSED_Net_Excess": mc["Ann_Excess_Geo"], "REUSED_IR": mc["IR"], "REUSED_Turnover": mc["Ann_OneWay_Turnover"],
                })
    nb_df = pd.DataFrame(nb_rows)
    nb_df.to_csv(out_dir / "c5_neighbor_stability_grid.csv", index=False)

    # Save daily NAVs of key candidates for plotting & T07-H paired synthesis
    nav_df = pd.DataFrame({"date": d_str, "bench": bt_clean_net.bench_nav})
    for vid in stress_ids:
        if vid in bt_map:
            nav_df[vid] = bt_map[vid].nav
            nav_df[f"{vid}_gross"] = bt_gross_map[vid].nav
    nav_df.to_csv(out_dir / "c_candidates_daily_nav_13y.csv", index=False)

    meta = {
        "best_dev_qualified_variant": best_vid,
        "b0_clean_dev_ir": float(sum_df.loc[sum_df.Variant == "B0_Clean_ExactInd", "DEV_IR"].iloc[0]),
        "b0_clean_dev_turnover": float(base_dev_to),
        "b0_clean_dev_gross_excess": float(base_dev_gross),
        "neighbor_dev_ir_min": float(nb_df["DEV_IR"].min()),
        "neighbor_dev_ir_max": float(nb_df["DEV_IR"].max()),
        "neighbor_dev_ir_std": float(nb_df["DEV_IR"].std()),
        "neighbor_dev_to_range": [float(nb_df["DEV_Turnover"].min()), float(nb_df["DEV_Turnover"].max())],
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "c_selection_summary.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nT07-C finished in {time.time() - t0:.1f}s. DEV-qualified B0-Efficient: {best_vid}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
