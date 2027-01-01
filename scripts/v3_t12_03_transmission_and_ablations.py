"""TS-T12-E: Exact Code-Native L0-L13 Alpha Transmission, Risk-Adjusted Transfer Coefficient
& Controlled Constraint Ablations (Strictly DEV 2016-2021 WF, <= 2021-12-31).

Instruments the EXACT execution sequence inside `tscs_alpha/v3/portfolio/turnover_opt.py` via
`transmission_sink` (zero assumed order!) and quantifies:
  E1-E3. Layer-by-layer signal retention, rank changes, stock entry/exit counts, active weight delta,
         diagonal-risk-model Transfer Coefficient `TC_diag`, linear & rank correlation proxies,
         and realized theoretical vs net-of-cost bps across L0 -> L13 for:
           (a) TS-T11 `F4b` (365cd pre-EMA MD&A),
           (b) TS-T12 `M4` (60td post-EMA MD&A),
           (c) TS-T12 `M7` (60td post-EMA IR H-T10-N1 + NegEvasiveness).
  E4. Controlled paired constraint ablations (lifting ONE constraint at a time on BOTH baseline P2
      and P2+Text so the exact marginal bps, IR, turnover & TC loss of every layer is isolated!).
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v3_t11_04_portfolio_fusion_and_placebos import _build_pit_score_tensor
from tscs_alpha.v2.backtest import get_oos_rebalance_indices_v2, run_v2_backtest
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.evaluation.protocol import full_portfolio_metrics, paired_strategy_comparison
from tscs_alpha.v3.paths import (
    panel_13y_path,
    scores_a1_13y_path,
    t09_out_dir,
    t11_data_dir,
    t12_out_dir,
)
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn
from tscs_alpha.v3.risk_portfolio import build_event_risk_policy_hook
from tscs_alpha.v3.semantic_transmission import (
    build_pit_td_text_tensor,
    compute_transfer_coefficient,
    estimate_pit_idio_vol,
)

WF_START = "2016-01-01"
WF_END = "2021-12-31"
WF_YEARS = tuple(range(2016, 2022))


def _make_p2_hook(panel):
    oof_t09 = pd.read_parquet(t09_out_dir("prediction") / "t09_g_oof_risk_scores_2016_2021.parquet")
    cal = np.asarray(panel.cal_dates).astype(str)
    cal_to_idx = {d: i for i, d in enumerate(cal)}
    wf_ev = oof_t09[oof_t09["pub_date"].astype(str) >= "2015-11-15"].copy().reset_index(drop=True)
    wf_ev["t_avail"] = wf_ev["first_tradable_at"].astype(str).map(lambda d: cal_to_idx.get(d, -1))
    wf_ev = wf_ev[wf_ev["t_avail"] >= 0].copy().reset_index(drop=True)
    wf_ev["flag_P2"] = wf_ev["is_material_risk"].astype(float)
    ev_by_sid: Dict[int, List[Dict[str, Any]]] = {}
    for r in wf_ev.itertuples(index=False):
        ev_by_sid.setdefault(int(r.sid), []).append(r._asdict())
    return build_event_risk_policy_hook(ev_by_sid, mode="HARD_EXCLUDE", score_key="flag_P2", high_thresh=0.5, lookback_td=20)


def _standardize_a1_cs(panel, scores_a1: np.ndarray) -> np.ndarray:
    a1_z = np.zeros_like(scores_a1, dtype=np.float64)
    for k in range(scores_a1.shape[0]):
        m = panel.valid_mask[k] & np.isfinite(scores_a1[k])
        if int(m.sum()) >= 10:
            v = scores_a1[k, m].astype(np.float64)
            a1_z[k, m] = (v - float(np.mean(v))) / max(float(np.std(v)), 1e-8)
    return a1_z


def _make_post_ema_overlay(text_tensor: np.ndarray, weight: float):
    def _overlay(k, signal_date, panel_obj, slots, stock_ids, z, prev_w, state):
        return z + float(weight) * text_tensor[k, slots]
    return _overlay


def _analyze_transmission_pair(
    label: str,
    panel,
    bt_base,
    sink_base: List[Dict[str, Any]],
    bt_strat,
    sink_strat: List[Dict[str, Any]],
    text_tensor: np.ndarray,
    cov_tensor: np.ndarray,
    text_weight: float,
    a1_scores_ref: np.ndarray,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute exact L0->L13 layer-by-layer transmission metrics and TC across all active rebalance dates."""
    cal = np.asarray(panel.cal_dates).astype(str)
    max_dev_idx = int(np.where(cal <= WF_END)[0][-1])

    # Layer accumulator dicts
    layers = [
        "L5_Input_Score_Fusion",
        "L6_Post_EMA_030",
        "L7_WithinInd_StyleOrth_Overlay",
        "L7b_Hysteresis_KeepMask",
        "L8_SoftTilt_RawWeights",
        "L9_Industry_BoxCap_Proj",
        "L10_HardBeta_QP",
        "L11_NoTradeRegion_20pct",
        "L12_Actual_Executed_Weights",
    ]
    step_records: List[Dict[str, Any]] = []

    for r_idx, (sb, ss) in enumerate(zip(sink_base, sink_strat)):
        k = int(sb["k"])
        slots = sb["slots"]
        sids = sb["stock_ids"]
        tz = text_tensor[k, slots]
        cv = cov_tensor[k, slots]
        if int(cv.sum()) < 15:
            continue

        sg = estimate_pit_idio_vol(panel, k, slots, lookback_td=60)
        # Realized 2-week forward stock return strictly capped <= 2021-12-31 for theoretical vs actual bps!
        e0 = int(panel.exec_cal_idx[k])
        raw_e1 = int(panel.exec_cal_idx[k + 2]) if (k + 2 < len(panel.exec_cal_idx)) else max_dev_idx
        e1 = min(raw_e1, max_dev_idx)
        use_close = raw_e1 > max_dev_idx
        p0 = panel.hfq_open[e0, sids].astype(np.float64)
        p1 = panel.hfq_close[e1, sids].astype(np.float64) if use_close else panel.hfq_open[e1, sids].astype(np.float64)
        b0, b1 = float(panel.bench_h00905[e0]), float(panel.bench_h00905[e1])
        rb = (b1 / b0 - 1.0) if (b0 > 0 and b1 > 0) else 0.0
        r_ex = np.where((p0 > 0) & (p1 > 0), (p1 / p0 - 1.0) - rb, 0.0)

        # Actual executed weights aligned to slots
        wb_exec = np.array([bt_base.rebal_weights[r_idx].get(int(s), 0.0) for s in sids], dtype=np.float64)
        ws_exec = np.array([bt_strat.rebal_weights[r_idx].get(int(s), 0.0) for s in sids], dtype=np.float64)

        # Compute base A1 Transfer Coefficient at final executed layer as reference!
        tc_a1_exec = compute_transfer_coefficient(wb_exec - sb["wb"], sb["z_pre_overlay"], sg)

        # Signal deltas at each layer
        d_raw = ss["raw_k"] - sb["raw_k"]
        d_ema = ss["smoothed_ema"] - sb["smoothed_ema"]
        d_z = ss["z_post_overlay"] - sb["z_post_overlay"]
        keep_diff = int(np.sum(ss["keep_mask"] != sb["keep_mask"]))
        top50_overlap = float(np.mean(ss["keep_mask"] == sb["keep_mask"]))
        # Rank changes from L7 post-overlay score
        rk_b = pd.Series(sb["z_post_overlay"]).rank(pct=True).to_numpy()
        rk_s = pd.Series(ss["z_post_overlay"]).rank(pct=True).to_numpy()
        mean_abs_rk_chg = float(np.mean(np.abs(rk_s[cv] - rk_b[cv])))

        w_pairs = [
            ("L8_SoftTilt_RawWeights", ss["w_raw_norm"] - sb["w_raw_norm"]),
            ("L9_Industry_BoxCap_Proj", ss["w_after_ind"] - sb["w_after_ind"]),
            ("L10_HardBeta_QP", ss["w_after_beta"] - sb["w_after_beta"]),
            ("L11_NoTradeRegion_20pct", ss["w_final"] - sb["w_final"]),
            ("L12_Actual_Executed_Weights", ws_exec - wb_exec),
        ]

        # Score layers
        sc_info = [
            ("L5_Input_Score_Fusion", d_raw),
            ("L6_Post_EMA_030", d_ema),
            ("L7_WithinInd_StyleOrth_Overlay", d_z),
        ]
        # Normalized amplitude retention relative to intended `text_weight * tz`
        intended_sd = max(float(np.std(text_weight * tz[cv])), 1e-8)
        for lname, dvec in sc_info:
            tc_d = compute_transfer_coefficient(dvec, tz, sg, mask=cv)
            tc_all = compute_transfer_coefficient(dvec, tz, sg)
            amp_ret = float(np.std(dvec[cv])) / intended_sd
            ic_2w = float(spearmanr(dvec[cv], r_ex[cv]).statistic) if float(np.std(dvec[cv])) > 1e-12 else np.nan
            step_records.append({
                "strategy": label, "k": k, "signal_date": sb["signal_date"], "layer": lname,
                "cov_pct": round(100.0 * float(cv.mean()), 2), "n_cov": int(cv.sum()),
                "tc_diag_cov": tc_d["tc_diag"], "corr_lin_cov": tc_d["corr_linear"], "corr_rank_cov": tc_d["corr_rank"],
                "tc_diag_all": tc_all["tc_diag"], "corr_lin_all": tc_all["corr_linear"],
                "a1_exec_tc_ref": tc_a1_exec["tc_diag"],
                "amp_retention": amp_ret, "oneway_active_shift_pct": np.nan,
                "n_keep_flips": keep_diff, "keep_overlap_pct": 100.0 * top50_overlap,
                "mean_abs_rank_chg_pct": 100.0 * mean_abs_rk_chg,
                "step_gross_bps": np.nan, "delta_ic_2w": ic_2w,
            })

        # Keep-mask binary flip layer
        d_keep = ss["keep_mask"].astype(float) - sb["keep_mask"].astype(float)
        tc_k = compute_transfer_coefficient(d_keep, tz, sg, mask=cv)
        step_records.append({
            "strategy": label, "k": k, "signal_date": sb["signal_date"], "layer": "L7b_Hysteresis_KeepMask",
            "cov_pct": round(100.0 * float(cv.mean()), 2), "n_cov": int(cv.sum()),
            "tc_diag_cov": tc_k["tc_diag"], "corr_lin_cov": tc_k["corr_linear"], "corr_rank_cov": tc_k["corr_rank"],
            "tc_diag_all": compute_transfer_coefficient(d_keep, tz, sg)["tc_diag"], "corr_lin_all": np.nan,
            "a1_exec_tc_ref": tc_a1_exec["tc_diag"],
            "amp_retention": float(keep_diff) / max(float(cv.sum()), 1.0),
            "oneway_active_shift_pct": np.nan,
            "n_keep_flips": keep_diff, "keep_overlap_pct": 100.0 * top50_overlap,
            "mean_abs_rank_chg_pct": 100.0 * mean_abs_rk_chg,
            "step_gross_bps": np.nan, "delta_ic_2w": np.nan,
        })

        # Weight layers L8 -> L12
        w8_shift = max(0.5 * float(np.sum(np.abs(ss["w_raw_norm"] - sb["w_raw_norm"]))), 1e-8)
        for lname, dw in w_pairs:
            tc_d = compute_transfer_coefficient(dw, tz, sg, mask=cv)
            tc_all = compute_transfer_coefficient(dw, tz, sg)
            shift_1w = 0.5 * float(np.sum(np.abs(dw)))
            gross_bp = float(np.sum(dw * r_ex)) * 1e4
            step_records.append({
                "strategy": label, "k": k, "signal_date": sb["signal_date"], "layer": lname,
                "cov_pct": round(100.0 * float(cv.mean()), 2), "n_cov": int(cv.sum()),
                "tc_diag_cov": tc_d["tc_diag"], "corr_lin_cov": tc_d["corr_linear"], "corr_rank_cov": tc_d["corr_rank"],
                "tc_diag_all": tc_all["tc_diag"], "corr_lin_all": tc_all["corr_linear"],
                "a1_exec_tc_ref": tc_a1_exec["tc_diag"],
                "amp_retention": shift_1w / w8_shift,
                "oneway_active_shift_pct": 100.0 * shift_1w,
                "n_keep_flips": keep_diff, "keep_overlap_pct": 100.0 * top50_overlap,
                "mean_abs_rank_chg_pct": 100.0 * mean_abs_rk_chg,
                "step_gross_bps": gross_bp, "delta_ic_2w": np.nan,
            })

    df_s = pd.DataFrame(step_records)
    # Aggregate cleanly per layer
    n_years = 6.0
    agg_rows = []
    for lname in layers:
        g = df_s[df_s["layer"] == lname]
        if len(g) == 0:
            continue
        agg_rows.append({
            "strategy": label,
            "layer": lname,
            "active_rebals": int(len(g)),
            "avg_cov_pct": round(float(g["cov_pct"].mean()), 2),
            "mean_tc_diag_cov": round(float(g["tc_diag_cov"].mean()), 4),
            "mean_corr_lin_cov": round(float(g["corr_lin_cov"].mean()), 4),
            "mean_corr_rank_cov": round(float(g["corr_rank_cov"].mean()), 4),
            "mean_tc_diag_all": round(float(g["tc_diag_all"].mean()), 4),
            "a1_exec_tc_ref": round(float(g["a1_exec_tc_ref"].mean()), 4),
            "mean_amp_or_shift_retention": round(float(g["amp_retention"].mean()), 4),
            "avg_oneway_active_shift_pct": round(float(g["oneway_active_shift_pct"].mean()), 3) if g["oneway_active_shift_pct"].notna().any() else np.nan,
            "avg_keep_flips_per_rebal": round(float(g["n_keep_flips"].mean()), 2),
            "avg_abs_rank_chg_pct": round(float(g["mean_abs_rank_chg_pct"].mean()), 3),
            "ann_implied_gross_bps": round(float(g["step_gross_bps"].sum()) / n_years, 2) if g["step_gross_bps"].notna().any() else np.nan,
        })

    # Append L13 Net-of-Cost Realized Portfolio Summary Row!
    mb = full_portfolio_metrics(bt_base.dates, bt_base.nav, bt_base.bench_nav, WF_START, WF_END, bt_base.rebal_dates, bt_base.rebal_turnovers)
    ms = full_portfolio_metrics(bt_strat.dates, bt_strat.nav, bt_strat.bench_nav, WF_START, WF_END, bt_strat.rebal_dates, bt_strat.rebal_turnovers)
    agg_rows.append({
        "strategy": label,
        "layer": "L13_Net_Of_Cost_Realized",
        "active_rebals": int(len(df_s[df_s["layer"] == "L12_Actual_Executed_Weights"])),
        "avg_cov_pct": round(float(df_s[df_s["layer"] == "L12_Actual_Executed_Weights"]["cov_pct"].mean()), 2),
        "mean_tc_diag_cov": agg_rows[-1]["mean_tc_diag_cov"],
        "mean_corr_lin_cov": agg_rows[-1]["mean_corr_lin_cov"],
        "mean_corr_rank_cov": agg_rows[-1]["mean_corr_rank_cov"],
        "mean_tc_diag_all": agg_rows[-1]["mean_tc_diag_all"],
        "a1_exec_tc_ref": agg_rows[-1]["a1_exec_tc_ref"],
        "mean_amp_or_shift_retention": agg_rows[-1]["mean_amp_or_shift_retention"],
        "avg_oneway_active_shift_pct": agg_rows[-1]["avg_oneway_active_shift_pct"],
        "avg_keep_flips_per_rebal": agg_rows[-1]["avg_keep_flips_per_rebal"],
        "avg_abs_rank_chg_pct": agg_rows[-1]["avg_abs_rank_chg_pct"],
        "ann_implied_gross_bps": round((ms["Ann_Excess_Geo"] - mb["Ann_Excess_Geo"]) * 1e4, 2),
        "realized_delta_ir": round(ms["IR"] - mb["IR"], 4),
        "realized_delta_to": round(ms["Ann_OneWay_Turnover"] - mb["Ann_OneWay_Turnover"], 4),
    })
    return agg_rows, step_records


def main() -> None:
    t0 = time.time()
    mst_dir = t11_data_dir("masters")
    out_dir = t12_out_dir("transmission")

    print("[TS-T12-E 1/4] Loading V2 panel, frozen A1 scores, T09 P2 & enriched Full-DEV text masters...", flush=True)
    panel = load_v2_panel(panel_13y_path())
    scores_a1 = np.load(scores_a1_13y_path())["oos_scores"]
    a1_z = _standardize_a1_cs(panel, scores_a1)
    df_mda = pd.read_parquet(mst_dir / "t11_mda_enriched_dev.parquet")
    df_ir = pd.read_parquet(mst_dir / "t11_ir_enriched_dev.parquet")
    # Clean pre-registered IR composite: 0.5*z(HN1) + 0.5*z(NegEvasiveness)
    df_ir["ir_hn1_negevas"] = (
        0.5 * (df_ir["llm_h_n1_spec_weighted_fwd"] - df_ir["llm_h_n1_spec_weighted_fwd"].mean()) / max(df_ir["llm_h_n1_spec_weighted_fwd"].std(), 1e-8)
        + 0.5 * (df_ir["llm_neg_evasiveness"] - df_ir["llm_neg_evasiveness"].mean()) / max(df_ir["llm_neg_evasiveness"].std(), 1e-8)
    )

    cfg = V2ResearchConfig(
        version_tag="T12-TRANS", cache_path=panel_13y_path(), output_dir=out_dir,
        test_years=WF_YEARS, dev_years=WF_YEARS, confirm_years=(2022, 2023, 2024, 2025),
    )
    p2_hook = _make_p2_hook(panel)

    # Build text tensors
    mda_365_z, mda_365_cov = _build_pit_score_tensor(panel, scores_a1, df_mda, "llm_mda_composite", max_age_days=365, use_time_decay=False)
    mda_60td_z, mda_60td_cov, _ = build_pit_td_text_tensor(panel, scores_a1, df_mda, "llm_mda_composite", max_age_td=60, half_life_td=None)
    ir_60td_z, ir_60td_cov, _ = build_pit_td_text_tensor(panel, scores_a1, df_ir, "ir_hn1_negevas", max_age_td=60, half_life_td=None, extra_orth_cols=["b0_ir_count_180d"])

    print("[TS-T12-E 2/4] Running Instrumented L0->L13 Transmission Runs (F4b_365d_PreEMA, M4_60td_PostEMA, M7_IR_60td_PostEMA)...", flush=True)
    def _run_inst(name: str, sc: np.ndarray, post_fn=None, **kw):
        sink: List[Dict[str, Any]] = []
        base_kw = dict(
            ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20,
            beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp",
            exact_ind_projection=True, ind_dev_cap=0.015, risk_policy_hook=p2_hook,
            post_ema_overlay_fn=post_fn, transmission_sink=sink,
        )
        base_kw.update(kw)
        wfn = make_t07_portfolio_weight_fn(sc, cfg, **base_kw)
        bt = run_v2_backtest(name, panel, wfn, cfg)
        return bt, sink

    bt_p2_raw, sink_p2_raw = _run_inst("P2_RawA1", scores_a1)
    bt_p2_std, sink_p2_std = _run_inst("P2_StdA1", a1_z)
    bt_f4b, sink_f4b = _run_inst("F4b_MDA_365d_PreEMA", a1_z + 0.10 * mda_365_z)
    bt_m4, sink_m4 = _run_inst("M4_MDA_60td_PostEMA", scores_a1, post_fn=_make_post_ema_overlay(mda_60td_z, 0.12))
    bt_m7, sink_m7 = _run_inst("M7_IR_60td_PostEMA", scores_a1, post_fn=_make_post_ema_overlay(ir_60td_z, 0.10))

    agg_all = []
    agg1, _ = _analyze_transmission_pair("F4b_MDA_365d_PreEMA_vs_P2Std", panel, bt_p2_std, sink_p2_std, bt_f4b, sink_f4b, mda_365_z, mda_365_cov, 0.10, a1_z)
    agg2, _ = _analyze_transmission_pair("M4_MDA_60td_PostEMA_vs_P2Raw", panel, bt_p2_raw, sink_p2_raw, bt_m4, sink_m4, mda_60td_z, mda_60td_cov, 0.12, scores_a1)
    agg3, _ = _analyze_transmission_pair("M7_IR_60td_PostEMA_vs_P2Raw", panel, bt_p2_raw, sink_p2_raw, bt_m7, sink_m7, ir_60td_z, ir_60td_cov, 0.10, scores_a1)
    agg_all.extend(agg1 + agg2 + agg3)
    df_trans = pd.DataFrame(agg_all)
    df_trans.to_csv(out_dir / "t12_e1_l0_l13_transmission_summary.csv", index=False)

    print("[TS-T12-E 3/4] Running E4 Controlled Paired Constraint Ablations (MDA 60td & MDA 365d vs P2)...", flush=True)
    # Run each ablation on BOTH Baseline (P2) and Strategy (P2 + Text) to measure exact marginal constraint cost!
    abl_specs = [
        ("Abl0_FullConstrained_RealCost", {}, False, 0.001),
        ("Abl1_ZeroCost_RealFill", {}, True, 0.0),
        ("Abl2_No_NTR_20pct", {"ntr_rel": 0.0}, False, 0.001),
        ("Abl3_No_Hysteresis_Tail50", {"hyst_buy_pct": None, "hyst_sell_pct": None, "tail_drop_pct": 0.50}, False, 0.001),
        ("Abl4_No_EMA_Alpha100", {"ema_alpha": 1.0}, False, 0.001),
        ("Abl5_No_Beta_Constraint", {"beta_bounds": None}, False, 0.001),
        ("Abl6_No_Ind_Constraint", {"exact_ind_projection": False, "ind_dev_cap": None}, False, 0.001),
        ("Abl7_Unconstrained_NoEMA_NoHyst_NoNTR_ZeroCost", {"ema_alpha": 1.0, "hyst_buy_pct": None, "hyst_sell_pct": None, "tail_drop_pct": 0.50, "ntr_rel": 0.0, "beta_bounds": None, "exact_ind_projection": False, "ind_dev_cap": None}, True, 0.0),
    ]

    abl_rows = []
    for text_mode, sc_base, sc_strat, post_fn, t_mat, c_mat in [
        ("MDA_365d_PreEMA_w10", a1_z, a1_z + 0.10 * mda_365_z, None, mda_365_z, mda_365_cov),
        ("MDA_60td_PostEMA_w12", scores_a1, scores_a1, _make_post_ema_overlay(mda_60td_z, 0.12), mda_60td_z, mda_60td_cov),
    ]:
        for aname, kw_ov, zero_cost, _ in abl_specs:
            sb_sink: List[Dict[str, Any]] = []
            ss_sink: List[Dict[str, Any]] = []
            base_kw = dict(
                ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20,
                beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp",
                exact_ind_projection=True, ind_dev_cap=0.015, risk_policy_hook=p2_hook,
            )
            base_kw.update(kw_ov)
            w_b = make_t07_portfolio_weight_fn(sc_base, cfg, transmission_sink=sb_sink, **base_kw)
            w_s = make_t07_portfolio_weight_fn(sc_strat, cfg, post_ema_overlay_fn=post_fn, transmission_sink=ss_sink, **base_kw)
            fee_arg = 0.0 if zero_cost else None
            bt_b = run_v2_backtest(f"B_{aname}", panel, w_b, cfg, flat_single_side_fee=fee_arg)
            bt_s = run_v2_backtest(f"S_{aname}", panel, w_s, cfg, flat_single_side_fee=fee_arg)
            mb = full_portfolio_metrics(bt_b.dates, bt_b.nav, bt_b.bench_nav, WF_START, WF_END, bt_b.rebal_dates, bt_b.rebal_turnovers)
            ms = full_portfolio_metrics(bt_s.dates, bt_s.nav, bt_s.bench_nav, WF_START, WF_END, bt_s.rebal_dates, bt_s.rebal_turnovers)
            pr = paired_strategy_comparison(bt_s.dates, bt_s.nav, bt_b.nav, bt_b.bench_nav, WF_START, WF_END, n_boot=400)

            # Compute average executed incremental TC_diag on covered stocks
            tcs = []
            shifts = []
            for r_i, (rb_s, rs_s) in enumerate(zip(sb_sink, ss_sink)):
                k = int(rb_s["k"])
                slots = rb_s["slots"]
                cv = c_mat[k, slots]
                if int(cv.sum()) < 15:
                    continue
                sids = rb_s["stock_ids"]
                sg = estimate_pit_idio_vol(panel, k, slots, lookback_td=60)
                wb_e = np.array([bt_b.rebal_weights[r_i].get(int(s), 0.0) for s in sids], dtype=np.float64)
                ws_e = np.array([bt_s.rebal_weights[r_i].get(int(s), 0.0) for s in sids], dtype=np.float64)
                dw = ws_e - wb_e
                tcs.append(compute_transfer_coefficient(dw, t_mat[k, slots], sg, mask=cv)["tc_diag"])
                shifts.append(0.5 * float(np.sum(np.abs(dw))) * 100.0)

            abl_rows.append({
                "text_mode": text_mode, "ablation": aname,
                "base_excess": round(mb["Ann_Excess_Geo"], 5), "strat_excess": round(ms["Ann_Excess_Geo"], 5),
                "delta_excess_bps": round((ms["Ann_Excess_Geo"] - mb["Ann_Excess_Geo"]) * 1e4, 2),
                "base_ir": round(mb["IR"], 4), "strat_ir": round(ms["IR"], 4),
                "delta_ir": round(pr["ir_diff"], 4),
                "nw_t": round(pr["arith_diff_nw_t"], 3), "nw_p": round(pr["arith_diff_nw_p"], 4),
                "base_to": round(mb["Ann_OneWay_Turnover"], 3), "strat_to": round(ms["Ann_OneWay_Turnover"], 3),
                "delta_to": round(ms["Ann_OneWay_Turnover"] - mb["Ann_OneWay_Turnover"], 3),
                "strat_beta": round(ms["Beta"], 4), "strat_te": round(ms["TE"], 4),
                "exec_delta_tc_diag_cov": round(float(np.nanmean(tcs)), 4) if tcs else np.nan,
                "avg_oneway_shift_pct": round(float(np.nanmean(shifts)), 3) if shifts else np.nan,
            })

    df_abl = pd.DataFrame(abl_rows)
    df_abl.to_csv(out_dir / "t12_e4_constraint_ablations.csv", index=False)

    print("[TS-T12-E 4/4] Saving TS-T12-E Summary JSON...", flush=True)
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_WF_2016_2021_ONLY",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "t12_e_transmission_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== E1-E3 L0->L13 ALPHA TRANSMISSION & TRANSFER COEFFICIENT ===")
    print(df_trans[["strategy", "layer", "avg_cov_pct", "mean_tc_diag_cov", "mean_corr_lin_cov", "mean_amp_or_shift_retention", "avg_oneway_active_shift_pct", "ann_implied_gross_bps"]].to_string(index=False))
    print("\n=== E4 CONTROLLED CONSTRAINT ABLATIONS (MARGINAL TEXT DELTA vs P2) ===")
    print(df_abl[["text_mode", "ablation", "delta_excess_bps", "delta_ir", "nw_t", "nw_p", "delta_to", "exec_delta_tc_diag_cov", "avg_oneway_shift_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
