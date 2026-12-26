"""TS-T09-H: Portfolio Risk Integration (P0-P8), Mechanism Comparison, Event-Triggered Daily Overlay,
11-Way Placebo Suite & Return/Style/Lock-up Attribution on Frozen B0_Prime (WF 2016-2021 ONLY!).

Strict governance:
  * Frozen `B0_Prime` (`B0_Prime_C_DeepEff_HardBeta`) untouched.
  * Preserves legacy T08 `G5` (`P1`) bit-for-bit as historical control.
  * Uses strictly causal, trailing expanding quantiles for probabilistic risk thresholds (ZERO test-period threshold peeking!).
  * ZERO 2022-2025 TEXT_CONFIRM or 2026 data touched.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.backtest import get_oos_rebalance_indices_v2, run_v2_backtest
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v2.portfolio import compute_base_weights
from tscs_alpha.v3.evaluation.protocol import full_portfolio_metrics, paired_strategy_comparison
from tscs_alpha.v3.paths import (
    panel_13y_path,
    scores_a1_13y_path,
    t09_out_dir,
)
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn
from tscs_alpha.v3.risk_portfolio import (
    build_event_risk_policy_hook,
    decompose_portfolio_attribution,
    make_b0_prime_risk_weight_fn,
    run_v2_backtest_with_daily_risk_overlay,
)

WF_START = "2016-01-01"
WF_END = "2021-12-31"
WF_YEARS = tuple(range(2016, 2022))


def _causal_expanding_rank_flag(df: pd.DataFrame, col: str, top_frac: float = 0.20, min_hist: int = 40) -> np.ndarray:
    """Strictly causal expanding quantile flag: 1.0 iff score >= trailing historical (1 - top_frac) quantile."""
    s_df = df.sort_values(["pub_date", "document_id"])
    vals = s_df[col].to_numpy(dtype=np.float64)
    flags = np.zeros(len(vals), dtype=np.float64)
    hist: List[float] = []
    q_cut = 1.0 - float(top_frac)
    for i, v in enumerate(vals):
        if np.isfinite(v):
            if len(hist) >= min_hist:
                th = float(np.quantile(hist, q_cut))
                flags[i] = 1.0 if v >= th else 0.0
            else:
                # Warmup before 40 historical WF events: conservative fixed probability threshold 0.25
                flags[i] = 1.0 if v >= 0.25 else 0.0
            hist.append(float(v))
    out = np.zeros(len(df), dtype=np.float64)
    out[s_df.index.to_numpy()] = flags
    return out


def _evaluate_bt_full_h5(
    name: str,
    group_tag: str,
    bt,
    bt_base,
    panel,
    cfg: V2ResearchConfig,
    rebal_indices: np.ndarray,
    triggered_by_k: Optional[Dict[int, set]] = None,
    captured_targets: Optional[List[Tuple[int, Dict[int, float], Dict[int, float]]]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute all 15+ TS-T09-H5 metrics, paired daily NW + block bootstrap, attribution & cost stress."""
    d_arr = bt_base.dates
    m = full_portfolio_metrics(d_arr, bt.nav, bt.bench_nav, WF_START, WF_END, bt.rebal_dates, bt.rebal_turnovers)
    pair = paired_strategy_comparison(d_arr, bt.nav, bt_base.nav, bt_base.bench_nav, WF_START, WF_END, n_boot=600)

    r_s = pd.Series(bt.nav).pct_change().dropna().to_numpy()
    r_b = pd.Series(bt.bench_nav).pct_change().dropna().to_numpy()
    act = r_s - r_b
    cvar1 = float(act[act <= float(np.quantile(act, 0.01))].mean())
    cvar5 = float(act[act <= float(np.quantile(act, 0.05))].mean())
    neg_act = act[act < 0.0]
    down_vol = float(np.sqrt(np.mean(neg_act ** 2)) * np.sqrt(242.0)) if len(neg_act) >= 5 else 0.0

    # Active share, industry deviation, top-10 concentration (HHI)
    acts, inds, hhIs = [], [], []
    for k, wp_d in zip(rebal_indices, bt.rebal_weights):
        vm = panel.valid_mask[int(k)]
        slots = np.where(vm)[0]
        sids = panel.member_idx[int(k), slots]
        wb = compute_base_weights(panel, int(k), vm, method="raw_float_mv_cap2", float_mv_cap=0.02)[slots]
        wp = np.array([wp_d.get(int(s), 0.0) for s in sids])
        wp = wp / max(wp.sum(), 1e-12)
        acts.append(float(0.5 * np.abs(wp - wb).sum()))
        hhIs.append(float(np.sum(wp ** 2)))
        ind_a = panel.industry_id[int(k), slots].astype(int)
        inds.append(max((abs(float(wp[ind_a == g].sum() - wb[ind_a == g].sum())) for g in np.unique(ind_a) if g >= 0), default=0.0))

    # Risk-stock coverage & actual exit rate on triggered held positions
    n_trig_pairs = 0
    n_held_trig = 0
    n_held_exited = 0
    if captured_targets and triggered_by_k:
        for (k_i, prev_w_i, _), exec_w_i in zip(captured_targets, bt.rebal_weights):
            tset = triggered_by_k.get(int(k_i), set())
            n_trig_pairs += len(tset)
            for sid in tset:
                if prev_w_i.get(sid, 0.0) > 1e-8:
                    n_held_trig += 1
                    if exec_w_i.get(sid, 0.0) <= 1e-8:
                        n_held_exited += 1

    attr = decompose_portfolio_attribution(panel, cfg, bt, bt_base, triggered_by_k or {}) if name != bt_base.name else {}

    row = {
        "Group": group_tag,
        "Variant": name,
        "Net_Excess_Ann": round(m["Ann_Excess_Geo"], 5),
        "IR": round(m["IR"], 4),
        "TE": round(m["TE"], 5),
        "Rel_MaxDD": round(m["Rel_MaxDD"], 5),
        "Active_CVaR1": round(cvar1, 6),
        "Active_CVaR5": round(cvar5, 6),
        "Downside_Vol": round(down_vol, 5),
        "Beta": round(m["Beta"], 4),
        "Avg_Max_Ind_Dev": round(float(np.mean(inds)), 5),
        "Active_Share": round(float(np.mean(acts)), 4),
        "HHI_Conc": round(float(np.mean(hhIs)), 5),
        "Turnover_1W": round(m["Ann_OneWay_Turnover"], 4),
        "Est_Cost_Drag_Ann": round(m["Ann_OneWay_Turnover"] * 0.0030, 5),
        "Pair_NetDiff_Ann": round(pair["arith_diff_ann"], 5),
        "Pair_IR_Diff": round(pair["ir_diff"], 4),
        "Pair_NW_t": round(pair["arith_diff_nw_t"], 3),
        "Pair_NW_p": round(pair["arith_diff_nw_p"], 4),
        "Pair_Boot_Lo": round(pair["arith_diff_boot_lo"], 5),
        "Pair_Boot_Hi": round(pair["arith_diff_boot_hi"], 5),
        "Triggered_StockRebals": n_trig_pairs,
        "Held_Triggered": n_held_trig,
        "Actual_Exit_Rate_Pct": round(100.0 * n_held_exited / max(n_held_trig, 1), 2) if n_held_trig else np.nan,
        "Attr_Avoided_Risk_bps": attr.get("avoided_risk_stocks_gross_ann_bps", 0.0),
        "Attr_Realloc_bps": attr.get("reallocation_nonrisk_gross_ann_bps", 0.0),
        "Attr_BetaTiming_bps": attr.get("beta_timing_contrib_ann_bps", 0.0),
        "Attr_CostDelta_bps": attr.get("est_cost_delta_ann_bps", 0.0),
        "Attr_Top5_Stock_Conc_Pct": attr.get("top5_stock_abs_contrib_share_pct", np.nan),
        "Attr_Size_Shift_z": attr.get("mean_size_z_shift", 0.0),
        "Attr_Turn_Shift_z": attr.get("mean_turnover_z_shift", 0.0),
    }

    # Cost stress (15 / 20 / 30 bp one-way)
    stress = []
    base_to = float(m["Ann_OneWay_Turnover"])
    for extra_bp in (0, 5, 15):
        s_net = float(m["Ann_Excess_Geo"]) - base_to * 2.0 * (extra_bp / 1e4)
        stress.append({
            "Group": group_tag,
            "Variant": name,
            "Cost_1W_bp": 15 + extra_bp,
            "Stressed_Net_Excess": round(s_net, 5),
            "Stressed_IR": round(s_net / max(float(m["TE"]), 1e-9), 4),
        })
    return row, stress


def main() -> None:
    t0 = time.time()
    pred_dir = t09_out_dir("prediction")
    out_dir = t09_out_dir("portfolio")

    print("[TS-T09-H 1/5] Loading panel, frozen A1 scores & strictly mature WF 2016-2021 OOF risk scores...", flush=True)
    panel = load_v2_panel(panel_13y_path())
    scores = np.load(scores_a1_13y_path())["oos_scores"]
    oof_df = pd.read_parquet(pred_dir / "t09_g_oof_risk_scores_2016_2021.parquet")

    cal = np.asarray(panel.cal_dates).astype(str)
    cal_to_idx = {d: i for i, d in enumerate(cal)}

    # Keep WF 2016-2021 events (plus Dec 2015 for 20td lookback into Jan 2016!)
    wf_ev = oof_df[oof_df["pub_date"].astype(str) >= "2015-11-15"].copy().reset_index(drop=True)
    wf_ev["t_avail"] = wf_ev["first_tradable_at"].astype(str).map(lambda d: cal_to_idx.get(d, -1))
    wf_ev = wf_ev[wf_ev["t_avail"] >= 0].copy().reset_index(drop=True)

    # Compute strictly causal binary trigger flags & continuous scores for P2..P8
    wf_ev["flag_P2_title"] = wf_ev["is_material_risk"].astype(float)
    wf_ev["flag_P3_title_hist"] = (wf_ev["is_material_risk"] & wf_ev["lifecycle_stage_rule"].isin(["FIRST_DISCLOSURE", "ESCALATION"])).astype(float)
    wf_ev["flag_P4_body_rules"] = (
        wf_ev["is_material_risk"]
        & (wf_ev["t09_severity_pdf_enriched"] >= 4.0)
        & (~wf_ev["is_routine_trading"])
    ).astype(float)

    # Strictly causal expanding top-25% OOF risk trigger flags (ZERO test-period quantile peeking!)
    # Match roughly the ~20-25% trigger density of P3 on the event universe for fair apples-to-apples comparison!
    for fcol, src_col in [
        ("flag_P5_best_emb", "prob_FullCov_P5_BestEmb"),
        ("flag_P6_llm_r0", "prob_FullCov_P6_LLM_R0"),
        ("flag_P7_llm_r5", "prob_FullCov_P7_LLM_R5"),
        ("flag_P8_struct_sem", "prob_FullCov_P8_Struct_Sem"),
        ("flag_P8b_m0_struct", "prob_All_M0_Structured_Logit"),
    ]:
        if src_col in wf_ev.columns and wf_ev[src_col].notna().any():
            wf_ev[fcol] = _causal_expanding_rank_flag(wf_ev, src_col, top_frac=0.25, min_hist=40)
            # Also create material-gated semantic flag (combining material risk scope + high semantic risk!)
            wf_ev[fcol + "_matgate"] = np.where(wf_ev["is_material_risk"], _causal_expanding_rank_flag(wf_ev, src_col, top_frac=0.45, min_hist=40), 0.0)
        else:
            wf_ev[fcol] = np.nan

    # Index events by sid for fast O(1) lookup
    ev_by_sid: Dict[int, List[Dict[str, Any]]] = {}
    for r in wf_ev.itertuples(index=False):
        ev_by_sid.setdefault(int(r.sid), []).append(r._asdict())

    cfg = V2ResearchConfig(
        version_tag="T09-H-WF-2016-2021",
        cache_path=panel_13y_path(),
        output_dir=out_dir,
        test_years=WF_YEARS,
        dev_years=WF_YEARS,
        confirm_years=(2022, 2023, 2024, 2025),
    )
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)

    # Run Frozen P0 Baseline
    bt_p0 = run_v2_backtest("P0_B0_Prime_Frozen", panel, make_b0_prime_risk_weight_fn(scores, cfg), cfg)

    # Helper to wrap weight_fn & capture (k, prev_w, tgt_w) + triggered set per k
    def _run_policy_variant(name: str, group: str, policy_hook=None, custom_hook=None, track_flag_col: Optional[str] = None,
                            lag_td: int = 0) -> Tuple[Any, Dict[str, Any], List[Dict[str, Any]]]:
        captured: List[Tuple[int, Dict[int, float], Dict[int, float]]] = []
        trig_by_k: Dict[int, set] = {}

        if track_flag_col is not None:
            for k in rebal_indices:
                k = int(k)
                d_sig = int(panel.signal_cal_idx[k]) - int(lag_td)
                lo_td = d_sig - 20
                vm = panel.valid_mask[k] & np.isfinite(scores[k])
                sids = panel.member_idx[k, np.where(vm)[0]]
                tset = set()
                for s_raw in sids:
                    sid = int(s_raw)
                    recs = ev_by_sid.get(sid)
                    if recs and any(lo_td < int(x["t_avail"]) <= d_sig and float(x.get(track_flag_col, 0.0)) >= 0.5 for x in recs):
                        tset.add(sid)
                trig_by_k[k] = tset

        wfn = make_b0_prime_risk_weight_fn(scores, cfg, custom_hook=custom_hook, risk_policy_hook=policy_hook)

        def _wrapped(k, sig_date, panel_obj, prev_w, state):
            tgt = wfn(k, sig_date, panel_obj, prev_w, state)
            captured.append((int(k), dict(prev_w), dict(tgt)))
            return tgt

        bt = run_v2_backtest(name, panel, _wrapped, cfg)
        row, stress = _evaluate_bt_full_h5(name, group, bt, bt_p0, panel, cfg, rebal_indices, trig_by_k, captured)
        return bt, row, stress

    # Legacy P1 T08 G5 hook (exact bit-for-bit preservation!)
    def _legacy_g5_hook(k, signal_date, panel_obj, slots, stock_ids, z, wb, mult, keep_mask, prev_w, state):
        d_sig = int(panel_obj.signal_cal_idx[k])
        lo_td = d_sig - 20
        new_mult, new_keep = mult.copy(), keep_mask.copy()
        for j, sid_raw in enumerate(stock_ids):
            recs = ev_by_sid.get(int(sid_raw))
            if recs and any(lo_td < int(x["t_avail"]) <= d_sig and bool(x["is_material_risk"]) and str(x["novelty_status"]) in ("FIRST_DISCLOSURE", "ESCALATION") for x in recs):
                new_keep[j] = False
        return new_mult, new_keep

    all_rows: List[Dict[str, Any]] = []
    all_stress: List[Dict[str, Any]] = []
    yearly_curves: Dict[str, pd.DataFrame] = {}
    nav_curves: Dict[str, np.ndarray] = {"dates": bt_p0.dates, "bench_nav": bt_p0.bench_nav, "P0_B0_Prime_Frozen": bt_p0.nav}

    r0, s0 = _evaluate_bt_full_h5("P0_B0_Prime_Frozen", "H1_MAIN_LADDER", bt_p0, bt_p0, panel, cfg, rebal_indices)
    all_rows.append(r0)
    all_stress.extend(s0)
    yearly_curves["P0_B0_Prime_Frozen"] = bt_p0.yearly_table

    print("[TS-T09-H 2/5] Running Pre-Registered Portfolio Ladder P1..P8 (Strict Post-Projection HARD_EXCLUDE)...", flush=True)
    bt_p1, r1, s1 = _run_policy_variant("P1_Legacy_T08_G5", "H1_MAIN_LADDER", custom_hook=_legacy_g5_hook, track_flag_col="flag_P3_title_hist")
    all_rows.append(r1); all_stress.extend(s1); nav_curves["P1_Legacy_T08_G5"] = bt_p1.nav; yearly_curves["P1_Legacy_T08_G5"] = bt_p1.yearly_table

    ladder_specs = [
        ("P2_Title_Rules_HardExcl", "flag_P2_title"),
        ("P3_Title_Hist_HardExcl", "flag_P3_title_hist"),
        ("P4_Body_Rules_HardExcl", "flag_P4_body_rules"),
        ("P5_Best_Emb_HardExcl", "flag_P5_best_emb"),
        ("P6_LLM_SingleDoc_HardExcl", "flag_P6_llm_r0"),
        ("P7_LLM_HistEnh_HardExcl", "flag_P7_llm_r5"),
        ("P8_Struct_Plus_Sem_HardExcl", "flag_P8_struct_sem"),
        ("P8b_M0_Struct_Only_HardExcl", "flag_P8b_m0_struct"),
    ]
    bt_map: Dict[str, Any] = {"P0_B0_Prime_Frozen": bt_p0, "P1_Legacy_T08_G5": bt_p1}
    for pname, fcol in ladder_specs:
        if fcol not in wf_ev.columns or not wf_ev[fcol].notna().any():
            all_rows.append({"Group": "H1_MAIN_LADDER", "Variant": pname, "Net_Excess_Ann": np.nan})
            continue
        hook = build_event_risk_policy_hook(ev_by_sid, mode="HARD_EXCLUDE", score_key=fcol, high_thresh=0.5, lookback_td=20)
        bt, rr, ss = _run_policy_variant(pname, "H1_MAIN_LADDER", policy_hook=hook, track_flag_col=fcol)
        all_rows.append(rr); all_stress.extend(ss)
        bt_map[pname] = bt; nav_curves[pname] = bt.nav; yearly_curves[pname] = bt.yearly_table

    print("[TS-T09-H 3/5] Running H2 Risk Mechanisms & Event-Triggered Daily Risk Overlay vs Biweekly...", flush=True)
    # Compare mechanisms on P3 (strongest rule+history) AND P7/P8 (best semantic / combined)
    prob_col_sem = "prob_FullCov_P8_Struct_Sem" if "prob_FullCov_P8_Struct_Sem" in wf_ev.columns else "prob_FullCov_P5_BestEmb"
    mech_specs = [
        ("H2_P3_Tiered_Decay10d_Recov", build_event_risk_policy_hook(ev_by_sid, mode="TIERED_DOWNWEIGHT", score_key="flag_P3_title_hist", high_thresh=0.75, med_thresh=0.35, lookback_td=25, decay_halflife_td=10.0, enable_mitigation_recovery=True), "flag_P3_title_hist"),
        ("H2_P8_Continuous_Prob_Penalty", build_event_risk_policy_hook(ev_by_sid, mode="CONTINUOUS_PROB_PENALTY", score_key=prob_col_sem, med_thresh=0.18, penalty_lambda=4.0, lookback_td=20, decay_halflife_td=15.0, enable_mitigation_recovery=True), "flag_P8_struct_sem"),
        ("H2_P8_Tiered_HighHard_MedNoBuy", build_event_risk_policy_hook(ev_by_sid, mode="TIERED_DOWNWEIGHT", score_key=prob_col_sem, high_thresh=0.30, med_thresh=0.20, lookback_td=20), "flag_P8_struct_sem"),
    ]
    for mname, mhook, fcol in mech_specs:
        bt, rr, ss = _run_policy_variant(mname, "H2_MECHANISM", policy_hook=mhook, track_flag_col=fcol)
        all_rows.append(rr); all_stress.extend(ss); nav_curves[mname] = bt.nav

    # Event-Triggered DAILY Risk Overlay on P3 & P8!
    overlay_diagnostics: Dict[str, Any] = {}
    for oname, fcol, rmode in [
        ("H2_P3_DailyOverlay_Cash", "flag_P3_title_hist", "cash_until_rebal"),
        ("H2_P3_DailyOverlay_ProRata", "flag_P3_title_hist", "pro_rata_held"),
        ("H2_P8_DailyOverlay_Cash", "flag_P8_struct_sem", "cash_until_rebal"),
        ("H2_P8_DailyOverlay_ProRata", "flag_P8_struct_sem", "pro_rata_held"),
    ]:
        if fcol not in wf_ev.columns or not wf_ev[fcol].notna().any():
            continue
        daily_trigs: Dict[int, List[int]] = {}
        for r in wf_ev.itertuples(index=False):
            if float(getattr(r, fcol)) >= 0.5:
                daily_trigs.setdefault(int(r.t_avail), []).append(int(r.sid))
        hook = build_event_risk_policy_hook(ev_by_sid, mode="FORCED_EXIT_WHEN_TRADABLE", score_key=fcol, high_thresh=0.5, lookback_td=20)
        wfn = make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=hook)
        bt_ov, ov_st = run_v2_backtest_with_daily_risk_overlay(oname, panel, wfn, cfg, daily_trigs, reinvest_mode=rmode)
        rr, ss = _evaluate_bt_full_h5(oname, "H2_DAILY_OVERLAY", bt_ov, bt_p0, panel, cfg, rebal_indices)
        rr["Overlay_Triggers_Held"] = ov_st["n_overlay_trigger_held"]
        rr["Overlay_Day0_Exits"] = ov_st["n_overlay_executed_day0"]
        rr["Overlay_Locked_Day0"] = ov_st["n_overlay_locked_day0"]
        rr["Overlay_Later_Unlocked_Exits"] = ov_st["n_overlay_unlocked_later_exit"]
        rr["Overlay_Extra_Turnover_Ann"] = ov_st["overlay_ann_oneway_turnover"]
        all_rows.append(rr); all_stress.extend(ss)
        nav_curves[oname] = bt_ov.nav
        overlay_diagnostics[oname] = {k: v for k, v in ov_st.items() if k != "overlay_exit_events"}

    print("[TS-T09-H 4/5] Running Complete 11-Way Placebo Suite (anchored to P3 trigger count & structure)...", flush=True)
    # Build exact P3 triggered set per rebalance k for matched-count / matched-industry / matched-cap placebos!
    p3_trig_by_k: Dict[int, List[int]] = {}
    for k in rebal_indices:
        k = int(k)
        d_sig = int(panel.signal_cal_idx[k])
        lo_td = d_sig - 20
        vm = panel.valid_mask[k] & np.isfinite(scores[k])
        sids = panel.member_idx[k, np.where(vm)[0]]
        p3_trig_by_k[k] = [
            int(s) for s in sids
            if ev_by_sid.get(int(s)) and any(lo_td < int(x["t_avail"]) <= d_sig and float(x["flag_P3_title_hist"]) >= 0.5 for x in ev_by_sid[int(s)])
        ]

    rng_pl = np.random.default_rng(2026)

    def _make_matched_placebo_hook(pl_mode: str):
        # Pre-sample deterministic excluded sids per rebalance k so backtest is 100% reproducible!
        ex_map: Dict[int, set] = {}
        for k in rebal_indices:
            k = int(k)
            vm = panel.valid_mask[k] & np.isfinite(scores[k])
            slots = np.where(vm)[0]
            sids = panel.member_idx[k, slots].astype(int)
            ind_a = panel.industry_id[k, slots].astype(int)
            mv_a = np.log1p(np.maximum(panel.raw_float_mv[k, slots].astype(float), 0.0))
            tn_a = np.where(np.isfinite(panel.X_tab[k, slots, 12]), panel.X_tab[k, slots, 12].astype(float), 0.0)
            sc_a = scores[k, slots].astype(float)

            trigs = p3_trig_by_k[k]
            n_t = len(trigs)
            if n_t == 0:
                ex_map[k] = set()
                continue
            trig_set = set(trigs)
            non_trig_idx = [i for i, s in enumerate(sids) if int(s) not in trig_set]

            chosen: set = set()
            if pl_mode == "random":
                pick = rng_pl.choice(non_trig_idx, size=min(n_t, len(non_trig_idx)), replace=False)
                chosen = {int(sids[i]) for i in pick}
            elif pl_mode == "same_industry":
                sid_to_pos = {int(s): i for i, s in enumerate(sids)}
                for ts in trigs:
                    pos = sid_to_pos.get(ts)
                    if pos is None:
                        continue
                    cands = [i for i in non_trig_idx if ind_a[i] == ind_a[pos] and int(sids[i]) not in chosen]
                    if not cands:
                        cands = [i for i in non_trig_idx if int(sids[i]) not in chosen]
                    if cands:
                        chosen.add(int(sids[int(rng_pl.choice(cands))]))
            elif pl_mode == "same_cap_liq":
                sid_to_pos = {int(s): i for i, s in enumerate(sids)}
                mv_z = (mv_a - np.mean(mv_a)) / max(float(np.std(mv_a)), 1e-8)
                tn_z = (tn_a - np.mean(tn_a)) / max(float(np.std(tn_a)), 1e-8)
                for ts in trigs:
                    pos = sid_to_pos.get(ts)
                    if pos is None:
                        continue
                    cands = [i for i in non_trig_idx if int(sids[i]) not in chosen]
                    if cands:
                        dists = [(mv_z[i] - mv_z[pos]) ** 2 + (tn_z[i] - tn_z[pos]) ** 2 for i in cands]
                        chosen.add(int(sids[cands[int(np.argmin(dists))]]))
            elif pl_mode == "equal_count_low_v2":
                order_low = np.argsort(sc_a)
                for idx_l in order_low:
                    if len(chosen) >= n_t:
                        break
                    chosen.add(int(sids[idx_l]))
            ex_map[k] = chosen

        def _pol(k, signal_date, panel_obj, slots, stock_ids, z, wb, prev_w, state):
            tset = ex_map.get(int(k), set())
            return {int(s): {"action": "HARD_EXCLUDE"} for s in stock_ids if int(s) in tset}
        return _pol, ex_map

    # PL01-PL04 matched exclusions
    for pl_name, pl_m in [
        ("PL01_Random_Stock_Exclude", "random"),
        ("PL02_Same_Industry_Match", "same_industry"),
        ("PL03_Same_Cap_Liq_Match", "same_cap_liq"),
        ("PL04_Equal_Count_Lowest_V2", "equal_count_low_v2"),
    ]:
        ph, emap = _make_matched_placebo_hook(pl_m)
        bt_pl = run_v2_backtest(pl_name, panel, make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=ph), cfg)
        rr, ss = _evaluate_bt_full_h5(pl_name, "H4_PLACEBO", bt_pl, bt_p0, panel, cfg, rebal_indices, emap)
        all_rows.append(rr); all_stress.extend(ss)

    # PL05: Equal Turnover Budget Placebo (relax NTR slightly from 0.20 -> 0.165 to spend ~+0.16x extra turnover purely on Alpha!)
    wfn_eq_to = make_t07_portfolio_weight_fn(
        scores, cfg, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.165,
        beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp", exact_ind_projection=True,
    )
    bt_pl5 = run_v2_backtest("PL05_Equal_Turnover_Budget", panel, wfn_eq_to, cfg)
    r_pl5, s_pl5 = _evaluate_bt_full_h5("PL05_Equal_Turnover_Budget", "H4_PLACEBO", bt_pl5, bt_p0, panel, cfg, rebal_indices)
    all_rows.append(r_pl5); all_stress.extend(s_pl5)

    # PL06: Routine Notice Only Placebo
    wf_ev["flag_PL06_routine"] = (wf_ev["is_routine_trading"] & (~wf_ev["is_material_risk"])).astype(float)
    # PL07: Random Risk Score over same event pool (top 25%)
    wf_ev["flag_PL07_rand_score"] = (rng_pl.random(len(wf_ev)) >= 0.75).astype(float)
    # PL08: Shuffled Text-Stock Identity within same year!
    shuf_src = "flag_P8_struct_sem" if wf_ev["flag_P8_struct_sem"].notna().any() else "flag_P3_title_hist"
    wf_ev["flag_PL08_shuf_text_stock"] = wf_ev[shuf_src].copy()
    for _, grp_idx in wf_ev.groupby("pub_year").groups.items():
        wf_ev.loc[grp_idx, "flag_PL08_shuf_text_stock"] = rng_pl.permutation(wf_ev.loc[grp_idx, shuf_src].to_numpy())

    # Rebuild sid index with placebo flags
    ev_by_sid_pl: Dict[int, List[Dict[str, Any]]] = {}
    for r in wf_ev.itertuples(index=False):
        ev_by_sid_pl.setdefault(int(r.sid), []).append(r._asdict())

    for pl_name, fcol, lag_d in [
        ("PL06_Routine_Notice_Only", "flag_PL06_routine", 0),
        ("PL07_Random_Risk_Score", "flag_PL07_rand_score", 0),
        ("PL08_Shuffled_Text_Stock", "flag_PL08_shuf_text_stock", 0),
        ("PL09_Delayed_Signal_Plus10td", "flag_P3_title_hist", 10),
    ]:
        def _mk_lag_hook(col_k: str, lag_k: int):
            def _pol(k, signal_date, panel_obj, slots, stock_ids, z, wb, prev_w, state):
                d_sig = int(panel_obj.signal_cal_idx[k]) - lag_k
                lo_td = d_sig - 20
                out = {}
                for s_raw in stock_ids:
                    sid = int(s_raw)
                    recs = ev_by_sid_pl.get(sid)
                    if recs and any(lo_td < int(x["t_avail"]) <= d_sig and float(x.get(col_k, 0.0)) >= 0.5 for x in recs):
                        out[sid] = {"action": "HARD_EXCLUDE"}
                return out
            return _pol

        bt_p = run_v2_backtest(pl_name, panel, make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=_mk_lag_hook(fcol, lag_d)), cfg)
        rr, ss = _evaluate_bt_full_h5(pl_name, "H4_PLACEBO", bt_p, bt_p0, panel, cfg, rebal_indices)
        all_rows.append(rr); all_stress.extend(ss)

    # Note: PL10 (Title Only) = P2_Title_Rules_HardExcl and PL11 (History Removed) = P6_LLM_SingleDoc_HardExcl — already directly in H1_MAIN_LADDER!

    print("[TS-T09-H 5/5] Exporting portfolio tables, yearly breakdowns, NAV series & attribution summary...", flush=True)
    df_h5 = pd.DataFrame(all_rows)
    df_h5.to_csv(out_dir / "h5_portfolio_risk_and_placebos_wf.csv", index=False)
    pd.DataFrame(all_stress).to_csv(out_dir / "h5_portfolio_cost_stress_wf.csv", index=False)

    # Export yearly comparison for main ladder
    yr_frames = []
    for vn, yt in yearly_curves.items():
        ycopy = yt.copy()
        ycopy.insert(0, "Variant", vn)
        yr_frames.append(ycopy)
    pd.concat(yr_frames, ignore_index=True).to_csv(out_dir / "h5_yearly_breakdown_wf.csv", index=False)

    # Save daily NAV curves for plotting (figures 12 & 13!)
    np.savez_compressed(out_dir / "h5_daily_nav_curves_wf.npz", **nav_curves)

    # Paired head-to-head: Best Semantic (P5/P7/P8) vs P3 (Title+History Rule) & P2 (Title Rule)!
    h2h_rows = []
    for va in ["P4_Body_Rules_HardExcl", "P5_Best_Emb_HardExcl", "P6_LLM_SingleDoc_HardExcl", "P7_LLM_HistEnh_HardExcl", "P8_Struct_Plus_Sem_HardExcl", "P8b_M0_Struct_Only_HardExcl"]:
        if va not in bt_map:
            continue
        for vb in ["P2_Title_Rules_HardExcl", "P3_Title_Hist_HardExcl"]:
            if vb not in bt_map:
                continue
            pr = paired_strategy_comparison(bt_p0.dates, bt_map[va].nav, bt_map[vb].nav, bt_p0.bench_nav, WF_START, WF_END, n_boot=600)
            h2h_rows.append({
                "Variant_A": va, "Variant_B": vb,
                "Arith_Diff_Ann": round(pr["arith_diff_ann"], 5),
                "IR_Diff": round(pr["ir_diff"], 4),
                "NW_t": round(pr["arith_diff_nw_t"], 3),
                "NW_p": round(pr["arith_diff_nw_p"], 4),
                "Boot_Lo": round(pr["arith_diff_boot_lo"], 5),
                "Boot_Hi": round(pr["arith_diff_boot_hi"], 5),
            })
    pd.DataFrame(h2h_rows).to_csv(out_dir / "h4_semantic_vs_rule_head_to_head.csv", index=False)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_WF_2016_2021_ONLY (ZERO 2022-2026 touched)",
        "main_ladder_and_placebos": all_rows,
        "daily_overlay_diagnostics": overlay_diagnostics,
        "semantic_vs_rule_h2h": h2h_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "t09_h_portfolio_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== TS-T09-H Portfolio Integration, Daily Overlay & 11-Way Placebos (WF 2016-2021) ===")
    cols_show = ["Group", "Variant", "Net_Excess_Ann", "IR", "Rel_MaxDD", "Active_CVaR5", "Beta", "Turnover_1W", "Pair_IR_Diff", "Pair_NW_t", "Pair_NW_p"]
    print(df_h5[[c for c in cols_show if c in df_h5.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
