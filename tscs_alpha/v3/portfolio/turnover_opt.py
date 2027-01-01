"""Turnover source & trade-value decomposition + Pre-registered Turnover Optimization Engine (TS-T07 C)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tscs_alpha.v2.backtest import V2BacktestResult, WeightFn, get_oos_rebalance_indices_v2
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import V2PanelData
from tscs_alpha.v2.portfolio import (
    _apply_industry_deviation_cap,
    cap_and_renormalize,
    compute_base_weights,
    estimate_pit_stock_betas,
    standardize_scores,
)

from .constraints import (
    apply_portfolio_beta_control,
    compute_base_weights_v3,
    estimate_pit_stock_betas_v3,
    orthogonalize_scores_style_v3,
    project_industry_and_box_simplex,
)


def analyze_turnover_and_trade_value(
    panel: V2PanelData,
    oos_scores: np.ndarray,
    bt: V2BacktestResult,
    captured_prev_w: Dict[int, Dict[int, float]],
    cfg: V2ResearchConfig,
    start_date: str = "2013-01-01",
    end_date: str = "2021-12-31",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deeply decompose turnover sources AND realized gross/net value of every trade bucket (TS-T07 C2).

    Returns:
      1) bucket_summary_df : turnover, gross value (bps/yr), cost (bps/yr), net value (bps/yr) per trade type
      2) signal_bucket_df  : marginal trade value by standardized score quintile/boundary zone
      3) per_rebal_df      : rebalance-by-rebalance turnover & trade value ledger
    """
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)
    trade_records: List[Dict[str, Any]] = []
    rebal_rows: List[Dict[str, Any]] = []
    prev_post_w_map: Optional[Dict[int, float]] = None

    ema_state: Dict[int, float] = {}
    alpha_ema = float(cfg.signal_ema_alpha)

    for i_reb, (k, w_post) in enumerate(zip(rebal_indices, bt.rebal_weights)):
        k = int(k)
        d = int(panel.exec_cal_idx[k])
        date_str = str(panel.cal_dates[d])
        # Always advance causal EMA identically to V2 so z-scores match exactly
        vm = panel.valid_mask[k] & np.isfinite(oos_scores[k])
        slots = np.where(vm)[0]
        sids = panel.member_idx[k, slots]
        raw_k = oos_scores[k, slots].astype(np.float64)
        smoothed = np.empty(len(slots), dtype=np.float64)
        for j, sid_raw in enumerate(sids):
            sid = int(sid_raw)
            val = alpha_ema * float(raw_k[j]) + (1.0 - alpha_ema) * ema_state[sid] if (sid in ema_state and alpha_ema < 1.0) else float(raw_k[j])
            ema_state[sid] = val
            smoothed[j] = val

        full_sm = np.zeros(panel.member_idx.shape[1], dtype=np.float64)
        full_sm[slots] = smoothed
        z_full = standardize_scores(full_sm, vm, industry_id=panel.industry_id[k], mode="within_industry")
        z_orth = orthogonalize_scores_style_v3(
            z_full[slots], panel, k, slots, beta_method="vasicek_120d", beta_strength=0.35, vol_strength=0.35
        )
        z_map = {int(sids[j]): float(z_orth[j]) for j in range(len(slots))}
        z_cut50 = float(np.percentile(z_orth, 50.0)) if len(z_orth) else 0.0
        members_set = set(int(s) for s in sids)

        if date_str < start_date or date_str > end_date or i_reb == 0:
            prev_post_w_map = dict(w_post)
            continue

        # Pre-trade drifted weights at open[d]
        w_pre = captured_prev_w.get(d, {})
        # Next biweekly open-to-open return for every stock touched (realized value of the trade!)
        e_start = d
        e_end = int(panel.exec_cal_idx[k + cfg.horizon_steps]) if (k + cfg.horizon_steps < len(panel.exec_cal_idx)) else -1
        if e_end < 0:
            prev_post_w_map = dict(w_post)
            continue

        # Benchmark active reference: proxy base-weighted return of current members over [e_start, e_end]
        p0_mem = panel.hfq_open[e_start, sids].astype(np.float64)
        p1_mem = panel.hfq_open[e_end, sids].astype(np.float64)
        ok_mem = np.isfinite(p0_mem) & (p0_mem > 0) & np.isfinite(p1_mem) & (p1_mem > 0)
        wb_slots = compute_base_weights(panel, k, vm, method="raw_float_mv_cap2", float_mv_cap=0.02)[slots]
        ret_mem = np.where(ok_mem, p1_mem / np.where(ok_mem, p0_mem, 1.0) - 1.0, 0.0)
        wb_ok = np.where(ok_mem, wb_slots, 0.0)
        bench_ret_2w = float(np.sum(wb_ok * ret_mem) / max(float(wb_ok.sum()), 1e-12))

        buy_fee_r = cfg.buy_fee_rate
        sell_fee_r = cfg.sell_fee_before_stamp_cut if date_str < cfg.stamp_cut_date else cfg.sell_fee_after_stamp_cut

        # Price-drift decomposition: compare w_pre (drifted) vs prev_post_w (previous rebalance post-trade)
        # If trade moves w back toward prev_post_w (opposite sign of drift), that portion is drift-rebalance!
        all_s = set(w_pre) | set(w_post)
        reb_stats = {
            "date": date_str,
            "total_oneway": 0.0,
            "exit_index_removed": 0.0,
            "exit_boundary_50pct": 0.0,
            "exit_deep_signal": 0.0,
            "entry_boundary_50pct": 0.0,
            "entry_high_conviction": 0.0,
            "resize_tiny_lt15bp": 0.0,
            "resize_med_15_40bp": 0.0,
            "resize_large_ge40bp": 0.0,
            "drift_rebalance_share": 0.0,
        }

        for s in all_s:
            wp0 = float(w_pre.get(s, 0.0))
            wp1 = float(w_post.get(s, 0.0))
            dw = wp1 - wp0
            abs_dw = abs(dw)
            if abs_dw < 1e-8:
                continue

            p0 = float(panel.hfq_open[e_start, s])
            p1 = float(panel.hfq_open[e_end, s])
            if np.isfinite(p0) and p0 > 0 and np.isfinite(p1) and p1 > 0:
                r_s = p1 / p0 - 1.0
            else:
                r_s = bench_ret_2w
            active_r = r_s - bench_ret_2w
            gross_val = dw * active_r
            fee_r = buy_fee_r if dw > 0 else sell_fee_r
            cost_val = abs_dw * fee_r
            net_val = gross_val - cost_val

            z_val = z_map.get(s, np.nan)
            dist_cut = (z_val - z_cut50) if np.isfinite(z_val) else np.nan
            in_mem = s in members_set

            # Classify trade bucket cleanly
            if wp1 <= 1e-9 and wp0 > 1e-9:
                if not in_mem:
                    bucket = "exit_index_removed"
                elif np.isfinite(dist_cut) and abs(dist_cut) <= 0.40:
                    bucket = "exit_boundary_50pct"
                else:
                    bucket = "exit_deep_signal"
            elif wp0 <= 1e-9 and wp1 > 1e-9:
                if np.isfinite(dist_cut) and dist_cut <= 0.40:
                    bucket = "entry_boundary_50pct"
                else:
                    bucket = "entry_high_conviction"
            else:
                if abs_dw < 0.0015:
                    bucket = "resize_tiny_lt15bp"
                elif abs_dw < 0.0040:
                    bucket = "resize_med_15_40bp"
                else:
                    bucket = "resize_large_ge40bp"

            # Pure price-drift portion of resize
            drift_part = 0.0
            if prev_post_w_map is not None and wp0 > 1e-9 and wp1 > 1e-9 and s in prev_post_w_map:
                w_old = prev_post_w_map[s]
                drift = wp0 - w_old
                if drift * dw < 0:
                    drift_part = min(abs_dw, abs(drift))

            reb_stats["total_oneway"] += 0.5 * abs_dw
            reb_stats[bucket] += 0.5 * abs_dw
            reb_stats["drift_rebalance_share"] += 0.5 * drift_part

            # Signal strength zone
            if not np.isfinite(z_val):
                sig_zone = "non_member_or_missing"
            elif z_val < -0.5:
                sig_zone = "z_lt_-0.5"
            elif z_val < 0.0:
                sig_zone = "z_-0.5_to_0.0_cutoff"
            elif z_val < 0.4:
                sig_zone = "z_0.0_to_+0.4_boundary"
            elif z_val < 1.0:
                sig_zone = "z_+0.4_to_+1.0_mid"
            else:
                sig_zone = "z_ge_+1.0_top"

            trade_records.append({
                "date": date_str,
                "bucket": bucket,
                "sig_zone": sig_zone,
                "side": "BUY" if dw > 0 else "SELL",
                "abs_dw": abs_dw,
                "oneway_to": 0.5 * abs_dw,
                "drift_oneway": 0.5 * drift_part,
                "gross_val": gross_val,
                "cost_val": cost_val,
                "net_val": net_val,
            })

        rebal_rows.append(reb_stats)
        prev_post_w_map = dict(w_post)

    tr_df = pd.DataFrame(trade_records)
    reb_df = pd.DataFrame(rebal_rows)
    n_years = max(len(reb_df) / 26.0, 1e-6)

    def _agg(df_in: pd.DataFrame, col: str) -> pd.DataFrame:
        if df_in.empty:
            return pd.DataFrame()
        g = df_in.groupby(col).agg(
            n_trades=("abs_dw", "size"),
            ann_oneway_turnover=("oneway_to", lambda s: s.sum() / n_years),
            ann_gross_bps=("gross_val", lambda s: s.sum() / n_years * 1e4),
            ann_cost_bps=("cost_val", lambda s: s.sum() / n_years * 1e4),
            ann_net_bps=("net_val", lambda s: s.sum() / n_years * 1e4),
            avg_trade_abs_bp=("abs_dw", lambda s: s.mean() * 1e4),
        ).reset_index()
        tot_to = g["ann_oneway_turnover"].sum()
        g["turnover_share_pct"] = g["ann_oneway_turnover"] / max(tot_to, 1e-12) * 100.0
        g["gross_bps_per_1x_to"] = g["ann_gross_bps"] / np.maximum(g["ann_oneway_turnover"], 1e-6)
        g["net_bps_per_1x_to"] = g["ann_net_bps"] / np.maximum(g["ann_oneway_turnover"], 1e-6)
        return g.sort_values("ann_oneway_turnover", ascending=False).reset_index(drop=True)

    return _agg(tr_df, "bucket"), _agg(tr_df, "sig_zone"), reb_df


def make_t07_portfolio_weight_fn(
    oos_scores: np.ndarray,
    cfg: V2ResearchConfig,
    # Base & standardization
    base_method: str = "raw_float_mv_cap2",
    float_mv_cap: float = 0.02,
    score_std_mode: str = "within_industry",
    # Style orthogonalization (D2/D3)
    beta_method: str = "vasicek_120d",
    beta_orth_strength: float = 0.35,
    vol_orth_strength: float = 0.35,
    turn_orth_strength: float = 0.0,
    # Tilt & tail drop
    tilt_mode: str = "exp",
    gamma: float = 1.5,
    cap_mult: float = 6.0,
    min_mult: float = 0.0,
    tail_drop_pct: Optional[float] = 0.50,
    # C3-1 Signal smoothing
    ema_alpha: float = 0.50,
    # C3-2 Rebalance frequency & staggered tranches
    rebalance_stride: int = 1,
    n_staggered_tranches: int = 1,
    # C3-3 Hysteresis (only applies when buy_rank_pct / sell_rank_pct set)
    hyst_buy_pct: Optional[float] = None,   # e.g. 0.60 means enter only if rank_pct >= 0.60 (top 40%)
    hyst_sell_pct: Optional[float] = None,  # e.g. 0.40 means exit only if rank_pct < 0.40 (bottom 40%)
    # C3-4 No-Trade Region (applied against actual drifted prev_weights!)
    ntr_abs: float = 0.0,        # fixed weight-diff band e.g. 0.0025 (25bp)
    ntr_rel: float = 0.0,        # relative band e.g. 0.30 (30% of current holding weight)
    ntr_trade_to_edge: bool = True,  # Davis-Norman trade-to-boundary vs jump-to-target
    # C3-6 Marginal net benefit gate (strictly causal trailing calibration!)
    marginal_benefit_mult: float = 0.0,  # >0 enables expected alpha vs cost hurdle
    round_trip_cost_est: float = 0.0030,
    # Exact industry cap (F6 fix) & Beta control (D2)
    exact_ind_projection: bool = True,
    ind_dev_cap: Optional[float] = 0.015,
    max_stock_weight: float = 0.030,
    beta_bounds: Optional[Tuple[float, float]] = None,
    beta_ctrl_mode: str = "hard_qp",
    beta_soft_penalty: float = 0.5,
    # Optional stock-level exemption / risk mask hook (legacy T07/T08 — preserved bit-for-bit!)
    custom_hook: Optional[Any] = None,
    # TS-T09-A4 explicit post-projection risk policy hook & audit sink
    # Hook returns dict[int(sid), dict(action=..., mult_scale=..., gradual_factor=...)]
    # Supported actions:
    #   SOFT_PENALTY | NO_NEW_BUY | NO_WEIGHT_INCREASE | GRADUAL_EXIT | HARD_EXCLUDE | FORCED_EXIT_WHEN_TRADABLE
    risk_policy_hook: Optional[Any] = None,
    risk_audit_sink: Optional[List[Dict[str, Any]]] = None,
    # TS-T12 optional post-EMA score overlay (preserves frozen A1 EMA bit-for-bit!) & layer transmission sink
    post_ema_overlay_fn: Optional[Any] = None,
    transmission_sink: Optional[List[Dict[str, Any]]] = None,
) -> WeightFn:
    """Unified, strictly causal TS-T07 portfolio constructor supporting all C3/D2/F3/F4 mechanisms."""

    def _compute_single_tranche_target(
        k: int,
        signal_date: str,
        panel: V2PanelData,
        prev_w: Dict[int, float],
        state: Dict[str, Any],
    ) -> Dict[int, float]:
        vm = panel.valid_mask[k] & np.isfinite(oos_scores[k])
        slots = np.where(vm)[0]
        if len(slots) == 0:
            return dict(prev_w)

        prev_ema: Dict[int, float] = state.setdefault("ema_scores", {})
        raw_k = oos_scores[k, slots].astype(np.float64)
        stock_ids = panel.member_idx[k, slots]
        smoothed = np.empty(len(slots), dtype=np.float64)
        for i, s_id in enumerate(stock_ids):
            sid = int(s_id)
            if sid in prev_ema and ema_alpha < 1.0:
                val = float(ema_alpha) * float(raw_k[i]) + (1.0 - float(ema_alpha)) * prev_ema[sid]
            else:
                val = float(raw_k[i])
            prev_ema[sid] = val
            smoothed[i] = val

        full_sm = np.zeros(panel.member_idx.shape[1], dtype=np.float64)
        full_sm[slots] = smoothed
        z_full = standardize_scores(full_sm, vm, industry_id=panel.industry_id[k], mode=score_std_mode)
        z = z_full[slots]
        if beta_orth_strength > 0.0 or vol_orth_strength > 0.0 or turn_orth_strength > 0.0:
            z = orthogonalize_scores_style_v3(
                z,
                panel=panel,
                k=k,
                slots=slots,
                beta_method=beta_method,
                beta_strength=beta_orth_strength,
                vol_strength=vol_orth_strength,
                turn_strength=turn_orth_strength,
                preserve_industry_neutral=(score_std_mode == "within_industry"),
            )
        z_pre_overlay = z.copy()
        if post_ema_overlay_fn is not None:
            z = np.asarray(
                post_ema_overlay_fn(k, signal_date, panel, slots, stock_ids, z, prev_w, state),
                dtype=np.float64,
            )

        wb_full = compute_base_weights_v3(panel, k, vm, method=base_method, float_mv_cap=float_mv_cap, state=state)
        wb = wb_full[slots]

        if tilt_mode == "exp":
            mult = np.clip(np.exp(float(gamma) * np.clip(z, -2.5, 2.5)), float(min_mult), float(cap_mult))
        else:
            mult = np.clip(1.0 + float(gamma) * z, float(min_mult), float(cap_mult))

        # C3-3 Rank Hysteresis vs standard tail_drop_pct
        held_mask = np.array([prev_w.get(int(s), 0.0) > 1e-8 for s in stock_ids], dtype=bool)
        if hyst_buy_pct is not None and hyst_sell_pct is not None:
            ranks = pd.Series(z).rank(pct=True).to_numpy(dtype=np.float64)
            keep_mask = np.where(held_mask, ranks >= float(hyst_sell_pct), ranks >= float(hyst_buy_pct))
            if custom_hook is not None:
                mult, keep_mask = custom_hook(k, signal_date, panel, slots, stock_ids, z, wb, mult, keep_mask, prev_w, state)
            mult = np.where(keep_mask, mult, 0.0)
        elif tail_drop_pct is not None and tail_drop_pct > 0.0:
            cut = float(np.percentile(z, float(tail_drop_pct) * 100.0))
            keep_mask = z > cut
            if custom_hook is not None:
                mult, keep_mask = custom_hook(k, signal_date, panel, slots, stock_ids, z, wb, mult, keep_mask, prev_w, state)
            mult = np.where(keep_mask, mult, 0.0)
        elif custom_hook is not None:
            keep_mask = np.ones(len(slots), dtype=bool)
            mult, keep_mask = custom_hook(k, signal_date, panel, slots, stock_ids, z, wb, mult, keep_mask, prev_w, state)
            mult = np.where(keep_mask, mult, 0.0)

        w_raw = wb * mult
        elig_sub = panel.sig_eligible[k, slots]
        active_or_held = np.array(
            [bool(elig_sub[i]) or (int(stock_ids[i]) in prev_w) for i in range(len(slots))],
            dtype=bool,
        )

        # Build aligned drifted prev_w vector on current members early for explicit risk-policy upper bounds
        w_prev_vec = np.array([float(prev_w.get(int(s), 0.0)) for s in stock_ids], dtype=np.float64)
        prev_in_mem_sum = float(w_prev_vec.sum())
        w_prev_norm_early = (w_prev_vec / prev_in_mem_sum) if prev_in_mem_sum > 1e-12 else w_prev_vec.copy()

        # TS-T09-A4: Explicit risk policy semantics (strictly enforced through projection, Beta QP, and NTR!)
        risk_actions: Dict[int, Dict[str, Any]] = {}
        ub_risk = np.full(len(slots), float(max_stock_weight), dtype=np.float64)
        bypass_ntr_mask = np.zeros(len(slots), dtype=bool)
        hard_zero_mask = np.zeros(len(slots), dtype=bool)
        step_conflicts: List[Dict[str, Any]] = []

        if risk_policy_hook is not None:
            risk_actions = risk_policy_hook(k, signal_date, panel, slots, stock_ids, z, wb, prev_w, state) or {}
            for i, s_raw in enumerate(stock_ids):
                sid = int(s_raw)
                pol = risk_actions.get(sid)
                if not pol:
                    continue
                act = str(pol.get("action", "NONE")).upper()
                is_held_i = w_prev_vec[i] > 1e-8
                if act == "SOFT_PENALTY":
                    scale = float(np.clip(pol.get("mult_scale", 0.50), 0.0, 1.0))
                    w_raw[i] *= scale
                    if scale <= 1e-12:
                        ub_risk[i] = 0.0
                        hard_zero_mask[i] = True
                        bypass_ntr_mask[i] = True
                elif act == "NO_NEW_BUY":
                    if not is_held_i:
                        w_raw[i] = 0.0
                        ub_risk[i] = 0.0
                        hard_zero_mask[i] = True
                        bypass_ntr_mask[i] = True
                elif act == "NO_WEIGHT_INCREASE":
                    if not is_held_i:
                        w_raw[i] = 0.0
                        ub_risk[i] = 0.0
                        hard_zero_mask[i] = True
                        bypass_ntr_mask[i] = True
                    else:
                        cap_i = min(float(max_stock_weight), float(w_prev_norm_early[i]))
                        ub_risk[i] = cap_i
                        w_raw[i] = min(w_raw[i], cap_i)
                elif act == "GRADUAL_EXIT":
                    if not is_held_i:
                        w_raw[i] = 0.0
                        ub_risk[i] = 0.0
                        hard_zero_mask[i] = True
                        bypass_ntr_mask[i] = True
                    else:
                        g_fac = float(np.clip(pol.get("gradual_factor", 0.50), 0.0, 0.99))
                        cap_i = float(w_prev_norm_early[i]) * g_fac
                        if cap_i < 0.0005:  # < 5bp -> clean exit
                            cap_i = 0.0
                            hard_zero_mask[i] = True
                        ub_risk[i] = min(float(max_stock_weight), cap_i)
                        w_raw[i] = min(w_raw[i], ub_risk[i])
                        bypass_ntr_mask[i] = True
                elif act in ("HARD_EXCLUDE", "FORCED_EXIT_WHEN_TRADABLE"):
                    w_raw[i] = 0.0
                    ub_risk[i] = 0.0
                    hard_zero_mask[i] = True
                    bypass_ntr_mask[i] = True
                else:
                    raise ValueError(f"Unknown TS-T09-A4 risk action: {act}")

        eff_eligible = active_or_held & (~hard_zero_mask)
        w_raw = np.where(eff_eligible, w_raw, 0.0)
        ind_sub = panel.industry_id[k, slots]
        use_ub_override = ub_risk if risk_policy_hook is not None else None

        # Industry & single-stock cap projection
        if exact_ind_projection:
            w_ideal = project_industry_and_box_simplex(
                w_raw, wb, ind_sub, ind_dev_cap or 0.0, max_stock_weight,
                eligible_mask=eff_eligible, ub_override=use_ub_override, conflict_log=step_conflicts,
            )
        else:
            w_tmp = cap_and_renormalize(w_raw, max_stock_weight)
            w_ideal = (
                _apply_industry_deviation_cap(w_tmp, wb, ind_sub, float(ind_dev_cap), max_stock_weight)
                if ind_dev_cap is not None
                else w_tmp
            )
        w_after_ind = w_ideal.copy()

        # Optional D2 Ex-Ante Beta control
        if beta_bounds is not None:
            betas = estimate_pit_stock_betas_v3(panel, k, slots, method=beta_method)
            w_ideal = apply_portfolio_beta_control(
                w=w_ideal,
                wb=wb,
                z=z,
                betas=betas,
                ind_sub=ind_sub,
                eligible_mask=eff_eligible,
                max_stock_w=max_stock_weight,
                ind_dev_cap=ind_dev_cap,
                beta_bounds=beta_bounds,
                mode=beta_ctrl_mode,
                soft_penalty=beta_soft_penalty,
                ub_override=use_ub_override,
                conflict_log=step_conflicts,
            )
        w_after_beta = w_ideal.copy()

        # C3-4 No-Trade Region (NTR) against actual drifted w_prev_vec
        w_final = w_ideal.copy()
        if (ntr_abs > 0.0 or ntr_rel > 0.0) and prev_in_mem_sum > 0.2:
            # Normalize w_prev_vec to sum to 1 on continuing universe so NTR compares apples-to-apples
            w_prev_norm = w_prev_vec / prev_in_mem_sum
            diff = w_ideal - w_prev_norm
            band = np.maximum(float(ntr_abs), float(ntr_rel) * w_prev_norm)
            if risk_policy_hook is not None:
                # Hard-excluded / forced-exit / gradual-exit names MUST NOT retain an NTR hold-inertia stub!
                band = np.where(bypass_ntr_mask, 0.0, band)
            if ntr_trade_to_edge:
                # Davis-Norman trade-to-boundary: zero trade inside band; outside band, trade only excess beyond band!
                adj = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
                w_cand = np.clip(w_prev_norm + adj, 0.0, np.where(eff_eligible, ub_risk, 0.0))
            else:
                w_cand = np.where(np.abs(diff) <= band, w_prev_norm, w_ideal)
                if risk_policy_hook is not None:
                    w_cand = np.minimum(w_cand, np.where(eff_eligible, ub_risk, 0.0))
            # Re-project gently onto simplex + caps without creating excess trades or restoring excluded names
            if exact_ind_projection and ind_dev_cap is not None:
                w_final = project_industry_and_box_simplex(
                    w_cand, wb, ind_sub, ind_dev_cap, max_stock_weight,
                    eligible_mask=eff_eligible, ub_override=use_ub_override, conflict_log=step_conflicts,
                )
            else:
                w_final = cap_and_renormalize(w_cand, max_stock_weight)

        # C3-6 Marginal expected alpha vs transaction cost gate (strictly causal trailing slope!)
        if marginal_benefit_mult > 0.0 and prev_in_mem_sum > 0.2:
            # Estimate trailing causal return-per-1sigma-z over past 78 weeks (purged by horizon_steps)
            slopes_hist = []
            for kp in range(max(0, k - 78), max(0, k - cfg.horizon_steps - 1), 2):
                mp = panel.label_valid[kp] & np.isfinite(oos_scores[kp])
                if int(mp.sum()) < 50:
                    continue
                sp = oos_scores[kp, mp].astype(np.float64)
                yp = panel.y_raw[kp, mp].astype(np.float64)
                sd_sp = float(np.std(sp))
                if sd_sp > 1e-8:
                    zp = (sp - float(np.mean(sp))) / sd_sp
                    slopes_hist.append(float(np.cov(zp, yp, ddof=1)[0, 1]))
            # Expected holding-period alpha per 1-sigma z (scale by ~3.0x to reflect multi-period persistence of slow signal)
            alpha_slope_2w = float(np.clip(np.mean(slopes_hist), 0.0005, 0.015)) if slopes_hist else 0.0030
            exp_alpha = alpha_slope_2w * 2.5 * z  # expected multi-rebalance active return

            w_prev_norm = w_prev_vec / prev_in_mem_sum
            diff = w_ideal - w_prev_norm
            avg_alpha = float(np.sum(w_prev_norm * exp_alpha))
            hurdle = float(marginal_benefit_mult) * float(round_trip_cost_est)
            marginal_gain = np.where(diff > 0, exp_alpha - avg_alpha, avg_alpha - exp_alpha)
            trade_frac = np.clip((marginal_gain - hurdle) / max(hurdle, 1e-6), 0.0, 1.0)
            if risk_policy_hook is not None:
                trade_frac = np.where(bypass_ntr_mask, 1.0, trade_frac)
            w_cand = np.clip(w_prev_norm + trade_frac * diff, 0.0, np.where(eff_eligible, ub_risk, 0.0))
            if exact_ind_projection and ind_dev_cap is not None:
                w_final = project_industry_and_box_simplex(
                    w_cand, wb, ind_sub, ind_dev_cap, max_stock_weight,
                    eligible_mask=eff_eligible, ub_override=use_ub_override, conflict_log=step_conflicts,
                )
            else:
                w_final = cap_and_renormalize(w_cand, max_stock_weight)

        # Hard invariant guard for TS-T09-A4: strictly zero hard-excluded stocks post-optimization!
        if risk_policy_hook is not None and np.any(hard_zero_mask):
            if float(np.max(w_final[hard_zero_mask])) > 1e-12:
                raise AssertionError(
                    f"TS-T09-A4 invariant violated on {signal_date}: hard-excluded stock received target weight "
                    f"{float(np.max(w_final[hard_zero_mask])):.6f}"
                )

        if risk_audit_sink is not None and (risk_actions or custom_hook is not None):
            for i, s_raw in enumerate(stock_ids):
                sid = int(s_raw)
                pol = risk_actions.get(sid)
                if pol is not None:
                    risk_audit_sink.append({
                        "k": int(k),
                        "signal_date": str(signal_date),
                        "sid": sid,
                        "action": str(pol.get("action", "NONE")).upper(),
                        "w_prev_drifted": float(w_prev_vec[i]),
                        "w_raw_pre_opt": float(w_raw[i]),
                        "w_after_ind": float(w_after_ind[i]),
                        "w_after_beta": float(w_after_beta[i]),
                        "w_target_final": float(w_final[i]),
                        "ub_cap": float(ub_risk[i]),
                        "n_step_conflicts": len(step_conflicts),
                    })
            if step_conflicts:
                state.setdefault("risk_conflicts", []).extend(
                    [{"signal_date": str(signal_date), **c} for c in step_conflicts]
                )

        if transmission_sink is not None:
            w_raw_sum = float(np.sum(w_raw))
            w_raw_norm = (w_raw / w_raw_sum) if w_raw_sum > 1e-12 else w_raw.copy()
            transmission_sink.append({
                "k": int(k),
                "signal_date": str(signal_date),
                "slots": slots.copy(),
                "stock_ids": stock_ids.astype(int).copy(),
                "raw_k": raw_k.copy(),
                "smoothed_ema": smoothed.copy(),
                "z_pre_overlay": z_pre_overlay.copy(),
                "z_post_overlay": z.copy(),
                "keep_mask": (mult > 1e-12).copy(),
                "wb": wb.copy(),
                "w_prev_norm": w_prev_norm_early.copy(),
                "w_raw_norm": w_raw_norm.copy(),
                "w_after_ind": w_after_ind.copy(),
                "w_after_beta": w_after_beta.copy(),
                "w_final": w_final.copy(),
            })

        return {int(stock_ids[i]): float(w_final[i]) for i in range(len(slots)) if w_final[i] > 1e-12}

    def _weight_fn(
        k: int,
        signal_date: str,
        panel: V2PanelData,
        current_weights: Dict[int, float],
        state: Dict[str, Any],
    ) -> Dict[int, float]:
        step = int(state.get("_step", 0))
        state["_step"] = step + 1

        # Always compute fresh tranche target on active steps (and keep EMA updating every biweekly date)
        if n_staggered_tranches > 1:
            tranches: List[Dict[int, float]] = state.setdefault("_tranches", [])
            slot_t = step % int(n_staggered_tranches)
            prev_tranche = tranches[slot_t] if slot_t < len(tranches) else current_weights
            fresh = _compute_single_tranche_target(k, signal_date, panel, prev_tranche, state)
            if slot_t < len(tranches):
                tranches[slot_t] = fresh
            else:
                tranches.append(fresh)
            # Equal blend of active tranches
            out: Dict[int, float] = {}
            inv_m = 1.0 / len(tranches)
            for tr in tranches:
                for s, w in tr.items():
                    out[s] = out.get(s, 0.0) + w * inv_m
            return out

        if rebalance_stride > 1 and (step % int(rebalance_stride) != 0) and ("_prev_target" in state):
            # Hold drifted weights (do NOT trade back to stale target!) except drop non-members if needed
            # Wait: returning current_weights (drifted) means ZERO unnecessary drift-rebalancing on skip periods!
            if current_weights:
                return dict(current_weights)
            return dict(state["_prev_target"])

        tgt = _compute_single_tranche_target(k, signal_date, panel, current_weights, state)
        state["_prev_target"] = tgt
        return tgt

    return _weight_fn
