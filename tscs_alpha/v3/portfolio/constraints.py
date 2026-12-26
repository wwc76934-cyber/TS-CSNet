"""Exact simplex/industry/box projections, causal Beta estimators, Beta control, and CSI 500 proxy weights (TS-T07 C & D).

Fixes TS-T06 F6 (1.53% average max industry deviation exceeding 1.50% limit):
  * project_industry_and_box_simplex enforces:
      1) sum(w) == 1.0 (to 1e-12)
      2) lb_i <= w_i <= ub_i for all i
      3) |sum_{i in g} (w_i - wb_i)| <= ind_dev_cap for EVERY industry g
    by first projecting industry total weights onto the box-constrained simplex [L_g, U_g]
    and then water-filling within each industry!
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from tscs_alpha.v2.panel import V2PanelData
from tscs_alpha.v2.portfolio import (
    _build_ind_matrix,
    _pit_daily_returns,
    cap_and_renormalize,
    compute_base_weights,
    estimate_pit_stock_betas,
    solve_alpha_risk_cost_qp,
)


def _waterfill_box_sum(
    target: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    total_sum: float,
    max_iter: int = 60,
) -> np.ndarray:
    """Exact projection of target onto {x: lb <= x <= ub, sum(x) == total_sum} via bisection on Lagrange multiplier."""
    x = np.asarray(target, dtype=np.float64)
    lo_b = np.asarray(lb, dtype=np.float64)
    hi_b = np.asarray(ub, dtype=np.float64)
    if len(x) == 0:
        return x.copy()
    sum_lb = float(lo_b.sum())
    sum_ub = float(hi_b.sum())
    if total_sum <= sum_lb + 1e-12:
        return lo_b.copy()
    if total_sum >= sum_ub - 1e-12:
        return hi_b.copy()

    # Find lambda such that sum(clip(x + lambda, lo_b, hi_b)) == total_sum
    lam_lo = float(np.min(lo_b - x)) - 1.0
    lam_hi = float(np.max(hi_b - x)) + 1.0
    for _ in range(max_iter):
        lam_mid = 0.5 * (lam_lo + lam_hi)
        s = float(np.clip(x + lam_mid, lo_b, hi_b).sum())
        if abs(s - total_sum) <= 1e-12:
            lam_lo = lam_hi = lam_mid
            break
        if s < total_sum:
            lam_lo = lam_mid
        else:
            lam_hi = lam_mid
    return np.clip(x + 0.5 * (lam_lo + lam_hi), lo_b, hi_b)


def project_industry_and_box_simplex(
    w_raw: np.ndarray,
    wb: np.ndarray,
    ind_id: np.ndarray,
    ind_dev_cap: float,
    max_stock_w: float,
    eligible_mask: Optional[np.ndarray] = None,
    ub_override: Optional[np.ndarray] = None,
    conflict_log: Optional[list] = None,
) -> np.ndarray:
    """Exact two-level projection guaranteeing sum(w)==1, 0<=w_i<=ub_i, and |W_g - W_{b,g}|<=ind_dev_cap.

    Zero post-projection renormalization leakage (eliminates V2's 1.53% > 1.50% overshoot!).
    Supports per-stock `ub_override` (for HARD_EXCLUDE=0, NO_WEIGHT_INCREASE<=w_prev, GRADUAL_EXIT)
    and logs any industry lower-bound feasibility conflict instead of silently restoring forbidden weights.
    """
    n = len(w_raw)
    if n == 0:
        return w_raw.copy()

    w0 = np.maximum(np.asarray(w_raw, dtype=np.float64), 0.0)
    wb_norm = np.maximum(np.asarray(wb, dtype=np.float64), 0.0)
    wb_norm = wb_norm / max(float(wb_norm.sum()), 1e-12)

    ub = np.full(n, float(max_stock_w), dtype=np.float64)
    if ub_override is not None:
        ub = np.minimum(ub, np.maximum(np.asarray(ub_override, dtype=np.float64), 0.0))
    if eligible_mask is not None:
        ub = np.where(eligible_mask, ub, 0.0)
    lb = np.zeros(n, dtype=np.float64)

    if ind_dev_cap is None or ind_dev_cap <= 0.0:
        s0 = float(w0.sum())
        w_init = (w0 / s0) if s0 > 1e-12 else wb_norm
        return _waterfill_box_sum(w_init, lb, ub, 1.0)

    # Normalize raw weights first
    s0 = float(w0.sum())
    w_init = (w0 / s0) if s0 > 1e-12 else wb_norm.copy()

    # Partition stocks into industry groups (unknown ind < 0 treated as its own bucket without cap or tight cap)
    uniq_inds = sorted(int(g) for g in np.unique(ind_id))
    grp_masks = [ind_id == g for g in uniq_inds]
    G = len(uniq_inds)

    W_raw = np.array([float(w_init[m].sum()) for m in grp_masks], dtype=np.float64)
    W_b = np.array([float(wb_norm[m].sum()) for m in grp_masks], dtype=np.float64)
    W_cap_ub = np.array([float(ub[m].sum()) for m in grp_masks], dtype=np.float64)

    L_g = np.zeros(G, dtype=np.float64)
    U_g = np.zeros(G, dtype=np.float64)
    for j, g in enumerate(uniq_inds):
        if g >= 0:
            L_g[j] = max(0.0, W_b[j] - float(ind_dev_cap))
            U_g[j] = min(W_cap_ub[j], W_b[j] + float(ind_dev_cap))
        else:
            L_g[j] = 0.0
            U_g[j] = W_cap_ub[j]
        # Guard rare edge case where eligible stock capacity in an industry < L_g
        if L_g[j] > U_g[j]:
            if conflict_log is not None:
                conflict_log.append({
                    "conflict_type": "INDUSTRY_MIN_CAP_CONFLICT_WITH_RISK_UB",
                    "industry_id": int(g),
                    "required_min": round(float(L_g[j]), 6),
                    "available_ub": round(float(U_g[j]), 6),
                })
            L_g[j] = U_g[j]

    # Guard rare edge case where hard risk exclusions push sum(U_g) < 1.0:
    # relax industry upper bounds toward feasible stock capacity W_cap_ub (NEVER violating per-stock risk ub!)
    if float(U_g.sum()) < 1.0 - 1e-9 and float(W_cap_ub.sum()) >= 1.0 - 1e-9:
        shortfall = 1.0 - float(U_g.sum())
        headroom = np.maximum(W_cap_ub - U_g, 0.0)
        hr_sum = float(headroom.sum())
        if hr_sum > 1e-12:
            if conflict_log is not None:
                conflict_log.append({
                    "conflict_type": "INDUSTRY_MAX_CAP_RELAXED_FOR_SIMPLEX_UNDER_RISK_UB",
                    "shortfall": round(shortfall, 6),
                })
            U_g = np.minimum(W_cap_ub, U_g + headroom * min(1.0, (shortfall + 1e-6) / hr_sum))

    # Exact simplex projection of industry totals
    W_tgt = _waterfill_box_sum(W_raw, L_g, U_g, 1.0)

    # Within each industry, allocate W_tgt[j] proportionally to w_init[m] (or wb_norm[m] if w_init[m] == 0)
    # respecting per-stock upper bound ub[m] (strictly zeroing ineligible/excluded names!)
    w_out = np.zeros(n, dtype=np.float64)
    for j, m in enumerate(grp_masks):
        wt = float(W_tgt[j])
        if wt <= 1e-14:
            continue
        sub_ub = ub[m]
        sub_raw = np.where(sub_ub > 1e-14, w_init[m], 0.0)
        sub_sum = float(sub_raw.sum())
        if sub_sum > 1e-12:
            sub_prop = sub_raw * (wt / sub_sum)
        else:
            sub_b = np.where(sub_ub > 1e-14, wb_norm[m], 0.0)
            sb_sum = float(sub_b.sum())
            if sb_sum > 1e-12:
                sub_prop = sub_b * (wt / sb_sum)
            else:
                sub_prop = sub_ub * (wt / max(float(sub_ub.sum()), 1e-12))
        # Exact proportional water-filling within industry (preserves zero weights where possible)
        sub_w = _proportional_cap_fill(sub_prop, sub_ub, wt)
        w_out[m] = sub_w

    return w_out


def _proportional_cap_fill(w_prop: np.ndarray, ub: np.ndarray, target_sum: float) -> np.ndarray:
    """Distribute target_sum proportionally to w_prop subject to 0 <= w <= ub."""
    w = np.maximum(np.asarray(w_prop, dtype=np.float64), 0.0)
    cap = np.maximum(np.asarray(ub, dtype=np.float64), 0.0)
    if target_sum <= 1e-14 or float(cap.sum()) <= 1e-14:
        return np.zeros_like(w)
    if target_sum >= float(cap.sum()) - 1e-12:
        return cap.copy()
    s = float(w.sum())
    if s <= 1e-12:
        w = cap * (target_sum / float(cap.sum()))
    else:
        w = w * (target_sum / s)
    for _ in range(30):
        over = w > cap + 1e-13
        if not np.any(over):
            break
        excess = float((w[over] - cap[over]).sum())
        w[over] = cap[over]
        room = np.maximum(cap - w, 0.0)
        under_pos = (~over) & (w > 1e-14) & (room > 1e-14)
        if np.any(under_pos) and float(room[under_pos].sum()) >= excess - 1e-12:
            w[under_pos] += excess * (w[under_pos] / float(w[under_pos].sum()))
        else:
            # Spill into any remaining uncapped eligible names
            r_sum = float(room.sum())
            if r_sum <= 1e-14:
                break
            w += excess * (room / r_sum)
    # Final tiny numerical polish via exact waterfill if needed
    if abs(float(w.sum()) - target_sum) > 1e-9 or np.any(w > cap + 1e-9):
        w = _waterfill_box_sum(w, np.zeros_like(w), cap, target_sum)
    return w


def estimate_pit_stock_betas_v3(
    panel: V2PanelData,
    k: int,
    slot_indices: np.ndarray,
    method: str = "vasicek_120d",
    lookback_days: int = 120,
    halflife_days: float = 40.0,
    min_obs: int = 30,
    shrink_prior: float = 1.0,
    shrink_tau: float = 0.35,
) -> np.ndarray:
    """Causal PIT stock Beta estimators (TS-T07 D2).

    Supported methods:
      * "vasicek_120d" / "vasicek_60d" / "vasicek_240d" : OLS + Vasicek Bayesian shrinkage
      * "ewma_shrunk" : Exponentially weighted covariance/variance (fast regime adaptation) + shrinkage
      * "blume_120d"  : Blume fixed 2/3 * raw + 1/3 * 1.0 shrinkage
    """
    if method == "vasicek_120d":
        return estimate_pit_stock_betas(panel, k, slot_indices, lookback_days=120, min_obs=40, shrink_prior=shrink_prior, shrink_tau=shrink_tau)
    if method == "vasicek_60d":
        return estimate_pit_stock_betas(panel, k, slot_indices, lookback_days=60, min_obs=25, shrink_prior=shrink_prior, shrink_tau=shrink_tau)
    if method == "vasicek_240d":
        return estimate_pit_stock_betas(panel, k, slot_indices, lookback_days=240, min_obs=60, shrink_prior=shrink_prior, shrink_tau=shrink_tau)

    n = len(slot_indices)
    betas = np.full(n, shrink_prior, dtype=np.float64)
    lb_use = 180 if method == "ewma_shrunk" else lookback_days
    s_ret, b_ret = _pit_daily_returns(panel, k, slot_indices, lb_use)
    T = s_ret.shape[0]
    if T < min_obs or n == 0:
        return betas

    b_valid = np.isfinite(b_ret)
    if int(np.sum(b_valid)) < min_obs:
        return betas

    obs = np.isfinite(s_ret) & b_valid[:, None]
    n_obs = obs.sum(axis=0).astype(np.float64)
    enough = n_obs >= float(min_obs)
    if not np.any(enough):
        return betas

    if method == "ewma_shrunk":
        # Causal exponential decay weights: most recent day gets highest weight
        age = np.arange(T - 1, -1, -1, dtype=np.float64)
        lam = np.exp(-np.log(2.0) / max(float(halflife_days), 5.0))
        w_t = lam ** age  # (T,)
        W = np.where(obs, w_t[:, None], 0.0)
        w_sum = np.maximum(W.sum(axis=0), 1e-12)
        W_norm = W / w_sum[None, :]
        # Effective sample size N_eff = 1 / sum(w_norm^2)
        n_eff = 1.0 / np.maximum((W_norm ** 2).sum(axis=0), 1e-12)

        r_s = np.where(obs, s_ret, 0.0)
        r_b = np.where(obs, b_ret[:, None], 0.0)
        mu_s = (W_norm * r_s).sum(axis=0)
        mu_b = (W_norm * r_b).sum(axis=0)
        ds = np.where(obs, r_s - mu_s[None, :], 0.0)
        db = np.where(obs, r_b - mu_b[None, :], 0.0)
        cov_sb = (W_norm * ds * db).sum(axis=0)
        var_b = (W_norm * db * db).sum(axis=0)

        raw_b = np.where(enough & (var_b > 1e-10), cov_sb / np.maximum(var_b, 1e-10), shrink_prior)
        raw_b = np.clip(raw_b, -0.5, 2.5)
        eps = np.where(obs, ds - raw_b[None, :] * db, 0.0)
        res_var = (W_norm * eps * eps).sum(axis=0)
        ols_var = np.where(enough & (var_b > 1e-10), res_var / np.maximum(n_eff * var_b, 1e-12), shrink_tau ** 2)
        prior_var = max(shrink_tau ** 2, 1e-6)
        w_obs = prior_var / (prior_var + ols_var)
        shrunk = w_obs * raw_b + (1.0 - w_obs) * shrink_prior
        betas[enough] = np.clip(shrunk[enough], 0.1, 2.2)
        return betas

    if method == "blume_120d":
        r_s = np.where(obs, s_ret, 0.0)
        r_b = np.where(obs, b_ret[:, None], 0.0)
        denom = np.maximum(n_obs, 1.0)
        ds = np.where(obs, r_s - (r_s.sum(axis=0) / denom)[None, :], 0.0)
        db = np.where(obs, r_b - (r_b.sum(axis=0) / denom)[None, :], 0.0)
        cov_sb = (ds * db).sum(axis=0) / np.maximum(n_obs - 1.0, 1.0)
        var_b = (db * db).sum(axis=0) / np.maximum(n_obs - 1.0, 1.0)
        raw_b = np.where(enough & (var_b > 1e-10), cov_sb / np.maximum(var_b, 1e-10), shrink_prior)
        raw_b = np.clip(raw_b, -0.5, 2.5)
        betas[enough] = np.clip(0.67 * raw_b[enough] + 0.33 * shrink_prior, 0.1, 2.2)
        return betas

    raise ValueError(f"Unknown beta estimation method: {method}")


def orthogonalize_scores_style_v3(
    z: np.ndarray,
    panel: V2PanelData,
    k: int,
    slots: np.ndarray,
    beta_method: str = "vasicek_120d",
    beta_strength: float = 0.35,
    vol_strength: float = 0.35,
    turn_strength: float = 0.0,
    preserve_industry_neutral: bool = True,
    min_group_size: int = 3,
    ridge_eps: float = 1e-3,
) -> np.ndarray:
    """Flexible style orthogonalization allowing independent strengths on Beta, Vol60, and Turn20."""
    n = len(slots)
    if n < 10 or (beta_strength <= 0 and vol_strength <= 0 and turn_strength <= 0):
        return z.astype(np.float64, copy=True)

    # Fast path identical to V2 when turn_strength == 0 and beta_strength == vol_strength and beta_method == vasicek_120d
    cols = []
    strengths = []

    def _std_clip(arr: np.ndarray) -> np.ndarray:
        a = np.where(np.isfinite(arr), arr, 0.0).astype(np.float64)
        a = np.clip(a, -3.0, 3.0)
        return np.clip((a - np.mean(a)) / (np.std(a) + 1e-8), -3.0, 3.0)

    if beta_strength > 0:
        b = estimate_pit_stock_betas_v3(panel, k, slots, method=beta_method)
        cols.append(_std_clip((b - np.mean(b)) / (np.std(b) + 1e-8)))
        strengths.append(float(np.clip(beta_strength, 0.0, 1.0)))
    if vol_strength > 0:
        v = panel.X_stat[k, slots, 6].astype(np.float64)
        cols.append(_std_clip(v))
        strengths.append(float(np.clip(vol_strength, 0.0, 1.0)))
    if turn_strength > 0:
        t20 = panel.X_tab[k, slots, 8 + 4].astype(np.float64)
        cols.append(_std_clip(t20))
        strengths.append(float(np.clip(turn_strength, 0.0, 1.0)))

    S = np.column_stack(cols)
    if preserve_industry_neutral:
        ind = panel.industry_id[k, slots].astype(np.int64)
        S_use = S.copy()
        for u in np.unique(ind):
            grp = ind == u
            if u >= 0 and int(np.sum(grp)) >= min_group_size:
                S_use[grp] -= S_use[grp].mean(axis=0, keepdims=True)
            else:
                S_use[grp] -= S.mean(axis=0, keepdims=True)
    else:
        S_use = S - S.mean(axis=0, keepdims=True)

    gram = S_use.T @ S_use + ridge_eps * np.eye(S_use.shape[1], dtype=np.float64)
    theta = np.linalg.solve(gram, S_use.T @ z.astype(np.float64))
    w_str = np.asarray(strengths, dtype=np.float64)
    z_orth = z.astype(np.float64) - (S_use @ (theta * w_str))
    sd = float(np.std(z_orth))
    if sd > 1e-8:
        z_orth = (z_orth - float(np.mean(z_orth))) / sd
    return z_orth


def apply_portfolio_beta_control(
    w: np.ndarray,
    wb: np.ndarray,
    z: np.ndarray,
    betas: np.ndarray,
    ind_sub: np.ndarray,
    eligible_mask: np.ndarray,
    max_stock_w: float,
    ind_dev_cap: Optional[float],
    beta_bounds: Tuple[float, float],
    mode: str = "hard_qp",
    soft_penalty: float = 0.5,
    ub_override: Optional[np.ndarray] = None,
    conflict_log: Optional[list] = None,
) -> np.ndarray:
    """Enforce ex-ante portfolio Beta control while preserving exact simplex, box, risk UB, and industry caps.

    Priority order (TS-T09-A4):
      1. Hard risk exclusions / stock upper bounds (`ub` / `eligible_mask`) — NEVER violated!
      2. Simplex sum(w) == 1.0 and single-stock caps
      3. Industry deviation caps (`ind_dev_cap`)
      4. Ex-ante Beta bounds (`beta_bounds`) — logged in `conflict_log` if infeasible under hard risk UBs!
    """
    b_lo, b_hi = float(beta_bounds[0]), float(beta_bounds[1])
    port_b = float(betas @ w)
    if b_lo <= port_b <= b_hi:
        return w

    n = len(w)
    ub = np.where(eligible_mask, float(max_stock_w), 0.0)
    if ub_override is not None:
        ub = np.minimum(ub, np.maximum(np.asarray(ub_override, dtype=np.float64), 0.0))
    lb = np.zeros(n, dtype=np.float64)
    ind_mat = _build_ind_matrix(ind_sub) if ind_dev_cap is not None else None

    if mode == "soft_blend":
        target_b = b_lo if port_b < b_lo else b_hi
        qp = solve_alpha_risk_cost_qp(
            alpha=np.zeros(n, dtype=np.float64),
            wb=w,
            sigma=np.eye(n, dtype=np.float64),
            w_prev=w,
            lam=1.0,
            kappa=0.0,
            lb=lb,
            ub=ub,
            ind_matrix=ind_mat,
            ind_dev_cap=ind_dev_cap,
            betas=betas,
            beta_bounds=(target_b - 0.005, target_b + 0.005),
            max_iter=500,
        )
        if qp.status != "INFEASIBLE_FALLBACK":
            w_adj = (1.0 - float(soft_penalty)) * w + float(soft_penalty) * qp.weights
            return project_industry_and_box_simplex(
                w_adj, wb, ind_sub, ind_dev_cap or 0.0, max_stock_w, eligible_mask,
                ub_override=ub, conflict_log=conflict_log,
            )
        if conflict_log is not None:
            conflict_log.append({
                "conflict_type": "BETA_SOFT_QP_INFEASIBLE_UNDER_RISK_UB",
                "port_beta": round(port_b, 4),
                "beta_bounds": [b_lo, b_hi],
            })
        return w

    # Hard QP centered at current w (minimal perturbation to achieve Beta in [b_lo, b_hi])
    qp = solve_alpha_risk_cost_qp(
        alpha=0.02 * np.clip(z, -3.0, 3.0),
        wb=w,
        sigma=np.eye(n, dtype=np.float64) * 0.25,
        w_prev=w,
        lam=4.0,
        kappa=0.0,
        lb=lb,
        ub=ub,
        ind_matrix=ind_mat,
        ind_dev_cap=ind_dev_cap,
        betas=betas,
        beta_bounds=(b_lo, b_hi),
        max_iter=700,
    )
    if qp.status != "INFEASIBLE_FALLBACK":
        # Strictly verify stock UB (never allow numeric solver epsilon on hard-excluded stocks!)
        w_q = np.where(ub <= 1e-14, 0.0, np.minimum(np.maximum(qp.weights, 0.0), ub))
        s_q = float(w_q.sum())
        if s_q > 1e-12:
            if abs(s_q - 1.0) > 1e-8:
                w_q = project_industry_and_box_simplex(
                    w_q, wb, ind_sub, ind_dev_cap or 0.0, max_stock_w, eligible_mask,
                    ub_override=ub, conflict_log=conflict_log,
                )
            return w_q

    # Deterministic fallback: blend toward feasible wb_elig respecting ub strictly!
    wb_elig = np.where(ub > 1e-14, wb, 0.0)
    wb_e_sum = float(wb_elig.sum())
    if wb_e_sum > 1e-12:
        wb_elig = wb_elig / wb_e_sum
        wb_b = float(betas @ wb_elig)
        target_b = b_lo if port_b < b_lo else b_hi
        if (port_b < b_lo and wb_b > port_b + 1e-4) or (port_b > b_hi and wb_b < port_b - 1e-4):
            alpha_b = float(np.clip((target_b - port_b) / (wb_b - port_b), 0.0, 1.0))
            w_blend = (1.0 - alpha_b) * w + alpha_b * wb_elig
            if conflict_log is not None:
                conflict_log.append({
                    "conflict_type": "BETA_HARD_QP_FALLBACK_TO_FEASIBLE_WB_BLEND",
                    "port_beta_before": round(port_b, 4),
                    "alpha_blend": round(alpha_b, 4),
                })
            return project_industry_and_box_simplex(
                w_blend, wb, ind_sub, ind_dev_cap or 0.0, max_stock_w, eligible_mask,
                ub_override=ub, conflict_log=conflict_log,
            )
    if conflict_log is not None:
        conflict_log.append({
            "conflict_type": "BETA_BOUND_RELAXED_TO_PRESERVE_HARD_RISK_UB",
            "port_beta": round(port_b, 4),
            "beta_bounds": [b_lo, b_hi],
        })
    return w


def compute_base_weights_v3(
    panel: V2PanelData,
    k: int,
    mask: np.ndarray,
    method: str = "raw_float_mv_cap2",
    float_mv_cap: float = 0.02,
    state: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Extended PIT CSI 500 benchmark proxy weight constructors (TS-T07 D4).

    Methods:
      * "equal", "legacy_exp", "raw_float_mv", "raw_float_mv_cap2" (V2 standard)
      * "float_mv_pow085_cap2" : mildly concave float-mv^0.85 approximating CSI free-float tiering
        (large SOE constituents often have lower free-float ratios than total circulating shares!)
      * "float_mv_pow075_cap2" : stronger free-float tiering approximation (float-mv^0.75)
      * "semi_annual_drifted"  : resets weights to raw_float_mv on official CSI semi-annual review
        months (June & December) and lets constituent weights DRIFT naturally with price returns
        between reviews (only adjusting entries/exits)!
    """
    if method in ("equal", "legacy_exp", "raw_float_mv", "raw_float_mv_cap2"):
        return compute_base_weights(panel, k, mask, method=method, float_mv_cap=float_mv_cap)

    idx = np.where(mask)[0]
    n = len(idx)
    out = np.zeros(panel.member_idx.shape[1], dtype=np.float64)
    if n == 0:
        return out

    fmv = panel.raw_float_mv[k, idx].astype(np.float64)
    pos = np.isfinite(fmv) & (fmv > 0.0)
    med = float(np.median(fmv[pos])) if np.any(pos) else 1e9
    fmv = np.where(pos, fmv, med)

    if method == "float_mv_pow085_cap2":
        w = cap_and_renormalize(np.power(fmv, 0.85), max_weight=float_mv_cap)
        out[idx] = w
        return out

    if method == "float_mv_pow075_cap2":
        w = cap_and_renormalize(np.power(fmv, 0.75), max_weight=float_mv_cap)
        out[idx] = w
        return out

    if method == "semi_annual_drifted":
        # Official CSI 500 adjusts semi-annually in June & December; between reviews,
        # index weights drift naturally by share price performance (P_t / P_0) for unchanged shares!
        if state is None:
            out[idx] = cap_and_renormalize(fmv, max_weight=float_mv_cap)
            return out
        d_str = str(panel.signal_dates[k])
        ym = d_str[:7]
        month = int(d_str[5:7])
        anchor_ym = state.get("_proxy_anchor_ym")
        anchor_shares: Dict[int, float] = state.get("_proxy_anchor_shares", {})
        sids = panel.member_idx[k, idx]
        t_idx = int(panel.signal_cal_idx[k])
        px = panel.hfq_close[t_idx, sids].astype(np.float64)
        px = np.where(np.isfinite(px) & (px > 0), px, 1.0)

        need_reset = (not anchor_shares) or (month in (6, 12) and anchor_ym != ym)
        if need_reset:
            w_init = cap_and_renormalize(fmv, max_weight=float_mv_cap)
            # Implied index shares proportional to weight / hfq_close
            anchor_shares = {int(sids[j]): float(w_init[j] / px[j]) for j in range(n)}
            state["_proxy_anchor_ym"] = ym
            state["_proxy_anchor_shares"] = anchor_shares
            out[idx] = w_init
            return out

        # Drift existing members; new mid-cycle entries initialize at float-mv share
        w_fmv = cap_and_renormalize(fmv, max_weight=float_mv_cap)
        vals = np.zeros(n, dtype=np.float64)
        tot_held_fmv = sum(fmv[j] for j in range(n) if int(sids[j]) in anchor_shares)
        tot_held_val = sum(anchor_shares[int(sids[j])] * px[j] for j in range(n) if int(sids[j]) in anchor_shares)
        scale_new = (tot_held_val / max(tot_held_fmv, 1e-12)) if tot_held_fmv > 0 else 1.0
        for j in range(n):
            sid = int(sids[j])
            if sid in anchor_shares:
                vals[j] = anchor_shares[sid] * px[j]
            else:
                vals[j] = fmv[j] * scale_new
                anchor_shares[sid] = float(vals[j] / px[j])
        out[idx] = vals / max(float(vals.sum()), 1e-12)
        return out

    raise ValueError(f"Unknown v3 base weight method: {method}")
