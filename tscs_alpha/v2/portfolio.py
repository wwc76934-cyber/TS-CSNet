"""TS-T04 Portfolio Construction, Risk Estimation, Constraints, and ADMM Convex QP Optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from tscs_alpha.v2.backtest import WeightFn
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import V2PanelData


def cap_and_renormalize(weights: np.ndarray, max_weight: float) -> np.ndarray:
    """Cap weights at max_weight iteratively and renormalize sum to 1."""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    s = float(w.sum())
    if s <= 1e-12:
        return np.full(len(w), 1.0 / max(len(w), 1), dtype=np.float64)
    w = w / s
    if max_weight <= 0.0 or max_weight * len(w) <= 1.0 + 1e-9:
        return w
    for _ in range(30):
        over = w > max_weight
        if not np.any(over):
            break
        excess = float((w[over] - max_weight).sum())
        w[over] = max_weight
        under = ~over
        u_sum = float(w[under].sum())
        if u_sum <= 1e-12:
            break
        w[under] = w[under] + excess * (w[under] / u_sum)
    return w / (w.sum() + 1e-12)


def compute_base_weights(
    panel: V2PanelData,
    k: int,
    mask: np.ndarray,
    method: str = "legacy_exp",
    float_mv_cap: float = 0.02,
) -> np.ndarray:
    """Compute PIT benchmark proxy base weights on masked constituents at panel index k."""
    idx = np.where(mask)[0]
    n = len(idx)
    out = np.zeros(panel.member_idx.shape[1], dtype=np.float64)
    if n == 0:
        return out

    if method == "equal":
        out[idx] = 1.0 / n
        return out

    fmv = panel.raw_float_mv[k, idx].astype(np.float64)
    pos = np.isfinite(fmv) & (fmv > 0.0)
    med = float(np.median(fmv[pos])) if np.any(pos) else 1e9
    fmv = np.where(pos, fmv, med)

    if method == "legacy_exp":
        log_mv = np.log(fmv)
        std = float(np.std(log_mv))
        z = (log_mv - float(np.mean(log_mv))) / (std + 1e-8)
        raw = np.exp(0.6 * np.clip(z, -3.0, 3.0))
        out[idx] = raw / (raw.sum() + 1e-12)
        return out

    if method == "raw_float_mv":
        out[idx] = fmv / (fmv.sum() + 1e-12)
        return out

    if method == "raw_float_mv_cap2":
        out[idx] = cap_and_renormalize(fmv, max_weight=float_mv_cap)
        return out

    raise ValueError(f"Unknown base weight method: {method}")


def standardize_scores(
    scores: np.ndarray,
    mask: np.ndarray,
    industry_id: Optional[np.ndarray] = None,
    mode: str = "global",
    min_group_size: int = 3,
) -> np.ndarray:
    """Cross-sectionally standardize scores globally or within Shenwan L1 industries."""
    out = np.zeros_like(scores, dtype=np.float64)
    valid = mask & np.isfinite(scores)
    if np.sum(valid) < 2:
        return out

    s_valid = scores[valid].astype(np.float64)
    g_mean = float(np.mean(s_valid))
    g_std = float(np.std(s_valid))
    z_global = (scores - g_mean) / (g_std + 1e-8)

    if mode == "global" or industry_id is None:
        out[valid] = z_global[valid]
        return out

    if mode == "within_industry":
        z_ind = np.zeros_like(scores, dtype=np.float64)
        ind_arr = industry_id
        for ind in np.unique(ind_arr[valid]):
            if int(ind) < 0:
                grp = valid & (ind_arr == ind)
                z_ind[grp] = z_global[grp]
                continue
            grp = valid & (ind_arr == ind)
            if int(np.sum(grp)) >= min_group_size:
                gv = scores[grp].astype(np.float64)
                gs = float(np.std(gv))
                if gs > 1e-8:
                    z_ind[grp] = (gv - float(np.mean(gv))) / gs
                else:
                    z_ind[grp] = 0.0
            else:
                z_ind[grp] = z_global[grp]
        # Re-center & scale so overall variance stays 1.0
        zv = z_ind[valid]
        out[valid] = (zv - float(np.mean(zv))) / (float(np.std(zv)) + 1e-8)
        return out

    raise ValueError(f"Unknown score standardization mode: {mode}")


def _pit_daily_returns(
    panel: V2PanelData,
    k: int,
    slot_indices: np.ndarray,
    lookback_days: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (stock_ret (T, N), bench_ret (T,)) strictly <= panel.signal_cal_idx[k]."""
    t_end = int(panel.signal_cal_idx[k])
    t_start = max(0, t_end - lookback_days)
    if t_end - t_start < 5:
        n = len(slot_indices)
        return np.empty((0, n), dtype=np.float64), np.empty((0,), dtype=np.float64)

    stock_ids = panel.member_idx[k, slot_indices]
    px = panel.hfq_close[t_start : t_end + 1][:, stock_ids].astype(np.float64)
    bx = panel.bench_h00905[t_start : t_end + 1].astype(np.float64)

    valid_px = np.isfinite(px) & (px > 0.0)
    pair_ok = valid_px[1:] & valid_px[:-1]
    s_ret = np.full(pair_ok.shape, np.nan, dtype=np.float64)
    np.divide(px[1:], np.where(pair_ok, px[:-1], 1.0), out=s_ret, where=pair_ok)
    s_ret[pair_ok] -= 1.0
    # Guard extreme unadjusted artifacts or corrupted zero-change long freezes: keep valid returns bounded cleanly
    s_ret = np.where(np.isfinite(s_ret) & (np.abs(s_ret) <= 0.35), s_ret, np.nan)

    b_ok = np.isfinite(bx[1:]) & np.isfinite(bx[:-1]) & (bx[:-1] > 0.0)
    b_ret = np.full(b_ok.shape, np.nan, dtype=np.float64)
    b_ret[b_ok] = bx[1:][b_ok] / bx[:-1][b_ok] - 1.0
    return s_ret, b_ret


def estimate_pit_stock_betas(
    panel: V2PanelData,
    k: int,
    slot_indices: np.ndarray,
    lookback_days: int = 120,
    min_obs: int = 40,
    shrink_prior: float = 1.0,
    shrink_tau: float = 0.35,
) -> np.ndarray:
    """Estimate causal PIT individual stock betas with Vasicek Bayesian shrinkage toward 1.0."""
    n = len(slot_indices)
    betas = np.full(n, shrink_prior, dtype=np.float64)
    s_ret, b_ret = _pit_daily_returns(panel, k, slot_indices, lookback_days)
    if s_ret.shape[0] < min_obs or n == 0:
        return betas

    b_valid = np.isfinite(b_ret)
    if int(np.sum(b_valid)) < min_obs:
        return betas

    obs = np.isfinite(s_ret) & b_valid[:, None]
    n_obs = obs.sum(axis=0).astype(np.float64)
    enough = n_obs >= float(min_obs)
    if not np.any(enough):
        return betas

    r_s = np.where(obs, s_ret, 0.0)
    r_b = np.where(obs, b_ret[:, None], 0.0)
    denom_cnt = np.maximum(n_obs, 1.0)
    mean_s = r_s.sum(axis=0) / denom_cnt
    mean_b = r_b.sum(axis=0) / denom_cnt

    ds = np.where(obs, r_s - mean_s[None, :], 0.0)
    db = np.where(obs, r_b - mean_b[None, :], 0.0)
    cov_sb = (ds * db).sum(axis=0) / np.maximum(n_obs - 1.0, 1.0)
    var_b = (db * db).sum(axis=0) / np.maximum(n_obs - 1.0, 1.0)

    raw_beta = np.where(enough & (var_b > 1e-10), cov_sb / np.maximum(var_b, 1e-10), shrink_prior)
    raw_beta = np.clip(raw_beta, -0.5, 2.5)

    # Residual variance -> Vasicek OLS variance = res_var / ((n_obs - 2) * var_b)
    eps = np.where(obs, ds - raw_beta[None, :] * db, 0.0)
    res_var = (eps * eps).sum(axis=0) / np.maximum(n_obs - 2.0, 1.0)
    ols_var = np.where(enough & (var_b > 1e-10), res_var / np.maximum(n_obs * var_b, 1e-12), shrink_tau ** 2)
    prior_var = max(shrink_tau ** 2, 1e-6)
    weight_obs = prior_var / (prior_var + ols_var)
    shrunk = weight_obs * raw_beta + (1.0 - weight_obs) * shrink_prior
    betas[enough] = np.clip(shrunk[enough], 0.1, 2.2)
    return betas


def estimate_pit_covariance(
    panel: V2PanelData,
    k: int,
    slot_indices: np.ndarray,
    lookback_days: int = 120,
    min_obs: int = 30,
    annualize_days: float = 252.0,
) -> np.ndarray:
    """Estimate causal Ledoit-Wolf shrinkage-to-scaled-identity annualized covariance Sigma (N x N)."""
    n = len(slot_indices)
    fallback_var = 0.35 ** 2
    if n == 0:
        return np.empty((0, 0), dtype=np.float64)

    s_ret, _ = _pit_daily_returns(panel, k, slot_indices, lookback_days)
    t_len = s_ret.shape[0]
    if t_len < min_obs:
        return np.eye(n, dtype=np.float64) * fallback_var

    obs = np.isfinite(s_ret)
    cnt = obs.sum(axis=0)
    col_mean = np.divide(np.where(obs, s_ret, 0.0).sum(axis=0), np.maximum(cnt, 1), dtype=np.float64)
    col_mean = np.where(cnt >= 10, col_mean, 0.0)

    # Fill missing daily observations with stock's PIT mean so zero-variance padding doesn't distort too much,
    # then rescale columns with low observations gently toward cross-sectional median vol.
    X = np.where(obs, s_ret - col_mean[None, :], 0.0)
    sample = (X.T @ X) / float(t_len)
    # Rescale diagonals where obs < t_len
    scale_fac = np.sqrt(float(t_len) / np.maximum(cnt.astype(np.float64), float(min_obs)))
    scale_fac = np.clip(scale_fac, 1.0, 2.5)
    # Only apply obs adjustment to stocks with >= min_obs, otherwise set diagonal to cross-sectional median var
    valid_col = cnt >= min_obs
    diag = np.diag(sample).copy()
    if np.any(valid_col):
        med_var = float(np.median(diag[valid_col]))
    else:
        med_var = fallback_var / annualize_days
    for j in range(n):
        if not valid_col[j]:
            sample[j, :] = 0.0
            sample[:, j] = 0.0
            sample[j, j] = med_var

    # Oracle Approximating Shrinkage / Ledoit-Wolf shrinkage toward mu * I
    mu = float(np.trace(sample)) / float(n)
    target = mu * np.eye(n, dtype=np.float64)
    delta_mat = sample - target
    delta_sq = float(np.sum(delta_mat * delta_mat))

    # Empirical expectation of ||X_t X_t^T - S||_F^2 / T^2
    # X2 = X^2, sum_{t} (||x_t||^2)^2 - 2 tr(S^2) ... fast trace identity:
    row_norms_sq = np.sum(X * X, axis=1)
    phi_hat = float(np.mean(row_norms_sq ** 2) - float(np.sum(sample * sample))) / float(t_len)
    if delta_sq <= 1e-18:
        shrink = 1.0
    else:
        shrink = float(np.clip(phi_hat / delta_sq, 0.05, 1.0))

    sigma = (1.0 - shrink) * sample + shrink * target
    sigma = 0.5 * (sigma + sigma.T) * annualize_days
    # Numerical PSD guard
    min_diag = 1e-4
    idx_diag = np.arange(n)
    sigma[idx_diag, idx_diag] = np.maximum(sigma[idx_diag, idx_diag], min_diag)
    return sigma


def orthogonalize_scores_style(
    z: np.ndarray,
    panel: V2PanelData,
    k: int,
    slots: np.ndarray,
    beta_lookback: int = 120,
    strength: float = 1.0,
    preserve_industry_neutral: bool = True,
    min_group_size: int = 3,
    ridge_eps: float = 1e-3,
) -> np.ndarray:
    """Partially or fully orthogonalize cross-sectional score z against PIT Beta and Vol_60d.

    When preserve_industry_neutral=True (recommended after within_industry standardization),
    style regressors are industry-demeaned first so subtracting strength * (S_within @ theta)
    preserves exact zero industry means while smoothly neutralizing Beta & volatility tilt.
    """
    n = len(slots)
    if strength <= 0.0 or n < 10:
        return z.astype(np.float64, copy=True)

    betas = estimate_pit_stock_betas(panel, k, slots, lookback_days=beta_lookback)
    vol = panel.X_stat[k, slots, 6].astype(np.float64)
    betas = np.where(np.isfinite(betas), betas, 1.0)
    vol = np.where(np.isfinite(vol), np.clip(vol, -3.0, 3.0), 0.0)

    b_z = np.clip((betas - np.mean(betas)) / (np.std(betas) + 1e-8), -3.0, 3.0)
    v_z = np.clip((vol - np.mean(vol)) / (np.std(vol) + 1e-8), -3.0, 3.0)
    S = np.column_stack([b_z, v_z])

    if preserve_industry_neutral:
        ind = panel.industry_id[k, slots].astype(np.int64)
        S_w = S.copy()
        for u in np.unique(ind):
            grp = ind == u
            if u >= 0 and int(np.sum(grp)) >= min_group_size:
                S_w[grp] -= S_w[grp].mean(axis=0, keepdims=True)
            else:
                S_w[grp] -= S.mean(axis=0, keepdims=True)
        S_use = S_w
    else:
        S_use = S - S.mean(axis=0, keepdims=True)

    gram = S_use.T @ S_use + ridge_eps * np.eye(S_use.shape[1], dtype=np.float64)
    theta = np.linalg.solve(gram, S_use.T @ z.astype(np.float64))
    z_orth = z.astype(np.float64) - float(np.clip(strength, 0.0, 1.0)) * (S_use @ theta)
    z_std = float(np.std(z_orth))
    if z_std > 1e-8:
        z_orth = (z_orth - float(np.mean(z_orth))) / z_std
    return z_orth


def estimate_pit_structured_covariance(
    panel: V2PanelData,
    k: int,
    slot_indices: np.ndarray,
    lookback_days: int = 120,
    min_obs: int = 30,
    annualize_days: float = 252.0,
    ridge_b: float = 1e-2,
) -> np.ndarray:
    """Estimate causal Barra-style structured factor risk model: Sigma = B F B^T + D.

    Factors in B (N x K, strictly PIT at signal date k):
      - Shenwan L1 industry dummies (grouping rare <3 or missing into residual bucket)
      - 4 standardized styles: log_float_mv, beta_120d, vol_60d, log_turn_20d
    Factor covariance F (K x K) uses Ledoit-Wolf shrinkage on trailing daily OLS factor returns.
    Specific variance D (N x N diagonal) uses trailing idiosyncratic residual variances.
    """
    n = len(slot_indices)
    fallback_var = 0.35 ** 2
    if n == 0:
        return np.empty((0, 0), dtype=np.float64)

    s_ret, _ = _pit_daily_returns(panel, k, slot_indices, lookback_days)
    t_len = s_ret.shape[0]
    if t_len < min_obs or n < 15:
        return estimate_pit_covariance(panel, k, slot_indices, lookback_days, min_obs, annualize_days)

    # 1. Build strictly PIT factor exposure matrix B (N x K)
    ind = panel.industry_id[k, slot_indices].astype(np.int64)
    uniq, cnts = np.unique(ind, return_counts=True)
    valid_inds = [int(u) for u, c in zip(uniq, cnts) if u >= 0 and c >= 3]
    ind_cols = []
    covered = np.zeros(n, dtype=bool)
    for u in valid_inds:
        ind_cols.append((ind == u).astype(np.float64))
        covered |= (ind == u)
    if not np.all(covered) or len(ind_cols) == 0:
        ind_cols.append((~covered).astype(np.float64))

    def _clean_style(arr: np.ndarray) -> np.ndarray:
        a = np.where(np.isfinite(arr), arr, 0.0).astype(np.float64)
        a = np.clip(a, -3.0, 3.0)
        s = float(np.std(a))
        return (a - float(np.mean(a))) / (s + 1e-8)

    mv = _clean_style(panel.X_stat[k, slot_indices, 4])
    vol = _clean_style(panel.X_stat[k, slot_indices, 6])
    betas = estimate_pit_stock_betas(panel, k, slot_indices, lookback_days=lookback_days)
    beta_s = _clean_style((betas - np.mean(betas)) / (np.std(betas) + 1e-8))
    turn20 = _clean_style(np.nanmean(panel.X_seq[k, slot_indices, :, 4], axis=1))

    B = np.column_stack(ind_cols + [mv, beta_s, vol, turn20])  # (N, K)
    k_dim = B.shape[1]

    # 2. Daily cross-sectional factor returns F_daily (T x K)
    obs = np.isfinite(s_ret)
    cnt = obs.sum(axis=0)
    # Impute unobserved stock-days with that day's cross-sectional mean so regression is unbiased
    day_cnt = np.maximum(obs.sum(axis=1), 1)
    day_mean = np.where(obs, s_ret, 0.0).sum(axis=1) / day_cnt
    R_fill = np.where(obs, s_ret, day_mean[:, None])

    proj = np.linalg.solve(B.T @ B + ridge_b * np.eye(k_dim, dtype=np.float64), B.T)  # (K, N)
    F_daily = R_fill @ proj.T  # (T, K)

    # 3. Ledoit-Wolf shrinkage on low-dim factor covariance F (K x K)
    F_c = F_daily - F_daily.mean(axis=0, keepdims=True)
    S_f = (F_c.T @ F_c) / float(t_len)
    mu_f = float(np.trace(S_f)) / float(k_dim)
    tgt_f = mu_f * np.eye(k_dim, dtype=np.float64)
    delta_f = float(np.sum((S_f - tgt_f) ** 2))
    row_sq_f = np.sum(F_c * F_c, axis=1)
    phi_f = float(np.mean(row_sq_f ** 2) - float(np.sum(S_f * S_f))) / float(t_len)
    shrink_f = 1.0 if delta_f <= 1e-18 else float(np.clip(phi_f / delta_f, 0.05, 1.0))
    F_cov = ((1.0 - shrink_f) * S_f + shrink_f * tgt_f) * annualize_days
    F_cov = 0.5 * (F_cov + F_cov.T)

    # 4. Idiosyncratic diagonal variance D (N,) computed strictly on observed stock-days
    resid = s_ret - (F_daily @ B.T)
    resid_obs = np.where(obs, resid, 0.0)
    resid_mean = resid_obs.sum(axis=0) / np.maximum(cnt, 1)
    resid_c = np.where(obs, resid - resid_mean[None, :], 0.0)
    spec_var = (resid_c * resid_c).sum(axis=0) / np.maximum(cnt - 1, 1) * annualize_days

    valid_col = cnt >= min_obs
    med_spec = float(np.median(spec_var[valid_col])) if np.any(valid_col) else 0.09
    spec_var = np.where(valid_col, spec_var, med_spec)
    # Gentle shrinkage of extreme specific variances toward cross-sectional median
    spec_var = 0.85 * spec_var + 0.15 * med_spec
    spec_var = np.clip(spec_var, 0.05 ** 2, 1.20 ** 2)

    sigma = B @ F_cov @ B.T + np.diag(spec_var)
    sigma = 0.5 * (sigma + sigma.T)
    idx_diag = np.arange(n)
    sigma[idx_diag, idx_diag] = np.maximum(sigma[idx_diag, idx_diag], 1e-4)
    return sigma


@dataclass
class QPResult:
    weights: np.ndarray
    status: str  # "OPTIMAL", "MAX_ITER_FEASIBLE", "INFEASIBLE_FALLBACK"
    iterations: int
    primal_residual: float
    dual_residual: float
    ex_ante_te: float
    ex_ante_beta: Optional[float]
    max_ind_dev: float
    objective_value: float


def _check_feasibility(
    w: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    C: Optional[np.ndarray],
    l_c: Optional[np.ndarray],
    u_c: Optional[np.ndarray],
    tol: float = 5e-4,
) -> Tuple[bool, float]:
    v_sum = abs(float(w.sum()) - 1.0)
    v_box = float(max(np.max(lb - w), np.max(w - ub), 0.0))
    v_lin = 0.0
    if C is not None and C.shape[0] > 0:
        cw = C @ w
        assert l_c is not None and u_c is not None
        v_lin = float(max(np.max(l_c - cw), np.max(cw - u_c), 0.0))
    max_v = max(v_sum, v_box, v_lin)
    return max_v <= tol, max_v


def _fallback_projection(
    w_init: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    wb: np.ndarray,
) -> np.ndarray:
    """Water-filling simplex + box projection deterministic fallback."""
    w = np.clip(w_init.copy(), lb, ub)
    for _ in range(40):
        diff = 1.0 - float(w.sum())
        if abs(diff) <= 1e-10:
            break
        if diff > 0:
            room = ub - w
            r_sum = float(room.sum())
            if r_sum <= 1e-12:
                break
            w = w + min(diff, r_sum) * (room / r_sum)
        else:
            room = w - lb
            r_sum = float(room.sum())
            if r_sum <= 1e-12:
                break
            w = w - min(-diff, r_sum) * (room / r_sum)
    w = np.clip(w, lb, ub)
    s = float(w.sum())
    if s > 1e-12:
        w /= s
    else:
        w = wb / (wb.sum() + 1e-12)
    return w


def solve_alpha_risk_cost_qp(
    alpha: np.ndarray,
    wb: np.ndarray,
    sigma: np.ndarray,
    w_prev: np.ndarray,
    lam: float = 3.0,
    kappa: float = 0.03,
    lb: Optional[np.ndarray] = None,
    ub: Optional[np.ndarray] = None,
    ind_matrix: Optional[np.ndarray] = None,
    ind_dev_cap: Optional[float] = None,
    betas: Optional[np.ndarray] = None,
    beta_bounds: Optional[Tuple[float, float]] = None,
    rho: float = 2.0,
    max_iter: int = 800,
    tol: float = 1e-5,
) -> QPResult:
    """
    Solve convex index-enhancement QP via Cholesky-accelerated ADMM:
      min_w  lam * (w - wb)^T Sigma (w - wb) - alpha^T (w - wb) + kappa * ||w - w_prev||_1
      s.t.   1^T w = 1, lb <= w <= ub,
             |A_ind (w - wb)| <= ind_dev_cap,
             beta_min <= b^T w <= beta_max.
    """
    n = len(wb)
    wb = wb / (float(wb.sum()) + 1e-12)
    if lb is None:
        lb = np.zeros(n, dtype=np.float64)
    if ub is None:
        ub = np.ones(n, dtype=np.float64)

    # Sanity check box feasibility
    if float(lb.sum()) > 1.0 + 1e-6 or float(ub.sum()) < 1.0 - 1e-6 or np.any(lb > ub + 1e-8):
        w_fb = _fallback_projection(wb, np.zeros(n), np.ones(n), wb)
        return QPResult(
            weights=w_fb,
            status="INFEASIBLE_FALLBACK",
            iterations=0,
            primal_residual=1.0,
            dual_residual=0.0,
            ex_ante_te=0.0,
            ex_ante_beta=float(betas @ w_fb) if betas is not None else None,
            max_ind_dev=float(np.max(np.abs(ind_matrix @ (w_fb - wb)))) if ind_matrix is not None and ind_matrix.shape[0] > 0 else 0.0,
            objective_value=0.0,
        )

    # Assemble linear inequality matrix C_raw w in [l_raw, u_raw]
    c_rows: List[np.ndarray] = []
    l_list: List[np.ndarray] = []
    u_list: List[np.ndarray] = []

    if ind_matrix is not None and ind_matrix.shape[0] > 0 and ind_dev_cap is not None:
        ind_b = ind_matrix @ wb
        c_rows.append(ind_matrix)
        l_list.append(ind_b - float(ind_dev_cap))
        u_list.append(ind_b + float(ind_dev_cap))

    if betas is not None and beta_bounds is not None:
        c_rows.append(betas.reshape(1, -1))
        l_list.append(np.array([float(beta_bounds[0])], dtype=np.float64))
        u_list.append(np.array([float(beta_bounds[1])], dtype=np.float64))

    if c_rows:
        C_raw = np.vstack(c_rows).astype(np.float64)
        l_raw = np.concatenate(l_list).astype(np.float64)
        u_raw = np.concatenate(u_list).astype(np.float64)
        # Equilibrate each row by L2 norm for well-conditioned ADMM
        row_norms = np.maximum(np.linalg.norm(C_raw, axis=1), 1e-6)
        C = C_raw / row_norms[:, None]
        l_c = l_raw / row_norms
        u_c = u_raw / row_norms
    else:
        C_raw = np.empty((0, n), dtype=np.float64)
        l_raw = np.empty((0,), dtype=np.float64)
        u_raw = np.empty((0,), dtype=np.float64)
        C = C_raw
        l_c = l_raw
        u_c = u_raw

    has_lin = C.shape[0] > 0

    # P = 2 * lam * sigma + 2 * rho * I + rho * C^T C
    sig_sym = 0.5 * (sigma + sigma.T)
    P = 2.0 * float(lam) * sig_sym + 2.0 * float(rho) * np.eye(n, dtype=np.float64)
    if has_lin:
        P = P + float(rho) * (C.T @ C)

    c_fac = cho_factor(P, check_finite=False)
    ones = np.ones(n, dtype=np.float64)
    p_inv_1 = cho_solve(c_fac, ones, check_finite=False)
    denom_1 = float(ones @ p_inv_1)

    q_lin = alpha.astype(np.float64) + 2.0 * float(lam) * (sig_sym @ wb)
    kappa_over_rho = float(kappa) / float(rho)

    # Warm-start at wb projected cleanly
    w = _fallback_projection(wb, lb, ub, wb)
    z1 = w.copy()
    z2 = (w - w_prev).copy()
    z3 = (C @ w).copy() if has_lin else np.empty((0,), dtype=np.float64)

    u1 = np.zeros(n, dtype=np.float64)
    u2 = np.zeros(n, dtype=np.float64)
    u3 = np.zeros(C.shape[0], dtype=np.float64)

    r_norm = 1.0
    s_norm = 1.0
    iters_done = 0
    status = "MAX_ITER_FEASIBLE"

    for it in range(1, max_iter + 1):
        iters_done = it
        rhs = q_lin + rho * (z1 - u1) + rho * (w_prev + z2 - u2)
        if has_lin:
            rhs = rhs + rho * (C.T @ (z3 - u3))
        v = cho_solve(c_fac, rhs, check_finite=False)
        nu = (float(ones @ v) - 1.0) / denom_1
        w = v - nu * p_inv_1

        z1_new = np.clip(w + u1, lb, ub)
        d_turn = w - w_prev + u2
        if kappa_over_rho > 0.0:
            z2_new = np.sign(d_turn) * np.maximum(np.abs(d_turn) - kappa_over_rho, 0.0)
        else:
            z2_new = d_turn

        r1 = w - z1_new
        r2 = (w - w_prev) - z2_new
        s_sq = float(np.sum((z1_new - z1) ** 2) + np.sum((z2_new - z2) ** 2))
        r_sq = float(np.sum(r1 ** 2) + np.sum(r2 ** 2))

        u1 = u1 + r1
        u2 = u2 + r2
        z1 = z1_new
        z2 = z2_new

        if has_lin:
            cw = C @ w
            z3_new = np.clip(cw + u3, l_c, u_c)
            r3 = cw - z3_new
            r_sq += float(np.sum(r3 ** 2))
            s_sq += float(np.sum((z3_new - z3) ** 2))
            u3 = u3 + r3
            z3 = z3_new

        r_norm = float(np.sqrt(r_sq))
        s_norm = float(rho * np.sqrt(s_sq))
        if it >= 25 and r_norm <= tol and s_norm <= tol:
            # Verify raw unscaled constraint violation cleanly
            feas, _ = _check_feasibility(z1, lb, ub, C_raw, l_raw, u_raw, tol=2e-4)
            if feas:
                status = "OPTIMAL"
                break

    # Use primal iterate w if linear constraints are tighter, or z1 if box is exact and check feasibility
    cand = z1.copy()
    cand = cand / (float(cand.sum()) + 1e-12) if abs(float(cand.sum()) - 1.0) <= 5e-4 else w.copy()
    ok, _ = _check_feasibility(cand, lb, ub, C_raw, l_raw, u_raw, tol=1e-3)
    if not ok:
        # Try w directly clipped lightly if feasible, else fallback
        ok_w, _ = _check_feasibility(w, lb, ub, C_raw, l_raw, u_raw, tol=1e-3)
        if ok_w:
            cand = np.clip(w, lb, ub)
            cand /= float(cand.sum())
            status = "MAX_ITER_FEASIBLE"
        else:
            cand = _fallback_projection(wb, lb, ub, wb)
            status = "INFEASIBLE_FALLBACK"
    elif status != "OPTIMAL":
        status = "MAX_ITER_FEASIBLE"

    dw = cand - wb
    ex_te = float(np.sqrt(max(float(dw @ sig_sym @ dw), 0.0)))
    ex_beta = float(betas @ cand) if betas is not None else None
    max_ind = (
        float(np.max(np.abs(ind_matrix @ dw)))
        if ind_matrix is not None and ind_matrix.shape[0] > 0
        else 0.0
    )
    obj = float(lam * (dw @ sig_sym @ dw) - float(alpha @ dw) + kappa * np.sum(np.abs(cand - w_prev)))
    return QPResult(
        weights=cand,
        status=status,
        iterations=iters_done,
        primal_residual=r_norm,
        dual_residual=s_norm,
        ex_ante_te=ex_te,
        ex_ante_beta=ex_beta,
        max_ind_dev=max_ind,
        objective_value=obj,
    )


def _apply_industry_deviation_cap(
    w: np.ndarray,
    wb: np.ndarray,
    ind_id: np.ndarray,
    cap: float,
    max_stock_w: float,
    min_stock_w: float = 0.0,
) -> np.ndarray:
    """Iteratively project weights so |sum_{i in g}(w_i - wb_i)| <= cap while keeping sum(w) == 1."""
    w = np.clip(w.copy(), min_stock_w, max_stock_w)
    w = cap_and_renormalize(w, max_stock_w)
    valid_inds = [int(g) for g in np.unique(ind_id) if int(g) >= 0]
    if not valid_inds or cap <= 0.0:
        return w

    for _ in range(30):
        changed = False
        for g in valid_inds:
            m = ind_id == g
            w_g = float(w[m].sum())
            wb_g = float(wb[m].sum())
            lo = max(0.0, wb_g - cap)
            hi = min(1.0, wb_g + cap)
            if w_g > hi + 1e-7:
                scale = hi / (w_g + 1e-12)
                w[m] *= scale
                changed = True
            elif w_g < lo - 1e-7:
                if w_g > 1e-12:
                    w[m] *= lo / w_g
                else:
                    w[m] = lo / float(np.sum(m))
                changed = True
        w = cap_and_renormalize(w, max_stock_w)
        if not changed:
            break
    return w


def _build_ind_matrix(ind_ids: np.ndarray, min_count: int = 1) -> np.ndarray:
    rows = []
    for g in np.unique(ind_ids):
        if int(g) < 0:
            continue
        m = (ind_ids == g).astype(np.float64)
        if m.sum() >= min_count:
            rows.append(m)
    return np.vstack(rows) if rows else np.empty((0, len(ind_ids)), dtype=np.float64)


def make_base_only_weight_fn(
    base_method: str = "legacy_exp",
    float_mv_cap: float = 0.02,
) -> WeightFn:
    """Create passive benchmark-proxy WeightFn without alpha tilting (W1/W2)."""

    def _fn(
        k: int,
        signal_date: str,
        panel: V2PanelData,
        current_weights: Dict[int, float],
        state: Dict[str, Any],
    ) -> Dict[int, float]:
        mask = panel.valid_mask[k] & panel.sig_eligible[k]
        wb = compute_base_weights(panel, k, mask, method=base_method, float_mv_cap=float_mv_cap)
        out: Dict[int, float] = {}
        for m in np.where(mask)[0]:
            if wb[m] > 1e-9:
                out[int(panel.member_idx[k, m])] = float(wb[m])
        return out

    return _fn


def make_soft_tilt_v2_weight_fn(
    oos_scores: np.ndarray,
    cfg: V2ResearchConfig,
    base_method: str = "legacy_exp",
    float_mv_cap: float = 0.02,
    score_std_mode: str = "global",
    ind_dev_cap: Optional[float] = None,
    beta_bounds: Optional[Tuple[float, float]] = None,
    beta_lookback: int = 120,
    gamma: float = 1.0,
    cap_mult: float = 2.5,
    min_mult: float = 0.0,
    tail_drop_pct: Optional[float] = None,
    ema_alpha: Optional[float] = None,
    rebalance_stride: int = 1,
    max_stock_weight: float = 0.02,
    apply_max_cap: bool = False,
    orth_strength: float = 0.0,
    tilt_mode: str = "linear",
) -> WeightFn:
    """
    Create unified rule-based Soft-Tilt WeightFn matching make_soft_tilt_weight_fn exactly at defaults:
      - base_method ("equal", "legacy_exp", "raw_float_mv", "raw_float_mv_cap2")
      - score_std_mode ("global", "within_industry")
      - post-tilt industry deviation cap (ind_dev_cap)
      - post-tilt PIT Beta band adjustment (beta_bounds)
      - linear-clip Soft-Tilt clip(1.0 + gamma * z_s, min_mult, cap_mult) + optional quantile tail_drop_pct
    """
    alpha_ema = float(cfg.signal_ema_alpha if ema_alpha is None else ema_alpha)

    def _fn(
        k: int,
        signal_date: str,
        panel: V2PanelData,
        current_weights: Dict[int, float],
        state: Dict[str, Any],
    ) -> Dict[int, float]:
        step_cnt = int(state.get("_rebal_step", 0))
        state["_rebal_step"] = step_cnt + 1
        if rebalance_stride > 1 and (step_cnt % rebalance_stride != 0) and ("_prev_target" in state):
            return dict(state["_prev_target"])

        vm = panel.valid_mask[k] & np.isfinite(oos_scores[k])
        slots = np.where(vm)[0]
        if len(slots) == 0:
            return dict(current_weights)

        prev_ema: Dict[int, float] = state.setdefault("ema_scores", {})
        raw_k = oos_scores[k, slots].astype(np.float64)
        stock_ids = panel.member_idx[k, slots]
        smoothed = np.empty(len(slots), dtype=np.float64)
        for i, s_id in enumerate(stock_ids):
            sid = int(s_id)
            if sid in prev_ema and alpha_ema < 1.0:
                val = alpha_ema * float(raw_k[i]) + (1.0 - alpha_ema) * prev_ema[sid]
            else:
                val = float(raw_k[i])
            prev_ema[sid] = val
            smoothed[i] = val

        full_smooth = np.zeros(panel.member_idx.shape[1], dtype=np.float64)
        full_smooth[slots] = smoothed
        z_full = standardize_scores(
            full_smooth,
            vm,
            industry_id=panel.industry_id[k],
            mode=score_std_mode,
        )
        z = z_full[slots]
        if orth_strength > 0.0:
            z = orthogonalize_scores_style(
                z,
                panel=panel,
                k=k,
                slots=slots,
                beta_lookback=beta_lookback,
                strength=orth_strength,
                preserve_industry_neutral=(score_std_mode == "within_industry"),
            )

        wb_full = compute_base_weights(panel, k, vm, method=base_method, float_mv_cap=float_mv_cap)
        wb = wb_full[slots]

        if tilt_mode == "exp":
            mult = np.clip(np.exp(float(gamma) * np.clip(z, -2.5, 2.5)), float(min_mult), float(cap_mult))
        else:
            mult = np.clip(1.0 + float(gamma) * z, float(min_mult), float(cap_mult))
        if tail_drop_pct is not None and tail_drop_pct > 0.0:
            cut = float(np.percentile(z, float(tail_drop_pct) * 100.0))
            mult = np.where(z > cut, mult, 0.0)

        w_raw = wb * mult
        elig_sub = panel.sig_eligible[k, slots]
        active_or_held = np.array(
            [bool(elig_sub[i]) or (int(stock_ids[i]) in current_weights) for i in range(len(slots))],
            dtype=bool,
        )
        w_raw = np.where(active_or_held, w_raw, 0.0)

        eff_cap = max_stock_weight if (apply_max_cap or ind_dev_cap is not None or beta_bounds is not None) else 1.0
        w = cap_and_renormalize(w_raw, eff_cap) if eff_cap < 1.0 else (w_raw / (float(w_raw.sum()) + 1e-12))

        ind_sub = panel.industry_id[k, slots]
        if ind_dev_cap is not None:
            w = _apply_industry_deviation_cap(w, wb, ind_sub, float(ind_dev_cap), eff_cap)

        if beta_bounds is not None:
            betas = estimate_pit_stock_betas(panel, k, slots, lookback_days=beta_lookback)
            port_beta = float(betas @ w)
            b_lo, b_hi = float(beta_bounds[0]), float(beta_bounds[1])
            if port_beta < b_lo or port_beta > b_hi:
                ind_mat = _build_ind_matrix(ind_sub) if ind_dev_cap is not None else None
                qp_res = solve_alpha_risk_cost_qp(
                    alpha=0.05 * np.clip(z, -3.0, 3.0),
                    wb=wb,
                    sigma=np.eye(len(slots), dtype=np.float64) * 0.16,
                    w_prev=w,
                    lam=2.0,
                    kappa=0.0,
                    lb=np.zeros(len(slots), dtype=np.float64),
                    ub=np.where(active_or_held, eff_cap, 0.0),
                    ind_matrix=ind_mat,
                    ind_dev_cap=ind_dev_cap,
                    betas=betas,
                    beta_bounds=(b_lo, b_hi),
                    max_iter=500,
                )
                if qp_res.status != "INFEASIBLE_FALLBACK":
                    w = qp_res.weights
                else:
                    wb_beta = float(betas @ wb)
                    if abs(wb_beta - port_beta) > 1e-4:
                        target_b = b_lo if port_beta < b_lo else b_hi
                        alpha_b = float(np.clip((target_b - port_beta) / (wb_beta - port_beta), 0.0, 1.0))
                        w = (1.0 - alpha_b) * w + alpha_b * wb
                        if ind_dev_cap is not None:
                            w = _apply_industry_deviation_cap(w, wb, ind_sub, float(ind_dev_cap), eff_cap)

        target_dict = {int(stock_ids[i]): float(w[i]) for i in range(len(slots)) if w[i] > 1e-12}
        state["_prev_target"] = target_dict
        return target_dict

    return _fn


def make_qp_weight_fn(
    oos_scores: np.ndarray,
    cfg: V2ResearchConfig,
    base_method: str = "raw_float_mv_cap2",
    float_mv_cap: float = 0.02,
    score_std_mode: str = "global",
    alpha_scale: float = 0.05,
    lam: float = 3.0,
    kappa: float = 0.03,
    ind_dev_cap: Optional[float] = 0.02,
    beta_bounds: Optional[Tuple[float, float]] = (0.92, 1.08),
    beta_lookback: int = 120,
    cov_lookback: int = 120,
    active_stock_cap: Optional[float] = 0.015,
    ema_alpha: Optional[float] = None,
    rebalance_stride: int = 1,
    max_stock_weight: float = 0.02,
    clip_z: float = 3.0,
    diag_log: Optional[List[Dict[str, Any]]] = None,
    cov_mode: str = "ledoit_wolf",
    orth_strength: float = 0.0,
) -> WeightFn:
    """Create Alpha-Risk-Cost ADMM QP WeightFn and log solver diagnostics into diag_log / state."""
    alpha_ema = float(cfg.signal_ema_alpha if ema_alpha is None else ema_alpha)

    def _fn(
        k: int,
        signal_date: str,
        panel: V2PanelData,
        current_weights: Dict[int, float],
        state: Dict[str, Any],
    ) -> Dict[int, float]:
        step_cnt = int(state.get("_rebal_step", 0))
        state["_rebal_step"] = step_cnt + 1
        if rebalance_stride > 1 and (step_cnt % rebalance_stride != 0) and ("_prev_target" in state):
            return dict(state["_prev_target"])

        mask = panel.valid_mask[k] & panel.sig_eligible[k] & np.isfinite(oos_scores[k])
        slots = np.where(mask)[0]
        if len(slots) == 0:
            return dict(current_weights)

        prev_ema: Dict[int, float] = state.setdefault("ema_scores", {})
        raw_k = oos_scores[k, slots].astype(np.float64)
        smoothed = np.empty(len(slots), dtype=np.float64)
        stock_ids = panel.member_idx[k, slots]
        for i, s_id in enumerate(stock_ids):
            sid = int(s_id)
            if sid in prev_ema and alpha_ema < 1.0:
                val = alpha_ema * float(raw_k[i]) + (1.0 - alpha_ema) * prev_ema[sid]
            else:
                val = float(raw_k[i])
            prev_ema[sid] = val
            smoothed[i] = val

        full_smooth = np.zeros(panel.member_idx.shape[1], dtype=np.float64)
        full_smooth[slots] = smoothed
        z_full = standardize_scores(
            full_smooth,
            mask,
            industry_id=panel.industry_id[k],
            mode=score_std_mode,
        )
        z_raw = z_full[slots]
        if orth_strength > 0.0:
            z_raw = orthogonalize_scores_style(
                z_raw,
                panel=panel,
                k=k,
                slots=slots,
                beta_lookback=beta_lookback,
                strength=orth_strength,
                preserve_industry_neutral=(score_std_mode == "within_industry"),
            )
        z = np.clip(z_raw, -clip_z, clip_z)
        alpha_vec = float(alpha_scale) * z

        wb_full = compute_base_weights(panel, k, mask, method=base_method, float_mv_cap=float_mv_cap)
        wb = wb_full[slots]

        w_prev = np.array([float(current_weights.get(int(sid), 0.0)) for sid in stock_ids], dtype=np.float64)
        s_prev = float(w_prev.sum())
        if s_prev > 1e-8:
            w_prev = w_prev / s_prev
        else:
            w_prev = wb.copy()

        if active_stock_cap is not None:
            lb = np.maximum(0.0, wb - float(active_stock_cap))
            ub = np.minimum(max_stock_weight, wb + float(active_stock_cap))
        else:
            lb = np.zeros(len(slots), dtype=np.float64)
            ub = np.full(len(slots), max_stock_weight, dtype=np.float64)

        betas = estimate_pit_stock_betas(panel, k, slots, lookback_days=beta_lookback) if beta_bounds is not None else None
        if cov_mode == "structured_barra":
            sigma = estimate_pit_structured_covariance(panel, k, slots, lookback_days=cov_lookback)
        else:
            sigma = estimate_pit_covariance(panel, k, slots, lookback_days=cov_lookback)
        ind_sub = panel.industry_id[k, slots]
        ind_mat = _build_ind_matrix(ind_sub) if ind_dev_cap is not None else None

        res = solve_alpha_risk_cost_qp(
            alpha=alpha_vec,
            wb=wb,
            sigma=sigma,
            w_prev=w_prev,
            lam=lam,
            kappa=kappa,
            lb=lb,
            ub=ub,
            ind_matrix=ind_mat,
            ind_dev_cap=ind_dev_cap,
            betas=betas,
            beta_bounds=beta_bounds,
        )

        if res.status == "INFEASIBLE_FALLBACK" and ind_dev_cap is not None:
            res = solve_alpha_risk_cost_qp(
                alpha=alpha_vec,
                wb=wb,
                sigma=sigma,
                w_prev=w_prev,
                lam=lam,
                kappa=kappa,
                lb=lb,
                ub=ub,
                ind_matrix=ind_mat,
                ind_dev_cap=float(ind_dev_cap) * 1.5,
                betas=betas,
                beta_bounds=(beta_bounds[0] - 0.03, beta_bounds[1] + 0.03) if beta_bounds else None,
            )

        rec = {
            "k": int(k),
            "signal_date": str(signal_date),
            "status": res.status,
            "iterations": int(res.iterations),
            "primal_residual": float(res.primal_residual),
            "ex_ante_te": float(res.ex_ante_te),
            "ex_ante_beta": res.ex_ante_beta,
            "max_ind_dev": float(res.max_ind_dev),
            "l1_turnover": float(np.sum(np.abs(res.weights - w_prev))),
            "active_share": float(0.5 * np.sum(np.abs(res.weights - wb))),
        }
        state.setdefault("qp_diagnostics", []).append(rec)
        if diag_log is not None:
            diag_log.append(rec)

        target_dict = {int(stock_ids[i]): float(res.weights[i]) for i in range(len(slots)) if res.weights[i] > 1e-8}
        state["_prev_target"] = target_dict
        return target_dict

    return _fn
