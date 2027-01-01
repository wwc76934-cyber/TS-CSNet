"""TS-T12 Core Econometric, Causal Time-Decay & Alpha-Transmission Primitives.

Provides strictly leak-free statistical and portfolio-transmission operators:
  1. `twoway_clustered_ols`: Cameron-Gelbach-Miller (2011) two-way (firm + time) clustered OLS SEs & p-values.
  2. `descriptive_fwl_residualize`: Unified-sample Frisch-Waugh-Lovell residualization for C0-C4 controls
     (never silently median-imputing missing controls on mismatched X/Y masks!).
  3. `oof_fwl_residualize`: Strictly causal expanding annual time-series cross-fitting (`label_available_at <= cutoff`)
     supporting both Ridge linear controls and nonlinear HistGradientBoosting (`C5`) OOF residuals!
  4. `build_pit_td_text_tensor`: Strictly trading-day (`cal_dates`) PIT signal tensor (`pub_date < signal_date`)
     with **post-standardization** exponential decay so cross-sectional z-scoring NEVER cancels time decay!
  5. `compute_transfer_coefficient`: Risk-adjusted Transfer Coefficient (Clarke-de Silva-Thorley 2002 under
     strictly PIT trailing diagonal idiosyncratic vol proxy) plus linear & rank correlation proxies.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr


# ---------------------------------------------------------------------------
# 1. Exact Two-Way (Firm + Time) Clustered OLS (Cameron-Gelbach-Miller 2011)
# ---------------------------------------------------------------------------
def twoway_clustered_ols(
    y: np.ndarray,
    x_target: np.ndarray,
    firm_ids: np.ndarray,
    time_ids: np.ndarray,
    controls: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """OLS slope of y on [1, x_target, controls] with exact two-way (firm + time) clustered SE.

    Uses Cameron-Gelbach-Miller (2011): V_2way = V_firm + V_time - V_intersect (PSD eigenvalue floor).
    """
    y = np.asarray(y, dtype=np.float64)
    xt = np.asarray(x_target, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(xt)
    if controls is not None and controls.size > 0:
        C = np.asarray(controls, dtype=np.float64)
        if C.ndim == 1:
            C = C[:, None]
        m = m & np.all(np.isfinite(C), axis=1)
    else:
        C = None

    n = int(m.sum())
    if n < 30 or float(np.std(xt[m])) < 1e-12 or float(np.std(y[m])) < 1e-12:
        return {"n": float(n), "beta": np.nan, "se_2way": np.nan, "se_firm": np.nan, "se_time": np.nan, "t_2way": np.nan, "p_2way": np.nan}

    ym = y[m]
    xm = xt[m]
    fm = np.asarray(firm_ids)[m]
    tm = np.asarray(time_ids)[m]
    X = np.column_stack([np.ones(n), xm] + ([C[m]] if C is not None else []))
    # Drop zero-variance control columns gracefully
    keep_c = [0, 1] + [j for j in range(2, X.shape[1]) if float(np.std(X[:, j])) > 1e-12]
    X = X[:, keep_c]
    k = X.shape[1]

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ ym)
    resid = ym - X @ beta
    U = X * resid[:, None]  # (n, k) score matrix

    def _meat_clustered(keys: np.ndarray) -> Tuple[np.ndarray, int]:
        uniq, inv = np.unique(keys, return_inverse=True)
        g = len(uniq)
        S = np.zeros((g, k), dtype=np.float64)
        np.add.at(S, inv, U)
        dof = (g / max(g - 1, 1)) * ((n - 1) / max(n - k, 1))
        return dof * (S.T @ S), g

    M_f, nf = _meat_clustered(fm)
    M_t, nt = _meat_clustered(tm)
    # Intersection cluster (firm x time)
    ft_keys = np.array([f"{a}||{b}" for a, b in zip(fm, tm)], dtype=object)
    M_ft, _ = _meat_clustered(ft_keys)

    V_f = XtX_inv @ M_f @ XtX_inv
    V_t = XtX_inv @ M_t @ XtX_inv
    V_2 = XtX_inv @ (M_f + M_t - M_ft) @ XtX_inv
    # Enforce positive variance on target parameter (Cameron-Gelbach-Miller safeguard)
    var_f = max(float(V_f[1, 1]), 1e-30)
    var_t = max(float(V_t[1, 1]), 1e-30)
    var_2 = float(V_2[1, 1])
    if not np.isfinite(var_2) or var_2 <= 0.0:
        var_2 = max(var_f, var_t)
    se_f = math.sqrt(var_f)
    se_t = math.sqrt(var_t)
    se_2 = math.sqrt(var_2)
    b1 = float(beta[1])
    t2 = b1 / se_2
    p2 = float(min(1.0, 2.0 * (1.0 - norm.cdf(abs(t2)))))
    return {
        "n": float(n),
        "n_firms": float(nf),
        "n_times": float(nt),
        "beta": round(b1, 6),
        "se_2way": round(se_2, 6),
        "se_firm": round(se_f, 6),
        "se_time": round(se_t, 6),
        "t_2way": round(t2, 3),
        "p_2way": round(p2, 4),
    }


# ---------------------------------------------------------------------------
# 2. Unified-Sample Descriptive FWL Residualizer (C0-C4) & Causal OOF Cross-Fitting (C5)
# ---------------------------------------------------------------------------
def build_control_matrix(
    df: pd.DataFrame,
    cont_cols: Sequence[str],
    add_industry_fe: bool = False,
    add_ym_fe: bool = False,
    drop_missing_cont: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact control matrix + valid boolean mask (no silent median imputation when drop_missing_cont=True!)."""
    n = len(df)
    valid = np.ones(n, dtype=bool)
    cols: List[np.ndarray] = []
    for c in cont_cols:
        if c not in df.columns:
            continue
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
        if drop_missing_cont:
            valid &= np.isfinite(v)
        cols.append(v)

    if add_industry_fe and "b0_industry_id" in df.columns:
        inds = df["b0_industry_id"].fillna(-1).astype(int).to_numpy()
        u_ind = np.unique(inds)
        for ui in u_ind[1:]:
            cols.append((inds == ui).astype(np.float64))

    if add_ym_fe and "pub_date" in df.columns:
        yms = df["pub_date"].astype(str).str[:7].to_numpy()
        u_ym = np.unique(yms)
        for uy in u_ym[1:]:
            cols.append((yms == uy).astype(np.float64))

    if not cols:
        return np.empty((n, 0), dtype=np.float64), valid
    M = np.column_stack(cols)
    if not drop_missing_cont:
        for j in range(len(cont_cols)):
            v = M[:, j]
            med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
            M[:, j] = np.where(np.isfinite(v), v, med)
    return M, valid


def descriptive_fwl_residualize(
    x: np.ndarray,
    y: np.ndarray,
    controls: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Frisch-Waugh-Lovell residualization of BOTH x and y on the IDENTICAL valid sample."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    m = valid_mask & np.isfinite(xv) & np.isfinite(yv)
    if controls.size > 0:
        m = m & np.all(np.isfinite(controls), axis=1)
    x_res = np.full(len(xv), np.nan, dtype=np.float64)
    y_res = np.full(len(yv), np.nan, dtype=np.float64)
    if int(m.sum()) < 30:
        return x_res, y_res, m
    if controls.size == 0:
        x_res[m] = xv[m] - float(np.mean(xv[m]))
        y_res[m] = yv[m] - float(np.mean(yv[m]))
        return x_res, y_res, m

    C = controls[m]
    # Standardize non-dummy columns for numerical stability
    sd = np.std(C, axis=0)
    keep = sd > 1e-12
    C_use = (C[:, keep] - np.mean(C[:, keep], axis=0)) / sd[keep]
    X_des = np.column_stack([np.ones(int(m.sum())), C_use])
    bx, *_ = np.linalg.lstsq(X_des, xv[m], rcond=None)
    by, *_ = np.linalg.lstsq(X_des, yv[m], rcond=None)
    x_res[m] = xv[m] - X_des @ bx
    y_res[m] = yv[m] - X_des @ by
    return x_res, y_res, m


def oof_fwl_residualize(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    avail_col: str,
    cont_cols: Sequence[str],
    add_industry_fe: bool = True,
    nonlinear: bool = False,
    min_train: int = 80,
    eval_years: Sequence[int] = (2016, 2017, 2018, 2019, 2020, 2021),
    ridge_alpha: float = 25.0,
) -> Dict[str, np.ndarray]:
    """Strictly causal expanding-window OOF residualization (`label_available_at <= train_cutoff`).

    For every test year `yr`, ALL standardization, median imputation, and nuisance models `E[Y|Z]` and `E[X|Z]`
    are fitted EXCLUSIVELY on mature historical rows where `avail_date <= (yr-1)-12-31` (for Y) and
    `pub_date <= (yr-1)-12-31` (for X). ZERO future-sample information enters historical predictions!
    """
    n = len(df)
    x_all = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=np.float64)
    y_all = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
    years = df["pub_year"].astype(int).to_numpy()
    pub_dates = df["pub_date"].astype(str).to_numpy()
    avail_dates = df[avail_col].astype(str).to_numpy()

    Z_raw_list = [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in cont_cols if c in df.columns]
    n_cont = len(Z_raw_list)
    if add_industry_fe and "b0_industry_id" in df.columns:
        inds = df["b0_industry_id"].fillna(-1).astype(int).to_numpy()
        u_ind = np.unique(inds)
        for ui in u_ind[1:]:
            Z_raw_list.append((inds == ui).astype(np.float64))
    Z_all = np.column_stack(Z_raw_list) if Z_raw_list else np.zeros((n, 0), dtype=np.float64)

    y_hat_oof = np.full(n, np.nan, dtype=np.float64)
    x_hat_oof = np.full(n, np.nan, dtype=np.float64)
    y_hat_plus_x_oof = np.full(n, np.nan, dtype=np.float64)

    if nonlinear:
        from tscs_alpha.v3.semantic_models.models import RegularizedGBDTModel

    for yr in sorted(set(eval_years)):
        cutoff = f"{yr - 1}-12-31"
        te_mask = years == yr
        tr_y_mask = (avail_dates != "") & (avail_dates <= cutoff) & np.isfinite(y_all)
        tr_x_mask = (pub_dates != "") & (pub_dates <= cutoff) & np.isfinite(x_all)
        if int(te_mask.sum()) == 0 or int(tr_y_mask.sum()) < min_train:
            continue

        # Fit causal imputation & standardization strictly on mature training fold!
        Z_tr_y = Z_all[tr_y_mask].copy()
        Z_te = Z_all[te_mask].copy()
        meds = np.nanmedian(Z_tr_y, axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0)
        for j in range(Z_tr_y.shape[1]):
            Z_tr_y[:, j] = np.where(np.isfinite(Z_tr_y[:, j]), Z_tr_y[:, j], meds[j])
            Z_te[:, j] = np.where(np.isfinite(Z_te[:, j]), Z_te[:, j], meds[j])
        mu = np.mean(Z_tr_y, axis=0)
        sd = np.std(Z_tr_y, axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        Z_tr_ys = (Z_tr_y - mu) / sd
        Z_tes = (Z_te - mu) / sd
        y_tr = y_all[tr_y_mask]

        if nonlinear:
            mdl_y = RegularizedGBDTModel(n_estimators=55, max_depth=3, learning_rate=0.05, min_samples_leaf=25, l2_reg=8.0, subsample=0.80, objective="mse", seed=42)
            mdl_y.fit(Z_tr_ys[:, :n_cont], y_tr)
            y_hat_oof[te_mask] = mdl_y.predict(Z_tes[:, :n_cont])
            # Also fit Z + X model strictly on mature rows where X is finite!
            m_yx = tr_y_mask & np.isfinite(x_all)
            if int(m_yx.sum()) >= min_train:
                Z_tr_yx = Z_all[m_yx].copy()
                for j in range(Z_tr_yx.shape[1]):
                    Z_tr_yx[:, j] = np.where(np.isfinite(Z_tr_yx[:, j]), Z_tr_yx[:, j], meds[j])
                Z_tr_yxs = (Z_tr_yx - mu) / sd
                x_tr_yx = x_all[m_yx]
                x_te_c = np.where(np.isfinite(x_all[te_mask]), x_all[te_mask], float(np.nanmedian(x_tr_yx)))
                mdl_yx = RegularizedGBDTModel(n_estimators=55, max_depth=3, learning_rate=0.05, min_samples_leaf=25, l2_reg=8.0, subsample=0.80, objective="mse", seed=42)
                mdl_yx.fit(np.column_stack([Z_tr_yxs[:, :n_cont], x_tr_yx]), y_all[m_yx])
                y_hat_plus_x_oof[te_mask] = mdl_yx.predict(np.column_stack([Z_tes[:, :n_cont], x_te_c]))
        else:
            p = Z_tr_ys.shape[1]
            y_mu = float(np.mean(y_tr))
            w_y = np.linalg.solve(Z_tr_ys.T @ Z_tr_ys + ridge_alpha * np.eye(p), Z_tr_ys.T @ (y_tr - y_mu))
            y_hat_oof[te_mask] = Z_tes @ w_y + y_mu

            m_yx = tr_y_mask & np.isfinite(x_all)
            if int(m_yx.sum()) >= min_train:
                Z_tr_yx = Z_all[m_yx].copy()
                for j in range(Z_tr_yx.shape[1]):
                    Z_tr_yx[:, j] = np.where(np.isfinite(Z_tr_yx[:, j]), Z_tr_yx[:, j], meds[j])
                Z_tr_yxs = (Z_tr_yx - mu) / sd
                x_m = x_all[m_yx]
                x_mu, x_sd = float(np.mean(x_m)), max(float(np.std(x_m)), 1e-8)
                x_ms = (x_m - x_mu) / x_sd
                x_tes = np.where(np.isfinite(x_all[te_mask]), (x_all[te_mask] - x_mu) / x_sd, 0.0)
                ZX_tr = np.column_stack([Z_tr_yxs, x_ms])
                ZX_te = np.column_stack([Z_tes, x_tes])
                y_m_mu = float(np.mean(y_all[m_yx]))
                w_yx = np.linalg.solve(ZX_tr.T @ ZX_tr + ridge_alpha * np.eye(p + 1), ZX_tr.T @ (y_all[m_yx] - y_m_mu))
                y_hat_plus_x_oof[te_mask] = ZX_te @ w_yx + y_m_mu

        # Nuisance model E[X | Z] fit strictly on historical pub_date <= cutoff
        if int(tr_x_mask.sum()) >= min_train:
            Z_tr_x = Z_all[tr_x_mask].copy()
            for j in range(Z_tr_x.shape[1]):
                Z_tr_x[:, j] = np.where(np.isfinite(Z_tr_x[:, j]), Z_tr_x[:, j], meds[j])
            Z_tr_xs = (Z_tr_x - mu) / sd
            x_tr = x_all[tr_x_mask]
            if nonlinear:
                mdl_x = RegularizedGBDTModel(n_estimators=45, max_depth=3, learning_rate=0.05, min_samples_leaf=25, l2_reg=8.0, subsample=0.80, objective="mse", seed=42)
                mdl_x.fit(Z_tr_xs[:, :n_cont], x_tr)
                x_hat_oof[te_mask] = mdl_x.predict(Z_tes[:, :n_cont])
            else:
                p = Z_tr_xs.shape[1]
                x_mu2 = float(np.mean(x_tr))
                w_x = np.linalg.solve(Z_tr_xs.T @ Z_tr_xs + ridge_alpha * np.eye(p), Z_tr_xs.T @ (x_tr - x_mu2))
                x_hat_oof[te_mask] = Z_tes @ w_x + x_mu2

    return {
        "y_hat_oof": y_hat_oof,
        "y_resid_oof": y_all - y_hat_oof,
        "x_hat_oof": x_hat_oof,
        "x_resid_oof": x_all - x_hat_oof,
        "y_hat_plus_x_oof": y_hat_plus_x_oof,
    }


# ---------------------------------------------------------------------------
# 3. Strictly Trading-Day PIT Signal Tensor with Post-Standardization Decay!
# ---------------------------------------------------------------------------
def build_pit_td_text_tensor(
    panel,
    scores_a1: np.ndarray,
    df_events: pd.DataFrame,
    val_col: str,
    max_age_td: int,
    half_life_td: Optional[float] = None,
    orthogonalize_vs_a1: bool = True,
    extra_orth_cols: Optional[Sequence[str]] = None,
    min_cs_n: int = 15,
    max_signal_date: str = "2021-12-31",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal `(K, M)` trading-day PIT text signal tensor.

    Guarantees:
      1. Strict causality: only events with `pub_date < signal_date` (strictly earlier trading day!) enter.
      2. Exact trading-day calendar: `age_td = sig_cal_idx - pub_cal_idx` in `(0, max_age_td]` (zero calendar-day approximation!).
      3. Post-standardization decay: cross-sectional rank-zscore and A1-orthogonalization occur FIRST,
         and `0.5 ** (age_td / half_life_td)` is multiplied AFTER standardization so standardization NEVER
         cancels the time-decay profile!
      4. Missing/UNKNOWN/uncovered stocks remain exact `0.0` neutral (`cov_mat = False`).

    Returns `(signal_tensor, covered_mask, age_td_tensor)`.
    """
    K, M = scores_a1.shape
    cal = np.asarray(panel.cal_dates).astype(str)
    sec_to_sid = {str(c): i for i, c in enumerate(panel.stock_codes)}

    # Map each event pub_date to the last trading day index <= pub_date (strictly < signal_cal_idx ensures pub_date < signal_date!)
    ev_by_sid: Dict[int, List[Tuple[int, float, List[float]]]] = {}
    extra_cols = list(extra_orth_cols or [])
    for r in df_events.itertuples(index=False):
        sid = sec_to_sid.get(str(r.security_id))
        val = getattr(r, val_col, np.nan)
        pd_s = str(r.pub_date)[:10]
        if sid is None or pd.isna(val) or not np.isfinite(float(val)) or len(pd_s) != 10:
            continue
        # Last trading date <= pub_date (if pub_date is weekend, maps to preceding Fri -> next Mon has age_td = 1!)
        idx_pub = int(np.searchsorted(cal, pd_s, side="right")) - 1
        if idx_pub < 0:
            continue
        ex_v = []
        for ec in extra_cols:
            ev = getattr(r, ec, np.nan)
            ex_v.append(float(ev) if (pd.notna(ev) and np.isfinite(float(ev))) else np.nan)
        ev_by_sid.setdefault(sid, []).append((idx_pub, float(val), ex_v))

    for sid in ev_by_sid:
        ev_by_sid[sid].sort(key=lambda t: t[0])

    raw_mat = np.full((K, M), np.nan, dtype=np.float64)
    age_mat = np.full((K, M), np.nan, dtype=np.float64)
    extra_mats = [np.full((K, M), np.nan, dtype=np.float64) for _ in extra_cols]

    for k in range(K):
        sd_str = str(panel.signal_dates[k])[:10]
        if sd_str > max_signal_date:
            continue
        d_sig = int(panel.signal_cal_idx[k])
        vm = panel.valid_mask[k]
        slots = np.where(vm)[0]
        for slot in slots:
            sid = int(panel.member_idx[k, slot])
            lst = ev_by_sid.get(sid)
            if not lst:
                continue
            best = None
            for idx_pub, v, ex_v in lst:
                # Strict PIT: pub_date strictly before signal_date (if pub_date == signal_date, cal[idx_pub] == sd_str -> rejected!)
                if idx_pub < d_sig and cal[idx_pub] < sd_str:
                    age_td = d_sig - idx_pub
                    if 0 < age_td <= max_age_td:
                        best = (age_td, v, ex_v)
                elif idx_pub >= d_sig:
                    break
            if best is not None:
                age_td, v, ex_v = best
                raw_mat[k, slot] = v
                age_mat[k, slot] = float(age_td)
                for j, ev_val in enumerate(ex_v):
                    extra_mats[j][k, slot] = ev_val

    sig_mat = np.zeros((K, M), dtype=np.float64)
    cov_mat = np.zeros((K, M), dtype=bool)
    for k in range(K):
        vm = panel.valid_mask[k]
        m = vm & np.isfinite(raw_mat[k]) & np.isfinite(scores_a1[k])
        n = int(m.sum())
        if n < min_cs_n:
            continue
        # Step 1: Cross-sectional rank-zscore on covered stocks
        r = rankdata(raw_mat[k, m]) / (n + 1.0)
        z_t = norm.ppf(np.clip(r, 1e-4, 1.0 - 1e-4))
        # Step 2: Orthogonalize vs [1, A1, optional extra controls]
        if orthogonalize_vs_a1:
            X_cols = [np.ones(n), scores_a1[k, m].astype(np.float64)]
            for em in extra_mats:
                ev = em[k, m]
                if np.isfinite(ev).sum() >= max(10, n // 2):
                    med_e = float(np.nanmedian(ev))
                    ev_c = np.where(np.isfinite(ev), ev, med_e)
                    if float(np.std(ev_c)) > 1e-8:
                        X_cols.append((ev_c - float(np.mean(ev_c))) / float(np.std(ev_c)))
            X = np.column_stack(X_cols)
            beta, *_ = np.linalg.lstsq(X, z_t, rcond=None)
            z_t = z_t - X @ beta
        sd = float(np.std(z_t))
        if sd > 1e-8:
            z_std = np.clip(z_t / sd, -3.0, 3.0)
            # Step 3: POST-standardization causal time-decay (guaranteed NOT canceled by z-scoring!)
            if half_life_td is not None and half_life_td > 0.0:
                decay = np.power(0.5, age_mat[k, m] / float(half_life_td))
                z_std = z_std * decay
            sig_mat[k, m] = z_std
            cov_mat[k, m] = True

    return sig_mat, cov_mat, age_mat


# ---------------------------------------------------------------------------
# 4. Risk-Adjusted Transfer Coefficient (Clarke-de Silva-Thorley 2002)
# ---------------------------------------------------------------------------
def estimate_pit_idio_vol(panel, k: int, slots: np.ndarray, lookback_td: int = 60) -> np.ndarray:
    """Strictly PIT trailing 60-day stock return volatility (diagonal covariance proxy for TC)."""
    d_sig = int(panel.signal_cal_idx[k])
    d0 = max(1, d_sig - lookback_td)
    sids = panel.member_idx[k, slots]
    px = panel.hfq_close[d0 - 1 : d_sig + 1, sids].astype(np.float64)
    rets = np.diff(px, axis=0) / np.where(px[:-1] > 1e-8, px[:-1], np.nan)
    vols = np.nanstd(rets, axis=0, ddof=1)
    med = float(np.nanmedian(vols)) if np.isfinite(vols).any() else 0.025
    return np.clip(np.where(np.isfinite(vols) & (vols > 1e-4), vols, med), 0.005, 0.15)


def compute_transfer_coefficient(
    w_active: np.ndarray,
    alpha_signal: np.ndarray,
    sigma_diag: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute diagonal-risk-model Transfer Coefficient + linear & rank correlation proxies.

    Under diagonal covariance Sigma = diag(sigma_i^2):
      TC_diag = corr(Sigma^{1/2} w_active, Sigma^{-1/2} alpha)
              = corr(sigma_i * w_active_i, alpha_i / sigma_i)
    Explicitly reports both TC_diag (risk-adjusted proxy) and raw linear / Spearman rank correlations.
    """
    wa = np.asarray(w_active, dtype=np.float64)
    al = np.asarray(alpha_signal, dtype=np.float64)
    sg = np.asarray(sigma_diag, dtype=np.float64)
    m = np.isfinite(wa) & np.isfinite(al) & np.isfinite(sg) & (sg > 1e-6)
    if mask is not None:
        m = m & np.asarray(mask, dtype=bool)
    if int(m.sum()) < 10 or float(np.std(wa[m])) < 1e-12 or float(np.std(al[m])) < 1e-12:
        return {"tc_diag": np.nan, "corr_linear": np.nan, "corr_rank": np.nan}
    u = sg[m] * wa[m]
    v = al[m] / sg[m]
    tc_diag = float(np.corrcoef(u, v)[0, 1]) if (float(np.std(u)) > 1e-12 and float(np.std(v)) > 1e-12) else np.nan
    c_lin = float(np.corrcoef(wa[m], al[m])[0, 1])
    c_rnk = float(spearmanr(wa[m], al[m]).statistic)
    return {"tc_diag": tc_diag, "corr_linear": c_lin, "corr_rank": c_rnk}
