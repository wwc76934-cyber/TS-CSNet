"""Factor Research, Neutralization, Fama-MacBeth & Statistical Inference for TS-CSNet V2 (TS-T03)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, t as student_t

from .config import V2ResearchConfig
from .panel import V2PanelData


def newey_west_tstat(series: np.ndarray, max_lag: int = 3) -> Tuple[float, float, float, float]:
    """Compute sample mean, Newey-West HAC standard error, t-stat, and two-sided p-value."""
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mu = float(arr.mean())
    e = arr - mu
    lrv = float(np.dot(e, e) / n)
    upper = min(max_lag, n - 1)
    for lag in range(1, upper + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        gamma_l = float(np.dot(e[lag:], e[:-lag]) / n)
        lrv += 2.0 * w * gamma_l
    lrv = max(lrv, 1e-18)
    se = float(np.sqrt(lrv / n))
    t_val = float(mu / se)
    p_val = float(2.0 * student_t.sf(abs(t_val), df=max(1, n - 1)))
    return mu, se, t_val, p_val


def block_bootstrap_ci(
    series: np.ndarray,
    block_len: int = 4,
    n_boot: int = 2000,
    seed: int = 42,
    ann_periods: float = 26.0,
) -> Dict[str, float]:
    """Circular block bootstrap 95% confidence intervals for mean and annualized Sharpe/IR."""
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 8:
        return {
            "mean": float("nan"), "mean_ci95_lo": float("nan"), "mean_ci95_hi": float("nan"),
            "ir_ann": float("nan"), "ir_ci95_lo": float("nan"), "ir_ci95_hi": float("nan"),
        }
    rng = np.random.default_rng(seed)
    b = max(1, min(block_len, n))
    n_blocks = int(np.ceil(n / b))

    boot_means = np.empty(n_boot, dtype=np.float64)
    boot_irs = np.empty(n_boot, dtype=np.float64)
    ann_scale = np.sqrt(ann_periods)
    for i in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(s + np.arange(b)) % n for s in starts])[:n]
        samp = arr[idx]
        m = samp.mean()
        sd = samp.std(ddof=1)
        boot_means[i] = m
        boot_irs[i] = (m / (sd + 1e-12)) * ann_scale

    mu = float(arr.mean())
    ir = float((mu / (arr.std(ddof=1) + 1e-12)) * ann_scale)
    return {
        "mean": mu,
        "mean_ci95_lo": float(np.quantile(boot_means, 0.025)),
        "mean_ci95_hi": float(np.quantile(boot_means, 0.975)),
        "ir_ann": ir,
        "ir_ci95_lo": float(np.quantile(boot_irs, 0.025)),
        "ir_ci95_hi": float(np.quantile(boot_irs, 0.975)),
    }


def _cs_z(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    m = valid & np.isfinite(arr)
    if int(m.sum()) < 5:
        return out
    v = arr[m].astype(np.float64)
    sd = v.std()
    if sd < 1e-12:
        out[m] = 0.0
    else:
        out[m] = (v - v.mean()) / sd
    return out


def extract_interpretable_factors(
    panel: V2PanelData,
    cfg: V2ResearchConfig,
) -> Dict[str, np.ndarray]:
    """Extract 15 scalar cross-sectional factors (8 static + 7 sequence summaries) matching signal dates."""
    k_cnt, m_cnt = panel.valid_mask.shape
    factors: Dict[str, np.ndarray] = {}

    for idx, name in enumerate(cfg.static_features):
        mat = np.where(panel.valid_mask, panel.X_stat[:, :, idx].astype(np.float64), np.nan)
        factors[name] = mat

    seq_defs = [
        ("seq_ret_20d_mean", 0, slice(None)),
        ("seq_ret_5d_mean", 0, slice(-5, None)),
        ("seq_gap_oc_20d_mean", 1, slice(None)),
        ("seq_log_hl_20d_mean", 2, slice(None)),
        ("seq_close_pos_20d_mean", 3, slice(None)),
        ("seq_log_turn_20d_mean", 4, slice(None)),
        ("seq_amt_ratio_20d_mean", 5, slice(None)),
    ]
    for name, c_idx, t_slice in seq_defs:
        mat = np.full((k_cnt, m_cnt), np.nan, dtype=np.float64)
        for k in range(k_cnt):
            vm = panel.valid_mask[k]
            if not np.any(vm):
                continue
            raw_summary = panel.X_seq[k, :, t_slice, c_idx].mean(axis=1)
            mat[k] = _cs_z(raw_summary, vm)
        factors[name] = mat

    return factors


def neutralize_cross_section(
    vals: np.ndarray,
    valid: np.ndarray,
    industry_id: Optional[np.ndarray] = None,
    size_vals: Optional[np.ndarray] = None,
) -> np.ndarray:
    """OLS cross-sectional residualization on Shenwan L1 industry dummies and/or log_float_mv."""
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    mask = valid & np.isfinite(vals)
    if size_vals is not None:
        mask = mask & np.isfinite(size_vals)
    n = int(mask.sum())
    if n < 15:
        return out

    cols = [np.ones(n, dtype=np.float64)]
    if industry_id is not None:
        inds = industry_id[mask]
        uniq = np.unique(inds[inds >= 0])
        if len(uniq) > 1:
            # Drop first category as reference to preserve full column rank with intercept
            for uid in uniq[1:]:
                cols.append((inds == uid).astype(np.float64))
    if size_vals is not None:
        sv = size_vals[mask].astype(np.float64)
        cols.append((sv - sv.mean()) / (sv.std() + 1e-12))

    X = np.column_stack(cols)
    y = vals[mask].astype(np.float64)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sd = resid.std()
    out[mask] = (resid - resid.mean()) / (sd + 1e-12) if sd > 1e-12 else 0.0
    return out


def compute_horizon_return_matrix(panel: V2PanelData, horizon_steps: int) -> np.ndarray:
    """Compute exact open-to-open return matrix (K, M) for custom weekly schedule horizon steps."""
    k_cnt, m_cnt = panel.valid_mask.shape
    out = np.full((k_cnt, m_cnt), np.nan, dtype=np.float64)
    for k in range(k_cnt - horizon_steps):
        e_start = int(panel.exec_cal_idx[k])
        e_end = int(panel.exec_cal_idx[k + horizon_steps])
        vm = panel.valid_mask[k]
        s_arr = panel.member_idx[k, vm]
        if len(s_arr) == 0:
            continue
        p0 = panel.hfq_open[e_start, s_arr].astype(np.float64)
        p1 = panel.hfq_open[e_end, s_arr].astype(np.float64)
        ok = np.isfinite(p0) & (p0 > 0) & np.isfinite(p1) & (p1 > 0)
        ret = np.full(len(s_arr), np.nan, dtype=np.float64)
        ret[ok] = p1[ok] / p0[ok] - 1.0
        out[k, vm] = ret
    return out


def evaluate_single_factor(
    factor_name: str,
    factor_mat: np.ndarray,
    panel: V2PanelData,
    rebal_indices: np.ndarray,
    dev_years: Sequence[int],
    confirm_years: Sequence[int],
    horizon_returns: Optional[Dict[int, np.ndarray]] = None,
    fixed_direction: Optional[float] = None,
) -> Tuple[List[Dict[str, object]], pd.DataFrame, List[Dict[str, object]]]:
    """Evaluate a scalar factor rigorously with DEV-locked direction (zero CONFIRM snooping)."""
    dev_set = {str(y) for y in dev_years}
    conf_set = {str(y) for y in confirm_years}

    # 1. Determine factor direction strictly on DEV periods unless fixed_direction supplied
    if fixed_direction is None:
        dev_raw_ics = []
        for k in rebal_indices:
            if str(panel.signal_dates[k])[:4] not in dev_set:
                continue
            m = panel.label_valid[k] & np.isfinite(factor_mat[k])
            if int(m.sum()) < 30:
                continue
            f = factor_mat[k, m]
            y = panel.y_raw[k, m].astype(np.float64)
            if np.std(f) < 1e-10 or np.std(y) < 1e-10:
                continue
            r = spearmanr(f, y).statistic
            if np.isfinite(r):
                dev_raw_ics.append(float(r))
        direction = 1.0 if (not dev_raw_ics or np.mean(dev_raw_ics) >= 0.0) else -1.0
    else:
        direction = 1.0 if fixed_direction >= 0 else -1.0

    dir_mat = factor_mat * direction

    # 2. Collect per-period metrics across all rebal_indices
    per_period: List[Dict[str, object]] = []
    prev_top_set: Optional[set[int]] = None

    for k in rebal_indices:
        d_str = str(panel.signal_dates[k])
        yr = int(d_str[:4])
        m = panel.label_valid[k] & np.isfinite(dir_mat[k])
        if int(m.sum()) < 50:
            continue
        f = dir_mat[k, m]
        y = panel.y_raw[k, m].astype(np.float64)
        sids = panel.member_idx[k, m]
        if np.std(f) < 1e-10 or np.std(y) < 1e-10:
            continue

        p_ic = float(pearsonr(f, y).statistic)
        r_ic = float(spearmanr(f, y).statistic)
        ranks = pd.Series(f).rank(method="first").to_numpy()
        q_idx = np.clip((ranks - 1) * 5 // len(f), 0, 4).astype(int)
        q_rets = [float(y[q_idx == q].mean()) for q in range(5)]
        mono_rho = float(spearmanr([1, 2, 3, 4, 5], q_rets).statistic)

        top_set = set(int(sids[i]) for i in range(len(sids)) if q_idx[i] == 4)
        if prev_top_set is None:
            q5_to = np.nan
        else:
            q5_to = 1.0 - len(top_set & prev_top_set) / max(len(top_set), 1)
        prev_top_set = top_set

        rec: Dict[str, object] = {
            "Factor": factor_name,
            "Signal_Date": d_str,
            "Year": yr,
            "Split": "DEV" if d_str[:4] in dev_set else ("CONFIRM" if d_str[:4] in conf_set else "OTHER"),
            "Direction": direction,
            "PearsonIC": p_ic,
            "RankIC": r_ic,
            "Q1": q_rets[0],
            "Q2": q_rets[1],
            "Q3": q_rets[2],
            "Q4": q_rets[3],
            "Q5": q_rets[4],
            "Q5_minus_Q1": q_rets[4] - q_rets[0],
            "Q_Monotonicity": mono_rho,
            "Q5_Turnover": q5_to,
        }
        if horizon_returns:
            for h_step, h_mat in horizon_returns.items():
                yh = h_mat[k, m]
                ok_h = np.isfinite(yh)
                if int(ok_h.sum()) >= 50 and np.std(f[ok_h]) > 1e-10 and np.std(yh[ok_h]) > 1e-10:
                    rec[f"RankIC_h{h_step}"] = float(spearmanr(f[ok_h], yh[ok_h]).statistic)
                else:
                    rec[f"RankIC_h{h_step}"] = np.nan
        per_period.append(rec)

    pdf = pd.DataFrame(per_period)
    summary_rows: List[Dict[str, object]] = []
    decay_rows: List[Dict[str, object]] = []

    for sp_name, mask in [
        ("Full_13y", np.ones(len(pdf), dtype=bool)),
        ("DEV_2013_2021", (pdf["Split"] == "DEV").to_numpy()),
        ("CONFIRM_2022_2025", (pdf["Split"] == "CONFIRM").to_numpy()),
    ]:
        sub = pdf[mask]
        if sub.empty:
            continue
        r_arr = sub["RankIC"].to_numpy(dtype=np.float64)
        p_arr = sub["PearsonIC"].to_numpy(dtype=np.float64)
        mu_r, _, t_nw, p_nw = newey_west_tstat(r_arr, max_lag=3)
        sd_r = float(np.std(r_arr, ddof=1))
        icir_ann = float((mu_r / (sd_r + 1e-12)) * np.sqrt(26.0))
        ls_arr = sub["Q5_minus_Q1"].to_numpy(dtype=np.float64)
        ls_mu, _, ls_t, _ = newey_west_tstat(ls_arr, max_lag=3)

        summary_rows.append({
            "Factor": factor_name,
            "Split": sp_name,
            "Direction": direction,
            "Periods": int(len(sub)),
            "PearsonIC": float(np.nanmean(p_arr)),
            "RankIC": mu_r,
            "RankIC_Std": sd_r,
            "RankICIR_Ann": icir_ann,
            "HAC_t": t_nw,
            "HAC_p": p_nw,
            "IC_WinRate": float((r_arr > 0).mean()),
            "Q1_Ret": float(sub["Q1"].mean()),
            "Q2_Ret": float(sub["Q2"].mean()),
            "Q3_Ret": float(sub["Q3"].mean()),
            "Q4_Ret": float(sub["Q4"].mean()),
            "Q5_Ret": float(sub["Q5"].mean()),
            "Q5_minus_Q1": ls_mu,
            "Q5_Q1_HAC_t": ls_t,
            "Monotonicity_Rho": float(sub["Q_Monotonicity"].mean()),
            "Q5_OneWay_Turnover": float(sub["Q5_Turnover"].mean()),
        })

    if horizon_returns:
        for h_step in sorted(horizon_returns):
            col = f"RankIC_h{h_step}"
            arr = pdf[col].to_numpy(dtype=np.float64)
            mu_h, _, t_h, p_h = newey_west_tstat(arr, max_lag=max(2, h_step))
            decay_rows.append({
                "Factor": factor_name,
                "Direction": direction,
                "Horizon_Weeks": h_step,
                "Approx_Trading_Days": h_step * 5,
                "RankIC": mu_h,
                "HAC_t": t_h,
                "HAC_p": p_h,
            })

    return summary_rows, pdf, decay_rows


def run_fama_macbeth(
    factor_dict: Dict[str, np.ndarray],
    panel: V2PanelData,
    rebal_indices: np.ndarray,
    directions: Optional[Dict[str, float]] = None,
    include_industry_dummies: bool = True,
) -> pd.DataFrame:
    """Run Fama-MacBeth cross-sectional OLS on biweekly return (%) with Newey-West HAC t-stats."""
    f_names = list(factor_dict.keys())
    slopes: Dict[str, List[float]] = {fn: [] for fn in f_names}
    r2_list: List[float] = []

    for k in rebal_indices:
        m = panel.label_valid[k].copy()
        for fn in f_names:
            m &= np.isfinite(factor_dict[fn][k])
        n = int(m.sum())
        if n < len(f_names) + 40:
            continue

        y = panel.y_raw[k, m].astype(np.float64) * 100.0  # Percent return per 1-SD exposure
        f_cols = []
        for fn in f_names:
            d_sgn = 1.0 if directions is None else directions.get(fn, 1.0)
            v = factor_dict[fn][k, m].astype(np.float64) * d_sgn
            f_cols.append((v - v.mean()) / (v.std() + 1e-12))

        cols = [np.ones(n, dtype=np.float64)] + f_cols
        if include_industry_dummies:
            inds = panel.industry_id[k, m]
            uniq = np.unique(inds[inds >= 0])
            if len(uniq) > 1:
                for uid in uniq[1:]:
                    cols.append((inds == uid).astype(np.float64))

        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        y_hat = X @ beta
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        ss_res = float(np.sum((y - y_hat) ** 2))
        r2_list.append(1.0 - ss_res / (ss_tot + 1e-12))
        for i, fn in enumerate(f_names):
            slopes[fn].append(float(beta[1 + i]))

    rows = []
    mean_r2 = float(np.mean(r2_list)) if r2_list else float("nan")
    for fn in f_names:
        mu, se, t_nw, p_nw = newey_west_tstat(np.array(slopes[fn], dtype=np.float64), max_lag=3)
        rows.append({
            "Factor": fn,
            "FM_Mean_Slope_Pct": mu,
            "HAC_SE": se,
            "HAC_t": t_nw,
            "HAC_p": p_nw,
            "Periods": len(slopes[fn]),
            "Mean_CS_R2": mean_r2,
        })
    return pd.DataFrame(rows)


def compute_correlation_and_vif(
    factor_dict: Dict[str, np.ndarray],
    panel: V2PanelData,
    rebal_indices: np.ndarray,
    directions: Optional[Dict[str, float]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute time-series average cross-sectional Spearman correlation matrix & VIF."""
    f_names = list(factor_dict.keys())
    p = len(f_names)
    corr_accum = np.zeros((p, p), dtype=np.float64)
    n_corr = 0
    vif_accum = np.zeros(p, dtype=np.float64)
    n_vif = 0

    for k in rebal_indices:
        m = panel.valid_mask[k].copy()
        for fn in f_names:
            m &= np.isfinite(factor_dict[fn][k])
        if int(m.sum()) < p + 20:
            continue
        mat = np.column_stack([
            factor_dict[fn][k, m].astype(np.float64) * (1.0 if directions is None else directions.get(fn, 1.0))
            for fn in f_names
        ])
        cmat = spearmanr(mat).statistic
        if cmat.shape == (p, p) and np.all(np.isfinite(cmat)):
            corr_accum += cmat
            n_corr += 1

        # Linear VIF from standardized factor matrix
        mat_z = (mat - mat.mean(axis=0)) / (mat.std(axis=0) + 1e-12)
        R = (mat_z.T @ mat_z) / len(mat_z)
        try:
            inv_R = np.linalg.pinv(R, rcond=1e-6)
            vifs = np.diag(inv_R)
            if np.all(np.isfinite(vifs)):
                vif_accum += vifs
                n_vif += 1
        except Exception:
            pass

    corr_df = pd.DataFrame(corr_accum / max(n_corr, 1), index=f_names, columns=f_names)
    vif_df = pd.DataFrame({"Factor": f_names, "Mean_VIF": vif_accum / max(n_vif, 1)})
    return corr_df, vif_df
