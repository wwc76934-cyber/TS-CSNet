"""Tie-safe risk prediction evaluation, clustered/block bootstrap, LOYO, calibration, Holm & MDE (TS-T09)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


def tie_safe_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-safe ROC-AUC via Mann-Whitney U average ranks (invariant to input permutation)."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(s)
    y, s = y[m], s[m]
    n = len(y)
    if n < 2:
        return float("nan")
    pos_mask = y > 0.5
    n_pos = int(np.sum(pos_mask))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    u = float(np.sum(ranks[pos_mask]) - n_pos * (n_pos + 1) / 2.0)
    return float(u / (n_pos * n_neg))


def tie_safe_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-safe Average Precision (PR-AUC) aggregated at unique descending thresholds."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(s)
    y, s = (y[m] > 0.5).astype(np.float64), s[m]
    n = len(y)
    n_pos = float(np.sum(y))
    if n < 2 or n_pos <= 0.0 or n_pos >= float(n):
        return float("nan")

    # Sort descending and group exact ties into unique score levels
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    # Last index of each unique score block
    change = np.concatenate([np.where(s_ord[:-1] != s_ord[1:])[0], [n - 1]])
    tp = np.cumsum(y_ord)[change]
    tot = (change + 1).astype(np.float64)
    rec = tp / n_pos
    prec = tp / np.maximum(tot, 1.0)
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def tie_safe_topk_metrics(y_true: np.ndarray, scores: np.ndarray, frac: float = 0.10) -> Dict[str, float]:
    """Tie-aware Precision@K, Recall@K, and Lift@K (averages across boundary tie groups)."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(s)
    y, s = (y[m] > 0.5).astype(np.float64), s[m]
    n = len(y)
    n_pos = float(np.sum(y))
    if n < 5 or n_pos <= 0.0:
        return {"k": 0, "precision": float("nan"), "recall": float("nan"), "lift": float("nan")}
    k = max(1, int(round(frac * n)))
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    thresh = s_ord[k - 1]
    strictly_above = s_ord > thresh
    at_thresh = s_ord == thresh
    n_above = int(np.sum(strictly_above))
    rem = k - n_above
    tp_above = float(np.sum(y_ord[strictly_above]))
    rate_tie = float(np.mean(y_ord[at_thresh])) if np.any(at_thresh) else 0.0
    exp_tp = tp_above + rem * rate_tie
    prec = exp_tp / float(k)
    rec = exp_tp / n_pos
    base = n_pos / float(n)
    return {
        "k": int(k),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "lift": round(prec / max(base, 1e-12), 4),
    }


def brier_and_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 8,
) -> Dict[str, Any]:
    """Compute Brier score, Brier Skill Score, Expected Calibration Error (ECE), and bin curve."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(p)
    y, p = (y[m] > 0.5).astype(np.float64), np.clip(p[m], 0.0, 1.0)
    n = len(y)
    if n < 10:
        return {"n": int(n), "brier": float("nan"), "brier_skill": float("nan"), "ece": float("nan"), "bins": []}
    base = float(np.mean(y))
    brier = float(np.mean((p - y) ** 2))
    brier_ref = base * (1.0 - base)
    bss = 1.0 - brier / max(brier_ref, 1e-12) if brier_ref > 1e-12 else float("nan")

    # Quantile-based bins for stable low-N financial tail rates
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        edges = np.array([0.0, 1.0])
    ece = 0.0
    bins_out = []
    for b in range(len(edges) - 1):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == len(edges) - 2:
            bm = (p >= lo) & (p <= hi)
        else:
            bm = (p >= lo) & (p < hi)
        nb = int(np.sum(bm))
        if nb == 0:
            continue
        p_bar = float(np.mean(p[bm]))
        y_bar = float(np.mean(y[bm]))
        ece += (nb / float(n)) * abs(p_bar - y_bar)
        bins_out.append({
            "bin_idx": b,
            "n": nb,
            "pred_mean": round(p_bar, 5),
            "obs_rate": round(y_bar, 5),
            "abs_gap": round(abs(p_bar - y_bar), 5),
        })
    return {
        "n": int(n),
        "base_rate": round(base, 5),
        "brier": round(brier, 5),
        "brier_skill": round(bss, 4),
        "ece": round(float(ece), 5),
        "bins": bins_out,
    }


def evaluate_binary_risk_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    probs: Optional[np.ndarray] = None,
    min_n: int = 10,
    min_pos: int = 2,
) -> Dict[str, Any]:
    """Full edge-case-safe risk metric bundle (ROC-AUC, PR-AUC, Top10/20% Prec/Rec/Lift, Brier/ECE)."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(s)
    y_v = (y[m] > 0.5).astype(np.float64)
    s_v = s[m]
    n = int(len(y_v))
    pos = int(np.sum(y_v))
    neg = n - pos
    out: Dict[str, Any] = {
        "n": n,
        "pos": pos,
        "neg": neg,
        "base_rate": round(pos / max(n, 1), 5) if n > 0 else float("nan"),
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "prec_top10": float("nan"),
        "rec_top10": float("nan"),
        "lift_top10": float("nan"),
        "prec_top20": float("nan"),
        "rec_top20": float("nan"),
        "lift_top20": float("nan"),
    }
    if n < min_n or pos < min_pos or neg < min_pos:
        return out
    out["roc_auc"] = round(tie_safe_roc_auc(y_v, s_v), 4)
    out["pr_auc"] = round(tie_safe_pr_auc(y_v, s_v), 4)
    t10 = tie_safe_topk_metrics(y_v, s_v, 0.10)
    t20 = tie_safe_topk_metrics(y_v, s_v, 0.20)
    out.update({
        "prec_top10": t10["precision"],
        "rec_top10": t10["recall"],
        "lift_top10": t10["lift"],
        "prec_top20": t20["precision"],
        "rec_top20": t20["recall"],
        "lift_top20": t20["lift"],
    })
    if probs is not None:
        cal = brier_and_ece(y[m], np.asarray(probs, dtype=np.float64)[m])
        out["brier"] = cal["brier"]
        out["brier_skill"] = cal["brier_skill"]
        out["ece"] = cal["ece"]
    return out


def bootstrap_auc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    clusters: Optional[Sequence[Any]] = None,
    dates: Optional[Sequence[str]] = None,
    mode: str = "firm_cluster",
    block_size_months: int = 3,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute ROC-AUC & PR-AUC confidence intervals via firm-cluster or time-block bootstrap."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(s)
    idx_valid = np.where(m)[0]
    y_v, s_v = (y[idx_valid] > 0.5).astype(np.float64), s[idx_valid]
    point_roc = tie_safe_roc_auc(y_v, s_v)
    point_pr = tie_safe_pr_auc(y_v, s_v)
    if not np.isfinite(point_roc):
        return {"point_roc": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "se": float("nan"), "n_valid_boot": 0}

    rng = np.random.default_rng(seed)
    n = len(y_v)
    groups: List[np.ndarray] = []

    if mode == "firm_cluster" and clusters is not None:
        cl_arr = np.asarray(clusters)[idx_valid]
        df_g = pd.DataFrame({"c": cl_arr, "i": np.arange(n)})
        groups = [g["i"].to_numpy(dtype=np.int64) for _, g in df_g.groupby("c", sort=True)]
    elif mode == "time_block" and dates is not None:
        dt_arr = pd.to_datetime(np.asarray(dates)[idx_valid], errors="coerce")
        # Group into sequential time blocks of block_size_months months
        ym_int = (dt_arr.year * 12 + dt_arr.month).to_numpy()
        blk_id = (ym_int - int(np.nanmin(ym_int))) // max(int(block_size_months), 1)
        df_g = pd.DataFrame({"b": blk_id, "i": np.arange(n)})
        groups = [g["i"].to_numpy(dtype=np.int64) for _, g in df_g.groupby("b", sort=True)]
    else:
        groups = [np.array([i], dtype=np.int64) for i in range(n)]

    G = len(groups)
    rocs = []
    prs = []
    for _ in range(int(n_boot)):
        draw = rng.integers(0, G, size=G)
        sel = np.concatenate([groups[g] for g in draw])
        r = tie_safe_roc_auc(y_v[sel], s_v[sel])
        if np.isfinite(r):
            rocs.append(r)
            p = tie_safe_pr_auc(y_v[sel], s_v[sel])
            if np.isfinite(p):
                prs.append(p)

    if len(rocs) < 20:
        return {"point_roc": round(point_roc, 4), "point_pr": round(point_pr, 4),
                "ci_lo": float("nan"), "ci_hi": float("nan"), "se": float("nan"), "n_valid_boot": len(rocs)}
    arr = np.asarray(rocs, dtype=np.float64)
    p_arr = np.asarray(prs, dtype=np.float64) if len(prs) >= 20 else np.array([np.nan])
    return {
        "mode": mode,
        "n_groups": G,
        "point_roc": round(point_roc, 4),
        "roc_ci_lo": round(float(np.quantile(arr, 0.025)), 4),
        "roc_ci_hi": round(float(np.quantile(arr, 0.975)), 4),
        "roc_se": round(float(np.std(arr, ddof=1)), 4),
        "point_pr": round(point_pr, 4),
        "pr_ci_lo": round(float(np.quantile(p_arr, 0.025)), 4) if np.all(np.isfinite(p_arr)) else float("nan"),
        "pr_ci_hi": round(float(np.quantile(p_arr, 0.975)), 4) if np.all(np.isfinite(p_arr)) else float("nan"),
        "n_valid_boot": int(len(rocs)),
    }


def paired_auc_diff_bootstrap(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    clusters: Optional[Sequence[Any]] = None,
    dates: Optional[Sequence[str]] = None,
    mode: str = "firm_cluster",
    block_size_months: int = 3,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired ROC-AUC & PR-AUC difference (score_a - score_b) with cluster/block bootstrap CI & two-sided p."""
    y = np.asarray(y_true, dtype=np.float64)
    sa = np.asarray(score_a, dtype=np.float64)
    sb = np.asarray(score_b, dtype=np.float64)
    m = np.isfinite(y) & np.isfinite(sa) & np.isfinite(sb)
    idx_valid = np.where(m)[0]
    y_v, sa_v, sb_v = (y[idx_valid] > 0.5).astype(np.float64), sa[idx_valid], sb[idx_valid]
    auc_a = tie_safe_roc_auc(y_v, sa_v)
    auc_b = tie_safe_roc_auc(y_v, sb_v)
    pr_a = tie_safe_pr_auc(y_v, sa_v)
    pr_b = tie_safe_pr_auc(y_v, sb_v)
    if not (np.isfinite(auc_a) and np.isfinite(auc_b)):
        return {"n_common": int(len(y_v)), "auc_a": float("nan"), "auc_b": float("nan"), "diff_roc": float("nan"),
                "ci_lo": float("nan"), "ci_hi": float("nan"), "p_two_sided": float("nan")}

    diff_pt = auc_a - auc_b
    pr_diff_pt = pr_a - pr_b
    rng = np.random.default_rng(seed)
    n = len(y_v)

    if mode == "firm_cluster" and clusters is not None:
        cl_arr = np.asarray(clusters)[idx_valid]
        df_g = pd.DataFrame({"c": cl_arr, "i": np.arange(n)})
        groups = [g["i"].to_numpy(dtype=np.int64) for _, g in df_g.groupby("c", sort=True)]
    elif mode == "time_block" and dates is not None:
        dt_arr = pd.to_datetime(np.asarray(dates)[idx_valid], errors="coerce")
        ym_int = (dt_arr.year * 12 + dt_arr.month).to_numpy()
        blk_id = (ym_int - int(np.nanmin(ym_int))) // max(int(block_size_months), 1)
        df_g = pd.DataFrame({"b": blk_id, "i": np.arange(n)})
        groups = [g["i"].to_numpy(dtype=np.int64) for _, g in df_g.groupby("b", sort=True)]
    else:
        groups = [np.array([i], dtype=np.int64) for i in range(n)]

    G = len(groups)
    diffs = []
    pr_diffs = []
    for _ in range(int(n_boot)):
        draw = rng.integers(0, G, size=G)
        sel = np.concatenate([groups[g] for g in draw])
        ra = tie_safe_roc_auc(y_v[sel], sa_v[sel])
        rb = tie_safe_roc_auc(y_v[sel], sb_v[sel])
        if np.isfinite(ra) and np.isfinite(rb):
            diffs.append(ra - rb)
            pa = tie_safe_pr_auc(y_v[sel], sa_v[sel])
            pb = tie_safe_pr_auc(y_v[sel], sb_v[sel])
            if np.isfinite(pa) and np.isfinite(pb):
                pr_diffs.append(pa - pb)

    if len(diffs) < 20:
        return {"n_common": int(n), "auc_a": round(auc_a, 4), "auc_b": round(auc_b, 4), "diff_roc": round(diff_pt, 4),
                "ci_lo": float("nan"), "ci_hi": float("nan"), "p_two_sided": float("nan")}
    arr = np.asarray(diffs, dtype=np.float64)
    p_ge = float(np.mean(arr >= 0.0))
    p_le = float(np.mean(arr <= 0.0))
    p_two = min(1.0, 2.0 * min(p_ge, p_le))
    pr_arr = np.asarray(pr_diffs, dtype=np.float64) if len(pr_diffs) >= 20 else np.array([np.nan])
    return {
        "mode": mode,
        "n_common": int(n),
        "n_pos": int(np.sum(y_v)),
        "n_groups": int(G),
        "auc_a": round(auc_a, 4),
        "auc_b": round(auc_b, 4),
        "diff_roc": round(diff_pt, 4),
        "roc_diff_se": round(float(np.std(arr, ddof=1)), 4),
        "roc_diff_ci_lo": round(float(np.quantile(arr, 0.025)), 4),
        "roc_diff_ci_hi": round(float(np.quantile(arr, 0.975)), 4),
        "p_two_sided": round(p_two, 4),
        "pr_a": round(pr_a, 4),
        "pr_b": round(pr_b, 4),
        "diff_pr": round(pr_diff_pt, 4),
        "pr_diff_ci_lo": round(float(np.quantile(pr_arr, 0.025)), 4) if np.all(np.isfinite(pr_arr)) else float("nan"),
        "pr_diff_ci_hi": round(float(np.quantile(pr_arr, 0.975)), 4) if np.all(np.isfinite(pr_arr)) else float("nan"),
    }


def leave_one_year_out_auc(
    y_true: np.ndarray,
    scores: np.ndarray,
    years: Sequence[int],
) -> pd.DataFrame:
    """Compute both single-year ROC/PR-AUC AND Leave-One-Year-Out (LOYO) ROC/PR-AUC."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    yr = np.asarray(years, dtype=int)
    m = np.isfinite(y) & np.isfinite(s)
    y, s, yr = (y[m] > 0.5).astype(np.float64), s[m], yr[m]

    rows = []
    for y_val in sorted(np.unique(yr)):
        in_y = yr == y_val
        ex_y = yr != y_val
        rows.append({
            "Year": int(y_val),
            "Year_N": int(np.sum(in_y)),
            "Year_Pos": int(np.sum(y[in_y])),
            "Year_BaseRate": round(float(np.mean(y[in_y])), 4) if np.any(in_y) else float("nan"),
            "Year_ROC_AUC": round(tie_safe_roc_auc(y[in_y], s[in_y]), 4),
            "Year_PR_AUC": round(tie_safe_pr_auc(y[in_y], s[in_y]), 4),
            "LOYO_N": int(np.sum(ex_y)),
            "LOYO_Pos": int(np.sum(y[ex_y])),
            "LOYO_ROC_AUC": round(tie_safe_roc_auc(y[ex_y], s[ex_y]), 4),
            "LOYO_PR_AUC": round(tie_safe_pr_auc(y[ex_y], s[ex_y]), 4),
        })
    return pd.DataFrame(rows)


def repeat_event_icc(values: np.ndarray, firm_ids: Sequence[Any]) -> Dict[str, Any]:
    """One-way random-effects intraclass correlation (ICC) for repeated risk events within firms."""
    v = np.asarray(values, dtype=np.float64)
    f = np.asarray(firm_ids)
    m = np.isfinite(v)
    v, f = v[m], f[m]
    df = pd.DataFrame({"v": v, "f": f})
    counts = df.groupby("f").size()
    k_firms = len(counts)
    n_total = len(df)
    n_repeat_firms = int((counts >= 2).sum())
    n_events_in_repeat = int(counts[counts >= 2].sum())
    if k_firms < 3 or n_total <= k_firms:
        return {"n_events": n_total, "n_firms": k_firms, "n_repeat_firms": n_repeat_firms, "icc": float("nan")}

    grand = float(df["v"].mean())
    grp_means = df.groupby("f")["v"].mean()
    grp_n = counts
    ss_between = float(np.sum(grp_n * (grp_means - grand) ** 2))
    df_sub = df.merge(grp_means.rename("gm"), left_on="f", right_index=True)
    ss_within = float(np.sum((df_sub["v"] - df_sub["gm"]) ** 2))
    msb = ss_between / max(k_firms - 1, 1)
    msw = ss_within / max(n_total - k_firms, 1)
    k0 = (n_total - float(np.sum(grp_n ** 2)) / n_total) / max(k_firms - 1, 1)
    denom = msb + (k0 - 1.0) * msw
    icc = (msb - msw) / denom if denom > 1e-12 else 0.0
    # Effective independent sample size accounting for clustering: N_eff = N / (1 + (k0 - 1) * max(icc, 0))
    deff = 1.0 + max(k0 - 1.0, 0.0) * max(float(icc), 0.0)
    return {
        "n_events": int(n_total),
        "n_firms": int(k_firms),
        "n_repeat_firms": n_repeat_firms,
        "repeat_event_share_pct": round(100.0 * n_events_in_repeat / max(n_total, 1), 2),
        "mean_events_per_firm": round(n_total / max(k_firms, 1), 3),
        "icc_oneway": round(float(icc), 4),
        "design_effect": round(float(deff), 3),
        "n_effective_events": round(float(n_total / max(deff, 1.0)), 1),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order (NaN stays NaN)."""
    p = np.asarray(p_values, dtype=np.float64)
    out = np.full(len(p), np.nan, dtype=np.float64)
    valid = np.where(np.isfinite(p))[0]
    m = len(valid)
    if m == 0:
        return out.tolist()
    order = valid[np.argsort(p[valid])]
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = float(p[idx]) * (m - rank)
        running_max = max(running_max, adj)
        out[idx] = min(1.0, running_max)
    return [round(float(x), 5) if np.isfinite(x) else float("nan") for x in out]


def auc_mde_power(
    n_pos: int,
    n_neg: int,
    baseline_auc: float = 0.60,
    paired_corr: float = 0.50,
    alpha: float = 0.05,
    power: float = 0.80,
) -> Dict[str, float]:
    """Hanley-McNeil analytical SE and Minimum Detectable Effect (delta ROC-AUC) for single & paired tests."""
    if n_pos < 2 or n_neg < 2:
        return {"se_single": float("nan"), "mde_single_vs_05": float("nan"), "mde_paired_delta": float("nan")}
    a = float(np.clip(baseline_auc, 0.5, 0.99))
    q1 = a / (2.0 - a)
    q2 = 2.0 * a * a / (1.0 + a)
    var = (a * (1.0 - a) + (n_pos - 1) * (q1 - a * a) + (n_neg - 1) * (q2 - a * a)) / (n_pos * n_neg)
    se_single = float(np.sqrt(max(var, 1e-12)))
    se_paired = float(se_single * np.sqrt(max(2.0 * (1.0 - paired_corr), 1e-6)))
    z_crit = float(norm.ppf(1.0 - alpha / 2.0) + norm.ppf(power))
    return {
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
        "baseline_auc": round(a, 4),
        "hanley_mcneil_se": round(se_single, 4),
        "paired_delta_se": round(se_paired, 4),
        "mde_single_80pct_power": round(z_crit * se_single, 4),
        "mde_paired_80pct_power": round(z_crit * se_paired, 4),
    }
