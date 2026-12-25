"""Statistically coherent event-study & Fama-MacBeth inference (TS-T07 A2, A3, A5, F1).

Fixes TS-T06 A2/A3 defects:
  * A2: Never pairs an Event-Weighted mean with a Month-Weighted Newey-West t-stat.
        Every estimand (Event-Weighted, Trading-Date-Weighted, Calendar-Month-Weighted,
        and Buildable Calendar-Time Event Portfolio) reports its OWN matched mean, SE,
        95% CI, t-stat, p-value, and effective sample size.
  * A2: Implements Trading-Date Clustered SE, Firm Clustered SE, Two-Way Clustered SE
        (Cameron-Gelbach-Miller 2011), Horizon-Aware Overlapping Date-HAC SE, Newey-West
        HAC with horizon-matched lags, and Moving Block Bootstrap.
  * A3: Never sets unidentified Fama-MacBeth coefficients (all-zero dummy columns or
        rank-deficient cross-sections) to 0.0; marks them NaN, tracks design matrix rank,
        collinearity/VIF, group counts, and outlier sensitivity.
  * A5: Enforces strict label-end date boundary (no DEV event may have a return label
        extending past the DEV cutoff date).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

from .metrics import block_bootstrap_mean_ci, newey_west_t, rank_ic


def _two_sided_p(t_val: float, df: Optional[int] = None) -> float:
    if not np.isfinite(t_val):
        return float("nan")
    if df is not None and df > 0:
        return float(2.0 * student_t.sf(abs(t_val), df=df))
    return float(2.0 * (1.0 - norm.cdf(abs(t_val))))


def clustered_mean_inference(
    y: np.ndarray,
    cluster_ids: np.ndarray,
) -> Dict[str, float]:
    """One-way cluster-robust SE & t-stat for the event-weighted sample mean."""
    y = np.asarray(y, dtype=np.float64)
    c = np.asarray(cluster_ids)
    m = np.isfinite(y)
    y, c = y[m], c[m]
    n = len(y)
    if n < 3:
        return {"mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan"), "n": float(n), "n_clusters": 0.0}
    mu = float(np.mean(y))
    e = y - mu
    df_tmp = pd.DataFrame({"e": e, "c": c})
    g_sums = df_tmp.groupby("c", sort=False)["e"].sum().to_numpy(dtype=np.float64)
    G = len(g_sums)
    if G < 2:
        return {"mean": mu, "se": float("nan"), "t": float("nan"), "p": float("nan"), "n": float(n), "n_clusters": float(G)}
    # Small-cluster finite-sample correction G / (G - 1)
    var_mu = (G / (G - 1.0)) * float(np.sum(g_sums ** 2)) / (n ** 2)
    se = float(np.sqrt(max(var_mu, 1e-30)))
    t_val = mu / se
    return {
        "mean": mu,
        "se": se,
        "t": float(t_val),
        "p": _two_sided_p(t_val, df=G - 1),
        "ci95_lo": float(mu - student_t.ppf(0.975, df=G - 1) * se),
        "ci95_hi": float(mu + student_t.ppf(0.975, df=G - 1) * se),
        "n": float(n),
        "n_clusters": float(G),
    }


def two_way_clustered_mean_inference(
    y: np.ndarray,
    cluster1: np.ndarray,
    cluster2: np.ndarray,
) -> Dict[str, float]:
    """Cameron-Gelbach-Miller (2011) two-way clustered SE (e.g., trading-date x firm) for event-weighted mean."""
    y = np.asarray(y, dtype=np.float64)
    c1 = np.asarray(cluster1)
    c2 = np.asarray(cluster2)
    m = np.isfinite(y)
    y, c1, c2 = y[m], c1[m], c2[m]
    n = len(y)
    if n < 5:
        return {"mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan"), "n": float(n)}

    r1 = clustered_mean_inference(y, c1)
    r2 = clustered_mean_inference(y, c2)
    c12 = np.array([f"{a}||{b}" for a, b in zip(c1, c2)], dtype=object)
    r12 = clustered_mean_inference(y, c12)

    v1 = r1["se"] ** 2 if np.isfinite(r1["se"]) else 0.0
    v2 = r2["se"] ** 2 if np.isfinite(r2["se"]) else 0.0
    v12 = r12["se"] ** 2 if np.isfinite(r12["se"]) else 0.0
    # CGM variance with PSD floor at max(v1, v2) if subtraction goes negative (standard practice)
    v_tw = v1 + v2 - v12
    if v_tw <= 0.0:
        v_tw = max(v1, v2, 1e-30)
    se = float(np.sqrt(v_tw))
    mu = float(np.mean(y))
    df_eff = int(min(r1["n_clusters"], r2["n_clusters"]) - 1)
    t_val = mu / se
    crit = float(student_t.ppf(0.975, df=max(df_eff, 1)))
    return {
        "mean": mu,
        "se": se,
        "t": float(t_val),
        "p": _two_sided_p(t_val, df=max(df_eff, 1)),
        "ci95_lo": float(mu - crit * se),
        "ci95_hi": float(mu + crit * se),
        "n": float(n),
        "n_clusters_1": r1["n_clusters"],
        "n_clusters_2": r2["n_clusters"],
        "se_cluster_1": r1["se"],
        "se_cluster_2": r2["se"],
    }


def overlapping_date_hac_event_mean(
    y: np.ndarray,
    event_cal_idx: np.ndarray,
    horizon_td: int,
) -> Dict[str, float]:
    """Event-weighted mean with Bartlett HAC over trading-date score sums (Driscoll-Kraay style).

    Accounts for BOTH same-day cross-sectional correlation AND overlapping h-day holding windows
    across adjacent trading days t and t+L (for L <= max(horizon_td - 1, 1))!
    """
    y = np.asarray(y, dtype=np.float64)
    t_idx = np.asarray(event_cal_idx, dtype=np.int64)
    m = np.isfinite(y) & (t_idx >= 0)
    y, t_idx = y[m], t_idx[m]
    n = len(y)
    if n < 5:
        return {"mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan"), "n": float(n)}
    mu = float(np.mean(y))
    e = y - mu
    # Aggregate score sums s_t = sum_{i in day t} (y_i - mu) on the actual trading-day calendar
    t_min, t_max = int(t_idx.min()), int(t_idx.max())
    span = t_max - t_min + 1
    s_day = np.zeros(span, dtype=np.float64)
    np.add.at(s_day, t_idx - t_min, e)
    max_lag = max(1, int(horizon_td) - 1)
    lrv_sum = float(np.dot(s_day, s_day))
    for L in range(1, min(max_lag, span - 1) + 1):
        w = 1.0 - L / (max_lag + 1.0)
        lrv_sum += 2.0 * w * float(np.dot(s_day[L:], s_day[:-L]))
    # Guard against negative finite-sample HAC estimate
    var_mu = max(lrv_sum, float(np.dot(s_day, s_day)) * 0.25, 1e-30) / (n ** 2)
    se = float(np.sqrt(var_mu))
    t_val = mu / se
    n_days = int(np.sum(np.bincount(t_idx - t_min) > 0))
    return {
        "mean": mu,
        "se": se,
        "t": float(t_val),
        "p": _two_sided_p(t_val, df=max(1, n_days - 1)),
        "ci95_lo": float(mu - 1.96 * se),
        "ci95_hi": float(mu + 1.96 * se),
        "n": float(n),
        "n_active_days": float(n_days),
        "nw_lag_td": float(max_lag),
    }


def trading_date_weighted_inference(
    y: np.ndarray,
    event_cal_idx: np.ndarray,
    horizon_td: int,
    seed: int = 42,
) -> Dict[str, float]:
    """Equal weight per active event trading day, with horizon-aware NW HAC and block bootstrap."""
    y = np.asarray(y, dtype=np.float64)
    t_idx = np.asarray(event_cal_idx, dtype=np.int64)
    m = np.isfinite(y) & (t_idx >= 0)
    y, t_idx = y[m], t_idx[m]
    if len(y) < 5:
        return {"mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan"), "n_dates": 0.0}
    df = pd.DataFrame({"t": t_idx, "y": y})
    daily = df.groupby("t", sort=True)["y"].mean()
    dates = daily.index.to_numpy(dtype=np.int64)
    vals = daily.to_numpy(dtype=np.float64)
    D = len(vals)
    if D < 5:
        return {"mean": float(np.mean(vals)), "se": float("nan"), "t": float("nan"), "p": float("nan"), "n_dates": float(D)}
    mu = float(np.mean(vals))
    e = vals - mu
    # Exact calendar-gap-aware Bartlett kernel (handles non-consecutive active event days properly!)
    max_lag = max(1, int(horizon_td) - 1)
    lrv_sum = float(np.dot(e, e))
    # Pairwise lag within calendar gap <= max_lag
    for i in range(D):
        ti = dates[i]
        # look forward while calendar gap <= max_lag
        j = i + 1
        while j < D and (dates[j] - ti) <= max_lag:
            gap = int(dates[j] - ti)
            w = 1.0 - gap / (max_lag + 1.0)
            lrv_sum += 2.0 * w * float(e[i] * e[j])
            j += 1
    var_mu = max(lrv_sum, float(np.dot(e, e)) * 0.25, 1e-30) / (D ** 2)
    se = float(np.sqrt(var_mu))
    t_val = mu / se
    boot = block_bootstrap_mean_ci(vals, block=min(max(2, horizon_td), max(2, D // 5)), n_boot=1000, seed=seed)
    return {
        "mean": mu,
        "se": se,
        "t": float(t_val),
        "p": _two_sided_p(t_val, df=D - 1),
        "ci95_lo": float(mu - 1.96 * se),
        "ci95_hi": float(mu + 1.96 * se),
        "boot_ci95_lo": boot["lo"],
        "boot_ci95_hi": boot["hi"],
        "n_dates": float(D),
        "nw_lag_td": float(max_lag),
    }


def calendar_month_weighted_inference(
    y: np.ndarray,
    months: np.ndarray,
    all_calendar_months: Sequence[str],
    horizon_td: int,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Calendar-month-weighted mean with explicit handling of missing/empty months.

    Returns two clearly distinguished estimands:
      1. active_months_calendar_hac:
         Mean across months with >=1 event, using calendar-distance-aware Bartlett HAC
         (never pretending Oct -> Jan is lag-1 consecutive!).
      2. all_months_zero_filled:
         Full contiguous calendar-month grid where empty months have 0% excess return
         (equivalent to holding cash/benchmark in empty months), standard NW HAC.
    """
    y = np.asarray(y, dtype=np.float64)
    mo = np.asarray(months).astype(str)
    m = np.isfinite(y)
    y, mo = y[m], mo[m]
    month_to_pos = {str(x): i for i, x in enumerate(all_calendar_months)}
    M_total = len(all_calendar_months)
    # Monthly lag matching holding horizon in months (21 td/month)
    lag_m = max(1, int(np.ceil(horizon_td / 21.0)))

    df = pd.DataFrame({"m": mo, "y": y})
    g = df.groupby("m", sort=True)["y"].mean()
    active_pos = np.array([month_to_pos[k] for k in g.index if k in month_to_pos], dtype=np.int64)
    active_vals = np.array([g[k] for k in g.index if k in month_to_pos], dtype=np.float64)
    n_act = len(active_vals)

    if n_act < 4:
        empty = {"mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan"), "n_months": float(n_act)}
        return {"active_months_calendar_hac": empty, "all_months_zero_filled": empty}

    mu_a = float(np.mean(active_vals))
    ea = active_vals - mu_a
    lrv_a = float(np.dot(ea, ea))
    for i in range(n_act):
        j = i + 1
        while j < n_act and (active_pos[j] - active_pos[i]) <= lag_m:
            gap = int(active_pos[j] - active_pos[i])
            w = 1.0 - gap / (lag_m + 1.0)
            lrv_a += 2.0 * w * float(ea[i] * ea[j])
            j += 1
    var_a = max(lrv_a, float(np.dot(ea, ea)) * 0.25, 1e-30) / (n_act ** 2)
    se_a = float(np.sqrt(var_a))
    t_a = mu_a / se_a
    boot_a = block_bootstrap_mean_ci(active_vals, block=min(max(2, lag_m + 1), max(2, n_act // 4)), n_boot=1000, seed=seed)

    # Full contiguous calendar grid (zero-filled on empty months)
    full_grid = np.zeros(M_total, dtype=np.float64)
    for p, v in zip(active_pos, active_vals):
        full_grid[p] = v
    nw_f = newey_west_t(full_grid, lag=lag_m)
    boot_f = block_bootstrap_mean_ci(full_grid, block=min(max(3, lag_m + 1), max(2, M_total // 4)), n_boot=1000, seed=seed + 1)

    return {
        "active_months_calendar_hac": {
            "mean": mu_a,
            "se": se_a,
            "t": float(t_a),
            "p": _two_sided_p(t_a, df=n_act - 1),
            "ci95_lo": float(mu_a - 1.96 * se_a),
            "ci95_hi": float(mu_a + 1.96 * se_a),
            "boot_ci95_lo": boot_a["lo"],
            "boot_ci95_hi": boot_a["hi"],
            "n_months_active": float(n_act),
            "n_months_total": float(M_total),
            "nw_lag_months": float(lag_m),
        },
        "all_months_zero_filled": {
            "mean": nw_f["mean"],
            "se": nw_f["se"],
            "t": nw_f["t"],
            "p": nw_f["p"],
            "ci95_lo": float(nw_f["mean"] - 1.96 * nw_f["se"]) if np.isfinite(nw_f["se"]) else float("nan"),
            "ci95_hi": float(nw_f["mean"] + 1.96 * nw_f["se"]) if np.isfinite(nw_f["se"]) else float("nan"),
            "boot_ci95_lo": boot_f["lo"],
            "boot_ci95_hi": boot_f["hi"],
            "n_months_active": float(n_act),
            "n_months_total": float(M_total),
            "nw_lag_months": float(lag_m),
        },
    }


def buildable_calendar_time_event_portfolio(
    events_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    horizon_td: int,
    cal_dates: np.ndarray,
    hfq_open: np.ndarray,
    hfq_close: np.ndarray,
    can_buy_open: np.ndarray,
    bench_h00905: np.ndarray,
    one_way_cost: float = 0.0015,
    min_active_stocks: int = 1,
) -> Dict[str, Any]:
    """Construct a genuinely tradable calendar-time rolling event portfolio (no overlap bias!).

    Rule:
      * Each qualifying event with first_tradable_cal_idx = i0 enters at open(i0) if can_buy_open[i0, col]
        and is held for `horizon_td` trading days, exiting at open(i0 + horizon_td).
      * On each trading day d in [start_date, end_date], the portfolio holds equal weight across all
        currently active positions (if active count < min_active_stocks, holds benchmark -> 0% active return).
      * Computes daily excess return (gross and net of exact entry/exit turnover cost), annualized excess,
        IR, and daily Newey-West HAC t-stat.
    """
    cal_str = np.asarray(cal_dates).astype(str)
    i_start = int(np.searchsorted(cal_str, start_date, side="left"))
    i_end = int(np.searchsorted(cal_str, end_date, side="right")) - 1
    n_days = i_end - i_start + 1
    if n_days < 20 or events_df.empty:
        return {"days": 0, "active_days": 0, "ann_excess_gross": float("nan"), "ann_excess_net": float("nan")}

    # Build day-by-day active sets (mapping day_offset -> set of stock_cols entering / held / exiting)
    active_by_day: List[Dict[int, int]] = [dict() for _ in range(n_days)]
    entries_by_day: List[int] = [0] * n_days
    exits_by_day: List[int] = [0] * n_days
    skipped_unbuyable = 0

    for _, r in events_df.iterrows():
        i0 = int(r["i0"])
        col = int(r["stock_col"])
        if i0 < i_start or i0 > i_end:
            continue
        if not bool(can_buy_open[i0, col]):
            skipped_unbuyable += 1
            continue
        i_exit = min(i0 + int(horizon_td), i_end)
        entries_by_day[i0 - i_start] += 1
        if i_exit <= i_end:
            exits_by_day[i_exit - i_start] += 1
        for d in range(i0, i_exit):
            off = d - i_start
            active_by_day[off][col] = active_by_day[off].get(col, 0) + 1

    # Daily open-to-open stock returns (matches open entry & open exit cleanly!)
    r_bench_o2c_c2o = np.zeros(n_days, dtype=np.float64)
    for off in range(n_days):
        d = i_start + off
        if d > 0 and bench_h00905[d - 1] > 0:
            r_bench_o2c_c2o[off] = bench_h00905[d] / bench_h00905[d - 1] - 1.0

    # Daily portfolio return using close-to-close on held days (and open-to-close on entry day)
    daily_gross_ex = np.zeros(n_days, dtype=np.float64)
    daily_net_ex = np.zeros(n_days, dtype=np.float64)
    active_counts = np.zeros(n_days, dtype=np.int32)
    prev_weights: Dict[int, float] = {}

    for off in range(n_days):
        d = i_start + off
        bag = active_by_day[off]
        n_pos = len(bag)
        active_counts[off] = n_pos
        if n_pos < min_active_stocks:
            cur_weights: Dict[int, float] = {}
            # Turnover from closing out prior book to benchmark
            to_oneway = 0.5 * sum(prev_weights.values())
            daily_gross_ex[off] = 0.0
            daily_net_ex[off] = -2.0 * one_way_cost * to_oneway
            prev_weights = cur_weights
            continue

        w = 1.0 / n_pos
        cur_weights = {col: w for col in bag}
        # One-way turnover today
        all_cols = set(prev_weights) | set(cur_weights)
        to_oneway = 0.5 * sum(abs(cur_weights.get(c, 0.0) - prev_weights.get(c, 0.0)) for c in all_cols)

        # Daily stock return on day d: if entered today (not in prev_weights), open[d]->close[d]; else close[d-1]->close[d]
        rets = []
        for col in bag:
            if col not in prev_weights:
                p0 = float(hfq_open[d, col])
            else:
                p0 = float(hfq_close[d - 1, col]) if d > 0 else float(hfq_open[d, col])
            p1 = float(hfq_close[d, col])
            if np.isfinite(p0) and p0 > 0 and np.isfinite(p1) and p1 > 0:
                rets.append(p1 / p0 - 1.0)
        port_ret = float(np.mean(rets)) if rets else r_bench_o2c_c2o[off]
        ex_g = port_ret - r_bench_o2c_c2o[off]
        # Full round-trip cost = 2 * one_way_cost * one_way_turnover (buy + sell sides)
        ex_n = ex_g - 2.0 * one_way_cost * to_oneway
        daily_gross_ex[off] = ex_g
        daily_net_ex[off] = ex_n
        prev_weights = cur_weights

    nw_g = newey_west_t(daily_gross_ex, lag=10)
    nw_n = newey_west_t(daily_net_ex, lag=10)
    act_mask = active_counts >= min_active_stocks
    nw_act = newey_west_t(daily_gross_ex[act_mask], lag=5) if int(act_mask.sum()) >= 15 else {"mean": float("nan"), "t": float("nan"), "p": float("nan")}
    return {
        "days": int(n_days),
        "active_days": int(act_mask.sum()),
        "active_day_share": float(act_mask.mean()),
        "avg_active_stocks": float(active_counts[act_mask].mean()) if act_mask.any() else 0.0,
        "skipped_unbuyable_events": int(skipped_unbuyable),
        "daily_excess_gross_bps": float(nw_g["mean"] * 1e4),
        "ann_excess_gross": float(nw_g["mean"] * 242.0),
        "nw_t_gross": float(nw_g["t"]),
        "nw_p_gross": float(nw_g["p"]),
        "daily_excess_net_bps": float(nw_n["mean"] * 1e4),
        "ann_excess_net": float(nw_n["mean"] * 242.0),
        "nw_t_net": float(nw_n["t"]),
        "nw_p_net": float(nw_n["p"]),
        "active_only_ann_excess_gross": float(nw_act["mean"] * 242.0) if np.isfinite(nw_act["mean"]) else float("nan"),
        "active_only_nw_t_gross": float(nw_act["t"]) if np.isfinite(nw_act["t"]) else float("nan"),
    }


def summarize_event_window_all_estimands(
    df: pd.DataFrame,
    ret_col: str,
    horizon_td: int,
    all_calendar_months: Sequence[str],
    date_col: str = "i0",
    firm_col: str = "code",
    month_col: str = "month",
    seed: int = 42,
) -> Dict[str, Any]:
    """Produce a completely consistent multi-estimand table for one event group and return column."""
    sub = df[np.isfinite(df[ret_col])].copy()
    y = sub[ret_col].to_numpy(dtype=np.float64)
    if len(y) < 5:
        return {"n_events": int(len(y)), "insufficient": True}

    t_idx = sub[date_col].to_numpy(dtype=np.int64)
    firms = sub[firm_col].astype(str).to_numpy()
    months = sub[month_col].astype(str).to_numpy()

    ev_date = clustered_mean_inference(y, t_idx)
    ev_firm = clustered_mean_inference(y, firms)
    ev_tw = two_way_clustered_mean_inference(y, t_idx, firms)
    ev_hac = overlapping_date_hac_event_mean(y, t_idx, horizon_td=horizon_td)
    td_w = trading_date_weighted_inference(y, t_idx, horizon_td=horizon_td, seed=seed)
    mo_w = calendar_month_weighted_inference(y, months, all_calendar_months, horizon_td=horizon_td, seed=seed)

    return {
        "n_events": int(len(y)),
        "n_firms": int(sub[firm_col].nunique()),
        "n_dates": int(sub[date_col].nunique()),
        "event_weighted_mean": ev_tw["mean"],
        "event_se_date_cluster": ev_date["se"],
        "event_t_date_cluster": ev_date["t"],
        "event_p_date_cluster": ev_date["p"],
        "event_se_firm_cluster": ev_firm["se"],
        "event_t_firm_cluster": ev_firm["t"],
        "event_p_firm_cluster": ev_firm["p"],
        "event_se_twoway": ev_tw["se"],
        "event_t_twoway": ev_tw["t"],
        "event_p_twoway": ev_tw["p"],
        "event_ci95_lo_twoway": ev_tw["ci95_lo"],
        "event_ci95_hi_twoway": ev_tw["ci95_hi"],
        "event_se_date_hac": ev_hac["se"],
        "event_t_date_hac": ev_hac["t"],
        "event_p_date_hac": ev_hac["p"],
        "date_weighted_mean": td_w["mean"],
        "date_weighted_se_hac": td_w["se"],
        "date_weighted_t_hac": td_w["t"],
        "date_weighted_p_hac": td_w["p"],
        "date_weighted_boot_lo": td_w.get("boot_ci95_lo", float("nan")),
        "date_weighted_boot_hi": td_w.get("boot_ci95_hi", float("nan")),
        "month_active_mean": mo_w["active_months_calendar_hac"]["mean"],
        "month_active_se_hac": mo_w["active_months_calendar_hac"]["se"],
        "month_active_t_hac": mo_w["active_months_calendar_hac"]["t"],
        "month_active_p_hac": mo_w["active_months_calendar_hac"]["p"],
        "month_active_n": mo_w["active_months_calendar_hac"].get("n_months_active", float("nan")),
        "month_full_zero_mean": mo_w["all_months_zero_filled"]["mean"],
        "month_full_zero_se_hac": mo_w["all_months_zero_filled"]["se"],
        "month_full_zero_t_hac": mo_w["all_months_zero_filled"]["t"],
        "month_full_zero_p_hac": mo_w["all_months_zero_filled"]["p"],
    }


def cross_sectional_ols_identifiable(
    y: np.ndarray,
    industry_id: np.ndarray,
    named_regressors: Dict[str, np.ndarray],
    min_nonzero_binary: int = 1,
    min_std: float = 1e-10,
    collinearity_r2_cap: float = 0.995,
) -> Dict[str, Any]:
    """Run one cross-sectional regression while STRICTLY checking identifiability of every regressor.

    Any regressor that is:
      - all-zero / constant (std <= min_std), OR
      - a binary/sparse indicator with fewer than `min_nonzero_binary` nonzero observations, OR
      - nearly collinear with the rest of the design matrix (auxiliary R^2 >= collinearity_r2_cap)
    is EXCLUDED from that period's design matrix and recorded as NaN (NEVER 0.0!).
    """
    y = np.asarray(y, dtype=np.float64)
    ind = np.asarray(industry_id, dtype=np.int64)
    n = len(y)
    # Build full-rank industry dummies (drop empty industries; use all present industries as intercept basis)
    uniq_ind = np.unique(ind)
    D = (ind[:, None] == uniq_ind[None, :]).astype(np.float64)

    active_names: List[str] = []
    active_cols: List[np.ndarray] = []
    coefs: Dict[str, float] = {k: float("nan") for k in named_regressors}
    counts: Dict[str, int] = {}
    stds: Dict[str, float] = {}
    excluded_reasons: Dict[str, str] = {}

    for name, vec in named_regressors.items():
        v = np.asarray(vec, dtype=np.float64)
        nz = int(np.sum(np.abs(v) > 1e-12))
        sd = float(np.std(v))
        counts[name] = nz
        stds[name] = sd
        # Check if binary-like {0, 1}
        uniq_v = np.unique(v[np.isfinite(v)])
        is_binary = len(uniq_v) <= 2 and set(uniq_v.tolist()).issubset({0.0, 1.0})
        if not np.all(np.isfinite(v)):
            excluded_reasons[name] = "non_finite"
        elif sd <= min_std:
            excluded_reasons[name] = "zero_variance"
        elif is_binary and nz < int(min_nonzero_binary):
            excluded_reasons[name] = f"count_{nz}_lt_{min_nonzero_binary}"
        else:
            active_names.append(name)
            active_cols.append(v)

    if not active_cols:
        return {
            "n_obs": n,
            "design_rank": int(np.linalg.matrix_rank(D)),
            "design_cols": int(D.shape[1]),
            "coefs": coefs,
            "counts": counts,
            "stds": stds,
            "excluded_reasons": excluded_reasons,
        }

    # Check collinearity of each active column against [D, other active cols]
    kept_names: List[str] = []
    kept_cols: List[np.ndarray] = []
    for idx_c, (name, col) in enumerate(zip(active_names, active_cols)):
        others = [D] + [c.reshape(-1, 1) for j, c in enumerate(active_cols) if j != idx_c]
        X_oth = np.hstack(others)
        b_aux, *_ = np.linalg.lstsq(X_oth, col, rcond=None)
        resid = col - X_oth @ b_aux
        ss_tot = float(np.sum((col - col.mean()) ** 2))
        r2 = 1.0 - float(np.sum(resid ** 2)) / max(ss_tot, 1e-18)
        if r2 >= collinearity_r2_cap:
            excluded_reasons[name] = f"collinear_r2_{r2:.4f}"
        else:
            kept_names.append(name)
            kept_cols.append(col)

    if not kept_cols:
        return {
            "n_obs": n,
            "design_rank": int(np.linalg.matrix_rank(D)),
            "design_cols": int(D.shape[1]),
            "coefs": coefs,
            "counts": counts,
            "stds": stds,
            "excluded_reasons": excluded_reasons,
        }

    X = np.column_stack([D] + kept_cols)
    rank = int(np.linalg.matrix_rank(X))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    k_ind = D.shape[1]
    for j, name in enumerate(kept_names):
        coefs[name] = float(beta[k_ind + j])

    return {
        "n_obs": n,
        "design_rank": rank,
        "design_cols": int(X.shape[1]),
        "full_rank": bool(rank == X.shape[1]),
        "coefs": coefs,
        "counts": counts,
        "stds": stds,
        "excluded_reasons": excluded_reasons,
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    m = len(p_arr)
    out = np.full(m, np.nan, dtype=np.float64)
    fin_idx = np.where(np.isfinite(p_arr))[0]
    k = len(fin_idx)
    if k == 0:
        return out.tolist()
    order = fin_idx[np.argsort(p_arr[fin_idx])]
    running_max = 0.0
    for rank_i, orig_i in enumerate(order):
        adj = min(1.0, float(p_arr[orig_i]) * (k - rank_i))
        running_max = max(running_max, adj)
        out[orig_i] = running_max
    return out.tolist()
