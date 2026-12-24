"""Independent performance / IC / execution utilities for the TS-T06 audit.

Written from the definitions in docs/FINAL_PROJECT_REPORT.md, NOT by copying
tscs_alpha/v2/backtest.py, so that agreement between the two is evidence.

Conventions (same as the V2 report, stated explicitly):
  * daily simple returns; 242 trading days per year
  * geometric annual excess = (NAV_s / NAV_b) ** (242 / T) - 1
  * arithmetic annual excess = mean(r_s - r_b) * 242
  * TE = std(r_s - r_b, ddof=1) * sqrt(242); IR = arithmetic excess / TE
  * beta = cov(r_s, r_b) / var(r_b); CAPM alpha = (mean(r_s) - beta * mean(r_b)) * 242
"""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import norm, rankdata

ANN = 242.0


def _max_dd(curve: np.ndarray) -> float:
    run_max = np.maximum.accumulate(curve)
    return float(np.min(curve / run_max - 1.0))


def perf_slice(
    dates: Sequence[str],
    strat_nav: np.ndarray,
    bench_nav: np.ndarray,
    start: str,
    end: str,
) -> Dict[str, float]:
    """Metrics on [start, end] using the NAV value of the day before start as base."""
    d = np.asarray(dates).astype(str)
    s = np.asarray(strat_nav, dtype=np.float64)
    b = np.asarray(bench_nav, dtype=np.float64)
    idx = np.where((d >= start) & (d <= end))[0]
    if len(idx) < 3:
        return {"Days": float(len(idx))}
    i0 = idx[0]
    s0 = s[i0 - 1] if i0 > 0 else 1.0
    b0 = b[i0 - 1] if i0 > 0 else 1.0
    s_seg = np.concatenate([[s0], s[idx]])
    b_seg = np.concatenate([[b0], b[idx]])
    r_s = s_seg[1:] / s_seg[:-1] - 1.0
    r_b = b_seg[1:] / b_seg[:-1] - 1.0
    r_x = r_s - r_b
    T = len(r_s)
    rel = (s_seg / s0) / (b_seg / b0)
    var_b = float(np.var(r_b, ddof=1))
    beta = float(np.cov(r_s, r_b, ddof=1)[0, 1] / var_b) if var_b > 0 else float("nan")
    te = float(np.std(r_x, ddof=1) * np.sqrt(ANN))
    arith = float(np.mean(r_x) * ANN)
    alpha = float((np.mean(r_s) - beta * np.mean(r_b)) * ANN)
    resid = r_s - beta * r_b
    resid_te = float(np.std(resid - resid.mean(), ddof=1) * np.sqrt(ANN))
    nw = newey_west_t(r_x, lag=10)
    return {
        "Days": float(T),
        "Total_Ret": float(s_seg[-1] / s0 - 1.0),
        "Bench_Total_Ret": float(b_seg[-1] / b0 - 1.0),
        "Total_Excess_Geo": float(rel[-1] - 1.0),
        "Ann_Excess_Geo": float(rel[-1] ** (ANN / T) - 1.0),
        "Ann_Arith_Excess": arith,
        "TE": te,
        "IR": arith / te if te > 0 else float("nan"),
        "Beta": beta,
        "CAPM_Alpha_Ann": alpha,
        "Alpha_IR": alpha / resid_te if resid_te > 0 else float("nan"),
        "Beta_Contribution_Ann": float((beta - 1.0) * np.mean(r_b) * ANN),
        "Rel_MaxDD": _max_dd(rel),
        "HAC_t_excess": nw["t"],
        "HAC_p_excess": nw["p"],
    }


def newey_west_t(x: np.ndarray, lag: int = 10) -> Dict[str, float]:
    """Newey-West (Bartlett kernel) t-stat of the mean of x, two-sided normal p-value."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < lag + 3:
        return {"mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan")}
    mu = float(x.mean())
    e = x - mu
    lrv = float(e @ e) / n
    for L in range(1, lag + 1):
        w = 1.0 - L / (lag + 1.0)
        lrv += 2.0 * w * float(e[L:] @ e[:-L]) / n
    se = np.sqrt(max(lrv, 1e-30) / n)
    t = mu / se
    return {"mean": mu, "se": float(se), "t": float(t), "p": float(2.0 * (1.0 - norm.cdf(abs(t))))}


def block_bootstrap_mean_ci(
    x: np.ndarray, block: int = 20, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> Dict[str, float]:
    """Moving-block bootstrap CI of the mean (circular blocks)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    xx = np.concatenate([x, x[:block]])
    means = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        sample = np.concatenate([xx[s : s + block] for s in starts])[:n]
        means[b] = sample.mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(x.mean()), "lo": float(lo), "hi": float(hi), "p_le0": float(np.mean(means <= 0.0))}


def rank_ic(score: np.ndarray, target: np.ndarray) -> float:
    """Spearman correlation computed as Pearson of average ranks (own implementation)."""
    m = np.isfinite(score) & np.isfinite(target)
    if m.sum() < 20:
        return float("nan")
    a = rankdata(score[m])
    b = rankdata(target[m])
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 0 else float("nan")


def simple_execution_engine(
    day_idx: np.ndarray,
    targets: Mapping[int, Mapping[int, float]],
    open_px: np.ndarray,
    close_px: np.ndarray,
    can_buy: np.ndarray,
    can_sell: np.ndarray,
    buy_fee: float,
    sell_fee_fn: Callable[[int], float],
) -> Dict[str, np.ndarray]:
    """Unit-based long-only engine, written independently of V2's value-based engine.

    targets: {calendar_index_of_execution_open: {stock_col: weight}}.
    Rules: trade at open; locked (cannot sell) names keep their units; sells first,
    then buys scaled to available cash; unbuyable buys stay as cash.
    Returns daily close NAV and one-way turnover per rebalance.
    """
    units: Dict[int, float] = {}
    cash = 1.0
    nav = np.empty(len(day_idx))
    turns = []

    def px_open(d: int, s: int) -> float:
        p = open_px[d, s]
        if np.isfinite(p) and p > 0:
            return float(p)
        return float(close_px[d - 1, s])

    for i, d in enumerate(day_idx):
        d = int(d)
        if d in targets:
            tgt = targets[d]
            prices = {s: px_open(d, s) for s in set(units) | set(tgt)}
            val = {s: u * prices[s] for s, u in units.items()}
            nav_open = cash + sum(val.values())
            locked = {s for s in units if not bool(can_sell[d, s])}
            locked_val = sum(val[s] for s in locked)
            free_t = {s: w for s, w in tgt.items() if s not in locked and w > 0}
            wsum = sum(free_t.values())
            budget = max(nav_open - locked_val, 0.0) * min(1.0, sum(tgt.values()))
            desired = {s: budget * w / wsum for s, w in free_t.items()} if wsum > 0 else {}
            sell_amt = 0.0
            buys: Dict[int, float] = {}
            for s in set(units) | set(desired):
                if s in locked:
                    continue
                cur = val.get(s, 0.0)
                want = desired.get(s, 0.0)
                if want < cur:
                    sell_amt += cur - want
                    units[s] = want / prices[s]
                elif want > cur and bool(can_buy[d, s]):
                    buys[s] = want - cur
            cash += sell_amt * (1.0 - sell_fee_fn(d))
            tot_buy = sum(buys.values())
            scale = min(1.0, cash / (tot_buy * (1.0 + buy_fee))) if tot_buy > 0 else 0.0
            bought = 0.0
            for s, amt in buys.items():
                a = amt * scale
                units[s] = units.get(s, 0.0) + a / prices[s]
                bought += a
            cash -= bought * (1.0 + buy_fee)
            units = {s: u for s, u in units.items() if u * prices[s] > 1e-12}
            turns.append(0.5 * (sell_amt + bought) / nav_open)
        nav[i] = cash + sum(u * float(close_px[d, s]) for s, u in units.items() if np.isfinite(close_px[d, s]))
    return {"nav": nav, "turnover": np.asarray(turns)}
