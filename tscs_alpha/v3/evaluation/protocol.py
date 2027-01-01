"""TS-T07-B Standardized Evaluation Metrics, Paired Comparisons & Experiment Ledger.

Conventions (explicitly documented per TS-T07 B3):
  * Trading days per year: ANN = 242.0
  * Risk-free rate assumption: r_f = 0.0 (excess over CSI 500 Total Return H00905 cancels r_f in active return;
    CAPM Alpha = (mean(r_p) - beta * mean(r_b)) * 242 with r_f = 0; sensitivity at r_f = 2% noted in docs).
  * Geometric annualized excess: (NAV_p(T)/NAV_p(0)) / (NAV_b(T)/NAV_b(0)) ** (242 / T) - 1
  * Arithmetic annualized active return: mean(r_p - r_b) * 242
  * Tracking Error (TE): std(r_p - r_b, ddof=1) * sqrt(242)
  * Information Ratio (IR): Arithmetic annualized active return / TE
  * Ex-post Beta: cov(r_p, r_b, ddof=1) / var(r_b, ddof=1)
  * Downside active risk: sqrt(mean(min(r_p - r_b, 0)^2)) * sqrt(242)
  * Daily 5% active CVaR (Expected Shortfall): mean of worst 5% daily active returns
  * Paired strategy comparison: same-date active return difference delta_t = r_{A,t} - r_{B,t},
    evaluated with Newey-West HAC (lag=10) AND circular moving-block bootstrap (block=20) for BOTH
    annualized active return diff and IR diff!
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from .metrics import ANN, block_bootstrap_mean_ci, newey_west_t, perf_slice


def full_portfolio_metrics(
    dates: Sequence[str],
    strat_nav: np.ndarray,
    bench_nav: np.ndarray,
    start: str,
    end: str,
    rebal_dates: Optional[Sequence[str]] = None,
    rebal_turnovers: Optional[Sequence[float]] = None,
    gross_nav: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Comprehensive portfolio-layer metrics on [start, end] per TS-T07 B3."""
    base = perf_slice(dates, strat_nav, bench_nav, start, end)
    d = np.asarray(dates).astype(str)
    s = np.asarray(strat_nav, dtype=np.float64)
    b = np.asarray(bench_nav, dtype=np.float64)
    idx = np.where((d >= start) & (d <= end))[0]
    if len(idx) < 5:
        return base
    i0 = idx[0]
    s0 = s[i0 - 1] if i0 > 0 else 1.0
    b0 = b[i0 - 1] if i0 > 0 else 1.0
    s_seg = np.concatenate([[s0], s[idx]])
    b_seg = np.concatenate([[b0], b[idx]])
    r_s = s_seg[1:] / s_seg[:-1] - 1.0
    r_b = b_seg[1:] / b_seg[:-1] - 1.0
    r_x = r_s - r_b
    T = len(r_x)

    # Downside risk & extreme active losses
    neg_x = np.minimum(r_x, 0.0)
    downside_te = float(np.sqrt(np.mean(neg_x ** 2)) * np.sqrt(ANN))
    sortino_active = float(base["Ann_Arith_Excess"] / max(downside_te, 1e-12))
    q05 = float(np.quantile(r_x, 0.05))
    cvar_05 = float(np.mean(r_x[r_x <= q05])) if np.any(r_x <= q05) else q05
    q01 = float(np.quantile(r_x, 0.01))
    worst_day_ex = float(np.min(r_x))

    # Monthly excess return stats (worst month & monthly win rate)
    months = pd.Series(d[idx]).str[:7].to_numpy()
    df_m = pd.DataFrame({"m": months, "rs": r_s, "rb": r_b})
    m_ret = df_m.groupby("m").apply(
        lambda g: (np.prod(1.0 + g["rs"]) / np.prod(1.0 + g["rb"])) - 1.0,
        include_groups=False,
    )
    worst_month_ex = float(m_ret.min()) if len(m_ret) else float("nan")
    monthly_win_rate = float((m_ret > 0.0).mean()) if len(m_ret) else float("nan")

    out = dict(base)
    out.update({
        "Ann_Return_Geo": float((s_seg[-1] / s0) ** (ANN / T) - 1.0),
        "Bench_Ann_Return_Geo": float((b_seg[-1] / b0) ** (ANN / T) - 1.0),
        "Ann_Vol": float(np.std(r_s, ddof=1) * np.sqrt(ANN)),
        "Sharpe_rf0": float(((s_seg[-1] / s0) ** (ANN / T) - 1.0) / max(np.std(r_s, ddof=1) * np.sqrt(ANN), 1e-12)),
        "Downside_Active_Vol": downside_te,
        "Active_Sortino": sortino_active,
        "Active_Daily_VaR_5pct": q05,
        "Active_Daily_CVaR_5pct": cvar_05,
        "Active_Daily_VaR_1pct": q01,
        "Worst_Day_Active": worst_day_ex,
        "Worst_Month_Excess": worst_month_ex,
        "Monthly_Excess_WinRate": monthly_win_rate,
    })

    if rebal_dates is not None and rebal_turnovers is not None:
        rd = np.asarray(rebal_dates).astype(str)
        rt = np.asarray(rebal_turnovers, dtype=np.float64)
        rm = (rd >= start) & (rd <= end)
        out["Ann_OneWay_Turnover"] = float(rt[rm].sum() / (T / ANN)) if np.any(rm) else 0.0
    if gross_nav is not None:
        gm = perf_slice(dates, gross_nav, bench_nav, start, end)
        out["Gross_Ann_Excess_Geo"] = gm.get("Ann_Excess_Geo", float("nan"))
        out["Cost_Erosion_Ann_Geo"] = float(out["Gross_Ann_Excess_Geo"] - out["Ann_Excess_Geo"])
    return out


def paired_strategy_comparison(
    dates: Sequence[str],
    nav_cand: np.ndarray,
    nav_base: np.ndarray,
    bench_nav: np.ndarray,
    start: str,
    end: str,
    block: int = 20,
    n_boot: int = 1500,
    seed: int = 42,
) -> Dict[str, float]:
    """Same-date paired comparison of candidate strategy vs baseline on [start, end].

    Computes:
      * Paired daily return difference d_t = r_{cand,t} - r_{base,t}
      * Annualized arithmetic difference, Newey-West HAC SE/t/p, 95% CI
      * Circular moving-block bootstrap 95% CI for annualized return diff AND IR diff!
    """
    d = np.asarray(dates).astype(str)
    sc = np.asarray(nav_cand, dtype=np.float64)
    sb = np.asarray(nav_base, dtype=np.float64)
    bn = np.asarray(bench_nav, dtype=np.float64)
    idx = np.where((d >= start) & (d <= end))[0]
    if len(idx) < 15:
        return {"days": float(len(idx))}

    i0 = idx[0]
    sc0 = sc[i0 - 1] if i0 > 0 else 1.0
    sb0 = sb[i0 - 1] if i0 > 0 else 1.0
    bn0 = bn[i0 - 1] if i0 > 0 else 1.0

    r_c = np.concatenate([[sc0], sc[idx]])
    r_c = r_c[1:] / r_c[:-1] - 1.0
    r_b = np.concatenate([[sb0], sb[idx]])
    r_b = r_b[1:] / r_b[:-1] - 1.0
    r_m = np.concatenate([[bn0], bn[idx]])
    r_m = r_m[1:] / r_m[:-1] - 1.0

    ex_c = r_c - r_m
    ex_b = r_b - r_m
    diff = r_c - r_b
    T = len(diff)

    nw = newey_west_t(diff, lag=10)
    ann_diff = float(nw["mean"] * ANN)
    ann_se = float(nw["se"] * ANN)

    # Geometric excess diff
    geo_c = float(((sc[idx[-1]] / sc0) / (bn[idx[-1]] / bn0)) ** (ANN / T) - 1.0)
    geo_b = float(((sb[idx[-1]] / sb0) / (bn[idx[-1]] / bn0)) ** (ANN / T) - 1.0)

    ir_c = float((ex_c.mean() * ANN) / (ex_c.std(ddof=1) * np.sqrt(ANN) + 1e-12))
    ir_b = float((ex_b.mean() * ANN) / (ex_b.std(ddof=1) * np.sqrt(ANN) + 1e-12))
    ir_diff = ir_c - ir_b

    # Paired circular block bootstrap preserving contemporaneous cross-correlation!
    rng = np.random.default_rng(seed)
    blk = max(2, min(block, T // 4))
    n_blk = int(np.ceil(T / blk))
    ec_ext = np.concatenate([ex_c, ex_c[:blk]])
    eb_ext = np.concatenate([ex_b, ex_b[:blk]])
    boot_ret_diff = np.empty(n_boot, dtype=np.float64)
    boot_ir_diff = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        starts = rng.integers(0, T, size=n_blk)
        take = np.concatenate([np.arange(s, s + blk) for s in starts])[:T]
        xc = ec_ext[take]
        xb = eb_ext[take]
        boot_ret_diff[bi] = (xc.mean() - xb.mean()) * ANN
        ic_i = (xc.mean() * ANN) / (xc.std(ddof=1) * np.sqrt(ANN) + 1e-12)
        ib_i = (xb.mean() * ANN) / (xb.std(ddof=1) * np.sqrt(ANN) + 1e-12)
        boot_ir_diff[bi] = ic_i - ib_i

    ret_lo, ret_hi = np.quantile(boot_ret_diff, [0.025, 0.975])
    ir_lo, ir_hi = np.quantile(boot_ir_diff, [0.025, 0.975])
    ir_p = float(min(1.0, 2.0 * min(np.mean(boot_ir_diff <= 0.0), np.mean(boot_ir_diff >= 0.0))))

    return {
        "days": float(T),
        "geo_excess_cand": geo_c,
        "geo_excess_base": geo_b,
        "geo_excess_diff": geo_c - geo_b,
        "arith_diff_ann": ann_diff,
        "arith_diff_nw_se_ann": ann_se,
        "arith_diff_nw_t": float(nw["t"]),
        "arith_diff_nw_p": float(nw["p"]),
        "arith_diff_ci95_lo": float(ann_diff - 1.96 * ann_se),
        "arith_diff_ci95_hi": float(ann_diff + 1.96 * ann_se),
        "arith_diff_boot_lo": float(ret_lo),
        "arith_diff_boot_hi": float(ret_hi),
        "ir_cand": ir_c,
        "ir_base": ir_b,
        "ir_diff": ir_diff,
        "ir_diff_boot_lo": float(ir_lo),
        "ir_diff_boot_hi": float(ir_hi),
        "ir_diff_boot_p": ir_p,
    }


LEDGER_COLUMNS = [
    "timestamp",
    "research_id",
    "experiment_id",
    "family",
    "status",
    "sample_split",
    "primary_metric_name",
    "primary_metric_value",
    "delta_vs_baseline",
    "stat_test_value",
    "p_value",
    "turnover_ann",
    "beta",
    "notes",
]


def append_experiment_ledger(ledger_path: Path, rows: List[Dict[str, Any]]) -> None:
    """Append experiment records (both successes and failures) without silently deleting prior entries."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    norm_rows = []
    for r in rows:
        rec = {c: r.get(c, "") for c in LEDGER_COLUMNS}
        if not rec["timestamp"]:
            rec["timestamp"] = ts
        norm_rows.append(rec)
    df_new = pd.DataFrame(norm_rows, columns=LEDGER_COLUMNS)
    if ledger_path.exists():
        df_old = pd.read_csv(ledger_path)
        df_out = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_out = df_new
    df_out.to_csv(ledger_path, index=False)
