"""TS-T07-D: Beta Forensics (2025 & 2026), Ex-Ante Beta Control, 10-Style Exposure Attribution,
CSI 500 Benchmark Proxy Comparison, and Portfolio Risk & Liquidity/Impact Stress Suite.

Outputs -> outputs/v3_research/t07/risk/
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v2 import V2ResearchConfig, get_oos_rebalance_indices_v2, load_v2_panel, run_v2_backtest
from tscs_alpha.v2.portfolio import compute_base_weights, make_qp_weight_fn, make_soft_tilt_v2_weight_fn
from tscs_alpha.v3.evaluation.independent_engine import capture_pretrade_targets_from_v2
from tscs_alpha.v3.evaluation.metrics import perf_slice, rank_ic
from tscs_alpha.v3.evaluation.protocol import (
    append_experiment_ledger,
    full_portfolio_metrics,
    paired_strategy_comparison,
)
from tscs_alpha.v3.paths import (
    panel_13y_path,
    panel_2026_path,
    scores_a1_13y_path,
    scores_a1_2026_path,
    t07_out_dir,
)
from tscs_alpha.v3.portfolio.constraints import (
    compute_base_weights_v3,
    estimate_pit_stock_betas_v3,
)
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn


def _rebal_beta_series(panel, bt, cfg, beta_methods=("vasicek_120d", "vasicek_60d", "vasicek_240d", "ewma_shrunk")) -> pd.DataFrame:
    """Compute ex-ante portfolio Beta, ex-ante proxy Beta, and realized forward 20d/60d ex-post Beta per rebalance."""
    rebal = get_oos_rebalance_indices_v2(panel, cfg)
    cal = np.asarray(panel.cal_dates).astype(str)
    bench = panel.bench_h00905.astype(np.float64)
    nav_map = {str(d): i for i, d in enumerate(bt.dates)}
    rows = []
    for i_r, (k, wp_dict) in enumerate(zip(rebal, bt.rebal_weights)):
        k = int(k)
        d = int(panel.exec_cal_idx[k])
        date_str = str(cal[d])
        vm = panel.valid_mask[k]
        slots = np.where(vm)[0]
        sids = panel.member_idx[k, slots]
        wb = compute_base_weights(panel, k, vm, method="raw_float_mv_cap2", float_mv_cap=0.02)[slots]
        wp = np.array([wp_dict.get(int(s), 0.0) for s in sids], dtype=np.float64)
        ws = float(wp.sum())
        if ws <= 1e-12:
            continue
        wp = wp / ws
        rec: Dict[str, Any] = {"k": k, "date": date_str, "year": date_str[:4]}
        for bm in beta_methods:
            b = estimate_pit_stock_betas_v3(panel, k, slots, method=bm)
            rec[f"exante_port_{bm}"] = float(wp @ b)
            rec[f"exante_proxy_{bm}"] = float(wb @ b)
            rec[f"exante_active_{bm}"] = float((wp - wb) @ b)

        # Forward realized 60-trading-day ex-post Beta of strategy NAV vs official H00905 (strictly事后归因!)
        if date_str in nav_map:
            idx_n = nav_map[date_str]
            j_end = min(len(bt.nav) - 1, idx_n + 60)
            if j_end - idx_n >= 20:
                rs = bt.nav[idx_n + 1 : j_end + 1] / bt.nav[idx_n:j_end] - 1.0
                rb = bt.bench_nav[idx_n + 1 : j_end + 1] / bt.bench_nav[idx_n:j_end] - 1.0
                vb = float(np.var(rb, ddof=1))
                rec["expost_fwd60_beta"] = float(np.cov(rs, rb, ddof=1)[0, 1] / vb) if vb > 1e-12 else np.nan
            else:
                rec["expost_fwd60_beta"] = np.nan
            # Realized 20d forward stock-level beta weighted by wp vs wb
            j20 = min(panel.hfq_close.shape[0] - 1, d + 20)
            if j20 - d >= 10:
                px = panel.hfq_close[d : j20 + 1][:, sids].astype(np.float64)
                rb20 = bench[d + 1 : j20 + 1] / bench[d:j20] - 1.0
                rs_mat = np.where((px[:-1] > 0) & (px[1:] > 0), px[1:] / np.where(px[:-1] > 0, px[:-1], 1.0) - 1.0, 0.0)
                rp20 = rs_mat @ wp
                rprx20 = rs_mat @ wb
                vb20 = float(np.var(rb20, ddof=1))
                rec["expost_fwd20_port_beta"] = float(np.cov(rp20, rb20, ddof=1)[0, 1] / vb20) if vb20 > 1e-12 else np.nan
                rec["expost_fwd20_proxy_beta"] = float(np.cov(rprx20, rb20, ddof=1)[0, 1] / vb20) if vb20 > 1e-12 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def run_d1_beta_forensics(panel, panel26, scores, scores26, cfg, cfg26, out_dir: Path) -> None:
    """D1: Dissect exact Beta waterfall in 2013-2025 & 2026: Proxy -> Raw Tilt -> Tail Drop -> Orth35 -> Exec Locks."""
    print("[1/5] D1: Beta forensics waterfall (2013-2026, esp. 2025=0.779 & 2026=0.624)...", flush=True)
    stages = [
        ("S0_Proxy_FloatMV_Cap2", lambda s, c: make_t07_portfolio_weight_fn(s, c, gamma=0.0, tail_drop_pct=None, beta_orth_strength=0.0, vol_orth_strength=0.0, ind_dev_cap=None)),
        ("S1_Add_LinearTilt_NoOrth", lambda s, c: make_t07_portfolio_weight_fn(s, c, tilt_mode="linear", gamma=1.0, cap_mult=2.5, tail_drop_pct=None, beta_orth_strength=0.0, vol_orth_strength=0.0)),
        ("S2_Add_ExpTilt_Drop50_NoOrth", lambda s, c: make_t07_portfolio_weight_fn(s, c, tilt_mode="exp", gamma=1.5, cap_mult=6.0, tail_drop_pct=0.50, beta_orth_strength=0.0, vol_orth_strength=0.0)),
        ("S3_Add_Orth35_V2Clean", lambda s, c: make_t07_portfolio_weight_fn(s, c, tilt_mode="exp", gamma=1.5, cap_mult=6.0, tail_drop_pct=0.50, beta_orth_strength=0.35, vol_orth_strength=0.35)),
        ("S4_Orth100_FullBetaVolNeutral", lambda s, c: make_t07_portfolio_weight_fn(s, c, tilt_mode="exp", gamma=1.5, cap_mult=6.0, tail_drop_pct=0.50, beta_orth_strength=1.0, vol_orth_strength=1.0)),
    ]
    wf_rows = []
    for name, builder in stages:
        bt13 = run_v2_backtest(name, panel, builder(scores, cfg), cfg)
        bt26 = run_v2_backtest(f"{name}_26", panel26, builder(scores26, cfg26), cfg26)
        d13 = np.asarray(bt13.dates).astype(str)
        d26 = np.asarray(bt26.dates).astype(str)
        m_dev = perf_slice(d13, bt13.nav, bt13.bench_nav, "2013-01-01", "2021-12-31")
        m_24 = perf_slice(d13, bt13.nav, bt13.bench_nav, "2024-01-01", "2024-12-31")
        m_25 = perf_slice(d13, bt13.nav, bt13.bench_nav, "2025-01-01", "2025-12-31")
        m_26 = perf_slice(d26, bt26.nav, bt26.bench_nav, "2026-01-01", "2026-11-23")
        wf_rows.append({
            "Stage": name,
            "DEV_Beta": m_dev["Beta"], "DEV_Alpha": m_dev["CAPM_Alpha_Ann"], "DEV_Excess": m_dev["Ann_Excess_Geo"],
            "Y2024_Beta": m_24["Beta"], "Y2024_Excess": m_24["Ann_Excess_Geo"],
            "Y2025_Beta": m_25["Beta"], "Y2025_Alpha": m_25["CAPM_Alpha_Ann"], "Y2025_BetaContrib": m_25["Beta_Contribution_Ann"], "Y2025_Excess": m_25["Ann_Excess_Geo"],
            "Y2026_Beta": m_26["Beta"], "Y2026_Alpha": m_26["CAPM_Alpha_Ann"], "Y2026_BetaContrib": m_26["Beta_Contribution_Ann"], "Y2026_CumExcess": m_26["Total_Excess_Geo"],
        })
        if name == "S3_Add_Orth35_V2Clean":
            b13_df = _rebal_beta_series(panel, bt13, cfg)
            b26_df = _rebal_beta_series(panel26, bt26, cfg26)
            b_all = pd.concat([b13_df, b26_df], ignore_index=True)
            b_all.to_csv(out_dir / "d1_exante_vs_expost_beta_timeseries.csv", index=False)
            # Beta forecast error per estimator
            err_rows = []
            for bm in ("vasicek_120d", "vasicek_60d", "vasicek_240d", "ewma_shrunk"):
                col = f"exante_port_{bm}"
                sub = b_all.dropna(subset=[col, "expost_fwd60_beta"])
                for ptag, mask in [("DEV_2013_2021", sub.year <= "2021"),
                                   ("REUSED_2022_2025", (sub.year >= "2022") & (sub.year <= "2025")),
                                   ("Y2025_2026", sub.year >= "2025")]:
                    s2 = sub[mask]
                    e = s2[col] - s2["expost_fwd60_beta"]
                    err_rows.append({
                        "Estimator": bm, "Period": ptag, "N": int(len(s2)),
                        "Mean_ExAnte_Beta": float(s2[col].mean()),
                        "Mean_ExPost_Fwd60_Beta": float(s2["expost_fwd60_beta"].mean()),
                        "Bias_ExAnte_Minus_ExPost": float(e.mean()),
                        "RMSE": float(np.sqrt(np.mean(e ** 2))),
                        "MAE": float(np.mean(np.abs(e))),
                    })
            pd.DataFrame(err_rows).to_csv(out_dir / "d1_beta_forecast_error_by_estimator.csv", index=False)
            print("  Beta forecast error (2025-2026):")
            print(pd.DataFrame(err_rows).query("Period == 'Y2025_2026'").round(4).to_string(index=False))

    wf_df = pd.DataFrame(wf_rows)
    wf_df.to_csv(out_dir / "d1_beta_waterfall_2013_2026.csv", index=False)
    print("\nBeta Waterfall:")
    print(wf_df[["Stage", "DEV_Beta", "Y2025_Beta", "Y2025_Alpha", "Y2026_Beta", "Y2026_Alpha"]].round(4).to_string(index=False))


def run_d2_beta_control(panel, panel26, scores, scores26, cfg, cfg26, out_dir: Path) -> Dict[str, Any]:
    """D2: Evaluate pre-registered causal Beta estimation & control schemes."""
    print("\n[2/5] D2: Evaluating causal Beta estimation & portfolio Beta control...", flush=True)
    # Use B0_Clean as clean baseline
    bt_clean = run_v2_backtest("B0_Clean", panel, make_t07_portfolio_weight_fn(scores, cfg), cfg)
    d13 = np.asarray(bt_clean.dates).astype(str)

    beta_cands = [
        ("B0_Clean_Ref", lambda s, c: make_t07_portfolio_weight_fn(s, c)),
        ("D2_Est_EWMA_hl40_Orth35", lambda s, c: make_t07_portfolio_weight_fn(s, c, beta_method="ewma_shrunk")),
        ("D2_Est_60d_Orth35", lambda s, c: make_t07_portfolio_weight_fn(s, c, beta_method="vasicek_60d")),
        ("D2_Orth75_BetaVol", lambda s, c: make_t07_portfolio_weight_fn(s, c, beta_orth_strength=0.75, vol_orth_strength=0.75)),
        ("D2_Orth100_BetaOnly", lambda s, c: make_t07_portfolio_weight_fn(s, c, beta_orth_strength=1.0, vol_orth_strength=0.35)),
        ("D2_Band_095_105_Soft_120d", lambda s, c: make_t07_portfolio_weight_fn(s, c, beta_bounds=(0.95, 1.05), beta_ctrl_mode="soft_blend", beta_soft_penalty=0.6)),
        ("D2_Band_095_105_Hard_120d", lambda s, c: make_t07_portfolio_weight_fn(s, c, beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp")),
        ("D2_Band_095_105_Hard_EWMA", lambda s, c: make_t07_portfolio_weight_fn(s, c, beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp")),
        ("D2_Band_097_103_Hard_EWMA", lambda s, c: make_t07_portfolio_weight_fn(s, c, beta_method="ewma_shrunk", beta_bounds=(0.97, 1.03), beta_ctrl_mode="hard_qp")),
        ("D2_BarraQP_Beta095_105", lambda s, c: make_qp_weight_fn(
            s, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry", orth_strength=0.35,
            cov_mode="structured_barra", lam=3.0, kappa=0.04, ind_dev_cap=0.015, beta_bounds=(0.95, 1.05),
            max_stock_weight=0.030, active_stock_cap=0.020,
        )),
        ("D3_LowTurnOrth35", lambda s, c: make_t07_portfolio_weight_fn(s, c, turn_orth_strength=0.35)),
        ("D3_LowTurnOrth70", lambda s, c: make_t07_portfolio_weight_fn(s, c, turn_orth_strength=0.70)),
    ]

    rows, ledger = [], []
    nav_out = pd.DataFrame({"date": d13, "bench": bt_clean.bench_nav})
    for vid, builder in beta_cands:
        bt = bt_clean if vid == "B0_Clean_Ref" else run_v2_backtest(vid, panel, builder(scores, cfg), cfg)
        bt26 = run_v2_backtest(f"{vid}_26", panel26, builder(scores26, cfg26), cfg26)
        d26 = np.asarray(bt26.dates).astype(str)
        md = full_portfolio_metrics(d13, bt.nav, bt.bench_nav, "2013-01-01", "2021-12-31", bt.rebal_dates, bt.rebal_turnovers)
        mc = full_portfolio_metrics(d13, bt.nav, bt.bench_nav, "2022-01-01", "2025-12-31", bt.rebal_dates, bt.rebal_turnovers)
        m25 = full_portfolio_metrics(d13, bt.nav, bt.bench_nav, "2025-01-01", "2025-12-31", bt.rebal_dates, bt.rebal_turnovers)
        m26 = full_portfolio_metrics(d26, bt26.nav, bt26.bench_nav, "2026-01-01", "2026-11-23", bt26.rebal_dates, bt26.rebal_turnovers)
        pd_cmp = paired_strategy_comparison(d13, bt.nav, bt_clean.nav, bt_clean.bench_nav, "2013-01-01", "2021-12-31", n_boot=800)
        # Yearly Beta RMSE vs 1.0 on DEV (2013-2021) and REUSED (2022-2025)
        y_dev_b = [perf_slice(d13, bt.nav, bt.bench_nav, f"{y}-01-01", f"{y}-12-31")["Beta"] for y in range(2013, 2022)]
        y_cnf_b = [perf_slice(d13, bt.nav, bt.bench_nav, f"{y}-01-01", f"{y}-12-31")["Beta"] for y in range(2022, 2026)]
        dev_b_rmse = float(np.sqrt(np.mean([(b - 1.0) ** 2 for b in y_dev_b])))
        cnf_b_rmse = float(np.sqrt(np.mean([(b - 1.0) ** 2 for b in y_cnf_b])))

        nav_out[vid] = bt.nav
        rows.append({
            "Variant": vid,
            "DEV_Excess": md["Ann_Excess_Geo"], "DEV_IR": md["IR"], "DEV_Alpha": md["CAPM_Alpha_Ann"],
            "DEV_Alpha_IR": md["Alpha_IR"], "DEV_Beta": md["Beta"], "DEV_Yearly_Beta_RMSE": dev_b_rmse,
            "DEV_RelDD": md["Rel_MaxDD"], "DEV_Turnover": md["Ann_OneWay_Turnover"],
            "DEV_Pair_IR_Diff": pd_cmp["ir_diff"], "DEV_Pair_NW_t": pd_cmp["arith_diff_nw_t"],
            "REUSED_Excess": mc["Ann_Excess_Geo"], "REUSED_IR": mc["IR"], "REUSED_Alpha": mc["CAPM_Alpha_Ann"],
            "REUSED_Beta": mc["Beta"], "REUSED_Yearly_Beta_RMSE": cnf_b_rmse, "REUSED_RelDD": mc["Rel_MaxDD"],
            "REUSED_Turnover": mc["Ann_OneWay_Turnover"],
            "Y2025_Beta": m25["Beta"], "Y2025_Excess": m25["Ann_Excess_Geo"], "Y2025_Alpha": m25["CAPM_Alpha_Ann"],
            "H26_Beta": m26["Beta"], "H26_CumExcess": m26["Total_Excess_Geo"], "H26_Alpha": m26["CAPM_Alpha_Ann"],
        })
        ledger.append({
            "research_id": "T07-R2-RISK-BENCHMARK",
            "experiment_id": vid,
            "family": "D2_Beta_Style_Control",
            "status": "COMPLETED",
            "sample_split": "DEV_2013_2021",
            "primary_metric_name": "DEV_Yearly_Beta_RMSE",
            "primary_metric_value": round(dev_b_rmse, 4),
            "delta_vs_baseline": round(pd_cmp["ir_diff"], 4),
            "stat_test_value": round(pd_cmp["arith_diff_nw_t"], 3),
            "p_value": round(pd_cmp["arith_diff_nw_p"], 4),
            "turnover_ann": round(md["Ann_OneWay_Turnover"], 3),
            "beta": round(md["Beta"], 4),
            "notes": f"Y2025_Beta={m25['Beta']:.3f}; H26_Beta={m26['Beta']:.3f}; Reused_IR={mc['IR']:.3f}",
        })
        print(f"  {vid:28s} DEV_IR={md['IR']:.3f} DEV_BetaRMSE={dev_b_rmse:.3f} | Y25_B={m25['Beta']:.3f} H26_B={m26['Beta']:.3f} REUSED_IR={mc['IR']:+.3f} TO={md['Ann_OneWay_Turnover']:.2f}x", flush=True)

    df_d2 = pd.DataFrame(rows)
    df_d2.to_csv(out_dir / "d2_beta_and_style_control_summary.csv", index=False)
    nav_out.to_csv(out_dir / "d2_candidates_daily_nav_13y.csv", index=False)
    append_experiment_ledger(t07_out_dir() / "experiment_ledger.csv", ledger)
    return {"d2_rows": rows}


def run_d3_ten_style_analysis(panel, scores, cfg, out_dir: Path) -> None:
    """D3: 10-style factor exposure, signal correlation, factor return contribution, and residual Alpha."""
    print("\n[3/5] D3: 10-style factor exposure & low-turnover decay attribution...", flush=True)
    rebal = get_oos_rebalance_indices_v2(panel, cfg)
    bt = run_v2_backtest("B0_Clean", panel, make_t07_portfolio_weight_fn(scores, cfg), cfg)
    style_names = [
        "size", "value_ep", "value_bp", "momentum_60d", "short_rev_5d",
        "vol_60d", "beta_120d", "turn_20d", "liquidity_amt20", "profitability_roe", "growth_roe_chg60",
    ]

    corr_rows, attr_rows = [], []
    for k, wp_dict in zip(rebal, bt.rebal_weights):
        k = int(k)
        vm = panel.valid_mask[k] & panel.label_valid[k] & np.isfinite(scores[k])
        slots = np.where(vm)[0]
        if len(slots) < 100:
            continue
        sids = panel.member_idx[k, slots]
        date_str = str(panel.signal_dates[k])
        year = date_str[:4]
        s_raw = scores[k, slots].astype(np.float64)
        y = np.clip(panel.y_raw[k, slots].astype(np.float64), -0.6, 1.5)
        wb = compute_base_weights(panel, k, vm, method="raw_float_mv_cap2", float_mv_cap=0.02)[slots]
        wp = np.array([wp_dict.get(int(s), 0.0) for s in sids], dtype=np.float64)
        if wp.sum() <= 1e-12:
            continue
        wp = wp / wp.sum()
        a = wp - wb

        def _z(arr: np.ndarray) -> np.ndarray:
            x = np.where(np.isfinite(arr), arr, np.nanmedian(arr) if np.any(np.isfinite(arr)) else 0.0).astype(np.float64)
            sd = float(np.std(x))
            return np.clip((x - float(np.mean(x))) / (sd + 1e-8), -3.0, 3.0) if sd > 1e-8 else np.zeros_like(x)

        betas = estimate_pit_stock_betas_v3(panel, k, slots, method="vasicek_120d")
        ret5 = np.nanmean(panel.X_seq[k, slots, -5:, 0], axis=1)
        turn20 = np.nanmean(panel.X_seq[k, slots, :, 4], axis=1)
        amt20 = np.log1p(np.maximum(np.nan_to_num(panel.trailing_amt_20d[k, slots], nan=0.0), 0.0))

        F = np.column_stack([
            _z(panel.X_stat[k, slots, 4]),   # size
            _z(panel.X_stat[k, slots, 0]),   # value_ep
            _z(panel.X_stat[k, slots, 1]),   # value_bp
            _z(panel.X_stat[k, slots, 5]),   # momentum_60d
            _z(-ret5),                       # short_rev_5d (higher = recent loser)
            _z(panel.X_stat[k, slots, 6]),   # vol_60d
            _z(betas),                       # beta_120d
            _z(turn20),                      # turn_20d
            _z(amt20),                       # liquidity_amt20
            _z(panel.X_stat[k, slots, 2]),   # profitability_roe
            _z(panel.X_stat[k, slots, 3]),   # growth_roe_chg60
        ])
        ind = panel.industry_id[k, slots].astype(int)
        uniq = np.unique(ind)
        D = (ind[:, None] == uniq[None, :]).astype(np.float64)
        X = np.column_stack([D, F])

        # Pure residual signal IC after neutralizing ALL 11 styles + industry
        b_s, *_ = np.linalg.lstsq(X, s_raw, rcond=None)
        s_resid = s_raw - X @ b_s
        r2_style_on_score = 1.0 - float(np.var(s_resid) / max(float(np.var(s_raw)), 1e-12))

        c_rec: Dict[str, Any] = {
            "date": date_str, "year": year,
            "raw_rank_ic": rank_ic(s_raw, y),
            "pure_resid_rank_ic": rank_ic(s_resid, y),
            "r2_styles_ind_explain_score": r2_style_on_score,
        }
        for j, nm in enumerate(style_names):
            c_rec[f"corr_{nm}"] = rank_ic(s_raw, F[:, j])
        corr_rows.append(c_rec)

        # Barra WLS factor return attribution
        fmv = panel.raw_float_mv[k, slots].astype(np.float64)
        rw = np.sqrt(np.where(np.isfinite(fmv) & (fmv > 0), fmv, np.nanmedian(fmv)))
        Wsq = np.sqrt(rw / max(float(rw.mean()), 1e-12))
        f_ret, *_ = np.linalg.lstsq(X * Wsq[:, None], y * Wsq, rcond=None)
        resid_y = y - X @ f_ret
        e_act = a @ X
        a_rec: Dict[str, Any] = {
            "date": date_str, "year": year,
            "gross_active": float(a @ y),
            "industry": float(e_act[: len(uniq)] @ f_ret[: len(uniq)]),
            "specific": float(a @ resid_y),
        }
        for j, nm in enumerate(style_names):
            a_rec[f"exp_{nm}"] = float(e_act[len(uniq) + j])
            a_rec[f"fret_{nm}"] = float(f_ret[len(uniq) + j])
            a_rec[f"contrib_{nm}"] = float(e_act[len(uniq) + j] * f_ret[len(uniq) + j])
        attr_rows.append(a_rec)

    df_c = pd.DataFrame(corr_rows)
    df_a = pd.DataFrame(attr_rows)
    df_c.to_csv(out_dir / "d3_signal_style_correlations_by_rebal.csv", index=False)
    df_a.to_csv(out_dir / "d3_ten_style_attribution_by_rebal.csv", index=False)

    # Summarize DEV (2013-2021) vs REUSED (2022-2025)
    summ_rows = []
    for nm in style_names:
        for split, mask_a, mask_c in [
            ("DEV_2013_2021", df_a.year <= "2021", df_c.year <= "2021"),
            ("REUSED_2022_2025", df_a.year >= "2022", df_c.year >= "2022"),
        ]:
            n_yr = 9.0 if split.startswith("DEV") else 4.0
            summ_rows.append({
                "Style": nm,
                "Split": split,
                "Signal_RankCorr": float(df_c.loc[mask_c, f"corr_{nm}"].mean()),
                "Avg_Active_Exposure_Sigma": float(df_a.loc[mask_a, f"exp_{nm}"].mean()),
                "Factor_Ann_Return_Pct": float(df_a.loc[mask_a, f"fret_{nm}"].sum() / n_yr * 100.0),
                "Portfolio_Ann_Contrib_Pct": float(df_a.loc[mask_a, f"contrib_{nm}"].sum() / n_yr * 100.0),
            })
    df_s = pd.DataFrame(summ_rows)
    df_s.to_csv(out_dir / "d3_ten_style_summary_dev_vs_reused.csv", index=False)

    # Pure residual IC summary
    ic_res = {
        "DEV_2013_2021": {
            "raw_rank_ic": float(df_c.loc[df_c.year <= "2021", "raw_rank_ic"].mean()),
            "pure_resid_rank_ic": float(df_c.loc[df_c.year <= "2021", "pure_resid_rank_ic"].mean()),
            "r2_styles_ind": float(df_c.loc[df_c.year <= "2021", "r2_styles_ind_explain_score"].mean()),
        },
        "REUSED_2022_2025": {
            "raw_rank_ic": float(df_c.loc[df_c.year >= "2022", "raw_rank_ic"].mean()),
            "pure_resid_rank_ic": float(df_c.loc[df_c.year >= "2022", "pure_resid_rank_ic"].mean()),
            "r2_styles_ind": float(df_c.loc[df_c.year >= "2022", "r2_styles_ind_explain_score"].mean()),
        },
    }
    (out_dir / "d3_residual_alpha_ic.json").write_text(json.dumps(ic_res, indent=2), encoding="utf-8")
    print("  10-Style Summary (DEV vs REUSED):")
    print(df_s.pivot(index="Style", columns="Split", values="Portfolio_Ann_Contrib_Pct").round(2).to_string())
    print("  Residual IC after full 11-style + industry neutralization:", json.dumps(ic_res, indent=2))


def run_d4_benchmark_proxies(panel, panel26, cfg, cfg26, out_dir: Path) -> None:
    """D4: Compare 7 passive CSI 500 benchmark proxy weight constructions against official H00905."""
    print("\n[4/5] D4: Benchmarking 7 passive CSI 500 proxy weight constructions vs official H00905...", flush=True)
    methods = [
        "equal",
        "legacy_exp",
        "raw_float_mv",
        "raw_float_mv_cap2",
        "float_mv_pow085_cap2",
        "float_mv_pow075_cap2",
        "semi_annual_drifted",
    ]
    rows, yr_rows = [], []
    for m in methods:
        def _mk(method_name: str):
            def _fn(k, sig_date, p, cur_w, state):
                mask = p.valid_mask[k] & p.sig_eligible[k]
                wb = compute_base_weights_v3(p, k, mask, method=method_name, float_mv_cap=0.02, state=state)
                return {int(p.member_idx[k, j]): float(wb[j]) for j in np.where(mask)[0] if wb[j] > 1e-12}
            return _fn

        bt13 = run_v2_backtest(f"Proxy_{m}", panel, _mk(m), cfg, flat_single_side_fee=0.0)
        bt26 = run_v2_backtest(f"Proxy_{m}_26", panel26, _mk(m), cfg26, flat_single_side_fee=0.0)
        d13 = np.asarray(bt13.dates).astype(str)
        d26 = np.asarray(bt26.dates).astype(str)

        for ptag, a, e in [("FULL_2013_2025", "2013-01-01", "2025-12-31"),
                           ("DEV_2013_2021", "2013-01-01", "2021-12-31"),
                           ("REUSED_2022_2025", "2022-01-01", "2025-12-31")]:
            pm = perf_slice(d13, bt13.nav, bt13.bench_nav, a, e)
            rows.append({
                "Proxy_Method": m, "Period": ptag,
                "Ann_Gap_Geo": pm["Ann_Excess_Geo"], "TE_vs_H00905": pm["TE"],
                "Beta_vs_H00905": pm["Beta"], "Rel_MaxDD": pm["Rel_MaxDD"],
                "Proxy_Turnover_Ann": float(np.sum(bt13.rebal_turnovers) / (len(d13) / 242.0)),
            })
        pm26 = perf_slice(d26, bt26.nav, bt26.bench_nav, "2026-01-01", "2026-11-23")
        rows.append({
            "Proxy_Method": m, "Period": "H26_OBS",
            "Ann_Gap_Geo": pm26["Total_Excess_Geo"], "TE_vs_H00905": pm26["TE"],
            "Beta_vs_H00905": pm26["Beta"], "Rel_MaxDD": pm26["Rel_MaxDD"],
            "Proxy_Turnover_Ann": float(np.sum(bt26.rebal_turnovers) / (len(d26) / 242.0)),
        })
        for y in range(2013, 2026):
            py = perf_slice(d13, bt13.nav, bt13.bench_nav, f"{y}-01-01", f"{y}-12-31")
            yr_rows.append({"Proxy_Method": m, "Year": y, "Gap_Geo": py["Ann_Excess_Geo"], "TE": py["TE"], "Beta": py["Beta"]})

    df_p = pd.DataFrame(rows)
    df_p.to_csv(out_dir / "d4_benchmark_proxy_comparison.csv", index=False)
    pd.DataFrame(yr_rows).to_csv(out_dir / "d4_benchmark_proxy_yearly.csv", index=False)
    print("  Benchmark Proxy Tracking Error & Beta (FULL 2013-2025):")
    print(df_p[df_p.Period == "FULL_2013_2025"].round(4).to_string(index=False))
    print("  Benchmark Proxy (REUSED 2022-2025):")
    print(df_p[df_p.Period == "REUSED_2022_2025"].round(4).to_string(index=False))


def run_d5_risk_capacity_and_impact(panel, scores, cfg, out_dir: Path) -> None:
    """D5: Liquidity, AUM capacity & square-root market-impact stress test + extreme market episodes."""
    print("\n[5/5] D5: Portfolio capacity, liquidity, market-impact stress & extreme episodes...", flush=True)
    rebal = get_oos_rebalance_indices_v2(panel, cfg)
    bt, pre_tgts, prev_w = capture_pretrade_targets_from_v2("B0_Clean", panel, make_t07_portfolio_weight_fn(scores, cfg), cfg)
    d13 = np.asarray(bt.dates).astype(str)

    # Check capacity at AUM levels: 10M, 50M, 200M, 500M, 1B RMB (using PIT trailing_amt_20d!)
    # Trade notional = |dw| * AUM; Participation rate = trade_notional / trailing_amt_20d
    # Square-root impact model (Almgren et al. / Kissell): impact_bps ~ Y * sigma_daily * sqrt(trade / ADV)
    cap_rows = []
    for aum_m in (10, 50, 200, 500, 1000):
        aum = aum_m * 1e6
        max_parts, p95_parts, ann_impacts = [], [], []
        for i_r, (k, wp_dict) in enumerate(zip(rebal, bt.rebal_weights)):
            if i_r == 0:
                continue
            k = int(k)
            d = int(panel.exec_cal_idx[k])
            pw = prev_w.get(d, {})
            vm = panel.valid_mask[k]
            slots = np.where(vm)[0]
            sids = panel.member_idx[k, slots]
            adv_map = {int(sids[j]): float(panel.trailing_amt_20d[k, slots[j]]) for j in range(len(slots))}
            vol_map = {int(sids[j]): max(0.015, float(panel.X_stat[k, slots[j], 6]) * 0.008 + 0.025) for j in range(len(slots))}
            parts = []
            imp_sum = 0.0
            for s in set(pw) | set(wp_dict):
                dw = abs(wp_dict.get(s, 0.0) - pw.get(s, 0.0))
                if dw < 1e-6:
                    continue
                adv = adv_map.get(s, 5e7)
                if not np.isfinite(adv) or adv <= 1e5:
                    adv = 5e7
                part = (dw * aum) / adv
                parts.append(part)
                # Impact coefficient Y = 0.5 (conservative A-share open auction / TWAP impact)
                imp_sum += dw * (0.5 * vol_map.get(s, 0.025) * np.sqrt(min(part, 1.0)))
            if parts:
                max_parts.append(max(parts))
                p95_parts.append(float(np.percentile(parts, 95)))
                ann_impacts.append(imp_sum * 26.0)
        cap_rows.append({
            "AUM_Million_RMB": aum_m,
            "Avg_Max_ADV_Participation_Pct": float(np.mean(max_parts) * 100.0),
            "P95_ADV_Participation_Pct": float(np.mean(p95_parts) * 100.0),
            "Est_Ann_MarketImpact_Drag_Pct": float(np.mean(ann_impacts) * 100.0),
        })
    df_cap = pd.DataFrame(cap_rows)
    df_cap.to_csv(out_dir / "d5_capacity_and_market_impact.csv", index=False)

    # Extreme stress episodes
    episodes = [
        ("2015_Crash_Jun_Sep", "2015-06-12", "2015-09-15"),
        ("2016_CircuitBreaker_Jan", "2016-01-01", "2016-02-29"),
        ("2018_TradeWar_Bear", "2018-01-25", "2018-12-28"),
        ("2020_COVID_Feb_Mar", "2020-02-03", "2020-03-31"),
        ("2022_GrowthDrawdown", "2022-01-01", "2022-04-29"),
        ("2024_Microcap_Crisis_Jan_Feb", "2024-01-01", "2024-02-08"),
        ("2024_PolicyRally_Sep_Oct", "2024-09-23", "2024-10-15"),
        ("2025_AI_TechRally", "2025-01-01", "2025-12-31"),
    ]
    ep_rows = []
    for ename, s, e in episodes:
        pm = perf_slice(d13, bt.nav, bt.bench_nav, s, e)
        ep_rows.append({"Episode": ename, "Start": s, "End": e, **pm})
    pd.DataFrame(ep_rows).to_csv(out_dir / "d5_extreme_episodes_b0_clean.csv", index=False)
    print("  Capacity & Market Impact:")
    print(df_cap.round(3).to_string(index=False))


def main() -> None:
    t0 = time.time()
    out_dir = t07_out_dir("risk")
    panel = load_v2_panel(panel_13y_path())
    panel26 = load_v2_panel(panel_2026_path())
    scores = np.load(scores_a1_13y_path())["oos_scores"]
    scores26 = np.load(scores_a1_2026_path())["oos_scores"]
    cfg = V2ResearchConfig(
        version_tag="T07-D",
        cache_path=panel_13y_path(),
        output_dir=out_dir,
        test_years=tuple(range(2013, 2026)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )
    cfg26 = replace(cfg, cache_path=panel_2026_path(), test_years=(2026,))

    run_d1_beta_forensics(panel, panel26, scores, scores26, cfg, cfg26, out_dir)
    run_d2_beta_control(panel, panel26, scores, scores26, cfg, cfg26, out_dir)
    run_d3_ten_style_analysis(panel, scores, cfg, out_dir)
    run_d4_benchmark_proxies(panel, panel26, cfg, cfg26, out_dir)
    run_d5_risk_capacity_and_impact(panel, scores, cfg, out_dir)
    print(f"\nT07-D finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
