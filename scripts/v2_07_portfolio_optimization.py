"""Step V2-07: TS-T04 Portfolio Construction, Risk Control, ADMM QP Grid, & DEV-Only V2 Selection."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v2 import (
    V2PanelData,
    V2ResearchConfig,
    get_oos_rebalance_indices_v2,
    load_v2_panel,
    run_v2_backtest,
)
from tscs_alpha.v2.portfolio import (
    compute_base_weights,
    estimate_pit_stock_betas,
    make_base_only_weight_fn,
    make_qp_weight_fn,
    make_soft_tilt_v2_weight_fn,
)


def _compute_portfolio_diagnostics(
    panel: V2PanelData,
    rebal_indices: List[int],
    rebal_weights: List[Dict[int, float]],
    base_method: str = "raw_float_mv_cap2",
    qp_log: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, float]:
    """Compute average Active Share, industry active deviation, HHI, and style z-score tilts vs base proxy."""
    active_shares: List[float] = []
    max_ind_devs: List[float] = []
    ind_l1_devs: List[float] = []
    style_diffs: Dict[str, List[float]] = {
        "EP_BP_Value": [],
        "ROE_Quality": [],
        "Log_FloatMV": [],
        "Mom_60d": [],
        "Vol_60d": [],
        "Turn_CV_20d": [],
    }
    n_holdings: List[int] = []

    for k, w_map in zip(rebal_indices, rebal_weights):
        mask = panel.valid_mask[k] & panel.sig_eligible[k]
        slots = np.where(mask)[0]
        if len(slots) == 0:
            continue
        wb = compute_base_weights(panel, k, mask, method=base_method, float_mv_cap=0.02)[slots]
        stock_ids = panel.member_idx[k, slots]
        w_vec = np.array([float(w_map.get(int(sid), 0.0)) for sid in stock_ids], dtype=np.float64)
        s = float(w_vec.sum())
        if s > 1e-8:
            w_vec /= s
        else:
            continue
        n_holdings.append(int(np.sum(w_vec > 1e-6)))
        active_shares.append(float(0.5 * np.sum(np.abs(w_vec - wb))))

        ind_sub = panel.industry_id[k, slots]
        devs = []
        for g in np.unique(ind_sub):
            if int(g) < 0:
                continue
            m = ind_sub == g
            devs.append(abs(float(w_vec[m].sum() - wb[m].sum())))
        if devs:
            max_ind_devs.append(float(max(devs)))
            ind_l1_devs.append(float(0.5 * sum(devs)))

        xs = panel.X_stat[k, slots, :].astype(np.float64)
        # Standardize cross-sectionally for clean dimensionless style z-tilts
        def _z(arr: np.ndarray) -> np.ndarray:
            ok = np.isfinite(arr)
            if np.sum(ok) < 5:
                return np.zeros_like(arr)
            m = float(np.mean(arr[ok]))
            sd = float(np.std(arr[ok])) + 1e-8
            return np.where(ok, np.clip((arr - m) / sd, -4.0, 4.0), 0.0)

        z_val = 0.5 * (_z(xs[:, 0]) + _z(xs[:, 1]))
        z_qual = 0.5 * (_z(xs[:, 2]) + _z(xs[:, 3]))
        z_size = _z(xs[:, 4])
        z_mom = _z(xs[:, 5])
        z_vol = _z(xs[:, 6])
        z_turn = _z(xs[:, 7])
        dw = w_vec - wb
        style_diffs["EP_BP_Value"].append(float(dw @ z_val))
        style_diffs["ROE_Quality"].append(float(dw @ z_qual))
        style_diffs["Log_FloatMV"].append(float(dw @ z_size))
        style_diffs["Mom_60d"].append(float(dw @ z_mom))
        style_diffs["Vol_60d"].append(float(dw @ z_vol))
        style_diffs["Turn_CV_20d"].append(float(dw @ z_turn))

    out: Dict[str, float] = {
        "Avg_Holdings": float(np.mean(n_holdings)) if n_holdings else 0.0,
        "Active_Share": float(np.mean(active_shares)) if active_shares else 0.0,
        "Avg_Max_Ind_Dev": float(np.mean(max_ind_devs)) if max_ind_devs else 0.0,
        "Ind_Active_HalfL1": float(np.mean(ind_l1_devs)) if ind_l1_devs else 0.0,
    }
    for k_st, vals in style_diffs.items():
        out[f"Tilt_{k_st}"] = float(np.mean(vals)) if vals else 0.0

    if qp_log:
        n_tot = len(qp_log)
        out["QP_Optimal_Rate"] = float(sum(1 for r in qp_log if r["status"] == "OPTIMAL") / n_tot)
        out["QP_Fallback_Rate"] = float(sum(1 for r in qp_log if r["status"] == "INFEASIBLE_FALLBACK") / n_tot)
        out["QP_Mean_ExAnte_TE"] = float(np.mean([r["ex_ante_te"] for r in qp_log]))
        eb = [r["ex_ante_beta"] for r in qp_log if r["ex_ante_beta"] is not None]
        out["QP_Mean_ExAnte_Beta"] = float(np.mean(eb)) if eb else float("nan")
        out["QP_Mean_Iters"] = float(np.mean([r["iterations"] for r in qp_log]))
    else:
        out["QP_Optimal_Rate"] = float("nan")
        out["QP_Fallback_Rate"] = float("nan")
        out["QP_Mean_ExAnte_TE"] = float("nan")
        out["QP_Mean_ExAnte_Beta"] = float("nan")
        out["QP_Mean_Iters"] = float("nan")
    return out


def _run_spec(
    name: str,
    group: str,
    desc: str,
    weight_fn_factory,
    panel: V2PanelData,
    base_cfg: V2ResearchConfig,
    subperiods: List[Tuple[str, Tuple[int, ...]]],
    diag_base_method: str = "raw_float_mv_cap2",
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Run one portfolio variant across subperiods and return summary rows + Full_13y yearly table."""
    rows: List[Dict[str, Any]] = []
    full_yearly = pd.DataFrame()
    for sp_name, sp_years in subperiods:
        sp_cfg = replace(base_cfg, test_years=sp_years)
        qp_log: List[Dict[str, Any]] = []
        wfn = weight_fn_factory(sp_cfg, qp_log)
        bt = run_v2_backtest(name, panel, wfn, sp_cfg)
        rebal_idx = get_oos_rebalance_indices_v2(panel, sp_cfg)
        diag = _compute_portfolio_diagnostics(
            panel,
            rebal_idx,
            bt.rebal_weights,
            base_method=diag_base_method,
            qp_log=qp_log,
        )
        m = bt.metrics
        row = {
            "Variant": name,
            "Group": group,
            "Description": desc,
            "Subperiod": sp_name,
            "Ann_Return": m["Ann_Return"],
            "Bench_Ann_Return": m["Bench_Ann_Return"],
            "Ann_Excess": m["Ann_Excess"],
            "Ann_Arith_Excess": m["Ann_Arith_Excess"],
            "TE": m["Tracking_Error"],
            "IR": m["IR"],
            "ExPost_Beta": m["ExPost_Beta"],
            "Sharpe": m["Sharpe"],
            "MaxDD": m["MaxDD"],
            "Rel_MaxDD": m["Rel_MaxDD"],
            "Yearly_WinRate": m["Yearly_Excess_WinRate"],
            "Ann_OneWay_Turnover": m["Ann_OneWay_Turnover"],
            **diag,
        }
        rows.append(row)
        if sp_name == "Full_13y_2013_2025":
            full_yearly = bt.yearly_table.assign(Variant=name, Group=group)
    return rows, full_yearly


def _audit_beta_lookback_on_dev(panel: V2PanelData, cfg: V2ResearchConfig) -> pd.DataFrame:
    """Compare causal 120d vs 252d Vasicek-shrunk PIT Beta forecasts vs realized next-2w beta accuracy on DEV."""
    dev_cfg = replace(cfg, test_years=cfg.dev_years)
    rebal = get_oos_rebalance_indices_v2(panel, dev_cfg)
    rows = []
    for lb in (120, 252):
        # Compute portfolio ex-ante Beta on P0 Soft-Tilt and compare cross-sectional rank corr with realized 60d forward beta (eval only on DEV!)
        corrs = []
        means = []
        stds = []
        for k in rebal[:-3]:
            mask = panel.valid_mask[k] & panel.sig_eligible[k]
            slots = np.where(mask)[0]
            b_est = estimate_pit_stock_betas(panel, k, slots, lookback_days=lb)
            means.append(float(np.mean(b_est)))
            stds.append(float(np.std(b_est)))
            # Subsequent 60 trading day realized OLS beta strictly inside DEV audit
            t0 = int(panel.exec_cal_idx[k])
            t1 = min(int(panel.cal_dates.shape[0]) - 1, t0 + 60)
            if t1 - t0 < 40:
                continue
            sids = panel.member_idx[k, slots]
            px = panel.hfq_close[t0 : t1 + 1][:, sids].astype(np.float64)
            bx = panel.bench_h00905[t0 : t1 + 1].astype(np.float64)
            ok_p = np.isfinite(px[1:]) & np.isfinite(px[:-1]) & (px[:-1] > 0)
            sr = np.where(ok_p, px[1:] / np.where(ok_p, px[:-1], 1.0) - 1.0, np.nan)
            br = bx[1:] / bx[:-1] - 1.0
            bv = np.var(br)
            if bv <= 1e-12:
                continue
            obs = np.isfinite(sr)
            cnt = obs.sum(axis=0)
            ok_s = cnt >= 40
            if np.sum(ok_s) < 30:
                continue
            dm_s = np.where(obs, sr - np.nanmean(sr, axis=0, keepdims=True), 0.0)
            dm_b = br - np.mean(br)
            b_fwd = ((dm_s * dm_b[:, None]).sum(axis=0) / np.maximum(cnt - 1, 1)) / bv
            c = np.corrcoef(b_est[ok_s], np.clip(b_fwd[ok_s], -0.5, 2.5))[0, 1]
            if np.isfinite(c):
                corrs.append(float(c))
        rows.append({
            "Lookback_Days": lb,
            "DEV_Mean_Stock_Beta": float(np.mean(means)),
            "DEV_CS_Std_Beta": float(np.mean(stds)),
            "DEV_OutOfSample_Beta_Corr_60d": float(np.mean(corrs)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    ext_dir = PROJECT_ROOT / "data" / "v2_extended"
    b_ext_dir = PROJECT_ROOT / "outputs" / "v2_research" / "b_extended"
    ab_dir = PROJECT_ROOT / "outputs" / "v2_research" / "t03_ablation"
    out_dir = PROJECT_ROOT / "outputs" / "v2_research" / "t04_portfolio"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = ab_dir / "frozen_alpha_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frozen_variant = str(manifest["frozen_variant"])
    scores_path = PROJECT_ROOT / str(manifest["oos_scores_path"])
    oos_scores = np.load(scores_path)[manifest["oos_scores_key"]]
    print(f"[TS-T04] Loaded frozen Alpha: {frozen_variant} from {scores_path}", flush=True)

    base_cfg = V2ResearchConfig(
        version_tag="TS-T04-Portfolio",
        source_data_dir=ext_dir,
        industry_map_path=ext_dir / "reference" / "industry_map_pit.parquet",
        cache_path=b_ext_dir / "panel_extended_2009_2025.npz",
        output_dir=out_dir,
        max_signal_date="2025-12-31",
        test_years=tuple(range(2013, 2026)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )
    panel = load_v2_panel(base_cfg.cache_path)

    subperiods = [
        ("Full_13y_2013_2025", tuple(range(2013, 2026))),
        ("DEV_9y_2013_2021", tuple(range(2013, 2022))),
        ("CONFIRM_4y_2022_2025", (2022, 2023, 2024, 2025)),
    ]

    # Beta lookback check strictly on DEV
    beta_df = _audit_beta_lookback_on_dev(panel, base_cfg)
    beta_df.to_csv(out_dir / "beta_lookback_dev_audit.csv", index=False)
    best_beta_lb = int(beta_df.sort_values("DEV_OutOfSample_Beta_Corr_60d", ascending=False).iloc[0]["Lookback_Days"])
    print(f"[TS-T04] DEV Beta lookback audit:\n{beta_df.to_string(index=False)}\n  Selected lookback={best_beta_lb}d", flush=True)

    specs: List[Tuple[str, str, str, Any]] = [
        # Part A: Base Weights
        ("W1_EqualWeight", "BaseWeight", "Equal-weight eligible CSI 500 constituents (no alpha)", lambda c, st: make_base_only_weight_fn("equal")),
        ("W2_ProxyLegacy_NoTilt", "BaseWeight", "Original exp(0.6*z(log_mv)) base weight (no alpha)", lambda c, st: make_base_only_weight_fn("legacy_exp")),
        ("W2b_ProxyFloatMVCap2_NoTilt", "BaseWeight", "Raw float_mv capped 2% base weight (no alpha)", lambda c, st: make_base_only_weight_fn("raw_float_mv_cap2")),

        # Part B: Progressive Ablation (Soft-Tilt & Constraints)
        ("P0_OrigSoftTilt", "Progressive", "Original Soft-Tilt + legacy_exp base (B-Extended M5 baseline)", lambda c, st: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="legacy_exp", score_std_mode="global")),
        ("P1_BaseFloatMVCap2", "Progressive", "Soft-Tilt + raw_float_mv_cap2 base weight", lambda c, st: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", score_std_mode="global")),
        ("P2_IndStd_SoftTilt", "Progressive", "P1 + within-Shenwan-L1 industry score standardization", lambda c, st: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry")),
        ("P3a_IndCap3pct", "Progressive", "P1 + hard industry active deviation <= 3%", lambda c, st: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", ind_dev_cap=0.03)),
        ("P3b_IndCap2pct", "Progressive", "P1 + hard industry active deviation <= 2%", lambda c, st: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", ind_dev_cap=0.02)),
        ("P3c_IndCap1pct", "Progressive", "P1 + hard industry active deviation <= 1%", lambda c, st: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", ind_dev_cap=0.01)),
        ("P4a_BetaGe092", "Progressive", "P1 + causal PIT Beta >= 0.92", lambda c, st: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", beta_bounds=(0.92, 1.15), beta_lookback=best_beta_lb)),
        ("P4b_Beta092_108", "Progressive", "P1 + causal PIT Beta in [0.92, 1.08]", lambda c, st: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb)),
        ("P4c_Beta095_105", "Progressive", "P1 + causal PIT Beta in [0.95, 1.05]", lambda c, st: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", beta_bounds=(0.95, 1.05), beta_lookback=best_beta_lb)),
        ("P5_Ind2pct_Beta092_108", "Progressive", "P1 + Industry <= 2% + PIT Beta in [0.92, 1.08]", lambda c, st: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb)),
        ("P5b_IndStd_Ind2_Beta092_108", "Progressive", "P5 + within-industry score standardization", lambda c, st: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb)),

        # Part C: ADMM Alpha-Risk-Cost QP Grid
        ("P6_QP_lam1.5_kap0.03", "QP_Grid", "ADMM QP (lam=1.5, kap=0.03, Ind<=2%, Beta[0.92,1.08])", lambda c, ql: make_qp_weight_fn(oos_scores, c, lam=1.5, kappa=0.03, ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, diag_log=ql)),
        ("P6_QP_lam3.0_kap0.03", "QP_Grid", "ADMM QP (lam=3.0, kap=0.03, Ind<=2%, Beta[0.92,1.08])", lambda c, ql: make_qp_weight_fn(oos_scores, c, lam=3.0, kappa=0.03, ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, diag_log=ql)),
        ("P6_QP_lam6.0_kap0.03", "QP_Grid", "ADMM QP (lam=6.0, kap=0.03, Ind<=2%, Beta[0.92,1.08])", lambda c, ql: make_qp_weight_fn(oos_scores, c, lam=6.0, kappa=0.03, ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, diag_log=ql)),
        ("P6_QP_lam1.5_kap0.06", "QP_Grid", "ADMM QP (lam=1.5, kap=0.06, Ind<=2%, Beta[0.92,1.08])", lambda c, ql: make_qp_weight_fn(oos_scores, c, lam=1.5, kappa=0.06, ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, diag_log=ql)),
        ("P6_QP_lam3.0_kap0.06", "QP_Grid", "ADMM QP (lam=3.0, kap=0.06, Ind<=2%, Beta[0.92,1.08])", lambda c, ql: make_qp_weight_fn(oos_scores, c, lam=3.0, kappa=0.06, ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, diag_log=ql)),
        ("P6_QP_lam6.0_kap0.06", "QP_Grid", "ADMM QP (lam=6.0, kap=0.06, Ind<=2%, Beta[0.92,1.08])", lambda c, ql: make_qp_weight_fn(oos_scores, c, lam=6.0, kappa=0.06, ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, diag_log=ql)),
        ("P6_QP_IndStd_lam3.0_kap0.03", "QP_Grid", "ADMM QP + within-industry score std (lam=3.0, kap=0.03)", lambda c, ql: make_qp_weight_fn(oos_scores, c, score_std_mode="within_industry", lam=3.0, kappa=0.03, ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, diag_log=ql)),

        # Part D: Signal Conversion & Efficiency Controls on P5 Soft-Tilt
        ("D1_P5_NoTailDrop", "SignalConv", "P5 with min_mult=0.10 (keep bottom 15% at tiny weight)", lambda c, ql: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, min_mult=0.10)),
        ("D2_P5_TailDrop30pct", "SignalConv", "P5 with tail_drop_pct=0.30 (zero out bottom 30%)", lambda c, ql: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, tail_drop_pct=0.30)),
        ("D3_P5_NoEMA", "SignalConv", "P5 with ema_alpha=1.0 (unsmoothed raw score)", lambda c, ql: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, ema_alpha=1.0)),
        ("D4_P5_StrongEMA03", "SignalConv", "P5 with ema_alpha=0.3 (stronger smoothing)", lambda c, ql: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, ema_alpha=0.3)),
        ("D5_P5_Monthly4w", "SignalConv", "P5 with 4-week rebalance stride=2", lambda c, ql: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, rebalance_stride=2)),
        ("D6_P5_Gamma150", "SignalConv", "P5 with linear tilt gamma=1.50 (stronger tilt)", lambda c, ql: make_soft_tilt_v2_weight_fn(oos_scores, c, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=best_beta_lb, gamma=1.50)),
    ]

    all_rows: List[Dict[str, Any]] = []
    all_yearly: List[pd.DataFrame] = []

    for idx, (vname, grp, desc, fn_fac) in enumerate(specs, 1):
        t_v = time.time()
        rows, ydf = _run_spec(vname, grp, desc, fn_fac, panel, base_cfg, subperiods)
        all_rows.extend(rows)
        if not ydf.empty:
            all_yearly.append(ydf)
        dev_r = [r for r in rows if r["Subperiod"] == "DEV_9y_2013_2021"][0]
        print(
            f"  [{idx:02d}/{len(specs)}] {vname:<28s} | DEV: Ex={dev_r['Ann_Excess']:+6.2%}, IR={dev_r['IR']:.3f}, "
            f"Beta={dev_r['ExPost_Beta']:.3f}, TE={dev_r['TE']:.2%}, DD={dev_r['Rel_MaxDD']:.2%}, "
            f"IndDev={dev_r['Avg_Max_Ind_Dev']:.2%}, Turn={dev_r['Ann_OneWay_Turnover']:.2f}x ({time.time()-t_v:.1f}s)",
            flush=True,
        )

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(out_dir / "t04_portfolio_experiments.csv", index=False)
    pd.concat(all_yearly, ignore_index=True).to_csv(out_dir / "t04_portfolio_yearly.csv", index=False)

    # Check DEV-only candidate selection cleanly (NEVER peek CONFIRM for selection!)
    dev = df_all[(df_all["Subperiod"] == "DEV_9y_2013_2021") & (df_all["Group"].isin(["Progressive", "QP_Grid", "SignalConv"]))].copy()
    p0_dev = dev[dev["Variant"] == "P0_OrigSoftTilt"].iloc[0]

    # Pre-registered DEV eligibility filter: balanced index-enhancement risk profile
    eligible = dev[
        (dev["ExPost_Beta"] >= 0.90)
        & (dev["ExPost_Beta"] <= 1.10)
        & (dev["Avg_Max_Ind_Dev"] <= 0.035)
        & (dev["Rel_MaxDD"] >= -0.14)
    ].copy()

    # Separate best Soft-Tilt/Progressive vs best QP
    soft_elig = eligible[eligible["Group"].isin(["Progressive", "SignalConv"])].sort_values(
        ["IR", "Ann_Excess", "Rel_MaxDD"], ascending=[False, False, False]
    )
    qp_elig = eligible[eligible["Group"] == "QP_Grid"].sort_values(
        ["IR", "Ann_Excess", "Rel_MaxDD"], ascending=[False, False, False]
    )

    if soft_elig.empty and qp_elig.empty:
        selected_variant = "P0_OrigSoftTilt"
        selection_reason = "No constrained candidate met DEV risk eligibility; retain P0 baseline."
    elif qp_elig.empty:
        selected_variant = str(soft_elig.iloc[0]["Variant"])
        selection_reason = f"Selected best DEV-eligible rule-based portfolio {selected_variant} by highest DEV IR ({soft_elig.iloc[0]['IR']:.3f})."
    elif soft_elig.empty:
        selected_variant = str(qp_elig.iloc[0]["Variant"])
        selection_reason = f"Selected best DEV-eligible ADMM QP portfolio {selected_variant} by highest DEV IR ({qp_elig.iloc[0]['IR']:.3f})."
    else:
        best_s = soft_elig.iloc[0]
        best_q = qp_elig.iloc[0]
        # Parsimony rule: QP wins ONLY if DEV IR beats best Soft-Tilt by >= +0.05 without >0.3% Ann_Excess loss
        if (best_q["IR"] >= best_s["IR"] + 0.05) and (best_q["Ann_Excess"] >= best_s["Ann_Excess"] - 0.003):
            selected_variant = str(best_q["Variant"])
            selection_reason = (
                f"ADMM QP {selected_variant} cleared parsimony margin over {best_s['Variant']} on DEV "
                f"(IR {best_q['IR']:.3f} vs {best_s['IR']:.3f})."
            )
        elif best_q["IR"] > best_s["IR"] and best_s["IR"] < p0_dev["IR"] and best_q["IR"] >= p0_dev["IR"]:
            selected_variant = str(best_q["Variant"])
            selection_reason = f"ADMM QP {selected_variant} selected as only eligible candidate matching/beating P0 DEV IR."
        else:
            selected_variant = str(best_s["Variant"])
            selection_reason = (
                f"Parsimony & robustness: selected simpler rule {selected_variant} (DEV IR={best_s['IR']:.3f}) "
                f"since QP best ({best_q['Variant']}, DEV IR={best_q['IR']:.3f}) did not clear +0.05 IR margin."
            )

    # Save P7 alias row and frozen candidate manifest
    sel_rows = df_all[df_all["Variant"] == selected_variant].copy()
    sel_rows["Variant"] = "P7_V2_Candidate"
    sel_rows["Group"] = "V2_Candidate"
    sel_rows["Description"] = f"Selected V2-Candidate ({selected_variant})"
    df_with_p7 = pd.concat([df_all, sel_rows], ignore_index=True)
    df_with_p7.to_csv(out_dir / "t04_portfolio_experiments.csv", index=False)

    sel_dev = dev[dev["Variant"] == selected_variant].iloc[0]
    sel_conf = df_all[(df_all["Variant"] == selected_variant) & (df_all["Subperiod"] == "CONFIRM_4y_2022_2025")].iloc[0]
    sel_full = df_all[(df_all["Variant"] == selected_variant) & (df_all["Subperiod"] == "Full_13y_2013_2025")].iloc[0]

    candidate_cfg = {
        "v2_candidate_name": selected_variant,
        "frozen_alpha_variant": frozen_variant,
        "frozen_alpha_manifest": "outputs/v2_research/t03_ablation/frozen_alpha_manifest.json",
        "selection_split": "DEV_9y_2013_2021",
        "selection_reason": selection_reason,
        "beta_lookback_days": best_beta_lb,
        "dev_metrics": {
            "Ann_Excess": float(sel_dev["Ann_Excess"]),
            "IR": float(sel_dev["IR"]),
            "ExPost_Beta": float(sel_dev["ExPost_Beta"]),
            "TE": float(sel_dev["TE"]),
            "Rel_MaxDD": float(sel_dev["Rel_MaxDD"]),
            "Avg_Max_Ind_Dev": float(sel_dev["Avg_Max_Ind_Dev"]),
            "Ann_OneWay_Turnover": float(sel_dev["Ann_OneWay_Turnover"]),
        },
        "confirm_metrics_post_selection": {
            "Ann_Excess": float(sel_conf["Ann_Excess"]),
            "IR": float(sel_conf["IR"]),
            "ExPost_Beta": float(sel_conf["ExPost_Beta"]),
            "TE": float(sel_conf["TE"]),
            "Rel_MaxDD": float(sel_conf["Rel_MaxDD"]),
        },
        "full_13y_metrics_post_selection": {
            "Ann_Excess": float(sel_full["Ann_Excess"]),
            "IR": float(sel_full["IR"]),
            "ExPost_Beta": float(sel_full["ExPost_Beta"]),
            "TE": float(sel_full["TE"]),
            "Rel_MaxDD": float(sel_full["Rel_MaxDD"]),
        },
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "v2_candidate_frozen_config.json").write_text(
        json.dumps(candidate_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n=== TS-T04 Portfolio Optimization Complete ({time.time() - t0:.1f}s) ===")
    print(f"Selected V2-Candidate: {selected_variant}")
    print(f"Reason: {selection_reason}")
    print("DEV Comparison (P0 vs Candidate):")
    print(f"  P0_OrigSoftTilt : Ex={p0_dev['Ann_Excess']:+.2%}, IR={p0_dev['IR']:.3f}, Beta={p0_dev['ExPost_Beta']:.3f}, DD={p0_dev['Rel_MaxDD']:.2%}, IndDev={p0_dev['Avg_Max_Ind_Dev']:.2%}")
    print(f"  {selected_variant:<16s}: Ex={sel_dev['Ann_Excess']:+.2%}, IR={sel_dev['IR']:.3f}, Beta={sel_dev['ExPost_Beta']:.3f}, DD={sel_dev['Rel_MaxDD']:.2%}, IndDev={sel_dev['Avg_Max_Ind_Dev']:.2%}")


if __name__ == "__main__":
    main()
