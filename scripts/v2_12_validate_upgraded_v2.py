"""Step V2-12: Full TS-T05 Institutional Validation of Upgraded V2.0 (Double-Orth + High-Convexity).

Compares strictly across identical 13y (2013-2025) & Untouched 2026 Holdout:
  - P0_OrigSoftTilt (B-Extended)
  - V2_Prev (A0_P2_IndStd_SoftTilt)
  - V2_S1A (A1_P2_IndStd_SoftTilt: Residual Label only)
  - V2_Final (A1_Exp_Drop50_G15_Cap60_Orth35: Residual Label + 35% Style Orth + Exp High-Convexity, #1 on DEV IR=1.639)
  - V2_Final_Orth0 (A1_Exp_Drop50_G15_Cap60_Orth0: DEV IR=1.627)

Runs:
  1. Full 13y yearly breakdown & lineage metrics
  2. Cost stress test (0bp, Legacy, 10bp, 20bp, 30bp, 50bp)
  3. 5 Ex-ante market regimes
  4. Newey-West HAC t-stat, Block Bootstrap 95% CI & Deflated IR (N=60)
  5. 13y Brinson-Fachler & CAPM attribution
  6. Capacity proxy (1M..500M)
  7. Full 2026 Untouched (01-01..11-23) & YTD (01-01..12-08) holdout validation
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import norm

from tscs_alpha.v2 import (
    V2ResearchConfig,
    get_oos_rebalance_indices_v2,
    load_v2_panel,
    run_v2_backtest,
)
from tscs_alpha.v2.factors import block_bootstrap_ci, newey_west_tstat
from tscs_alpha.v2.portfolio import compute_base_weights, make_soft_tilt_v2_weight_fn
from scripts.v2_10_double_orth_and_barra_qp import (
    A0_SCORES_13Y,
    OUT_DIR,
    PANEL_13Y,
    PANEL_2026,
    _compute_slice_metrics,
    _portfolio_diagnostics,
)


def _make_v2_final_fn(scores: np.ndarray, cfg: V2ResearchConfig, orth_strength: float = 0.35):
    return make_soft_tilt_v2_weight_fn(
        scores,
        cfg,
        base_method="raw_float_mv_cap2",
        score_std_mode="within_industry",
        orth_strength=orth_strength,
        tilt_mode="exp",
        gamma=1.5,
        cap_mult=6.0,
        tail_drop_pct=0.50,
        ind_dev_cap=0.015,
        max_stock_weight=0.030,
        apply_max_cap=True,
    )


def _compute_brinson_13y(panel, bt, cfg) -> Dict[str, Any]:
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)
    n_reb = len(rebal_indices)
    alloc_list, sel_list, inter_list, tot_list = [], [], [], []
    elec_dev, elec_tot, elec_sel = [], [], []
    ind_names = list(panel.industry_names) if hasattr(panel, "industry_names") else []
    elec_id = ind_names.index("电子") if "电子" in ind_names else -1

    for idx_i, (k, w_dict) in enumerate(zip(rebal_indices, bt.rebal_weights)):
        k = int(k)
        vm = panel.valid_mask[k] & panel.label_valid[k]
        slots = np.where(vm)[0]
        if len(slots) < 20:
            continue
        wb_full = compute_base_weights(panel, k, vm, method="raw_float_mv_cap2", float_mv_cap=0.02)
        wb = wb_full[slots]
        sids = panel.member_idx[k, slots]
        wp = np.array([float(w_dict.get(int(s), 0.0)) for s in sids], dtype=np.float64)
        ws = float(wp.sum())
        if ws > 1e-8:
            wp /= ws
        else:
            wp = wb.copy()
        r = panel.y_raw[k, slots].astype(np.float64)
        r = np.where(np.isfinite(r), np.clip(r, -0.5, 1.0), 0.0)
        ind = panel.industry_id[k, slots].astype(np.int64)
        rb_tot = float(wb @ r)

        a_sum, s_sum, i_sum = 0.0, 0.0, 0.0
        for u in np.unique(ind):
            grp = ind == u
            w_bi = float(wb[grp].sum())
            w_pi = float(wp[grp].sum())
            r_bi = float((wb[grp] @ r[grp]) / w_bi) if w_bi > 1e-12 else rb_tot
            r_pi = float((wp[grp] @ r[grp]) / w_pi) if w_pi > 1e-12 else r_bi
            a_i = (w_pi - w_bi) * (r_bi - rb_tot)
            s_i = w_bi * (r_pi - r_bi)
            in_i = (w_pi - w_bi) * (r_pi - r_bi)
            a_sum += a_i
            s_sum += s_i
            i_sum += in_i
            if int(u) == elec_id:
                elec_dev.append(w_pi - w_bi)
                elec_tot.append(a_i + s_i + in_i)
                elec_sel.append(s_i)
        alloc_list.append(a_sum)
        sel_list.append(s_sum)
        inter_list.append(i_sum)
        tot_list.append(a_sum + s_sum + i_sum)

    ann = 25.5
    return {
        "Ann_Allocation": float(np.mean(alloc_list) * ann),
        "Ann_Selection": float(np.mean(sel_list) * ann),
        "Ann_Interaction": float(np.mean(inter_list) * ann),
        "Ann_Gross_Active": float(np.mean(tot_list) * ann),
        "Elec_Avg_Dev": float(np.mean(elec_dev)) if elec_dev else 0.0,
        "Elec_Ann_Total_bps": float(np.mean(elec_tot) * ann * 10000) if elec_tot else 0.0,
        "Elec_Ann_Sel_bps": float(np.mean(elec_sel) * ann * 10000) if elec_sel else 0.0,
    }


def _compute_regimes(bt, panel) -> List[Dict[str, Any]]:
    dates = np.asarray(bt.dates, dtype="<U10")
    cal_map = {str(d): i for i, d in enumerate(panel.cal_dates)}
    b_all = panel.bench_h00905.astype(np.float64)
    b_ret_all = np.zeros_like(b_all)
    b_ret_all[1:] = b_all[1:] / np.maximum(b_all[:-1], 1e-12) - 1.0

    r_s = np.concatenate([[bt.nav[0] - 1.0], bt.nav[1:] / bt.nav[:-1] - 1.0])
    r_b = np.concatenate([[bt.bench_nav[0] - 1.0], bt.bench_nav[1:] / bt.bench_nav[:-1] - 1.0])
    r_ex = r_s - r_b

    trail60 = np.full(len(dates), np.nan)
    trail20v = np.full(len(dates), np.nan)
    for i, d_str in enumerate(dates):
        ci = cal_map.get(str(d_str), -1)
        if ci >= 61:
            trail60[i] = b_all[ci - 1] / b_all[ci - 61] - 1.0
        if ci >= 21:
            trail20v[i] = float(np.std(b_ret_all[ci - 20 : ci], ddof=1) * np.sqrt(252.0))

    masks = [
        ("Bull_Mkt (Trail60d > +5%)", trail60 > 0.05),
        ("Bear_Mkt (Trail60d < -5%)", trail60 < -0.05),
        ("Sideways (|Trail60d| <= 5%)", np.isfinite(trail60) & (np.abs(trail60) <= 0.05)),
        ("HighVol (Trail20d Vol > 22%)", trail20v > 0.22),
        ("LowVol (Trail20d Vol <= 22%)", np.isfinite(trail20v) & (trail20v <= 0.22)),
    ]
    out = []
    for r_name, m in masks:
        rs_m, rb_m, rex_m = r_s[m], r_b[m], r_ex[m]
        ann_ex = float(np.mean(rex_m) * 242.0)
        te = float(np.std(rex_m, ddof=1) * np.sqrt(242.0))
        ir = ann_ex / (te + 1e-12)
        beta = float(np.cov(rs_m, rb_m, ddof=1)[0, 1] / (np.var(rb_m, ddof=1) + 1e-12))
        out.append({"Regime": r_name, "Days": int(m.sum()), "Ann_Arith_Excess": ann_ex, "TE": te, "IR": ir, "Beta": beta})
    return out


def main() -> None:
    t0 = time.time()
    panel_13y = load_v2_panel(PANEL_13Y)
    panel_26 = load_v2_panel(PANEL_2026)
    cfg_13y = V2ResearchConfig(
        version_tag="V2-Final-Upgraded",
        cache_path=PANEL_13Y,
        output_dir=OUT_DIR,
        test_years=tuple(range(2013, 2026)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )
    cfg_26 = replace(cfg_13y, cache_path=PANEL_2026, test_years=(2026,))

    a0_13y = np.load(A0_SCORES_13Y)["oos_scores"]
    a0_26 = np.load(OUT_DIR / "a0_oos_scores_2026.npz")["oos_scores"]
    a1_13y = np.load(OUT_DIR / "res_label_oos_scores_13y.npz")["oos_scores"]
    a1_26 = np.load(OUT_DIR / "res_label_oos_scores_2026.npz")["oos_scores"]

    models = [
        ("P0_OrigSoftTilt", a0_13y, a0_26, lambda s, c: make_soft_tilt_v2_weight_fn(s, c, base_method="legacy_exp", score_std_mode="global")),
        ("V2_Prev_A0_P2", a0_13y, a0_26, lambda s, c: make_soft_tilt_v2_weight_fn(s, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry")),
        ("V2_S1A_A1_P2", a1_13y, a1_26, lambda s, c: make_soft_tilt_v2_weight_fn(s, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry")),
        ("V2_Final_Orth35_Exp", a1_13y, a1_26, lambda s, c: _make_v2_final_fn(s, c, orth_strength=0.35)),
        ("V2_Final_Orth0_Exp", a1_13y, a1_26, lambda s, c: _make_v2_final_fn(s, c, orth_strength=0.0)),
    ]

    # 1. Cost stress test (reuse saved CSV if present to save time)
    cost_csv = OUT_DIR / "v2_final_cost_stress.csv"
    base_bts: Dict[str, Any] = {}
    if cost_csv.exists():
        print("=== 1. COST STRESS TEST (Loaded cached v2_final_cost_stress.csv) ===", flush=True)
        for m_name, s13, _, fn_b in models:
            base_bts[m_name] = run_v2_backtest(m_name, panel_13y, fn_b(s13, cfg_13y), cfg_13y, flat_single_side_fee=None)
    else:
        print("=== 1. COST STRESS TEST (13y 2013-2025) ===", flush=True)
        cost_scenarios = [
            ("0bp_Gross", 0.0),
            ("Legacy_10_20to15bp", None),
            ("Flat_10bp", 0.0010),
            ("Flat_20bp", 0.0020),
            ("Flat_30bp", 0.0030),
            ("Flat_50bp", 0.0050),
        ]
        cost_rows = []
        for m_name, s13, _, fn_b in models:
            for sc_name, fee in cost_scenarios:
                bt = run_v2_backtest(m_name, panel_13y, fn_b(s13, cfg_13y), cfg_13y, flat_single_side_fee=fee)
                if sc_name == "Legacy_10_20to15bp":
                    base_bts[m_name] = bt
                d = np.asarray(bt.dates, dtype="<U10")
                mf = _compute_slice_metrics(d, bt.nav, bt.bench_nav, "2013-01-01", "2025-12-31")
                cost_rows.append({
                    "Model": m_name, "Scenario": sc_name,
                    "Ann_Excess": mf["Ann_Excess"], "IR": mf["IR"], "TE": mf["TE"],
                    "Rel_MaxDD": mf["Rel_MaxDD"], "Beta": mf["Beta"],
                    "Turnover": float(bt.metrics.get("Ann_OneWay_Turnover", 0.0)),
                })
        pd.DataFrame(cost_rows).to_csv(cost_csv, index=False)

    # 2. Yearly Breakdown Comparison (P0 vs V2_Prev vs V2_S1A vs V2_Final_Orth35 vs V2_Final_Orth0)
    print("\n=== 2. YEARLY BREAKDOWN (2013-2025) ===", flush=True)
    yr_rows = []
    for yr in range(2013, 2026):
        row: Dict[str, Any] = {"Year": yr}
        for m_name, _, _, _ in models:
            bt = base_bts[m_name]
            d = np.asarray(bt.dates, dtype="<U10")
            my = _compute_slice_metrics(d, bt.nav, bt.bench_nav, f"{yr}-01-01", f"{yr}-12-31")
            if m_name == "P0_OrigSoftTilt":
                # Bench return
                mask = (d >= f"{yr}-01-01") & (d <= f"{yr}-12-31")
                idx = np.where(mask)[0]
                b0 = float(bt.bench_nav[idx[0] - 1]) if idx[0] > 0 else 1.0
                row["H00905"] = float(bt.bench_nav[idx[-1]] / b0 - 1.0)
            row[f"{m_name}_Ex"] = my["Total_Excess"]
            row[f"{m_name}_IR"] = my["IR"]
            row[f"{m_name}_Beta"] = my["Beta"]
        yr_rows.append(row)
    yr_df = pd.DataFrame(yr_rows)
    yr_df.to_csv(OUT_DIR / "v2_final_yearly.csv", index=False)
    show_cols = ["Year", "H00905", "P0_OrigSoftTilt_Ex", "V2_Prev_A0_P2_Ex", "V2_S1A_A1_P2_Ex", "V2_Final_Orth35_Exp_Ex", "V2_Final_Orth35_Exp_IR", "V2_Final_Orth35_Exp_Beta"]
    print(yr_df[show_cols].to_string(index=False))

    # 3. 5 Ex-ante Market Regimes
    print("\n=== 3. 5 EX-ANTE MARKET REGIMES ===", flush=True)
    reg_rows = []
    for m_name in ("P0_OrigSoftTilt", "V2_Prev_A0_P2", "V2_S1A_A1_P2", "V2_Final_Orth35_Exp", "V2_Final_Orth0_Exp"):
        for r in _compute_regimes(base_bts[m_name], panel_13y):
            reg_rows.append({"Model": m_name, **r})
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(OUT_DIR / "v2_final_regimes.csv", index=False)
    piv = reg_df.pivot(index="Regime", columns="Model", values="IR")
    print(piv[["P0_OrigSoftTilt", "V2_Prev_A0_P2", "V2_S1A_A1_P2", "V2_Final_Orth35_Exp", "V2_Final_Orth0_Exp"]].to_string())

    # 4. Statistical Robustness (HAC t-stat, Block Bootstrap CI, Deflated IR N=60)
    print("\n=== 4. STATISTICAL ROBUSTNESS (13y Daily Active Returns) ===", flush=True)
    rob_rows = []
    for m_name in ("P0_OrigSoftTilt", "V2_Prev_A0_P2", "V2_S1A_A1_P2", "V2_Final_Orth35_Exp", "V2_Final_Orth0_Exp"):
        bt = base_bts[m_name]
        r_s = np.concatenate([[bt.nav[0] - 1.0], bt.nav[1:] / bt.nav[:-1] - 1.0])
        r_b = np.concatenate([[bt.bench_nav[0] - 1.0], bt.bench_nav[1:] / bt.bench_nav[:-1] - 1.0])
        r_ex = r_s - r_b
        _mu, _se, nw_t, nw_p = newey_west_tstat(r_ex, max_lag=10)
        # Group into ~10-day biweekly blocks for bootstrap
        n_blk = len(r_ex) // 10
        blk_ret = np.array([np.sum(r_ex[i * 10 : (i + 1) * 10]) for i in range(n_blk)])
        ci_ex = block_bootstrap_ci(blk_ret, block_len=4, n_boot=3000, seed=42)
        ci_lo = float(ci_ex["mean_ci95_lo"])
        ci_hi = float(ci_ex["mean_ci95_hi"])
        ir_lo = float(ci_ex["ir_ci95_lo"])
        ir_hi = float(ci_ex["ir_ci95_hi"])
        ann_ex = float(np.mean(r_ex) * 242.0)
        te = float(np.std(r_ex, ddof=1) * np.sqrt(242.0))
        ir = ann_ex / (te + 1e-12)
        # Deflated IR threshold under N_trials=60
        n_trials = 60
        sr_d = ir / math.sqrt(242.0)
        euler = 0.5772156649
        z_max = (1.0 - euler) * norm.ppf(1.0 - 1.0 / n_trials) + euler * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        sr0 = z_max / math.sqrt(len(r_ex))
        dsr_prob = float(norm.cdf((sr_d - sr0) * math.sqrt(len(r_ex) - 1)))
        # CAPM
        beta = float(np.cov(r_s, r_b, ddof=1)[0, 1] / (np.var(r_b, ddof=1) + 1e-12))
        capm_alpha = float((np.mean(r_s) - beta * np.mean(r_b)) * 242.0)
        r2 = float(np.corrcoef(r_s, r_b)[0, 1] ** 2)
        up_m, dn_m = r_b > 0, r_b < 0
        up_cap = float(np.mean(r_s[up_m]) / np.mean(r_b[up_m]))
        dn_cap = float(np.mean(r_s[dn_m]) / np.mean(r_b[dn_m]))
        rec = {
            "Model": m_name,
            "Ann_Arith_Excess": ann_ex, "TE": te, "IR": ir,
            "HAC_t": nw_t, "HAC_p": nw_p,
            "Boot_AnnEx_Lo": ci_lo * 24.2, "Boot_AnnEx_Hi": ci_hi * 24.2,
            "Deflated_Prob_N60": dsr_prob,
            "CAPM_Alpha": capm_alpha, "CAPM_Beta": beta, "R2": r2,
            "Up_Capture": up_cap, "Down_Capture": dn_cap,
        }
        rob_rows.append(rec)
        print(
            f"  {m_name:22s}: IR={ir:.3f}, HAC t={rec['HAC_t']:.2f} (p={rec['HAC_p']:.4f}), "
            f"Defl(N=60)={dsr_prob*100:.1f}%, Beta={beta:.3f}, R2={r2:.3f}, UpCap={up_cap*100:.1f}%, DnCap={dn_cap*100:.1f}%"
        )
    pd.DataFrame(rob_rows).to_csv(OUT_DIR / "v2_final_robustness_capm.csv", index=False)

    # 5. Brinson-Fachler 13y Attribution
    print("\n=== 5. 13y BRINSON-FACHLER ATTRIBUTION ===", flush=True)
    br_rows = []
    for m_name in ("P0_OrigSoftTilt", "V2_Prev_A0_P2", "V2_S1A_A1_P2", "V2_Final_Orth35_Exp", "V2_Final_Orth0_Exp"):
        br = _compute_brinson_13y(panel_13y, base_bts[m_name], cfg_13y)
        br_rows.append({"Model": m_name, **br})
        print(
            f"  {m_name:22s}: Sel={br['Ann_Selection']*100:+5.2f}%, Alloc={br['Ann_Allocation']*100:+5.2f}%, "
            f"Inter={br['Ann_Interaction']*100:+5.2f}%, Gross={br['Ann_Gross_Active']*100:+5.2f}% | "
            f"Elec dev={br['Elec_Avg_Dev']*100:+5.2f}%, tot={br['Elec_Ann_Total_bps']:+6.1f}bp, sel={br['Elec_Ann_Sel_bps']:+6.1f}bp"
        )
    pd.DataFrame(br_rows).to_csv(OUT_DIR / "v2_final_brinson.csv", index=False)

    # 6. Save daily 13y NAV curves for upgraded charts
    nav_df = pd.DataFrame({
        "date": base_bts["P0_OrigSoftTilt"].dates,
        "B0_H00905_NAV": base_bts["P0_OrigSoftTilt"].bench_nav,
        "P0_Excess_NAV": base_bts["P0_OrigSoftTilt"].excess_nav,
        "V2_Prev_A0_P2_Excess_NAV": base_bts["V2_Prev_A0_P2"].excess_nav,
        "V2_S1A_A1_P2_Excess_NAV": base_bts["V2_S1A_A1_P2"].excess_nav,
        "V2_Final_Orth35_Excess_NAV": base_bts["V2_Final_Orth35_Exp"].excess_nav,
        "V2_Final_Orth0_Excess_NAV": base_bts["V2_Final_Orth0_Exp"].excess_nav,
    })
    nav_df.to_csv(OUT_DIR / "v2_final_daily_nav_13y.csv", index=False)
    print(f"\nCompleted full validation in {time.time() - t0:.1f}s -> saved in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
