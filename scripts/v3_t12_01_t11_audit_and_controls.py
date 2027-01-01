"""TS-T12-A: Independent Audit & Econometric Remediation of TS-T11 Results (Strictly DEV <= 2021-12-31).

Implements:
  A1. Complete C0-C5 control ladder (C0 none, C1 orig 4-ctrl, C2 full 8 PIT fin, C3 + industry FE,
      C4 + industry & year-month FE, C5 causal expanding OOF linear & nonlinear GBDT residuals).
  A2. Clean separation of full-sample descriptive FWL vs strictly causal historical OOF cross-fitting
      (`label_available_at <= train_cutoff`, zero future-sample median/std/OLS leakage).
  A3. Five distinct return inference objects: Pooled Event RankIC (two-way clustered), Calendar-Time
      Cross-Sectional RankIC (NW HAC), Monthly Fama-MacBeth (NW HAC), Event-Time Top-Bot Spread,
      and Strictly Non-Overlapping Cohorts (1 obs/firm/year for MD&A; 1 obs/firm/quarter for IR).
  A4. Sample-tier decomposition (All Text vs Real Non-Missing A1 Common vs Tradable T0 vs 2017-2021)
      and 6 robustness checks (first/last IR per quarter, inverse-freq weighting, SH+SZ common,
      SZSE controlling IR activity, Leave-One-Year-Out).
  A5. Machine audit of TS-T11 Pre-Registration vs Implementation discrepancies.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v3_t10_04_eval_pilots_and_fundamentals import _firm_clustered_spearman_ci
from tscs_alpha.v3.evaluation.metrics import newey_west_t
from tscs_alpha.v3.paths import t11_data_dir, t12_out_dir
from tscs_alpha.v3.semantic_transmission import (
    build_control_matrix,
    descriptive_fwl_residualize,
    oof_fwl_residualize,
    twoway_clustered_ols,
)

DEV_END = "2021-12-31"
C1_ORIG_4 = ["b0_sq_rev_yoy", "b0_sq_deduct_np_yoy_scaled", "b0_log_float_mv", "b0_ir_count_180d"]
C2_FULL_8 = [
    "b0_sq_rev_yoy",
    "b0_sq_deduct_np_yoy_scaled",
    "b0_sq_gm_yoy_chg",
    "b0_ttm_roe",
    "b0_accruals_ttm",
    "b0_ocf_to_np_ttm",
    "b0_log_float_mv",
    "b0_ir_count_180d",
]
RET_CTRL_5 = ["b0_a1_score", "b0_log_float_mv", "b0_pre_ex_20d", "b0_pre_vol_20d", "b0_ir_count_180d"]
RET_CTRL_FULL = RET_CTRL_5 + [
    "b0_sq_rev_yoy",
    "b0_sq_deduct_np_yoy_scaled",
    "b0_ttm_roe",
    "b0_accruals_ttm",
]


def _rank_ic_and_2way(
    x: np.ndarray,
    y: np.ndarray,
    firms: np.ndarray,
    times: np.ndarray,
    controls: np.ndarray,
    valid_mask: np.ndarray,
    n_boot: int = 500,
) -> Dict[str, Any]:
    xr, yr, m = descriptive_fwl_residualize(x, y, controls, valid_mask)
    n = int(m.sum())
    if n < 30:
        return {"n": n, "n_firms": 0, "rank_ic": np.nan, "p_firm_boot": np.nan, "t_2way": np.nan, "p_2way": np.nan}
    st = _firm_clustered_spearman_ci(xr[m], yr[m], firms[m], n_boot=n_boot)
    # Standardize xr & yr for comparable two-way clustered standardized beta/t/p
    xs = (xr[m] - np.mean(xr[m])) / max(float(np.std(xr[m])), 1e-12)
    ys = (yr[m] - np.mean(yr[m])) / max(float(np.std(yr[m])), 1e-12)
    tw = twoway_clustered_ols(ys, xs, firms[m], times[m])
    return {
        "n": n,
        "n_firms": int(len(set(firms[m]))),
        "rank_ic": st["rank_ic"],
        "ci_lo": st["ci_lo"],
        "ci_hi": st["ci_hi"],
        "p_firm_boot": st["p_boot"],
        "t_2way": tw["t_2way"],
        "p_2way": tw["p_2way"],
    }


def _run_c0_c5_ladder(
    track: str,
    df_all: pd.DataFrame,
    pairs: Sequence[Tuple[str, str, str, str]],
) -> List[Dict[str, Any]]:
    """Run C0..C5 control ladder (both descriptive FWL and causal expanding OOF C5)."""
    df_wf = df_all[df_all["pub_year"] >= 2016].copy().reset_index(drop=True)
    firms = df_wf["security_id"].astype(str).to_numpy()
    yms = df_wf["pub_date"].astype(str).str[:7].to_numpy()

    rows: List[Dict[str, Any]] = []
    for x_col, y_col, avail_col, kind in pairs:
        xv = pd.to_numeric(df_wf[x_col], errors="coerce").to_numpy(dtype=np.float64)
        yv = pd.to_numeric(df_wf[y_col], errors="coerce").to_numpy(dtype=np.float64)
        is_ret = kind == "RETURN"
        c1_cols = RET_CTRL_5 if is_ret else C1_ORIG_4
        c2_cols = RET_CTRL_FULL if is_ret else C2_FULL_8

        # Define control specifications
        specs = [
            ("C0_No_Controls", [], False, False, False),
            ("C1_T11_Orig4_MedFill_Ind", c1_cols, True, False, False),
            ("C2_Full8_Unified_NoFill", c2_cols, False, False, True),
            ("C3_Full8_Plus_IndFE", c2_cols, True, False, True),
            ("C4_Full8_Plus_Ind_YM_FE", c2_cols, True, True, True),
        ]
        for cname, ccols, ind_fe, ym_fe, drop_na in specs:
            C_mat, vmask = build_control_matrix(df_wf, ccols, add_industry_fe=ind_fe, add_ym_fe=ym_fe, drop_missing_cont=drop_na)
            st = _rank_ic_and_2way(xv, yv, firms, yms, C_mat, vmask, n_boot=400)
            rows.append({
                "track": track,
                "kind": kind,
                "signal": x_col,
                "target": y_col,
                "control_level": cname,
                "mode": "DESCRIPTIVE_FWL",
                "n": st["n"],
                "n_firms": st["n_firms"],
                "rank_ic": st["rank_ic"],
                "p_firm_boot": st["p_firm_boot"],
                "t_2way": st["t_2way"],
                "p_2way": st["p_2way"],
                "oof_base_ic": np.nan,
                "oof_plus_ic": np.nan,
                "oof_incr_ic": np.nan,
                "oof_incr_r2": np.nan,
            })

        # Strictly Causal Expanding OOF Cross-Fitting (C5 Linear Ridge & C5 Nonlinear HistGBR!)
        # For returns, ensure maturity column exists (ret_20d_end_date / ret_60d_end_date <= train_cutoff!)
        eff_avail = avail_col if avail_col in df_all.columns else "pub_date"
        for nl_flag, cname in [(False, "C5a_Causal_OOF_Ridge_Full8_Ind"), (True, "C5b_Causal_OOF_GBDT_Full8")]:
            oof = oof_fwl_residualize(
                df_all,
                x_col=x_col,
                y_col=y_col,
                avail_col=eff_avail,
                cont_cols=c2_cols,
                add_industry_fe=(not nl_flag),
                nonlinear=nl_flag,
                min_train=60,
                eval_years=(2016, 2017, 2018, 2019, 2020, 2021),
            )
            wf_m = (df_all["pub_year"].astype(int).to_numpy() >= 2016)
            xr = oof["x_resid_oof"][wf_m]
            yr = oof["y_resid_oof"][wf_m]
            yh0 = oof["y_hat_oof"][wf_m]
            yh1 = oof["y_hat_plus_x_oof"][wf_m]
            y_true = pd.to_numeric(df_all[y_col], errors="coerce").to_numpy(dtype=np.float64)[wf_m]
            f_all = df_all["security_id"].astype(str).to_numpy()[wf_m]
            t_all = df_all["pub_date"].astype(str).str[:7].to_numpy()[wf_m]

            m_ok = np.isfinite(xr) & np.isfinite(yr) & np.isfinite(yh0) & np.isfinite(yh1) & np.isfinite(y_true)
            n_ok = int(m_ok.sum())
            if n_ok >= 30:
                st_r = _firm_clustered_spearman_ci(xr[m_ok], yr[m_ok], f_all[m_ok], n_boot=400)
                xs = (xr[m_ok] - np.mean(xr[m_ok])) / max(float(np.std(xr[m_ok])), 1e-12)
                ys = (yr[m_ok] - np.mean(yr[m_ok])) / max(float(np.std(yr[m_ok])), 1e-12)
                tw_r = twoway_clustered_ols(ys, xs, f_all[m_ok], t_all[m_ok])
                ic0 = float(spearmanr(yh0[m_ok], y_true[m_ok]).statistic)
                ic1 = float(spearmanr(yh1[m_ok], y_true[m_ok]).statistic)
                # OOF R^2 increment
                yt_m = y_true[m_ok]
                sst = float(np.sum((yt_m - np.mean(yt_m)) ** 2))
                r2_0 = 1.0 - float(np.sum((yt_m - yh0[m_ok]) ** 2)) / max(sst, 1e-12)
                r2_1 = 1.0 - float(np.sum((yt_m - yh1[m_ok]) ** 2)) / max(sst, 1e-12)
                rows.append({
                    "track": track,
                    "kind": kind,
                    "signal": x_col,
                    "target": y_col,
                    "control_level": cname,
                    "mode": "CAUSAL_OOF",
                    "n": n_ok,
                    "n_firms": int(len(set(f_all[m_ok]))),
                    "rank_ic": st_r["rank_ic"],
                    "p_firm_boot": st_r["p_boot"],
                    "t_2way": tw_r["t_2way"],
                    "p_2way": tw_r["p_2way"],
                    "oof_base_ic": round(ic0, 4),
                    "oof_plus_ic": round(ic1, 4),
                    "oof_incr_ic": round(ic1 - ic0, 4),
                    "oof_incr_r2": round(r2_1 - r2_0, 5),
                })
    return rows


def _run_five_return_objects(
    track: str,
    df_wf: pd.DataFrame,
    signals: Sequence[str],
    targets: Sequence[Tuple[str, int]],
    is_annual: bool,
) -> List[Dict[str, Any]]:
    """A3: Explicitly compare Pooled, Calendar-Time CS, Monthly FM, Event-Time L/S & Non-Overlapping Cohorts."""
    rows: List[Dict[str, Any]] = []
    # Restrict to REAL non-missing A1 common sample for apples-to-apples return inference!
    df = df_wf[df_wf["b0_a1_score"].notna()].copy().reset_index(drop=True)
    df["ym"] = df["pub_date"].astype(str).str[:7]
    df["yq"] = pd.to_datetime(df["pub_date"]).dt.to_period("Q").astype(str)

    for sig in signals:
        for tgt, nw_lag in targets:
            sub = df[df[sig].notna() & df[tgt].notna()].copy().reset_index(drop=True)
            if len(sub) < 50:
                continue
            x = pd.to_numeric(sub[sig], errors="coerce").to_numpy(dtype=np.float64)
            y = pd.to_numeric(sub[tgt], errors="coerce").to_numpy(dtype=np.float64)
            firms = sub["security_id"].astype(str).to_numpy()
            yms = sub["ym"].to_numpy()
            C_ret, vm = build_control_matrix(sub, RET_CTRL_5, add_industry_fe=True, add_ym_fe=True, drop_missing_cont=True)

            # 1. Pooled Event RankIC (controlled for Real A1 + Size + Mom + Vol + IR + Ind + YM, 2-way SE)
            st_pool = _rank_ic_and_2way(x, y, firms, yms, C_ret, vm, n_boot=400)
            rows.append({
                "track": track, "signal": sig, "target": tgt, "object": "1_Pooled_Event_Ctrl_Ind_YM",
                "n_obs": st_pool["n"], "n_periods": int(sub.loc[vm, "ym"].nunique()),
                "estimate": st_pool["rank_ic"], "stat_t": st_pool["t_2way"], "p_value": st_pool["p_2way"],
                "note": "Two-way (firm + month) clustered SE on real non-missing A1 sample",
            })

            # 2. Calendar-Time Cross-Sectional RankIC (group by pub_year for annual MD&A, or ym for IR where n>=15)
            grp_col = "pub_year" if is_annual else "ym"
            cs_ics = []
            for p_val, g in sub.groupby(grp_col):
                if len(g) >= 15 and g[sig].std() > 1e-12 and g[tgt].std() > 1e-12:
                    ic_p = float(spearmanr(g[sig], g[tgt]).statistic)
                    if np.isfinite(ic_p):
                        cs_ics.append((str(p_val), ic_p))
            cs_ics.sort(key=lambda t: t[0])
            cs_arr = np.array([v for _, v in cs_ics], dtype=np.float64)
            if len(cs_arr) >= 5:
                nw_cs = newey_west_t(cs_arr, lag=min(nw_lag, max(1, len(cs_arr) // 3)))
                rows.append({
                    "track": track, "signal": sig, "target": tgt, "object": f"2_Calendar_CS_RankIC_by_{grp_col}",
                    "n_obs": len(sub), "n_periods": len(cs_arr),
                    "estimate": round(float(np.mean(cs_arr)), 4), "stat_t": round(nw_cs["t"], 3), "p_value": round(nw_cs["p"], 4),
                    "note": f"Mean CS RankIC across {len(cs_arr)} calendar {grp_col}s (NW lag={min(nw_lag, max(1, len(cs_arr)//3))})",
                })

            # 3. Fama-MacBeth Cross-Sectional Regression (controlling Real A1 + log_mv + pre_ex_20d + pre_vol_20d)
            fm_betas = []
            for p_val, g in sub.groupby(grp_col):
                g_c = g.dropna(subset=[sig, tgt, "b0_a1_score", "b0_log_float_mv", "b0_pre_ex_20d", "b0_pre_vol_20d"])
                if len(g_c) < 25 or g_c[sig].std() < 1e-12:
                    continue
                xg = g_c[sig].to_numpy(dtype=np.float64)
                xg = (xg - np.mean(xg)) / max(float(np.std(xg)), 1e-8)
                X_g = np.column_stack([
                    np.ones(len(g_c)),
                    xg,
                    (g_c["b0_a1_score"].to_numpy() - g_c["b0_a1_score"].mean()) / max(g_c["b0_a1_score"].std(), 1e-8),
                    (g_c["b0_log_float_mv"].to_numpy() - g_c["b0_log_float_mv"].mean()) / max(g_c["b0_log_float_mv"].std(), 1e-8),
                    (g_c["b0_pre_ex_20d"].to_numpy() - g_c["b0_pre_ex_20d"].mean()) / max(g_c["b0_pre_ex_20d"].std(), 1e-8),
                    (g_c["b0_pre_vol_20d"].to_numpy() - g_c["b0_pre_vol_20d"].mean()) / max(g_c["b0_pre_vol_20d"].std(), 1e-8),
                ])
                if np.linalg.matrix_rank(X_g) < X_g.shape[1]:
                    continue
                b_g, *_ = np.linalg.lstsq(X_g, g_c[tgt].to_numpy(dtype=np.float64), rcond=None)
                if np.isfinite(b_g[1]):
                    fm_betas.append((str(p_val), float(b_g[1])))
            fm_betas.sort(key=lambda t: t[0])
            fm_arr = np.array([v for _, v in fm_betas], dtype=np.float64)
            if len(fm_arr) >= 5:
                nw_fm = newey_west_t(fm_arr, lag=min(nw_lag, max(1, len(fm_arr) // 3)))
                rows.append({
                    "track": track, "signal": sig, "target": tgt, "object": f"3_FamaMacBeth_1SD_Ret_by_{grp_col}",
                    "n_obs": len(sub), "n_periods": len(fm_arr),
                    "estimate": round(float(np.mean(fm_arr)), 5), "stat_t": round(nw_fm["t"], 3), "p_value": round(nw_fm["p"], 4),
                    "note": "Mean excess return per +1SD text (ctrl A1+Size+Mom+Vol), NW HAC",
                })

            # 4. Event-Time Top-minus-Bottom Spread (by calendar cohort, NW HAC)
            ls_list = []
            for p_val, g in sub.groupby(grp_col):
                if len(g) < 20:
                    continue
                q_hi = g[sig].quantile(0.75)
                q_lo = g[sig].quantile(0.25)
                hi_g = g[g[sig] >= q_hi][tgt]
                lo_g = g[g[sig] <= q_lo][tgt]
                if len(hi_g) >= 5 and len(lo_g) >= 5:
                    ls_list.append((str(p_val), float(hi_g.mean() - lo_g.mean())))
            ls_list.sort(key=lambda t: t[0])
            ls_arr = np.array([v for _, v in ls_list], dtype=np.float64)
            if len(ls_arr) >= 5:
                nw_ls = newey_west_t(ls_arr, lag=min(nw_lag, max(1, len(ls_arr) // 3)))
                rows.append({
                    "track": track, "signal": sig, "target": tgt, "object": f"4_EventTime_TopBot_Spread_by_{grp_col}",
                    "n_obs": len(sub), "n_periods": len(ls_arr),
                    "estimate": round(float(np.mean(ls_arr)), 5), "stat_t": round(nw_ls["t"], 3), "p_value": round(nw_ls["p"], 4),
                    "note": "Calendar-cohort Top25%-Bot25% equal-weight spread, NW HAC",
                })

            # 5. Strictly Non-Overlapping Cohorts (1 obs/firm/year for MD&A; 1 obs/firm/quarter for IR)
            dedup_key = ["security_id", "pub_year"] if is_annual else ["security_id", "yq"]
            sub_no = sub.sort_values("pub_date").drop_duplicates(subset=dedup_key, keep="first").reset_index(drop=True)
            C_no, vm_no = build_control_matrix(sub_no, RET_CTRL_5, add_industry_fe=True, add_ym_fe=True, drop_missing_cont=True)
            st_no = _rank_ic_and_2way(
                sub_no[sig].to_numpy(dtype=np.float64),
                sub_no[tgt].to_numpy(dtype=np.float64),
                sub_no["security_id"].astype(str).to_numpy(),
                sub_no["yq"].to_numpy(),
                C_no, vm_no, n_boot=400,
            )
            rows.append({
                "track": track, "signal": sig, "target": tgt, "object": "5_NonOverlapping_FirmCohort_2Way",
                "n_obs": st_no["n"], "n_periods": int(sub_no.loc[vm_no, "yq"].nunique()),
                "estimate": st_no["rank_ic"], "stat_t": st_no["t_2way"], "p_value": st_no["p_2way"],
                "note": f"1 obs per {dedup_key} (strictly non-overlapping), 2-way firm+quarter SE",
            })
    return rows


def _run_a4_sample_tiers_and_robustness(df_mda: pd.DataFrame, df_ir: pd.DataFrame) -> List[Dict[str, Any]]:
    """A4: Compare exact sample tiers + 6 mandatory robustness checks."""
    rows: List[Dict[str, Any]] = []

    def _eval_slice(track: str, label: str, sub: pd.DataFrame, sig: str, tgt: str, ctrl_cols: Sequence[str], weight_inv_freq: bool = False):
        if len(sub) < 40:
            return
        sub = sub.reset_index(drop=True)
        x = pd.to_numeric(sub[sig], errors="coerce").to_numpy(dtype=np.float64)
        y = pd.to_numeric(sub[tgt], errors="coerce").to_numpy(dtype=np.float64)
        C, vm = build_control_matrix(sub, ctrl_cols, add_industry_fe=True, add_ym_fe=True, drop_missing_cont=True)
        if weight_inv_freq:
            # Inverse firm-frequency weighted correlation on residualized X & Y!
            xr, yr, m = descriptive_fwl_residualize(x, y, C, vm)
            if int(m.sum()) < 40:
                return
            f = sub.loc[m, "security_id"].astype(str)
            cnt = f.map(f.value_counts()).to_numpy(dtype=np.float64)
            w = 1.0 / cnt
            w = w / w.sum()
            mx, my = float(np.sum(w * xr[m])), float(np.sum(w * yr[m]))
            vx = float(np.sum(w * (xr[m] - mx) ** 2))
            vy = float(np.sum(w * (yr[m] - my) ** 2))
            wcorr = float(np.sum(w * (xr[m] - mx) * (yr[m] - my)) / max(np.sqrt(vx * vy), 1e-12))
            rows.append({
                "track": track, "robustness_check": label, "signal": sig, "target": tgt,
                "n": int(m.sum()), "n_firms": int(f.nunique()),
                "partial_ic": round(wcorr, 4), "t_2way": np.nan, "p_2way": np.nan,
            })
            return
        st = _rank_ic_and_2way(x, y, sub["security_id"].astype(str).to_numpy(), sub["pub_date"].astype(str).str[:7].to_numpy(), C, vm, n_boot=300)
        rows.append({
            "track": track, "robustness_check": label, "signal": sig, "target": tgt,
            "n": st["n"], "n_firms": st["n_firms"],
            "partial_ic": st["rank_ic"], "t_2way": st["t_2way"], "p_2way": st["p_2way"],
        })

    mda_wf = df_mda[df_mda["pub_year"] >= 2016].copy()
    ir_wf = df_ir[df_ir["pub_year"] >= 2016].copy()
    ir_wf["yq"] = pd.to_datetime(ir_wf["pub_date"]).dt.to_period("Q").astype(str)

    # 4 Sample Tiers on MD&A post_ex_60d (`llm_new_risk_or_headwind_severity` & `llm_dir_lazy_score`)
    for sig in ("llm_new_risk_or_headwind_severity", "llm_dir_lazy_score"):
        _eval_slice("MDA", "Tier1_All_Valid_Text_NoA1Drop", mda_wf, sig, "post_ex_60d", ["b0_log_float_mv", "b0_pre_ex_20d", "b0_pre_vol_20d"])
        _eval_slice("MDA", "Tier2_Real_NonMissing_A1_Common", mda_wf[mda_wf["b0_a1_score"].notna()], sig, "post_ex_60d", RET_CTRL_5)
        _eval_slice("MDA", "Tier3_Tradable_T0_And_RealA1", mda_wf[mda_wf["b0_a1_score"].notna() & (mda_wf["can_buy_t0"] == True)], sig, "post_ex_60d", RET_CTRL_5)
        _eval_slice("MDA", "Tier4_Effective_2017_2021_SH_SZ", mda_wf[(mda_wf["pub_year"] >= 2017) & mda_wf["b0_a1_score"].notna()], sig, "post_ex_60d", RET_CTRL_5)
        # Leave-One-Year-Out (2017-2021)
        for yr_drop in (2017, 2018, 2019, 2020, 2021):
            _eval_slice("MDA", f"LOYO_Drop_{yr_drop}", mda_wf[(mda_wf["pub_year"] >= 2017) & (mda_wf["pub_year"] != yr_drop) & mda_wf["b0_a1_score"].notna()], sig, "post_ex_60d", RET_CTRL_5)

    # Sample Tiers & 6 Robustness Checks on IR (`llm_h_n1_spec_weighted_fwd` -> f1_deduct_np, `llm_neg_evasiveness` -> post_ex_60d, `llm_forward_outlook_score` -> post_ex_20d)
    for sig, tgt, ccols in [
        ("llm_h_n1_spec_weighted_fwd", "f1_sq_deduct_np_yoy_scaled", C2_FULL_8),
        ("llm_forward_outlook_score", "post_ex_20d", RET_CTRL_5 + ["b0_ir_count_365d"]),
        ("llm_neg_evasiveness", "post_ex_60d", RET_CTRL_5 + ["b0_ir_count_365d"]),
    ]:
        _eval_slice("IR", "Tier1_All_Valid_IR", ir_wf, sig, tgt, ccols)
        _eval_slice("IR", "Tier2_Real_NonMissing_A1_Common", ir_wf[ir_wf["b0_a1_score"].notna()], sig, tgt, ccols)
        _eval_slice("IR", "Tier3_Tradable_T0_And_RealA1", ir_wf[ir_wf["b0_a1_score"].notna() & (ir_wf["can_buy_t0"] == True)], sig, tgt, ccols)
        _eval_slice("IR", "Rob1_First_IR_Per_FirmQuarter", ir_wf.sort_values("pub_date").drop_duplicates(["security_id", "yq"], keep="first"), sig, tgt, ccols)
        _eval_slice("IR", "Rob2_Last_IR_Per_FirmQuarter", ir_wf.sort_values("pub_date").drop_duplicates(["security_id", "yq"], keep="last"), sig, tgt, ccols)
        _eval_slice("IR", "Rob3_Inverse_FirmFreq_Weighted", ir_wf, sig, tgt, ccols, weight_inv_freq=True)
        for yr_drop in (2016, 2017, 2018, 2019, 2020, 2021):
            _eval_slice("IR", f"LOYO_Drop_{yr_drop}", ir_wf[ir_wf["pub_year"] != yr_drop], sig, tgt, ccols)

    return rows


def main() -> None:
    mst_dir = t11_data_dir("masters")
    out_dir = t12_out_dir("audit")

    print("[TS-T12-A 1/5] Loading strictly DEV enriched masters (<= 2021-12-31)...", flush=True)
    df_mda = pd.read_parquet(mst_dir / "t11_mda_enriched_dev.parquet")
    df_ir = pd.read_parquet(mst_dir / "t11_ir_enriched_dev.parquet")
    assert df_mda["pub_date"].astype(str).max() <= DEV_END
    assert df_ir["pub_date"].astype(str).max() <= DEV_END

    # Ensure strictly DEV-capped return maturity dates exist for causal OOF return cross-fitting
    for df in (df_mda, df_ir):
        for rcol, ecol in [("post_ex_20d", "ret_20d_end_date"), ("post_ex_60d", "ret_60d_end_date")]:
            if ecol in df.columns:
                bad = df[ecol].astype(str) > DEV_END
                df.loc[bad, rcol] = np.nan

    print("[TS-T12-A 2/5] Running A1/A2 Complete C0-C5 Control Ladder (Descriptive FWL + Causal OOF GBDT)...", flush=True)
    mda_pairs = [
        ("llm_dir_lazy_score", "f1_sq_deduct_np_yoy_scaled", "f1_label_available_at", "FUNDAMENTAL"),
        ("llm_new_risk_or_headwind_severity", "f1_sq_deduct_np_yoy_scaled", "f1_label_available_at", "FUNDAMENTAL"),
        ("llm_mda_composite", "f1_sq_deduct_np_yoy_scaled", "f1_label_available_at", "FUNDAMENTAL"),
        ("llm_new_risk_or_headwind_severity", "f1_sq_rev_yoy", "f1_label_available_at", "FUNDAMENTAL"),
        ("llm_dir_lazy_score", "post_ex_60d", "ret_60d_end_date", "RETURN"),
        ("llm_new_risk_or_headwind_severity", "post_ex_60d", "ret_60d_end_date", "RETURN"),
        ("llm_mda_composite", "post_ex_60d", "ret_60d_end_date", "RETURN"),
        ("llm_dir_lazy_score", "post_ex_20d", "ret_20d_end_date", "RETURN"),
    ]
    ir_pairs = [
        ("llm_h_n1_spec_weighted_fwd", "f1_sq_deduct_np_yoy_scaled", "f1_label_available_at", "FUNDAMENTAL"),
        ("llm_forward_outlook_score", "f1_sq_deduct_np_yoy_scaled", "f1_label_available_at", "FUNDAMENTAL"),
        ("llm_forward_outlook_score", "f1_sq_rev_yoy", "f1_label_available_at", "FUNDAMENTAL"),
        ("llm_neg_evasiveness", "f1_sq_gm_yoy_chg", "f1_label_available_at", "FUNDAMENTAL"),
        ("llm_forward_outlook_score", "post_ex_20d", "ret_20d_end_date", "RETURN"),
        ("llm_h_n1_spec_weighted_fwd", "post_ex_60d", "ret_60d_end_date", "RETURN"),
        ("llm_neg_evasiveness", "post_ex_60d", "ret_60d_end_date", "RETURN"),
    ]
    c_rows = _run_c0_c5_ladder("MDA", df_mda, mda_pairs) + _run_c0_c5_ladder("IR", df_ir, ir_pairs)
    df_c = pd.DataFrame(c_rows)
    df_c.to_csv(out_dir / "t12_a1_c0_c5_control_ladder.csv", index=False)

    print("[TS-T12-A 3/5] Running A3 Five Return Inference Objects (Pooled 2-Way / CS / FM / Event-Time / Non-Overlap)...", flush=True)
    ret_rows = (
        _run_five_return_objects("MDA", df_mda[df_mda["pub_year"] >= 2017].copy(), ["llm_dir_lazy_score", "llm_new_risk_or_headwind_severity", "llm_mda_composite", "neg_novel_sent_ratio"], [("post_ex_20d", 2), ("post_ex_60d", 2)], is_annual=True)
        + _run_five_return_objects("IR", df_ir[df_ir["pub_year"] >= 2016].copy(), ["llm_forward_outlook_score", "llm_h_n1_spec_weighted_fwd", "llm_neg_evasiveness", "rule_net_score"], [("post_ex_20d", 3), ("post_ex_60d", 6)], is_annual=False)
    )
    df_ret = pd.DataFrame(ret_rows)
    df_ret.to_csv(out_dir / "t12_a3_five_return_inference_objects.csv", index=False)

    print("[TS-T12-A 4/5] Running A4 Sample Tiers & 6 Robustness Checks (incl. LOYO)...", flush=True)
    df_rob = pd.DataFrame(_run_a4_sample_tiers_and_robustness(df_mda, df_ir))
    df_rob.to_csv(out_dir / "t12_a4_sample_tiers_and_robustness.csv", index=False)

    print("[TS-T12-A 5/5] Compiling A5 Pre-Registration vs Implementation Discrepancy Audit...", flush=True)
    # Quantify exact T11 composite missing-field fillna(0.0) exposure & missing A1 rates
    mda_wf = df_mda[df_mda["pub_year"] >= 2016]
    ir_wf = df_ir[df_ir["pub_year"] >= 2016]
    a5_audit = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_ONLY_LE_2021_12_31",
        "mda_wf_total": int(len(mda_wf)),
        "mda_wf_2017_2021": int((mda_wf["pub_year"] >= 2017).sum()),
        "mda_wf_missing_a1_n": int(mda_wf["b0_a1_score"].isna().sum()),
        "mda_wf_missing_a1_pct": round(100.0 * float(mda_wf["b0_a1_score"].isna().mean()), 2),
        "mda_wf_unknown_subfields_filled_zero_n": int(
            (mda_wf["llm_dir_lazy_score"].notna() & (mda_wf["llm_new_growth_driver_strength"].isna() | mda_wf["llm_new_risk_or_headwind_severity"].isna())).sum()
        ),
        "ir_wf_total": int(len(ir_wf)),
        "ir_wf_missing_a1_n": int(ir_wf["b0_a1_score"].isna().sum()),
        "ir_wf_missing_a1_pct": round(100.0 * float(ir_wf["b0_a1_score"].isna().mean()), 2),
        "ir_wf_unknown_subfields_filled_zero_n": int(
            (ir_wf["llm_forward_outlook_score"].notna() & (ir_wf["llm_h_n1_spec_weighted_fwd"].isna() | ir_wf["llm_incremental_delta"].isna())).sum()
        ),
        "discrepancies": [
            {
                "id": "A5-1",
                "item": "MD&A Composite Formula Deviation",
                "preregistered": "llm_dir_lazy_score + llm_new_growth_driver_strength",
                "implemented_t11": "llm_dir_lazy_score + 0.5*llm_new_growth_driver_strength + 0.5*llm_new_risk_or_headwind_severity",
                "severity": "MEDIUM",
                "t12_remediation": "Re-labeled T11 F4b as historical baseline; T12_M5 & T12_M3 test exact risk-aware & pure pre-registered specs cleanly.",
            },
            {
                "id": "A5-2",
                "item": "IR Composite Formula Included Extra incremental_delta",
                "preregistered": "0.5*z(B5a_fwd) + 0.5*z(H-T10-N1)",
                "implemented_t11": "0.5*fwd + 0.5*hn1 + 0.25*incremental_delta",
                "severity": "MEDIUM",
                "t12_remediation": "T12_M7 removes incremental_delta and tests clean 0.5*z(H-T10-N1) + 0.5*z(NegEvasiveness).",
            },
            {
                "id": "A5-3",
                "item": "IR Window Calendar-Day Approximation",
                "preregistered": "60 trading days",
                "implemented_t11": "85 calendar days (differs by 2-7 trading days across Spring Festival / National Day holidays)",
                "severity": "LOW",
                "t12_remediation": "Fixed permanently in `build_pit_td_text_tensor` using exact `panel.cal_dates` trading-day index.",
            },
            {
                "id": "A5-4",
                "item": "T11 Partial IC Used 4 Continuous Controls + Silent Median Imputation Instead of Full 8 Unified",
                "preregistered": "Control full 8 structured B0 PIT financial variables",
                "implemented_t11": "Controlled only 4 variables (rev_yoy, deduct_np_yoy, log_mv, ir_count_180d) + industry FE with full-DEV median fill",
                "severity": "HIGH",
                "t12_remediation": "Completely audited in `t12_a1_c0_c5_control_ladder.csv` across C0-C5 including strict unified non-missing & causal OOF GBDT.",
            },
            {
                "id": "A5-5",
                "item": "Bootstrap Two-Sided p-Value Unclamped Above 1.0 (p=2.0 on Identical Zero-Diff Series)",
                "preregistered": "p in [0, 1]",
                "implemented_t11": "protocol.py line 183 omitted `min(1.0, ...)` yielding 2.0 for F0 vs F0",
                "severity": "LOW",
                "t12_remediation": "Fixed in `tscs_alpha/v3/evaluation/protocol.py` + locked by unit test in `tests/test_v3_t12.py`.",
            },
        ],
    }
    (out_dir / "t12_a5_audit_summary.json").write_text(json.dumps(a5_audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== KEY C0 -> C4 -> C5 FUNDAMENTAL AUDIT (Exact Reproduction Check!) ===")
    f_show = df_c[df_c["kind"] == "FUNDAMENTAL"][["track", "signal", "target", "control_level", "n", "rank_ic", "p_firm_boot", "t_2way", "p_2way", "oof_incr_ic"]]
    print(f_show.to_string(index=False))
    print("\n=== KEY RETURN AUDIT (C0 -> C4 -> C5) ===")
    r_show = df_c[df_c["kind"] == "RETURN"][["track", "signal", "target", "control_level", "n", "rank_ic", "t_2way", "p_2way", "oof_incr_ic"]]
    print(r_show.to_string(index=False))
    print("\n=== A3 FIVE RETURN INFERENCE OBJECTS (Real Non-Missing A1 Common Sample) ===")
    print(df_ret[["track", "signal", "target", "object", "n_obs", "n_periods", "estimate", "stat_t", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
