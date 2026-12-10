"""Step V2-05: 13-Year Single-Factor Research, Neutralization, Fama-MacBeth & Alpha Style Decomposition."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from tscs_alpha.v2 import V2ResearchConfig, get_oos_rebalance_indices_v2, load_v2_panel
from tscs_alpha.v2.factors import (
    compute_correlation_and_vif,
    compute_horizon_return_matrix,
    evaluate_single_factor,
    extract_interpretable_factors,
    newey_west_tstat,
    neutralize_cross_section,
    run_fama_macbeth,
)


def main() -> None:
    t0 = time.time()
    ext_dir = PROJECT_ROOT / "data" / "v2_extended"
    b_ext_dir = PROJECT_ROOT / "outputs" / "v2_research" / "b_extended"
    out_dir = PROJECT_ROOT / "outputs" / "v2_research" / "t03_factors"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = V2ResearchConfig(
        version_tag="TS-T03-Factors",
        source_data_dir=ext_dir,
        industry_map_path=ext_dir / "reference" / "industry_map_pit.parquet",
        cache_path=b_ext_dir / "panel_extended_2009_2025.npz",
        output_dir=out_dir,
        max_signal_date="2025-12-31",
        test_years=tuple(range(2013, 2026)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )

    panel = load_v2_panel(cfg.cache_path)
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)
    print(f"[T03-Factors] Loaded 13y panel: {len(rebal_indices)} biweekly OOS periods", flush=True)

    factors = extract_interpretable_factors(panel, cfg)
    h_rets = {
        1: compute_horizon_return_matrix(panel, 1),
        2: panel.y_raw.astype(np.float64),
        4: compute_horizon_return_matrix(panel, 4),
    }

    # 1. Single-factor evaluation (direction locked strictly on DEV 2013-2021)
    summary_rows: List[Dict[str, object]] = []
    decay_rows: List[Dict[str, object]] = []
    period_frames: List[pd.DataFrame] = []
    directions: Dict[str, float] = {}

    for fname, fmat in factors.items():
        s_rows, pdf, d_rows = evaluate_single_factor(
            factor_name=fname,
            factor_mat=fmat,
            panel=panel,
            rebal_indices=rebal_indices,
            dev_years=cfg.dev_years,
            confirm_years=cfg.confirm_years,
            horizon_returns=h_rets,
        )
        summary_rows.extend(s_rows)
        decay_rows.extend(d_rows)
        period_frames.append(pdf)
        directions[fname] = float(s_rows[0]["Direction"]) if s_rows else 1.0

    df_sum = pd.DataFrame(summary_rows)
    df_decay = pd.DataFrame(decay_rows)
    df_all_p = pd.concat(period_frames, ignore_index=True)

    df_yearly = (
        df_all_p.groupby(["Factor", "Year"], as_index=False)
        .agg(
            Direction=("Direction", "first"),
            Periods=("RankIC", "count"),
            RankIC=("RankIC", "mean"),
            Q5_minus_Q1=("Q5_minus_Q1", "mean"),
        )
    )
    df_sum.to_csv(out_dir / "single_factor_summary_full.csv", index=False)
    df_decay.to_csv(out_dir / "single_factor_decay.csv", index=False)
    df_yearly.to_csv(out_dir / "single_factor_yearly_ic.csv", index=False)

    # 2. Neutralization comparison (Raw vs Ind-Neutral vs Size-Neutral vs Double-Neutral)
    size_mat = factors["log_float_mv"]
    neut_rows: List[Dict[str, object]] = []
    for fname, fmat in factors.items():
        sgn = directions[fname]
        mat_ind = np.full_like(fmat, np.nan)
        mat_size = np.full_like(fmat, np.nan)
        mat_dbl = np.full_like(fmat, np.nan)

        for k in rebal_indices:
            vm = panel.valid_mask[k]
            ind_row = panel.industry_id[k]
            mat_ind[k] = neutralize_cross_section(fmat[k], vm, industry_id=ind_row, size_vals=None)
            if fname != "log_float_mv":
                mat_size[k] = neutralize_cross_section(fmat[k], vm, industry_id=None, size_vals=size_mat[k])
                mat_dbl[k] = neutralize_cross_section(fmat[k], vm, industry_id=ind_row, size_vals=size_mat[k])

        variants = [("Raw", fmat), ("Ind_Neutral", mat_ind)]
        if fname != "log_float_mv":
            variants.extend([("Size_Neutral", mat_size), ("Ind_Size_Neutral", mat_dbl)])

        for vname, vmat in variants:
            s_rows, _, _ = evaluate_single_factor(
                factor_name=fname,
                factor_mat=vmat,
                panel=panel,
                rebal_indices=rebal_indices,
                dev_years=cfg.dev_years,
                confirm_years=cfg.confirm_years,
                fixed_direction=sgn,
            )
            for r in s_rows:
                r["Neutralization"] = vname
                neut_rows.append(r)

    df_neut = pd.DataFrame(neut_rows)
    df_neut.to_csv(out_dir / "single_factor_neutralized.csv", index=False)

    # 3. Correlation Matrix & VIF (collinearity / redundancy)
    corr_df, vif_df = compute_correlation_and_vif(factors, panel, rebal_indices, directions=directions)
    corr_df.to_csv(out_dir / "factor_corr_matrix.csv")
    vif_df.to_csv(out_dir / "factor_vif.csv", index=False)

    # 4. Fama-MacBeth Multivariate Regressions (Full, DEV, CONFIRM)
    fm_frames = []
    for sp_name, yr_set in [
        ("Full_13y", set(str(y) for y in cfg.test_years)),
        ("DEV_2013_2021", set(str(y) for y in cfg.dev_years)),
        ("CONFIRM_2022_2025", set(str(y) for y in cfg.confirm_years)),
    ]:
        sub_idx = np.array([k for k in rebal_indices if str(panel.signal_dates[k])[:4] in yr_set], dtype=np.int64)
        fm = run_fama_macbeth(factors, panel, sub_idx, directions=directions, include_industry_dummies=True)
        fm["Split"] = sp_name
        fm_frames.append(fm)
    df_fm = pd.concat(fm_frames, ignore_index=True)
    df_fm.to_csv(out_dir / "fama_macbeth_hac.csv", index=False)

    # 5. Alpha Style & Residual Decomposition on B-Extended M5_TSCSNet
    oos_p = b_ext_dir / "oos_scores_b_extended.npz"
    if oos_p.exists():
        m5_scores = np.load(oos_p)["M5_TSCSNet"].astype(np.float64)
        decomp_rows: List[Dict[str, object]] = []

        # Factor correlations with M5_TSCSNet score
        for fname, fmat in factors.items():
            sgn = directions[fname]
            corrs = []
            for k in rebal_indices:
                m = panel.valid_mask[k] & np.isfinite(m5_scores[k]) & np.isfinite(fmat[k])
                if int(m.sum()) >= 50:
                    corrs.append(float(spearmanr(m5_scores[k, m], fmat[k, m] * sgn).statistic))
            mu_c, _, t_c, _ = newey_west_tstat(np.array(corrs), max_lag=3)
            decomp_rows.append({
                "Metric": "Score_Corr_With_AlignedFactor",
                "Factor": fname,
                "Direction": sgn,
                "Value": mu_c,
                "HAC_t": t_c,
            })

        # Linear R2 of M5_TSCSNet scores on all 15 factors + industry, plus residualized score RankIC
        f_names = list(factors.keys())
        r2_factors_only, r2_with_ind, raw_ic_l, resid_ic_l = [], [], [], []
        for k in rebal_indices:
            m = panel.label_valid[k] & np.isfinite(m5_scores[k])
            for fn in f_names:
                m &= np.isfinite(factors[fn][k])
            n = int(m.sum())
            if n < 80:
                continue
            y_s = m5_scores[k, m]
            y_ret = panel.y_raw[k, m].astype(np.float64)
            fcols = [factors[fn][k, m] for fn in f_names]
            Xf = np.column_stack([np.ones(n)] + fcols)
            bf, *_ = np.linalg.lstsq(Xf, y_s, rcond=None)
            r2_f = 1.0 - np.sum((y_s - Xf @ bf) ** 2) / (np.sum((y_s - y_s.mean()) ** 2) + 1e-12)
            r2_factors_only.append(float(r2_f))

            inds = panel.industry_id[k, m]
            uniq = np.unique(inds[inds >= 0])
            icols = [(inds == u).astype(np.float64) for u in uniq[1:]] if len(uniq) > 1 else []
            Xall = np.column_stack([np.ones(n)] + fcols + icols)
            ba, *_ = np.linalg.lstsq(Xall, y_s, rcond=None)
            resid_s = y_s - Xall @ ba
            r2_a = 1.0 - np.sum(resid_s ** 2) / (np.sum((y_s - y_s.mean()) ** 2) + 1e-12)
            r2_with_ind.append(float(r2_a))

            raw_ic_l.append(float(spearmanr(y_s, y_ret).statistic))
            resid_ic_l.append(float(spearmanr(resid_s, y_ret).statistic))

        for mname, arr in [
            ("R2_Scores_On_15Factors", r2_factors_only),
            ("R2_Scores_On_15Factors_Plus_Ind", r2_with_ind),
            ("M5_Raw_Score_RankIC", raw_ic_l),
            ("M5_Factor_Ind_Residual_RankIC", resid_ic_l),
        ]:
            mu, _, t_v, p_v = newey_west_tstat(np.array(arr), max_lag=3)
            decomp_rows.append({"Metric": mname, "Factor": "ALL_15_PLUS_IND", "Direction": 1.0, "Value": mu, "HAC_t": t_v})

        pd.DataFrame(decomp_rows).to_csv(out_dir / "alpha_style_decomposition_b_extended.csv", index=False)

    print(f"\n=== TS-T03 Factor Research Complete ({time.time() - t0:.1f}s) ===")
    print("Top Full_13y Factors by |RankICIR_Ann|:")
    sub_full = df_sum[df_sum["Split"] == "Full_13y"].sort_values("RankICIR_Ann", ascending=False)
    print(sub_full[["Factor", "Direction", "RankIC", "RankICIR_Ann", "HAC_t", "IC_WinRate", "Q5_minus_Q1", "Monotonicity_Rho", "Q5_OneWay_Turnover"]].to_string(index=False))


if __name__ == "__main__":
    main()
