"""TS-T11-03: Full-DEV Fundamental Prediction (H-T11-1, H-T11-2, H-T11-4), Exchange/Period/Format
Stability Breakdowns & Low-DoF Residualized Incremental Fusion Verification (2015-2021 DEV).

Evaluates strictly mature Walk-Forward (2016-2021) competing baselines B0-B6 on:
  - Track 1: Full-DEV Annual MD&A *Directional Lazy Prices* (~3,900 SSE+SZSE pairs)
  - Track 2: Full-DEV Boilerplate-Stripped SZSE IR PIT-History (~4,500 monthly nodes across .PDF/.DOCX/.DOC)
  - Track 3: Full-DEV Equity Incentive Binding KPI Hurdles (0.00 CU)

Strictly avoids TS-T10's high-DoF 17-feature Ridge overfitting trap by evaluating BOTH zero-shot theory factors
AND parsimonious 1-2 parameter Low-DoF residualized `B0 + alpha * z(LLM)` combinations!
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v3_t10_04_eval_pilots_and_fundamentals import (
    _eval_semantic_file,
    _firm_clustered_auc_ci,
    _firm_clustered_paired_ic_diff,
    _firm_clustered_spearman_ci,
    _load_embedding_aligned,
    _residualize_against_controls,
    _strict_mature_wf_predict_matrix,
    _strict_mature_wf_predict_numeric,
    _strict_mature_wf_predict_tfidf,
)
from tscs_alpha.v3.paths import (
    t11_colab_imported_dir,
    t11_colab_upload_dev_dir,
    t11_data_dir,
    t11_out_dir,
)


def _zscore_expanding_causal(vals: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Strictly causal expanding standardization using only prior calendar years (no future test-year leakage!)."""
    out = np.full(len(vals), np.nan, dtype=np.float64)
    for yr in sorted(set(years)):
        tr = (years < yr) & np.isfinite(vals)
        te = (years == yr) & np.isfinite(vals)
        if int(tr.sum()) >= 30:
            mu = float(np.mean(vals[tr]))
            sd = float(np.std(vals[tr]))
            out[te] = (vals[te] - mu) / max(sd, 1e-8)
        elif int(te.sum()) >= 10:
            # First warmup year only: raw bounded score
            out[te] = vals[te]
    return out


def _eval_full_track(
    track_name: str,
    df: pd.DataFrame,
    text_col: str,
    b0_cols: Sequence[str],
    b1_cols: Sequence[str],
    direct_signals: Dict[str, str],
    primary_llm_col: str,
    emb_bge: np.ndarray | None,
    targets: Sequence[Tuple[str, str, bool]],
    return_targets: Sequence[str],
    subgroups: Sequence[Tuple[str, pd.Series]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    firms = df["security_id"].astype(str).values
    years = df["pub_year"].astype(int).values
    ctrl_fin = ["b0_sq_rev_yoy", "b0_sq_deduct_np_yoy_scaled", "b0_log_float_mv", "b0_ir_count_180d"]
    ctrl_ret = ["b0_a1_score", "b0_log_float_mv", "b0_pre_ex_20d", "b0_pre_vol_20d", "b0_ir_count_180d"]

    res_rows: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []
    sub_rows: List[Dict[str, Any]] = []

    llm_raw = pd.to_numeric(df[primary_llm_col], errors="coerce").values.astype(np.float64)
    llm_z = _zscore_expanding_causal(llm_raw, years)

    for y_col, avail_col, is_bin in targets:
        y_arr = pd.to_numeric(df[y_col], errors="coerce").values.astype(np.float64)
        y_res = _residualize_against_controls(y_arr, df, ctrl_fin) if not is_bin else y_arr

        preds: Dict[str, np.ndarray] = {}
        preds["B0_Structured_PIT_Fin"] = _strict_mature_wf_predict_numeric(df, b0_cols, y_col, avail_col, alpha=20.0, is_binary=is_bin, min_train=80)
        preds["B1_Rule_Dict"] = _strict_mature_wf_predict_numeric(df, b1_cols, y_col, avail_col, alpha=15.0, is_binary=is_bin, min_train=80)
        preds["B2_TFIDF_WF"] = _strict_mature_wf_predict_tfidf(df, text_col, y_col, avail_col, alpha=20.0, is_binary=is_bin, min_train=80)
        if emb_bge is not None:
            preds["B3_BGEM3_WF"] = _strict_mature_wf_predict_matrix(df, emb_bge, y_col, avail_col, pca_dim=16, alpha=30.0, is_binary=is_bin, min_train=80)

        for sn, cn in direct_signals.items():
            if cn in df.columns:
                sv = pd.to_numeric(df[cn], errors="coerce").values.astype(np.float64)
                preds[sn] = -sv if is_bin else sv

        # Parsimonious Low-DoF Residualized Combination (1-param fixed blend `z(B0) + 0.25*z(LLM)`, ZERO 17-feature overfitting!)
        b0_z = _zscore_expanding_causal(preds["B0_Structured_PIT_Fin"], years)
        llm_dir = -llm_z if is_bin else llm_z
        preds["B6_LowDoF_B0_Plus_025_LLM"] = np.where(np.isfinite(b0_z) & np.isfinite(llm_dir), b0_z + 0.25 * llm_dir, b0_z)
        preds["B6_LowDoF_B0_Plus_015_LLM"] = np.where(np.isfinite(b0_z) & np.isfinite(llm_dir), b0_z + 0.15 * llm_dir, b0_z)
        # Also 2-feature mature WF (`B0_pred + primary_llm_col`)!
        preds["B6_LowDoF_B0_Plus_LLM_WF"] = _strict_mature_wf_predict_numeric(
            df, list(b0_cols) + [primary_llm_col], y_col, avail_col, alpha=20.0, is_binary=is_bin, min_train=80
        )

        # Evaluate strictly on 2016-2021 WF years for fair common comparison!
        wf_m = years >= 2016
        for mname, p_arr in preds.items():
            pw = p_arr[wf_m]; yw = y_arr[wf_m]; fw = firms[wf_m]
            if is_bin:
                st = _firm_clustered_auc_ci(pw, yw, fw, n_boot=1000)
                res_rows.append({
                    "track": track_name, "layer": "FUNDAMENTAL_PRIMARY_WF16_21", "target": y_col, "model": mname,
                    "metric": "ROC_AUC", "n": st["n"], "n_firms": int(df.loc[wf_m & np.isfinite(p_arr) & np.isfinite(y_arr), "security_id"].nunique()),
                    "value": st["auc"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "p_boot": np.nan,
                    "partial_ic_ctrl_b0": np.nan, "partial_p": np.nan,
                })
            else:
                st = _firm_clustered_spearman_ci(pw, yw, fw, n_boot=1000)
                p_res = _residualize_against_controls(pw, df.loc[wf_m].reset_index(drop=True), ctrl_fin)
                st_p = _firm_clustered_spearman_ci(p_res, y_res[wf_m], fw, n_boot=1000)
                res_rows.append({
                    "track": track_name, "layer": "FUNDAMENTAL_PRIMARY_WF16_21", "target": y_col, "model": mname,
                    "metric": "RankIC", "n": st["n"], "n_firms": st["n_firms"],
                    "value": st["rank_ic"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "p_boot": st["p_boot"],
                    "partial_ic_ctrl_b0": st_p["rank_ic"], "partial_p": st_p["p_boot"],
                })

        # Paired differences on EXACT common WF 2016-2021 sample!
        if not is_bin:
            cand_pairs = [
                ("B6_LowDoF_B0_Plus_025_LLM", "B0_Structured_PIT_Fin"),
                ("B6_LowDoF_B0_Plus_LLM_WF", "B0_Structured_PIT_Fin"),
                (list(direct_signals.keys())[0], "B1_Rule_Dict"),
                (list(direct_signals.keys())[0], "B2_TFIDF_WF"),
                (list(direct_signals.keys())[0], "B3_BGEM3_WF"),
            ]
            for ma, mb in cand_pairs:
                if ma in preds and mb in preds:
                    pr = _firm_clustered_paired_ic_diff(preds[ma][wf_m], preds[mb][wf_m], y_arr[wf_m], firms[wf_m], n_boot=1000)
                    pair_rows.append({"track": track_name, "target": y_col, "model_a": ma, "model_b": mb, **pr})

        # Subgroup stability (SSE vs SZSE, 2016-2018 vs 2019-2021, PDF vs DOCX vs DOC!)
        if y_col in ("f1_sq_rev_yoy", "f1_sq_deduct_np_yoy_scaled", "f2_sq_deduct_np_yoy_scaled"):
            sig0 = preds[list(direct_signals.keys())[0]]
            for sg_name, sg_mask in subgroups:
                m_sg = wf_m & sg_mask.values
                if int(m_sg.sum()) >= 30:
                    st_sg = _firm_clustered_spearman_ci(sig0[m_sg], y_arr[m_sg], firms[m_sg], n_boot=600)
                    p_res_sg = _residualize_against_controls(sig0[m_sg], df.loc[m_sg].reset_index(drop=True), ctrl_fin)
                    y_res_sg = _residualize_against_controls(y_arr[m_sg], df.loc[m_sg].reset_index(drop=True), ctrl_fin)
                    st_sgp = _firm_clustered_spearman_ci(p_res_sg, y_res_sg, firms[m_sg], n_boot=600)
                    sub_rows.append({
                        "track": track_name, "subgroup": sg_name, "target": y_col, "signal": list(direct_signals.keys())[0],
                        **st_sg, "partial_ic": st_sgp["rank_ic"], "partial_p": st_sgp["p_boot"],
                    })

    # Exploratory Return Layer (WF 2016-2021, strictly <= 2021-12-31, controlling for Frozen A1 + Controls!)
    wf_m = years >= 2016
    for r_col in return_targets:
        r_arr = pd.to_numeric(df[r_col], errors="coerce").values.astype(np.float64)
        r_res = _residualize_against_controls(r_arr[wf_m], df.loc[wf_m].reset_index(drop=True), ctrl_ret)
        cands = {"Frozen_A1_Score": pd.to_numeric(df["b0_a1_score"], errors="coerce").values.astype(np.float64)}
        if "rule_net_score" in df.columns:
            cands["B1_Rule_NetScore"] = pd.to_numeric(df["rule_net_score"], errors="coerce").values.astype(np.float64)
        if "novel_sent_ratio" in df.columns:
            cands["B1_Raw_LazyPrices_NegNovel"] = -pd.to_numeric(df["novel_sent_ratio"], errors="coerce").values.astype(np.float64)
        for sn, cn in direct_signals.items():
            if cn in df.columns:
                cands[sn] = pd.to_numeric(df[cn], errors="coerce").values.astype(np.float64)

        for mname, s_arr in cands.items():
            st = _firm_clustered_spearman_ci(s_arr[wf_m], r_arr[wf_m], firms[wf_m], n_boot=1000)
            s_res = _residualize_against_controls(s_arr[wf_m], df.loc[wf_m].reset_index(drop=True), ctrl_ret)
            st_p = _firm_clustered_spearman_ci(s_res, r_res, firms[wf_m], n_boot=1000)
            res_rows.append({
                "track": track_name, "layer": "EXPLORATORY_RETURN_WF16_21", "target": r_col, "model": mname,
                "metric": "RankIC", "n": st["n"], "n_firms": st["n_firms"],
                "value": st["rank_ic"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "p_boot": st["p_boot"],
                "partial_ic_ctrl_b0": st_p["rank_ic"], "partial_p": st_p["p_boot"],
            })

    return res_rows, pair_rows, sub_rows


def main() -> None:
    mst_dir = t11_data_dir("masters")
    up_dir = t11_colab_upload_dev_dir()
    imp_dir = t11_colab_imported_dir()
    out_dir = t11_out_dir("fundamentals")

    print("[TS-T11-03 1/4] Loading Full-DEV Master Tables & Validating Colab LLM Outputs...", flush=True)
    df_mda = pd.read_parquet(mst_dir / "t11_mda_master_dev.parquet")
    df_ir = pd.read_parquet(mst_dir / "t11_ir_master_dev.parquet")
    df_eq = pd.read_parquet(mst_dir / "t11_eq_master_dev.parquet")

    sem_summaries = []
    mda_pred = imp_dir / "llm" / "t11_full_dev_mda_qwen3_8b.jsonl"
    ir_pred = imp_dir / "llm" / "t11_full_dev_ir_qwen3_8b.jsonl"
    if mda_pred.exists():
        s_m, df_fm = _eval_semantic_file(mda_pred, up_dir / "t11_full_dev_mda.jsonl", "PILOT_C", "pair_id", "novel_excerpt", "T11_FullDEV_MDA_Qwen3_8B")
        sem_summaries.append(s_m)
        df_mda = df_mda.merge(df_fm, on="pair_id", how="left")
        # Composite zero-shot MD&A directional score (equal blend of score + growth driver + risk headwind)
        df_mda["neg_novel_sent_ratio"] = -pd.to_numeric(df_mda["novel_sent_ratio"], errors="coerce")
        df_mda["llm_mda_composite"] = (
            df_mda["llm_dir_lazy_score"].fillna(0.0)
            + 0.5 * df_mda["llm_new_growth_driver_strength"].fillna(0.0)
            + 0.5 * df_mda["llm_new_risk_or_headwind_severity"].fillna(0.0)
        )
        df_mda.loc[df_mda["llm_dir_lazy_score"].isna(), "llm_mda_composite"] = np.nan

    if ir_pred.exists():
        ir_src_j = up_dir / "t11_full_dev_ir_hist_45d.jsonl"
        if not ir_src_j.exists():
            ir_src_j = up_dir / "t11_full_dev_ir_hist.jsonl"
        s_i, df_fi = _eval_semantic_file(ir_pred, ir_src_j, "PILOT_B", "document_id", "text_excerpt", "T11_FullDEV_IR_Hist_Qwen3_8B")
        sem_summaries.append(s_i)
        df_ir = df_ir.merge(df_fi, on="document_id", how="inner")
        df_ir["llm_neg_evasiveness"] = -pd.to_numeric(df_ir["llm_management_evasiveness"], errors="coerce")
        df_ir["llm_ir_composite"] = (
            0.5 * df_ir["llm_forward_outlook_score"].fillna(0.0)
            + 0.5 * df_ir["llm_h_n1_spec_weighted_fwd"].fillna(0.0)
            + 0.25 * df_ir["llm_incremental_delta"].fillna(0.0)
        )
        df_ir.loc[df_ir["llm_forward_outlook_score"].isna(), "llm_ir_composite"] = np.nan

    df_mda.to_parquet(mst_dir / "t11_mda_enriched_dev.parquet", index=False)
    df_ir.to_parquet(mst_dir / "t11_ir_enriched_dev.parquet", index=False)
    pd.DataFrame(sem_summaries).to_csv(out_dir / "t11_full_dev_semantic_quality.csv", index=False)

    # Check TS-T10 Case 4 remediation live on sz.002073 2016-11 (post-boilerplate-stripping)!
    c4_check = df_ir[(df_ir["security_id"] == "sz.002073") & (df_ir["pub_date"].astype(str).str.startswith("2016-11"))]
    c4_info = c4_check[["document_id", "pub_date", "llm_forward_outlook_score", "llm_h_n1_spec_weighted_fwd", "llm_management_evasiveness", "rule_net_score"]].to_dict(orient="records") if len(c4_check) else []

    print("[TS-T11-03 2/4] Loading Full-DEV BAAI/bge-m3 Embeddings...", flush=True)
    emb_dir = imp_dir / "embeddings"
    mda_bge = _load_embedding_aligned(emb_dir / "bge_m3_t11_mda", df_mda["pair_id"])
    ir_bge = _load_embedding_aligned(emb_dir / "bge_m3_t11_ir", df_ir["document_id"])

    b0_cols = ["b0_sq_rev_yoy", "b0_sq_deduct_np_yoy_scaled", "b0_sq_gm_yoy_chg", "b0_ttm_roe", "b0_accruals_ttm", "b0_ocf_to_np_ttm", "b0_log_float_mv", "b0_ir_count_180d"]
    mda_b1 = ["jaccard_sim", "novel_sent_ratio", "deleted_sent_ratio", "curr_outlook_tokens"]
    ir_b1 = ["rule_net_score", "fwd_sentence_share", "boilerplate_hits", "n_qa_turns", "n_quant_mentions"]
    fun_targets = [
        ("f1_sq_rev_yoy", "f1_label_available_at", False),
        ("f1_sq_deduct_np_yoy_scaled", "f1_label_available_at", False),
        ("f1_sq_gm_yoy_chg", "f1_label_available_at", False),
        ("f1_downside_risk", "f1_label_available_at", True),
        ("f2_sq_deduct_np_yoy_scaled", "f2_label_available_at", False),
    ]
    ret_targets = ["post_ex_5d", "post_ex_20d", "post_ex_60d"]

    all_res, all_pairs, all_sub = [], [], []

    print("[TS-T11-03 3/4] Running Track 1 (Full-DEV MD&A) & Track 2 (Full-DEV IR PIT-History) B0-B6 Benchmarks...", flush=True)
    mda_sgs = [
        ("Exchange_SH_SSE", df_mda["exchange"] == "SH"),
        ("Exchange_SZ_SZSE", df_mda["exchange"] == "SZ"),
        ("Period_2016_2018", df_mda["pub_year"].isin([2016, 2017, 2018])),
        ("Period_2019_2021", df_mda["pub_year"].isin([2019, 2020, 2021])),
    ]
    rm, pm, sm = _eval_full_track(
        "T11_TRACK1_FULL_DEV_MDA", df_mda, "novel_excerpt", b0_cols, mda_b1,
        {
            "B4a_LLM_DirLazy_Score": "llm_dir_lazy_score",
            "B4b_LLM_MDA_Composite": "llm_mda_composite",
            "B4c_LLM_GrowthDriver": "llm_new_growth_driver_strength",
            "B4d_LLM_RiskHeadwind": "llm_new_risk_or_headwind_severity",
            "B1_Raw_LazyPrices_NegNovel": "neg_novel_sent_ratio",
        },
        "llm_mda_composite", mda_bge, fun_targets, ret_targets, mda_sgs,
    )
    all_res.extend(rm); all_pairs.extend(pm); all_sub.extend(sm)

    ir_sgs = [
        ("Has_PIT_History", df_ir["has_pit_prior_ir"] == True),
        ("No_PIT_History_FirstDoc", df_ir["has_pit_prior_ir"] == False),
        ("Period_2016_2018", df_ir["pub_year"].isin([2016, 2017, 2018])),
        ("Period_2019_2021", df_ir["pub_year"].isin([2019, 2020, 2021])),
        ("Format_PDF", df_ir["parse_method"] == "pymupdf"),
        ("Format_DOCX", df_ir["parse_method"] == "ooxml_docx"),
        ("Format_Legacy_DOC", df_ir["parse_method"] == "ole2_doc_utf16"),
    ]
    ri, pi, si = _eval_full_track(
        "T11_TRACK2_FULL_DEV_IR_HIST", df_ir, "text_excerpt", b0_cols, ir_b1,
        {
            "B5a_LLM_Hist_FwdScore": "llm_forward_outlook_score",
            "B5b_LLM_Hist_HN1": "llm_h_n1_spec_weighted_fwd",
            "B5c_LLM_IR_Composite": "llm_ir_composite",
            "B5d_LLM_IncrDelta": "llm_incremental_delta",
            "B5e_LLM_NegEvasiveness": "llm_neg_evasiveness",
        },
        "llm_ir_composite", ir_bge, fun_targets, ret_targets, ir_sgs,
    )
    all_res.extend(ri); all_pairs.extend(pi); all_sub.extend(si)

    # Track 3: Open B5 Equity Incentive Binding KPI Hurdles (H-T11-4, 0.00 CU!)
    print("[TS-T11-03 4/4] Evaluating Track 3 Open B5 Equity Incentive KPIs & Saving Results...", flush=True)
    eq_eval = []
    if len(df_eq) >= 20 and "max_kpi_growth_pct" in df_eq.columns:
        f_eq = df_eq["security_id"].astype(str).values
        x_eq = pd.to_numeric(df_eq["max_kpi_growth_pct"], errors="coerce").values.astype(np.float64)
        for tc in ("f1_sq_rev_yoy", "f1_sq_deduct_np_yoy_scaled", "f2_sq_deduct_np_yoy_scaled", "post_ex_20d", "post_ex_60d"):
            st = _firm_clustered_spearman_ci(x_eq, pd.to_numeric(df_eq[tc], errors="coerce").values.astype(np.float64), f_eq, n_boot=800)
            eq_eval.append({"target": tc, **st})

    pd.DataFrame(all_res).to_csv(out_dir / "t11_full_dev_benchmarks_b0_b6.csv", index=False)
    pd.DataFrame(all_pairs).to_csv(out_dir / "t11_full_dev_paired_ci.csv", index=False)
    pd.DataFrame(all_sub).to_csv(out_dir / "t11_full_dev_subgroup_stability.csv", index=False)
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_WF_2016_2021_ONLY",
        "semantic_quality": sem_summaries,
        "case4_remediation_check_002073": c4_info,
        "track3_equity_incentive_kpi_eval": eq_eval,
    }
    (out_dir / "t11_full_dev_fundamentals_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
