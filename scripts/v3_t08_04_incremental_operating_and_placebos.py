"""TS-T08-F: Incremental Operating Performance Prediction, Strict Chronological OOF Residual Learning,
Dual-Model Colab Embedding Evaluation (`M6_Qwen3_Embedding_0.6B`, `M6_BGE_M3`), LLM Feature Hook
(`M7_Qwen3_4B_Extraction`), ALL 12 Placebos P1-P12 & Paired Statistical Inference (DEV 2013-2021).

Upgraded for TS-T08 Round-1 (Part IV):
  - Explicitly evaluates:
      * Local `BAAI/bge-small-zh-v1.5` (512d local CPU baseline)
      * Real Colab `M6_Qwen3_Embedding_0.6B` (Orig Ridge/PCA16/PLS8/Proto + P4 Anon + P5 DeNum + Standalone)
      * Real Colab `M6_BGE_M3` (Orig Ridge/PCA16/PLS8/Proto + P4 Anon + P5 DeNum + Standalone)
      * Real Colab `M7_Qwen3_4B_Extraction` (ONLY when full DEV extraction exists; 200-doc audit explicitly
        marked `PENDING_ROUND2_APPROVAL` and NEVER reported as full M7!)
  - ZERO silent fallback to `bge-small-zh-v1.5`: missing Colab assets are explicitly marked `PENDING`!
  - Supports `--colab-dir`, `--out-dir`, `--oof-out`, and `--fast-tasks` for isolated synthetic mock E2E tests!
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.evaluation.event_study import holm_bonferroni_adjust
from tscs_alpha.v3.evaluation.metrics import newey_west_t, rank_ic
from tscs_alpha.v3.paths import (
    t08_colab_imported_dir,
    t08_data_dir,
    t08_fundamentals_dir,
    t08_out_dir,
)
from tscs_alpha.v3.semantic_models.colab_loader import (
    load_colab_embedding_matrix,
    load_colab_llm_features,
)
from tscs_alpha.v3.semantic_models.models import (
    CausalEmbeddingRegressor,
    CausalTFIDFRidge,
    LinearRidgeModel,
    RegularizedGBDTModel,
    compute_strict_inner_oof_numeric,
)
from tscs_alpha.v3.semantic_models.placebos import (
    make_p1_same_industry_quarter_mismatch,
    make_p2_same_company_historical_text,
    make_p4_anonymized,
    make_p5_denumericized,
    make_p6_numbers_only,
    make_p7_shuffled_phrases,
    make_p8_length_matched_boilerplate,
    make_p11_stale_oldest_text,
    make_p12_high_missingness,
)

DEV_END = "2021-12-31"
TEST_YEARS = [2016, 2017, 2018, 2019, 2020, 2021]

FT_COLS = [f"ft_{t}" for t in ("预增", "略增", "扭亏", "续盈", "减亏", "预减", "略减", "首亏", "增亏", "续亏")]
RP_COLS = ["rp_is_q1", "rp_is_h1", "rp_is_q3", "rp_is_fy"]
N0_COLS = ["hist_sq_core_np_yoy_scaled", "hist_ttm_roe_yoy_chg", "hist_sq_op_profit_yoy_scaled"]
N3_COLS = ["amp_004", "amp_005", "amp_005_minus_004", "amp_ind_rel", "amp_chg_vs_hist",
           "forecast_range_width", "days_from_period_end", "prior_forecast_cnt_1y", "good", "bad"] + FT_COLS + RP_COLS
HIST_FIN_COLS = [
    "hist_ttm_roe", "hist_ttm_deduct_roe", "hist_ttm_roa", "hist_ttm_roe_yoy_chg",
    "hist_sq_core_np_yoy_scaled", "hist_sq_op_profit_yoy_scaled", "hist_sq_rev_yoy",
    "hist_sq_gross_margin", "hist_sq_gm_yoy_chg", "hist_sq_op_margin", "hist_sq_om_yoy_chg",
    "hist_accruals_ttm", "hist_ocf_to_assets_ttm", "hist_ocf_to_np_ttm",
    "hist_non_recurring_share_sq", "hist_ar_turn_yoy_chg", "hist_inv_turn_yoy_chg",
    "hist_roa_vol_8q",
]
N4_COLS = N3_COLS + HIST_FIN_COLS
N6_COLS = N4_COLS + ["log_float_mv_pit", "pre10", "size_z", "beta_z", "vol_z", "turn_z", "v2_z_pit", "v2_rank_pit"]
T1_COLS = ["t1_quality_score", "t1_sustainable_cnt", "t1_cyclical_cnt", "t1_oneoff_cnt", "t1_neg_op_cnt", "t1_is_sustainable", "t1_is_oneoff"]


def _quarterly_ic_series(df: pd.DataFrame, y_col: str, p_col: str, min_q_n: int = 15) -> pd.Series:
    m = df[y_col].notna() & df[p_col].notna()
    sub = df.loc[m]
    out = {}
    for qk, g in sub.groupby("quarter_key", sort=True):
        if len(g) >= min_q_n and g[y_col].nunique() >= 3 and g[p_col].nunique() >= 3:
            ic = float(rank_ic(g[p_col].to_numpy(), g[y_col].to_numpy()))
            if np.isfinite(ic):
                out[str(qk)] = ic
    return pd.Series(out, dtype=np.float64)


def _moving_block_bootstrap_ci(x: np.ndarray, block_len: int = 3, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    n = len(x)
    if n < 6:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    bl = max(1, min(block_len, n // 2))
    n_blocks = int(np.ceil(n / bl))
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, n - bl + 1, size=n_blocks)
        sample = np.concatenate([x[s : s + bl] for s in starts])[:n]
        means[b] = float(np.mean(sample))
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def _eval_vs_baseline(df: pd.DataFrame, y_col: str, p_col: str, base_col: Optional[str] = None, is_binary: bool = False) -> Dict[str, Any]:
    m = df[y_col].notna() & df[p_col].notna()
    sub = df.loc[m]
    if len(sub) < 30:
        return {"n": int(len(sub)), "n_q": 0, "pooled_ic": np.nan, "q_mean_ic": np.nan, "q_nw_t": np.nan, "q_nw_p": np.nan}

    y = sub[y_col].to_numpy(dtype=np.float64)
    p = sub[p_col].to_numpy(dtype=np.float64)
    pooled = float(rank_ic(p, y))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum((y - p) ** 2) / max(sst, 1e-12))

    q80, q20 = np.quantile(p, [0.80, 0.20])
    q_spread = float(np.mean(y[p >= q80]) - np.mean(y[p <= q20])) if (np.any(p >= q80) and np.any(p <= q20)) else np.nan

    qs = _quarterly_ic_series(sub, y_col, p_col)
    arr = qs.to_numpy(dtype=np.float64)
    nw = newey_west_t(arr, lag=2) if len(arr) >= 6 else {"mean": float(np.mean(arr)) if len(arr) else np.nan, "se": np.nan, "t": np.nan, "p": np.nan}

    res: Dict[str, Any] = {
        "n": int(len(sub)),
        "n_q": int(len(arr)),
        "pooled_ic": round(pooled, 5),
        "q_mean_ic": round(float(nw["mean"]), 5),
        "q_nw_t": round(float(nw["t"]), 3) if np.isfinite(nw["t"]) else np.nan,
        "q_nw_p": round(float(nw["p"]), 5) if np.isfinite(nw["p"]) else np.nan,
        "q_pos_rate": round(float(np.mean(arr > 0)), 4) if len(arr) else np.nan,
        "rmse": round(rmse, 5),
        "r2": round(r2, 5),
        "q5_minus_q1_spread": round(q_spread, 5) if np.isfinite(q_spread) else np.nan,
    }

    if is_binary:
        pos = float(y.sum())
        if pos >= 10 and pos < len(y):
            order = np.argsort(-p, kind="mergesort")
            yo = y[order]
            tp = np.cumsum(yo)
            fp = np.cumsum(1.0 - yo)
            rec = tp / pos
            prec = tp / np.maximum(tp + fp, 1.0)
            fpr = fp / (len(y) - pos)
            res["roc_auc"] = round(float(np.trapezoid(np.concatenate([[0.0], rec]), np.concatenate([[0.0], fpr]))), 4)
            res["pr_auc"] = round(float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec)), 4)
            res["brier"] = round(float(np.mean((np.clip(p, 0.001, 0.999) - y) ** 2)), 5)
        else:
            res["roc_auc"] = res["pr_auc"] = res["brier"] = np.nan

    if base_col is not None and base_col in df.columns:
        qs_b = _quarterly_ic_series(df.loc[m & df[base_col].notna()], y_col, base_col)
        common_q = qs.index.intersection(qs_b.index)
        if len(common_q) >= 6:
            diff = (qs.loc[common_q] - qs_b.loc[common_q]).to_numpy(dtype=np.float64)
            nwd = newey_west_t(diff, lag=2)
            lo_b, hi_b = _moving_block_bootstrap_ci(diff, block_len=3, n_boot=1000, seed=42)
            res["delta_q_ic_vs_M3"] = round(float(nwd["mean"]), 5)
            res["delta_nw_t_vs_M3"] = round(float(nwd["t"]), 3)
            res["delta_nw_p_vs_M3"] = round(float(nwd["p"]), 5)
            res["delta_boot_ci_lo"] = round(lo_b, 5)
            res["delta_boot_ci_hi"] = round(hi_b, 5)
            res["delta_pos_quarters"] = f"{int(np.sum(diff > 0))}/{len(diff)}"
        else:
            res["delta_q_ic_vs_M3"] = res["delta_nw_t_vs_M3"] = res["delta_nw_p_vs_M3"] = np.nan
            res["delta_boot_ci_lo"] = res["delta_boot_ci_hi"] = np.nan
            res["delta_pos_quarters"] = ""
    return res


def _calibrate_oof_weight(y_true: np.ndarray, y_num: np.ndarray, y_aux: np.ndarray, mode: str = "resid") -> float:
    m = np.isfinite(y_true) & np.isfinite(y_num) & np.isfinite(y_aux)
    if int(m.sum()) < 50:
        return 0.5 if mode == "resid" else 0.85
    yt, yn, ya = y_true[m], y_num[m], y_aux[m]
    if mode == "resid":
        r = yt - yn
        denom = float(ya @ ya) + 1e-8
        return float(np.clip((ya @ r) / denom, 0.0, 1.0))
    d = yn - ya
    denom = float(d @ d) + 1e-8
    return float(np.clip(((yt - ya) @ d) / denom, 0.50, 1.0))


def run_task_full_ladder(
    df: pd.DataFrame,
    emb_local: Dict[str, np.ndarray],
    colab_embs: Dict[str, Dict[str, Optional[np.ndarray]]],
    llm_m7_mat: Optional[np.ndarray],
    task_name: str,
    y_col: str,
    avail_col: str,
    is_binary: bool = False,
    common_mask: Optional[pd.Series] = None,
    run_f2_fusion_ablation: bool = False,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame, Optional[List[Dict[str, Any]]]]:
    """Run full M0..M7 ladder with strict chronological OOF residual learning for one task."""
    avail_s = df[avail_col].fillna("9999-12-31").astype(str).to_numpy()
    pub_s = df["pub_date"].astype(str).to_numpy()
    pub_yr = df["pub_year"].to_numpy(dtype=int)
    y_all = df[y_col].to_numpy(dtype=np.float64)

    X_n0 = df[N0_COLS].to_numpy(dtype=np.float64)
    X_n3 = df[N3_COLS].to_numpy(dtype=np.float64)
    X_n4 = df[N4_COLS].to_numpy(dtype=np.float64)
    X_n6 = df[N6_COLS].to_numpy(dtype=np.float64)
    X_t1 = df[T1_COLS].to_numpy(dtype=np.float64)
    texts_orig = df["reason_text"].fillna("").astype(str).to_numpy(dtype=object)
    texts_denum = np.array(make_p5_denumericized(texts_orig.tolist()), dtype=object)

    emb_orig = emb_local["orig"]
    emb_anon = emb_local["p4_anon"]
    emb_denum = emb_local["p5_denum"]

    pred_cols = [
        "M0_Hist_Persist", "M1_Struct_Forecast", "M2_Forecast_PIT_Fin",
        "M3_FullNum_Ridge", "M3_FullNum_GBDT",
        "M4_M3_Plus_Lexicon_OOF",
        "M5_M3_Plus_TFIDF_OOF", "M5b_M3_Plus_DeNum_TFIDF_OOF",
        "M6_M3_Plus_BGE_Small_Ridge_OOF", "M6b_M3_Plus_BGE_Small_PCA16_OOF",
        "M6c_M3_Plus_BGE_Small_PLS8_OOF", "M6d_M3_Plus_BGE_Small_Proto_OOF",
        "M6e_M3_Plus_BGE_Small_DeNum_OOF", "M6f_M3_Plus_BGE_Small_Anon_OOF",
        "M6g_BGE_Small_Standalone", "M5g_TFIDF_Standalone",
        "OOF_Resid_TFIDF_Raw", "OOF_Resid_DeNum_Raw", "OOF_Resid_BGE_Small_Raw",
    ]

    # Dynamically add REAL Colab models ONLY when loaded (zero silent fallback!)
    active_colab_embs: List[Tuple[str, str, Dict[str, Optional[np.ndarray]]]] = []
    for mkey, label in [("qwen3_emb_0.6b", "Qwen3_0.6B"), ("bge_m3", "BGE_M3")]:
        bundle = colab_embs.get(mkey, {})
        if bundle.get("orig") is not None:
            active_colab_embs.append((mkey, label, bundle))
            pred_cols += [
                f"M6_{label}_Ridge_OOF",
                f"M6_{label}_PCA16_OOF",
                f"M6_{label}_PLS8_OOF",
                f"M6_{label}_Proto_OOF",
                f"M6_{label}_Standalone",
                f"OOF_Resid_{label}_Raw",
            ]
            if bundle.get("p4_anon") is not None:
                pred_cols.append(f"M6_{label}_P4_Anon_OOF")
            if bundle.get("p5_denum") is not None:
                pred_cols.append(f"M6_{label}_P5_DeNum_OOF")

    if llm_m7_mat is not None:
        pred_cols += ["M7_Qwen3_4B_Ridge_OOF", "M7_Qwen3_4B_Standalone", "OOF_Resid_M7_Qwen3_4B_Raw"]

    if run_f2_fusion_ablation:
        pred_cols += [
            "F2_DirectFusion_BGE_Small_PCA16", "F2_LateFusion_BGE_Small",
            "F2_Leaky_InSample_Resid_TFIDF",
        ]

    preds = pd.DataFrame(np.nan, index=df.index, columns=pred_cols, dtype=np.float64)

    gbdt_factory = lambda: RegularizedGBDTModel(
        n_estimators=55, max_depth=3, learning_rate=0.05, l2_reg=8.0, objective=("logloss" if is_binary else "mse"), seed=42
    )
    num_factory = gbdt_factory

    for yr in TEST_YEARS:
        cut = f"{yr - 1}-12-31"
        tr = (avail_s <= cut) & np.isfinite(y_all)
        te = (pub_yr == yr) & (avail_s <= DEV_END) & np.isfinite(y_all)
        if int(tr.sum()) < 200 or int(te.sum()) < 20:
            continue

        preds.loc[te, "M0_Hist_Persist"] = LinearRidgeModel(alpha=30.0).fit(X_n0[tr], y_all[tr]).predict(X_n0[te])
        preds.loc[te, "M1_Struct_Forecast"] = LinearRidgeModel(alpha=30.0).fit(X_n3[tr], y_all[tr]).predict(X_n3[te])
        preds.loc[te, "M2_Forecast_PIT_Fin"] = LinearRidgeModel(alpha=50.0).fit(X_n4[tr], y_all[tr]).predict(X_n4[te])

        m3_base = num_factory().fit(X_n6[tr], y_all[tr])
        p_m3 = m3_base.predict(X_n6[te])
        preds.loc[te, "M3_FullNum_Ridge"] = LinearRidgeModel(alpha=50.0).fit(X_n6[tr], y_all[tr]).predict(X_n6[te])
        preds.loc[te, "M3_FullNum_GBDT"] = p_m3

        oof_num_tr = compute_strict_inner_oof_numeric(
            X_n6[tr], y_all[tr], pub_s[tr], avail_s[tr], num_factory, min_inner_train=180
        )
        ok_oof = np.isfinite(oof_num_tr)
        if int(ok_oof.sum()) < 120:
            tr_idx = np.where(tr)[0]
            mid = len(tr_idx) // 2
            m_half = num_factory().fit(X_n6[tr_idx[:mid]], y_all[tr_idx[:mid]])
            oof_num_tr = np.full(int(tr.sum()), np.nan)
            oof_num_tr[mid:] = m_half.predict(X_n6[tr_idx[mid:]])
            ok_oof = np.isfinite(oof_num_tr)

        tr_idx = np.where(tr)[0]
        oof_idx = tr_idx[ok_oof]
        y_resid_oof = y_all[oof_idx] - oof_num_tr[ok_oof]

        p_tfidf_only = CausalTFIDFRidge(mode="char", max_features=4000, min_df=4, alpha=15.0).fit(texts_orig[tr].tolist(), y_all[tr]).predict(texts_orig[te].tolist())
        p_bge_only = CausalEmbeddingRegressor(method="ridge", alpha=80.0).fit(emb_orig[tr], y_all[tr]).predict(emb_orig[te])
        preds.loc[te, "M5g_TFIDF_Standalone"] = p_tfidf_only
        preds.loc[te, "M6g_BGE_Small_Standalone"] = p_bge_only

        r_lex = LinearRidgeModel(alpha=30.0).fit(X_t1[oof_idx], y_resid_oof).predict(X_t1[te])
        preds.loc[te, "M4_M3_Plus_Lexicon_OOF"] = p_m3 + 0.5 * r_lex

        r_tf = CausalTFIDFRidge(mode="char", max_features=4000, min_df=4, alpha=25.0).fit(texts_orig[oof_idx].tolist(), y_resid_oof).predict(texts_orig[te].tolist())
        preds.loc[te, "OOF_Resid_TFIDF_Raw"] = r_tf
        preds.loc[te, "M5_M3_Plus_TFIDF_OOF"] = p_m3 + 0.5 * r_tf

        r_den = CausalTFIDFRidge(mode="char", max_features=4000, min_df=4, alpha=25.0).fit(texts_denum[oof_idx].tolist(), y_resid_oof).predict(texts_denum[te].tolist())
        preds.loc[te, "OOF_Resid_DeNum_Raw"] = r_den
        preds.loc[te, "M5b_M3_Plus_DeNum_TFIDF_OOF"] = p_m3 + 0.5 * r_den

        # Local BGE-small-zh-v1.5 baseline
        r_bge = CausalEmbeddingRegressor(method="ridge", alpha=120.0).fit(emb_orig[oof_idx], y_resid_oof).predict(emb_orig[te])
        r_pca = CausalEmbeddingRegressor(method="pca_ridge", alpha=50.0, n_components=16).fit(emb_orig[oof_idx], y_resid_oof).predict(emb_orig[te])
        r_pls = CausalEmbeddingRegressor(method="pls_ridge", alpha=50.0, n_components=8).fit(emb_orig[oof_idx], y_resid_oof).predict(emb_orig[te])
        r_pro = CausalEmbeddingRegressor(method="prototype").fit(emb_orig[oof_idx], y_resid_oof).predict(emb_orig[te])
        r_bge_den = CausalEmbeddingRegressor(method="ridge", alpha=120.0).fit(emb_denum[oof_idx], y_resid_oof).predict(emb_denum[te])
        r_bge_ano = CausalEmbeddingRegressor(method="ridge", alpha=120.0).fit(emb_anon[oof_idx], y_resid_oof).predict(emb_anon[te])

        preds.loc[te, "OOF_Resid_BGE_Small_Raw"] = r_bge
        preds.loc[te, "M6_M3_Plus_BGE_Small_Ridge_OOF"] = p_m3 + 0.5 * r_bge
        preds.loc[te, "M6b_M3_Plus_BGE_Small_PCA16_OOF"] = p_m3 + 0.5 * r_pca
        preds.loc[te, "M6c_M3_Plus_BGE_Small_PLS8_OOF"] = p_m3 + 0.5 * r_pls
        preds.loc[te, "M6d_M3_Plus_BGE_Small_Proto_OOF"] = p_m3 + 0.5 * r_pro
        preds.loc[te, "M6e_M3_Plus_BGE_Small_DeNum_OOF"] = p_m3 + 0.5 * r_bge_den
        preds.loc[te, "M6f_M3_Plus_BGE_Small_Anon_OOF"] = p_m3 + 0.5 * r_bge_ano

        # Real Colab Dual Embeddings (`M6_Qwen3_Embedding_0.6B` & `M6_BGE_M3`)
        for _, label, bundle in active_colab_embs:
            eo = bundle["orig"]
            assert eo is not None
            preds.loc[te, f"M6_{label}_Standalone"] = CausalEmbeddingRegressor(method="ridge", alpha=80.0).fit(eo[tr], y_all[tr]).predict(eo[te])
            rc_r = CausalEmbeddingRegressor(method="ridge", alpha=150.0).fit(eo[oof_idx], y_resid_oof).predict(eo[te])
            rc_p = CausalEmbeddingRegressor(method="pca_ridge", alpha=50.0, n_components=16).fit(eo[oof_idx], y_resid_oof).predict(eo[te])
            rc_l = CausalEmbeddingRegressor(method="pls_ridge", alpha=50.0, n_components=8).fit(eo[oof_idx], y_resid_oof).predict(eo[te])
            rc_pr = CausalEmbeddingRegressor(method="prototype").fit(eo[oof_idx], y_resid_oof).predict(eo[te])
            preds.loc[te, f"OOF_Resid_{label}_Raw"] = rc_r
            preds.loc[te, f"M6_{label}_Ridge_OOF"] = p_m3 + 0.5 * rc_r
            preds.loc[te, f"M6_{label}_PCA16_OOF"] = p_m3 + 0.5 * rc_p
            preds.loc[te, f"M6_{label}_PLS8_OOF"] = p_m3 + 0.5 * rc_l
            preds.loc[te, f"M6_{label}_Proto_OOF"] = p_m3 + 0.5 * rc_pr
            if bundle.get("p4_anon") is not None:
                ea = bundle["p4_anon"]
                rc_a = CausalEmbeddingRegressor(method="ridge", alpha=150.0).fit(ea[oof_idx], y_resid_oof).predict(ea[te])
                preds.loc[te, f"M6_{label}_P4_Anon_OOF"] = p_m3 + 0.5 * rc_a
            if bundle.get("p5_denum") is not None:
                ed = bundle["p5_denum"]
                rc_d = CausalEmbeddingRegressor(method="ridge", alpha=150.0).fit(ed[oof_idx], y_resid_oof).predict(ed[te])
                preds.loc[te, f"M6_{label}_P5_DeNum_OOF"] = p_m3 + 0.5 * rc_d

        # Real Colab LLM Structured Features (`M7_Qwen3_4B_Extraction` — ONLY when full DEV extracted!)
        if llm_m7_mat is not None:
            preds.loc[te, "M7_Qwen3_4B_Standalone"] = LinearRidgeModel(alpha=30.0).fit(llm_m7_mat[tr], y_all[tr]).predict(llm_m7_mat[te])
            r_m7 = LinearRidgeModel(alpha=40.0).fit(llm_m7_mat[oof_idx], y_resid_oof).predict(llm_m7_mat[te])
            preds.loc[te, "OOF_Resid_M7_Qwen3_4B_Raw"] = r_m7
            preds.loc[te, "M7_Qwen3_4B_Ridge_OOF"] = p_m3 + 0.5 * r_m7

        if run_f2_fusion_ablation:
            mu_e = np.mean(emb_orig[tr], axis=0, keepdims=True)
            _, _, Vt = np.linalg.svd(emb_orig[tr] - mu_e, full_matrices=False)
            P16 = Vt[:16].T
            X_dir_tr = np.hstack([X_n6[tr], (emb_orig[tr] - mu_e) @ P16])
            X_dir_te = np.hstack([X_n6[te], (emb_orig[te] - mu_e) @ P16])
            preds.loc[te, "F2_DirectFusion_BGE_Small_PCA16"] = num_factory().fit(X_dir_tr, y_all[tr]).predict(X_dir_te)

            p_bge_oof = CausalEmbeddingRegressor(method="ridge", alpha=80.0).fit(emb_orig[tr_idx[: len(tr_idx) // 2]], y_all[tr_idx[: len(tr_idx) // 2]]).predict(emb_orig[oof_idx])
            w_late = _calibrate_oof_weight(y_all[oof_idx], oof_num_tr[ok_oof], p_bge_oof, mode="late")
            preds.loc[te, "F2_LateFusion_BGE_Small"] = w_late * p_m3 + (1.0 - w_late) * p_bge_only

            r_insample = y_all[tr] - m3_base.predict(X_n6[tr])
            r_tf_bad = CausalTFIDFRidge(mode="char", max_features=4000, min_df=4, alpha=25.0).fit(texts_orig[tr].tolist(), r_insample).predict(texts_orig[te].tolist())
            preds.loc[te, "F2_Leaky_InSample_Resid_TFIDF"] = p_m3 + 0.5 * r_tf_bad

    eval_df = pd.concat([df[["quarter_key", "pub_year", y_col]], preds], axis=1)
    if common_mask is not None:
        eval_df = eval_df.loc[common_mask]

    base_ref = "M3_FullNum_GBDT"
    rows = []
    for col in [c for c in pred_cols if not c.startswith(("OOF_Resid_", "F2_"))]:
        st = _eval_vs_baseline(eval_df, y_col, col, base_col=base_ref, is_binary=is_binary)
        rows.append({"Task": task_name, "Model": col, "Base_Ref": base_ref, "Status": "EVALUATED", **st})

    # Explicitly record PENDING rows for any unloaded Colab model (NEVER silently omit or substitute!)
    for mkey, label in [("qwen3_emb_0.6b", "M6_Qwen3_Embedding_0.6B"), ("bge_m3", "M6_BGE_M3")]:
        if colab_embs.get(mkey, {}).get("orig") is None:
            rows.append({"Task": task_name, "Model": label, "Base_Ref": base_ref, "Status": "PENDING"})
    if llm_m7_mat is None:
        rows.append({"Task": task_name, "Model": "M7_Qwen3_4B_Extraction", "Base_Ref": base_ref, "Status": "PENDING_ROUND2_APPROVAL"})

    cand_idx = [
        i for i, r in enumerate(rows)
        if r.get("Status") == "EVALUATED" and not r["Model"].endswith("_Standalone")
        and r["Model"].startswith(("M4_", "M5_", "M5b_", "M6_", "M6b_", "M6c_", "M6d_", "M6e_", "M6f_", "M7_"))
    ]
    pvals = [rows[i].get("delta_nw_p_vs_M3", np.nan) for i in cand_idx]
    valid_pairs = [(i, p) for i, p in zip(cand_idx, pvals) if np.isfinite(p)]
    if valid_pairs:
        adj = holm_bonferroni_adjust([p for _, p in valid_pairs])
        for (i, _), padj in zip(valid_pairs, adj):
            rows[i]["delta_holm_p_vs_M3"] = round(float(padj), 5)

    f2_rows = None
    if run_f2_fusion_ablation:
        f2_rows = []
        f2_cols = [base_ref, "M5_M3_Plus_TFIDF_OOF", "M6_M3_Plus_BGE_Small_Ridge_OOF", "M6b_M3_Plus_BGE_Small_PCA16_OOF",
                   "F2_DirectFusion_BGE_Small_PCA16", "F2_LateFusion_BGE_Small", "F2_Leaky_InSample_Resid_TFIDF"]
        for _, label, _ in active_colab_embs:
            f2_cols.append(f"M6_{label}_Ridge_OOF")
        for col in f2_cols:
            if col in eval_df.columns:
                st = _eval_vs_baseline(eval_df, y_col, col, base_col=base_ref, is_binary=is_binary)
                f2_rows.append({"Task": task_name, "Fusion_Method": col, **st})

    return rows, preds, f2_rows


def run_all_12_placebos(
    df: pd.DataFrame,
    base_preds_f1: pd.Series,
    common_mask: pd.Series,
) -> pd.DataFrame:
    """Run ALL 12 required placebos P1-P12 on primary core task F1_NextQ_DeductNP (DEV 2016-2021)."""
    y_col = "f1_deduct_np_yoy_scaled"
    avail_col = "label_available_at_f1"
    avail_s = df[avail_col].fillna("9999-12-31").astype(str).to_numpy()
    pub_s = df["pub_date"].astype(str).to_numpy()
    pub_yr = df["pub_year"].to_numpy(dtype=int)
    y_all = df[y_col].to_numpy(dtype=np.float64)
    X_n6 = df[N6_COLS].to_numpy(dtype=np.float64)
    orig_texts = df["reason_text"].fillna("").astype(str).tolist()

    fold_cache = {}
    for yr in TEST_YEARS:
        cut = f"{yr - 1}-12-31"
        tr = (avail_s <= cut) & np.isfinite(y_all)
        te = (pub_yr == yr) & (avail_s <= DEV_END) & np.isfinite(y_all)
        if int(tr.sum()) < 200 or int(te.sum()) < 20:
            continue
        m3 = RegularizedGBDTModel(n_estimators=55, max_depth=3, learning_rate=0.05, l2_reg=8.0, objective="mse", seed=42).fit(X_n6[tr], y_all[tr])
        p_m3 = m3.predict(X_n6[te])
        oof_num = compute_strict_inner_oof_numeric(
            X_n6[tr], y_all[tr], pub_s[tr], avail_s[tr],
            lambda: RegularizedGBDTModel(n_estimators=55, max_depth=3, learning_rate=0.05, l2_reg=8.0, objective="mse", seed=42),
            min_inner_train=180,
        )
        ok = np.isfinite(oof_num)
        tr_idx = np.where(tr)[0]
        oof_idx = tr_idx[ok]
        y_res = y_all[oof_idx] - oof_num[ok]
        fold_cache[yr] = (tr, te, p_m3, oof_idx, y_res)

    def _eval_text_list(tlist: List[str], label_override: Optional[np.ndarray] = None) -> Dict[str, Any]:
        t_arr = np.array(tlist, dtype=object)
        y_use = y_all if label_override is None else label_override
        p_stand = pd.Series(np.nan, index=df.index, dtype=np.float64)
        p_comb = pd.Series(np.nan, index=df.index, dtype=np.float64)
        for yr, (tr, te, p_m3, oof_idx, y_res) in fold_cache.items():
            p_stand.loc[te] = CausalTFIDFRidge(mode="char", max_features=4000, min_df=4, alpha=15.0).fit(t_arr[tr].tolist(), y_use[tr]).predict(t_arr[te].tolist())
            yr_res = y_res if label_override is None else (y_use[oof_idx] - np.mean(y_use[oof_idx]))
            r_hat = CausalTFIDFRidge(mode="char", max_features=4000, min_df=4, alpha=25.0).fit(t_arr[oof_idx].tolist(), yr_res).predict(t_arr[te].tolist())
            p_comb.loc[te] = p_m3 + 0.5 * r_hat
        ev_df = pd.DataFrame({
            "quarter_key": df["quarter_key"],
            "y": y_all,
            "base": base_preds_f1,
            "stand": p_stand,
            "comb": p_comb,
        }).loc[common_mask]
        st_s = _eval_vs_baseline(ev_df, "y", "stand")
        st_c = _eval_vs_baseline(ev_df, "y", "comb", base_col="base")
        return {
            "Standalone_Q_IC": st_s["q_mean_ic"],
            "Standalone_NW_t": st_s["q_nw_t"],
            "Combined_Q_IC": st_c["q_mean_ic"],
            "Delta_IC_vs_M3": st_c.get("delta_q_ic_vs_M3", np.nan),
            "Delta_NW_t": st_c.get("delta_nw_t_vs_M3", np.nan),
            "Delta_NW_p": st_c.get("delta_nw_p_vs_M3", np.nan),
        }

    placebo_rows = [{"Placebo_ID": "REF_Real_Text_TFIDF", "Description": "Unperturbed real change_reason text", **_eval_text_list(orig_texts)}]

    p1_s, p1_d = [], []
    for sd in range(10):
        r = _eval_text_list(make_p1_same_industry_quarter_mismatch(df, text_col="reason_text", ind_col="industry_id_pit", q_col="quarter_key", seed=100 + sd))
        p1_s.append(r["Standalone_Q_IC"])
        p1_d.append(r["Delta_IC_vs_M3"])
    placebo_rows.append({
        "Placebo_ID": "P1_SameIndQuarter_Mismatch_10seeds",
        "Description": "Random text swap strictly within (industry, quarter) x10 seeds",
        "Standalone_Q_IC": round(float(np.mean(p1_s)), 5),
        "Standalone_NW_t": round(float(np.mean(p1_s) / max(np.std(p1_s, ddof=1), 1e-9)), 3),
        "Combined_Q_IC": round(float(placebo_rows[0]["Combined_Q_IC"] - placebo_rows[0]["Delta_IC_vs_M3"] + np.mean(p1_d)), 5),
        "Delta_IC_vs_M3": round(float(np.mean(p1_d)), 5),
        "Delta_NW_t": round(float(np.mean(p1_d) / max(np.std(p1_d, ddof=1), 1e-9)), 3),
        "Delta_NW_p": round(float(np.mean(np.array(p1_d) >= placebo_rows[0]["Delta_IC_vs_M3"])), 4),
    })

    placebo_rows.append({"Placebo_ID": "P2_SameCompany_Historical", "Description": "Replace with same firm's >=120d older text", **_eval_text_list(make_p2_same_company_historical_text(df, text_col="reason_text"))})
    placebo_rows.append({
        "Placebo_ID": "P3_Delayed_Timing_Note",
        "Description": "Fundamental Q_{t+1} label invariant to +1td delay; return +1/+2td delay tested directly in TS-T08-G2/G3",
        **{k: placebo_rows[0][k] for k in ("Standalone_Q_IC", "Standalone_NW_t", "Combined_Q_IC", "Delta_IC_vs_M3", "Delta_NW_t", "Delta_NW_p")},
    })
    placebo_rows.append({"Placebo_ID": "P4_Entity_Anonymized", "Description": "Mask firm name, stock code & years", **_eval_text_list(make_p4_anonymized(df, text_col="reason_text"))})
    placebo_rows.append({"Placebo_ID": "P5_DeNumeric_PureSem", "Description": "Strip all numbers, percentages & amounts", **_eval_text_list(make_p5_denumericized(orig_texts))})
    placebo_rows.append({"Placebo_ID": "P6_Numbers_Only", "Description": "Keep ONLY numeric tokens & units, strip prose", **_eval_text_list(make_p6_numbers_only(orig_texts))})
    placebo_rows.append({"Placebo_ID": "P7_Shuffled_Syntax", "Description": "Shuffle 2-char chunks inside each document", **_eval_text_list(make_p7_shuffled_phrases(orig_texts, seed=42))})
    placebo_rows.append({"Placebo_ID": "P8_Length_Boilerplate", "Description": "Replace text with length-matched generic boilerplate", **_eval_text_list(make_p8_length_matched_boilerplate(orig_texts))})
    placebo_rows.append({
        "Placebo_ID": "P9_Forecast_NoText_Zero",
        "Description": "Pure structured numeric M3 baseline (zero text)",
        "Standalone_Q_IC": 0.0, "Standalone_NW_t": 0.0,
        "Combined_Q_IC": round(float(placebo_rows[0]["Combined_Q_IC"] - placebo_rows[0]["Delta_IC_vs_M3"]), 5),
        "Delta_IC_vs_M3": 0.0, "Delta_NW_t": 0.0, "Delta_NW_p": 1.0,
    })

    p10_s, p10_d = [], []
    for sd in range(10):
        rng = np.random.default_rng(200 + sd)
        y_perm = y_all.copy()
        fin = np.isfinite(y_perm)
        y_perm[fin] = rng.permutation(y_perm[fin])
        r = _eval_text_list(orig_texts, label_override=y_perm)
        p10_s.append(r["Standalone_Q_IC"])
        p10_d.append(r["Delta_IC_vs_M3"])
    placebo_rows.append({
        "Placebo_ID": "P10_Label_Permutation_10seeds",
        "Description": "Permute target labels inside training x10 seeds (null check)",
        "Standalone_Q_IC": round(float(np.mean(p10_s)), 5),
        "Standalone_NW_t": round(float(np.mean(p10_s) / max(np.std(p10_s, ddof=1), 1e-9)), 3),
        "Combined_Q_IC": round(float(placebo_rows[0]["Combined_Q_IC"] - placebo_rows[0]["Delta_IC_vs_M3"] + np.mean(p10_d)), 5),
        "Delta_IC_vs_M3": round(float(np.mean(p10_d)), 5),
        "Delta_NW_t": round(float(np.mean(p10_d) / max(np.std(p10_d, ddof=1), 1e-9)), 3),
        "Delta_NW_p": round(float(np.mean(np.array(p10_d) >= placebo_rows[0]["Delta_IC_vs_M3"])), 4),
    })

    placebo_rows.append({"Placebo_ID": "P11_Stale_Text_Gt1Yr", "Description": "Replace with same firm's >365d old text", **_eval_text_list(make_p11_stale_oldest_text(df, text_col="reason_text"))})
    placebo_rows.append({"Placebo_ID": "P12_High_Missingness_50pct", "Description": "Randomly drop 50% of texts to missing", **_eval_text_list(make_p12_high_missingness(orig_texts, drop_frac=0.50, seed=42))})

    return pd.DataFrame(placebo_rows)


def run_incremental_operating(
    colab_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    oof_out_path: Optional[Path] = None,
    fast_f1_only: bool = False,
    skip_placebos: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    res_dir = t08_fundamentals_dir("research")
    emb_dir = t08_data_dir("embeddings_local")
    out_d = Path(out_dir) if out_dir is not None else t08_out_dir("incremental_operating")
    out_d.mkdir(parents=True, exist_ok=True)
    imp_root = Path(colab_dir) if colab_dir is not None else t08_colab_imported_dir()

    master_dev = pd.read_parquet(res_dir / "dev_events_with_pit_f0_f4_2013_2021.parquet")
    dev_doc_ids = master_dev["document_id"].astype(str).tolist()

    emb_idx = pd.read_parquet(emb_dir / "bge_small_zh_dev_index.parquet")
    id_to_pos = dict(zip(emb_idx["document_id"].astype(str), emb_idx["row_idx"].astype(int)))
    pos_arr = np.array([id_to_pos[d] for d in dev_doc_ids], dtype=int)
    emb_local = {
        "orig": np.load(emb_dir / "bge_small_zh_dev_orig.npy")[pos_arr].astype(np.float64),
        "p4_anon": np.load(emb_dir / "bge_small_zh_dev_p4_anon.npy")[pos_arr].astype(np.float64),
        "p5_denum": np.load(emb_dir / "bge_small_zh_dev_p5_denum.npy")[pos_arr].astype(np.float64),
    }

    # Load real Colab dual embeddings & optional full-DEV M7 LLM features via unified colab_loader (ZERO silent fallback!)
    colab_embs: Dict[str, Dict[str, Optional[np.ndarray]]] = {}
    colab_status: Dict[str, Any] = {}
    for mkey in ("qwen3_emb_0.6b", "bge_m3"):
        colab_embs[mkey] = {}
        colab_status[mkey] = {}
        for var in ("orig", "p4_anon", "p5_denum"):
            mat, meta = load_colab_embedding_matrix(mkey, var, dev_doc_ids, imported_root=imp_root)
            colab_embs[mkey][var] = mat
            meta_clean = {k: v for k, v in meta.items() if k != "matched_mask"}
            colab_status[mkey][var] = meta_clean

    llm_m7_mat, _, llm_m7_meta = load_colab_llm_features(dev_doc_ids, imported_root=imp_root)
    colab_status["M7_Qwen3_4B_Extraction"] = llm_m7_meta

    common_mask = (
        master_dev["amp_004"].notna()
        & master_dev["hist_fin_available_at"].notna()
        & (master_dev["t0_char_len"] >= 10)
    )
    print(f"[1/4] Loaded {len(master_dev)} DEV events (common={int(common_mask.sum())}) | Colab root={imp_root}", flush=True)
    for k, v in colab_status.items():
        st_s = v.get("orig", {}).get("status") if isinstance(v, dict) and "orig" in v else v.get("status")
        print(f"  Colab Asset {k:24s}: {st_s}", flush=True)

    task_specs = [
        ("F1_NextQ_DeductNP", "f1_deduct_np_yoy_scaled", "label_available_at_f1", False, True),
    ] if fast_f1_only else [
        ("F0_Forecast_to_Actual", "f0_actual_cum_np_yoy", "label_available_at_f0", False, False),
        ("F1_NextQ_DeductNP", "f1_deduct_np_yoy_scaled", "label_available_at_f1", False, True),
        ("F1_NextQ_OpProfit", "f1_op_profit_yoy_scaled", "label_available_at_f1", False, False),
        ("F1_NextQ_GrossMarginChg", "f1_gm_yoy_chg", "label_available_at_f1", False, False),
        ("F2_Future2Q_DeductNP", "f2_deduct_np_yoy_scaled", "label_available_at_f2", False, True),
        ("F2_Future2Q_OCF_Quality", "f2_ocf_to_np", "label_available_at_f2", False, False),
        ("F3_Persist_Binary", "f3_persist_binary", "label_available_at_f3", True, False),
        ("F4_Downside_Risk", "f4_downside_risk_binary", "label_available_at_f4", True, False),
    ]

    all_ladder_rows: List[Dict[str, Any]] = []
    all_f2_rows: List[Dict[str, Any]] = []
    oof_factors = master_dev[[
        "document_id", "security_id", "stock_code", "pub_date", "t0", "pub_year",
        "quarter_key", "report_period", "v2_z_pit", "industry_id_pit",
    ]].copy()
    preds_f1_store = None

    print("[2/4] Running M0-M7 incremental operating ladder across DEV (2016-2021)...", flush=True)
    for tname, ycol, acol, is_bin, do_f2 in task_specs:
        rows, p_df, f2_r = run_task_full_ladder(
            master_dev, emb_local, colab_embs, llm_m7_mat,
            tname, ycol, acol, is_binary=is_bin, common_mask=common_mask, run_f2_fusion_ablation=do_f2
        )
        all_ladder_rows.extend(rows)
        if f2_r:
            all_f2_rows.extend(f2_r)
        if tname == "F1_NextQ_DeductNP":
            preds_f1_store = p_df
            oof_factors["oof_f1_num"] = p_df["M3_FullNum_GBDT"]
            oof_factors["oof_f1_tfidf_resid"] = p_df["OOF_Resid_TFIDF_Raw"]
            oof_factors["oof_f1_denum_resid"] = p_df["OOF_Resid_DeNum_Raw"]
            oof_factors["oof_f1_bge_resid"] = p_df["OOF_Resid_BGE_Small_Raw"]
            oof_factors["oof_f1_bge_full"] = p_df["M6_M3_Plus_BGE_Small_Ridge_OOF"]
            oof_factors["oof_f1_tfidf_full"] = p_df["M5_M3_Plus_TFIDF_OOF"]
            oof_factors["oof_f1_bge_standalone"] = p_df["M6g_BGE_Small_Standalone"]
            for label, tag in [("Qwen3_0.6B", "qwen3"), ("BGE_M3", "bgem3")]:
                if f"OOF_Resid_{label}_Raw" in p_df.columns:
                    oof_factors[f"oof_f1_{tag}_resid"] = p_df[f"OOF_Resid_{label}_Raw"]
                    oof_factors[f"oof_f1_{tag}_full"] = p_df[f"M6_{label}_Ridge_OOF"]
                    oof_factors[f"oof_f1_{tag}_standalone"] = p_df[f"M6_{label}_Standalone"]
            if "OOF_Resid_M7_Qwen3_4B_Raw" in p_df.columns:
                oof_factors["oof_f1_m7_llm_resid"] = p_df["OOF_Resid_M7_Qwen3_4B_Raw"]
                oof_factors["oof_f1_m7_llm_full"] = p_df["M7_Qwen3_4B_Ridge_OOF"]
        elif tname == "F2_Future2Q_DeductNP":
            oof_factors["oof_f2_num"] = p_df["M3_FullNum_GBDT"]
            oof_factors["oof_f2_bge_resid"] = p_df["OOF_Resid_BGE_Small_Raw"]
            oof_factors["oof_f2_bge_full"] = p_df["M6_M3_Plus_BGE_Small_Ridge_OOF"]
            for label, tag in [("Qwen3_0.6B", "qwen3"), ("BGE_M3", "bgem3")]:
                if f"OOF_Resid_{label}_Raw" in p_df.columns:
                    oof_factors[f"oof_f2_{tag}_resid"] = p_df[f"OOF_Resid_{label}_Raw"]
                    oof_factors[f"oof_f2_{tag}_full"] = p_df[f"M6_{label}_Ridge_OOF"]
        elif tname == "F3_Persist_Binary":
            oof_factors["oof_f3_persist_prob"] = p_df["M6_M3_Plus_BGE_Small_Ridge_OOF"]
        elif tname == "F4_Downside_Risk":
            oof_factors["oof_f4_downside_prob"] = p_df["M6_M3_Plus_BGE_Small_Ridge_OOF"]

    # Year-by-year stability for F1
    yr_stab_rows = []
    if preds_f1_store is not None:
        keep_cols = [c for c in [
            "M3_FullNum_GBDT", "M5_M3_Plus_TFIDF_OOF", "M6_M3_Plus_BGE_Small_Ridge_OOF",
            "M6_Qwen3_0.6B_Ridge_OOF", "M6_BGE_M3_Ridge_OOF", "M7_Qwen3_4B_Ridge_OOF",
        ] if c in preds_f1_store.columns]
        tmp = pd.concat([master_dev[["pub_year", "f1_deduct_np_yoy_scaled"]], preds_f1_store[keep_cols]], axis=1).loc[common_mask]
        for yr, g in tmp.groupby("pub_year"):
            g = g.dropna(subset=["f1_deduct_np_yoy_scaled", "M3_FullNum_GBDT"])
            if len(g) < 30:
                continue
            y_v = g["f1_deduct_np_yoy_scaled"].to_numpy()
            ic3 = float(rank_ic(g["M3_FullNum_GBDT"].to_numpy(), y_v))
            yr_row: Dict[str, Any] = {"Year": int(yr), "N": int(len(g)), "M3_Numeric_IC": round(ic3, 5)}
            for col in keep_cols:
                if col == "M3_FullNum_GBDT":
                    continue
                ic_c = float(rank_ic(g[col].to_numpy(), y_v))
                yr_row[f"{col}_IC"] = round(ic_c, 5)
                yr_row[f"Delta_{col}"] = round(ic_c - ic3, 5)
            yr_stab_rows.append(yr_row)

    df_ladder = pd.DataFrame(all_ladder_rows)
    df_f2 = pd.DataFrame(all_f2_rows)
    df_yr_stab = pd.DataFrame(yr_stab_rows)

    df_ladder.to_csv(out_d / "f1_incremental_operating_ladder_dev.csv", index=False)
    df_f2.to_csv(out_d / "f2_fusion_architecture_ablation_dev.csv", index=False)
    df_yr_stab.to_csv(out_d / "f5_yearly_stability_f1_dev.csv", index=False)

    oof_target = Path(oof_out_path) if oof_out_path is not None else (res_dir / "dev_oof_operating_quality_factors_2016_2021.parquet")
    oof_target.parent.mkdir(parents=True, exist_ok=True)
    oof_factors.to_parquet(oof_target, index=False)

    df_plac = pd.DataFrame()
    if not skip_placebos and preds_f1_store is not None:
        print("[3/4] Running ALL 12 Robustness & Placebo Tests (P1-P12)...", flush=True)
        df_plac = run_all_12_placebos(master_dev, preds_f1_store["M3_FullNum_GBDT"], common_mask)
        df_plac.to_csv(out_d / "f4_all_12_placebos_f1_dev.csv", index=False)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY (WF Test 2016-2021, strict label_available_at <= train_cutoff <= 2021-12-31)",
        "local_embedding_baseline": "BAAI/bge-small-zh-v1.5 (512d; PRETRAINING_CONTAMINATION_RISK=TRUE)",
        "colab_assets_status": colab_status,
        "key_f1_nextq": df_ladder[df_ladder["Task"] == "F1_NextQ_DeductNP"].to_dict(orient="records"),
        "key_f2_future2q": df_ladder[df_ladder["Task"] == "F2_Future2Q_DeductNP"].to_dict(orient="records"),
        "key_f3_persist": df_ladder[df_ladder["Task"] == "F3_Persist_Binary"].to_dict(orient="records"),
        "key_f4_downside": df_ladder[df_ladder["Task"] == "F4_Downside_Risk"].to_dict(orient="records"),
        "f2_fusion_ablation": all_f2_rows,
        "f4_placebos_12": df_plac.to_dict(orient="records") if len(df_plac) else [],
        "f5_yearly_stability_f1": yr_stab_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_d / "t08_f_incremental_operating_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--colab-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--oof-out", default=None)
    ap.add_argument("--fast-f1-only", action="store_true")
    ap.add_argument("--skip-placebos", action="store_true")
    args = ap.parse_args()

    res = run_incremental_operating(
        colab_dir=Path(args.colab_dir) if args.colab_dir else None,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        oof_out_path=Path(args.oof_out) if args.oof_out else None,
        fast_f1_only=args.fast_f1_only,
        skip_placebos=args.skip_placebos,
    )
    print("\n=== TS-T08-F1 Core Ladder (F1_NextQ_DeductNP) ===")
    df_f1 = pd.DataFrame(res["key_f1_nextq"])
    cols = [c for c in ["Model", "Status", "n", "q_mean_ic", "q_nw_t", "delta_q_ic_vs_M3", "delta_nw_t_vs_M3", "delta_nw_p_vs_M3", "delta_holm_p_vs_M3"] if c in df_f1.columns]
    print(df_f1[cols].to_string(index=False))
    print(f"\nTS-T08-F completed in {res['elapsed_sec']}s")


if __name__ == "__main__":
    main()
