"""TS-T09-G: Multi-Layer Risk Prediction & Incremental Information Benchmark (M0-M9, Strictly Mature WF 2016-2021).

Evaluates the complete pre-registered competition ladder on:
  (A) Common Parse-OK WF Sample (~880 events / ~469 firms, 100% matched across Title, Body, Embedding & LLM!)
  (B) Full DEV CSI 500 WF Universe (~2,489 events, testing realistic full-coverage fallback!)

Primary target: `avoidable_ex_20d <= -15%` (post-first-sellable 20td excess loss, exact calendar maturity!).
Secondary targets: `ex_20d <= -15%`, 5/10/20/60td avoidable returns, `future_rel_maxdd_20d <= -15%`,
`future_downside_vol_20d` top quartile, and `consec_limit_down >= 2`, PLUS pre-priced / gap / lock-up / avoidable decomposition!
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.paths import (
    t08_colab_imported_dir,
    t09_colab_imported_dir,
    t09_data_dir,
    t09_out_dir,
)
from tscs_alpha.v3.risk_evaluation import (
    auc_mde_power,
    bootstrap_auc_ci,
    brier_and_ece,
    evaluate_binary_risk_metrics,
    holm_bonferroni,
    leave_one_year_out_auc,
    paired_auc_diff_bootstrap,
    repeat_event_icc,
    tie_safe_roc_auc,
)
from tscs_alpha.v3.risk_events import strict_mature_train_mask
from tscs_alpha.v3.risk_extraction import (
    compute_deterministic_materiality_ratios,
    parse_and_validate_20var_output,
    reconcile_rule_and_llm_hybrid,
)
from tscs_alpha.v3.risk_features import M0_STRUCTURED_RISK_COLS
from tscs_alpha.v3.risk_prediction import (
    LogisticL2Model,
    PlattCalibrator,
    UnitSphereEmbeddingRidge,
    walkforward_predict_tabular,
    walkforward_predict_text_tfidf,
)
from tscs_alpha.v3.semantic_models.colab_loader import load_colab_embedding_matrix
from tscs_alpha.v3.semantic_models.models import (
    CausalEmbeddingRegressor,
    CausalTFIDFRidge,
    ElasticNetModel,
    RegularizedGBDTModel,
)

WF_YEARS = (2016, 2017, 2018, 2019, 2020, 2021)

M2_HISTORY_DYNAMIC_COLS = (
    "prior_all_365d",
    "prior_mat_180d",
    "prior_mat_365d",
    "prior_same_cat_365d",
    "days_since_last_any",
    "days_since_last_mat",
    "prior_max_sev_365d",
    "textual_novelty",
    "hist_semantic_distance",
    "risk_escalation",
    "event_persistence",
    "risk_recurrence",
    "exposure_growth",
    "liability_confirmation",
    "resolution_prob",
    "disclosure_uncertainty",
    "incremental_risk_info",
)

# Deterministic ordinal encodings of LLM 20-var structured risk fields
_SEV_MAP = {"critical": 4.0, "high": 3.0, "medium": 2.0, "low": 1.0, "routine_boilerplate": 0.0, "UNKNOWN": np.nan}
_LOSS_MAP = {"severe": 3.0, "moderate": 2.0, "minor": 1.0, "none_or_covered": 0.0, "unquantifiable": 1.5, "UNKNOWN": np.nan}
_IMP_MAP = {"severe_disruption": 2.0, "moderate_pressure": 1.0, "limited_or_none": 0.0, "UNKNOWN": np.nan}
_LIQ_MAP = {"severe_crunch": 2.0, "moderate_strain": 1.0, "limited_or_none": 0.0, "UNKNOWN": np.nan}
_GC_MAP = {"high": 3.0, "moderate": 2.0, "low": 1.0, "none": 0.0, "UNKNOWN": np.nan}
_CERT_MAP = {"confirmed": 3.0, "highly_likely": 2.0, "contingent_investigation": 1.0, "rumor_denied": 0.0, "UNKNOWN": np.nan}
_REV_MAP = {"irreversible": 2.0, "partially_reversible": 1.0, "reversible": 0.0, "not_applicable": 0.0, "UNKNOWN": np.nan}
_UNC_MAP = {"high": 2.0, "medium": 1.0, "low": 0.0, "UNKNOWN": np.nan}
_INC_MAP = {"high_new_shock": 3.0, "moderate_update": 2.0, "low_repetitive": 1.0, "none_boilerplate": 0.0, "UNKNOWN": np.nan}
_DIR_MAP = {
    "escalation": 2.0, "new_event": 1.5, "resolution_adverse": 1.5,
    "unchanged_followup": 0.5, "not_applicable": 0.0, "mitigation": -1.0, "resolution_favorable": -1.5, "UNKNOWN": 0.0,
}
_STAGE_ORD = {
    "ESCALATION": 2.0, "FIRST_DISCLOSURE": 1.5, "FOLLOW_UP": 0.5, "CORRECTION": 0.5,
    "ROUTINE_NOTICE": 0.0, "MITIGATION": -1.0, "RESOLUTION": -0.5, "UNKNOWN": 0.0,
}
_SUBJ_DIRECT = {
    "listed_company": 1.0, "subsidiary": 0.75, "multiple": 0.80,
    "controlling_shareholder": 0.40, "actual_controller": 0.40, "director_officer": 0.30,
    "guarantor_counterparty": 0.35, "UNKNOWN": 0.50,
}


def _load_t09_embedding(model_key: str, variant: str, doc_ids: List[str]) -> Tuple[Optional[np.ndarray], np.ndarray]:
    job_dir = t09_colab_imported_dir("embeddings", model_key, variant)
    npy_p = job_dir / "embeddings.npy"
    ids_p = job_dir / "doc_ids.json"
    if not (npy_p.exists() and ids_p.exists()):
        return None, np.zeros(len(doc_ids), dtype=bool)
    mat_raw = np.load(npy_p)
    ids_raw = json.loads(ids_p.read_text(encoding="utf-8"))
    id_map = {str(d): i for i, d in enumerate(ids_raw)}
    d_dim = int(mat_raw.shape[1])
    out = np.full((len(doc_ids), d_dim), np.nan, dtype=np.float64)
    matched = np.zeros(len(doc_ids), dtype=bool)
    for i, did in enumerate(doc_ids):
        ri = id_map.get(did)
        if ri is not None and np.all(np.isfinite(mat_raw[ri])):
            out[i] = mat_raw[ri].astype(np.float64)
            matched[i] = True
    return out, matched


def _extract_llm_feature_matrix(
    df: pd.DataFrame,
    llm_jsonl_path: Path,
    include_hybrid: bool = True,
) -> Tuple[Optional[np.ndarray], np.ndarray, List[str]]:
    """Convert 20-var LLM JSONL outputs + deterministic PIT materiality ratios into numeric feature matrix."""
    if not llm_jsonl_path.exists():
        return None, np.zeros(len(df), dtype=bool), []

    llm_map: Dict[str, Dict[str, Any]] = {}
    with llm_jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                llm_map[str(obj["document_id"])] = obj

    feat_names = [
        "llm_severity", "llm_potential_loss", "llm_operating_impact", "llm_liquidity_impact",
        "llm_going_concern", "llm_certainty", "llm_reversibility", "llm_uncertainty",
        "llm_incremental_info", "llm_direction_ord", "llm_stage_ord", "llm_subject_direct",
        "llm_is_boilerplate", "llm_is_final_legal", "llm_is_plaintiff_only",
        "llm_amount_stated", "llm_log_amount_cny", "llm_amount_to_mv", "llm_amount_to_equity",
        "llm_adj_exp_to_equity", "llm_adj_exp_to_mv",
    ]
    if include_hybrid:
        feat_names.append("llm_hybrid_stage_ord")

    X = np.full((len(df), len(feat_names)), np.nan, dtype=np.float64)
    matched = np.zeros(len(df), dtype=bool)

    for i, r in enumerate(df.itertuples(index=False)):
        did = str(r.document_id)
        rec = llm_map.get(did)
        if rec is None:
            continue
        p = rec.get("parsed")
        if not isinstance(p, dict):
            chk = parse_and_validate_20var_output(str(rec.get("raw_output", "")))
            p = chk["parsed"]
        if not isinstance(p, dict):
            continue
        matched[i] = True

        mat_op = compute_deterministic_materiality_ratios(
            p,
            pit_float_mv_rmb=float(r.float_mv_rmb) if pd.notna(r.float_mv_rmb) else np.nan,
            pit_equity_rmb=float(r.pit_parent_equity) if pd.notna(r.pit_parent_equity) else np.nan,
            pit_net_profit_rmb=float(r.pit_ttm_parent_np) if pd.notna(r.pit_ttm_parent_np) else np.nan,
            pit_total_assets_rmb=float(r.pit_total_assets) if pd.notna(r.pit_total_assets) else np.nan,
            rule_max_amount_rmb=float(r.t09_max_amount_rmb) if pd.notna(r.t09_max_amount_rmb) else np.nan,
        )
        amt_d = p.get("involved_amount") if isinstance(p.get("involved_amount"), dict) else {}
        vals = [
            _SEV_MAP.get(str(p.get("severity_level", "UNKNOWN")), np.nan),
            _LOSS_MAP.get(str(p.get("potential_financial_loss", "UNKNOWN")), np.nan),
            _IMP_MAP.get(str(p.get("operating_impact", "UNKNOWN")), np.nan),
            _LIQ_MAP.get(str(p.get("liquidity_impact", "UNKNOWN")), np.nan),
            _GC_MAP.get(str(p.get("going_concern_risk", "UNKNOWN")), np.nan),
            _CERT_MAP.get(str(p.get("event_certainty", "UNKNOWN")), np.nan),
            _REV_MAP.get(str(p.get("reversibility", "UNKNOWN")), np.nan),
            _UNC_MAP.get(str(p.get("uncertainty", "UNKNOWN")), np.nan),
            _INC_MAP.get(str(p.get("incremental_information", "UNKNOWN")), np.nan),
            _DIR_MAP.get(str(p.get("escalation_or_mitigation", "UNKNOWN")), 0.0),
            _STAGE_ORD.get(str(p.get("disclosure_stage", "UNKNOWN")), 0.0),
            _SUBJ_DIRECT.get(str(p.get("subject_relationship", "UNKNOWN")), 0.5),
            1.0 if p.get("is_boilerplate") is True else 0.0,
            1.0 if str(p.get("legal_or_regulatory_status", "")) == "final_judgment_or_penalty" else 0.0,
            1.0 if mat_op["is_plaintiff_only"] else 0.0,
            1.0 if amt_d.get("stated") is True else 0.0,
            float(np.log1p(max(mat_op["eff_amount_cny"], 0.0))) if np.isfinite(mat_op["eff_amount_cny"]) else 0.0,
            mat_op["amount_to_pit_float_mv"],
            mat_op["amount_to_pit_equity"],
            mat_op["adj_exposure_to_pit_equity"],
            mat_op["adj_exposure_to_pit_mv"],
        ]
        if include_hybrid:
            hyb = reconcile_rule_and_llm_hybrid(
                p,
                rule_stage=str(r.lifecycle_stage_rule),
                rule_direction=str(r.risk_direction_rule),
                prior_same_cat_365d=int(r.prior_same_cat_365d),
                has_case_id_match=bool(r.has_case_id_match),
                is_routine_title=bool(r.is_routine_trading),
            )
            vals.append(_STAGE_ORD.get(hyb["hybrid_disclosure_stage"], 0.0))
        X[i] = vals
    return X, matched, feat_names


def _build_m1_m2_features(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build M1 (title rules), M2 (title + PIT history/lifecycle/change factors), and M4_rule (body deterministic rules)."""
    cats = sorted(df["primary_category"].astype(str).unique().tolist())
    cat_ohe = np.column_stack([(df["primary_category"].astype(str) == c).astype(float).to_numpy() for c in cats])
    X_m1 = np.column_stack([
        df["title_base_weight"].astype(float).to_numpy(),
        df["severity_rank"].astype(float).to_numpy(),
        df["is_material_risk"].astype(float).to_numpy(),
        df["is_routine_trading"].astype(float).to_numpy(),
        df["is_progress_notice"].astype(float).to_numpy(),
        cat_ohe,
    ])
    X_hist = df[[c for c in M2_HISTORY_DYNAMIC_COLS if c in df.columns]].astype(float).to_numpy()
    stages = sorted(df["lifecycle_stage_rule"].astype(str).unique().tolist())
    st_ohe = np.column_stack([(df["lifecycle_stage_rule"].astype(str) == s).astype(float).to_numpy() for s in stages])
    X_m2 = np.column_stack([X_m1, X_hist, st_ohe])

    X_body_rule = np.column_stack([
        X_m2,
        df["t09_n_severe_body_hits"].astype(float).to_numpy(),
        df["t09_is_clean_boilerplate"].astype(float).to_numpy(),
        np.log1p(np.maximum(df["t09_max_amount_rmb"].astype(float).fillna(0.0).to_numpy(), 0.0)),
        df["t09_amount_to_mv_ratio"].astype(float).fillna(0.0).to_numpy(),
        df["t09_severity_pdf_enriched"].astype(float).to_numpy(),
        np.log1p(np.maximum(df["clean_text_length"].astype(float).fillna(0.0).to_numpy(), 0.0)),
    ])
    return X_m1, X_m2, X_body_rule


def _walkforward_meta_stack(
    component_preds: List[Tuple[str, Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]]],
    y: np.ndarray,
    pub_years: np.ndarray,
    label_available_at: List[str],
    min_train: int = 80,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly chronological inner-OOF Logistic meta-stacker combining M0 + rules + semantics (ZERO leakage!)."""
    n = len(y)
    raw_oof = np.full(n, np.nan, dtype=np.float64)
    prob_oof = np.full(n, np.nan, dtype=np.float64)
    yrs = np.asarray(pub_years, dtype=int)
    y_arr = np.asarray(y, dtype=np.float64)
    avail_arr = np.asarray(label_available_at, dtype=object)

    for yr in WF_YEARS:
        cut = f"{yr - 1}-12-31"
        tr = strict_mature_train_mask(avail_arr, cut, y_arr)
        te = (yrs == yr) & np.isfinite(y_arr)
        if int(tr.sum()) < min_train or int(te.sum()) < 1 or len(np.unique(y_arr[tr])) < 2:
            continue
        tr_idx = np.where(tr)[0]
        te_idx = np.where(te)[0]
        n_c = len(component_preds)

        # Build inner-OOF matrix on tr_idx
        Z_in = np.full((len(tr_idx), n_c), np.nan, dtype=np.float64)
        tr_yrs = yrs[tr_idx]
        for in_yr in sorted(np.unique(tr_yrs)):
            in_cut = f"{in_yr - 1}-12-31"
            in_tr_local = strict_mature_train_mask(avail_arr[tr_idx], in_cut, y_arr[tr_idx])
            in_va_local = (tr_yrs == in_yr)
            if int(in_tr_local.sum()) < 40 or int(in_va_local.sum()) < 5 or len(np.unique(y_arr[tr_idx][in_tr_local])) < 2:
                continue
            g_tr = tr_idx[in_tr_local]
            g_va = tr_idx[in_va_local]
            for cj, (_, fn) in enumerate(component_preds):
                Z_in[in_va_local, cj] = fn(g_tr, g_va, y_arr)

        # Build test-fold predictions trained on FULL mature tr_idx
        Z_te = np.full((len(te_idx), n_c), np.nan, dtype=np.float64)
        for cj, (_, fn) in enumerate(component_preds):
            Z_te[:, cj] = fn(tr_idx, te_idx, y_arr)

        ok_in = np.all(np.isfinite(Z_in), axis=1)
        if int(np.sum(ok_in)) >= 40 and len(np.unique(y_arr[tr_idx][ok_in])) >= 2:
            meta = LogisticL2Model(l2=5.0).fit(Z_in[ok_in], y_arr[tr_idx][ok_in])
            p_te = meta.predict_proba(Z_te)
            raw_oof[te_idx] = p_te
            prob_oof[te_idx] = p_te
        else:
            # Simple equal-standardized average fallback when early inner-OOF is thin
            p_te = np.nanmean(Z_te, axis=1)
            raw_oof[te_idx] = p_te
            prob_oof[te_idx] = np.clip(p_te, 0.001, 0.999)

    return raw_oof, prob_oof


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-r5-jsonl", default=None, help="Full DEV Round-C R5_HYBRID winning LLM output JSONL")
    ap.add_argument("--llm-r0-jsonl", default=None, help="Full DEV Round-C R0_NONE single-doc LLM output JSONL")
    ap.add_argument("--llm-4b-r5-jsonl", default=None, help="Optional Full DEV Round-C Qwen3-4B R5_HYBRID output JSONL for apples-to-apples H2 & Q3 ablations")
    args = ap.parse_args()

    t0 = time.time()
    corp_dir = t09_data_dir("corpus")
    out_dir = t09_out_dir("prediction")

    print("[TS-T09-G 1/5] Loading enriched DEV risk master & cleaned texts...", flush=True)
    master = pd.read_parquet(corp_dir / "dev_risk_enriched_master.parquet").reset_index(drop=True)
    text_map: Dict[str, str] = {}
    with (corp_dir / "dev_risk_pdfs_parsed.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                text_map[str(obj["document_id"])] = str(obj.get("clean_text", ""))

    # Default paths for Round-C winning LLM outputs
    rc_dir = t09_colab_imported_dir("llm_round_c")
    p_llm_r5 = Path(args.llm_r5_jsonl) if args.llm_r5_jsonl else (rc_dir / "winner_full_dev_r5.jsonl")
    p_llm_r0 = Path(args.llm_r0_jsonl) if args.llm_r0_jsonl else (
        (rc_dir / "winner_full_dev_r0.jsonl") if (rc_dir / "winner_full_dev_r0.jsonl").exists() else (rc_dir / "qwen3_4b_full_dev_r0.jsonl")
    )
    p_llm_4b_r5 = Path(args.llm_4b_r5_jsonl) if args.llm_4b_r5_jsonl else (rc_dir / "qwen3_4b_full_dev_r5.jsonl")

    # Subsample A: ALL parse-OK PDFs (~1,494 total -> ~880 WF 2016-2021 mature!)
    df_pdf = master[master["t09_pdf_parse_ok"] & master["document_id"].astype(str).isin(text_map)].copy().reset_index(drop=True)
    pdf_ids = df_pdf["document_id"].astype(str).tolist()
    pdf_yrs = df_pdf["pub_year"].to_numpy(dtype=int)
    pdf_titles = df_pdf["title"].astype(str).tolist()
    pdf_bodies = [text_map[d][:5000] for d in pdf_ids]
    pdf_tb = [f"{t}\n{b}" for t, b in zip(pdf_titles, pdf_bodies)]

    # Primary & Secondary binary targets on df_pdf
    y_av15 = np.where(df_pdf["avoidable_ex_20d"].notna(), (df_pdf["avoidable_ex_20d"] <= -0.15).astype(float), np.nan)
    y_ex15 = np.where(df_pdf["ex_20d"].notna(), (df_pdf["ex_20d"] <= -0.15).astype(float), np.nan)
    y_mdd15 = np.where(df_pdf["future_rel_maxdd_20d"].notna(), (df_pdf["future_rel_maxdd_20d"] <= -0.15).astype(float), np.nan)
    y_ld2 = (df_pdf["max_consec_limit_down"] >= 2).astype(float).to_numpy()
    av_avoid20 = df_pdf["label_available_at_avoid20d"].astype(str).tolist()
    av_ex20 = df_pdf["label_available_at_ex20d"].astype(str).tolist()
    av_ex5 = df_pdf["label_available_at_ex5d"].astype(str).tolist()

    X_m0 = df_pdf[[c for c in M0_STRUCTURED_RISK_COLS if c in df_pdf.columns]].astype(float).to_numpy()
    X_m1, X_m2, X_body_rule = _build_m1_m2_features(df_pdf)

    # Load T09 Round-A dual embeddings on ALL 1,494 parse-OK PDFs
    emb_mats: Dict[str, Optional[np.ndarray]] = {}
    for mk in ("qwen3_emb_0.6b", "bge_m3"):
        for var in ("t09_risk_pdf_title", "t09_risk_pdf_body", "t09_risk_pdf_title_body"):
            mat, mm = _load_t09_embedding(mk, var, pdf_ids)
            emb_mats[f"{mk}__{var}"] = mat if (mat is not None and mm.mean() > 0.95) else None

    # Load Round-C LLM structured features (R0=M7, R5=M8, and optional 4B R5 for pure same-model H2 & Q3)
    X_m7_llm, m7_mask, m7_cols = _extract_llm_feature_matrix(df_pdf, p_llm_r0, include_hybrid=False)
    X_m8_llm, m8_mask, m8_cols = _extract_llm_feature_matrix(df_pdf, p_llm_r5, include_hybrid=True)
    X_m8_4b_llm, m8_4b_mask, _ = _extract_llm_feature_matrix(df_pdf, p_llm_4b_r5, include_hybrid=True)
    has_m7 = X_m7_llm is not None and float(m7_mask.mean()) > 0.80
    has_m8 = X_m8_llm is not None and float(m8_mask.mean()) > 0.80
    has_m8_4b = X_m8_4b_llm is not None and float(m8_4b_mask.mean()) > 0.80
    print(f"  Parse-OK PDFs={len(df_pdf)} | Embeddings loaded={sum(v is not None for v in emb_mats.values())}/6 | M7(R0)={has_m7} ({m7_mask.mean():.1%}) | M8(8B_R5)={has_m8} ({m8_mask.mean():.1%}) | M8_4B(4B_R5)={has_m8_4b} ({m8_4b_mask.mean():.1%})", flush=True)

    print("[TS-T09-G 2/5] Training & evaluating M0-M9 on Primary Target (`avoidable_ex_20d <= -15%`, strict mature WF)...", flush=True)
    preds_raw: Dict[str, np.ndarray] = {}
    preds_prob: Dict[str, np.ndarray] = {}

    # M0: Structured Risk Factors (LogisticL2 + RegularizedGBDT + ElasticNet)
    preds_raw["M0_Structured_Logit"], preds_prob["M0_Structured_Logit"] = walkforward_predict_tabular(
        X_m0, y_av15, pdf_yrs, av_avoid20, lambda: LogisticL2Model(l2=25.0), min_train=80
    )
    preds_raw["M0_Structured_GBDT"], preds_prob["M0_Structured_GBDT"] = walkforward_predict_tabular(
        X_m0, y_av15, pdf_yrs, av_avoid20,
        lambda: RegularizedGBDTModel(n_estimators=45, learning_rate=0.05, max_depth=3, min_samples_leaf=25, l2_reg=10.0, objective="logloss", seed=42),
        min_train=80,
    )
    # M1: Title & Category Rules
    preds_raw["M1_Title_Rules_Logit"], preds_prob["M1_Title_Rules_Logit"] = walkforward_predict_tabular(
        X_m1, y_av15, pdf_yrs, av_avoid20, lambda: LogisticL2Model(l2=20.0), min_train=80
    )
    # M2: Title Rules + PIT Historical Stats + Lifecycle + 10 Change Factors
    preds_raw["M2_Title_Hist_Logit"], preds_prob["M2_Title_Hist_Logit"] = walkforward_predict_tabular(
        X_m2, y_av15, pdf_yrs, av_avoid20, lambda: LogisticL2Model(l2=30.0), min_train=80
    )
    # M2b: Deterministic Body Rules + PIT History
    preds_raw["M2b_Body_Rules_Logit"], preds_prob["M2b_Body_Rules_Logit"] = walkforward_predict_tabular(
        X_body_rule, y_av15, pdf_yrs, av_avoid20, lambda: LogisticL2Model(l2=35.0), min_train=80
    )
    # M3: Title TF-IDF
    preds_raw["M3_Title_TFIDF"], preds_prob["M3_Title_TFIDF"] = walkforward_predict_text_tfidf(
        pdf_titles, y_av15, pdf_yrs, av_avoid20, alpha=25.0, max_features=3000, min_train=80
    )
    # M4: Body TF-IDF & Title+Body TF-IDF
    preds_raw["M4_Body_TFIDF"], preds_prob["M4_Body_TFIDF"] = walkforward_predict_text_tfidf(
        pdf_bodies, y_av15, pdf_yrs, av_avoid20, alpha=40.0, max_features=4500, min_train=80
    )
    preds_raw["M4b_TitleBody_TFIDF"], preds_prob["M4b_TitleBody_TFIDF"] = walkforward_predict_text_tfidf(
        pdf_tb, y_av15, pdf_yrs, av_avoid20, alpha=40.0, max_features=4500, min_train=80
    )

    # M5 (Qwen3-Embedding-0.6B) & M6 (BGE-M3): Title vs Body vs Title+Body
    emb_name_map = [
        ("M5a_Qwen3_Emb_Title", "qwen3_emb_0.6b__t09_risk_pdf_title"),
        ("M5b_Qwen3_Emb_Body", "qwen3_emb_0.6b__t09_risk_pdf_body"),
        ("M5c_Qwen3_Emb_TitleBody", "qwen3_emb_0.6b__t09_risk_pdf_title_body"),
        ("M6a_BGEM3_Title", "bge_m3__t09_risk_pdf_title"),
        ("M6b_BGEM3_Body", "bge_m3__t09_risk_pdf_body"),
        ("M6c_BGEM3_TitleBody", "bge_m3__t09_risk_pdf_title_body"),
    ]
    for mlabel, ekey in emb_name_map:
        mat = emb_mats.get(ekey)
        if mat is not None:
            preds_raw[mlabel], preds_prob[mlabel] = walkforward_predict_tabular(
                mat, y_av15, pdf_yrs, av_avoid20,
                lambda: UnitSphereEmbeddingRidge(alpha=10.0),
                min_train=80,
            )

    # M7 (Single-Doc LLM R0), M8_4B (4B History-Enhanced R5) & M8 (8B Winner History-Enhanced R5)
    if has_m7 and X_m7_llm is not None:
        preds_raw["M7_LLM_SingleDoc_Logit"], preds_prob["M7_LLM_SingleDoc_Logit"] = walkforward_predict_tabular(
            X_m7_llm, y_av15, pdf_yrs, av_avoid20, lambda: LogisticL2Model(l2=25.0), min_train=80
        )
    if has_m8_4b and X_m8_4b_llm is not None:
        preds_raw["M8d_LLM_4B_HistEnh_Logit"], preds_prob["M8d_LLM_4B_HistEnh_Logit"] = walkforward_predict_tabular(
            X_m8_4b_llm, y_av15, pdf_yrs, av_avoid20, lambda: LogisticL2Model(l2=25.0), min_train=80
        )
    if has_m8 and X_m8_llm is not None:
        preds_raw["M8_LLM_HistEnh_Logit"], preds_prob["M8_LLM_HistEnh_Logit"] = walkforward_predict_tabular(
            X_m8_llm, y_av15, pdf_yrs, av_avoid20, lambda: LogisticL2Model(l2=25.0), min_train=80
        )
        X_m8_plus_dyn = np.column_stack([X_m8_llm, df_pdf[[c for c in M2_HISTORY_DYNAMIC_COLS if c in df_pdf.columns]].astype(float).to_numpy()])
        preds_raw["M8b_LLM_HistEnh_PlusDyn_Logit"], preds_prob["M8b_LLM_HistEnh_PlusDyn_Logit"] = walkforward_predict_tabular(
            X_m8_plus_dyn, y_av15, pdf_yrs, av_avoid20, lambda: LogisticL2Model(l2=35.0), min_train=80
        )
        preds_raw["M8c_LLM_HistEnh_GBDT"], preds_prob["M8c_LLM_HistEnh_GBDT"] = walkforward_predict_tabular(
            X_m8_llm, y_av15, pdf_yrs, av_avoid20,
            lambda: RegularizedGBDTModel(n_estimators=40, learning_rate=0.05, max_depth=3, min_samples_leaf=25, l2_reg=10.0, objective="logloss", seed=42),
            min_train=80,
        )

    # M9: Strictly causal inner-OOF meta-stacking combinations (M0 + Rules + Best Emb + M8 LLM!)
    def _fn_m0(tr_i, te_i, yv):
        return LogisticL2Model(l2=25.0).fit(X_m0[tr_i], yv[tr_i]).predict_proba(X_m0[te_i])
    def _fn_m2(tr_i, te_i, yv):
        return LogisticL2Model(l2=30.0).fit(X_m2[tr_i], yv[tr_i]).predict_proba(X_m2[te_i])
    def _fn_m4(tr_i, te_i, yv):
        return CausalTFIDFRidge(mode="char", max_features=4500, min_df=3, alpha=40.0).fit(
            [pdf_tb[i] for i in tr_i], yv[tr_i]
        ).predict([pdf_tb[i] for i in te_i])

    # Pick best available body embedding (Qwen3 or BGE-M3) for stacker
    best_emb_mat = emb_mats.get("bge_m3__t09_risk_pdf_title_body")
    if best_emb_mat is None:
        best_emb_mat = emb_mats.get("qwen3_emb_0.6b__t09_risk_pdf_title_body")

    preds_raw["M9a_M0_Plus_M2_RulesHist"], preds_prob["M9a_M0_Plus_M2_RulesHist"] = _walkforward_meta_stack(
        [("M0", _fn_m0), ("M2", _fn_m2)], y_av15, pdf_yrs, av_avoid20
    )
    if best_emb_mat is not None:
        def _fn_emb(tr_i, te_i, yv):
            return UnitSphereEmbeddingRidge(alpha=10.0).fit(best_emb_mat[tr_i], yv[tr_i]).predict(best_emb_mat[te_i])
        preds_raw["M9b_M0_Plus_BestEmb"], preds_prob["M9b_M0_Plus_BestEmb"] = _walkforward_meta_stack(
            [("M0", _fn_m0), ("Emb", _fn_emb)], y_av15, pdf_yrs, av_avoid20
        )
    if has_m8 and X_m8_llm is not None:
        def _fn_m8(tr_i, te_i, yv):
            return LogisticL2Model(l2=25.0).fit(X_m8_llm[tr_i], yv[tr_i]).predict_proba(X_m8_llm[te_i])
        preds_raw["M9c_M0_Plus_M8_LLM"], preds_prob["M9c_M0_Plus_M8_LLM"] = _walkforward_meta_stack(
            [("M0", _fn_m0), ("M8", _fn_m8)], y_av15, pdf_yrs, av_avoid20
        )
        full_comps = [("M0", _fn_m0), ("M2", _fn_m2), ("M4", _fn_m4), ("M8", _fn_m8)]
        if best_emb_mat is not None:
            full_comps.append(("Emb", _fn_emb))
        preds_raw["M9_Full_M0_Rules_Sem_Stack"], preds_prob["M9_Full_M0_Rules_Sem_Stack"] = _walkforward_meta_stack(
            full_comps, y_av15, pdf_yrs, av_avoid20
        )
    elif best_emb_mat is not None:
        preds_raw["M9_Full_M0_Rules_Sem_Stack"], preds_prob["M9_Full_M0_Rules_Sem_Stack"] = _walkforward_meta_stack(
            [("M0", _fn_m0), ("M2", _fn_m2), ("M4", _fn_m4), ("Emb", _fn_emb)], y_av15, pdf_yrs, av_avoid20
        )

    # Exact Common WF Sample Mask across ALL evaluated models!
    common_wf = (pdf_yrs >= 2016) & (pdf_yrs <= 2021) & np.isfinite(y_av15)
    for sv in preds_prob.values():
        common_wf &= np.isfinite(sv)
    df_pdf.loc[common_wf, ["document_id", "security_id", "pub_date", "pub_year", "primary_category", "avoidable_ex_20d", "ex_20d"]].to_csv(
        out_dir / "g1_common_wf_sample_ids.csv", index=False
    )

    firms_c = df_pdf.loc[common_wf, "security_id"].to_numpy()
    dates_c = df_pdf.loc[common_wf, "pub_date"].astype(str).to_numpy()
    yrs_c = pdf_yrs[common_wf]
    y_c = y_av15[common_wf]
    av20_c = df_pdf.loc[common_wf, "avoidable_ex_20d"].to_numpy(dtype=np.float64)
    ex20_c = df_pdf.loc[common_wf, "ex_20d"].to_numpy(dtype=np.float64)
    pre10_c = df_pdf.loc[common_wf, "pre10_ex_ret"].to_numpy(dtype=np.float64)
    gap_c = df_pdf.loc[common_wf, "overnight_gap_ex"].to_numpy(dtype=np.float64)
    lock_c = df_pdf.loc[common_wf, "lockup_loss_ex"].to_numpy(dtype=np.float64)

    print(f"[TS-T09-G 3/5] Computing clustered/block CIs, Calibration/ECE, Paired Holm tests & Secondary targets (Common WF N={int(common_wf.sum())}, Pos={int(y_c.sum())}, Firms={len(set(firms_c))})...", flush=True)
    main_rows = []
    cal_curves: Dict[str, Any] = {}
    decomp_rows = []

    for mname, s_raw in preds_raw.items():
        p_hat = preds_prob[mname]
        sc = s_raw[common_wf]
        pc = p_hat[common_wf]
        met = evaluate_binary_risk_metrics(y_c, sc, probs=pc)
        cal = brier_and_ece(y_c, pc, n_bins=8)
        cal_curves[mname] = cal["bins"]
        ci_f = bootstrap_auc_ci(y_c, sc, clusters=firms_c, mode="firm_cluster", n_boot=1000, seed=42)
        ci_b = bootstrap_auc_ci(y_c, sc, dates=dates_c, mode="time_block", block_size_months=3, n_boot=1000, seed=43)

        # Economic loss-weighted metric: mean avoidable 20d excess return of top-15% risk alerts vs rest!
        q85 = float(np.quantile(sc, 0.85))
        hi_m = sc >= q85
        econ_top15_av20 = float(np.nanmean(av20_c[hi_m]))
        econ_rest_av20 = float(np.nanmean(av20_c[~hi_m]))
        # Loss-weighted score: sum(max(0, -avoidable_ex_20d) * rank_pct) / sum(max(0, -avoidable_ex_20d))
        loss_w = np.maximum(0.0, -av20_c)
        rk_p = pd.Series(sc).rank(pct=True).to_numpy()
        loss_wt_score = float(np.sum(loss_w * rk_p) / max(float(np.sum(loss_w)), 1e-12))

        main_rows.append({
            "Model": mname,
            "N_Common": met["n"],
            "Pos": met["pos"],
            "ROC_AUC": met["roc_auc"],
            "Firm_CI_Lo": ci_f.get("roc_ci_lo"),
            "Firm_CI_Hi": ci_f.get("roc_ci_hi"),
            "Block_CI_Lo": ci_b.get("roc_ci_lo"),
            "Block_CI_Hi": ci_b.get("roc_ci_hi"),
            "PR_AUC": met["pr_auc"],
            "Prec_Top10": met["prec_top10"],
            "Rec_Top10": met["rec_top10"],
            "Prec_Top20": met["prec_top20"],
            "Rec_Top20": met["rec_top20"],
            "Brier": met.get("brier"),
            "Brier_Skill": met.get("brier_skill"),
            "ECE": met.get("ece"),
            "Top15_Avoidable_Ex20_Pct": round(100.0 * econ_top15_av20, 3),
            "Spread_Top15_vs_Rest_Pct": round(100.0 * (econ_top15_av20 - econ_rest_av20), 3),
            "Loss_Weighted_RankScore": round(loss_wt_score, 4),
        })

        # Loss decomposition for top-15% alerts of each model (Pre-priced vs Gap vs Lockup vs Avoidable!)
        decomp_rows.append({
            "Model": mname,
            "Top15_N": int(hi_m.sum()),
            "Pre10_Priced_Pct": round(100.0 * float(np.nanmean(pre10_c[hi_m])), 3),
            "Overnight_Gap_Ex_Pct": round(100.0 * float(np.nanmean(gap_c[hi_m])), 3),
            "Lockup_Loss_Ex_Pct": round(100.0 * float(np.nanmean(lock_c[hi_m])), 3),
            "Raw_Ex20_Pct": round(100.0 * float(np.nanmean(ex20_c[hi_m])), 3),
            "Avoidable_Ex20_Pct": round(100.0 * econ_top15_av20, 3),
            "Avoidable_Share_of_PostClose_Pct": round(
                100.0 * (econ_top15_av20 / min(float(np.nanmean(lock_c[hi_m])) + econ_top15_av20, -1e-6)), 1
            ) if (float(np.nanmean(lock_c[hi_m])) + econ_top15_av20) < -1e-4 else np.nan,
        })

    df_main = pd.DataFrame(main_rows)
    df_main.to_csv(out_dir / "g1_primary_avoidable_tail15_m0_m9.csv", index=False)
    pd.DataFrame(decomp_rows).to_csv(out_dir / "g2_loss_decomposition_top15_alerts.csv", index=False)

    # Pre-registered Paired Hypothesis Comparisons with Holm-Bonferroni correction!
    pair_list = [
        ("H1_TFIDF_Body_vs_Title", "M4_Body_TFIDF", "M3_Title_TFIDF"),
        ("H1_Qwen3_TitleBody_vs_Title", "M5c_Qwen3_Emb_TitleBody", "M5a_Qwen3_Emb_Title"),
        ("H1_BGEM3_TitleBody_vs_Title", "M6c_BGEM3_TitleBody", "M6a_BGEM3_Title"),
        ("H2_Rules_Hist_vs_Title", "M2_Title_Hist_Logit", "M1_Title_Rules_Logit"),
        ("H2_LLM_4B_HistR5_vs_4B_SingleR0", "M8d_LLM_4B_HistEnh_Logit", "M7_LLM_SingleDoc_Logit"),
        ("H2_LLM_8B_HistR5_vs_SingleR0", "M8_LLM_HistEnh_Logit", "M7_LLM_SingleDoc_Logit"),
        ("Q3_LLM_8B_R5_vs_4B_R5", "M8_LLM_HistEnh_Logit", "M8d_LLM_4B_HistEnh_Logit"),
        ("H3_LLM_R5_vs_M2_RulesHist", "M8_LLM_HistEnh_Logit", "M2_Title_Hist_Logit"),
        ("H3_LLM_R5_vs_M4_BodyTFIDF", "M8_LLM_HistEnh_Logit", "M4b_TitleBody_TFIDF"),
        ("H3_LLM_R5_vs_M6_BGEM3", "M8_LLM_HistEnh_Logit", "M6c_BGEM3_TitleBody"),
        ("H3_BGEM3_vs_M2_RulesHist", "M6c_BGEM3_TitleBody", "M2_Title_Hist_Logit"),
        ("H4_M9a_M0PlusM2_vs_M0", "M9a_M0_Plus_M2_RulesHist", "M0_Structured_Logit"),
        ("H4_M9b_M0PlusEmb_vs_M0", "M9b_M0_Plus_BestEmb", "M0_Structured_Logit"),
        ("H4_M9c_M0PlusLLM_vs_M0", "M9c_M0_Plus_M8_LLM", "M0_Structured_Logit"),
        ("H4_M9Full_vs_M0", "M9_Full_M0_Rules_Sem_Stack", "M0_Structured_Logit"),
        ("H4_M9Full_vs_M9a_M0PlusM2", "M9_Full_M0_Rules_Sem_Stack", "M9a_M0_Plus_M2_RulesHist"),
    ]
    pair_rows = []
    for cname, ma, mb in pair_list:
        if ma not in preds_raw or mb not in preds_raw:
            continue
        pf = paired_auc_diff_bootstrap(y_c, preds_raw[ma][common_wf], preds_raw[mb][common_wf], clusters=firms_c, mode="firm_cluster", n_boot=1000, seed=101)
        pb = paired_auc_diff_bootstrap(y_c, preds_raw[ma][common_wf], preds_raw[mb][common_wf], dates=dates_c, mode="time_block", block_size_months=3, n_boot=1000, seed=102)
        pair_rows.append({
            "Comparison": cname, "Model_A": ma, "Model_B": mb,
            "AUC_A": pf["auc_a"], "AUC_B": pf["auc_b"], "Diff_ROC": pf["diff_roc"],
            "Firm_CI_Lo": pf["roc_diff_ci_lo"], "Firm_CI_Hi": pf["roc_diff_ci_hi"], "Firm_p": pf["p_two_sided"],
            "Block_CI_Lo": pb["roc_diff_ci_lo"], "Block_CI_Hi": pb["roc_diff_ci_hi"], "Block_p": pb["p_two_sided"],
            "Diff_PR": pf["diff_pr"],
        })
    df_pairs = pd.DataFrame(pair_rows)
    if len(df_pairs):
        df_pairs["Firm_p_Holm"] = holm_bonferroni(df_pairs["Firm_p"].to_list())
        df_pairs["Block_p_Holm"] = holm_bonferroni(df_pairs["Block_p"].to_list())
    df_pairs.to_csv(out_dir / "g3_paired_comparisons_holm.csv", index=False)

    # Yearly & LOYO stability for key models
    loyo_frames = []
    for mn in ["M0_Structured_Logit", "M1_Title_Rules_Logit", "M2_Title_Hist_Logit", "M4b_TitleBody_TFIDF",
               "M5c_Qwen3_Emb_TitleBody", "M6c_BGEM3_TitleBody", "M7_LLM_SingleDoc_Logit",
               "M8_LLM_HistEnh_Logit", "M9_Full_M0_Rules_Sem_Stack"]:
        if mn in preds_raw:
            ly = leave_one_year_out_auc(y_c, preds_raw[mn][common_wf], yrs_c)
            ly.insert(0, "Model", mn)
            loyo_frames.append(ly)
    df_loyo = pd.concat(loyo_frames, ignore_index=True) if loyo_frames else pd.DataFrame()
    df_loyo.to_csv(out_dir / "g3_yearly_and_loyo_stability.csv", index=False)

    # Category stability (Material vs Routine/Non-material subsamples!)
    cat_rows = []
    for sub_lbl, sub_m in [
        ("MATERIAL_RISK_ONLY", df_pdf.loc[common_wf, "is_material_risk"].to_numpy(dtype=bool)),
        ("ROUTINE_NONMATERIAL_ONLY", (~df_pdf.loc[common_wf, "is_material_risk"]).to_numpy(dtype=bool)),
    ]:
        for mn in preds_raw.keys():
            sc = preds_raw[mn][common_wf][sub_m]
            yc_s = y_c[sub_m]
            met_s = evaluate_binary_risk_metrics(yc_s, sc)
            cat_rows.append({"Subset": sub_lbl, "Model": mn, "N": met_s["n"], "Pos": met_s["pos"], "ROC_AUC": met_s["roc_auc"], "PR_AUC": met_s["pr_auc"]})
    pd.DataFrame(cat_rows).to_csv(out_dir / "g3_material_vs_routine_subsamples.csv", index=False)

    # Secondary Targets Evaluation (Ex20<= -15%, RelMaxDD<= -15%, ConsecLD>=2, Continuous 5/10/20/60d RankIC!)
    print("[TS-T09-G 4/5] Evaluating secondary targets (Ex20, RelMaxDD, LimitDown, 5/10/20/60d RankIC)...", flush=True)
    sec_rows = []
    for mn, s_raw in preds_raw.items():
        sc = s_raw[common_wf]
        # Binary secondary targets using same causal risk score (testing transferability across tail definitions!)
        m_ex20 = evaluate_binary_risk_metrics(y_ex15[common_wf], sc)
        m_mdd = evaluate_binary_risk_metrics(y_mdd15[common_wf], sc)
        m_ld = evaluate_binary_risk_metrics(y_ld2[common_wf], sc)
        dv = df_pdf.loc[common_wf, "future_downside_vol_20d"].to_numpy(dtype=np.float64)
        y_dv = np.where(np.isfinite(dv), (dv >= float(np.nanquantile(dv, 0.75))).astype(float), np.nan)
        m_dv = evaluate_binary_risk_metrics(y_dv, sc)
        row_s = {
            "Model": mn,
            "ROC_Ex20_Tail15": m_ex20["roc_auc"],
            "ROC_RelMaxDD_15": m_mdd["roc_auc"],
            "ROC_DownsideVol_TopQ": m_dv["roc_auc"],
            "ROC_ConsecLD_Ge2": m_ld["roc_auc"],
        }
        for h in (5, 10, 20, 60):
            yh = df_pdf.loc[common_wf, f"avoidable_ex_{h}d"].to_numpy(dtype=np.float64)
            mk = np.isfinite(yh) & np.isfinite(sc)
            row_s[f"RankIC_AvoidEx_{h}d"] = round(float(spearmanr(-sc[mk], yh[mk]).statistic), 4) if int(mk.sum()) >= 30 else np.nan
        sec_rows.append(row_s)
    pd.DataFrame(sec_rows).to_csv(out_dir / "g2_secondary_targets_m0_m9.csv", index=False)

    # Full-Universe 4,256 DEV Events Benchmark (ZERO selection bias to parsed PDFs!)
    print("[TS-T09-G 5/5] Running Full-4,256 Universe Benchmark & saving OOF scores for TS-T09-H...", flush=True)
    all_ids = master["document_id"].astype(str).tolist()
    all_yrs = master["pub_year"].to_numpy(dtype=int)
    y_all_av15 = np.where(master["avoidable_ex_20d"].notna(), (master["avoidable_ex_20d"] <= -0.15).astype(float), np.nan)
    av_all_20 = master["label_available_at_avoid20d"].astype(str).tolist()
    X_all_m0 = master[[c for c in M0_STRUCTURED_RISK_COLS if c in master.columns]].astype(float).to_numpy()
    X_all_m1, X_all_m2, _ = _build_m1_m2_features(master)

    all_preds_p: Dict[str, np.ndarray] = {}
    _, all_preds_p["All_M0_Structured_Logit"] = walkforward_predict_tabular(X_all_m0, y_all_av15, all_yrs, av_all_20, lambda: LogisticL2Model(l2=30.0), min_train=150)
    _, all_preds_p["All_M1_Title_Rules"] = walkforward_predict_tabular(X_all_m1, y_all_av15, all_yrs, av_all_20, lambda: LogisticL2Model(l2=25.0), min_train=150)
    _, all_preds_p["All_M2_Title_Hist"] = walkforward_predict_tabular(X_all_m2, y_all_av15, all_yrs, av_all_20, lambda: LogisticL2Model(l2=35.0), min_train=150)
    _, all_preds_p["All_M3_Title_TFIDF"] = walkforward_predict_text_tfidf(master["title"].astype(str).tolist(), y_all_av15, all_yrs, av_all_20, alpha=30.0, max_features=3500, min_train=150)

    # BGE-M3 all 4,256 titles (from T08) + override with T09 body where parsed
    mat_t8, _ = load_colab_embedding_matrix("bge_m3", "risk_titles_all", all_ids, imported_root=t08_colab_imported_dir())
    if mat_t8 is not None:
        _, all_preds_p["All_M6_BGEM3_AllTitles"] = walkforward_predict_tabular(
            mat_t8, y_all_av15, all_yrs, av_all_20, lambda: UnitSphereEmbeddingRidge(alpha=15.0), min_train=150
        )

    # Full-coverage hybrid probabilities on ALL 4,256 events (replacing parsed PDF rows with their strict OOF body/LLM/M9 prob!)
    pdf_oof_df = df_pdf[["document_id"]].copy()
    for mn, pv in preds_prob.items():
        pdf_oof_df[f"prob_{mn}"] = pv
        pdf_oof_df[f"raw_{mn}"] = preds_raw[mn]

    oof_export = master[[
        "document_id", "security_id", "stock_code", "sid", "pub_date", "pub_year",
        "first_tradable_at", "t0", "t_first_sell", "primary_category", "is_material_risk",
        "is_routine_trading", "novelty_status", "lifecycle_stage_rule", "risk_direction_rule",
        "t09_pdf_parse_ok", "t09_severity_pdf_enriched", "severity_title_novelty",
        "ex_20d", "avoidable_ex_20d", "can_sell_day0", "locked_days",
    ]].copy()
    for mn, pv in all_preds_p.items():
        oof_export[f"prob_{mn}"] = pv
    oof_export = oof_export.merge(pdf_oof_df, on="document_id", how="left")

    # Full-universe fallback columns for portfolio P5/P6/P7/P8 (uses PDF model when parsed, else falls back cleanly to M2/AllTitle — ZERO missing-data cheating!)
    for full_col, pdf_col, fb_col in [
        ("prob_FullCov_P5_BestEmb", "prob_M6c_BGEM3_TitleBody", "prob_All_M6_BGEM3_AllTitles"),
        ("prob_FullCov_P6_LLM_R0", "prob_M7_LLM_SingleDoc_Logit", "prob_All_M1_Title_Rules"),
        ("prob_FullCov_P7_LLM_R5", "prob_M8_LLM_HistEnh_Logit", "prob_All_M2_Title_Hist"),
        ("prob_FullCov_P8_Struct_Sem", "prob_M9_Full_M0_Rules_Sem_Stack", "prob_All_M0_Structured_Logit"),
    ]:
        if pdf_col in oof_export.columns and fb_col in oof_export.columns:
            oof_export[full_col] = np.where(oof_export[pdf_col].notna(), oof_export[pdf_col], oof_export[fb_col])

    oof_export.to_parquet(out_dir / "t09_g_oof_risk_scores_2016_2021.parquet", index=False)

    # Full-4256 summary metrics
    wf_all_m = (all_yrs >= 2016) & (all_yrs <= 2021) & np.isfinite(y_all_av15)
    full_u_rows = []
    for col in [c for c in oof_export.columns if c.startswith("prob_All_") or c.startswith("prob_FullCov_")]:
        pv = oof_export.loc[wf_all_m, col].to_numpy(dtype=np.float64)
        met_u = evaluate_binary_risk_metrics(y_all_av15[wf_all_m], pv, probs=pv)
        full_u_rows.append({"Model": col.replace("prob_", ""), **met_u})
    df_full_u = pd.DataFrame(full_u_rows)
    df_full_u.to_csv(out_dir / "g1_full_4256_universe_metrics.csv", index=False)

    # Power & ICC diagnostics on Common WF sample
    icc_wf = repeat_event_icc(y_c, firms_c)
    mde_wf = auc_mde_power(int(y_c.sum()), int(len(y_c) - y_c.sum()), baseline_auc=0.62, paired_corr=0.60)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_WF_2016_2021_STRICT_MATURE_ONLY",
        "common_wf_n": int(common_wf.sum()),
        "common_wf_pos": int(y_c.sum()),
        "common_wf_firms": int(len(set(firms_c))),
        "has_m7_single_doc_llm": has_m7,
        "has_m8_hist_enh_llm": has_m8,
        "has_m8_4b_hist_enh_llm": has_m8_4b,
        "icc_common_wf": icc_wf,
        "mde_power_common_wf": mde_wf,
        "primary_m0_m9": main_rows,
        "paired_comparisons_holm": df_pairs.to_dict(orient="records") if len(df_pairs) else [],
        "full_universe_4256": full_u_rows,
        "calibration_curves": cal_curves,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "t09_g_risk_prediction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== TS-T09-G1 Primary Target (`avoidable_ex_20d <= -15%`) Common WF Comparison ===")
    print(df_main[["Model", "N_Common", "Pos", "ROC_AUC", "Firm_CI_Lo", "Firm_CI_Hi", "PR_AUC", "Prec_Top20", "Brier_Skill", "ECE", "Top15_Avoidable_Ex20_Pct"]].to_string(index=False))
    if len(df_pairs):
        print("\n=== TS-T09-G3 Paired Hypothesis Tests (Holm-Bonferroni) ===")
        print(df_pairs[["Comparison", "AUC_A", "AUC_B", "Diff_ROC", "Firm_CI_Lo", "Firm_CI_Hi", "Firm_p", "Firm_p_Holm", "Block_p"]].to_string(index=False))
    print("\n=== Full-4256 Universe Coverage Benchmark ===")
    print(df_full_u[["Model", "n", "pos", "roc_auc", "pr_auc", "prec_top20", "brier_skill", "ece"]].to_string(index=False))


if __name__ == "__main__":
    main()
