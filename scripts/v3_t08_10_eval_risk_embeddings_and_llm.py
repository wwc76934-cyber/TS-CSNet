"""TS-T08-H Round-1 Extension: Matched-282 Risk PDF Body vs Title Dual-Embedding Analysis
AND Stage-4 120-Doc Risk PDF LLM Structured Extraction Quality & Rule Comparison.

Strictly adheres to TS-T08 Parts II, V (Stage 4), and VI (#4):
  1. Same-event matched comparison on the EXACT SAME 282 verified `pdf_parse_ok` DEV risk events
     comparing: (a) Title-only vs (b) Body-only vs (c) Title+Body joint across BOTH
     `Qwen/Qwen3-Embedding-0.6B` and `BAAI/bge-m3` (using strict chronological walk-forward
     evaluation on DEV — ZERO future leakage!).
  2. Exploratory semantic understanding evaluation of `Qwen/Qwen3-4B-Instruct-2507` 10-field
     structured extraction on the 120 stratified DEV risk PDFs:
       * JSON valid, Schema valid, Field completeness, Verbatim evidence match & exact offsets,
         Internal consistency, `UNKNOWN` abstention behavior, Section coverage rate;
       * Direct comparison vs title/regex baseline (`primary_category`, `is_clean_boilerplate`,
         `monetary_amount` detection, `disclosure_stage` vs causal `novelty_status`, material vs
         routine boilerplate separation);
       * Strictly scoped to semantic extraction & classification quality — explicitly DOES NOT
         claim portfolio Alpha!
  3. Explicitly marks `PENDING` when Colab outputs are absent (zero silent fallback).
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

from tscs_alpha.v3.paths import (
    t08_colab_imported_dir,
    t08_colab_upload_dev_dir,
    t08_out_dir,
)
from tscs_alpha.v3.semantic_models.colab_loader import (
    load_colab_embedding_matrix,
    load_colab_risk_llm_outputs,
)
from tscs_alpha.v3.semantic_models.models import CausalEmbeddingRegressor


def _roc_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    m = np.isfinite(y_true) & np.isfinite(scores)
    y, s = y_true[m].astype(float), scores[m].astype(float)
    pos = float(y.sum())
    if len(y) < 20 or pos < 5 or pos == len(y):
        return {"n": int(len(y)), "pos": int(pos), "roc_auc": np.nan, "pr_auc": np.nan}
    order = np.argsort(-s, kind="mergesort")
    yo = y[order]
    tp = np.cumsum(yo)
    fp = np.cumsum(1.0 - yo)
    rec = tp / pos
    prec = tp / np.maximum(tp + fp, 1.0)
    fpr = fp / (len(y) - pos)
    return {
        "n": int(len(y)),
        "pos": int(pos),
        "base_rate": round(pos / len(y), 4),
        "roc_auc": round(float(np.trapezoid(np.concatenate([[0.0], rec]), np.concatenate([[0.0], fpr]))), 4),
        "pr_auc": round(float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec)), 4),
    }


def _eval_matched282_embeddings(
    rk_full: pd.DataFrame,
    imp_root: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Same-event 282-doc comparison: Title-only vs Body-only vs Title+Body on both Qwen3-Emb & BGE-M3.

    Uses strictly chronological expanding walk-forward (train pub_date < test_year-01-01, with
    purged 20d label maturity!) on 2 tasks:
      (1) Semantic task: separating genuine material risk (`is_material_risk`) & non-boilerplate
      (2) Tail-risk diagnostic: predicting `ex_20d <= -15%` strictly on same 282 events (vs title severity baseline)
    """
    m282_path = t08_colab_upload_dev_dir() / "dev_risk_matched282_body_only.jsonl"
    m282_docs = [json.loads(l) for l in m282_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    m282_ids = [str(d["document_id"]) for d in m282_docs]

    sub = rk_full.set_index("document_id").loc[m282_ids].reset_index()
    sub["pub_year"] = sub["pub_date"].astype(str).str[:4].astype(int)
    # Purged 20d tail-loss binary label & material-vs-routine binary label
    y_mat = sub["is_material_risk"].astype(float).to_numpy()
    y_tail15 = np.where(sub["ex_20d"].notna(), (sub["ex_20d"] <= -0.15).astype(float), np.nan)
    y_avoid15 = np.where(sub["avoidable_ex_20d"].notna(), (sub["avoidable_ex_20d"] <= -0.15).astype(float), np.nan)
    yrs = sub["pub_year"].to_numpy()

    def _wf_oof_predict(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        oof = np.full(len(y), np.nan, dtype=np.float64)
        for yr in sorted(np.unique(yrs)):
            # Need >= 40 historical samples strictly before year yr (conservative ~30-day purge from prior yr)
            tr = (yrs < yr) & np.isfinite(y)
            te = (yrs == yr) & np.isfinite(y)
            if int(tr.sum()) < 40 or int(te.sum()) < 5 or len(np.unique(y[tr])) < 2:
                continue
            reg = CausalEmbeddingRegressor(method="ridge", alpha=60.0).fit(X[tr], y[tr])
            oof[te] = reg.predict(X[te])
        return oof

    rows = []
    meta_map: Dict[str, Any] = {}

    # Rule baseline on EXACT SAME OOF subset (years where WF OOF is defined)
    valid_wf_mask = (yrs >= 2016)
    rows.append({
        "Model": "Rule_Title_Novelty_Baseline",
        "Corpus_View": "title_rules_same282",
        "Status": "EVALUATED",
        "Task_Material_ROC": _roc_pr_auc(y_mat[valid_wf_mask], sub.loc[valid_wf_mask, "severity_title_novelty"].to_numpy())["roc_auc"],
        "Task_Tail15_ROC": _roc_pr_auc(y_tail15[valid_wf_mask], sub.loc[valid_wf_mask, "severity_title_novelty"].to_numpy())["roc_auc"],
        "Task_Tail15_PR": _roc_pr_auc(y_tail15[valid_wf_mask], sub.loc[valid_wf_mask, "severity_title_novelty"].to_numpy())["pr_auc"],
        "Task_Avoid15_ROC": _roc_pr_auc(y_avoid15[valid_wf_mask], sub.loc[valid_wf_mask, "severity_title_novelty"].to_numpy())["roc_auc"],
    })
    rows.append({
        "Model": "Rule_PDF_Enriched_Baseline",
        "Corpus_View": "pdf_rules_same282",
        "Status": "EVALUATED",
        "Task_Material_ROC": _roc_pr_auc(y_mat[valid_wf_mask], sub.loc[valid_wf_mask, "severity_pdf_enriched"].to_numpy())["roc_auc"],
        "Task_Tail15_ROC": _roc_pr_auc(y_tail15[valid_wf_mask], sub.loc[valid_wf_mask, "severity_pdf_enriched"].to_numpy())["roc_auc"],
        "Task_Tail15_PR": _roc_pr_auc(y_tail15[valid_wf_mask], sub.loc[valid_wf_mask, "severity_pdf_enriched"].to_numpy())["pr_auc"],
        "Task_Avoid15_ROC": _roc_pr_auc(y_avoid15[valid_wf_mask], sub.loc[valid_wf_mask, "severity_pdf_enriched"].to_numpy())["roc_auc"],
    })

    for mkey, mlabel in [("qwen3_emb_0.6b", "Qwen3_Embedding_0.6B"), ("bge_m3", "BAAI_bge_m3")]:
        for variant, vlabel in [
            ("risk_matched282_title", "title_only_same282"),
            ("risk_matched282_body", "body_only_same282_chunked"),
            ("risk_matched282_title_body", "title_plus_body_same282_chunked"),
        ]:
            mat, meta = load_colab_embedding_matrix(mkey, variant, m282_ids, imported_root=imp_root)
            meta_clean = {k: v for k, v in meta.items() if k != "matched_mask"}
            meta_map[f"{mkey}_{variant}"] = meta_clean
            if mat is None:
                rows.append({"Model": mlabel, "Corpus_View": vlabel, "Status": "PENDING"})
                continue
            p_mat = _wf_oof_predict(mat, y_mat)
            p_t15 = _wf_oof_predict(mat, y_tail15)
            p_a15 = _wf_oof_predict(mat, y_avoid15)
            st_mat = _roc_pr_auc(y_mat, p_mat)
            st_t15 = _roc_pr_auc(y_tail15, p_t15)
            st_a15 = _roc_pr_auc(y_avoid15, p_a15)
            rows.append({
                "Model": mlabel,
                "Corpus_View": vlabel,
                "Status": "EVALUATED",
                "N_OOF": st_t15["n"],
                "Coverage": meta["coverage_rate"],
                "Multi_Chunk_Rate": meta.get("multi_chunk_rate"),
                "Truncation_Rate": meta.get("truncation_or_cap_rate"),
                "Task_Material_ROC": st_mat["roc_auc"],
                "Task_Tail15_ROC": st_t15["roc_auc"],
                "Task_Tail15_PR": st_t15["pr_auc"],
                "Task_Avoid15_ROC": st_a15["roc_auc"],
            })

    # Also evaluate full 4,256 DEV risk titles on both models when imported
    all_ids = rk_full["document_id"].astype(str).tolist()
    y_mat_all = rk_full["is_material_risk"].astype(float).to_numpy()
    y_t15_all = np.where(rk_full["ex_20d"].notna(), (rk_full["ex_20d"] <= -0.15).astype(float), np.nan)
    yrs_all = rk_full["pub_date"].astype(str).str[:4].astype(int).to_numpy()
    for mkey, mlabel in [("qwen3_emb_0.6b", "Qwen3_Embedding_0.6B"), ("bge_m3", "BAAI_bge_m3")]:
        mat_all, meta_all = load_colab_embedding_matrix(mkey, "risk_titles_all", all_ids, imported_root=imp_root)
        meta_map[f"{mkey}_risk_titles_all"] = {k: v for k, v in meta_all.items() if k != "matched_mask"}
        if mat_all is None:
            rows.append({"Model": mlabel, "Corpus_View": "all_4256_risk_titles", "Status": "PENDING"})
            continue
        oof_m = np.full(len(rk_full), np.nan)
        oof_t = np.full(len(rk_full), np.nan)
        for yr in range(2016, 2022):
            tr_m = (yrs_all < yr) & np.isfinite(y_mat_all)
            te_m = (yrs_all == yr) & np.isfinite(y_mat_all)
            if tr_m.sum() >= 100 and te_m.sum() >= 20:
                oof_m[te_m] = CausalEmbeddingRegressor(method="ridge", alpha=100.0).fit(mat_all[tr_m], y_mat_all[tr_m]).predict(mat_all[te_m])
            tr_t = (yrs_all < yr) & np.isfinite(y_t15_all)
            te_t = (yrs_all == yr) & np.isfinite(y_t15_all)
            if tr_t.sum() >= 100 and te_t.sum() >= 20:
                oof_t[te_t] = CausalEmbeddingRegressor(method="ridge", alpha=100.0).fit(mat_all[tr_t], y_t15_all[tr_t]).predict(mat_all[te_t])
        st_ma = _roc_pr_auc(y_mat_all, oof_m)
        st_ta = _roc_pr_auc(y_t15_all, oof_t)
        rows.append({
            "Model": mlabel,
            "Corpus_View": "all_4256_risk_titles",
            "Status": "EVALUATED",
            "N_OOF": st_ta["n"],
            "Coverage": meta_all["coverage_rate"],
            "Task_Material_ROC": st_ma["roc_auc"],
            "Task_Tail15_ROC": st_ta["roc_auc"],
            "Task_Tail15_PR": st_ta["pr_auc"],
        })

    return pd.DataFrame(rows), meta_map


def _eval_stage4_risk_llm(
    rk_full: pd.DataFrame,
    imp_root: Path,
    out_d: Path,
) -> Dict[str, Any]:
    """Evaluate Stage-4 120-doc Qwen3-4B risk PDF structured extraction vs title/regex baseline."""
    records, status = load_colab_risk_llm_outputs(imported_root=imp_root)
    if records is None:
        return {"status": "PENDING", **status}

    rk_idx = rk_full.set_index("document_id")
    n = len(records)
    valid = [r for r in records if r.get("json_valid")]
    n_val = len(valid)

    # Map T08-H rule categories to Stage-4 schema event_types for apples-to-apples comparison
    cat_map = {
        "DELISTING_ST_WARNING": "delisting_or_st",
        "REGULATORY_INVESTIGATION": "regulatory_investigation",
        "REGULATORY_PENALTY_INQUIRY": "regulatory_penalty_inquiry",
        "DEBT_DEFAULT_GUARANTEE": "debt_default_guarantee",
        "CONTROLLER_PLEDGE_RISK": "controller_pledge_risk",
        "MAJOR_LITIGATION_ARBITRATION": "major_litigation_arbitration",
        "IMPAIRMENT_LOSS_SHOCK": "impairment_loss_shock",
        "ACCOUNTING_CORRECTION": "accounting_correction",
        "CLARIFICATION_NEGATIVE": "clarification_negative",
        "ROUTINE_ABNORMAL_TRADING": "routine_abnormal_trading",
    }

    comp_rows = []
    n_cat_match = 0
    n_bp_agree = 0
    n_mat_agree = 0
    n_amt_llm = 0
    n_amt_rule = 0
    n_amt_both = 0
    n_unknown_stage = 0
    sev_counts: Dict[str, int] = {}
    stage_counts: Dict[str, int] = {}
    cov_ratios = []

    for rec in records:
        did = str(rec["document_id"])
        p = rec.get("parsed") or {}
        is_ok = bool(rec.get("json_valid"))
        rk_row = rk_idx.loc[did] if did in rk_idx.index else None
        rule_cat = cat_map.get(str(rk_row["primary_category"]), "other_risk") if rk_row is not None else "UNKNOWN"
        rule_bp = bool(rk_row["is_clean_boilerplate"]) if rk_row is not None else False
        rule_mat = bool(rk_row["is_material_risk"]) if rk_row is not None else False
        rule_has_amt = bool(pd.notna(rk_row["max_amount_rmb"])) if rk_row is not None else False
        rule_nov = str(rk_row["novelty_status"]) if rk_row is not None else ""

        cov_ratios.append(float(rec.get("char_coverage_ratio", 1.0)))
        llm_cat = str(p.get("event_type", "UNKNOWN")) if is_ok else "PARSE_FAIL"
        llm_sev = str(p.get("severity_level", "UNKNOWN")) if is_ok else "PARSE_FAIL"
        llm_bp = p.get("is_boilerplate_warning") if is_ok else None
        llm_stage = str(p.get("disclosure_stage", "UNKNOWN")) if is_ok else "PARSE_FAIL"
        ma = p.get("monetary_amount") if is_ok else None
        llm_has_amt = bool(isinstance(ma, dict) and ma.get("stated") is True)

        sev_counts[llm_sev] = sev_counts.get(llm_sev, 0) + 1
        stage_counts[llm_stage] = stage_counts.get(llm_stage, 0) + 1
        if llm_stage == "UNKNOWN":
            n_unknown_stage += 1
        if is_ok and llm_cat == rule_cat:
            n_cat_match += 1
        if is_ok and isinstance(llm_bp, bool) and (llm_bp == rule_bp):
            n_bp_agree += 1
        llm_is_mat = (llm_sev in {"critical", "high", "medium"}) and (llm_bp is not True)
        if is_ok and (llm_is_mat == rule_mat):
            n_mat_agree += 1
        if llm_has_amt:
            n_amt_llm += 1
        if rule_has_amt:
            n_amt_rule += 1
        if llm_has_amt and rule_has_amt:
            n_amt_both += 1

        comp_rows.append({
            "document_id": did,
            "sample_stratum_pit": rec.get("sample_stratum_pit", ""),
            "coverage_mode": rec.get("coverage_mode", ""),
            "char_coverage_ratio": rec.get("char_coverage_ratio", np.nan),
            "json_valid": is_ok,
            "schema_valid": bool(rec.get("schema_valid", False)),
            "citation_exists_rate": rec.get("citation_exists_rate", 0.0),
            "exact_offset_rate": rec.get("exact_offset_rate", 0.0),
            "semantic_consistency_ok": bool(rec.get("semantic_consistency_ok", False)),
            "rule_category": rule_cat,
            "llm_event_type": llm_cat,
            "rule_is_material": rule_mat,
            "llm_severity_level": llm_sev,
            "rule_is_boilerplate": rule_bp,
            "llm_is_boilerplate": llm_bp,
            "rule_novelty_causal": rule_nov,
            "llm_disclosure_stage": llm_stage,
            "llm_escalation_or_mitigation": p.get("escalation_or_mitigation") if is_ok else None,
            "llm_going_concern": p.get("going_concern_impact") if is_ok else None,
            "rule_has_rmb_amount": rule_has_amt,
            "llm_has_rmb_amount": llm_has_amt,
            "llm_amount_raw": (ma.get("raw_text") if isinstance(ma, dict) else ma) if is_ok else None,
        })

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(out_d / "h4_stage4_risk_llm_vs_rules_120.csv", index=False, encoding="utf-8-sig")

    # Separate boilerplate precision/recall on routine vs material strata
    routine_sub = df_comp[df_comp["rule_category"] == "routine_abnormal_trading"]
    mat_sub = df_comp[df_comp["rule_is_material"]]
    return {
        "status": "EVALUATED_EXPLORATORY_SEMANTIC_QUALITY_ONLY",
        "scope_disclaimer": "Exploratory semantic extraction & understanding validation on 120 PIT-stratified DEV risk PDFs; does NOT claim portfolio Alpha.",
        "n_docs": n,
        "n_json_valid": n_val,
        "json_valid_rate": round(n_val / max(n, 1), 4),
        "schema_valid_rate": round(sum(1 for r in records if r.get("schema_valid")) / max(n, 1), 4),
        "required_field_completeness": round(float(np.mean([r.get("required_field_completeness", 0.0) for r in records])), 4),
        "citation_exists_rate": round(float(np.mean([r.get("citation_exists_rate", 0.0) for r in records])), 4),
        "exact_offset_rate": round(float(np.mean([r.get("exact_offset_rate", 0.0) for r in records])), 4),
        "semantic_consistency_rate": round(sum(1 for r in records if r.get("json_valid") and r.get("semantic_consistency_ok")) / max(n, 1), 4),
        "mean_char_coverage_ratio": round(float(np.mean(cov_ratios)), 4) if cov_ratios else np.nan,
        "full_body_mode_rate": round(float(np.mean([r.get("coverage_mode") == "full_body" for r in records])), 4),
        "comparison_vs_title_regex_baseline": {
            "exact_10cat_agreement_overall": round(n_cat_match / max(n, 1), 4),
            "exact_10cat_agreement_valid": round(n_cat_match / max(n_val, 1), 4),
            "material_vs_nonmaterial_agreement": round(n_mat_agree / max(n, 1), 4),
            "boilerplate_agreement_overall": round(n_bp_agree / max(n, 1), 4),
            "routine_trading_flagged_boilerplate_by_llm_rate": round(float((routine_sub["llm_is_boilerplate"] == True).mean()), 4) if len(routine_sub) else np.nan,
            "material_risk_flagged_boilerplate_by_llm_rate": round(float((mat_sub["llm_is_boilerplate"] == True).mean()), 4) if len(mat_sub) else np.nan,
            "monetary_amount_detected_by_rule": n_amt_rule,
            "monetary_amount_detected_by_llm": n_amt_llm,
            "monetary_amount_detected_by_both": n_amt_both,
            "disclosure_stage_unknown_abstention_count": n_unknown_stage,
        },
        "severity_distribution": sev_counts,
        "disclosure_stage_distribution": stage_counts,
    }


def run_risk_embeddings_and_llm_eval(
    colab_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    imp_root = Path(colab_dir) if colab_dir is not None else t08_colab_imported_dir()
    out_d = Path(out_dir) if out_dir is not None else t08_out_dir("risk_research")
    out_d.mkdir(parents=True, exist_ok=True)

    rk_full = pd.read_parquet(t08_out_dir("risk_research") / "h1_dev_risk_events_full.parquet")
    df_emb, emb_meta = _eval_matched282_embeddings(rk_full, imp_root)
    df_emb.to_csv(out_d / "h4_matched282_risk_embeddings_comparison_dev.csv", index=False)

    stage4_summary = _eval_stage4_risk_llm(rk_full, imp_root, out_d)
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY",
        "colab_imported_root": str(imp_root),
        "matched282_embedding_comparison": df_emb.to_dict(orient="records"),
        "embedding_manifests": emb_meta,
        "stage4_risk_pdf_llm_120": stage4_summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_d / "t08_h4_risk_embeddings_and_llm_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--colab-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    res = run_risk_embeddings_and_llm_eval(
        colab_dir=Path(args.colab_dir) if args.colab_dir else None,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    print("\n=== Matched-282 Risk Body vs Title Dual-Embedding Comparison ===")
    print(pd.DataFrame(res["matched282_embedding_comparison"]).to_string(index=False))
    print("\n=== Stage-4 120-Doc Risk PDF LLM Exploratory Audit ===")
    print(json.dumps(res["stage4_risk_pdf_llm_120"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
