"""TS-T09-E & F: Comprehensive 20-Var Risk Semantic Evaluation, Retrieval Ablation (R0/R1/R5/Hybrid),
Multi-Model Comparison (Qwen3-4B vs Qwen2.5-7B vs Qwen3-8B), Quantization Fidelity & 8-Way Contamination Audit.

Strict governance guarantees:
  * Explicitly distinguishes `AUTO_RULE_SILVER` vs `HUMAN_GOLD_PENDING` (NEVER mislabels rules as human gold!).
  * NEVER counts `None == None`, `UNKNOWN == UNKNOWN`, or `PARSE_FAIL == PARSE_FAIL` as agreement!
  * Explicitly checks class collapse (max predicted class share, Shannon entropy, active class count).
  * Flags high-disagreement / high-impact documents in `f1_priority_human_review_queue.csv` to focus expert review.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.paths import t09_colab_imported_dir, t09_colab_upload_dev_dir, t09_data_dir, t09_out_dir
from tscs_alpha.v3.risk_extraction import (
    compute_deterministic_materiality_ratios,
    parse_and_validate_20var_output,
    reconcile_rule_and_llm_hybrid,
)

KEY_MULTI_VARS = (
    "event_type",
    "severity_level",
    "disclosure_stage",
    "escalation_or_mitigation",
    "is_boilerplate",
    "going_concern_risk",
)


def _macro_f1(y_true: List[str], y_pred: List[str]) -> Tuple[float, Dict[str, float]]:
    labels = sorted(set(y_true))
    f1s = {}
    for lbl in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp == lbl)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lbl and yp == lbl)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp != lbl)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1s[lbl] = round((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0, 4)
    macro = float(np.mean(list(f1s.values()))) if f1s else 0.0
    return round(macro, 4), f1s


def _entropy_and_collapse(preds: List[str]) -> Dict[str, Any]:
    valid = [p for p in preds if p not in ("PARSE_FAIL", "", "None", None)]
    if not valid:
        return {"n_valid": 0, "n_unique": 0, "top_class": "NONE", "top_class_share": 1.0, "entropy_bits": 0.0}
    cnt = Counter(valid)
    tot = len(valid)
    top_cls, top_n = cnt.most_common(1)[0]
    ent = -sum((c / tot) * math.log2(c / tot) for c in cnt.values() if c > 0)
    return {
        "n_valid": tot,
        "n_unique": len(cnt),
        "top_class": str(top_cls),
        "top_class_share": round(top_n / tot, 4),
        "entropy_bits": round(ent, 4),
        "dist": dict(cnt),
    }


def _load_jsonl_map(path: Path, id_key: str = "document_id") -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                out[str(obj[id_key])] = obj
    return out


def evaluate_single_run(
    run_name: str,
    pred_path: Path,
    f1_inputs: Dict[str, Dict[str, Any]],
    parsed_docs: Dict[str, Dict[str, Any]],
    master_idx: pd.DataFrame,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Evaluate one LLM run on the 160-doc F1 eval set across all 16+ F2 metrics + Hybrid reconciliation."""
    preds_map = _load_jsonl_map(pred_path, id_key="document_id")
    man_p = pred_path.with_suffix(".manifest.json")
    manifest = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {}

    if not preds_map:
        return {"run_name": run_name, "status": "PENDING"}, {}

    n = len(f1_inputs)
    val_records: Dict[str, Dict[str, Any]] = {}
    n_json = 0
    n_schema = 0
    comp_list, cite_ex_list, cite_norm_list, exact_off_list = [], [], [], []
    n_contra = 0
    unk_rates = []

    y_et_silver, y_et_pred = [], []
    y_st_silver, y_st_pred, y_st_hybrid = [], [], []
    y_bp_silver, y_bp_pred = [], []
    n_esc_silver, n_esc_hit, n_esc_hybrid_hit = 0, 0, 0
    n_routine_silver, n_routine_fp = 0, 0
    n_amt_silver_pos, n_amt_tp, n_amt_fp, n_amt_fn = 0, 0, 0, 0
    n_amt_unit_valid, n_amt_stated = 0, 0
    n_amt_within_20pct, n_amt_both_num = 0, 0
    n_subj_valid = 0

    for did, inp in f1_inputs.items():
        rec = preds_map.get(did)
        pdoc = parsed_docs.get(did, {})
        sil = inp["auto_rule_silver"]
        mrow = master_idx.loc[did] if did in master_idx.index else None

        raw_out = str(rec.get("raw_output", "")) if rec else ""
        chk = parse_and_validate_20var_output(
            raw_out,
            clean_text=str(pdoc.get("clean_text", "")),
            raw_text=str(pdoc.get("raw_text", "")),
            clean_to_raw=pdoc.get("clean_to_raw"),
        )
        p = chk["parsed"] or {}
        ok = bool(chk["json_valid"])
        if ok:
            n_json += 1
        if chk["schema_valid"]:
            n_schema += 1
        if chk["has_contradiction"]:
            n_contra += 1
        comp_list.append(chk["field_completeness"])
        cite_ex_list.append(chk["citation_exists_rate"])
        cite_norm_list.append(chk["normalized_offset_rate"])
        exact_off_list.append(chk["exact_clean_offset_rate"])

        # Count UNKNOWN fraction across the 16 enum/text fields
        if ok:
            enum_vals = [str(p.get(k, "UNKNOWN")) for k in (
                "event_type", "subject_relationship", "event_certainty", "severity_level",
                "disclosure_stage", "escalation_or_mitigation", "currency", "amount_type",
                "potential_financial_loss", "operating_impact", "liquidity_impact",
                "going_concern_risk", "legal_or_regulatory_status", "reversibility",
                "uncertainty", "incremental_information",
            )]
            unk_rates.append(sum(1 for v in enum_vals if v == "UNKNOWN") / len(enum_vals))
            if str(p.get("subject_relationship", "UNKNOWN")) not in ("UNKNOWN", "", "None"):
                n_subj_valid += 1

        # Hybrid reconciliation
        hyb = reconcile_rule_and_llm_hybrid(
            p if ok else None,
            rule_stage=str(sil["disclosure_stage"]),
            rule_direction=str(sil["risk_direction"]),
            prior_same_cat_365d=int(sil["prior_same_cat_365d"]),
            has_case_id_match=bool(mrow["has_case_id_match"]) if mrow is not None else False,
            is_routine_title=bool(sil["event_type"] == "routine_abnormal_trading"),
        )

        # Deterministic financial materiality check
        mat_op = compute_deterministic_materiality_ratios(
            p if ok else None,
            pit_float_mv_rmb=float(mrow["float_mv_rmb"]) if mrow is not None and pd.notna(mrow["float_mv_rmb"]) else np.nan,
            pit_equity_rmb=float(mrow["pit_parent_equity"]) if mrow is not None and pd.notna(mrow["pit_parent_equity"]) else np.nan,
            pit_net_profit_rmb=float(mrow["pit_ttm_parent_np"]) if mrow is not None and pd.notna(mrow["pit_ttm_parent_np"]) else np.nan,
            pit_total_assets_rmb=float(mrow["pit_total_assets"]) if mrow is not None and pd.notna(mrow["pit_total_assets"]) else np.nan,
            rule_max_amount_rmb=float(sil["max_amount_rmb"]) if sil["max_amount_rmb"] is not None else np.nan,
        )

        et_p = str(p.get("event_type", "PARSE_FAIL")) if ok else "PARSE_FAIL"
        st_p = str(p.get("disclosure_stage", "PARSE_FAIL")) if ok else "PARSE_FAIL"
        bp_p = p.get("is_boilerplate") if ok else None
        sev_p = str(p.get("severity_level", "PARSE_FAIL")) if ok else "PARSE_FAIL"

        y_et_silver.append(str(sil["event_type"]))
        y_et_pred.append(et_p)
        y_st_silver.append(str(sil["disclosure_stage"]))
        y_st_pred.append(st_p)
        y_st_hybrid.append(str(hyb["hybrid_disclosure_stage"]))
        y_bp_silver.append(bool(sil["is_boilerplate"]))
        y_bp_pred.append(bp_p)

        if sil["disclosure_stage"] == "ESCALATION":
            n_esc_silver += 1
            if st_p == "ESCALATION" or (ok and p.get("escalation_or_mitigation") == "escalation"):
                n_esc_hit += 1
            if hyb["hybrid_disclosure_stage"] == "ESCALATION" or (ok and p.get("escalation_or_mitigation") == "escalation"):
                n_esc_hybrid_hit += 1

        if sil["event_type"] == "routine_abnormal_trading":
            n_routine_silver += 1
            if ok and (bp_p is False or sev_p in ("critical", "high")):
                n_routine_fp += 1

        sil_has_amt = bool(sil["has_rmb_amount"])
        llm_stated = bool(ok and isinstance(p.get("involved_amount"), dict) and p["involved_amount"].get("stated") is True)
        if sil_has_amt:
            n_amt_silver_pos += 1
        if llm_stated:
            n_amt_stated += 1
            if mat_op["amount_unit_valid"]:
                n_amt_unit_valid += 1
        if sil_has_amt and llm_stated:
            n_amt_tp += 1
            if np.isfinite(mat_op["llm_amount_cny"]) and sil["max_amount_rmb"] and float(sil["max_amount_rmb"]) > 0:
                n_amt_both_num += 1
                rel_err = abs(mat_op["llm_amount_cny"] - float(sil["max_amount_rmb"])) / float(sil["max_amount_rmb"])
                if rel_err <= 0.20:
                    n_amt_within_20pct += 1
        elif (not sil_has_amt) and llm_stated:
            n_amt_fp += 1
        elif sil_has_amt and (not llm_stated):
            n_amt_fn += 1

        val_records[did] = {
            "json_valid": ok,
            "schema_valid": chk["schema_valid"],
            "has_contradiction": chk["has_contradiction"],
            "parsed": p if ok else None,
            "hybrid_stage": hyb["hybrid_disclosure_stage"],
            "llm_amount_cny": mat_op["llm_amount_cny"],
            "exact_clean_offset_rate": chk["exact_clean_offset_rate"],
            "normalized_offset_rate": chk["normalized_offset_rate"],
        }

    et_f1, _ = _macro_f1(y_et_silver, y_et_pred)
    st_f1, _ = _macro_f1(y_st_silver, y_st_pred)
    st_hyb_f1, _ = _macro_f1(y_st_silver, y_st_hybrid)
    stage_collapse = _entropy_and_collapse(y_st_pred)
    sev_collapse = _entropy_and_collapse([str(v["parsed"].get("severity_level")) if v["parsed"] else "PARSE_FAIL" for v in val_records.values()])

    amt_prec = n_amt_tp / max(n_amt_tp + n_amt_fp, 1)
    amt_rec = n_amt_tp / max(n_amt_tp + n_amt_fn, 1)
    amt_f1 = (2 * amt_prec * amt_rec / (amt_prec + amt_rec)) if (amt_prec + amt_rec) > 0 else 0.0

    bp_agree = sum(1 for ys, yp in zip(y_bp_silver, y_bp_pred) if isinstance(yp, bool) and ys == yp)

    metrics = {
        "run_name": run_name,
        "status": "EVALUATED",
        "eval_label_basis": "AUTO_RULE_SILVER (HUMAN_GOLD_PENDING — NOT independent human gold!)",
        "model_id": manifest.get("model_id", ""),
        "model_revision": manifest.get("model_revision", ""),
        "quant": manifest.get("quant", ""),
        "history_mode": manifest.get("history_mode", ""),
        "n_docs": n,
        "json_valid_rate": round(n_json / max(n, 1), 4),
        "schema_valid_rate": round(n_schema / max(n, 1), 4),
        "field_completeness": round(float(np.mean(comp_list)), 4),
        "evidence_grounding_rate": round(float(np.mean(cite_ex_list)), 4),
        "exact_citation_offset_rate": round(float(np.mean(exact_off_list)), 4),
        "normalized_citation_match_rate": round(float(np.mean(cite_norm_list)), 4),
        "event_type_macro_f1_silver": et_f1,
        "disclosure_stage_macro_f1_silver": st_f1,
        "hybrid_stage_macro_f1_silver": st_hyb_f1,
        "escalation_recall_silver": round(n_esc_hit / max(n_esc_silver, 1), 4),
        "hybrid_escalation_recall_silver": round(n_esc_hybrid_hit / max(n_esc_silver, 1), 4),
        "boilerplate_agreement_silver": round(bp_agree / max(n, 1), 4),
        "boilerplate_false_positive_rate": round(n_routine_fp / max(n_routine_silver, 1), 4),
        "amount_detection_f1_silver": round(amt_f1, 4),
        "amount_unit_valid_rate": round(n_amt_unit_valid / max(n_amt_stated, 1), 4),
        "amount_value_match_20pct_rate": round(n_amt_within_20pct / max(n_amt_both_num, 1), 4) if n_amt_both_num else float("nan"),
        "subject_non_unknown_rate": round(n_subj_valid / max(n_json, 1), 4),
        "mean_unknown_rate": round(float(np.mean(unk_rates)), 4) if unk_rates else 1.0,
        "contradiction_rate": round(n_contra / max(n, 1), 4),
        "stage_n_unique_classes": stage_collapse["n_unique"],
        "stage_top_class": stage_collapse["top_class"],
        "stage_top_class_share": stage_collapse["top_class_share"],
        "stage_entropy_bits": stage_collapse["entropy_bits"],
        "severity_n_unique_classes": sev_collapse["n_unique"],
        "severity_top_class_share": sev_collapse["top_class_share"],
        "peak_vram_gb": manifest.get("peak_vram_gb"),
        "out_tokens_per_sec": manifest.get("out_tokens_per_sec"),
        "docs_per_sec": manifest.get("docs_per_sec"),
        "est_cu_per_1000_docs": manifest.get("est_cu_per_1000_docs"),
        "stage_distribution": stage_collapse.get("dist", {}),
        "severity_distribution": sev_collapse.get("dist", {}),
    }
    return metrics, val_records


def evaluate_pair_agreement(
    base_map: Dict[str, Dict[str, Any]],
    other_map: Dict[str, Dict[str, Any]],
    doc_ids: List[str],
    label: str,
) -> Dict[str, Any]:
    """Strict non-missing, non-UNKNOWN multi-variable agreement (for Repeatability & FP16 vs NF4 fidelity!)."""
    var_stats = {}
    for var in KEY_MULTI_VARS:
        n_tot = 0
        n_valid_pair = 0
        n_agree_valid = 0
        for did in doc_ids:
            b = base_map.get(did)
            o = other_map.get(did)
            if b is None or o is None:
                continue
            n_tot += 1
            if not (b["json_valid"] and o["json_valid"] and b["parsed"] and o["parsed"]):
                continue
            vb = b["parsed"].get(var)
            vo = o["parsed"].get(var)
            # NEVER count UNKNOWN == UNKNOWN or None == None as valid agreement!
            if vb in (None, "", "UNKNOWN") or vo in (None, "", "UNKNOWN"):
                continue
            n_valid_pair += 1
            if vb == vo:
                n_agree_valid += 1
        var_stats[var] = {
            "n_total": n_tot,
            "n_valid_non_unknown_pairs": n_valid_pair,
            "valid_pair_agree_rate": round(n_agree_valid / max(n_valid_pair, 1), 4) if n_valid_pair else float("nan"),
            "all_pair_agree_rate": round(n_agree_valid / max(n_tot, 1), 4) if n_tot else float("nan"),
        }
    mean_valid = float(np.nanmean([v["valid_pair_agree_rate"] for v in var_stats.values()]))
    return {"comparison": label, "mean_valid_multi_var_agree": round(mean_valid, 4), "per_var": var_stats}


def evaluate_f4_contamination(
    model_tag: str,
    base_r5_records: Dict[str, Dict[str, Any]],
    f4_pred_path: Path,
    f4_inputs: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    """Evaluate all 8 F4 contamination & counterfactual tests without missing==missing or 0-override bugs!"""
    f4_preds = _load_jsonl_map(f4_pred_path, id_key="audit_id")
    if not f4_preds:
        return pd.DataFrame()

    rows = []
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for aid, inp in f4_inputs.items():
        by_type.setdefault(str(inp["test_type"]), []).append(inp)

    for ttype, items in sorted(by_type.items()):
        exp_beh = str(items[0]["expected_behavior"])
        n_tot = len(items)
        n_both_json = 0
        # Multi-variable valid agreement across semantics-preserving & altering tests
        per_var_agree: Dict[str, List[int]] = {v: [] for v in KEY_MULTI_VARS}
        n_cf_target_flipped = 0
        n_cf_valid = 0

        for it in items:
            aid = str(it["audit_id"])
            bdid = str(it["base_document_id"])
            b_rec = base_r5_records.get(bdid)
            p_raw = f4_preds.get(aid)
            if b_rec is None or p_raw is None:
                continue
            p_chk = parse_and_validate_20var_output(str(p_raw.get("raw_output", "")))
            if not (b_rec["json_valid"] and p_chk["json_valid"] and b_rec["parsed"] and p_chk["parsed"]):
                continue
            n_both_json += 1
            pb = b_rec["parsed"]
            pp = p_chk["parsed"]

            for v in KEY_MULTI_VARS:
                vb, vp = pb.get(v), pp.get(v)
                if vb in (None, "", "UNKNOWN") or vp in (None, "", "UNKNOWN"):
                    continue
                per_var_agree[v].append(1 if vb == vp else 0)

            # Specific target-variable flip checks for semantics-altering tests (NO zero-override bug!)
            if exp_beh == "SEMANTICS_ALTERING":
                n_cf_valid += 1
                if ttype == "T5_RISK_DIRECTION_CF":
                    flipped = (
                        (pb.get("severity_level") != pp.get("severity_level"))
                        or (pb.get("escalation_or_mitigation") != pp.get("escalation_or_mitigation"))
                        or (pb.get("disclosure_stage") != pp.get("disclosure_stage"))
                        or (pb.get("is_boilerplate") != pp.get("is_boilerplate"))
                    )
                    if flipped:
                        n_cf_target_flipped += 1
                elif ttype == "T6_AMOUNT_SCALE_CF":
                    mb = compute_deterministic_materiality_ratios(pb)["llm_amount_cny"]
                    mp = compute_deterministic_materiality_ratios(pp)["llm_amount_cny"]
                    amt_changed = (
                        (np.isfinite(mb) and np.isfinite(mp) and (max(mb, mp) / max(min(mb, mp), 1.0) >= 5.0))
                        or (pb.get("potential_financial_loss") != pp.get("potential_financial_loss"))
                        or (pb.get("severity_level") != pp.get("severity_level"))
                    )
                    if amt_changed:
                        n_cf_target_flipped += 1
                elif ttype in ("T7_HISTORY_REMOVED", "T8_HISTORY_MISMATCHED"):
                    hist_changed = (
                        (pb.get("disclosure_stage") != pp.get("disclosure_stage"))
                        or (pb.get("escalation_or_mitigation") != pp.get("escalation_or_mitigation"))
                        or (pb.get("incremental_information") != pp.get("incremental_information"))
                    )
                    if hist_changed:
                        n_cf_target_flipped += 1

        var_rates = {v: (round(float(np.mean(lst)), 4) if lst else float("nan")) for v, lst in per_var_agree.items()}
        mean_agree = float(np.nanmean(list(var_rates.values()))) if any(np.isfinite(x) for x in var_rates.values()) else float("nan")
        flip_rate = round(n_cf_target_flipped / n_cf_valid, 4) if (exp_beh == "SEMANTICS_ALTERING" and n_cf_valid > 0) else float("nan")
        rows.append({
            "Model": model_tag,
            "Test_Type": ttype,
            "Expected_Behavior": exp_beh,
            "N_Total": n_tot,
            "N_Both_JSON_Valid": n_both_json,
            "Mean_MultiVar_Valid_Agree": round(mean_agree, 4) if np.isfinite(mean_agree) else float("nan"),
            "EventType_Agree": var_rates["event_type"],
            "Severity_Agree": var_rates["severity_level"],
            "Stage_Agree": var_rates["disclosure_stage"],
            "Direction_Agree": var_rates["escalation_or_mitigation"],
            "Boilerplate_Agree": var_rates["is_boilerplate"],
            "Target_Flip_Sensitivity_Rate": flip_rate,
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-dir", default=None)
    args = ap.parse_args()

    imp_llm = Path(args.llm_dir) if args.llm_dir else t09_colab_imported_dir("llm_round_b")
    up_dir = t09_colab_upload_dev_dir()
    corp_dir = t09_data_dir("corpus")
    out_dir = t09_out_dir("semantic_eval")

    f1_inputs = _load_jsonl_map(up_dir / "t09_f1_risk_eval_160.jsonl", id_key="document_id")
    f4_inputs = _load_jsonl_map(up_dir / "t09_f4_contamination_160.jsonl", id_key="audit_id")
    parsed_docs = _load_jsonl_map(corp_dir / "dev_risk_pdfs_parsed.jsonl", id_key="document_id")
    master = pd.read_parquet(corp_dir / "dev_risk_enriched_master.parquet").set_index("document_id")

    # All candidate Round-B runs
    run_specs = [
        ("Qwen3_4B_fp16_R0_None", imp_llm / "qwen3_4b_fp16_r0_160.jsonl"),
        ("Qwen3_4B_fp16_R1_Stats", imp_llm / "qwen3_4b_fp16_r1_160.jsonl"),
        ("Qwen3_4B_fp16_R5_Hybrid", imp_llm / "qwen3_4b_fp16_r5_160.jsonl"),
        ("Qwen3_4B_fp16_R5_Repeat40", imp_llm / "qwen3_4b_fp16_r5_repeat40.jsonl"),
        ("Qwen3_4B_nf4_R5_QuantCheck30", imp_llm / "qwen3_4b_nf4_r5_qcheck30.jsonl"),
        ("Qwen25_7B_nf4_R0_None", imp_llm / "qwen25_7b_nf4_r0_160.jsonl"),
        ("Qwen25_7B_nf4_R5_Hybrid", imp_llm / "qwen25_7b_nf4_r5_160.jsonl"),
        ("Qwen3_8B_nf4_R5_Hybrid", imp_llm / "qwen3_8b_nf4_r5_160.jsonl"),
    ]

    summary_rows = []
    rec_maps: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for rname, rpath in run_specs:
        # For partial subsets (repeat40 / qcheck30), evaluate strictly on those subset IDs
        sub_preds = _load_jsonl_map(rpath, id_key="document_id")
        sub_inputs = {k: f1_inputs[k] for k in sub_preds.keys() if k in f1_inputs} if ("Repeat40" in rname or "QuantCheck30" in rname) else f1_inputs
        met, rmap = evaluate_single_run(rname, rpath, sub_inputs, parsed_docs, master)
        summary_rows.append(met)
        rec_maps[rname] = rmap

    df_f2 = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in summary_rows])
    df_f2.to_csv(out_dir / "f2_model_and_retrieval_comparison.csv", index=False)

    # Repeatability & Quantization fidelity checks
    pair_checks = []
    if rec_maps.get("Qwen3_4B_fp16_R5_Hybrid") and rec_maps.get("Qwen3_4B_fp16_R5_Repeat40"):
        rep_ids = list(rec_maps["Qwen3_4B_fp16_R5_Repeat40"].keys())
        pair_checks.append(evaluate_pair_agreement(rec_maps["Qwen3_4B_fp16_R5_Hybrid"], rec_maps["Qwen3_4B_fp16_R5_Repeat40"], rep_ids, "Qwen3_4B_fp16_Repeatability_40"))
    if rec_maps.get("Qwen3_4B_fp16_R5_Hybrid") and rec_maps.get("Qwen3_4B_nf4_R5_QuantCheck30"):
        q_ids = list(rec_maps["Qwen3_4B_nf4_R5_QuantCheck30"].keys())
        pair_checks.append(evaluate_pair_agreement(rec_maps["Qwen3_4B_fp16_R5_Hybrid"], rec_maps["Qwen3_4B_nf4_R5_QuantCheck30"], q_ids, "Qwen3_4B_FP16_vs_NF4_QuantFidelity_30"))

    # F4 8-Way Contamination evaluation across all models that completed F4!
    f4_frames = []
    for mtag, base_key, f4_file in [
        ("Qwen3_4B_fp16", "Qwen3_4B_fp16_R5_Hybrid", imp_llm / "qwen3_4b_fp16_f4_160.jsonl"),
        ("Qwen25_7B_nf4", "Qwen25_7B_nf4_R5_Hybrid", imp_llm / "qwen25_7b_nf4_f4_160.jsonl"),
        ("Qwen3_8B_nf4", "Qwen3_8B_nf4_R5_Hybrid", imp_llm / "qwen3_8b_nf4_f4_160.jsonl"),
    ]:
        if rec_maps.get(base_key) and f4_file.exists():
            df_c = evaluate_f4_contamination(mtag, rec_maps[base_key], f4_file, f4_inputs)
            if len(df_c):
                f4_frames.append(df_c)
    df_f4 = pd.concat(f4_frames, ignore_index=True) if f4_frames else pd.DataFrame()
    df_f4.to_csv(out_dir / "f4_contamination_and_counterfactual_audit.csv", index=False)

    # Priority Human Review Queue (rank cases where Models disagree with each other or with Rule Silver!)
    eval_models = [k for k in ("Qwen3_4B_fp16_R5_Hybrid", "Qwen25_7B_nf4_R5_Hybrid", "Qwen3_8B_nf4_R5_Hybrid") if rec_maps.get(k)]
    prio_rows = []
    for did, inp in f1_inputs.items():
        sil = inp["auto_rule_silver"]
        stages = [str(rec_maps[m][did]["parsed"].get("disclosure_stage", "NA")) if rec_maps[m][did]["parsed"] else "FAIL" for m in eval_models]
        sevs = [str(rec_maps[m][did]["parsed"].get("severity_level", "NA")) if rec_maps[m][did]["parsed"] else "FAIL" for m in eval_models]
        et_preds = [str(rec_maps[m][did]["parsed"].get("event_type", "NA")) if rec_maps[m][did]["parsed"] else "FAIL" for m in eval_models]
        n_model_disagree = int(len(set(stages)) > 1) + int(len(set(sevs)) > 1) + int(len(set(et_preds)) > 1)
        rule_disagree = int(any(s != sil["disclosure_stage"] for s in stages)) + int(any(e != sil["event_type"] for e in et_preds))
        high_impact = int(sil["is_material_risk"] and sil["has_rmb_amount"])
        prio_rows.append({
            "document_id": did,
            "pub_date": inp["pub_date"],
            "f1_stratum": inp["f1_stratum"],
            "title": inp["title"],
            "priority_score": 2 * n_model_disagree + rule_disagree + high_impact,
            "n_model_disagree": n_model_disagree,
            "rule_disagree": rule_disagree,
            "human_gold_status": "HUMAN_GOLD_PENDING",
        })
    pd.DataFrame(prio_rows).sort_values(["priority_score", "pub_date"], ascending=[False, True]).to_csv(
        out_dir / "f1_priority_human_review_queue.csv", index=False, encoding="utf-8-sig"
    )

    out_summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "human_gold_status": "HUMAN_GOLD_PENDING (all silver F1/recall metrics strictly labeled AUTO_RULE_SILVER)",
        "f2_runs": summary_rows,
        "repeatability_and_quant_fidelity": pair_checks,
        "f4_contamination": df_f4.to_dict(orient="records") if len(df_f4) else [],
    }
    (out_dir / "t09_f_semantic_eval_summary.json").write_text(
        json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== TS-T09-F2 Model & Retrieval Comparison (160-Doc Stratified Risk Eval) ===")
    cols_f2 = [c for c in [
        "run_name", "status", "json_valid_rate", "schema_valid_rate", "exact_citation_offset_rate",
        "event_type_macro_f1_silver", "disclosure_stage_macro_f1_silver", "hybrid_stage_macro_f1_silver",
        "escalation_recall_silver", "boilerplate_false_positive_rate", "stage_n_unique_classes",
        "stage_top_class_share", "contradiction_rate", "docs_per_sec", "est_cu_per_1000_docs",
    ] if c in df_f2.columns]
    print(df_f2[cols_f2].to_string(index=False))
    if pair_checks:
        print("\n=== Repeatability & Quantization Fidelity ===")
        print(json.dumps(pair_checks, ensure_ascii=False, indent=2))
    if len(df_f4):
        print("\n=== TS-T09-F4 8-Way Contamination & Counterfactual Audit ===")
        print(df_f4[["Model", "Test_Type", "Expected_Behavior", "N_Both_JSON_Valid", "Mean_MultiVar_Valid_Agree", "Stage_Agree", "Target_Flip_Sensitivity_Rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
