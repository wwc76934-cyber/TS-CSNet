"""TS-T08-E: Stratified Quality Evaluation Set, Rule-Grounded 15-Var Baseline, Local Frozen Embedding
(`BAAI/bge-small-zh-v1.5`), AND Real Colab Qwen3-4B / Qwen3-Embedding / BGE-M3 Contamination Audit (DEV 2013-2021).

Upgraded for TS-T08 Round-1 (Parts III & IV):
  - Uses repaired 400-doc audit set (`dev_llm_audit_t08_400_v2.jsonl`, 100% 50/50 effective modifications)
    and repaired multi-variable `evaluate_t08_audit_suite` (NEVER counts `None == None` or parse failures
    as agreeing; fixes `0.0 or 1.0` falsy-zero counterfactual bug; multi-criteria gate).
  - Loads real Colab `Qwen/Qwen3-4B-Instruct-2507` Stage-3 audit outputs when imported into
    `--colab-dir` (default `data/text_t08/colab_imported/`), compares `LLM_MODEL_OUTPUT` vs
    `AUTO_RULE_BASELINE` on ALL 100 docs of `e3_stratified_review_sample_100.csv` (explicitly keeping
    `HUMAN_ANNOTATION` distinct & empty!), and runs E5 embedding contamination audit on real
    `Qwen3-Embedding-0.6B` & `BAAI/bge-m3` vectors.
  - When Colab outputs are absent, marks them explicitly as `PENDING` (ZERO silent fallback!).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.event_extraction.schema import (
    SEMANTIC_ONTOLOGY_E1,
    anonymize_disclosure_text,
    evaluate_t08_audit_suite,
    strip_numbers_from_text,
    validate_t08_extraction_output,
)
from tscs_alpha.v3.paths import (
    t07_out_dir,
    t08_colab_imported_dir,
    t08_colab_upload_dev_dir,
    t08_data_dir,
    t08_out_dir,
)
from tscs_alpha.v3.semantic_models.colab_loader import (
    load_colab_embedding_matrix,
    load_colab_llm_audit_outputs,
)

LOCAL_EMB_MODEL = "BAAI/bge-small-zh-v1.5"
LOCAL_EMB_RELEASE = "2023-09-12"


def rule_based_extract_t08_schema(doc_id: str, text: str) -> Dict[str, Any]:
    """Deterministic, zero-LLM evidence-grounded baseline strictly conforming to SEMANTIC_ONTOLOGY_E1."""
    txt = str(text or "")
    spans: List[str] = []

    def _hit(pats: List[str]) -> str:
        for p in pats:
            m = re.search(p, txt)
            if m:
                s = max(0, m.start() - 4)
                e = min(len(txt), m.end() + 8)
                sp = txt[s:e].strip()
                if len(sp) >= 4 and sp not in spans:
                    spans.append(sp)
                return sp
        return ""

    sf: Dict[str, str] = {k: "unknown" for k in SEMANTIC_ONTOLOGY_E1}

    d_pos = _hit([r"需求旺盛", r"市场需求(?:增长|增加|扩大|向好|回暖)", r"景气度(?:提升|上升|高)"])
    d_neg = _hit([r"需求(?:下滑|下降|不足|疲软|萎缩)", r"景气度(?:下行|下降)"])
    sf["demand_outlook"] = "mixed" if (d_pos and d_neg) else ("improving" if d_pos else ("deteriorating" if d_neg else "unknown"))

    v_pos = _hit([r"销量(?:大幅)?(?:增长|增加|提升|上升)", r"销售规模(?:扩大|增长)", r"出货量(?:增长|增加)"])
    v_neg = _hit([r"销量(?:下降|下滑|减少)", r"出货量(?:下降|减少)"])
    sf["sales_volume"] = "mixed" if (v_pos and v_neg) else ("up" if v_pos else ("down" if v_neg else "unknown"))

    p_pos = _hit([r"(?:产品)?价格(?:上涨|上升|提高|提价)", r"销售均价(?:上涨|上升|提高)"])
    p_neg = _hit([r"(?:产品)?价格(?:下降|下跌|下滑|降价)", r"销售均价(?:下降|下滑)"])
    sf["pricing_power"] = "mixed" if (p_pos and p_neg) else ("up" if p_pos else ("down" if p_neg else "unknown"))

    m_int = _hit([r"毛利率(?:下降|下滑|承压|降低)", r"盈利能力(?:下降|承压)"])
    m_eas = _hit([r"毛利率(?:提升|提高|改善|上升|增加)"])
    sf["margin_pressure"] = "mixed" if (m_int and m_eas) else ("intensifying" if m_int else ("easing" if m_eas else "unknown"))

    c_hi = _hit([r"产能(?:释放|扩张|提升|满产|爬坡)", r"投产", r"达产"])
    c_lo = _hit([r"产能利用率(?:下降|不足)", r"停产", r"限产"])
    sf["capacity_utilization"] = "high_or_expanding" if c_hi else ("low_or_idle" if c_lo else "unknown")

    o_hi = _hit([r"订单(?:充足|大幅增长|增长|增加|饱满)", r"中标"])
    o_lo = _hit([r"订单(?:减少|下降|不足|萎缩|延迟)"])
    sf["order_growth"] = "strong" if o_hi else ("weak" if o_lo else "unknown")

    cp_hi = _hit([r"(?:原材料|上游|人工|采购|运输)?成本(?:上升|上涨|增加|承压)", r"费用(?:大幅)?(?:增加|上升)"])
    cp_lo = _hit([r"降本增效", r"成本(?:下降|降低|控制|减少)"])
    sf["cost_pressure"] = "rising" if cp_hi else ("easing" if cp_lo else "unknown")

    be_hi = _hit([r"新业务", r"新产品", r"市场开拓", r"拓展.*市场", r"并购", r"并表"])
    be_lo = _hit([r"收缩", r"剥离", r"退出.*业务", r"关停"])
    sf["business_expansion"] = "expanding" if be_hi else ("contracting" if be_lo else "unknown")

    nr_pos = _hit([r"政府补助", r"财政补贴", r"投资收益", r"资产处置", r"出售(?:子公司|股权|资产)", r"公允价值变动", r"拆迁补偿", r"债务重组", r"非经常性损益"])
    nr_neg = _hit([r"商誉减值", r"计提.*资产减值", r"计提.*减值准备", r"大额减值"])
    sf["non_recurring_gains"] = "positive_material" if nr_pos else ("negative_material" if nr_neg else "unknown")

    cf_hi = _hit([r"现金流(?:紧张|承压|下降|恶化)", r"回款(?:缓慢|困难|延期)", r"资金紧张"])
    sf["cashflow_risk"] = "high" if cf_hi else "unknown"
    cr_hi = _hit([r"信用减值", r"坏账准备", r"应收账款(?:减值|逾期|坏账)", r"客户违约"])
    sf["credit_risk"] = "high" if cr_hi else "unknown"

    eu_hi = _hit([r"不确定性", r"存在.*风险", r"审计.*调整", r"可能存在差异"])
    sf["earnings_uncertainty"] = "high" if eu_hi else "unknown"
    mc_hi = _hit([r"持续向好", r"稳步增长", r"核心竞争力(?:增强|提升)"])
    mc_lo = _hit([r"面临较大压力", r"严峻挑战", r"经营困难"])
    sf["management_confidence"] = "high" if mc_hi else ("cautious" if mc_lo else "unknown")

    n_quant = len(re.findall(r"\d+(?:\.\d+)?(?:%|亿元|万元)", txt))
    sf["disclosure_specificity"] = "high_quantified" if n_quant >= 2 else ("medium_qualitative" if len(txt) >= 50 else "low_generic")

    main_pos = _hit([r"主营业务.*(?:增长|改善|向好|稳健|提升)", r"核心业务.*(?:增长|提升)", r"营业收入(?:大幅)?(?:增长|增加|提升)"])
    main_neg = _hit([r"主营业务.*(?:下滑|下降|亏损)", r"营业收入(?:大幅)?(?:下滑|下降|减少)", r"经营亏损"])

    pos_hits = sum(bool(x) for x in [d_pos, v_pos, p_pos, m_eas, c_hi, o_hi, cp_lo, main_pos])
    neg_hits = sum(bool(x) for x in [d_neg, v_neg, p_neg, m_int, c_lo, o_lo, cp_hi, main_neg, nr_neg])
    oneoff_hits = 1 if nr_pos else 0

    if oneoff_hits and pos_hits == 0 and neg_hits == 0:
        rec_status = "one_off_nonrecurring"
        sf["recurring_earnings"] = "one_off_driven"
    elif oneoff_hits and (pos_hits > 0 or neg_hits > 0):
        rec_status = "mixed"
        sf["recurring_earnings"] = "mixed"
    elif pos_hits > 0 or neg_hits > 0:
        rec_status = "sustainable_operating"
        sf["recurring_earnings"] = "sustainable_core"
    else:
        rec_status = "insufficient_information"
        sf["recurring_earnings"] = "unknown"

    if pos_hits > 0 and neg_hits > 0:
        op_dir = "mixed"
    elif pos_hits > 0:
        op_dir = "positive"
    elif neg_hits > 0:
        op_dir = "negative"
    elif oneoff_hits > 0:
        op_dir = "neutral"
    else:
        op_dir = "insufficient_information"

    insuff = (len(spans) == 0)
    basis = "UNKNOWN" if insuff else ("CONFLICT" if op_dir == "mixed" else "FACT")
    q_score = float(np.clip((pos_hits - neg_hits - 1.2 * oneoff_hits) / 3.0, -1.0, 1.0)) if not insuff else 0.0

    return {
        "evidence_document_id": doc_id,
        "annotator_source": "AUTO_RULE_BASELINE",
        "event_type": "earnings_forecast_revision" if ("修正" in txt) else "earnings_forecast",
        "operating_direction": op_dir,
        "recurring_status": rec_status,
        "statement_basis": basis,
        "insufficient_information": insuff,
        "semantic_factors": sf,
        "evidence_spans": spans[:6],
        "earnings_quality_score": round(q_score, 4),
    }


def encode_texts_local_bge(texts: List[str], batch_size: int = 64, max_length: int = 256) -> Tuple[np.ndarray, Dict[str, Any]]:
    t0 = time.time()
    torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
    tok = AutoTokenizer.from_pretrained(LOCAL_EMB_MODEL)
    model = AutoModel.from_pretrained(LOCAL_EMB_MODEL)
    model.eval()
    rev = getattr(model.config, "_commit_hash", "unknown")

    vecs = []
    n = len(texts)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = [str(t or "").strip() or "无内容" for t in texts[i : i + batch_size]]
            enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            out = model(**enc)
            cls = out.last_hidden_state[:, 0, :].float()
            cls = torch.nn.functional.normalize(cls, p=2, dim=1)
            vecs.append(cls.cpu().numpy().astype(np.float32))
    mat = np.vstack(vecs) if vecs else np.zeros((0, 512), dtype=np.float32)
    meta = {
        "model_id": LOCAL_EMB_MODEL,
        "model_revision": str(rev),
        "model_release_date": LOCAL_EMB_RELEASE,
        "pretraining_contamination_risk_on_2013_2021": True,
        "pooling": "cls",
        "padding_side": str(tok.padding_side),
        "max_length": int(max_length),
        "normalization": "l2",
        "embedding_dimension": int(mat.shape[1]) if len(mat) else 512,
        "n_docs": int(len(mat)),
        "elapsed_sec": round(time.time() - t0, 2),
        "docs_per_sec": round(len(mat) / max(time.time() - t0, 1e-6), 1),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return mat, meta


def _eval_e3_100_comparison(
    review_df: pd.DataFrame,
    llm_orig_map: Dict[str, Dict[str, Any]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compare LLM_MODEL_OUTPUT vs AUTO_RULE_BASELINE on ALL 100 E3 stratified review docs.

    Strictly labels provenance:
      * `auto_baseline_source = "AUTO_RULE_BASELINE"`
      * `llm_output_source = "LLM_MODEL_OUTPUT (Qwen3-4B-Instruct-2507)"`
      * `human_annotation_status = "PENDING_HUMAN_REVIEW (NOT_SYNTHESIZED)"`
    """
    comp_rows = []
    n_matched = 0
    n_valid_json = 0
    n_rec_agree = 0
    n_dir_agree = 0
    stratum_stats: Dict[str, Dict[str, int]] = {}

    for r in review_df.to_dict(orient="records"):
        did = str(r["document_id"])
        rec = llm_orig_map.get(did)
        st = str(r["stratum"])
        stratum_stats.setdefault(st, {"n": 0, "json_valid": 0, "rec_agree": 0, "dir_agree": 0})
        stratum_stats[st]["n"] += 1

        llm_valid = bool(rec and rec.get("json_valid"))
        parsed = (rec.get("parsed") or {}) if llm_valid else {}
        llm_rec = parsed.get("recurring_status") if llm_valid else None
        llm_dir = parsed.get("operating_direction") if llm_valid else None
        llm_basis = parsed.get("statement_basis") if llm_valid else None
        llm_cit = float(rec.get("citation_exists_rate", 0.0)) if rec else np.nan
        llm_sem_ok = bool(rec.get("semantic_consistency_ok", False)) if llm_valid else False

        if rec is not None:
            n_matched += 1
        if llm_valid:
            n_valid_json += 1
            stratum_stats[st]["json_valid"] += 1
            if llm_rec == r["auto_recurring_status"]:
                n_rec_agree += 1
                stratum_stats[st]["rec_agree"] += 1
            if llm_dir == r["auto_operating_direction"]:
                n_dir_agree += 1
                stratum_stats[st]["dir_agree"] += 1

        comp_rows.append({
            **r,
            "human_annotation_status": "PENDING_HUMAN_REVIEW",
            "llm_output_source": "LLM_MODEL_OUTPUT",
            "llm_json_valid": llm_valid,
            "llm_recurring_status": llm_rec,
            "llm_operating_direction": llm_dir,
            "llm_statement_basis": llm_basis,
            "llm_citation_exists_rate": round(llm_cit, 4) if np.isfinite(llm_cit) else np.nan,
            "llm_semantic_consistency_ok": llm_sem_ok,
            "agree_rule_vs_llm_recurring": bool(llm_valid and llm_rec == r["auto_recurring_status"]),
            "agree_rule_vs_llm_direction": bool(llm_valid and llm_dir == r["auto_operating_direction"]),
        })

    comp_df = pd.DataFrame(comp_rows)
    n_tot = max(len(review_df), 1)
    summary = {
        "provenance_disclosure": {
            "rule_labels": "AUTO_RULE_BASELINE (deterministic regex rules)",
            "llm_labels": "LLM_MODEL_OUTPUT (Qwen/Qwen3-4B-Instruct-2507)",
            "human_labels": "NONE_YET — worksheet ready for independent human review; NEVER conflated with model/rule labels!",
        },
        "n_e3_docs": len(review_df),
        "n_matched_in_llm_audit": n_matched,
        "llm_json_valid_rate_on_e3": round(n_valid_json / n_tot, 4),
        "overall_rule_vs_llm_recurring_agreement": round(n_rec_agree / n_tot, 4),
        "valid_parsed_rule_vs_llm_recurring_agreement": round(n_rec_agree / max(n_valid_json, 1), 4),
        "overall_rule_vs_llm_direction_agreement": round(n_dir_agree / n_tot, 4),
        "valid_parsed_rule_vs_llm_direction_agreement": round(n_dir_agree / max(n_valid_json, 1), 4),
        "by_stratum": stratum_stats,
    }
    return comp_df, summary


def run_semantic_eval(
    colab_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    skip_local_bge_encode: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    out_d = Path(out_dir) if out_dir is not None else t08_out_dir("semantic_eval")
    out_d.mkdir(parents=True, exist_ok=True)
    emb_dir = t08_data_dir("embeddings_local")
    imp_root = Path(colab_dir) if colab_dir is not None else t08_colab_imported_dir()

    ev_path = t07_out_dir("event_study") / "e0_remediated_events_dev_2013_2021.csv"
    ev_dev = pd.read_csv(ev_path, dtype={"code": str})
    ev_dev["code"] = ev_dev["code"].astype(str).str.zfill(6)

    # Load existing 100-doc E3 review worksheet (preserve exact 100-doc set!)
    e3_path = t08_out_dir("semantic_eval") / "e3_stratified_review_sample_100.csv"
    review_df = pd.read_csv(e3_path, dtype={"stock_code": str})

    # Load repaired 400-doc DEV audit set v2
    audit_v2_path = t08_colab_upload_dev_dir() / "dev_llm_audit_t08_400_v2.jsonl"
    audit_docs = [json.loads(ln) for ln in audit_v2_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # 1. Evaluate deterministic AUTO_RULE_BASELINE using the EXACT SAME repaired `evaluate_t08_audit_suite`!
    rule_records: Dict[str, Dict[str, Any]] = {}
    val_rows = []
    for d in audit_docs:
        did = str(d["document_id"])
        txt = str(d.get("text") or "")
        pred = rule_based_extract_t08_schema(did, txt)
        v = validate_t08_extraction_output(json.dumps(pred, ensure_ascii=False), source_text=txt, expected_document_id=did)
        rule_records[did] = {"document_id": did, "base_document_id": d.get("base_document_id", did), **v}
        val_rows.append({
            "document_id": did,
            "audit_group": str(d.get("audit_role", "")),
            "transform_type": str(d.get("transform_type", "")),
            "was_modified": bool(d.get("was_modified", False)),
            "recurring_status": pred["recurring_status"],
            "operating_direction": pred["operating_direction"],
            "quality_score": pred["earnings_quality_score"],
            "json_valid": v["json_valid"],
            "schema_valid": v["schema_valid"],
            "required_field_completeness": v["required_field_completeness"],
            "citation_exists_rate": v["citation_exists_rate"],
            "exact_offset_rate": v["exact_offset_rate"],
            "hallucinated_no_evidence": v["hallucinated_no_evidence"],
            "semantic_consistency_ok": v["semantic_consistency_ok"],
        })
    df_val = pd.DataFrame(val_rows)
    df_val.to_csv(out_d / "e4_rule_baseline_4level_validation_400_v2.csv", index=False)

    orig_ids = [str(d["document_id"]) for d in audit_docs if d.get("audit_role") == "original"]
    rule_orig = {k: rule_records[k] for k in orig_ids}
    rule_rep = {k: rule_records[k] for k in orig_ids[:50]}
    rule_by = lambda role: {str(d["document_id"]): rule_records[str(d["document_id"])] for d in audit_docs if d.get("audit_role") == role}
    rule_audit_report = evaluate_t08_audit_suite(
        audit_docs,
        rule_orig,
        rule_rep,
        rule_by("anonymized"),
        rule_by("denumeric"),
        rule_by("counterfactual"),
        rule_by("identity_swap"),
        model_id="AUTO_RULE_BASELINE_V2",
        revision="deterministic_regex",
    )

    # 2. Evaluate REAL Colab Qwen3-4B-Instruct-2507 Stage-3 audit outputs if present (else explicit PENDING!)
    llm_maps, llm_status = load_colab_llm_audit_outputs(imported_root=imp_root)
    colab_llm_audit_report: Dict[str, Any]
    e3_comparison_summary: Dict[str, Any]
    if llm_maps is not None:
        sample_rec = next(iter(llm_maps["original"].values()), {})
        colab_llm_audit_report = evaluate_t08_audit_suite(
            audit_docs,
            llm_maps["original"],
            llm_maps["repeat50"],
            llm_maps["anonymized"],
            llm_maps["denumeric"],
            llm_maps["counterfactual"],
            llm_maps["identity_swap"],
            model_id=str(sample_rec.get("model_id", "Qwen/Qwen3-4B-Instruct-2507")),
            revision=str(sample_rec.get("revision", "unknown")),
        )
        colab_llm_audit_report["status"] = "EVALUATED_REAL_COLAB_OUTPUT"
        (out_d / "e4_qwen3_4b_repaired_audit_report.json").write_text(
            json.dumps(colab_llm_audit_report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        comp_df, e3_comparison_summary = _eval_e3_100_comparison(review_df, llm_maps["original"])
        comp_df.to_csv(out_d / "e3_review_100_rule_vs_qwen3_4b.csv", index=False, encoding="utf-8-sig")
    else:
        colab_llm_audit_report = {
            "status": "PENDING",
            "note": "Colab Qwen3-4B-Instruct-2507 Stage-3 audit JSONLs not yet imported; zero fallback.",
            **llm_status,
        }
        e3_comparison_summary = {"status": "PENDING", "n_e3_docs": len(review_df)}

    # 3. E5 Embedding Contamination Audit:
    #    (a) Local BGE-small-zh-v1.5 (if not skipped during quick synthetic tests)
    #    (b) Real Colab Qwen3-Embedding-0.6B & BAAI/bge-m3 P4/P5 cosine similarity on full 7,041 DEV events (when imported!)
    e5_local_audit: Dict[str, Any] = {"status": "SKIPPED_IN_FAST_MODE"}
    if not skip_local_bge_encode:
        audit_texts = [str(d.get("text") or "") for d in audit_docs]
        emb_audit, _ = encode_texts_local_bge(audit_texts, batch_size=64, max_length=256)
        audit_id_to_idx = {str(d["document_id"]): i for i, d in enumerate(audit_docs)}
        proto_vecs, _ = encode_texts_local_bge([
            "主营业务收入大幅增长，核心产品销量持续提升，订单饱满，产能释放带动毛利率改善",
            "出售子公司股权确认大额非经常性投资收益及政府补助，主营业务盈利无实质改善",
        ], batch_size=2, max_length=128)
        axis_q = proto_vecs[0] - proto_vecs[1]
        axis_q = axis_q / max(float(np.linalg.norm(axis_q)), 1e-12)

        def _pair_cos(role_name: str) -> Dict[str, Any]:
            cos_l, ao_l, ap_l = [], [], []
            for d in audit_docs:
                if d.get("audit_role") != role_name:
                    continue
                ip = audit_id_to_idx[str(d["document_id"])]
                io = audit_id_to_idx[str(d["base_document_id"])]
                vo, vp = emb_audit[io], emb_audit[ip]
                cos_l.append(float(np.dot(vo, vp)))
                ao_l.append(float(np.dot(vo, axis_q)))
                ap_l.append(float(np.dot(vp, axis_q)))
            ao, ap = np.array(ao_l), np.array(ap_l)
            return {
                "n_pairs": len(cos_l),
                "mean_cosine_sim": round(float(np.mean(cos_l)), 4) if cos_l else np.nan,
                "p10_cosine_sim": round(float(np.quantile(cos_l, 0.10)), 4) if cos_l else np.nan,
                "mean_quality_axis_shift": round(float(np.mean(ap - ao)), 4) if len(ao) else np.nan,
                "axis_rank_corr": round(float(pd.Series(ao).corr(pd.Series(ap), method="spearman")), 4) if len(ao) >= 5 else np.nan,
            }

        e5_local_audit = {
            "model_id": LOCAL_EMB_MODEL,
            "p4_anonymized_50": _pair_cos("anonymized"),
            "p5_denumeric_50": _pair_cos("denumeric"),
            "e5_identity_swap_50": _pair_cos("identity_swap"),
            "counterfactual_50": _pair_cos("counterfactual"),
        }

    # Check real Colab dual-embedding P4/P5 invariance on ALL 7,041 DEV events (zero fallback!)
    dev_ids = ev_dev["document_id"].astype(str).tolist()
    e5_colab_embeddings: Dict[str, Any] = {}
    for mkey in ("qwen3_emb_0.6b", "bge_m3"):
        mat_o, meta_o = load_colab_embedding_matrix(mkey, "orig", dev_ids, imported_root=imp_root)
        mat_a, meta_a = load_colab_embedding_matrix(mkey, "p4_anon", dev_ids, imported_root=imp_root)
        mat_d, meta_d = load_colab_embedding_matrix(mkey, "p5_denum", dev_ids, imported_root=imp_root)
        if mat_o is None:
            e5_colab_embeddings[mkey] = {"status": "PENDING", "meta": meta_o}
            continue
        res_m: Dict[str, Any] = {
            "status": "EVALUATED",
            "model_id": meta_o["model_id"],
            "revision": meta_o["revision_resolved"],
            "embedding_dimension": meta_o["embedding_dimension"],
            "coverage_orig": meta_o["coverage_rate"],
        }
        if mat_a is not None:
            m_ok = meta_o["matched_mask"] & meta_a["matched_mask"]
            cos_a = np.sum(mat_o[m_ok] * mat_a[m_ok], axis=1)
            res_m["p4_anon_cosine_all7041"] = {"n": int(m_ok.sum()), "mean": round(float(np.mean(cos_a)), 4), "p10": round(float(np.quantile(cos_a, 0.10)), 4)}
        if mat_d is not None:
            m_ok = meta_o["matched_mask"] & meta_d["matched_mask"]
            cos_d = np.sum(mat_o[m_ok] * mat_d[m_ok], axis=1)
            res_m["p5_denum_cosine_all7041"] = {"n": int(m_ok.sum()), "mean": round(float(np.mean(cos_d)), 4), "p10": round(float(np.quantile(cos_d, 0.10)), 4)}
        e5_colab_embeddings[mkey] = res_m

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "audit_corpus": str(audit_v2_path.name),
        "n_audit_docs": len(audit_docs),
        "n_unique_originals": len(orig_ids),
        "colab_imported_root": str(imp_root),
        "auto_rule_baseline_repaired_audit": rule_audit_report,
        "colab_qwen3_4b_repaired_audit": colab_llm_audit_report,
        "e3_100_review_comparison": e3_comparison_summary,
        "e5_local_bge_small_audit_v2": e5_local_audit,
        "e5_colab_dual_embeddings_audit": e5_colab_embeddings,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_d / "t08_e_semantic_eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--colab-dir", default=None, help="Override Colab imported assets root (for mock E2E testing)")
    ap.add_argument("--out-dir", default=None, help="Override output directory")
    ap.add_argument("--skip-local-bge", action="store_true", help="Skip local CPU BGE-small re-encoding")
    args = ap.parse_args()
    res = run_semantic_eval(
        colab_dir=Path(args.colab_dir) if args.colab_dir else None,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        skip_local_bge_encode=args.skip_local_bge,
    )
    print("\n=== TS-T08-E Repaired Audit Summary ===")
    print("Rule Baseline gate_pass:", res["auto_rule_baseline_repaired_audit"]["gate_pass"])
    print("Colab Qwen3-4B status  :", res["colab_qwen3_4b_repaired_audit"].get("status"))
    if res["colab_qwen3_4b_repaired_audit"].get("status") == "EVALUATED_REAL_COLAB_OUTPUT":
        print(json.dumps(res["colab_qwen3_4b_repaired_audit"], ensure_ascii=False, indent=2))
    print("Colab Dual Embeddings  :", json.dumps(res["e5_colab_dual_embeddings_audit"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
