"""TS-T08-E: Stratified Quality Evaluation Set, Rule-Grounded 15-Var Baseline, Local Frozen Embedding
(`BAAI/bge-small-zh-v1.5`) Production & E5 Lookahead/Contamination Audit (DEV 2013-2021).

Also produces reusable local frozen embeddings for ALL DEV (2013-2021) forecast events
(Original, P4 Anonymized, P5 De-Numericized) so TS-T08-F (M6) and TS-T08-G (G3) have
100% real empirical Embedding evidence even before Colab Qwen3-Embedding-0.6B / bge-m3 return!

Integrity guarantees:
  - Strictly DEV (2013-2021) only; ZERO 2022+ texts or returns used for selection/fitting.
  - All automated labels explicitly tagged `AUTO_RULE_BASELINE` (NEVER misrepresented as human gold standard).
  - Pretraining vintage risk explicitly flagged: `BAAI/bge-small-zh-v1.5` (released 2023-09) has
    pretraining cutoff AFTER 2013-2021 DEV -> explicitly marked `PRETRAINING_CONTAMINATION_RISK=TRUE`.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Tuple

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
    strip_numbers_from_text,
    validate_t08_extraction_output,
)
from tscs_alpha.v3.paths import t07_out_dir, t08_data_dir, t08_out_dir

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

    # Demand outlook
    d_pos = _hit([r"需求旺盛", r"市场需求(?:增长|增加|扩大|向好|回暖)", r"景气度(?:提升|上升|高)"])
    d_neg = _hit([r"需求(?:下滑|下降|不足|疲软|萎缩)", r"景气度(?:下行|下降)"])
    if d_pos and d_neg:
        sf["demand_outlook"] = "mixed"
    elif d_pos:
        sf["demand_outlook"] = "improving"
    elif d_neg:
        sf["demand_outlook"] = "deteriorating"

    # Sales volume
    v_pos = _hit([r"销量(?:大幅)?(?:增长|增加|提升|上升)", r"销售规模(?:扩大|增长)", r"出货量(?:增长|增加)"])
    v_neg = _hit([r"销量(?:下降|下滑|减少)", r"出货量(?:下降|减少)"])
    sf["sales_volume"] = "mixed" if (v_pos and v_neg) else ("up" if v_pos else ("down" if v_neg else "unknown"))

    # Pricing power
    p_pos = _hit([r"(?:产品)?价格(?:上涨|上升|提高|提价)", r"销售均价(?:上涨|上升|提高)"])
    p_neg = _hit([r"(?:产品)?价格(?:下降|下跌|下滑|降价)", r"销售均价(?:下降|下滑)"])
    sf["pricing_power"] = "mixed" if (p_pos and p_neg) else ("up" if p_pos else ("down" if p_neg else "unknown"))

    # Margin pressure
    m_int = _hit([r"毛利率(?:下降|下滑|承压|降低)", r"盈利能力(?:下降|承压)"])
    m_eas = _hit([r"毛利率(?:提升|提高|改善|上升|增加)"])
    sf["margin_pressure"] = "mixed" if (m_int and m_eas) else ("intensifying" if m_int else ("easing" if m_eas else "unknown"))

    # Capacity utilization
    c_hi = _hit([r"产能(?:释放|扩张|提升|满产|爬坡)", r"投产", r"达产"])
    c_lo = _hit([r"产能利用率(?:下降|不足)", r"停产", r"限产"])
    sf["capacity_utilization"] = "high_or_expanding" if c_hi else ("low_or_idle" if c_lo else "unknown")

    # Order growth
    o_hi = _hit([r"订单(?:充足|大幅增长|增长|增加|饱满)", r"中标"])
    o_lo = _hit([r"订单(?:减少|下降|不足|萎缩|延迟)"])
    sf["order_growth"] = "strong" if o_hi else ("weak" if o_lo else "unknown")

    # Cost pressure
    cp_hi = _hit([r"(?:原材料|上游|人工|采购|运输)?成本(?:上升|上涨|增加|承压)", r"费用(?:大幅)?(?:增加|上升)"])
    cp_lo = _hit([r"降本增效", r"成本(?:下降|降低|控制|减少)"])
    sf["cost_pressure"] = "rising" if cp_hi else ("easing" if cp_lo else "unknown")

    # Business expansion
    be_hi = _hit([r"新业务", r"新产品", r"市场开拓", r"拓展.*市场", r"并购", r"并表"])
    be_lo = _hit([r"收缩", r"剥离", r"退出.*业务", r"关停"])
    sf["business_expansion"] = "expanding" if be_hi else ("contracting" if be_lo else "unknown")

    # Non-recurring gains
    nr_pos = _hit([r"政府补助", r"财政补贴", r"投资收益", r"资产处置", r"出售(?:子公司|股权|资产)", r"公允价值变动", r"拆迁补偿", r"债务重组", r"非经常性损益"])
    nr_neg = _hit([r"商誉减值", r"计提.*资产减值", r"计提.*减值准备", r"大额减值"])
    sf["non_recurring_gains"] = "positive_material" if nr_pos else ("negative_material" if nr_neg else "unknown")

    # Cashflow & Credit risk
    cf_hi = _hit([r"现金流(?:紧张|承压|下降|恶化)", r"回款(?:缓慢|困难|延期)", r"资金紧张"])
    sf["cashflow_risk"] = "high" if cf_hi else "unknown"
    cr_hi = _hit([r"信用减值", r"坏账准备", r"应收账款(?:减值|逾期|坏账)", r"客户违约"])
    sf["credit_risk"] = "high" if cr_hi else "unknown"

    # Uncertainty & Confidence & Specificity
    eu_hi = _hit([r"不确定性", r"存在.*风险", r"审计.*调整", r"可能存在差异"])
    sf["earnings_uncertainty"] = "high" if eu_hi else "unknown"
    mc_hi = _hit([r"持续向好", r"稳步增长", r"核心竞争力(?:增强|提升)"])
    mc_lo = _hit([r"面临较大压力", r"严峻挑战", r"经营困难"])
    sf["management_confidence"] = "high" if mc_hi else ("cautious" if mc_lo else "unknown")

    n_quant = len(re.findall(r"\d+(?:\.\d+)?(?:%|亿元|万元)", txt))
    sf["disclosure_specificity"] = "high_quantified" if n_quant >= 2 else ("medium_qualitative" if len(txt) >= 50 else "low_generic")

    # Operating & recurring synthesis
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
    """Encode texts using frozen `BAAI/bge-small-zh-v1.5` (CLS pooling + L2 norm) on local CPU."""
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
            if (i // batch_size) % 25 == 0 and i > 0:
                print(f"    [bge-small-zh] encoded {i}/{n} ({time.time() - t0:.1f}s)", flush=True)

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


def build_e3_stratified_review_pack(ev_dev: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Build 100-doc stratified DEV review pack covering all 10 E3 strata (clearly marked AUTO_RULE_BASELINE)."""
    df = ev_dev.copy()
    txt = df["reason_text"].fillna("").astype(str)
    ft = df["predict_type"].fillna("").astype(str)

    strata_masks = [
        ("01_main_business_growth", (df["good"] == 1) & txt.str.contains(r"主营业务|销量|订单|产能", regex=True) & (~txt.str.contains(r"政府补助|投资收益|出售|资产处置|非经常", regex=True))),
        ("02_profit_decline", (df["bad"] == 1) & (~ft.str.contains("亏"))),
        ("03_one_off_gains", txt.str.contains(r"政府补助|财政补贴|投资收益|资产处置|出售.*股权|拆迁|非经常性损益", regex=True) & (df["good"] == 1)),
        ("04_multi_driver_mixed", txt.str.contains(r"主营业务|销量|收入", regex=True) & txt.str.contains(r"政府补助|投资收益|减值|非经常|汇率", regex=True)),
        ("05_turnaround_to_profit", ft == "扭亏"),
        ("06_loss_expansion_or_first_loss", ft.isin(["首亏", "增亏", "续亏"])),
        ("07_forecast_revision", df["is_revision_doc"].astype(bool) if "is_revision_doc" in df.columns else txt.str.contains(r"修正|更正|调整", regex=True)),
        ("08_negation_expressions", txt.str.contains(r"不再|并非|未能|未达|同比减少|下降而非|剔除|扣除", regex=True)),
        ("09_operating_risk_impairment", txt.str.contains(r"商誉减值|计提.*减值|坏账|诉讼|违约|亏损|停产", regex=True)),
        ("10_insufficient_or_short", (txt.str.len() < 35) | txt.str.contains(r"详见|见公告|原因如下", regex=True)),
    ]

    rng = np.random.default_rng(202608)
    picked_rows = []
    used_ids = set()
    for sname, mask in strata_masks:
        cands = df[mask & (~df["document_id"].isin(used_ids))]
        if len(cands) == 0:
            continue
        take = min(10, len(cands))
        idx = rng.choice(len(cands), size=take, replace=False)
        for r in cands.iloc[idx].itertuples(index=False):
            used_ids.add(r.document_id)
            auto = rule_based_extract_t08_schema(str(r.document_id), str(r.reason_text or ""))
            picked_rows.append({
                "stratum": sname,
                "document_id": str(r.document_id),
                "stock_code": str(r.code).zfill(6),
                "pub_date": str(r.notice),
                "report_period": str(r.report_period),
                "predict_type": str(r.predict_type),
                "amp_004": float(r.amp_004) if pd.notna(r.amp_004) else np.nan,
                "reason_text": str(r.reason_text or ""),
                "auto_baseline_source": "AUTO_RULE_BASELINE",
                "auto_recurring_status": auto["recurring_status"],
                "auto_operating_direction": auto["operating_direction"],
                "auto_quality_score": auto["earnings_quality_score"],
                "human_review_recurring_status": "",
                "human_review_notes": "",
            })

    review_df = pd.DataFrame(picked_rows)
    review_df.to_csv(out_dir / "e3_stratified_review_sample_100.csv", index=False, encoding="utf-8-sig")
    return review_df


def main() -> None:
    t0 = time.time()
    out_dir = t08_out_dir("semantic_eval")
    emb_dir = t08_data_dir("embeddings_local")

    ev_path = t07_out_dir("event_study") / "e0_remediated_events_dev_2013_2021.csv"
    ev_dev = pd.read_csv(ev_path, dtype={"code": str})
    ev_dev["code"] = ev_dev["code"].astype(str).str.zfill(6)
    print(f"[1/4] Loaded DEV forecast events: {len(ev_dev)} rows", flush=True)

    review_df = build_e3_stratified_review_pack(ev_dev, out_dir)
    print(f"  Built E3 10-stratum review worksheet: {len(review_df)} docs across {review_df['stratum'].nunique()} strata", flush=True)

    audit_path = t08_data_dir("colab_upload") / "corpus_llm_audit_t08_400.jsonl"
    audit_docs = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[2/4] Evaluating deterministic rule-grounded E1/E2 extractor on {len(audit_docs)} T08 audit docs...", flush=True)

    val_rows = []
    rule_preds: Dict[str, Dict[str, Any]] = {}
    for d in audit_docs:
        did = str(d["document_id"])
        txt = str(d.get("text") or "")
        pred = rule_based_extract_t08_schema(did, txt)
        rule_preds[did] = pred
        v = validate_t08_extraction_output(json.dumps(pred, ensure_ascii=False), source_text=txt, expected_document_id=did)
        val_rows.append({
            "document_id": did,
            "audit_group": str(d.get("audit_role", "")),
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
    df_val.to_csv(out_dir / "e4_rule_baseline_4level_validation_400.csv", index=False)

    # Counterfactual driver-swap & identity-swap audit on rule baseline
    cf_orig_scores, cf_swap_scores = [], []
    id_orig_scores, id_swap_scores = [], []
    for d in audit_docs:
        grp = str(d.get("audit_role", ""))
        did = str(d["document_id"])
        base_id = str(d.get("base_document_id", ""))
        if grp == "counterfactual" and base_id in rule_preds:
            cf_orig_scores.append(rule_preds[base_id]["earnings_quality_score"])
            cf_swap_scores.append(rule_preds[did]["earnings_quality_score"])
        elif grp == "identity_swap" and base_id in rule_preds:
            id_orig_scores.append(rule_preds[base_id]["earnings_quality_score"])
            id_swap_scores.append(rule_preds[did]["earnings_quality_score"])

    print(f"[3/4] Encoding 400-doc E5 contamination suite + ALL {len(ev_dev)} DEV events (Orig / P4 Anon / P5 DeNum) with {LOCAL_EMB_MODEL}...", flush=True)
    audit_texts = [str(d.get("text") or "") for d in audit_docs]
    emb_audit, meta_audit = encode_texts_local_bge(audit_texts, batch_size=64, max_length=256)
    audit_id_to_idx = {str(d["document_id"]): i for i, d in enumerate(audit_docs)}

    proto_texts = [
        "主营业务收入大幅增长，核心产品销量持续提升，订单饱满，产能释放带动毛利率改善",
        "出售子公司股权确认大额非经常性投资收益及政府补助，主营业务盈利无实质改善",
    ]
    proto_vecs, _ = encode_texts_local_bge(proto_texts, batch_size=2, max_length=128)
    axis_quality = proto_vecs[0] - proto_vecs[1]
    axis_quality = axis_quality / max(float(np.linalg.norm(axis_quality)), 1e-12)

    def _pair_audit(group_name: str) -> Dict[str, Any]:
        cos_list, axis_orig, axis_pert = [], [], []
        for d in audit_docs:
            if str(d.get("audit_role", "")) != group_name:
                continue
            i_p = audit_id_to_idx[str(d["document_id"])]
            base_id = str(d.get("base_document_id", ""))
            if base_id not in audit_id_to_idx:
                continue
            i_o = audit_id_to_idx[base_id]
            v_o, v_p = emb_audit[i_o], emb_audit[i_p]
            cos_list.append(float(np.dot(v_o, v_p)))
            axis_orig.append(float(np.dot(v_o, axis_quality)))
            axis_pert.append(float(np.dot(v_p, axis_quality)))
        ao = np.array(axis_orig, dtype=np.float64)
        ap = np.array(axis_pert, dtype=np.float64)
        return {
            "n_pairs": len(cos_list),
            "mean_cosine_sim": round(float(np.mean(cos_list)), 4) if cos_list else np.nan,
            "p10_cosine_sim": round(float(np.quantile(cos_list, 0.10)), 4) if cos_list else np.nan,
            "mean_quality_axis_orig": round(float(np.mean(ao)), 4) if len(ao) else np.nan,
            "mean_quality_axis_pert": round(float(np.mean(ap)), 4) if len(ap) else np.nan,
            "mean_quality_axis_shift": round(float(np.mean(ap - ao)), 4) if len(ao) else np.nan,
            "axis_rank_corr": round(float(pd.Series(ao).corr(pd.Series(ap), method="spearman")), 4) if len(ao) >= 5 else np.nan,
            "drop_on_perturbation_rate": round(float(np.mean(ap < ao)), 4) if len(ao) else np.nan,
        }

    e5_embedding_audit = {
        "p4_anonymized_vs_orig": _pair_audit("anonymized"),
        "p5_denumeric_vs_orig": _pair_audit("denumeric"),
        "counterfactual_driver_swap_vs_orig": _pair_audit("counterfactual"),
        "e5_identity_swap_vs_orig": _pair_audit("identity_swap"),
    }

    dev_doc_ids = ev_dev["document_id"].astype(str).tolist()
    dev_orig_texts = ev_dev["reason_text"].fillna("").astype(str).tolist()
    dev_anon_texts = [
        anonymize_disclosure_text(t, stock_code=str(c), sec_name=str(nm or ""))
        for t, nm, c in zip(dev_orig_texts, ev_dev.get("sec_name", pd.Series("", index=ev_dev.index)), ev_dev["code"])
    ]
    dev_denum_texts = [strip_numbers_from_text(t) for t in dev_orig_texts]

    emb_manifests = {}
    for tag, tlist in [("orig", dev_orig_texts), ("p4_anon", dev_anon_texts), ("p5_denum", dev_denum_texts)]:
        npy_p = emb_dir / f"bge_small_zh_dev_{tag}.npy"
        man_p = emb_dir / f"bge_small_zh_dev_{tag}_manifest.json"
        if npy_p.exists() and man_p.exists():
            old_m = json.loads(man_p.read_text(encoding="utf-8"))
            if old_m.get("n_docs") == len(tlist):
                emb_manifests[tag] = old_m
                print(f"  [SKIP cached] {npy_p.name} ({old_m['n_docs']} docs)", flush=True)
                continue
        mat, meta = encode_texts_local_bge(tlist, batch_size=64, max_length=256)
        np.save(npy_p, mat)
        meta["document_ids_sha256"] = hashlib.sha256("\n".join(dev_doc_ids).encode("utf-8")).hexdigest()
        meta["partition"] = "DEV_2013_2021_ONLY"
        meta["variant"] = tag
        man_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        emb_manifests[tag] = meta
        print(f"  [SAVED] {npy_p.name}: shape={mat.shape}, {meta['docs_per_sec']} docs/s", flush=True)

    pd.DataFrame({"row_idx": np.arange(len(dev_doc_ids)), "document_id": dev_doc_ids}).to_parquet(
        emb_dir / "bge_small_zh_dev_index.parquet", index=False
    )

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "local_embedding_model": LOCAL_EMB_MODEL,
        "local_embedding_release_date": LOCAL_EMB_RELEASE,
        "pretraining_contamination_warning": (
            f"{LOCAL_EMB_MODEL} was released on {LOCAL_EMB_RELEASE} (after 2013-2021 DEV). "
            "Must carry PRETRAINING_CONTAMINATION_RISK=TRUE; P4/P5/Counterfactual/Identity-Swap audits quantify sensitivity."
        ),
        "colab_llm_status": "PENDING_USER_COLAB_EXECUTION (pack & audited notebooks delivered in T08-D5; auto-import hook ready)",
        "e3_review_pack_rows": int(len(review_df)),
        "e3_review_strata_counts": review_df["stratum"].value_counts().to_dict(),
        "e4_rule_baseline_4level_metrics": {
            "n_docs": int(len(df_val)),
            "level1_json_valid_rate": round(float(df_val["json_valid"].mean()), 4),
            "level2_schema_valid_rate": round(float(df_val["schema_valid"].mean()), 4),
            "level2b_field_completeness": round(float(df_val["required_field_completeness"].mean()), 4),
            "level3_citation_exists_rate": round(float(df_val["citation_exists_rate"].mean()), 4),
            "level3b_exact_offset_rate": round(float(df_val["exact_offset_rate"].mean()), 4),
            "level4_semantic_consistency_rate": round(float(df_val["semantic_consistency_ok"].mean()), 4),
            "counterfactual_driver_swap_rule_shift": round(float(np.mean(np.array(cf_swap_scores) - np.array(cf_orig_scores))), 4) if cf_orig_scores else np.nan,
            "identity_swap_rule_exact_invariance_rate": round(float(np.mean(np.isclose(id_orig_scores, id_swap_scores))), 4) if id_orig_scores else np.nan,
        },
        "e5_local_embedding_contamination_audit": e5_embedding_audit,
        "local_embedding_manifests": emb_manifests,
    }
    (out_dir / "t08_e_semantic_eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== TS-T08-E Semantic Eval & E5 Contamination Audit ===")
    print(json.dumps(summary["e4_rule_baseline_4level_metrics"], indent=2))
    print(json.dumps(e5_embedding_audit, indent=2))
    print(f"\nTS-T08-E finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
