"""Strict PIT Historical Risk Event Retrieval (R0-R5), 8-State Lifecycle & Dynamic Change Factors (TS-T09-D).

Core invariants:
  1. STRICT POINT-IN-TIME: For any current announcement with `(published_at, pub_date, document_id)`,
     ONLY historical notices satisfying `hist.published_at < cur.published_at` (strictly earlier timestamp;
     never same-or-future notices!) may enter retrieval, lifecycle classification, or change factors.
  2. FUTURE-APPEND INVARIANCE: Appending arbitrary future notices after `cur.published_at` produces
     BIT-FOR-BIT identical retrieval results, lifecycle state, and dynamic change features for `cur`!
  3. CASE-DISAMBIGUATION: Extracts Chinese court case numbers, bond/debt codes, and counterparty cues
     so two unrelated legal disputes of the same company are not blindly merged.
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

LIFECYCLE_STATES = (
    "FIRST_DISCLOSURE",
    "FOLLOW_UP",
    "ESCALATION",
    "MITIGATION",
    "RESOLUTION",
    "ROUTINE_NOTICE",
    "CORRECTION",
    "UNKNOWN",
)

# Regex patterns for Chinese legal case IDs, regulatory doc numbers, escalation/mitigation/resolution cues
_CASE_ID_RE = re.compile(r"[（(]\s*(?:19|20)\d{2}\s*[）)]\s*[\u4e00-\u9fff\d]{1,12}(?:民|刑|行|执|破|仲|调|初|终|再|申|财保|罚|立)[\u4e00-\u9fff\d\-\s]{0,12}第?\s*\d+\s*号")
_CORRECTION_RE = re.compile(r"更正|补充公告|修订|勘误")
_ROUTINE_RE = re.compile(r"股票交易异常波动|交易异常波动|股价异动|股票交易严重异常波动|定期风险提示|例行")
_PROGRESS_RE = re.compile(r"进展|后续|续|再次|二次|三次|第[二三四五六七八九十\d]+次|更新|补充")
_ESCALATION_RE = re.compile(
    r"加重|扩大|新增|恶化|未能按期|违约|被冻结|轮候冻结|查封|扣押|强制执行|失信被执行|"
    r"行政处罚决定|立案调查|退市风险警示|\*ST|暂停上市|终止上市|败诉|二审维持|终审|"
    r"大额减值|巨额亏损|被申请破产|重整|无法清偿|逾期未还|司法拍卖"
)
_MITIGATION_RE = re.compile(
    r"解除冻结|解除查封|解除质押|撤销退市风险警示|撤销其他风险警示|摘帽|和解|调解|"
    r"展期|延期兑付|部分偿还|已偿还|已清偿|撤诉|驳回原告|胜诉|免予处罚|减轻|缓解|恢复正常"
)
_RESOLUTION_RE = re.compile(
    r"结案|审结|执结|执行完毕|履行完毕|撤诉|调解结案|终审判决|生效判决|"
    r"收到行政处罚决定书|立案调查结案|已全部偿还|债务清偿完毕|终止重整|重整计划执行完毕"
)
_LIABILITY_CONFIRM_RE = re.compile(
    r"行政处罚决定书|终审判决|生效判决|败诉|应支付|应赔偿|责令改正|罚款|没收违法所得|"
    r"计提(?:资产|信用|商誉)?减值准备|确认预计负债|已构成违约|逾期本息"
)
_UNCERTAINTY_RE = re.compile(
    r"不确定性|无法预计|无法准确估计|尚存在|尚未收到|尚在调查|尚在审理|暂无法判断|"
    r"可能对|存在重大不确定|敬请广大投资者注意投资风险|最终结果以"
)
_ENTITY_CUE_RE = re.compile(
    r"([\u4e00-\u9fff]{2,14}(?:有限公司|股份有限公司|银行|信托|证券|法院|仲裁委员会|证监会|证监局|交易所))"
)
_AMOUNT_YUAN_RE = re.compile(
    r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(亿元|万元|元|万美元|亿美元|万港元|亿港元)"
)


def extract_case_ids(text: str) -> List[str]:
    return sorted(set(re.sub(r"\s+", "", m.group(0)) for m in _CASE_ID_RE.finditer(str(text or ""))))


def extract_entities(text: str, max_k: int = 8) -> List[str]:
    found = [m.group(1) for m in _ENTITY_CUE_RE.finditer(str(text or ""))]
    # Filter overly generic boilerplate phrases
    stop = {"股份有限公司", "有限责任公司", "上市公司", "全资子公司", "控股子公司"}
    uniq = []
    for e in found:
        if e not in stop and e not in uniq:
            uniq.append(e)
        if len(uniq) >= max_k:
            break
    return uniq


def _tokenize_chinese_bm25(text: str) -> List[str]:
    """Fast deterministic CJK bigram + alphanumeric tokenizer for BM25 lexical matching."""
    s = re.sub(r"\s+", "", str(text or ""))
    if not s:
        return []
    toks: List[str] = []
    for m in re.finditer(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+", s):
        seg = m.group(0)
        if seg[0].isascii():
            if len(seg) >= 2:
                toks.append(seg.lower())
        else:
            L = len(seg)
            if L == 1:
                toks.append(seg)
            else:
                for i in range(L - 1):
                    toks.append(seg[i : i + 2])
    return toks


def bm25_rank_candidates(
    query_text: str,
    candidate_texts: Sequence[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Pure-Python deterministic Okapi BM25 similarity scores for a query against candidate docs."""
    n = len(candidate_texts)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    q_toks = _tokenize_chinese_bm25(query_text)
    if not q_toks:
        return np.zeros(n, dtype=np.float64)

    doc_tfs = [Counter(_tokenize_chinese_bm25(t)) for t in candidate_texts]
    doc_lens = np.array([sum(c.values()) for c in doc_tfs], dtype=np.float64)
    avgdl = max(float(np.mean(doc_lens)), 1.0)

    df: Counter = Counter()
    for c in doc_tfs:
        for tok in c.keys():
            df[tok] += 1

    scores = np.zeros(n, dtype=np.float64)
    q_unique = Counter(q_toks)
    for tok, qf in q_unique.items():
        n_q = df.get(tok, 0)
        if n_q == 0:
            continue
        idf = math.log(1.0 + (n - n_q + 0.5) / (n_q + 0.5))
        for i, c in enumerate(doc_tfs):
            tf = c.get(tok, 0)
            if tf == 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (doc_lens[i] / avgdl))
            scores[i] += qf * idf * (tf * (k1 + 1.0) / max(denom, 1e-9))
    return scores


def lexical_jaccard_similarity(text_a: str, text_b: str) -> float:
    sa = set(_tokenize_chinese_bm25(text_a))
    sb = set(_tokenize_chinese_bm25(text_b))
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb) / max(len(sa | sb), 1))


def classify_causal_lifecycle_8state(
    title: str,
    clean_text: str,
    primary_category: str,
    is_material_risk: bool,
    is_routine_trading: bool,
    cur_severity: float,
    prior_same_cat_365d: int,
    prior_any_mat_365d: int,
    prior_max_sev_365d: float,
    has_case_id_match: bool,
    top_hist_sim: float,
) -> Dict[str, Any]:
    """Deterministic 8-state risk lifecycle classifier + escalation/mitigation/resolution flags (TS-T09-D2).

    Distinguishes event stage from severity change:
      - FIRST_DISCLOSURE / FOLLOW_UP / ESCALATION / MITIGATION / RESOLUTION / ROUTINE_NOTICE / CORRECTION / UNKNOWN
    """
    t = str(title or "")
    body = str(clean_text or "")
    full = (t + " " + body[:2500]).strip()

    is_corr = bool(_CORRECTION_RE.search(t))
    is_rout = bool(is_routine_trading or _ROUTINE_RE.search(t))
    has_prog_word = bool(_PROGRESS_RE.search(t))
    esc_hits = len(_ESCALATION_RE.findall(full))
    mit_hits = len(_MITIGATION_RE.findall(full))
    res_hits = len(_RESOLUTION_RE.findall(full))
    liab_hits = len(_LIABILITY_CONFIRM_RE.findall(full))
    unc_hits = len(_UNCERTAINTY_RE.findall(full))

    has_prior_related = (prior_same_cat_365d > 0) or has_case_id_match or (top_hist_sim >= 0.45)

    # Priority decision tree preserving clear distinction between stage & severity direction
    if is_corr:
        stage = "CORRECTION"
    elif is_rout and not is_material_risk:
        stage = "ROUTINE_NOTICE"
    elif res_hits >= 1 and (has_prior_related or has_prog_word or res_hits >= 2):
        stage = "RESOLUTION"
    elif mit_hits >= 1 and mit_hits > esc_hits and (has_prior_related or has_prog_word):
        stage = "MITIGATION"
    elif (has_prior_related or has_prog_word) and (
        (cur_severity > prior_max_sev_365d + 0.4 and prior_any_mat_365d > 0)
        or (esc_hits >= 2 and esc_hits > mit_hits)
    ):
        stage = "ESCALATION"
    elif has_prior_related or has_prog_word:
        stage = "FOLLOW_UP"
    elif is_material_risk or esc_hits >= 1:
        stage = "FIRST_DISCLOSURE"
    else:
        stage = "ROUTINE_NOTICE" if is_rout else "UNKNOWN"

    # Separate direction of risk change (resolution can be adverse if liability confirmed!)
    if stage == "ROUTINE_NOTICE":
        direction = "not_applicable"
    elif stage == "RESOLUTION":
        direction = "resolution_adverse" if (liab_hits >= 1 and mit_hits == 0) else "resolution_favorable"
    elif stage == "MITIGATION":
        direction = "mitigation"
    elif stage == "ESCALATION":
        direction = "escalation"
    elif stage == "FIRST_DISCLOSURE":
        direction = "new_event"
    elif stage == "FOLLOW_UP":
        direction = "unchanged_followup"
    else:
        direction = "UNKNOWN"

    return {
        "lifecycle_stage_rule": stage,
        "risk_direction_rule": direction,
        "esc_cue_hits": int(esc_hits),
        "mit_cue_hits": int(mit_hits),
        "res_cue_hits": int(res_hits),
        "liability_confirm_hits": int(liab_hits),
        "uncertainty_cue_hits": int(unc_hits),
    }


def retrieve_pit_history_for_event(
    cur_row: Dict[str, Any],
    firm_history_rows: List[Dict[str, Any]],
    cur_embedding: Optional[np.ndarray] = None,
    hist_embeddings: Optional[Dict[str, np.ndarray]] = None,
    lookback_days: int = 730,
    top_k: int = 3,
    max_context_chars: int = 600,
) -> Dict[str, Any]:
    """Strict PIT retrieval (R0-R5) + 8-state lifecycle + 10 dynamic event-change features (TS-T09-D).

    Guarantees `hist.published_at < cur.published_at` strictly!
    """
    cur_pub_at = str(cur_row["published_at"])
    cur_pub_date = pd.Timestamp(str(cur_row["pub_date"]))
    cur_did = str(cur_row["document_id"])
    cur_title = str(cur_row.get("title", ""))
    cur_body = str(cur_row.get("clean_text", "") or "")
    cur_cat = str(cur_row.get("primary_category", ""))
    cur_sev = float(cur_row.get("title_base_weight", 1.0))
    cur_amt = float(cur_row["t09_max_amount_rmb"]) if pd.notna(cur_row.get("t09_max_amount_rmb")) else np.nan
    cur_query = (cur_title + " " + cur_body[:1600]).strip()
    cur_cases = set(extract_case_ids(cur_title + " " + cur_body[:4500]))
    cur_ents = set(extract_entities(cur_query))

    # Strict PIT filter: strictly earlier published_at AND within lookback_days window
    eligible_hist: List[Tuple[int, Dict[str, Any]]] = []
    for h in firm_history_rows:
        h_pub = str(h["published_at"])
        if h_pub >= cur_pub_at or str(h["document_id"]) == cur_did:
            continue
        delta_days = int((cur_pub_date - pd.Timestamp(str(h["pub_date"]))).days)
        if 0 <= delta_days <= int(lookback_days):
            eligible_hist.append((delta_days, h))

    # Sort newest first deterministically
    eligible_hist.sort(key=lambda x: (x[0], str(x[1]["published_at"]), str(x[1]["document_id"])))

    # R1: Causal historical statistics
    prior_all_365 = [h for d, h in eligible_hist if d <= 365]
    prior_mat_180 = [h for d, h in eligible_hist if d <= 180 and bool(h.get("is_material_risk"))]
    prior_mat_365 = [h for d, h in eligible_hist if d <= 365 and bool(h.get("is_material_risk"))]
    prior_same_cat_365 = [h for d, h in eligible_hist if d <= 365 and str(h.get("primary_category")) == cur_cat]

    days_since_any = eligible_hist[0][0] if eligible_hist else -1
    mat_days = [d for d, h in eligible_hist if bool(h.get("is_material_risk"))]
    days_since_mat = mat_days[0] if mat_days else -1
    prior_max_sev_365 = max((float(h.get("title_base_weight", 0.0)) for h in prior_mat_365), default=0.0)

    # Event persistence: days since earliest notice in same-category 365d chain
    same_cat_days = [d for d, h in eligible_hist if d <= 365 and str(h.get("primary_category")) == cur_cat]
    event_persistence_days = max(same_cat_days) if same_cat_days else 0

    # Prior exposure amount (if available in historical records)
    prior_amts = [float(h["t09_max_amount_rmb"]) for _, h in eligible_hist if pd.notna(h.get("t09_max_amount_rmb")) and float(h["t09_max_amount_rmb"]) > 0]
    prior_max_amt = max(prior_amts) if prior_amts else np.nan
    if np.isfinite(cur_amt) and cur_amt > 0 and np.isfinite(prior_max_amt) and prior_max_amt > 0:
        exposure_growth = float(np.clip(math.log(cur_amt / prior_max_amt), -3.0, 3.0))
    elif np.isfinite(cur_amt) and cur_amt > 0 and not np.isfinite(prior_max_amt):
        exposure_growth = 0.5  # newly quantified monetary exposure
    else:
        exposure_growth = 0.0

    # R2: Most recent K titles
    r2_items = [
        {"document_id": str(h["document_id"]), "pub_date": str(h["pub_date"]), "days_ago": d, "title": str(h["title"]), "category": str(h.get("primary_category", ""))}
        for d, h in eligible_hist[:5]
    ]

    # R3 (BM25 + case/entity overlap), R4 (Embedding cosine), R5 (Hybrid)
    cand_texts = [(str(h.get("title", "")) + " " + str(h.get("clean_text", "") or "")[:600]).strip() for _, h in eligible_hist]
    bm25_raw = bm25_rank_candidates(cur_query, cand_texts) if eligible_hist else np.zeros(0, dtype=np.float64)
    bm25_norm = bm25_raw / max(float(np.max(bm25_raw)), 1e-9) if len(bm25_raw) and float(np.max(bm25_raw)) > 0 else np.zeros(len(eligible_hist), dtype=np.float64)

    jacc_scores = np.array([lexical_jaccard_similarity(cur_title, str(h.get("title", ""))) for _, h in eligible_hist], dtype=np.float64) if eligible_hist else np.zeros(0, dtype=np.float64)

    case_matches = np.zeros(len(eligible_hist), dtype=np.float64)
    entity_overlaps = np.zeros(len(eligible_hist), dtype=np.float64)
    cat_matches = np.zeros(len(eligible_hist), dtype=np.float64)
    recency_w = np.zeros(len(eligible_hist), dtype=np.float64)
    emb_cos = np.full(len(eligible_hist), np.nan, dtype=np.float64)

    cur_emb_norm = None
    if cur_embedding is not None and np.all(np.isfinite(cur_embedding)):
        nv = float(np.linalg.norm(cur_embedding))
        if nv > 1e-12:
            cur_emb_norm = cur_embedding / nv

    for i, (d, h) in enumerate(eligible_hist):
        ht = cand_texts[i]
        h_cases = set(extract_case_ids(str(h.get("title", "")) + " " + str(h.get("clean_text", "") or "")[:4500]))
        if cur_cases and (cur_cases & h_cases):
            case_matches[i] = 1.0
        h_ents = set(extract_entities(ht))
        if cur_ents and h_ents:
            entity_overlaps[i] = len(cur_ents & h_ents) / max(len(cur_ents | h_ents), 1)
        if str(h.get("primary_category", "")) == cur_cat:
            cat_matches[i] = 1.0
        recency_w[i] = math.exp(-d / 180.0)
        if cur_emb_norm is not None and hist_embeddings is not None:
            he = hist_embeddings.get(str(h["document_id"]))
            if he is not None and np.all(np.isfinite(he)):
                hn = float(np.linalg.norm(he))
                if hn > 1e-12:
                    emb_cos[i] = float(np.dot(cur_emb_norm, he / hn))

    has_emb = bool(len(emb_cos) > 0 and np.any(np.isfinite(emb_cos)))
    emb_fill = np.where(np.isfinite(emb_cos), np.clip(emb_cos, 0.0, 1.0), 0.0)

    # R3 score: BM25 + entity/case/category + mild recency
    r3_score = 0.45 * bm25_norm + 0.25 * case_matches + 0.15 * entity_overlaps + 0.10 * cat_matches + 0.05 * recency_w
    # R4 score: pure semantic embedding cosine (NaN-safe)
    r4_score = np.where(np.isfinite(emb_cos), emb_cos, -1.0)
    # R5 score: Hybrid lexical + semantic + entity/case + recency (gracefully falls back to R3 weights if embeddings absent)
    if has_emb:
        r5_score = 0.35 * emb_fill + 0.30 * bm25_norm + 0.15 * case_matches + 0.10 * entity_overlaps + 0.05 * cat_matches + 0.05 * recency_w
    else:
        r5_score = r3_score.copy()

    def _top_records(sc_arr: np.ndarray, k: int) -> List[Dict[str, Any]]:
        if len(sc_arr) == 0:
            return []
        order = np.argsort(-sc_arr, kind="mergesort")[:k]
        res = []
        for idx_o in order:
            if sc_arr[idx_o] <= 0.0:
                continue
            d_o, h_o = eligible_hist[int(idx_o)]
            res.append({
                "document_id": str(h_o["document_id"]),
                "pub_date": str(h_o["pub_date"]),
                "days_ago": int(d_o),
                "category": str(h_o.get("primary_category", "")),
                "title": str(h_o.get("title", "")),
                "score": round(float(sc_arr[idx_o]), 4),
                "case_id_match": bool(case_matches[idx_o] > 0.5),
                "emb_cosine": round(float(emb_cos[idx_o]), 4) if np.isfinite(emb_cos[idx_o]) else None,
            })
        return res

    r3_top = _top_records(r3_score, top_k)
    r4_top = _top_records(r4_score, top_k) if has_emb else []
    r5_top = _top_records(r5_score, top_k)

    max_jacc = float(np.max(jacc_scores)) if len(jacc_scores) else 0.0
    max_emb_cos = float(np.nanmax(emb_cos)) if has_emb else np.nan
    has_any_case_match = bool(np.any(case_matches > 0.5)) if len(case_matches) else False
    top_sim_for_lc = max(max_jacc, max_emb_cos if np.isfinite(max_emb_cos) else 0.0)

    lc = classify_causal_lifecycle_8state(
        title=cur_title,
        clean_text=cur_body,
        primary_category=cur_cat,
        is_material_risk=bool(cur_row.get("is_material_risk", False)),
        is_routine_trading=bool(cur_row.get("is_routine_trading", False)),
        cur_severity=cur_sev,
        prior_same_cat_365d=len(prior_same_cat_365),
        prior_any_mat_365d=len(prior_mat_365),
        prior_max_sev_365d=prior_max_sev_365,
        has_case_id_match=has_any_case_match,
        top_hist_sim=top_sim_for_lc,
    )

    # 10 Dynamic Event-Change Factors (TS-T09-D3)
    textual_novelty = round(1.0 - max_jacc, 4)
    hist_semantic_distance = round(1.0 - float(np.clip(max_emb_cos, -1.0, 1.0)), 4) if np.isfinite(max_emb_cos) else np.nan
    stage_esc_map = {
        "ESCALATION": 1.0, "FIRST_DISCLOSURE": 0.6, "FOLLOW_UP": 0.1,
        "CORRECTION": 0.0, "ROUTINE_NOTICE": -0.2, "MITIGATION": -0.6, "RESOLUTION": -0.4, "UNKNOWN": 0.0,
    }
    risk_escalation = round(
        stage_esc_map.get(lc["lifecycle_stage_rule"], 0.0)
        + 0.25 * float(np.clip(cur_sev - prior_max_sev_365, -2.0, 2.0))
        + (0.3 if lc["risk_direction_rule"] == "resolution_adverse" else 0.0),
        4,
    )
    risk_recurrence = round(math.log1p(len(prior_mat_365)), 4)
    liability_confirmation = float(min(1.0, lc["liability_confirm_hits"] / 2.0))
    resolution_prob = float(1.0 if lc["lifecycle_stage_rule"] == "RESOLUTION" else (0.5 if lc["lifecycle_stage_rule"] == "MITIGATION" else 0.0))
    body_kchars = max(len(cur_body) / 1000.0, 0.5)
    disclosure_uncertainty = round(min(1.0, lc["uncertainty_cue_hits"] / (2.0 * body_kchars)), 4)
    incremental_risk_info = round(
        textual_novelty * (1.0 if bool(cur_row.get("is_material_risk")) else 0.25) * (1.0 + 0.5 * max(risk_escalation, 0.0)),
        4,
    )

    # Compact bounded PIT history context string for LLM prompt (R1 / R2 / R5)
    r1_summary = (
        f"过去365天该公司共披露风险/提示公告{len(prior_all_365)}次（其中实质重大风险{len(prior_mat_365)}次，"
        f"同类别风险{len(prior_same_cat_365)}次，近180天实质风险{len(prior_mat_180)}次）；"
        + (f"距上次实质风险公告{days_since_mat}天。" if days_since_mat >= 0 else "此前730天内无实质重大风险记录。")
    )
    if r5_top:
        lines = [f"- [{x['pub_date']}，{x['days_ago']}天前，{x['category']}]{x['title']}" for x in r5_top]
        r5_context = ("\n".join(lines))[:max_context_chars]
    else:
        r5_context = "无历史相关风险公告（此前730天未检索到该公司的同类或相关风险公告）。"

    return {
        "document_id": cur_did,
        "prior_all_365d": int(len(prior_all_365)),
        "prior_mat_180d": int(len(prior_mat_180)),
        "prior_mat_365d": int(len(prior_mat_365)),
        "prior_same_cat_365d": int(len(prior_same_cat_365)),
        "days_since_last_any": int(days_since_any),
        "days_since_last_mat": int(days_since_mat),
        "prior_max_sev_365d": round(prior_max_sev_365, 3),
        "has_case_id_match": has_any_case_match,
        "cur_case_ids_count": len(cur_cases),
        "r2_recent_titles": r2_items,
        "r3_bm25_top": r3_top,
        "r4_emb_top": r4_top,
        "r5_hybrid_top": r5_top,
        "r1_summary_text": r1_summary,
        "r5_context_text": r5_context,
        **lc,
        # 10 Dynamic Event-Change Factors (TS-T09-D3)
        "textual_novelty": textual_novelty,
        "hist_semantic_distance": hist_semantic_distance,
        "risk_escalation": risk_escalation,
        "event_persistence": int(event_persistence_days),
        "risk_recurrence": risk_recurrence,
        "exposure_growth": round(exposure_growth, 4),
        "liability_confirmation": round(liability_confirmation, 4),
        "resolution_prob": round(resolution_prob, 4),
        "disclosure_uncertainty": disclosure_uncertainty,
        "incremental_risk_info": incremental_risk_info,
    }
