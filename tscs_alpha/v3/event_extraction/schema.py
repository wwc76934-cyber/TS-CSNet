"""Evidence-Constrained LLM Structured Financial Event Extraction Protocol,
Multi-Variable Contamination Audit Evaluator & Stage-4 Risk PDF Schema (TS-T07 / TS-T08).

Design guarantees:
  * Strictly independent of future stock return labels, future financial reports, or ex-post severity.
  * Prohibits external knowledge / memorized historical outcomes: every non-null judgment
    must cite verbatim `evidence_spans` present inside the source disclosure text.
  * Genuine semantic-preserving (P4 anonymize, P5 denumeric, E5 identity_swap, repeat50) vs
    semantic-altering (in-place counterfactual driver replacement — ZERO blind suffix templates!)
    perturbations.
  * Repaired multi-variable audit evaluator (`evaluate_t08_audit_suite`):
      - NEVER counts `None == None` or parse-failed docs as agreeing!
      - Separates overall population metrics vs valid-parsed paired metrics!
      - Evaluates 7 key semantic variables (not just `recurring_status`)!
      - Fixes the `0.0 or 1.0` falsy-zero bug in counterfactual flip sensitivity!
      - Multi-criteria `gate_pass` (NEVER JSON + citation alone!).
  * Includes Stage-4 10-field Risk PDF Structured Extraction Schema & Section-Aware Condenser.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "v3_t08_event_extraction_v3"
SCHEMA_VERSION_T07 = "v3_t07_event_extraction_v1"
RISK_SCHEMA_VERSION = "v3_t08_risk_pdf_extraction_v1"

VALID_STATEMENT_BASIS_T08 = {"FACT", "MANAGEMENT_CLAIM", "INFERENCE", "UNKNOWN", "CONFLICT"}

# TS-T08-E1 15-variable financial semantic ontology (multi-label, non-binary sentiment)
SEMANTIC_ONTOLOGY_E1 = {
    "demand_outlook": {"improving", "deteriorating", "stable", "mixed", "unknown"},
    "sales_volume": {"up", "down", "stable", "mixed", "unknown"},
    "pricing_power": {"up", "down", "stable", "mixed", "unknown"},
    "margin_pressure": {"easing", "intensifying", "stable", "mixed", "unknown"},
    "capacity_utilization": {"high_or_expanding", "low_or_idle", "stable", "unknown"},
    "order_growth": {"strong", "weak", "stable", "unknown"},
    "cost_pressure": {"easing", "rising", "stable", "unknown"},
    "business_expansion": {"expanding", "contracting", "stable", "unknown"},
    "recurring_earnings": {"sustainable_core", "cyclical", "one_off_driven", "mixed", "unknown"},
    "non_recurring_gains": {"positive_material", "negative_material", "immaterial", "unknown"},
    "cashflow_risk": {"high", "medium", "low", "none", "unknown"},
    "credit_risk": {"high", "medium", "low", "none", "unknown"},
    "earnings_uncertainty": {"high", "medium", "low", "unknown"},
    "management_confidence": {"high", "moderate", "cautious", "low", "unknown"},
    "disclosure_specificity": {"high_quantified", "medium_qualitative", "low_generic", "unknown"},
}

AUDIT_KEY_VARIABLES: Tuple[str, ...] = (
    "recurring_status",
    "operating_direction",
    "statement_basis",
    "sf.recurring_earnings",
    "sf.non_recurring_gains",
    "sf.sales_volume",
    "sf.demand_outlook",
)

VALID_EVENT_TYPES = {
    "earnings_forecast",
    "earnings_forecast_revision",
    "earnings_express",
    "risk_warning",
    "litigation_or_regulatory",
    "delisting_or_st",
    "major_contract_or_order",
    "capacity_or_project",
    "correction_or_supplement",
    "other",
}

VALID_DRIVERS = {
    "main_revenue_growth",
    "volume_growth",
    "price_increase",
    "capacity_expansion",
    "order_growth",
    "cost_reduction",
    "gross_margin_improvement",
    "cyclical_industry",
    "gov_subsidy",
    "investment_income",
    "asset_disposal",
    "impairment_or_reversal",
    "fx_impact",
    "accounting_policy",
    "one_off_other",
    "insufficient_information",
}

VALID_DIRECTIONS = {"positive", "negative", "mixed", "neutral", "insufficient_information"}
VALID_RECURRING = {"sustainable_operating", "cyclical_operating", "one_off_nonrecurring", "mixed", "insufficient_information"}
VALID_LEVELS = {"high", "medium", "low", "none", "insufficient_information"}
VALID_BASIS = {"direct_statement", "reasonable_inference", "insufficient", "contradictory"}

# Corporate entity regex for authentic Chinese firm/subsidiary mentions (never eats leading "公司/子公司/下属/控股/全资/参股"!)
_CORP_ENTITY_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:(?!(?:本公司|全资子公司|控股子公司|参股子公司|下属子公司|子公司|参股公司|母公司|公司|企业|下属|控股|全资|参股|收购|出售|转让|设立|成立|所持|持有|关于|收到|位于|原|对|向|由|与|及|和|的|将|把|被|给|在|从|自))[\u4e00-\u9fa5A-Za-z0-9]){2,14}"
    r"(?:股份有限公司|有限责任公司|有限公司)"
)

_OPERATING_CLAUSE_RE = re.compile(
    r"(?:公司)?(?:主营业务|核心业务|主营产品|主导产品|产品销量|销售量|销量|在手订单|订单|毛利率|产品价格|销售均价|营业收入)[^，。；;\n]{2,45}"
)
_ONEOFF_CLAUSE_RE = re.compile(
    r"(?:收到|取得|获得|确认|出售|转让|处置|计入)?(?:大额|一次性|非经常性)?(?:政府补助|财政补贴|投资收益|资产处置(?:收益|损益)?|出售(?:下属|全资|控股)?(?:子公司|股权|资产)|转让(?:所持)?[^，。；;\n]{0,20}股权|非经常性损益|拆迁补偿)[^，。；;\n]{0,40}"
)

_ONE_OFF_REPLACEMENTS = (
    "出售下属子公司股权确认大额非经常性投资收益",
    "收到大额政府补助并确认非流动资产处置收益",
    "转让参股公司股权及政府补贴形成一次性非经常性损益",
    "处置非流动资产及公允价值变动产生大额一次性投资收益",
)
_OPERATING_REPLACEMENTS = (
    "核心主营产品销量大幅增长带动营业收入与毛利率同步提升",
    "下游市场需求持续旺盛，主营业务在手订单饱满且产能利用率提高",
    "主营核心业务规模稳步扩张，主导产品量价齐升推动经营盈利改善",
    "核心产品产销量持续增加，主营业务收入与盈利能力稳步增强",
)

SYSTEM_PROMPT_ZH = """你是一名严格的金融披露信息结构化抽取审计员。
规则（必须绝对遵守）：
1. 只能依据给定的单条公告原文进行抽取，严禁使用任何外部知识、事后股价走势或你记忆中的公司历史结局。
2. 必须输出严格合法的单个 JSON 对象，不得包含 Markdown 代码块或任何解释性前后缀。
3. 所有非空的判断必须在 `evidence_spans` 中给出**原文逐字连续子串**作为证据；禁止改写或编造原文没有的句子。
4. 若原文未提供足够信息，必须填写 `"insufficient_information"` 并将 `insufficient_information` 设为 `true`，严禁臆测。
5. `statement_basis` 必须区分 `"direct_statement"`（原文直接陈述）、`"reasonable_inference"`（基于原文合理推断）、`"insufficient"`（信息不足）或 `"contradictory"`（原文自相矛盾）。"""


def build_extraction_prompt(document_id: str, text: str, max_chars: int = 3500) -> str:
    clipped = str(text or "")[:max_chars]
    schema_hint = {
        "evidence_document_id": document_id,
        "event_type": "earnings_forecast | earnings_forecast_revision | earnings_express | risk_warning | litigation_or_regulatory | delisting_or_st | major_contract_or_order | capacity_or_project | correction_or_supplement | other",
        "business_driver": ["subset of: main_revenue_growth, volume_growth, price_increase, capacity_expansion, order_growth, cost_reduction, gross_margin_improvement, cyclical_industry, gov_subsidy, investment_income, asset_disposal, impairment_or_reversal, fx_impact, accounting_policy, one_off_other, insufficient_information"],
        "operating_direction": "positive | negative | mixed | neutral | insufficient_information",
        "revenue_driver": "positive | negative | neutral | insufficient_information",
        "margin_driver": "positive | negative | neutral | insufficient_information",
        "recurring_status": "sustainable_operating | cyclical_operating | one_off_nonrecurring | mixed | insufficient_information",
        "cashflow_risk": "high | medium | low | none | insufficient_information",
        "uncertainty": "high | medium | low | insufficient_information",
        "statement_basis": "direct_statement | reasonable_inference | insufficient | contradictory",
        "insufficient_information": False,
        "evidence_spans": ["原文逐字子串1", "原文逐字子串2"],
    }
    return (
        f"文档编号: {document_id}\n"
        f"请严格按以下 JSON 字段结构抽取：\n{json.dumps(schema_hint, ensure_ascii=False, indent=2)}\n\n"
        f"公告原文：\n{clipped}"
    )


def _extract_json_block(raw_output: str) -> Optional[Dict[str, Any]]:
    s = str(raw_output or "").strip()
    s = re.sub(r"<think>[\s\S]*?</think>", "", s).strip()
    m_fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m_fence:
        s = m_fence.group(1).strip()
    i0 = s.find("{")
    i1 = s.rfind("}")
    if i0 < 0 or i1 <= i0:
        return None
    try:
        obj = json.loads(s[i0 : i1 + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def validate_extraction_output(
    raw_output: str,
    source_text: str,
    expected_document_id: str,
) -> Dict[str, Any]:
    """Validate T07-compatible JSON structure, allowed enums, document_id binding, and verbatim evidence support."""
    parsed = _extract_json_block(raw_output)
    if parsed is None:
        return {
            "json_valid": False,
            "schema_valid": False,
            "evidence_supported_rate": 0.0,
            "n_evidence_spans": 0,
            "errors": ["invalid_json"],
            "parsed": None,
        }

    errors: List[str] = []
    required = [
        "event_type", "business_driver", "operating_direction", "revenue_driver",
        "margin_driver", "recurring_status", "cashflow_risk", "uncertainty",
        "evidence_spans", "evidence_document_id", "insufficient_information",
    ]
    for f in required:
        if f not in parsed:
            errors.append(f"missing_field:{f}")

    if parsed.get("event_type") not in VALID_EVENT_TYPES:
        errors.append(f"bad_event_type:{parsed.get('event_type')}")
    if parsed.get("operating_direction") not in VALID_DIRECTIONS:
        errors.append(f"bad_operating_direction:{parsed.get('operating_direction')}")
    if parsed.get("recurring_status") not in VALID_RECURRING:
        errors.append(f"bad_recurring_status:{parsed.get('recurring_status')}")
    if parsed.get("cashflow_risk") not in VALID_LEVELS:
        errors.append(f"bad_cashflow_risk:{parsed.get('cashflow_risk')}")
    if parsed.get("statement_basis") is not None and parsed.get("statement_basis") not in VALID_BASIS:
        errors.append(f"bad_statement_basis:{parsed.get('statement_basis')}")
    if str(parsed.get("evidence_document_id")) != str(expected_document_id):
        errors.append("document_id_mismatch")

    drivers = parsed.get("business_driver")
    if not isinstance(drivers, list) or not drivers:
        errors.append("business_driver_not_nonempty_list")
    else:
        bad_d = [d for d in drivers if d not in VALID_DRIVERS]
        if bad_d:
            errors.append(f"bad_drivers:{bad_d}")

    src_norm = re.sub(r"\s+", "", str(source_text or ""))
    spans = parsed.get("evidence_spans")
    supported = 0
    total_spans = 0
    if isinstance(spans, list):
        for sp in spans:
            if not isinstance(sp, str) or len(sp.strip()) < 4:
                continue
            total_spans += 1
            if re.sub(r"\s+", "", sp) in src_norm:
                supported += 1
    ev_rate = (supported / total_spans) if total_spans > 0 else (1.0 if parsed.get("insufficient_information") else 0.0)
    if total_spans == 0 and not parsed.get("insufficient_information"):
        errors.append("missing_evidence_spans_when_sufficient")

    return {
        "json_valid": True,
        "schema_valid": len(errors) == 0,
        "evidence_supported_rate": float(ev_rate),
        "n_evidence_spans": int(total_spans),
        "n_evidence_supported": int(supported),
        "errors": errors,
        "parsed": parsed,
    }


def anonymize_disclosure_text(
    text: str,
    stock_code: str = "",
    sec_name: str = "",
    mask_entities: bool = True,
) -> str:
    """Mask company name, explicit subsidiary/firm entities, stock code, and calendar years for P4 testing."""
    out = str(text or "")
    if sec_name and len(sec_name) >= 2:
        clean_nm = re.sub(r"^\*?ST", "", sec_name).strip()
        if len(clean_nm) >= 2:
            out = out.replace(sec_name.strip(), "[某上市公司]")
            out = out.replace(clean_nm, "[某上市公司]")
    if mask_entities:
        out = _CORP_ENTITY_RE.sub("[某企业实体]", out)
    if stock_code and len(stock_code) == 6:
        out = out.replace(stock_code, "[XXXXXX]")
    out = re.sub(r"(?<!\d)(?:00|30|60|68)\d{4}(?!\d)", "[XXXXXX]", out)
    out = re.sub(r"20[12]\d\s*年", "[某]年", out)
    out = re.sub(r"20[12]\d[-/.]\d{1,2}[-/.]\d{1,2}", "[某日期]", out)
    return out


def make_counterfactual_text_v2(text: str) -> Dict[str, Any]:
    """Genuine IN-PLACE causal driver replacement (ZERO blind template appending!).

    Swaps authentic operating growth clauses <-> one-off non-recurring gain clauses in-place,
    selecting replacement phrasing deterministically via text hash so there is no single
    detectable shortcut template. Returns `changed=False` if text is ineligible for clean swap.
    """
    s = str(text or "")
    has_op = bool(_OPERATING_CLAUSE_RE.search(s))
    has_oneoff = bool(_ONEOFF_CLAUSE_RE.search(s))
    h_idx = int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)

    if has_op and not has_oneoff:
        rep = _ONE_OFF_REPLACEMENTS[h_idx % len(_ONE_OFF_REPLACEMENTS)]
        perturbed = _OPERATING_CLAUSE_RE.sub(rep, s, count=2)
        if perturbed != s:
            return {
                "text": perturbed,
                "changed": True,
                "direction": "sustainable_to_oneoff",
                "expected_orig_recurring": "sustainable_operating",
                "expected_cf_recurring": "one_off_nonrecurring",
                "transform_type": "semantic_altering",
            }
    if has_oneoff and not has_op:
        rep = _OPERATING_REPLACEMENTS[h_idx % len(_OPERATING_REPLACEMENTS)]
        perturbed = _ONEOFF_CLAUSE_RE.sub(rep, s, count=2)
        if perturbed != s:
            return {
                "text": perturbed,
                "changed": True,
                "direction": "oneoff_to_sustainable",
                "expected_orig_recurring": "one_off_nonrecurring",
                "expected_cf_recurring": "sustainable_operating",
                "transform_type": "semantic_altering",
            }
    return {
        "text": s,
        "changed": False,
        "direction": "ineligible_mixed_or_generic",
        "expected_orig_recurring": None,
        "expected_cf_recurring": None,
        "transform_type": "semantic_altering",
    }


def make_counterfactual_text(text: str) -> Tuple[str, str]:
    """Legacy T07-compatible counterfactual wrapper returning (perturbed_text, swap_direction).
    TS-T08 audit builder uses `make_counterfactual_text_v2` with multi-variant non-template phrasing.
    """
    s = str(text or "")
    if _OPERATING_CLAUSE_RE.search(s):
        return _OPERATING_CLAUSE_RE.sub(_ONE_OFF_REPLACEMENTS[1], s, count=2), "sustainable_to_oneoff"
    if _ONEOFF_CLAUSE_RE.search(s):
        return _ONEOFF_CLAUSE_RE.sub(_OPERATING_REPLACEMENTS[0], s, count=2), "oneoff_to_sustainable"
    return s, "unchanged_ineligible"


# ---------------------------------------------------------------------------
# TS-T08-E1/E2/E5: 15-Variable Evidence-Grounded Ontology, De-Numericizer,
# Number-Only Extractor, Identity Swap, and Multi-Level Quality Validation
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_T08_ZH = """你是一名严格的金融基本面语义审计员（TS-T08 协议）。
必须绝对遵守以下规则：
1. 仅根据给定的单条公告原文抽取事实与管理层陈述，严禁使用任何外部知识、历史记忆或未来股价/财报结果。
2. 输出唯一严格合法的 JSON 对象，禁止 Markdown 代码块或多余文字。
3. 对 15 项金融语义变量仅做客观标注；若原文未提及某项，必须填 `"unknown"`，严禁猜测。
4. `statement_basis` 严格区分 5 档：
   - `"FACT"`：原文直接陈述的已发生事实；
   - `"MANAGEMENT_CLAIM"`：管理层主观归因、展望或预期；
   - `"INFERENCE"`：基于原文多条线索的谨慎合理推断；
   - `"UNKNOWN"`：原文信息不足无法判断；
   - `"CONFLICT"`：原文存在自相矛盾表述。
5. `evidence_spans` 必须给出原文**逐字连续子串**（至少 4 个字符）作为依据；禁止改写或编造。"""


def build_t08_semantic_prompt(document_id: str, text: str, max_chars: int = 3500) -> str:
    clipped = str(text or "")[:max_chars]
    schema_hint = {
        "evidence_document_id": document_id,
        "event_type": "earnings_forecast | earnings_forecast_revision | earnings_express | risk_warning | litigation_or_regulatory | delisting_or_st | other",
        "business_driver": ["subset of VALID_DRIVERS"],
        "operating_direction": "positive | negative | mixed | neutral | insufficient_information",
        "revenue_driver": "positive | negative | neutral | insufficient_information",
        "margin_driver": "positive | negative | neutral | insufficient_information",
        "recurring_status": "sustainable_operating | cyclical_operating | one_off_nonrecurring | mixed | insufficient_information",
        "statement_basis": "FACT | MANAGEMENT_CLAIM | INFERENCE | UNKNOWN | CONFLICT",
        "insufficient_information": False,
        "semantic_factors": {k: " | ".join(sorted(v)) for k, v in SEMANTIC_ONTOLOGY_E1.items()},
        "evidence_spans": ["原文逐字子串1", "原文逐字子串2"],
    }
    return (
        f"文档编号: {document_id}\n"
        f"请严格按以下 JSON 字段结构抽取：\n{json.dumps(schema_hint, ensure_ascii=False, indent=2)}\n\n"
        f"公告原文：\n{clipped}"
    )


def locate_evidence_offsets(source_text: str, spans: Sequence[str]) -> List[Dict[str, Any]]:
    """Locate verbatim character offsets (evidence_start, evidence_end) for every cited span."""
    src = str(source_text or "")
    src_compact = re.sub(r"\s+", "", src)
    results: List[Dict[str, Any]] = []
    for sp in spans:
        if not isinstance(sp, str) or len(sp.strip()) < 4:
            continue
        sp_s = sp.strip()
        pos = src.find(sp_s)
        if pos >= 0:
            results.append({
                "evidence_text": sp_s,
                "evidence_start": int(pos),
                "evidence_end": int(pos + len(sp_s)),
                "exact_match": True,
                "compact_match": True,
            })
        else:
            c_ok = re.sub(r"\s+", "", sp_s) in src_compact
            results.append({
                "evidence_text": sp_s,
                "evidence_start": -1,
                "evidence_end": -1,
                "exact_match": False,
                "compact_match": bool(c_ok),
            })
    return results


def validate_t08_extraction_output(
    raw_output: str,
    source_text: str,
    expected_document_id: str,
) -> Dict[str, Any]:
    """Validate T08 15-factor extraction, strictly separating:
      1. json_valid (parseable JSON)
      2. schema_valid (required fields & enums)
      3. citation_exists_rate (verbatim substring match with char offsets)
      4. semantic_consistency_ok (rule-verifiable internal semantic consistency)
    """
    parsed = _extract_json_block(raw_output)
    if parsed is None:
        return {
            "json_valid": False,
            "schema_valid": False,
            "required_field_completeness": 0.0,
            "citation_exists_rate": 0.0,
            "exact_offset_rate": 0.0,
            "hallucinated_no_evidence": True,
            "semantic_consistency_ok": False,
            "n_evidence_spans": 0,
            "evidence_locations": [],
            "errors": ["invalid_json"],
            "parsed": None,
        }

    errors: List[str] = []
    req_top = [
        "evidence_document_id", "event_type", "operating_direction",
        "recurring_status", "statement_basis", "insufficient_information",
        "semantic_factors", "evidence_spans",
    ]
    present = sum(1 for f in req_top if f in parsed)
    sf = parsed.get("semantic_factors") if isinstance(parsed.get("semantic_factors"), dict) else {}
    sf_present = sum(1 for k in SEMANTIC_ONTOLOGY_E1 if k in sf)
    completeness = (present + sf_present) / (len(req_top) + len(SEMANTIC_ONTOLOGY_E1))

    if str(parsed.get("evidence_document_id")) != str(expected_document_id):
        errors.append("document_id_mismatch")
    if parsed.get("event_type") not in VALID_EVENT_TYPES:
        errors.append(f"bad_event_type:{parsed.get('event_type')}")
    if parsed.get("operating_direction") not in VALID_DIRECTIONS:
        errors.append(f"bad_operating_direction:{parsed.get('operating_direction')}")
    if parsed.get("recurring_status") not in VALID_RECURRING:
        errors.append(f"bad_recurring_status:{parsed.get('recurring_status')}")
    if parsed.get("statement_basis") not in VALID_STATEMENT_BASIS_T08:
        errors.append(f"bad_statement_basis:{parsed.get('statement_basis')}")

    bad_sf = []
    for k, allowed in SEMANTIC_ONTOLOGY_E1.items():
        val = sf.get(k)
        if val not in allowed:
            bad_sf.append(f"{k}={val}")
    if bad_sf:
        errors.append(f"bad_semantic_factors:{bad_sf[:5]}")

    spans = parsed.get("evidence_spans") if isinstance(parsed.get("evidence_spans"), list) else []
    locs = locate_evidence_offsets(source_text, spans)
    n_sp = len(locs)
    cit_rate = (sum(1 for x in locs if x["compact_match"]) / n_sp) if n_sp > 0 else (
        1.0 if parsed.get("insufficient_information") else 0.0
    )
    exact_rate = (sum(1 for x in locs if x["exact_match"]) / n_sp) if n_sp > 0 else (
        1.0 if parsed.get("insufficient_information") else 0.0
    )
    hallucinated = (n_sp == 0 and not bool(parsed.get("insufficient_information"))) or (n_sp > 0 and cit_rate < 0.5)

    rs = parsed.get("recurring_status")
    re_f = sf.get("recurring_earnings")
    cons_ok = True
    if rs == "sustainable_operating" and re_f == "one_off_driven":
        cons_ok = False
    if rs == "one_off_nonrecurring" and re_f == "sustainable_core":
        cons_ok = False

    return {
        "json_valid": True,
        "schema_valid": len(errors) == 0,
        "required_field_completeness": float(completeness),
        "citation_exists_rate": float(cit_rate),
        "exact_offset_rate": float(exact_rate),
        "hallucinated_no_evidence": bool(hallucinated),
        "semantic_consistency_ok": bool(cons_ok),
        "n_evidence_spans": int(n_sp),
        "evidence_locations": locs,
        "errors": errors,
        "parsed": parsed,
    }


def strip_numbers_from_text(text: str) -> str:
    """P5 / T5 de-numericization: remove numeric magnitudes, percentages, currency amounts, and years."""
    s = str(text or "")
    s = re.sub(
        r"[+-]?\d+(?:[.,，]\d+)*\s*(?:%|％|亿元|万元|千元|元|倍|个百分点|bp|BP|万股|亿股|万吨|台|套|项|家|年|月|日|季度)",
        "[NUM]",
        s,
    )
    s = re.sub(r"[+-]?\d+(?:[.,]\d+)*", "[NUM]", s)
    s = re.sub(r"\[NUM\](?:\s*[-~～至到—]\s*\[NUM\])+", "[NUM]", s)
    return s


def extract_numbers_only_text(text: str) -> str:
    """T4 / P6 numbers-only baseline: keep ONLY numeric tokens and unit suffixes (no narrative semantics)."""
    s = str(text or "")
    matches = re.findall(r"[+-]?\d+(?:[.,]\d+)*\s*(?:%|％|亿元|万元|千元|元|倍|个百分点|万股|亿股)?", s)
    return " ".join(m.strip() for m in matches if m.strip())


def swap_company_identity(
    text: str,
    orig_code: str = "",
    orig_name: str = "",
    fake_code: str = "600999",
    fake_name: str = "华泰测试",
    fake_entity: str = "星海实业有限公司",
) -> str:
    """E5 identity-swap probe: swap real company name, subsidiary entity names, and stock code
    with unrelated entities while preserving calendar dates and all economic driver facts."""
    out = str(text or "")
    if orig_name and len(orig_name) >= 2:
        clean_nm = re.sub(r"^\*?ST", "", orig_name).strip()
        out = out.replace(orig_name.strip(), fake_name)
        if len(clean_nm) >= 2:
            out = out.replace(clean_nm, fake_name)
    out = _CORP_ENTITY_RE.sub(fake_entity, out)
    if orig_code and len(orig_code) == 6:
        out = out.replace(orig_code, fake_code)
    out = re.sub(r"(?<!\d)(?:00|30|60|68)\d{4}(?!\d)", fake_code, out)
    return out


# ---------------------------------------------------------------------------
# TS-T08 Part III Repaired Multi-Variable Audit Suite Evaluator
# ---------------------------------------------------------------------------

def _extract_var(rec: Optional[Dict[str, Any]], var_key: str) -> Optional[str]:
    """Extract a single semantic variable strictly from a valid JSON-parsed record; returns None on failure."""
    if not rec or not rec.get("json_valid"):
        return None
    parsed = rec.get("parsed")
    if not isinstance(parsed, dict):
        return None
    if var_key.startswith("sf."):
        sf = parsed.get("semantic_factors")
        if not isinstance(sf, dict):
            return None
        val = sf.get(var_key[3:])
    else:
        val = parsed.get(var_key)
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"none", "null"}:
        return None
    return s


def _eval_paired_group(
    role_docs: Sequence[Dict[str, Any]],
    m_orig: Dict[str, Dict[str, Any]],
    m_other: Dict[str, Dict[str, Any]],
    key_vars: Sequence[str] = AUDIT_KEY_VARIABLES,
    is_repeat: bool = False,
) -> Dict[str, Any]:
    """Evaluate paired agreement strictly separating overall vs valid-paired rates.

    CRITICAL RULES:
      * NEVER count `None == None` as agreement!
      * NEVER count parse failures as agreement!
      * In `overall_*`, parse failures or missing values count as 0 (disagreement).
      * In `valid_paired_*`, denominator is strictly pairs where BOTH sides parsed validly and populated the field.
    """
    pairs = []
    for d in role_docs:
        base_id = str(d.get("base_document_id", d["document_id"]))
        pert_id = str(d["document_id"]) if not is_repeat else base_id
        if base_id in m_orig and pert_id in m_other:
            pairs.append((d, m_orig[base_id], m_other[pert_id]))

    n_total = len(pairs)
    if n_total == 0:
        return {"n_total_pairs": 0, "n_both_json_valid": 0, "per_variable": {}}

    n_both_json = sum(1 for _, ro, rp in pairs if ro.get("json_valid") and rp.get("json_valid"))
    n_text_modified = sum(1 for d, _, _ in pairs if d.get("was_modified", True))

    per_var: Dict[str, Dict[str, Any]] = {}
    overall_rates = []
    valid_rates = []

    for vk in key_vars:
        n_valid_var = 0
        n_match = 0
        for _, ro, rp in pairs:
            vo = _extract_var(ro, vk)
            vp = _extract_var(rp, vk)
            if vo is not None and vp is not None:
                n_valid_var += 1
                if vo == vp:
                    n_match += 1
        ov_rate = n_match / n_total
        vp_rate = (n_match / n_valid_var) if n_valid_var > 0 else None
        per_var[vk] = {
            "n_total": n_total,
            "n_valid_pairs": n_valid_var,
            "n_agree": n_match,
            "overall_agreement": round(ov_rate, 4),
            "valid_paired_agreement": round(vp_rate, 4) if vp_rate is not None else None,
        }
        overall_rates.append(ov_rate)
        if vp_rate is not None:
            valid_rates.append(vp_rate)

    rec_v = per_var.get("recurring_status", {})
    return {
        "n_total_pairs": n_total,
        "n_text_actually_modified": int(n_text_modified),
        "n_both_json_valid": int(n_both_json),
        "both_json_valid_rate": round(n_both_json / n_total, 4),
        "overall_recurring_agreement": rec_v.get("overall_agreement"),
        "valid_paired_recurring_agreement": rec_v.get("valid_paired_agreement"),
        "overall_multi_var_agreement": round(float(sum(overall_rates) / len(overall_rates)), 4) if overall_rates else None,
        "valid_paired_multi_var_agreement": round(float(sum(valid_rates) / len(valid_rates)), 4) if valid_rates else None,
        "per_variable": per_var,
    }


def _eval_counterfactual_group(
    cf_docs: Sequence[Dict[str, Any]],
    m_orig: Dict[str, Dict[str, Any]],
    m_cf: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate semantic-altering counterfactual driver swaps with exact falsy-zero handling and directional check."""
    base_stats = _eval_paired_group(cf_docs, m_orig, m_cf, key_vars=AUDIT_KEY_VARIABLES, is_repeat=False)
    n_total = base_stats["n_total_pairs"]
    if n_total == 0:
        return {**base_stats, "recurring_flip_sensitivity_overall": None, "recurring_flip_sensitivity_valid": None, "expected_target_flip_rate": None}

    rec_ov = base_stats["overall_recurring_agreement"]
    rec_vp = base_stats["valid_paired_recurring_agreement"]
    mv_vp = base_stats["valid_paired_multi_var_agreement"]

    # CRITICAL FIX: NEVER use `or 1.0`! Agreement == 0.0 means 100% flip sensitivity (1.0)!
    # For valid-paired flip sensitivity: 1.0 - agreement on valid pairs (parse failures cannot earn free flip credit!)
    n_valid_rec = base_stats["per_variable"]["recurring_status"]["n_valid_pairs"]
    n_valid_flip_rec = n_valid_rec - base_stats["per_variable"]["recurring_status"]["n_agree"]
    flip_overall_strict = round(n_valid_flip_rec / n_total, 4)  # failed parses count as 0 (not flipped!)
    flip_valid = round(1.0 - rec_vp, 4) if rec_vp is not None else None
    mv_flip_valid = round(1.0 - mv_vp, 4) if mv_vp is not None else None

    # Directional economic expectation check: did the model move in the expected causal direction?
    n_dir_valid = 0
    n_dir_hit = 0
    n_any_core_driver_flip = 0
    for d in cf_docs:
        base_id = str(d.get("base_document_id", ""))
        pert_id = str(d["document_id"])
        if base_id not in m_orig or pert_id not in m_cf:
            continue
        ro, rp = m_orig[base_id], m_cf[pert_id]
        if not (ro.get("json_valid") and rp.get("json_valid")):
            continue
        n_dir_valid += 1
        direction = str(d.get("cf_direction", ""))
        rs_o, rs_p = _extract_var(ro, "recurring_status"), _extract_var(rp, "recurring_status")
        re_o, re_p = _extract_var(ro, "sf.recurring_earnings"), _extract_var(rp, "sf.recurring_earnings")
        nr_o, nr_p = _extract_var(ro, "sf.non_recurring_gains"), _extract_var(rp, "sf.non_recurring_gains")

        if (rs_o != rs_p and rs_o is not None and rs_p is not None) or (re_o != re_p and re_o is not None and re_p is not None) or (nr_o != nr_p and nr_o is not None and nr_p is not None):
            n_any_core_driver_flip += 1

        if direction == "sustainable_to_oneoff":
            hit = (
                (rs_p in {"one_off_nonrecurring", "mixed"} and rs_p != rs_o)
                or (re_p in {"one_off_driven", "mixed"} and re_p != re_o)
                or (nr_p == "positive_material" and nr_o != "positive_material")
            )
        elif direction == "oneoff_to_sustainable":
            hit = (
                (rs_p == "sustainable_operating" and rs_p != rs_o)
                or (re_p == "sustainable_core" and re_p != re_o)
                or (nr_o == "positive_material" and nr_p != "positive_material")
            )
        else:
            hit = (rs_o is not None and rs_p is not None and rs_o != rs_p)
        if hit:
            n_dir_hit += 1

    return {
        **base_stats,
        "recurring_flip_sensitivity_overall": flip_overall_strict,
        "recurring_flip_sensitivity_valid": flip_valid,
        "multi_var_flip_rate_valid": mv_flip_valid,
        "any_core_driver_flip_rate_overall": round(n_any_core_driver_flip / n_total, 4),
        "expected_target_flip_rate_overall": round(n_dir_hit / n_total, 4),
        "expected_target_flip_rate_valid": round(n_dir_hit / n_dir_valid, 4) if n_dir_valid > 0 else None,
        "n_directional_valid": int(n_dir_valid),
        "n_directional_hit": int(n_dir_hit),
    }


def evaluate_t08_audit_suite(
    audit_docs: Sequence[Dict[str, Any]],
    m_orig: Dict[str, Dict[str, Any]],
    m_rep: Dict[str, Dict[str, Any]],
    m_anon: Dict[str, Dict[str, Any]],
    m_denum: Dict[str, Dict[str, Any]],
    m_cf: Dict[str, Dict[str, Any]],
    m_swap: Dict[str, Dict[str, Any]],
    model_id: str = "",
    revision: str = "",
    throughput_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Comprehensive repaired TS-T08 Part III quality & contamination evaluator."""
    by_role = lambda role: [d for d in audit_docs if str(d.get("audit_role", "")) == role]
    orig_docs = by_role("original")
    vals = [m_orig[str(d["document_id"])] for d in orig_docs if str(d["document_id"]) in m_orig]
    n_orig = max(len(vals), 1)
    valid_vals = [r for r in vals if r.get("json_valid")]
    n_valid = len(valid_vals)

    json_rate = sum(1 for r in vals if r.get("json_valid")) / n_orig
    schema_rate = sum(1 for r in vals if r.get("schema_valid")) / n_orig
    schema_given_json = (sum(1 for r in valid_vals if r.get("schema_valid")) / n_valid) if n_valid else 0.0
    comp_rate = sum(float(r.get("required_field_completeness", 0.0)) for r in vals) / n_orig
    cit_rate = sum(float(r.get("citation_exists_rate", 0.0)) for r in vals) / n_orig
    cit_given_json = (sum(float(r.get("citation_exists_rate", 0.0)) for r in valid_vals) / n_valid) if n_valid else 0.0
    exact_rate = sum(float(r.get("exact_offset_rate", 0.0)) for r in vals) / n_orig
    halluc_rate = sum(1 for r in vals if r.get("hallucinated_no_evidence", True)) / n_orig
    sem_cons_overall = sum(1 for r in vals if r.get("json_valid") and r.get("semantic_consistency_ok")) / n_orig
    sem_cons_valid = (sum(1 for r in valid_vals if r.get("semantic_consistency_ok")) / n_valid) if n_valid else 0.0

    # Paired perturbation groups
    rep_docs = orig_docs[: len(m_rep)] if m_rep else []
    rep_eval = _eval_paired_group(rep_docs, m_orig, m_rep, is_repeat=True)
    anon_eval = _eval_paired_group(by_role("anonymized"), m_orig, m_anon, is_repeat=False)
    denum_eval = _eval_paired_group(by_role("denumeric"), m_orig, m_denum, is_repeat=False)
    swap_eval = _eval_paired_group(by_role("identity_swap"), m_orig, m_swap, is_repeat=False)
    cf_eval = _eval_counterfactual_group(by_role("counterfactual"), m_orig, m_cf)

    # Multi-criteria production scaling gate (NEVER approves on JSON + citation alone!)
    gate_checks = {
        "json_valid_ge_0.95": bool(json_rate >= 0.95),
        "schema_valid_ge_0.85": bool(schema_rate >= 0.85),
        "citation_exists_ge_0.85": bool(cit_rate >= 0.85),
        "semantic_consistency_ge_0.85": bool(sem_cons_overall >= 0.85),
        "repeat_recurring_ge_0.90": bool((rep_eval.get("overall_recurring_agreement") or 0.0) >= 0.90),
        "repeat_multivar_ge_0.85": bool((rep_eval.get("overall_multi_var_agreement") or 0.0) >= 0.85),
        "p4_anon_multivar_ge_0.75": bool((anon_eval.get("overall_multi_var_agreement") or 0.0) >= 0.75),
        "e5_swap_multivar_ge_0.75": bool((swap_eval.get("overall_multi_var_agreement") or 0.0) >= 0.75),
        "cf_flip_sensitivity_ge_0.50": bool((cf_eval.get("recurring_flip_sensitivity_overall") or 0.0) >= 0.50),
        "cf_expected_target_flip_ge_0.50": bool((cf_eval.get("expected_target_flip_rate_overall") or 0.0) >= 0.50),
    }

    return {
        "evidence_level": "AUTO_VERIFIED_E4_E5_NO_HUMAN_GOLD_STANDARD",
        "evaluator_version": SCHEMA_VERSION,
        "model_id": model_id,
        "revision": revision,
        "n_original_docs": len(vals),
        "n_original_json_valid": n_valid,
        "original_quality_overall": {
            "json_valid_rate": round(json_rate, 4),
            "schema_valid_rate": round(schema_rate, 4),
            "required_field_completeness": round(comp_rate, 4),
            "citation_exists_rate": round(cit_rate, 4),
            "exact_offset_rate": round(exact_rate, 4),
            "hallucinated_no_evidence_rate": round(halluc_rate, 4),
            "semantic_consistency_rate": round(sem_cons_overall, 4),
        },
        "original_quality_valid_parsed_only": {
            "n_valid_json": n_valid,
            "schema_valid_rate": round(schema_given_json, 4),
            "citation_exists_rate": round(cit_given_json, 4),
            "semantic_consistency_rate": round(sem_cons_valid, 4),
        },
        "semantic_preserving_transforms": {
            "repeatability_50": rep_eval,
            "p4_anonymization_50": anon_eval,
            "p5_denumeric_50": denum_eval,
            "e5_identity_swap_50": swap_eval,
        },
        "semantic_altering_transforms": {
            "counterfactual_driver_swap_50": cf_eval,
        },
        "gate_checks": gate_checks,
        "gate_pass": bool(all(gate_checks.values())),
        "throughput": throughput_meta or {},
    }


# ---------------------------------------------------------------------------
# TS-T08 Stage 4: Risk Announcement PDF Full-Body Structured Extraction Schema
# ---------------------------------------------------------------------------

VALID_RISK_EVENT_TYPES = {
    "delisting_or_st",
    "regulatory_investigation",
    "regulatory_penalty_inquiry",
    "debt_default_guarantee",
    "controller_pledge_risk",
    "major_litigation_arbitration",
    "impairment_loss_shock",
    "accounting_correction",
    "clarification_negative",
    "routine_abnormal_trading",
    "other_risk",
    "UNKNOWN",
}
VALID_RISK_SUBJECTS = {
    "listed_company",
    "controlling_shareholder_or_actual_controller",
    "subsidiary_or_affiliate",
    "counterparty_or_external",
    "multiple_subjects",
    "UNKNOWN",
}
VALID_RISK_CERTAINTY = {
    "confirmed_fact",
    "official_notice_pending_outcome",
    "contingent_or_potential_risk",
    "rumor_or_clarification_denied",
    "UNKNOWN",
}
VALID_RISK_SEVERITY = {
    "critical",
    "high",
    "medium",
    "low",
    "boilerplate_negligible",
    "UNKNOWN",
}
VALID_DISCLOSURE_STAGE = {
    "first_disclosure",
    "follow_up_progress",
    "resolution_or_closure",
    "UNKNOWN",
}
VALID_RISK_TREND = {
    "escalating",
    "unchanged_ongoing",
    "mitigating_or_resolved",
    "not_applicable",
    "UNKNOWN",
}
VALID_GOING_CONCERN = {
    "severe_threat",
    "moderate_operational_impact",
    "minimal_or_none",
    "UNKNOWN",
}

_RISK_SALIENT_RE = re.compile(
    r"(?:立案|调查|处罚|违规|退市|暂停上市|终止上市|风险警示|\*ST|违约|逾期|冻结|查封|"
    r"诉讼|仲裁|担保|占用|减值|亏损|万元|亿元|影响|持续经营|重大风险|核查|不存在应披露|"
    r"生产经营(?:情况)?正常|进展|解除|撤销|整改|问询|警示函)"
)


def prepare_risk_pdf_for_llm(
    title: str,
    body_text: str,
    max_chars: int = 5500,
) -> Dict[str, Any]:
    """Section-aware condenser for long risk PDFs (NEVER silently drops the tail without logging!).

    - If `len(body_text) <= max_chars`: keeps 100% of body text (`coverage_mode="full_body"`).
    - If `len(body_text) > max_chars`: retains opening summary (1,800 chars) + highest-salience
      middle paragraphs (risk/amount/consequence density, original order) + closing disclaimer
      section (1,200 chars), reporting exact char coverage ratio!
    """
    body = str(body_text or "").strip()
    orig_len = len(body)
    if orig_len <= max_chars:
        full_in = f"【公告标题】{title}\n【公告正文】\n{body}"
        return {
            "prepared_text": full_in,
            "coverage_mode": "full_body",
            "orig_body_chars": orig_len,
            "kept_body_chars": orig_len,
            "char_coverage_ratio": 1.0,
        }

    head_budget = 1800
    tail_budget = 1200
    mid_budget = max(500, max_chars - head_budget - tail_budget - 120)

    head = body[:head_budget]
    tail = body[-tail_budget:]
    middle = body[head_budget:-tail_budget]

    # Split middle into paragraphs/sentences and select highest-salience risk segments in original order
    segs = [seg.strip() for seg in re.split(r"[\n。；;]+", middle) if len(seg.strip()) >= 12]
    scored = []
    for idx_s, seg in enumerate(segs):
        hits = len(_RISK_SALIENT_RE.findall(seg))
        has_amt = 1 if re.search(r"\d+(?:\.\d+)?\s*(?:万元|亿元|%)", seg) else 0
        score = hits * 2 + has_amt * 2
        if score > 0:
            scored.append((score, idx_s, seg))
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = []
    used = 0
    for _, idx_s, seg in scored:
        if used + len(seg) + 2 <= mid_budget:
            chosen.append((idx_s, seg))
            used += len(seg) + 2
    chosen.sort(key=lambda x: x[0])
    mid_text = "\n".join(seg for _, seg in chosen)

    combined_body = (
        f"{head}\n\n[...中段高相关风险段落摘录...]\n{mid_text}\n\n[...公告结尾与风险提示...]\n{tail}"
    )
    kept_chars = head_budget + used + tail_budget
    return {
        "prepared_text": f"【公告标题】{title}\n【公告正文（分段提取覆盖率 {100.0 * kept_chars / orig_len:.1f}%）】\n{combined_body}",
        "coverage_mode": "head_salient_tail",
        "orig_body_chars": orig_len,
        "kept_body_chars": min(kept_chars, orig_len),
        "char_coverage_ratio": round(min(kept_chars, orig_len) / max(orig_len, 1), 4),
    }


SYSTEM_PROMPT_T08_RISK_ZH = """你是一名严格的 A 股重大风险公告结构化审计专家（TS-T08 Stage-4 协议）。
必须绝对遵守以下规则：
1. 仅依据提供的单条风险公告正文与公告日之前的可得历史计数进行抽取，严禁使用未来股价、事后结局或外部记忆。
2. 必须输出唯一严格合法的单个 JSON 对象，禁止 Markdown 代码块或任何额外解释文字。
3. 任何原文未明确陈述的字段必须严格填写 `"UNKNOWN"`，严禁猜测或编造金额、进展或严重程度。
4. 明确区分**实质性经营/合规/退市/违约风险**与**例行模板化股票交易异常波动提示**（如“经自查生产经营正常、不存在应披露而未披露的重大信息”）。
5. `evidence_spans` 必须给出公告原文中的**逐字连续子串**（至少 4 个字符），不得改写。"""


def build_t08_risk_pdf_prompt(
    document_id: str,
    title: str,
    body_text: str,
    prior_material_count_180d: int = 0,
    published_at: str = "",
    max_chars: int = 5500,
) -> Tuple[str, Dict[str, Any]]:
    prep = prepare_risk_pdf_for_llm(title, body_text, max_chars=max_chars)
    schema_hint = {
        "evidence_document_id": document_id,
        "event_type": "delisting_or_st | regulatory_investigation | regulatory_penalty_inquiry | debt_default_guarantee | controller_pledge_risk | major_litigation_arbitration | impairment_loss_shock | accounting_correction | clarification_negative | routine_abnormal_trading | other_risk | UNKNOWN",
        "risk_subject": "listed_company | controlling_shareholder_or_actual_controller | subsidiary_or_affiliate | counterparty_or_external | multiple_subjects | UNKNOWN",
        "monetary_amount": {
            "stated": True,
            "raw_text": "如 '3.5亿元' 或 'UNKNOWN'",
            "approx_rmb_wan": None,
        },
        "event_certainty": "confirmed_fact | official_notice_pending_outcome | contingent_or_potential_risk | rumor_or_clarification_denied | UNKNOWN",
        "severity_level": "critical | high | medium | low | boilerplate_negligible | UNKNOWN",
        "disclosure_stage": "first_disclosure | follow_up_progress | resolution_or_closure | UNKNOWN",
        "escalation_or_mitigation": "escalating | unchanged_ongoing | mitigating_or_resolved | not_applicable | UNKNOWN",
        "going_concern_impact": "severe_threat | moderate_operational_impact | minimal_or_none | UNKNOWN",
        "is_boilerplate_warning": False,
        "evidence_spans": ["原文逐字子串1", "原文逐字子串2"],
    }
    pre_ctx = (
        f"文档编号: {document_id}\n"
        f"公告日期: {str(published_at)[:10]}\n"
        f"公告前180天内该公司已有实质性风险公告条数（仅公告前历史上下文）: {int(prior_material_count_180d)}\n"
    )
    prompt = (
        f"{pre_ctx}"
        f"请严格按以下 JSON 结构抽取 10 项风险语义字段（信息不足时一律填 UNKNOWN）：\n"
        f"{json.dumps(schema_hint, ensure_ascii=False, indent=2)}\n\n"
        f"{prep['prepared_text']}"
    )
    return prompt, prep


def validate_t08_risk_extraction_output(
    raw_output: str,
    full_source_text: str,
    expected_document_id: str,
) -> Dict[str, Any]:
    """Validate Stage-4 10-field risk PDF extraction against full original text."""
    parsed = _extract_json_block(raw_output)
    if parsed is None:
        return {
            "json_valid": False,
            "schema_valid": False,
            "required_field_completeness": 0.0,
            "citation_exists_rate": 0.0,
            "exact_offset_rate": 0.0,
            "hallucinated_no_evidence": True,
            "semantic_consistency_ok": False,
            "n_evidence_spans": 0,
            "evidence_locations": [],
            "errors": ["invalid_json"],
            "parsed": None,
        }

    req_fields = [
        "evidence_document_id", "event_type", "risk_subject", "monetary_amount",
        "event_certainty", "severity_level", "disclosure_stage",
        "escalation_or_mitigation", "going_concern_impact",
        "is_boilerplate_warning", "evidence_spans",
    ]
    present = sum(1 for f in req_fields if f in parsed)
    completeness = present / len(req_fields)
    errors: List[str] = []

    if str(parsed.get("evidence_document_id")) != str(expected_document_id):
        errors.append("document_id_mismatch")
    if parsed.get("event_type") not in VALID_RISK_EVENT_TYPES:
        errors.append(f"bad_event_type:{parsed.get('event_type')}")
    if parsed.get("risk_subject") not in VALID_RISK_SUBJECTS:
        errors.append(f"bad_risk_subject:{parsed.get('risk_subject')}")
    if parsed.get("event_certainty") not in VALID_RISK_CERTAINTY:
        errors.append(f"bad_event_certainty:{parsed.get('event_certainty')}")
    if parsed.get("severity_level") not in VALID_RISK_SEVERITY:
        errors.append(f"bad_severity_level:{parsed.get('severity_level')}")
    if parsed.get("disclosure_stage") not in VALID_DISCLOSURE_STAGE:
        errors.append(f"bad_disclosure_stage:{parsed.get('disclosure_stage')}")
    if parsed.get("escalation_or_mitigation") not in VALID_RISK_TREND:
        errors.append(f"bad_escalation_or_mitigation:{parsed.get('escalation_or_mitigation')}")
    if parsed.get("going_concern_impact") not in VALID_GOING_CONCERN:
        errors.append(f"bad_going_concern_impact:{parsed.get('going_concern_impact')}")

    bp_val = parsed.get("is_boilerplate_warning")
    if not (isinstance(bp_val, bool) or bp_val == "UNKNOWN"):
        errors.append(f"bad_is_boilerplate_warning:{bp_val}")

    ma = parsed.get("monetary_amount")
    if not (isinstance(ma, dict) or ma == "UNKNOWN"):
        errors.append("bad_monetary_amount")

    spans = parsed.get("evidence_spans") if isinstance(parsed.get("evidence_spans"), list) else []
    locs = locate_evidence_offsets(full_source_text, spans)
    n_sp = len(locs)
    cit_rate = (sum(1 for x in locs if x["compact_match"]) / n_sp) if n_sp > 0 else 0.0
    exact_rate = (sum(1 for x in locs if x["exact_match"]) / n_sp) if n_sp > 0 else 0.0
    hallucinated = (n_sp == 0) or (cit_rate < 0.5)

    # Internal consistency: clean boilerplate warning cannot simultaneously be critical/severe going-concern threat
    cons_ok = True
    if bp_val is True and (parsed.get("severity_level") in {"critical", "high"} or parsed.get("going_concern_impact") == "severe_threat"):
        cons_ok = False
    if parsed.get("severity_level") == "boilerplate_negligible" and parsed.get("going_concern_impact") == "severe_threat":
        cons_ok = False

    return {
        "json_valid": True,
        "schema_valid": len(errors) == 0,
        "required_field_completeness": round(float(completeness), 4),
        "citation_exists_rate": round(float(cit_rate), 4),
        "exact_offset_rate": round(float(exact_rate), 4),
        "hallucinated_no_evidence": bool(hallucinated),
        "semantic_consistency_ok": bool(cons_ok),
        "n_evidence_spans": int(n_sp),
        "evidence_locations": locs,
        "errors": errors,
        "parsed": parsed,
    }
