"""Evidence-Constrained LLM Structured Financial Event Extraction Protocol & Evaluator (TS-T07 G4).

Design guarantees:
  * Strictly independent of future stock return labels.
  * Prohibits external knowledge / memorized historical outcomes: every non-null judgment
    must cite verbatim `evidence_spans` present inside the source disclosure text.
  * Explicitly separates: direct_statement, reasonable_inference, insufficient, contradictory.
  * Includes P4 anonymizer (company/code/year masking) and counterfactual driver-swap tests
    to audit memorization vs genuine text comprehension!
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "v3_t08_event_extraction_v2"
SCHEMA_VERSION_T07 = "v3_t07_event_extraction_v1"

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
    # Strip optional <think>...</think> reasoning block (Qwen3 thinking mode safety)
    s = re.sub(r"<think>[\s\S]*?</think>", "", s).strip()
    # Strip optional ```json ... ``` fence
    m_fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m_fence:
        s = m_fence.group(1).strip()
    # Locate outermost JSON object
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
    """Validate JSON structure, allowed enums, document_id binding, and verbatim evidence support."""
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

    # Verbatim evidence verification (normalize whitespace gently while requiring exact character match)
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
) -> str:
    """Mask company name, stock code, and calendar years for P4 lookahead-memorization testing."""
    out = str(text or "")
    if sec_name and len(sec_name) >= 2:
        clean_nm = re.sub(r"^\*?ST", "", sec_name).strip()
        if len(clean_nm) >= 2:
            out = out.replace(clean_nm, "[某上市公司]")
    if stock_code and len(stock_code) == 6:
        out = out.replace(stock_code, "[XXXXXX]")
    # Mask explicit stock codes (6-digit) and 4-digit years 2010-2026
    out = re.sub(r"\b(?:00|30|60|68)\d{4}\b", "[XXXXXX]", out)
    out = re.sub(r"20[12]\d\s*年", "[某]年", out)
    out = re.sub(r"20[12]\d[-/.]\d{1,2}[-/.]\d{1,2}", "[某日期]", out)
    return out


def make_counterfactual_text(text: str) -> Tuple[str, str]:
    """Generate a minimal counterfactual perturbation swapping sustainable operating <-> one-off drivers.

    Returns (perturbed_text, swap_direction). Used to test whether an LLM genuinely reads the
    reason text rather than recalling firm/period outcomes!
    """
    s = str(text or "")
    if re.search(r"主营业务|销量|订单|毛利率|产品价格", s):
        perturbed = re.sub(
            r"主营业务[^，。；]*|销量[^，。；]*|订单[^，。；]*|毛利率[^，。；]*",
            "收到大额政府补助及处置非流动资产产生的非经常性投资收益",
            s,
            count=2,
        )
        return perturbed, "sustainable_to_oneoff"
    if re.search(r"政府补助|投资收益|资产处置|非经常性损益", s):
        perturbed = re.sub(
            r"政府补助[^，。；]*|投资收益[^，。；]*|资产处置[^，。；]*|非经常性损益[^，。；]*",
            "主营业务核心产品销量大幅增长、在手订单饱满且毛利率持续提升",
            s,
            count=2,
        )
        return perturbed, "oneoff_to_sustainable"
    return s + "（注：本期业绩变动主要系收到一次性政府补助及资产处置收益所致，主营业务无显著增长。）", "append_oneoff"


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
      4. semantic_consistency_ok (rule-verifiable consistency between recurring_status & semantic_factors)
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

    # Rule-verifiable internal consistency check (recurring_status vs semantic_factors.recurring_earnings)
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
    """P5 / T5 de-numericization: remove numeric magnitudes, percentages, currency amounts, and years
    to test whether text models carry semantic information beyond re-reading disclosed numbers."""
    s = str(text or "")
    # Mask percentages, decimals, currency amounts, ranges, and standalone digits
    s = re.sub(r"[+-]?\d+(?:[.,，]\d+)*\s*(?:%|％|亿元|万元|千元|元|倍|个百分点|bp|BP|万股|亿股|万吨|台|套|项|家|年|月|日|季度)", "[NUM]", s)
    s = re.sub(r"[+-]?\d+(?:[.,]\d+)*", "[NUM]", s)
    # Collapse consecutive [NUM] ranges like [NUM]-[NUM] or [NUM]至[NUM]
    s = re.sub(r"\[NUM\](?:\s*[-~～至到—]\s*\[NUM\])+", "[NUM]", s)
    return s


def extract_numbers_only_text(text: str) -> str:
    """T4 / P6 numbers-only baseline: keep ONLY numeric tokens and unit suffixes (no narrative semantics)."""
    s = str(text or "")
    matches = re.findall(r"[+-]?\d+(?:[.,]\d+)*\s*(?:%|％|亿元|万元|千元|元|倍|个百分点|万股|亿股)?", s)
    return " ".join(m.strip() for m in matches if m.strip())


def swap_company_identity(text: str, orig_code: str, orig_name: str, fake_code: str = "600999", fake_name: str = "华泰测试") -> str:
    """E5 identity-swap probe: replace company name & stock code with an unrelated entity to detect memorization."""
    out = anonymize_disclosure_text(text, orig_code, orig_name)
    out = out.replace("[某上市公司]", fake_name).replace("[XXXXXX]", fake_code)
    return out
