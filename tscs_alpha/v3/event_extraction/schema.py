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

SCHEMA_VERSION = "v3_t07_event_extraction_v1"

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
