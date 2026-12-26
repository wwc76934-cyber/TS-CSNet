"""20-Variable Financial Risk LLM Schema, Contrastive PIT Prompts, Deterministic Financial Materiality Operators & Hybrid Reconciler (TS-T09-E).

Directly fixes ALL Round-1 LLM failure modes:
  1. `disclosure_stage` collapse (`120/120 first_disclosure`) -> contrastive rubric + PIT history context + hybrid anchor.
  2. Escalation vs Mitigation confusion -> explicit separated enum (`escalation`, `mitigation`, `unchanged_followup`, `new_event`, `resolution_adverse`, `resolution_favorable`, `not_applicable`, `UNKNOWN`).
  3. Evidence newline offset drop (`19.28%`) -> LLM reads cleaned text (`clean_text`) & quotes are mapped back to raw PDF offsets via `verify_quote_with_reversible_offsets`.
  4. `max_new_tokens=512` truncation -> schema compact JSON + default `max_new_tokens=768`.
  5. Long-document truncation -> smart head + risk/amount/conclusion paragraph selector (`build_risk_llm_excerpt`, never blindly slicing first 2048 tokens!).
  6. Deterministic financial materiality operators (`compute_deterministic_materiality_ratios`) separate LLM semantic extraction from exact arithmetic & PIT balance-sheet scaling!
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tscs_alpha.v3.risk_events import verify_quote_with_reversible_offsets

# Canonical 20-variable schema enums (TS-T09-E1)
SCHEMA_20_ENUMS: Dict[str, Tuple[str, ...]] = {
    "event_type": (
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
    ),
    "subject_relationship": (
        "listed_company",
        "subsidiary",
        "controlling_shareholder",
        "actual_controller",
        "director_officer",
        "guarantor_counterparty",
        "multiple",
        "UNKNOWN",
    ),
    "event_certainty": (
        "confirmed",
        "highly_likely",
        "contingent_investigation",
        "rumor_denied",
        "UNKNOWN",
    ),
    "severity_level": (
        "critical",
        "high",
        "medium",
        "low",
        "routine_boilerplate",
        "UNKNOWN",
    ),
    "disclosure_stage": (
        "FIRST_DISCLOSURE",
        "FOLLOW_UP",
        "ESCALATION",
        "MITIGATION",
        "RESOLUTION",
        "ROUTINE_NOTICE",
        "CORRECTION",
        "UNKNOWN",
    ),
    "escalation_or_mitigation": (
        "escalation",
        "mitigation",
        "unchanged_followup",
        "new_event",
        "resolution_adverse",
        "resolution_favorable",
        "not_applicable",
        "UNKNOWN",
    ),
    "currency": ("CNY", "USD", "HKD", "EUR", "OTHER", "NOT_APPLICABLE", "UNKNOWN"),
    "amount_type": (
        "litigation_claim",
        "confirmed_loss_or_penalty",
        "debt_default_overdue",
        "frozen_assets_or_account",
        "guarantee_exposure",
        "impairment_provision",
        "pledged_shares_value",
        "NOT_APPLICABLE",
        "UNKNOWN",
    ),
    "potential_financial_loss": ("severe", "moderate", "minor", "none_or_covered", "unquantifiable", "UNKNOWN"),
    "operating_impact": ("severe_disruption", "moderate_pressure", "limited_or_none", "UNKNOWN"),
    "liquidity_impact": ("severe_crunch", "moderate_strain", "limited_or_none", "UNKNOWN"),
    "going_concern_risk": ("high", "moderate", "low", "none", "UNKNOWN"),
    "legal_or_regulatory_status": (
        "filed_or_investigating",
        "first_instance_or_notice",
        "final_judgment_or_penalty",
        "settled_or_closed",
        "not_applicable",
        "UNKNOWN",
    ),
    "reversibility": ("irreversible", "partially_reversible", "reversible", "not_applicable", "UNKNOWN"),
    "uncertainty": ("high", "medium", "low", "UNKNOWN"),
    "incremental_information": ("high_new_shock", "moderate_update", "low_repetitive", "none_boilerplate", "UNKNOWN"),
}

REQUIRED_20_FIELDS = (
    "event_type",
    "risk_subject",
    "subject_relationship",
    "event_certainty",
    "severity_level",
    "disclosure_stage",
    "escalation_or_mitigation",
    "involved_amount",
    "currency",
    "amount_type",
    "potential_financial_loss",
    "operating_impact",
    "liquidity_impact",
    "going_concern_risk",
    "legal_or_regulatory_status",
    "reversibility",
    "uncertainty",
    "is_boilerplate",
    "incremental_information",
    "evidence_quotes",
)

# Conservative FX rates to CNY for deterministic conversion (PIT historical averages; flagged if non-CNY)
FX_TO_CNY: Dict[str, float] = {
    "CNY": 1.0,
    "RMB": 1.0,
    "USD": 6.80,
    "HKD": 0.87,
    "EUR": 7.60,
}

UNIT_TO_YUAN: Dict[str, float] = {
    "yuan": 1.0,
    "元": 1.0,
    "wan_yuan": 1e4,
    "万元": 1e4,
    "yi_yuan": 1e8,
    "亿元": 1e8,
}

_KEY_PARA_RE = re.compile(
    r"涉案金额|诉讼标的|冻结|查封|违约|逾期|立案|行政处罚|退市|减值|担保|质押|破产|重整|"
    r"持续经营|财务影响|对公司(?:本期|期后)?利润|风险提示|重大风险|进展|裁定|判决|和解|解除|"
    r"亿元|万元|美元|港元|原告|被告|被申请人"
)


def build_risk_llm_excerpt(clean_text: str, max_chars: int = 3800) -> Dict[str, Any]:
    """Select full body when short, or head + high-signal risk/amount/impact paragraphs + tail when long.

    Guarantees transparent coverage tracking (never mislabeling truncated text as full body!).
    """
    txt = str(clean_text or "").strip()
    if len(txt) <= max_chars:
        return {
            "excerpt": txt,
            "coverage_mode": "full_body",
            "char_coverage_ratio": 1.0 if txt else 0.0,
            "n_selected_paragraphs": len([p for p in txt.split("\n") if p.strip()]),
        }

    paras = [p.strip() for p in txt.split("\n") if p.strip()]
    if len(paras) <= 3:
        head = txt[: int(max_chars * 0.65)]
        tail = txt[-int(max_chars * 0.30) :]
        out = head + "\n[...中间略...]\n" + tail
        return {
            "excerpt": out,
            "coverage_mode": "head_tail_excerpt",
            "char_coverage_ratio": round(min(1.0, (len(head) + len(tail)) / max(len(txt), 1)), 4),
            "n_selected_paragraphs": 2,
        }

    # Always keep opening context (first 2 paragraphs) and closing conclusion/impact (last 2 paragraphs)
    must_keep = {0, 1, len(paras) - 2, len(paras) - 1}
    scored = []
    for idx, p in enumerate(paras):
        if idx in must_keep:
            continue
        hits = len(_KEY_PARA_RE.findall(p))
        scored.append((hits, -idx, idx))
    scored.sort(reverse=True)

    chosen = set(must_keep)
    cur_len = sum(len(paras[i]) for i in chosen)
    for hits, _, idx in scored:
        if hits == 0 and cur_len > int(max_chars * 0.70):
            break
        if cur_len + len(paras[idx]) + 2 <= max_chars:
            chosen.add(idx)
            cur_len += len(paras[idx]) + 2

    ordered_idx = sorted(chosen)
    parts: List[str] = []
    prev_i = -1
    for i in ordered_idx:
        if prev_i >= 0 and i > prev_i + 1:
            parts.append("[...省略非核心段落...]")
        parts.append(paras[i])
        prev_i = i
    excerpt = "\n".join(parts)
    if len(excerpt) > max_chars + 200:
        excerpt = excerpt[: max_chars + 200]
    covered_chars = sum(len(paras[i]) for i in ordered_idx)
    return {
        "excerpt": excerpt,
        "coverage_mode": "salient_paragraph_selection",
        "char_coverage_ratio": round(min(1.0, covered_chars / max(len(txt), 1)), 4),
        "n_selected_paragraphs": len(ordered_idx),
    }


SYSTEM_PROMPT_T09_RISK_20VAR = (
    "你是严谨的A股金融风险信息抽取分析师。请仅根据提供的【当前公告】与【历史PIT公告背景】（如有），"
    "抽取客观可核验的20项风险事实并输出严格合法的单个JSON对象，不得输出任何额外说明或Markdown标记。\n"
    "严格纪律：\n"
    "1. 严禁预测未来股价、涨跌幅或买卖建议。\n"
    "2. 严格区分 disclosure_stage：\n"
    "   - 若为股票交易异常波动、例行定期提示且无实质负面新事件 -> ROUTINE_NOTICE（is_boilerplate=true）；\n"
    "   - 若为更正/补充公告 -> CORRECTION；\n"
    "   - 若涉及结案、终审判决生效、收到正式处罚决定、全部清偿或撤诉 -> RESOLUTION；\n"
    "   - 若涉及解除冻结/质押、和解、胜诉、撤销警示、展期 -> MITIGATION；\n"
    "   - 若在既有事件基础上出现金额扩大、新增违约/冻结、升级立案/处罚/*ST/败诉 -> ESCALATION；\n"
    "   - 若标题含“进展/续/第X次”或历史背景已有同案/同类披露但无明显升级缓解 -> FOLLOW_UP；\n"
    "   - 仅当确属首次暴露的新实质风险事件且无历史同案披露时 -> FIRST_DISCLOSURE；\n"
    "   - 无足够依据判断时必须输出 UNKNOWN（严禁默认填 FIRST_DISCLOSURE！）。\n"
    "3. 严格区分原告/被告及风险主体（上市公司本体 vs 控股股东/实控人 vs 客户/交易对手），"
    "严禁把涉案/担保金额直接当作已确认损失。\n"
    "4. evidence_quotes 必须直接逐字复制当前公告中的1至3句关键原文子串（每句12-80字），不可改写。\n"
    "5. 信息缺失或无法判断时，相应字段必须填 UNKNOWN 或 NOT_APPLICABLE。"
)

USER_PROMPT_TEMPLATE_T09 = """【公告日期】{pub_date}
【公告标题】{title}
【历史PIT公告背景（模式: {history_mode}）】
{history_block}
【当前公告正文】
{body_excerpt}

请严格按以下20个字段输出单个JSON对象：
{{
  "event_type": "delisting_or_st|regulatory_investigation|regulatory_penalty_inquiry|debt_default_guarantee|controller_pledge_risk|major_litigation_arbitration|impairment_loss_shock|accounting_correction|clarification_negative|routine_abnormal_trading|other_risk|UNKNOWN",
  "risk_subject": "具体风险主体名称或角色（如上市公司本体/某子公司/控股股东/交易对手；并注明原告或被告如适用）",
  "subject_relationship": "listed_company|subsidiary|controlling_shareholder|actual_controller|director_officer|guarantor_counterparty|multiple|UNKNOWN",
  "event_certainty": "confirmed|highly_likely|contingent_investigation|rumor_denied|UNKNOWN",
  "severity_level": "critical|high|medium|low|routine_boilerplate|UNKNOWN",
  "disclosure_stage": "FIRST_DISCLOSURE|FOLLOW_UP|ESCALATION|MITIGATION|RESOLUTION|ROUTINE_NOTICE|CORRECTION|UNKNOWN",
  "escalation_or_mitigation": "escalation|mitigation|unchanged_followup|new_event|resolution_adverse|resolution_favorable|not_applicable|UNKNOWN",
  "involved_amount": {{"stated": true/false, "value_num": 数字或null, "unit": "yuan|wan_yuan|yi_yuan|null", "bound_type": "exact|lower_bound|upper_bound|range_mid|cumulative|UNKNOWN", "raw_text": "原文金额表述或null"}},
  "currency": "CNY|USD|HKD|EUR|OTHER|NOT_APPLICABLE|UNKNOWN",
  "amount_type": "litigation_claim|confirmed_loss_or_penalty|debt_default_overdue|frozen_assets_or_account|guarantee_exposure|impairment_provision|pledged_shares_value|NOT_APPLICABLE|UNKNOWN",
  "potential_financial_loss": "severe|moderate|minor|none_or_covered|unquantifiable|UNKNOWN",
  "operating_impact": "severe_disruption|moderate_pressure|limited_or_none|UNKNOWN",
  "liquidity_impact": "severe_crunch|moderate_strain|limited_or_none|UNKNOWN",
  "going_concern_risk": "high|moderate|low|none|UNKNOWN",
  "legal_or_regulatory_status": "filed_or_investigating|first_instance_or_notice|final_judgment_or_penalty|settled_or_closed|not_applicable|UNKNOWN",
  "reversibility": "irreversible|partially_reversible|reversible|not_applicable|UNKNOWN",
  "uncertainty": "high|medium|low|UNKNOWN",
  "is_boilerplate": true/false,
  "incremental_information": "high_new_shock|moderate_update|low_repetitive|none_boilerplate|UNKNOWN",
  "evidence_quotes": ["逐字原文证据1", "逐字原文证据2"]
}}"""


def build_risk_prompt(
    pub_date: str,
    title: str,
    clean_text: str,
    history_mode: str = "R5_HYBRID",
    r1_summary: str = "",
    r5_context: str = "",
    max_body_chars: int = 3800,
) -> Dict[str, Any]:
    """Construct controlled prompt across ablation modes: R0_NONE, R1_STATS, R5_HYBRID."""
    ex = build_risk_llm_excerpt(clean_text, max_chars=max_body_chars)
    if history_mode == "R0_NONE":
        hist_block = "未提供历史公告背景（单篇公告独立判断；若无法确定是否首次披露请结合标题线索或输出UNKNOWN）。"
    elif history_mode == "R1_STATS":
        hist_block = r1_summary or "无历史统计信息。"
    else:
        hist_block = f"{r1_summary}\n相关历史公告：\n{r5_context}".strip()

    user_prompt = USER_PROMPT_TEMPLATE_T09.format(
        pub_date=str(pub_date),
        title=str(title),
        history_mode=str(history_mode),
        history_block=hist_block,
        body_excerpt=ex["excerpt"],
    )
    return {
        "system_prompt": SYSTEM_PROMPT_T09_RISK_20VAR,
        "user_prompt": user_prompt,
        "coverage_mode": ex["coverage_mode"],
        "char_coverage_ratio": ex["char_coverage_ratio"],
    }


def parse_and_validate_20var_output(
    raw_output: str,
    clean_text: str = "",
    raw_text: str = "",
    clean_to_raw: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Parse raw LLM response, validate 20-var Schema, check internal consistency & reversible evidence offsets."""
    txt = str(raw_output or "").strip()
    # Strip optional thinking tags or markdown fences if any leaked
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()

    parsed = None
    json_valid = False
    try:
        parsed = json.loads(txt)
        if isinstance(parsed, dict):
            json_valid = True
    except Exception:
        # Try extracting outermost {...}
        m = re.search(r"\{[\s\S]*\}", txt)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict):
                    json_valid = True
            except Exception:
                parsed = None

    if not json_valid or not isinstance(parsed, dict):
        return {
            "json_valid": False,
            "schema_valid": False,
            "field_completeness": 0.0,
            "citation_exists_rate": 0.0,
            "exact_clean_offset_rate": 0.0,
            "normalized_offset_rate": 0.0,
            "contradiction_flags": ["JSON_PARSE_FAIL"],
            "has_contradiction": True,
            "parsed": None,
        }

    # Check presence & enum validity
    present = sum(1 for f in REQUIRED_20_FIELDS if f in parsed and parsed[f] is not None)
    completeness = present / len(REQUIRED_20_FIELDS)
    enum_errors: List[str] = []
    for k, allowed in SCHEMA_20_ENUMS.items():
        val = parsed.get(k)
        if val not in allowed:
            enum_errors.append(f"{k}={val}")
    if not isinstance(parsed.get("is_boilerplate"), bool):
        enum_errors.append("is_boilerplate_not_bool")
    if not isinstance(parsed.get("involved_amount"), dict):
        enum_errors.append("involved_amount_not_dict")
    if not isinstance(parsed.get("evidence_quotes"), list):
        enum_errors.append("evidence_quotes_not_list")

    schema_valid = (completeness == 1.0) and (len(enum_errors) == 0)

    # Internal contradiction checks (TS-T09-F2 Contradiction Rate)
    contradictions: List[str] = []
    is_bp = parsed.get("is_boilerplate")
    sev = parsed.get("severity_level")
    stage = parsed.get("disclosure_stage")
    esc = parsed.get("escalation_or_mitigation")
    amt = parsed.get("involved_amount") if isinstance(parsed.get("involved_amount"), dict) else {}

    if is_bp is True and sev in ("critical", "high"):
        contradictions.append("BOILERPLATE_WITH_HIGH_SEVERITY")
    if stage == "ROUTINE_NOTICE" and sev in ("critical", "high"):
        contradictions.append("ROUTINE_WITH_HIGH_SEVERITY")
    if stage == "ESCALATION" and esc in ("mitigation", "resolution_favorable"):
        contradictions.append("ESCALATION_STAGE_MITIGATION_DIR")
    if stage == "MITIGATION" and esc in ("escalation", "resolution_adverse"):
        contradictions.append("MITIGATION_STAGE_ESCALATION_DIR")
    if stage == "FIRST_DISCLOSURE" and esc in ("unchanged_followup", "mitigation", "resolution_favorable"):
        contradictions.append("FIRST_DISCLOSURE_NON_NEW_DIR")
    if amt.get("stated") is True and (amt.get("value_num") is None or parsed.get("currency") == "NOT_APPLICABLE"):
        contradictions.append("STATED_AMOUNT_MISSING_VALUE_OR_CURRENCY")
    if amt.get("stated") is False and amt.get("value_num") not in (None, 0):
        contradictions.append("UNSTATED_AMOUNT_HAS_VALUE")

    # Reversible evidence verification (Exact clean offset + Normalized whitespace offset)
    quotes = parsed.get("evidence_quotes") if isinstance(parsed.get("evidence_quotes"), list) else []
    q_clean = [str(q).strip() for q in quotes if isinstance(q, str) and len(str(q).strip()) >= 6]
    quote_checks = []
    if q_clean and clean_text:
        c2r = clean_to_raw if clean_to_raw is not None else list(range(len(clean_text)))
        for q in q_clean[:5]:
            chk = verify_quote_with_reversible_offsets(q, clean_text, raw_text or clean_text, c2r)
            quote_checks.append(chk)
        n_q = len(quote_checks)
        exact_clean_rate = sum(1 for c in quote_checks if c["match_type"] in ("EXACT_CLEAN", "EXACT_RAW")) / n_q
        norm_rate = sum(1 for c in quote_checks if c["matched"]) / n_q
    else:
        exact_clean_rate = 0.0
        norm_rate = 0.0

    return {
        "json_valid": True,
        "schema_valid": schema_valid,
        "field_completeness": round(completeness, 4),
        "enum_errors": enum_errors[:6],
        "citation_exists_rate": round(norm_rate, 4),
        "exact_clean_offset_rate": round(exact_clean_rate, 4),
        "normalized_offset_rate": round(norm_rate, 4),
        "quote_checks": quote_checks,
        "contradiction_flags": contradictions,
        "has_contradiction": len(contradictions) > 0,
        "parsed": parsed,
    }


def compute_deterministic_materiality_ratios(
    parsed_llm: Optional[Dict[str, Any]],
    pit_float_mv_rmb: float = np.nan,
    pit_equity_rmb: float = np.nan,
    pit_net_profit_rmb: float = np.nan,
    pit_total_assets_rmb: float = np.nan,
    rule_max_amount_rmb: float = np.nan,
) -> Dict[str, Any]:
    """Deterministic financial arithmetic operators (TS-T09-E2): separates LLM fact parsing from exact ratios.

    Explicitly accounts for:
      - Exact Chinese unit conversion (`yuan`, `wan_yuan`, `yi_yuan`) & multi-currency FX (`CNY`, `USD`, `HKD`, `EUR`)
      - Plaintiff vs Defendant role (plaintiff claim is NOT a direct liability!)
      - Listed company vs Controlling Shareholder exposure (shareholder pledge/freeze is indirect!)
      - Contingent litigation claim vs Confirmed loss/default/penalty/frozen assets
    """
    p = parsed_llm if isinstance(parsed_llm, dict) else {}
    amt = p.get("involved_amount") if isinstance(p.get("involved_amount"), dict) else {}
    stated = bool(amt.get("stated") is True)
    val_raw = amt.get("value_num")
    unit = str(amt.get("unit") or "").strip().lower()
    curr = str(p.get("currency") or "CNY").strip().upper()
    amt_type = str(p.get("amount_type") or "UNKNOWN")
    subj_rel = str(p.get("subject_relationship") or "UNKNOWN")
    subj_txt = str(p.get("risk_subject") or "")

    amount_cny = np.nan
    unit_valid = False
    if stated and val_raw is not None:
        try:
            v = float(val_raw)
            if np.isfinite(v) and v > 0:
                u_mult = UNIT_TO_YUAN.get(unit)
                if u_mult is None:
                    # Infer unit from raw_text if LLM missed unit field
                    rt = str(amt.get("raw_text") or "")
                    if "亿" in rt:
                        u_mult = 1e8
                    elif "万" in rt:
                        u_mult = 1e4
                    elif "元" in rt:
                        u_mult = 1.0
                fx = FX_TO_CNY.get(curr, 1.0)
                if u_mult is not None:
                    amount_cny = v * u_mult * fx
                    unit_valid = True
        except Exception:
            pass

    # Fallback to deterministic regex amount if LLM failed to parse numeric amount cleanly
    eff_amount_cny = amount_cny if np.isfinite(amount_cny) else (float(rule_max_amount_rmb) if np.isfinite(rule_max_amount_rmb) else np.nan)

    # Role & Economic Liability Weight (distinguish plaintiff vs defendant & shareholder vs listed co!)
    is_plaintiff_only = ("原告" in subj_txt or "申请人" in subj_txt) and ("被告" not in subj_txt and "被申请人" not in subj_txt)
    if is_plaintiff_only and amt_type == "litigation_claim":
        role_weight = 0.25  # credit recovery / counterparty risk, not direct outgoing liability
    elif subj_rel in ("controlling_shareholder", "actual_controller", "director_officer"):
        role_weight = 0.35  # indirect governance/pledge/control risk, not direct balance-sheet loss
    elif amt_type in ("confirmed_loss_or_penalty", "impairment_provision", "debt_default_overdue"):
        role_weight = 1.00  # direct balance-sheet / liquidity shock
    elif amt_type in ("frozen_assets_or_account", "guarantee_exposure"):
        role_weight = 0.75
    elif amt_type == "litigation_claim":
        role_weight = 0.50  # contingent claim, NOT confirmed loss
    else:
        role_weight = 0.50

    adj_exposure_cny = eff_amount_cny * role_weight if np.isfinite(eff_amount_cny) else np.nan

    def _safe_ratio(num: float, den: float, cap: float = 5.0) -> float:
        if not (np.isfinite(num) and np.isfinite(den) and abs(den) > 1e5):
            return float("nan")
        return round(float(np.clip(num / abs(den), 0.0, cap)), 6)

    return {
        "llm_amount_cny": float(amount_cny) if np.isfinite(amount_cny) else np.nan,
        "eff_amount_cny": float(eff_amount_cny) if np.isfinite(eff_amount_cny) else np.nan,
        "amount_unit_valid": bool(unit_valid),
        "is_non_cny": bool(curr not in ("CNY", "RMB", "NOT_APPLICABLE", "UNKNOWN")),
        "is_plaintiff_only": bool(is_plaintiff_only),
        "liability_role_weight": round(role_weight, 3),
        "adj_exposure_cny": float(adj_exposure_cny) if np.isfinite(adj_exposure_cny) else np.nan,
        "amount_to_pit_float_mv": _safe_ratio(eff_amount_cny, pit_float_mv_rmb),
        "amount_to_pit_equity": _safe_ratio(eff_amount_cny, pit_equity_rmb),
        "amount_to_pit_abs_np": _safe_ratio(eff_amount_cny, pit_net_profit_rmb, cap=20.0),
        "amount_to_pit_total_assets": _safe_ratio(eff_amount_cny, pit_total_assets_rmb),
        "adj_exposure_to_pit_equity": _safe_ratio(adj_exposure_cny, pit_equity_rmb),
        "adj_exposure_to_pit_mv": _safe_ratio(adj_exposure_cny, pit_float_mv_rmb),
    }


def reconcile_rule_and_llm_hybrid(
    parsed_llm: Optional[Dict[str, Any]],
    rule_stage: str,
    rule_direction: str,
    prior_same_cat_365d: int,
    has_case_id_match: bool,
    is_routine_title: bool,
) -> Dict[str, Any]:
    """Hybrid Rule+LLM reconciler (TS-T09-E3): anchors hard historical facts while keeping LLM semantic judgment."""
    p = dict(parsed_llm) if isinstance(parsed_llm, dict) else {}
    llm_stage = str(p.get("disclosure_stage", "UNKNOWN"))
    llm_dir = str(p.get("escalation_or_mitigation", "UNKNOWN"))
    llm_bp = p.get("is_boilerplate")

    # Deterministic guard 1: If confirmed prior same-case filing or >=1 prior same-category notice exists,
    # an announcement CANNOT be FIRST_DISCLOSURE (fixes residual hallucinated first-disclosures!)
    hybrid_stage = llm_stage
    override_reason = "LLM_KEPT"
    if llm_stage == "FIRST_DISCLOSURE" and (has_case_id_match or prior_same_cat_365d >= 1):
        if llm_dir == "escalation":
            hybrid_stage = "ESCALATION"
        elif llm_dir == "mitigation":
            hybrid_stage = "MITIGATION"
        elif llm_dir in ("resolution_adverse", "resolution_favorable"):
            hybrid_stage = "RESOLUTION"
        else:
            hybrid_stage = "FOLLOW_UP"
        override_reason = "PRIOR_HISTORY_BLOCKS_FIRST_DISCLOSURE"
    elif llm_stage in ("UNKNOWN", "", "None") and rule_stage != "UNKNOWN":
        hybrid_stage = rule_stage
        override_reason = "FALLBACK_TO_RULE_STAGE"
    elif is_routine_title and llm_bp is True and llm_stage not in ("ROUTINE_NOTICE",):
        hybrid_stage = "ROUTINE_NOTICE"
        override_reason = "CONFIRMED_ROUTINE_BOILERPLATE"

    return {
        "hybrid_disclosure_stage": hybrid_stage,
        "hybrid_override_reason": override_reason,
        "llm_original_stage": llm_stage,
        "rule_stage": rule_stage,
    }
