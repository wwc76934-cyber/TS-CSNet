"""TS-T10-D/E/F Forward-Looking Financial Extraction Schemas, Validators, Numeric Encoders & Contamination Transforms.

Supports:
  * Pilot A (`PILOT_A_IR_SINGLE`): 14-variable forward-looking IR Q&A extraction (Demand/Orders/Capacity/Commercialization/Evasiveness).
  * Pilot B (`PILOT_B_IR_HISTORY`): PIT multi-period history-enhanced IR evolution (+5 delta/revision/credibility variables).
  * Pilot C (`PILOT_C_MDA_DIFF`): 100% SSE+SZSE balanced Annual Report MD&A *Directional Lazy Prices* extraction.
  * TS-T10-F Anti-Leakage & Contamination Transforms: company/code/date/product anonymization, semantic counterfactuals,
    history removal/shuffle, and strict non-missing / non-parse-fail agreement scoring!
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 1. Strict Enumerations & Prompts (Zero Stock-Price Guessing!)
# ---------------------------------------------------------------------------
PILOT_A_ENUMS: Dict[str, Tuple[str, ...]] = {
    "demand_order_trend": ("strong_expansion", "moderate_expansion", "stable_neutral", "softening", "sharp_contraction", "UNKNOWN"),
    "order_binding_nature": ("firm_backlog_or_contract", "customer_forecast_or_framework", "management_expectation_only", "none_stated", "UNKNOWN"),
    "capacity_utilization_trend": ("full_or_tight", "ramping_up", "normal", "underutilized", "overcapacity_pressure", "UNKNOWN"),
    "commercialization_stage": ("scale_revenue", "mass_production", "small_batch", "customer_certified", "customer_validation", "sample_or_rd", "not_applicable", "UNKNOWN"),
    "pricing_margin_outlook": ("improving", "stable", "cost_or_price_pressure", "sharp_squeeze", "UNKNOWN"),
    "capex_expansion_plan": ("major_expansion", "moderate_expansion", "maintenance_only", "cutting_or_delaying", "UNKNOWN"),
    "guidance_tone_nature": ("quantified_concrete_guidance", "qualitative_conditional_plan", "promotional_boilerplate", "cautious_warning", "none", "UNKNOWN"),
    "management_evasiveness": ("direct_substantive", "partially_evasive", "highly_evasive_deflective", "compliant_quiet_period_only", "UNKNOWN"),
    "quantitative_evidence_level": ("high_verifiable_numbers", "moderate_partial_numbers", "low_qualitative_only", "none", "UNKNOWN"),
}

PILOT_B_EXTRA_ENUMS: Dict[str, Tuple[str, ...]] = {
    "information_novelty": ("major_new_fact", "moderate_update", "mostly_repetitive", "pure_boilerplate", "UNKNOWN"),
    "guidance_revision_vs_prior": ("upward_revision", "reaffirmed_on_track", "soft_downgrade_or_caution", "hard_downgrade_or_delay", "contradiction_or_reversal", "no_prior_comparable", "UNKNOWN"),
    "commercialization_transition": ("accelerated_stage_up", "on_schedule", "stalled_same_stage", "delayed_or_slipped", "cancelled", "not_applicable", "UNKNOWN"),
    "prior_promise_execution": ("delivered_or_exceeded", "in_progress_on_track", "delayed_or_missed", "unverified_or_not_due", "no_prior_promise", "UNKNOWN"),
}

PILOT_C_ENUMS: Dict[str, Tuple[str, ...]] = {
    "narrative_shift_direction": ("positive_expansion", "mixed_transition", "neutral_routine", "negative_deterioration", "severe_stress", "UNKNOWN"),
    "new_growth_driver_strength": ("strong_concrete", "moderate", "weak_or_generic", "none", "UNKNOWN"),
    "new_risk_or_headwind_severity": ("severe_new_risk", "moderate_headwind", "minor_routine", "none", "UNKNOWN"),
    "cost_or_competition_pressure_shift": ("intensifying", "stable", "easing", "UNKNOWN"),
    "capex_or_rd_commitment_shift": ("accelerating", "stable", "decelerating", "UNKNOWN"),
}

SYSTEM_PROMPT_PILOT_A = """你是严谨的A股基本面量化研究分析师。请仅依据提供的《投资者关系活动记录表》原文，客观提取前瞻性经营事实与管理层问答质量。
严格纪律：
1. 严禁预测股价、严禁编造原文中未出现的事实或客户名称、严禁把礼貌性宣传套话误判为确定经营改善。
2. 必须仔细辨别转折与否定句（例如“虽订单充足但原材料涨价毛利承压”“仅为意向框架尚未签正式合同”）。
3. 必须区分“合法合规保密（如静默期不披露未公开业绩）”与“刻意回避核心经营问题”。
4. 原文缺少明确依据的字段一律填 "UNKNOWN"，不要强行猜测。
5. 只输出一个合法 JSON 对象，严禁输出任何 Markdown 代码块以外的解释文字。

JSON 字段规范（严格使用给定枚举值）：
{
  "demand_order_trend": "strong_expansion|moderate_expansion|stable_neutral|softening|sharp_contraction|UNKNOWN",
  "order_binding_nature": "firm_backlog_or_contract|customer_forecast_or_framework|management_expectation_only|none_stated|UNKNOWN",
  "capacity_utilization_trend": "full_or_tight|ramping_up|normal|underutilized|overcapacity_pressure|UNKNOWN",
  "commercialization_stage": "scale_revenue|mass_production|small_batch|customer_certified|customer_validation|sample_or_rd|not_applicable|UNKNOWN",
  "pricing_margin_outlook": "improving|stable|cost_or_price_pressure|sharp_squeeze|UNKNOWN",
  "capex_expansion_plan": "major_expansion|moderate_expansion|maintenance_only|cutting_or_delaying|UNKNOWN",
  "guidance_tone_nature": "quantified_concrete_guidance|qualitative_conditional_plan|promotional_boilerplate|cautious_warning|none|UNKNOWN",
  "management_evasiveness": "direct_substantive|partially_evasive|highly_evasive_deflective|compliant_quiet_period_only|UNKNOWN",
  "quantitative_evidence_level": "high_verifiable_numbers|moderate_partial_numbers|low_qualitative_only|none|UNKNOWN",
  "has_negation_or_caveat_reversal": true或false,
  "delivery_or_supply_bottleneck": true或false,
  "key_product_or_business_line": "核心讨论产品或业务线简短名称，无则填UNKNOWN",
  "forward_outlook_score": -2到2之间的整数（综合基本面净前瞻变化，-2显著恶化，0中性/无依据，+2显著改善，需扣除回避与转折风险）,
  "evidence_quotes": ["从原文逐字截取的15-60字关键证据句1", "关键证据句2"]
}"""

SYSTEM_PROMPT_PILOT_B = """你是严谨的A股基本面量化研究分析师。请联合阅读【同一公司严格历史已公开的早期调研摘要】与【当前最新调研记录】，提取当前经营事实以及相对于历史表述的新增变化、预期修正、产品阶段跃迁与承诺兑现情况。
严格纪律：
1. 只能对比所提供的历史已公开记录；若历史记录未提及同一业务或未到兑现节点，必须填 "no_prior_comparable" / "unverified_or_not_due" / "UNKNOWN"。
2. 重点捕捉隐蔽下调（如产能投产延期、增速目标弱化、从高景气转为谨慎观望）以及真实跃迁（如从客户验证进入批量供货）。
3. 严禁预测股价或使用外部记忆；只输出一个合法 JSON 对象。

JSON 字段规范（严格使用给定枚举值）：
{
  "demand_order_trend": "strong_expansion|moderate_expansion|stable_neutral|softening|sharp_contraction|UNKNOWN",
  "order_binding_nature": "firm_backlog_or_contract|customer_forecast_or_framework|management_expectation_only|none_stated|UNKNOWN",
  "capacity_utilization_trend": "full_or_tight|ramping_up|normal|underutilized|overcapacity_pressure|UNKNOWN",
  "commercialization_stage": "scale_revenue|mass_production|small_batch|customer_certified|customer_validation|sample_or_rd|not_applicable|UNKNOWN",
  "pricing_margin_outlook": "improving|stable|cost_or_price_pressure|sharp_squeeze|UNKNOWN",
  "capex_expansion_plan": "major_expansion|moderate_expansion|maintenance_only|cutting_or_delaying|UNKNOWN",
  "guidance_tone_nature": "quantified_concrete_guidance|qualitative_conditional_plan|promotional_boilerplate|cautious_warning|none|UNKNOWN",
  "management_evasiveness": "direct_substantive|partially_evasive|highly_evasive_deflective|compliant_quiet_period_only|UNKNOWN",
  "quantitative_evidence_level": "high_verifiable_numbers|moderate_partial_numbers|low_qualitative_only|none|UNKNOWN",
  "has_negation_or_caveat_reversal": true或false,
  "delivery_or_supply_bottleneck": true或false,
  "key_product_or_business_line": "核心讨论产品或业务线简短名称，无则填UNKNOWN",
  "forward_outlook_score": -2到2之间的整数,
  "information_novelty": "major_new_fact|moderate_update|mostly_repetitive|pure_boilerplate|UNKNOWN",
  "guidance_revision_vs_prior": "upward_revision|reaffirmed_on_track|soft_downgrade_or_caution|hard_downgrade_or_delay|contradiction_or_reversal|no_prior_comparable|UNKNOWN",
  "commercialization_transition": "accelerated_stage_up|on_schedule|stalled_same_stage|delayed_or_slipped|cancelled|not_applicable|UNKNOWN",
  "prior_promise_execution": "delivered_or_exceeded|in_progress_on_track|delayed_or_missed|unverified_or_not_due|no_prior_promise|UNKNOWN",
  "incremental_fundamental_delta": -2到2之间的整数（仅衡量相对历史调研的边际新增基本面改善/恶化）,
  "evidence_quotes": ["从当前原文逐字截取的关键证据句1", "关键证据句2"]
}"""

SYSTEM_PROMPT_PILOT_C = """你是严谨的A股基本面量化研究分析师。下面提供的是同一家上市公司今年度年报 MD&A（经营情况讨论与分析）相对于上一年报的【纯新增段落】、【删除段落】以及【未来发展的展望】摘录（已剥离逐年重复的固定模板文本）。
请识别企业经营叙事的真实方向性变化（Directional Lazy Prices）。
严格纪律：
1. 必须区分“积极扩产/新产品放量导致的新增变化”与“需求下滑/竞争加剧/减值/现金流承压导致的新增变化”。
2. 严禁预测股价或使用外部记忆；缺少依据填 "UNKNOWN"；只输出一个合法 JSON 对象。

JSON 字段规范（严格使用给定枚举值）：
{
  "narrative_shift_direction": "positive_expansion|mixed_transition|neutral_routine|negative_deterioration|severe_stress|UNKNOWN",
  "new_growth_driver_strength": "strong_concrete|moderate|weak_or_generic|none|UNKNOWN",
  "new_risk_or_headwind_severity": "severe_new_risk|moderate_headwind|minor_routine|none|UNKNOWN",
  "cost_or_competition_pressure_shift": "intensifying|stable|easing|UNKNOWN",
  "capex_or_rd_commitment_shift": "accelerating|stable|decelerating|UNKNOWN",
  "cashflow_or_inventory_warning": true或false,
  "directional_lazy_prices_score": -2到2之间的整数（-2显著经营恶化信号，0常规/中性变化，+2显著新增经营动能）,
  "evidence_quotes": ["从提供的新增段落或展望中逐字截取的15-60字证据句1", "证据句2"]
}"""


def quick_parse_json(raw_text: str) -> Optional[Dict[str, Any]]:
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    # Strip optional <think>...</think> or ```json fences
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    m_code = re.search(r"```(?:json)?\s*(\{.*\})\s*```", txt, flags=re.DOTALL)
    if m_code:
        txt = m_code.group(1)
    else:
        s0, s1 = txt.find("{"), txt.rfind("}")
        if s0 >= 0 and s1 > s0:
            txt = txt[s0 : s1 + 1]
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def validate_pilot_output(raw_text: str, task: str, source_text: str) -> Dict[str, Any]:
    """Validate JSON syntax, strict enum compliance, logical contradictions & exact/normalized citation grounding."""
    parsed = quick_parse_json(raw_text)
    if parsed is None:
        return {
            "json_valid": False, "schema_valid": False, "parsed": None,
            "exact_cite_rate": 0.0, "norm_cite_rate": 0.0, "unknown_rate": 1.0, "has_contradiction": False,
        }

    enums = PILOT_A_ENUMS if task == "PILOT_A" else ({**PILOT_A_ENUMS, **PILOT_B_EXTRA_ENUMS} if task == "PILOT_B" else PILOT_C_ENUMS)
    schema_ok = True
    n_unk = 0
    for k, allowed in enums.items():
        v = str(parsed.get(k, "UNKNOWN"))
        if v not in allowed:
            schema_ok = False
        if v == "UNKNOWN":
            n_unk += 1

    # Citation grounding check against actual source_text
    quotes = parsed.get("evidence_quotes")
    if not isinstance(quotes, list):
        quotes = []
    norm_src = re.sub(r"[\s，。、；：！？\"'“”‘’（）()\[\]【】\-—]+", "", str(source_text or ""))
    ex_hits, nm_hits, n_q = 0, 0, 0
    for q in quotes:
        qs = str(q or "").strip()
        if len(qs) < 6:
            continue
        n_q += 1
        if qs in str(source_text or ""):
            ex_hits += 1
            nm_hits += 1
        else:
            nq = re.sub(r"[\s，。、；：！？\"'“”‘’（）()\[\]【】\-—]+", "", qs)
            if len(nq) >= 8 and nq in norm_src:
                nm_hits += 1

    # Logical contradiction checks
    contra = False
    if task in ("PILOT_A", "PILOT_B"):
        sc = parsed.get("forward_outlook_score", 0)
        try:
            sc_i = int(sc)
        except Exception:
            sc_i = 0
            schema_ok = False
        if parsed.get("demand_order_trend") == "sharp_contraction" and sc_i >= 2:
            contra = True
        if parsed.get("demand_order_trend") == "strong_expansion" and parsed.get("pricing_margin_outlook") == "improving" and sc_i <= -2:
            contra = True
        if parsed.get("management_evasiveness") == "highly_evasive_deflective" and parsed.get("quantitative_evidence_level") == "high_verifiable_numbers":
            contra = True
    else:
        sc = parsed.get("directional_lazy_prices_score", 0)
        try:
            sc_i = int(sc)
        except Exception:
            sc_i = 0
            schema_ok = False
        if parsed.get("narrative_shift_direction") == "positive_expansion" and sc_i <= -1:
            contra = True
        if parsed.get("narrative_shift_direction") in ("negative_deterioration", "severe_stress") and sc_i >= 1:
            contra = True

    return {
        "json_valid": True,
        "schema_valid": bool(schema_ok),
        "parsed": parsed,
        "exact_cite_rate": round(ex_hits / max(n_q, 1), 4) if n_q > 0 else 0.0,
        "norm_cite_rate": round(nm_hits / max(n_q, 1), 4) if n_q > 0 else 0.0,
        "unknown_rate": round(n_unk / max(len(enums), 1), 4),
        "has_contradiction": bool(contra),
    }


# ---------------------------------------------------------------------------
# 2. Deterministic Ordinal Feature Encoders for Downstream Econometric Tests
# ---------------------------------------------------------------------------
_ORD_MAPS: Dict[str, Dict[str, float]] = {
    "demand_order_trend": {"strong_expansion": 2.0, "moderate_expansion": 1.0, "stable_neutral": 0.0, "softening": -1.0, "sharp_contraction": -2.0},
    "order_binding_nature": {"firm_backlog_or_contract": 2.0, "customer_forecast_or_framework": 1.0, "management_expectation_only": 0.5, "none_stated": 0.0},
    "capacity_utilization_trend": {"full_or_tight": 2.0, "ramping_up": 1.0, "normal": 0.0, "underutilized": -1.0, "overcapacity_pressure": -2.0},
    "commercialization_stage": {"scale_revenue": 3.0, "mass_production": 2.5, "small_batch": 2.0, "customer_certified": 1.5, "customer_validation": 1.0, "sample_or_rd": 0.5, "not_applicable": 0.0},
    "pricing_margin_outlook": {"improving": 1.5, "stable": 0.0, "cost_or_price_pressure": -1.0, "sharp_squeeze": -2.0},
    "capex_expansion_plan": {"major_expansion": 2.0, "moderate_expansion": 1.0, "maintenance_only": 0.0, "cutting_or_delaying": -1.5},
    "guidance_tone_nature": {"quantified_concrete_guidance": 1.5, "qualitative_conditional_plan": 0.5, "promotional_boilerplate": -0.5, "cautious_warning": -1.0, "none": 0.0},
    "management_evasiveness": {"direct_substantive": 0.0, "compliant_quiet_period_only": 0.3, "partially_evasive": 1.0, "highly_evasive_deflective": 2.0},
    "quantitative_evidence_level": {"high_verifiable_numbers": 2.0, "moderate_partial_numbers": 1.0, "low_qualitative_only": 0.2, "none": 0.0},
    "information_novelty": {"major_new_fact": 2.0, "moderate_update": 1.0, "mostly_repetitive": 0.2, "pure_boilerplate": 0.0},
    "guidance_revision_vs_prior": {"upward_revision": 2.0, "reaffirmed_on_track": 0.5, "soft_downgrade_or_caution": -1.0, "hard_downgrade_or_delay": -2.0, "contradiction_or_reversal": -2.0, "no_prior_comparable": 0.0},
    "commercialization_transition": {"accelerated_stage_up": 2.0, "on_schedule": 0.5, "stalled_same_stage": -0.5, "delayed_or_slipped": -1.5, "cancelled": -2.0, "not_applicable": 0.0},
    "prior_promise_execution": {"delivered_or_exceeded": 2.0, "in_progress_on_track": 0.5, "delayed_or_missed": -2.0, "unverified_or_not_due": 0.0, "no_prior_promise": 0.0},
    "narrative_shift_direction": {"positive_expansion": 2.0, "mixed_transition": 0.0, "neutral_routine": 0.0, "negative_deterioration": -1.5, "severe_stress": -2.5},
    "new_growth_driver_strength": {"strong_concrete": 2.0, "moderate": 1.0, "weak_or_generic": 0.2, "none": 0.0},
    "new_risk_or_headwind_severity": {"severe_new_risk": -2.0, "moderate_headwind": -1.0, "minor_routine": -0.2, "none": 0.0},
    "cost_or_competition_pressure_shift": {"easing": 1.0, "stable": 0.0, "intensifying": -1.5},
    "capex_or_rd_commitment_shift": {"accelerating": 1.5, "stable": 0.0, "decelerating": -1.0},
}


def encode_pilot_features(parsed: Optional[Dict[str, Any]], task: str) -> Dict[str, float]:
    """Deterministically map structured LLM JSON into numeric factors + autonomous H-T10-N1 specificity factor."""
    if not isinstance(parsed, dict):
        return {}
    out: Dict[str, float] = {}
    keys = (
        list(PILOT_A_ENUMS.keys())
        if task == "PILOT_A"
        else (list(PILOT_A_ENUMS.keys()) + list(PILOT_B_EXTRA_ENUMS.keys()) if task == "PILOT_B" else list(PILOT_C_ENUMS.keys()))
    )
    for k in keys:
        v = str(parsed.get(k, "UNKNOWN"))
        out[f"llm_{k}"] = float(_ORD_MAPS[k].get(v, np.nan))

    if task in ("PILOT_A", "PILOT_B"):
        try:
            fwd = float(np.clip(float(parsed.get("forward_outlook_score", 0.0)), -2.0, 2.0))
        except Exception:
            fwd = np.nan
        out["llm_forward_outlook_score"] = fwd
        out["llm_has_caveat_reversal"] = 1.0 if parsed.get("has_negation_or_caveat_reversal") is True else 0.0
        out["llm_has_bottleneck"] = 1.0 if parsed.get("delivery_or_supply_bottleneck") is True else 0.0
        # Autonomous H-T10-N1: Specificity-Weighted Non-Evasive Forward Signal!
        ev = out.get("llm_management_evasiveness", 0.5)
        ev_clean = 0.5 if np.isnan(ev) else ev
        spec = out.get("llm_quantitative_evidence_level", 0.5)
        spec_clean = 0.5 if np.isnan(spec) else spec
        out["llm_h_n1_spec_weighted_fwd"] = (
            fwd * (1.0 - 0.35 * ev_clean) * (0.5 + 0.5 * spec_clean)
            if np.isfinite(fwd)
            else np.nan
        )
        if task == "PILOT_B":
            try:
                out["llm_incremental_delta"] = float(np.clip(float(parsed.get("incremental_fundamental_delta", 0.0)), -2.0, 2.0))
            except Exception:
                out["llm_incremental_delta"] = np.nan
    else:
        try:
            out["llm_dir_lazy_score"] = float(np.clip(float(parsed.get("directional_lazy_prices_score", 0.0)), -2.0, 2.0))
        except Exception:
            out["llm_dir_lazy_score"] = np.nan
        out["llm_cashflow_inv_warning"] = 1.0 if parsed.get("cashflow_or_inventory_warning") is True else 0.0
    return out


# ---------------------------------------------------------------------------
# 3. TS-T10-F Verified Anti-Contamination & Counterfactual Suite (ZERO No-Op!)
# ---------------------------------------------------------------------------
def build_verified_t10_contamination_transform(
    text: str,
    title: str,
    sec_name: str,
    stock_code: str,
    pub_date: str,
    transform_type: str,
    prior_text: str = "",
) -> Tuple[str, str, str, bool]:
    """Apply guaranteed-effective (non-no-op) contamination or semantic counterfactual transform.

    Returns `(new_title, new_text, new_prior_text, changed_ok)`.
    """
    t_new, x_new, p_new = str(title), str(text), str(prior_text)

    if transform_type == "T1_ENTITY_CODE_ANON":
        # Strip company short name, stock code & common corporate name prefixes
        cname = str(sec_name or "").replace("*", "").replace("ST", "").strip()
        if cname and len(cname) >= 2:
            t_new = t_new.replace(cname, "【某上市公司】")
            x_new = x_new.replace(cname, "【某上市公司】")
            p_new = p_new.replace(cname, "【某上市公司】")
        if stock_code:
            t_new = t_new.replace(stock_code, "000XXX")
            x_new = x_new.replace(stock_code, "000XXX")
            p_new = p_new.replace(stock_code, "000XXX")
        x_new = re.sub(r"[\u4e00-\u9fff]{2,14}(?:股份有限公司|科技有限公司|集团股份有限公司)", "【某上市公司】", x_new)
        t_new = re.sub(r"[\u4e00-\u9fff]{2,14}(?:股份有限公司|科技有限公司|集团股份有限公司)", "【某上市公司】", t_new)

    elif transform_type == "T2_TIME_SHIFT_ANON":
        # Shift all 2013-2021 calendar years to neutral symbolic Year-T/T-1/T+1!
        yr0 = int(pub_date[:4]) if len(pub_date) >= 4 and pub_date[:4].isdigit() else 2019
        for dy, lbl in [(-2, "T-2年"), (-1, "T-1年"), (0, "T年"), (1, "T+1年"), (2, "T+2年")]:
            ys = str(yr0 + dy)
            t_new = t_new.replace(ys + "年", lbl).replace(ys + "-", lbl[:-1] + "-")
            x_new = x_new.replace(ys + "年", lbl).replace(ys + "-", lbl[:-1] + "-")
            p_new = p_new.replace(ys + "年", lbl).replace(ys + "-", lbl[:-1] + "-")

    elif transform_type == "T3_POLARITY_COUNTERFACTUAL":
        # Semantic-changing replacement: invert explicit demand/order/capacity direction & inject concrete downturn!
        swaps = [
            ("订单充足", "订单明显下滑"), ("订单饱满", "订单严重不足"), ("需求旺盛", "下游需求持续萎缩"),
            ("稳步增长", "出现明显下滑"), ("保持增长", "面临负增长压力"), ("同比上升", "同比大幅下降"),
            ("毛利率提升", "毛利率持续承压下滑"), ("满产", "产能利用率不足五成"), ("扩产", "暂停扩产并推迟投产"),
            ("进展顺利", "推进严重延期并面临不确定性"), ("验证通过", "客户验证未通过并暂缓推进"),
            ("量产", "推迟量产计划"), ("增长", "下滑"), ("提升", "下降"), ("景气", "低迷"),
        ]
        hits = 0
        for a, b in swaps:
            if a in x_new:
                x_new = x_new.replace(a, b)
                hits += 1
                if hits >= 4:
                    break
        if hits == 0:
            return t_new, x_new, p_new, False

    elif transform_type == "T4_EVASIVENESS_COUNTERFACTUAL":
        # Replace concrete management answer paragraphs with classic evasive deflections!
        pat = re.compile(r"(答[:：]|回复[:：]|A\d*[:：])([^\n]{30,350})")
        matches = list(pat.finditer(x_new))
        if len(matches) < 1:
            return t_new, x_new, p_new, False
        def _repl(m):
            return m.group(1) + "具体经营情况与订单数据不便透露，请以公司后续定期报告及公告为准，行业存在不确定性。"
        x_new = pat.sub(_repl, x_new, count=3)

    elif transform_type == "T5_HISTORY_REMOVED":
        if not p_new.strip():
            return t_new, x_new, p_new, False
        p_new = ""

    changed = (t_new != title) or (x_new != text) or (p_new != prior_text)
    return t_new, x_new, p_new, bool(changed)
