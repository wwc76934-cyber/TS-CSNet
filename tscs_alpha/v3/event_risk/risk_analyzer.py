"""Deterministic deep risk disclosure classification, PDF parsing & severity scoring (TS-T08-H).

Strictly causal, zero lookahead, separates:
  - Routine procedural notices (abnormal trading fluctuation boilerplate) vs material governance/credit/legal risks
  - Novelty (FIRST_DISCLOSURE vs REPEAT_PROGRESS vs ESCALATION) using only prior disclosures
  - Monetary materiality extracted from full PDF text (RMB normalized) relative to causal market cap
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


RISK_CATEGORIES: Dict[str, Dict[str, Any]] = {
    "DELISTING_ST_WARNING": {
        "base_weight": 5.0,
        "material": True,
        "severity_rank": 5,
        "patterns": [
            r"退市风险警示", r"终止上市", r"暂停上市", r"实施(?:其他)?风险警示",
            r"被实施\*?ST", r"股票可能被(?:暂停|终止)上市", r"恢复上市.*风险",
        ],
    },
    "REGULATORY_INVESTIGATION": {
        "base_weight": 4.8,
        "material": True,
        "severity_rank": 5,
        "patterns": [
            r"立案调查", r"立案告知书", r"中国证监会.*立案", r"涉嫌违法违规",
            r"涉嫌信息披露违法", r"调查通知书", r"被留置", r"采取强制措施", r"刑事拘留",
        ],
    },
    "DEBT_DEFAULT_GUARANTEE": {
        "base_weight": 4.5,
        "material": True,
        "severity_rank": 4,
        "patterns": [
            r"债务逾期", r"未能清偿到期债务", r"债券违约", r"实质性违约", r"违规担保",
            r"资金占用", r"非经营性资金占用", r"破产重整", r"被申请破产", r"银行账户被冻结",
            r"主要银行账户.*冻结", r"流动资金紧张",
        ],
    },
    "REGULATORY_PENALTY_INQUIRY": {
        "base_weight": 3.2,
        "material": True,
        "severity_rank": 3,
        "patterns": [
            r"行政处罚", r"处罚事先告知", r"市场禁入", r"公开谴责", r"通报批评",
            r"监管函", r"警示函", r"责令改正", r"关注函", r"问询函", r"监管工作函",
        ],
    },
    "CONTROLLER_PLEDGE_RISK": {
        "base_weight": 3.5,
        "material": True,
        "severity_rank": 3,
        "patterns": [
            r"强制平仓", r"违约处置", r"被动减持", r"司法冻结", r"轮候冻结",
            r"司法拍卖", r"股份被冻结", r"控股股东.*冻结", r"实际控制人.*失联",
        ],
    },
    "MAJOR_LITIGATION_ARBITRATION": {
        "base_weight": 3.0,
        "material": True,
        "severity_rank": 3,
        "patterns": [
            r"重大诉讼", r"重大仲裁", r"累计诉讼", r"资产被查封", r"资产被冻结",
            r"强制执行", r"涉诉", r"收到起诉状", r"一审判决", r"终审判决",
        ],
    },
    "IMPAIRMENT_LOSS_SHOCK": {
        "base_weight": 3.4,
        "material": True,
        "severity_rank": 3,
        "patterns": [
            r"商誉减值", r"计提.*资产减值", r"计提.*信用减值", r"大额减值",
            r"重大亏损", r"业绩预告.*向下修正", r"业绩快报.*修正", r"预计.*大额亏损",
        ],
    },
    "ACCOUNTING_CORRECTION": {
        "base_weight": 2.6,
        "material": True,
        "severity_rank": 2,
        "patterns": [
            r"前期会计差错更正", r"会计差错更正", r"财务报表更正", r"追溯重述",
            r"非标准.*审计意见", r"无法表示意见", r"保留意见", r"否定意见",
        ],
    },
    "CLARIFICATION_NEGATIVE": {
        "base_weight": 2.0,
        "material": True,
        "severity_rank": 2,
        "patterns": [
            r"澄清公告", r"媒体报道澄清", r"传闻澄清",
        ],
    },
    "ROUTINE_ABNORMAL_TRADING": {
        "base_weight": 0.6,
        "material": False,
        "severity_rank": 1,
        "patterns": [
            r"股票(?:交易)?异常波动", r"股价异动", r"交易严重异常波动",
            r"股票交易风险提示", r"二级市场交易风险提示",
        ],
    },
}

_COMPILED_CATS: Dict[str, List[re.Pattern]] = {
    cat: [re.compile(p) for p in spec["patterns"]]
    for cat, spec in RISK_CATEGORIES.items()
}

_PROGRESS_PAT = re.compile(r"进展(?:公告|情况)?|后续进展|阶段性进展|复牌进展|风险提示性公告（第[二三四五六七八九十\d]+次）")
_BOILERPLATE_CLEAN_PAT = re.compile(
    r"不存在应披露而未披露的重大(?:信息|事项)|生产经营(?:情况)?正常|未发现近期公共传媒报道"
)
_SEVERE_BODY_PATS = [
    ("body_investigation", re.compile(r"立案调查|立案告知书|涉嫌信息披露违法违规|被留置")),
    ("body_penalty", re.compile(r"行政处罚|市场禁入|罚款[\d.,]+万")),
    ("body_freeze_default", re.compile(r"银行账户被冻结|债务逾期|未能清偿到期债务|实质性违约|违规担保|资金占用")),
    ("body_delist", re.compile(r"退市风险警示|终止上市|暂停上市|无法表示意见|否定意见")),
    ("body_impairment", re.compile(r"商誉减值|计提资产减值|计提信用减值|重大亏损")),
    ("body_litigation", re.compile(r"重大诉讼|重大仲裁|强制执行|司法拍卖|查封")),
]

# Monetary amount extraction in Chinese financial filings
_MONEY_PAT = re.compile(
    r"(?:涉案金额|涉诉金额|诉讼金额|逾期金额|逾期本金|违约金额|冻结金额|查封金额|担保金额|占用金额|减值金额|计提减值|损失金额|罚款|金额(?:合计|约为|达|为)?|本金(?:合计|约为|为)?|涉及金额)?"
    r"[^\d\n]{0,8}"
    r"(\d{1,6}(?:,\d{3})*(?:\.\d{1,4})?)\s*(亿元|万元|亿|万)\s*(?:人民币|元)?"
)


def classify_risk_announcement(title: str, source_category: str = "") -> Dict[str, Any]:
    """Deterministically classify a risk announcement from its title & source category."""
    t = str(title or "").strip()
    matched_cats: List[str] = []
    for cat, pats in _COMPILED_CATS.items():
        if any(p.search(t) for p in pats):
            matched_cats.append(cat)

    # Filter out routine minor typo corrections in bcgz unless explicitly accounting/financial
    if not matched_cats:
        if source_category == "tbclts":
            matched_cats = ["DELISTING_ST_WARNING"]
        elif source_category == "cqdq":
            matched_cats = ["CLARIFICATION_NEGATIVE"]
        elif source_category == "fxts":
            matched_cats = ["ROUTINE_ABNORMAL_TRADING"]
        else:
            return {
                "primary_category": "OTHER_NON_MATERIAL",
                "matched_categories": [],
                "is_material_risk": False,
                "is_routine_trading": False,
                "is_progress_notice": bool(_PROGRESS_PAT.search(t)),
                "title_base_weight": 0.0,
                "severity_rank": 0,
            }

    # Pick highest severity_rank material category if any
    mat_cats = [c for c in matched_cats if RISK_CATEGORIES[c]["material"]]
    if mat_cats:
        primary = max(mat_cats, key=lambda c: (RISK_CATEGORIES[c]["severity_rank"], RISK_CATEGORIES[c]["base_weight"]))
    else:
        primary = matched_cats[0]

    spec = RISK_CATEGORIES[primary]
    return {
        "primary_category": primary,
        "matched_categories": matched_cats,
        "is_material_risk": bool(spec["material"]),
        "is_routine_trading": primary == "ROUTINE_ABNORMAL_TRADING",
        "is_progress_notice": bool(_PROGRESS_PAT.search(t)),
        "title_base_weight": float(spec["base_weight"]),
        "severity_rank": int(spec["severity_rank"]),
    }


def assign_risk_novelty_causal(df: pd.DataFrame, lookback_days: int = 180) -> pd.DataFrame:
    """Strictly causal novelty classification per stock using ONLY prior announcements.

    Requires columns: `security_id`, `published_at`, `document_id`, `primary_category`,
    `severity_rank`, `is_progress_notice`.
    Outputs:
      - `novelty_status`: FIRST_DISCLOSURE / ESCALATION / REPEAT_PROGRESS
      - `prior_material_count_180d`: count of prior material notices for same stock in trailing 180d
      - `prior_same_cat_count_180d`: count of prior notices in same category in trailing 180d
    """
    out = df.sort_values(["published_at", "document_id"]).copy()
    pub_ts = pd.to_datetime(out["published_at"], errors="coerce")

    novelty = []
    prior_mat_cnt = []
    prior_same_cnt = []

    # Per-stock causal history: list of (timestamp, category, severity_rank, is_material)
    history: Dict[str, List[Tuple[pd.Timestamp, str, int, bool]]] = {}

    for idx, row in enumerate(out.itertuples(index=False)):
        sid = str(row.security_id)
        ts = pub_ts.iloc[idx]
        cat = str(row.primary_category)
        sev = int(row.severity_rank)
        is_mat = bool(row.is_material_risk)
        is_prog = bool(row.is_progress_notice)

        hist = history.get(sid, [])
        if pd.notna(ts):
            cutoff = ts - pd.Timedelta(days=int(lookback_days))
            recent = [h for h in hist if h[0] >= cutoff and h[0] < ts]
        else:
            recent = []

        mat_recent = [h for h in recent if h[3]]
        same_recent = [h for h in recent if h[1] == cat]
        max_prev_sev = max((h[2] for h in mat_recent), default=0)

        if not is_mat:
            status = "ROUTINE_REPEAT" if len(same_recent) > 0 else "ROUTINE_FIRST"
        elif len(mat_recent) == 0:
            status = "REPEAT_PROGRESS" if is_prog else "FIRST_DISCLOSURE"
        elif sev > max_prev_sev:
            status = "ESCALATION"
        elif len(same_recent) == 0 and not is_prog:
            status = "FIRST_DISCLOSURE"
        else:
            status = "REPEAT_PROGRESS"

        novelty.append(status)
        prior_mat_cnt.append(len(mat_recent))
        prior_same_cnt.append(len(same_recent))

        if pd.notna(ts):
            history.setdefault(sid, []).append((ts, cat, sev, is_mat))

    out["novelty_status"] = novelty
    out["prior_material_count_180d"] = prior_mat_cnt
    out["prior_same_cat_count_180d"] = prior_same_cnt
    return out


def extract_monetary_amounts_rmb(text: str) -> Dict[str, Any]:
    """Deterministically extract RMB monetary amounts from disclosure text."""
    if not text:
        return {"n_amounts": 0, "max_amount_rmb": np.nan, "median_amount_rmb": np.nan, "amounts_sample": []}
    vals: List[float] = []
    for m in _MONEY_PAT.finditer(text):
        num_s = m.group(1).replace(",", "")
        unit = m.group(2)
        try:
            num = float(num_s)
        except Exception:
            continue
        if num <= 0:
            continue
        mult = 1e8 if unit.startswith("亿") else 1e4
        rmb = num * mult
        # Sanity bounds: between 10,000 RMB and 5 trillion RMB (filters dates/codes misparsed)
        if 1e4 <= rmb <= 5e12:
            vals.append(rmb)
    if not vals:
        return {"n_amounts": 0, "max_amount_rmb": np.nan, "median_amount_rmb": np.nan, "amounts_sample": []}
    return {
        "n_amounts": len(vals),
        "max_amount_rmb": float(max(vals)),
        "median_amount_rmb": float(np.median(vals)),
        "amounts_sample": sorted(vals, reverse=True)[:5],
    }


def extract_risk_pdf_signals(text: str, title: str = "") -> Dict[str, Any]:
    """Extract structured risk signals & materiality clues from parsed PDF full text."""
    txt = str(text or "")
    money = extract_monetary_amounts_rmb(txt)
    flags = {name: bool(pat.search(txt)) for name, pat in _SEVERE_BODY_PATS}
    n_severe_body_hits = sum(int(v) for v in flags.values())
    is_clean_boilerplate = bool(_BOILERPLATE_CLEAN_PAT.search(txt)) and (n_severe_body_hits == 0)

    # Extract concise risk evidence quote (first matching severe clause)
    evidence_quote = ""
    for _, pat in _SEVERE_BODY_PATS:
        m = pat.search(txt)
        if m:
            s = max(0, m.start() - 40)
            e = min(len(txt), m.end() + 100)
            evidence_quote = re.sub(r"\s+", " ", txt[s:e]).strip()
            break

    return {
        **flags,
        "n_severe_body_hits": n_severe_body_hits,
        "is_clean_boilerplate": is_clean_boilerplate,
        "n_amounts": money["n_amounts"],
        "max_amount_rmb": money["max_amount_rmb"],
        "evidence_quote": evidence_quote,
    }


def compute_causal_risk_severity(
    title_base_weight: float,
    novelty_status: str,
    n_severe_body_hits: int = 0,
    is_clean_boilerplate: bool = False,
    amount_to_mv_ratio: Optional[float] = None,
    has_pdf: bool = False,
) -> float:
    """Compute a strictly causal 0..10 risk severity score combining title, novelty & PDF evidence."""
    score = float(title_base_weight)

    # Novelty multiplier / bonus
    if novelty_status == "ESCALATION":
        score += 1.5
    elif novelty_status == "FIRST_DISCLOSURE":
        score += 0.8
    elif novelty_status == "REPEAT_PROGRESS":
        score -= 0.7

    # PDF evidence refinement (when parsed PDF is available)
    if has_pdf:
        if is_clean_boilerplate:
            score *= 0.35
        else:
            score += min(2.0, 0.7 * float(n_severe_body_hits))
        if amount_to_mv_ratio is not None and np.isfinite(amount_to_mv_ratio) and amount_to_mv_ratio > 0:
            if amount_to_mv_ratio >= 0.10:
                score += 1.8
            elif amount_to_mv_ratio >= 0.03:
                score += 1.0
            elif amount_to_mv_ratio >= 0.01:
                score += 0.4

    return float(np.clip(score, 0.0, 10.0))
