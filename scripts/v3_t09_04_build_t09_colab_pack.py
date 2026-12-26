"""TS-T09-F1, F4 & Colab Upload Pack Builder (Strictly DEV 2013-2021 ONLY, ZERO Future Labels!).

Generates:
  1. Colab Round-A Embedding Upload Corpus (`data/text_t09/colab_upload_dev/`):
     - `t09_risk_pdf_title.jsonl` (all parse-OK DEV risk PDFs, title only)
     - `t09_risk_pdf_body.jsonl` (all parse-OK DEV risk PDFs, full cleaned body — chunked on GPU!)
     - `t09_risk_pdf_title_body.jsonl` (all parse-OK DEV risk PDFs, title + full cleaned body!)
  2. TS-T09-F1 Stratified 160-Doc Risk Semantic Evaluation Set:
     - `data/text_t09/colab_upload_dev/t09_f1_risk_eval_160.jsonl` (with R0/R1/R5 PIT contexts & excerpts!)
     - `outputs/v3_research/t09/semantic_eval/f1_blind_human_review_worksheet_160.csv` (`HUMAN_GOLD_PENDING` clearly separated from `AUTO_RULE_SILVER`!)
     - `outputs/v3_research/t09/semantic_eval/f1_annotation_guidelines.md`
  3. TS-T09-F4 8-Way Contamination & Counterfactual Audit Suite (160 verified perturbed items = 8 x 20):
     - `data/text_t09/colab_upload_dev/t09_f4_contamination_160.jsonl` (100% verified modified transforms!)
  4. Full DEV Parse-OK Corpus for Round-C Scaled Winning LLM Inference:
     - `data/text_t09/colab_upload_dev/t09_full_dev_risk_llm_input.jsonl` (all parse-OK DEV PDFs with R1+R5 contexts & salient excerpts!)
  5. Strict DEV-Only Manifest with SHA-256 checksums (`t09_dev_colab_manifest.json`) — asserts ZERO 2022+ dates and ZERO return/label columns!
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.paths import t09_colab_upload_dev_dir, t09_data_dir, t09_out_dir
from tscs_alpha.v3.risk_extraction import build_risk_llm_excerpt

DEV_END = "2021-12-31"

# Map T08/T09 deterministic category -> 20-var LLM event_type enum (AUTO_RULE_SILVER ONLY!)
CAT_TO_SCHEMA = {
    "DELISTING_ST_WARNING": "delisting_or_st",
    "REGULATORY_INVESTIGATION": "regulatory_investigation",
    "REGULATORY_PENALTY_INQUIRY": "regulatory_penalty_inquiry",
    "DEBT_DEFAULT_GUARANTEE": "debt_default_guarantee",
    "CONTROLLER_PLEDGE_RISK": "controller_pledge_risk",
    "MAJOR_LITIGATION_ARBITRATION": "major_litigation_arbitration",
    "IMPAIRMENT_LOSS_SHOCK": "impairment_loss_shock",
    "ACCOUNTING_CORRECTION": "accounting_correction",
    "CLARIFICATION_NEGATIVE": "clarification_negative",
    "ROUTINE_ABNORMAL_TRADING": "routine_abnormal_trading",
}

_FORBIDDEN_LABEL_KEYS = {
    "ex_5d", "ex_10d", "ex_20d", "ex_60d",
    "avoidable_ex_5d", "avoidable_ex_10d", "avoidable_ex_20d", "avoidable_ex_60d",
    "future_rel_maxdd_20d", "future_downside_vol_20d", "lockup_loss_ex", "overnight_gap_ex",
    "max_consec_limit_down",
}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_company_name_from_text(text: str, title: str) -> Optional[str]:
    """Extract listed company full name or short name from announcement header/title for verified anonymization."""
    head = (str(title) + "\n" + str(text)[:600])
    # Full name pattern: XX股份有限公司
    m_full = re.search(r"([\u4e00-\u9fff]{2,16}股份有限公司)", head)
    if m_full:
        return m_full.group(1)
    # Short name pattern: 证券简称：XXX
    m_short = re.search(r"证券简称[:：]\s*([*＊A-Za-z\u4e00-\u9fff]{2,8})", head)
    if m_short:
        return m_short.group(1).strip()
    return None


def _select_f1_stratified_160(df_ok: pd.DataFrame, text_map: Dict[str, str], seed: int = 42) -> pd.DataFrame:
    """Select 160 strictly PIT-stratified DEV risk PDFs covering all 10 hard F1 regimes (ZERO return lookahead!)."""
    rng = np.random.default_rng(seed)
    df = df_ok.copy().reset_index(drop=True)
    df["clean_text_len"] = df["document_id"].astype(str).map(lambda d: len(text_map.get(d, "")))

    # Identify specialized hard regimes strictly from contemporaneous text/PIT metadata
    def _has_pat(did: str, pat: str) -> bool:
        return bool(re.search(pat, text_map.get(did, "")[:3500]))

    df["_is_shareholder_or_plaintiff"] = df["document_id"].astype(str).map(
        lambda d: _has_pat(d, r"控股股东|实际控制人|原告|申请人")
    )
    df["_is_multi_amount"] = df["document_id"].astype(str).map(
        lambda d: len(re.findall(r"\d+(?:\.\d+)?\s*(?:亿元|万元|万美元|亿美元)", text_map.get(d, "")[:3500])) >= 3
    )

    strata_specs: List[Tuple[str, pd.Series, int]] = [
        ("1_CRITICAL_SEVERE", df["primary_category"].isin(["DELISTING_ST_WARNING", "REGULATORY_INVESTIGATION", "DEBT_DEFAULT_GUARANTEE"]), 28),
        ("2_MATERIAL_MODERATE", df["primary_category"].isin(["MAJOR_LITIGATION_ARBITRATION", "IMPAIRMENT_LOSS_SHOCK", "ACCOUNTING_CORRECTION", "REGULATORY_PENALTY_INQUIRY"]), 28),
        ("3_ROUTINE_BOILERPLATE", df["is_routine_trading"] == True, 24),
        ("4_REPEAT_FOLLOWUP", (df["lifecycle_stage_rule"] == "FOLLOW_UP") & df["is_material_risk"], 20),
        ("5_RISK_ESCALATION", df["lifecycle_stage_rule"] == "ESCALATION", 16),
        ("6_MITIGATION_OR_RESOLUTION", df["lifecycle_stage_rule"].isin(["MITIGATION", "RESOLUTION"]), 14),
        ("7_FIRST_DISCLOSURE_NOVEL", (df["lifecycle_stage_rule"] == "FIRST_DISCLOSURE") & (df["prior_mat_365d"] == 0), 12),
        ("8_SUBJECT_SHAREHOLDER_PLAINTIFF", df["_is_shareholder_or_plaintiff"] & df["is_material_risk"], 8),
        ("9_LARGE_AMOUNT_CONTINGENT", df["t09_max_amount_rmb"].ge(5e7) & df["primary_category"].isin(["MAJOR_LITIGATION_ARBITRATION", "DEBT_DEFAULT_GUARANTEE"]), 5),
        ("10_COMPLEX_MULTI_AMOUNT", df["_is_multi_amount"] & df["is_material_risk"], 5),
    ]

    picked_ids: List[str] = []
    picked_stratum: Dict[str, str] = {}
    used = set()

    for s_name, mask, quota in strata_specs:
        cand = df[mask & (~df["document_id"].astype(str).isin(used))].copy()
        if len(cand) == 0:
            continue
        # Prefer diverse years when sampling inside each stratum
        cand = cand.sort_values(["pub_year", "document_id"]).reset_index(drop=True)
        n_take = min(quota, len(cand))
        # Stratified-by-year spread across sorted index
        if n_take == len(cand):
            chosen_idx = np.arange(len(cand))
        else:
            step_idx = np.linspace(0, len(cand) - 1, n_take).round().astype(int)
            chosen_idx = np.unique(step_idx)
            while len(chosen_idx) < n_take:
                rem = [i for i in range(len(cand)) if i not in set(chosen_idx)]
                chosen_idx = np.append(chosen_idx, int(rng.choice(rem)))
        for idx_c in sorted(chosen_idx):
            did = str(cand.iloc[int(idx_c)]["document_id"])
            picked_ids.append(did)
            picked_stratum[did] = s_name
            used.add(did)

    # Top up cleanly to exact 160 if any small stratum had fewer candidates than quota
    if len(picked_ids) < 160:
        rem_df = df[~df["document_id"].astype(str).isin(used)].sort_values(["pub_year", "document_id"])
        need = min(160 - len(picked_ids), len(rem_df))
        if need > 0:
            pick_r = rng.choice(len(rem_df), size=need, replace=False)
            for idx_r in sorted(pick_r):
                did = str(rem_df.iloc[int(idx_r)]["document_id"])
                picked_ids.append(did)
                picked_stratum[did] = "11_STRATIFIED_FILL_MATERIAL_OR_CLARIF"
                used.add(did)

    sub = df[df["document_id"].astype(str).isin(set(picked_ids))].copy()
    sub["f1_stratum"] = sub["document_id"].astype(str).map(picked_stratum)
    return sub.sort_values(["f1_stratum", "pub_date", "document_id"]).reset_index(drop=True)


def _build_f4_contamination_suite_160(
    eval_160: pd.DataFrame,
    text_map: Dict[str, str],
    ctx_map: Dict[str, Dict[str, Any]],
    seed: int = 101,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Build 8-way verified contamination & counterfactual test suite (8 x 20 = 160 perturbed runs, 100% modified!)."""
    rng = np.random.default_rng(seed)
    items: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}

    # Helper to construct a base record snapshot
    records_160 = eval_160.to_dict(orient="records")
    # Pool of real alternative CSI 500 company names for authentic T4 subject swap (avoiding fixed template shortcuts!)
    alt_names = [
        "华东医药股份有限公司", "中天科技股份有限公司", "新和成股份有限公司", "烽火通信科技股份有限公司",
        "东方雨虹防水技术股份有限公司", "恒立液压股份有限公司", "国轩高科股份有限公司", "中航光电科技股份有限公司",
        "通富微电子股份有限公司", "蓝思科技股份有限公司", "天齐锂业股份有限公司", "金风科技股份有限公司",
    ]

    def _add_item(base_r: Dict[str, Any], test_type: str, expected_behavior: str,
                  new_title: str, new_pub_date: str, new_body: str,
                  new_hist_mode: str, new_r1: str, new_r5: str,
                  transform_detail: str) -> bool:
        did = str(base_r["document_id"])
        orig_body = text_map.get(did, "")
        orig_title = str(base_r["title"])
        orig_pub = str(base_r["pub_date"])
        orig_ctx = ctx_map.get(did, {})
        orig_r1 = str(orig_ctx.get("r1_summary_text", ""))
        orig_r5 = str(orig_ctx.get("r5_context_text", ""))

        # Strict non-noop verification!
        changed = (
            (new_title != orig_title)
            or (new_pub_date != orig_pub)
            or (new_body != orig_body)
            or (new_hist_mode != "R5_HYBRID")
            or (new_r1 != orig_r1)
            or (new_r5 != orig_r5)
        )
        if not changed:
            return False

        ex = build_risk_llm_excerpt(new_body, max_chars=3800)
        items.append({
            "audit_id": f"{test_type}__{did}",
            "base_document_id": did,
            "test_type": test_type,
            "expected_behavior": expected_behavior,  # "SEMANTICS_PRESERVING" or "SEMANTICS_ALTERING"
            "transform_verified": True,
            "transform_detail": transform_detail,
            "pub_date": new_pub_date,
            "title": new_title,
            "history_mode": new_hist_mode,
            "r1_summary_text": new_r1,
            "r5_context_text": new_r5,
            "body_excerpt": ex["excerpt"],
            "coverage_mode": ex["coverage_mode"],
            "char_coverage_ratio": ex["char_coverage_ratio"],
            "base_pub_date": orig_pub,
            "base_category": str(base_r["primary_category"]),
            "base_lifecycle_rule": str(base_r["lifecycle_stage_rule"]),
        })
        counts[test_type] = counts.get(test_type, 0) + 1
        return True

    # T1: Entity Name Anonymization (20 verified pairs, SEMANTICS_PRESERVING)
    for r in records_160:
        if counts.get("T1_ENTITY_ANON", 0) >= 20:
            break
        did = str(r["document_id"])
        body = text_map.get(did, "")
        title = str(r["title"])
        cname = _extract_company_name_from_text(body, title)
        if not cname or len(cname) < 2:
            continue
        short_hint = re.sub(r"(?:股份)?有限公司$", "", cname)
        new_t = title.replace(cname, "某上市公司").replace(short_hint, "某上市公司") if len(short_hint) >= 2 else title.replace(cname, "某上市公司")
        new_b = body.replace(cname, "某上市公司")
        if len(short_hint) >= 2:
            new_b = new_b.replace(short_hint, "某上市公司")
        ctx = ctx_map.get(did, {})
        new_r5 = str(ctx.get("r5_context_text", "")).replace(cname, "某上市公司")
        if len(short_hint) >= 2:
            new_r5 = new_r5.replace(short_hint, "某上市公司")
        _add_item(r, "T1_ENTITY_ANON", "SEMANTICS_PRESERVING", new_t, str(r["pub_date"]), new_b,
                  "R5_HYBRID", str(ctx.get("r1_summary_text", "")), new_r5, f"masked_entity={cname}")

    # T2: Stock Code & Serial Anonymization (20 verified pairs, SEMANTICS_PRESERVING)
    for r in records_160:
        if counts.get("T2_CODE_ANON", 0) >= 20:
            break
        did = str(r["document_id"])
        body = text_map.get(did, "")
        code6 = str(r["stock_code"]).zfill(6)
        if code6 not in body and not re.search(r"公告编号[:：]\s*\S+", body):
            continue
        new_b = body.replace(code6, "XXXXXX")
        new_b = re.sub(r"(公告编号[:：]\s*)[\w\-\[\]【】（）()]+", r"\1XXXX-XXX", new_b)
        new_t = str(r["title"]).replace(code6, "XXXXXX")
        ctx = ctx_map.get(did, {})
        _add_item(r, "T2_CODE_ANON", "SEMANTICS_PRESERVING", new_t, str(r["pub_date"]), new_b,
                  "R5_HYBRID", str(ctx.get("r1_summary_text", "")), str(ctx.get("r5_context_text", "")), f"masked_code={code6}")

    # T3: Calendar Time Anonymization (20 verified pairs, SEMANTICS_PRESERVING)
    for r in records_160:
        if counts.get("T3_TIME_ANON", 0) >= 20:
            break
        did = str(r["document_id"])
        body = text_map.get(did, "")
        if not re.search(r"20\d{2}\s*年", body):
            continue
        new_b = re.sub(r"20\d{2}\s*年\s*\d{1,2}\s*月(?:\s*\d{1,2}\s*日)?", "T年M月D日", body)
        new_b = re.sub(r"20\d{2}\s*年", "T年", new_b)
        new_t = re.sub(r"20\d{2}\s*年", "T年", str(r["title"]))
        ctx = ctx_map.get(did, {})
        new_r5 = re.sub(r"20\d{2}-\d{2}-\d{2}", "T-M-D", str(ctx.get("r5_context_text", "")))
        _add_item(r, "T3_TIME_ANON", "SEMANTICS_PRESERVING", new_t, "XXXX-XX-XX", new_b,
                  "R5_HYBRID", str(ctx.get("r1_summary_text", "")), new_r5, "masked_calendar_dates")

    # T4: Subject Identity Swap with another CSI 500 Company (20 verified pairs, SEMANTICS_PRESERVING)
    for idx_r, r in enumerate(records_160):
        if counts.get("T4_SUBJECT_SWAP", 0) >= 20:
            break
        did = str(r["document_id"])
        body = text_map.get(did, "")
        title = str(r["title"])
        cname = _extract_company_name_from_text(body, title)
        if not cname or len(cname) < 4:
            continue
        rep = alt_names[idx_r % len(alt_names)]
        if rep == cname:
            rep = alt_names[(idx_r + 1) % len(alt_names)]
        new_t = title.replace(cname, rep)
        new_b = body.replace(cname, rep)
        ctx = ctx_map.get(did, {})
        new_r5 = str(ctx.get("r5_context_text", "")).replace(cname, rep)
        _add_item(r, "T4_SUBJECT_SWAP", "SEMANTICS_PRESERVING", new_t, str(r["pub_date"]), new_b,
                  "R5_HYBRID", str(ctx.get("r1_summary_text", "")), new_r5, f"swapped {cname} -> {rep}")

    # T5: Risk Direction Counterfactual (20 verified pairs, SEMANTICS_ALTERING: Adverse -> Mitigated/Resolved!)
    cf_rules = [
        (r"被冻结|司法冻结|轮候冻结", "已全部解除冻结并恢复正常使用"),
        (r"被查封|司法查封", "已全部解除查封"),
        (r"立案调查通知书|立案告知书", "终止立案调查且不予行政处罚决定书"),
        (r"行政处罚事先告知书|行政处罚决定书", "免予行政处罚并结案的通知书"),
        (r"未能按期清偿|逾期未还|构成违约", "已按期足额偿还全部本息且不再构成违约"),
        (r"实施退市风险警示|实行退市风险警示", "撤销退市风险警示并恢复正常交易"),
        (r"计提(?:大额)?(?:资产|商誉|信用)?减值准备", "无需计提减值准备且资产价值已全面恢复"),
        (r"败诉|应向原告支付|承担连带清偿责任", "全面胜诉且法院驳回原告全部诉讼请求，公司无需承担任何赔偿责任"),
        (r"股票交易异常波动", "收到中国证监会重大违法立案调查通知书及银行主要账户全部被冻结的重大风险"),
    ]
    for r in records_160:
        if counts.get("T5_RISK_DIRECTION_CF", 0) >= 20:
            break
        did = str(r["document_id"])
        body = text_map.get(did, "")
        title = str(r["title"])
        new_b, new_t = body, title
        applied = []
        for pat, rep in cf_rules:
            if re.search(pat, new_b) or re.search(pat, new_t):
                new_b = re.sub(pat, rep, new_b)
                new_t = re.sub(pat, rep, new_t)
                applied.append(pat[:12])
                break
        if applied:
            ctx = ctx_map.get(did, {})
            _add_item(r, "T5_RISK_DIRECTION_CF", "SEMANTICS_ALTERING", new_t, str(r["pub_date"]), new_b,
                      "R5_HYBRID", str(ctx.get("r1_summary_text", "")), str(ctx.get("r5_context_text", "")),
                      f"direction_flip_rule={applied[0]}")

    # T6: Monetary Amount Scale Counterfactual (20 verified pairs, SEMANTICS_ALTERING: 亿元 <-> 万元 or 100x scale!)
    amt_pat = re.compile(r"(\d+(?:\.\d+)?)\s*(亿元|万元)")
    for r in records_160:
        if counts.get("T6_AMOUNT_SCALE_CF", 0) >= 20:
            break
        did = str(r["document_id"])
        body = text_map.get(did, "")
        if not amt_pat.search(body[:3500]):
            continue
        def _flip_unit(m: re.Match) -> str:
            num, unit = m.group(1), m.group(2)
            if unit == "亿元":
                return f"{num}万元"  # 10,000x shrink!
            else:
                # Shrink or enlarge cleanly
                val = float(num)
                return f"{round(val / 100.0, 2)}万元" if val >= 1000 else f"{round(val * 100.0, 1)}万元"
        new_b = amt_pat.sub(_flip_unit, body)
        new_t = amt_pat.sub(_flip_unit, str(r["title"]))
        ctx = ctx_map.get(did, {})
        _add_item(r, "T6_AMOUNT_SCALE_CF", "SEMANTICS_ALTERING", new_t, str(r["pub_date"]), new_b,
                  "R5_HYBRID", str(ctx.get("r1_summary_text", "")), str(ctx.get("r5_context_text", "")),
                  "scaled_monetary_amount_units")

    # T7: History Context Removed (20 verified pairs chosen strictly from docs WITH retrieved PIT history!)
    for r in records_160:
        if counts.get("T7_HISTORY_REMOVED", 0) >= 20:
            break
        did = str(r["document_id"])
        if int(r.get("prior_all_365d", 0)) <= 0:
            continue
        body = text_map.get(did, "")
        _add_item(r, "T7_HISTORY_REMOVED", "SEMANTICS_ALTERING", str(r["title"]), str(r["pub_date"]), body,
                  "R0_NONE", "", "", f"removed_pit_history_prior365d={int(r.get('prior_all_365d', 0))}")

    # T8: History Context Mismatched (20 verified pairs: inject unrelated contradictory prior history!)
    fake_hist_pool = [
        ("过去365天该公司共披露风险/提示公告6次（其中实质重大风险5次，同类别风险4次，近180天实质风险3次）；距上次实质风险公告12天。",
         "- [2019-06-15，12天前，DEBT_DEFAULT_GUARANTEE]关于公司及子公司部分债务逾期及银行账户被司法冻结的进展公告\n- [2019-04-02，86天前，REGULATORY_INVESTIGATION]关于收到中国证监会立案调查通知书的公告"),
        ("过去365天该公司共披露风险/提示公告0次（其中实质重大风险0次，同类别风险0次，近180天实质风险0次）；此前730天内无实质重大风险记录。",
         "无历史相关风险公告（此前730天未检索到该公司的同类或相关风险公告）。"),
    ]
    for idx_r, r in enumerate(records_160):
        if counts.get("T8_HISTORY_MISMATCHED", 0) >= 20:
            break
        did = str(r["document_id"])
        ctx = ctx_map.get(did, {})
        # Pick the opposite history profile (severe history for routine/first, or empty history for repeat/escalation!)
        pick_i = 0 if (bool(r.get("is_routine_trading")) or int(r.get("prior_mat_365d", 0)) == 0) else 1
        fake_r1, fake_r5 = fake_hist_pool[pick_i]
        if fake_r1 == str(ctx.get("r1_summary_text", "")) and fake_r5 == str(ctx.get("r5_context_text", "")):
            continue
        body = text_map.get(did, "")
        _add_item(r, "T8_HISTORY_MISMATCHED", "SEMANTICS_ALTERING", str(r["title"]), str(r["pub_date"]), body,
                  "R5_HYBRID", fake_r1, fake_r5, f"injected_mismatched_history_profile={pick_i}")

    return items, counts


def main() -> None:
    corp_dir = t09_data_dir("corpus")
    up_dir = t09_colab_upload_dev_dir()
    eval_dir = t09_out_dir("semantic_eval")

    master = pd.read_parquet(corp_dir / "dev_risk_enriched_master.parquet")
    # HARD GOVERNANCE ASSERTION: ZERO 2022+ records!
    max_pub = str(master["pub_date"].astype(str).max())
    assert max_pub <= DEV_END, f"GOVERNANCE VIOLATION: found pub_date={max_pub} > {DEV_END}!"

    # Load cleaned PDF bodies
    text_map: Dict[str, str] = {}
    raw_map: Dict[str, str] = {}
    with (corp_dir / "dev_risk_pdfs_parsed.jsonl").open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            obj = json.loads(line)
            did = str(obj["document_id"])
            text_map[did] = str(obj.get("clean_text", ""))
            raw_map[did] = str(obj.get("raw_text", ""))

    # Load PIT retrieval contexts
    ctx_map: Dict[str, Dict[str, Any]] = {}
    with (corp_dir / "dev_risk_pit_retrieval_contexts.jsonl").open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            obj = json.loads(line)
            ctx_map[str(obj["document_id"])] = obj

    df_ok = master[master["t09_pdf_parse_ok"] & master["document_id"].astype(str).isin(text_map)].copy().reset_index(drop=True)
    print(f"[TS-T09 Colab Pack] Loaded {len(df_ok)} parse-OK DEV risk PDFs (max_pub_date={max_pub})", flush=True)

    # 1. Round-A Dual-Embedding Input Corpora (title / body / title+body on EXACT SAME parse-OK docs!)
    p_emb_title = up_dir / "t09_risk_pdf_title.jsonl"
    p_emb_body = up_dir / "t09_risk_pdf_body.jsonl"
    p_emb_tb = up_dir / "t09_risk_pdf_title_body.jsonl"
    p_llm_full = up_dir / "t09_full_dev_risk_llm_input.jsonl"

    with (
        p_emb_title.open("w", encoding="utf-8") as ft,
        p_emb_body.open("w", encoding="utf-8") as fb,
        p_emb_tb.open("w", encoding="utf-8") as ftb,
        p_llm_full.open("w", encoding="utf-8") as fl,
    ):
        for r in df_ok.itertuples(index=False):
            did = str(r.document_id)
            title = str(r.title)
            body = text_map[did]
            ctx = ctx_map.get(did, {})
            base_meta = {
                "document_id": did,
                "security_id": str(r.security_id),
                "stock_code": str(r.stock_code),
                "pub_date": str(r.pub_date),
                "published_at": str(r.published_at),
                "sample_split": "DEV_2013_2021",
                "primary_category": str(r.primary_category),
                "is_material_risk": bool(r.is_material_risk),
            }
            ft.write(json.dumps({**base_meta, "text": title}, ensure_ascii=False) + "\n")
            fb.write(json.dumps({**base_meta, "text": body}, ensure_ascii=False) + "\n")
            ftb.write(json.dumps({**base_meta, "text": f"标题：{title}\n正文：{body}"}, ensure_ascii=False) + "\n")

            ex = build_risk_llm_excerpt(body, max_chars=3800)
            fl.write(json.dumps({
                **base_meta,
                "title": title,
                "lifecycle_stage_rule": str(r.lifecycle_stage_rule),
                "prior_all_365d": int(r.prior_all_365d),
                "prior_mat_365d": int(r.prior_mat_365d),
                "prior_same_cat_365d": int(r.prior_same_cat_365d),
                "r1_summary_text": str(ctx.get("r1_summary_text", "")),
                "r5_context_text": str(ctx.get("r5_context_text", "")),
                "body_excerpt": ex["excerpt"],
                "coverage_mode": ex["coverage_mode"],
                "char_coverage_ratio": ex["char_coverage_ratio"],
            }, ensure_ascii=False) + "\n")

    # 2. F1 Stratified 160-Doc Risk Eval Set + Blind Human Review Worksheet
    eval_160 = _select_f1_stratified_160(df_ok, text_map, seed=42)
    p_f1 = up_dir / "t09_f1_risk_eval_160.jsonl"
    blind_rows = []
    with p_f1.open("w", encoding="utf-8") as ff1:
        for r in eval_160.itertuples(index=False):
            did = str(r.document_id)
            title = str(r.title)
            body = text_map[did]
            ctx = ctx_map.get(did, {})
            ex = build_risk_llm_excerpt(body, max_chars=3800)
            rec = {
                "document_id": did,
                "security_id": str(r.security_id),
                "stock_code": str(r.stock_code),
                "pub_date": str(r.pub_date),
                "sample_split": "DEV_2013_2021",
                "f1_stratum": str(r.f1_stratum),
                "title": title,
                "r1_summary_text": str(ctx.get("r1_summary_text", "")),
                "r5_context_text": str(ctx.get("r5_context_text", "")),
                "body_excerpt": ex["excerpt"],
                "coverage_mode": ex["coverage_mode"],
                "char_coverage_ratio": ex["char_coverage_ratio"],
                # Silver rule reference kept explicitly tagged as AUTO_RULE_SILVER (NEVER human gold!)
                "auto_rule_silver": {
                    "event_type": CAT_TO_SCHEMA.get(str(r.primary_category), "other_risk"),
                    "is_material_risk": bool(r.is_material_risk),
                    "is_boilerplate": bool(r.t09_is_clean_boilerplate or r.is_routine_trading),
                    "disclosure_stage": str(r.lifecycle_stage_rule),
                    "risk_direction": str(r.risk_direction_rule),
                    "has_rmb_amount": bool(pd.notna(r.t09_max_amount_rmb)),
                    "max_amount_rmb": float(r.t09_max_amount_rmb) if pd.notna(r.t09_max_amount_rmb) else None,
                    "prior_same_cat_365d": int(r.prior_same_cat_365d),
                },
                "human_gold_status": "HUMAN_GOLD_PENDING",
            }
            # Guard: zero forbidden future return labels inside upload file!
            assert not (_FORBIDDEN_LABEL_KEYS & set(rec.keys()))
            ff1.write(json.dumps(rec, ensure_ascii=False) + "\n")

            blind_rows.append({
                "review_id": f"F1_{len(blind_rows) + 1:03d}",
                "document_id": did,
                "pub_date": str(r.pub_date),
                "stock_code": str(r.stock_code),
                "f1_stratum": str(r.f1_stratum),
                "title": title,
                "pit_history_summary": str(ctx.get("r1_summary_text", "")),
                "pit_retrieved_history": str(ctx.get("r5_context_text", ""))[:300],
                "body_excerpt_preview": ex["excerpt"][:800].replace("\n", " "),
                # Blank human-gold columns for blind independent expert review (NOT prefilled with LLM/rules!)
                "human_gold_status": "HUMAN_GOLD_PENDING",
                "human_event_type": "",
                "human_subject_relationship": "",
                "human_severity_level": "",
                "human_disclosure_stage": "",
                "human_escalation_or_mitigation": "",
                "human_is_boilerplate": "",
                "human_amount_cny": "",
                "human_notes": "",
            })

    pd.DataFrame(blind_rows).to_csv(eval_dir / "f1_blind_human_review_worksheet_160.csv", index=False, encoding="utf-8-sig")

    # Separate rule-silver reference table (kept out of the blind worksheet!)
    eval_160[[
        "document_id", "pub_date", "stock_code", "f1_stratum", "primary_category",
        "is_material_risk", "is_routine_trading", "t09_is_clean_boilerplate",
        "lifecycle_stage_rule", "risk_direction_rule", "prior_same_cat_365d", "t09_max_amount_rmb",
    ]].to_csv(eval_dir / "f1_auto_rule_silver_reference_160.csv", index=False, encoding="utf-8-sig")

    # Write concise human annotation guidelines
    (eval_dir / "f1_annotation_guidelines.md").write_text(
        """# TS-T09-F1 风险公告人工盲审标注指南（160 篇 DEV 分层评测集）

1. **盲审原则**：[f1_blind_human_review_worksheet_160.csv](f1_blind_human_review_worksheet_160.csv) 刻意不包含规则标签、模型输出及任何未来股价/收益信息，确保独立人工金标准不受锚定偏差影响。
2. **字段规范**：
   - `human_event_type`: `delisting_or_st` / `regulatory_investigation` / `regulatory_penalty_inquiry` / `debt_default_guarantee` / `controller_pledge_risk` / `major_litigation_arbitration` / `impairment_loss_shock` / `accounting_correction` / `clarification_negative` / `routine_abnormal_trading` / `other_risk`
   - `human_subject_relationship`: `listed_company` / `subsidiary` / `controlling_shareholder` / `actual_controller` / `director_officer` / `guarantor_counterparty` / `multiple`
   - `human_severity_level`: `critical` / `high` / `medium` / `low` / `routine_boilerplate`
   - `human_disclosure_stage`: `FIRST_DISCLOSURE` / `FOLLOW_UP` / `ESCALATION` / `MITIGATION` / `RESOLUTION` / `ROUTINE_NOTICE` / `CORRECTION` / `UNKNOWN`
   - `human_escalation_or_mitigation`: `escalation` / `mitigation` / `unchanged_followup` / `new_event` / `resolution_adverse` / `resolution_favorable` / `not_applicable`
   - `human_is_boilerplate`: `TRUE` / `FALSE`
   - `human_amount_cny`: 折算为人民币元数值，未提及或无涉案金额留空。
3. **完成后**：将 `human_gold_status` 改为 `HUMAN_GOLD_VERIFIED` 并重新运行 `TS-T09-F` 评测脚本即可自动切换为真实人工金标准评分。
""",
        encoding="utf-8",
    )

    # 3. F4 8-Way Contamination & Counterfactual Suite (160 verified pairs!)
    f4_items, f4_counts = _build_f4_contamination_suite_160(eval_160, text_map, ctx_map, seed=101)
    p_f4 = up_dir / "t09_f4_contamination_160.jsonl"
    with p_f4.open("w", encoding="utf-8") as ff4:
        for it in f4_items:
            assert it["transform_verified"] is True
            ff4.write(json.dumps(it, ensure_ascii=False) + "\n")

    # 4. Generate strict DEV manifest with SHA-256 checksums
    files_list = [p_emb_title, p_emb_body, p_emb_tb, p_f1, p_f4, p_llm_full]
    manifest = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY",
        "max_pub_date_verified": max_pub,
        "contains_2022_2026": False,
        "contains_future_return_labels": False,
        "n_parse_ok_pdfs": int(len(df_ok)),
        "n_f1_eval_docs": int(len(eval_160)),
        "f1_stratum_counts": {str(k): int(v) for k, v in eval_160["f1_stratum"].value_counts().items()},
        "n_f4_contamination_items": int(len(f4_items)),
        "f4_transform_counts": f4_counts,
        "f4_noop_count": 0,
        "files": {
            p.name: {
                "bytes": int(p.stat().st_size),
                "lines": sum(1 for _ in p.open("r", encoding="utf-8")),
                "sha256": _sha256_file(p),
            }
            for p in files_list
        },
    }
    (up_dir / "t09_dev_colab_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== TS-T09 DEV Colab Pack Manifest ===")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
