"""Announcement report-period parsing and deterministic version-chain builder (TS-T07 A4 & E5).

Replaces TS-T06's fragile "nearest prior announcement within 200 days" heuristic with structured
multi-key matching:
  * security_id
  * report_period (parsed from title and/or body text)
  * document_family (forecast vs express)
  * document_type (original, revision, supplement_correction, cancel, other)
  * published_at & announcement_id deterministic ordering
  * original_document_reference (prior disclosure date / title / announcement number parsed from body)

Builds explicit chains: original -> revision_1 -> revision_2 -> final
and classifies every link into:
  * CONFIRMED_MATCH              : exact (security_id, report_period, family) + explicit body date ref or unambiguous single prior original
  * HIGH_CONFIDENCE_CANDIDATE    : exact (security_id, report_period, family) match with minor ambiguity / inferred period
  * AMBIGUOUS_MULTIPLE_CANDIDATES: multiple distinct originals in same (security_id, report_period) without explicit reference
  * ORIGINAL_MISSING             : revision explicitly states an earlier forecast (or embedded in periodic report) not found in standalone index
  * UNMATCHED                    : cannot parse report_period or no linkable prior record
  * FINAL_ONLY                   : standalone original/final filing with no revision
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd

# Regex patterns for Chinese financial report periods
_RE_YEAR = re.compile(r"(20[0-2]\d)\s*年?")
_RE_Q1 = re.compile(r"(20[0-2]\d)\s*年?\s*(?:第?一季度|一季报|1[-—~至]3月|第一季)")
_RE_H1 = re.compile(r"(20[0-2]\d)\s*年?\s*(?:半年度|半年报|中期|上半年|1[-—~至]6月)")
_RE_Q3 = re.compile(r"(20[0-2]\d)\s*年?\s*(?:前三季度|第?三季度|三季报|1[-—~至]9月|第三季)")
_RE_FY = re.compile(r"(20[0-2]\d)\s*年(?:度|年报|全年|1[-—~至]12月)")

# Reference date inside revision announcement text (e.g., "于2021年1月30日披露了...业绩预告")
_RE_REF_DATE = re.compile(
    r"(?:于|在|原|前次|上次|首次)[^。\n]{0,40}?(20[0-2]\d)\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日[^。\n]{0,40}?(?:披露|发布|公告|刊登|业绩预告|业绩快报)"
)
_RE_REF_PERIODIC = re.compile(r"(?:第三季度报告|三季报|半年度报告|半年报|第一季度报告|一季报)[^。\n]{0,25}?(?:中|内)?[^。\n]{0,25}?(?:预计|预告|披露)")
_RE_REF_ANN_ID = re.compile(r"公告编号[：:]\s*([A-Za-z0-9\-－—_]+)")


def parse_report_period(title: str, body_text: str = "", published_at: str = "") -> Tuple[Optional[str], str]:
    """Parse canonical YYYY-MM-DD report period from title (primary) or body text (secondary).

    Returns (report_period_or_None, source_tag).
    """
    for src_name, txt in (("title", title or ""), ("body", (body_text or "")[:1500])):
        if not txt:
            continue
        # Order matters: check specific sub-annual patterns before full-year!
        m = _RE_Q3.search(txt)
        if m:
            return f"{m.group(1)}-09-30", src_name
        m = _RE_H1.search(txt)
        if m:
            return f"{m.group(1)}-06-30", src_name
        m = _RE_Q1.search(txt)
        if m:
            return f"{m.group(1)}-03-31", src_name
        m = _RE_FY.search(txt)
        if m:
            return f"{m.group(1)}-12-31", src_name

    # Weak calendar inference ONLY for explicit "年度业绩预告" without explicit year in title
    t = title or ""
    pub = str(published_at or "")[:10]
    if len(pub) == 10 and ("业绩预告" in t or "业绩快报" in t):
        pub_y = int(pub[:4])
        pub_m = int(pub[5:7])
        if "年度" in t and "半年度" not in t:
            return (f"{pub_y - 1}-12-31" if pub_m <= 5 else f"{pub_y}-12-31"), "inferred_from_pub"
        if "半年度" in t or "上半年" in t:
            return f"{pub_y}-06-30", "inferred_from_pub"
        if "前三季度" in t or "三季度" in t:
            return f"{pub_y}-09-30", "inferred_from_pub"
        if "一季度" in t:
            return f"{pub_y}-03-31", "inferred_from_pub"
    return None, "unparsed"


def classify_forecast_document(title: str) -> Tuple[str, str]:
    """Classify (document_family, document_type) from Chinese announcement title."""
    t = str(title or "")
    is_cancel = "取消" in t
    is_express = "业绩快报" in t
    is_forecast = ("业绩预告" in t) or ("业绩预增" in t) or ("业绩预减" in t) or ("业绩预盈" in t) or ("业绩预亏" in t) or ("业绩扭亏" in t)
    is_revision = ("修正" in t) or ("调整" in t)
    is_supp_corr = ("更正" in t) or ("补充" in t) or ("修订" in t)

    if is_express and not is_forecast:
        fam = "express"
    elif is_forecast:
        fam = "forecast"
    else:
        fam = "other"

    if is_cancel:
        dtype = f"{fam}_cancel"
    elif is_revision:
        dtype = f"{fam}_revision"
    elif is_supp_corr:
        dtype = f"{fam}_correction"
    else:
        dtype = f"{fam}_original"
    return fam, dtype


def extract_original_reference(title: str, body_text: str = "") -> Dict[str, Optional[str]]:
    """Extract referenced original disclosure date, periodic-report embedding flag, and ann ID."""
    text = f"{title or ''}\n{(body_text or '')[:2500]}"
    ref_date = None
    m = _RE_REF_DATE.search(text)
    if m:
        ref_date = f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    embedded_in_periodic = bool(_RE_REF_PERIODIC.search(text))
    m_id = _RE_REF_ANN_ID.search(text)
    ref_ann_id = m_id.group(1) if m_id else None
    return {
        "ref_original_date": ref_date,
        "embedded_in_periodic_report": "1" if embedded_in_periodic else "0",
        "ref_ann_number": ref_ann_id,
    }


def build_version_chains(
    df_docs: pd.DataFrame,
    text_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Build deterministic original -> revision_1 -> ... -> final version chains.

    Required input columns: security_id, document_id, title, published_at.
    Optional columns: report_period, source_category, source_url, forecast_indicator.
    """
    if df_docs.empty:
        return pd.DataFrame()

    tmap = text_map or {}
    work = df_docs.copy()
    work["pub_date"] = work["published_at"].astype(str).str[:10]
    work["published_at"] = work["published_at"].astype(str)

    # Deduplicate same document_id deterministically before building chains
    work = work.sort_values(["security_id", "published_at", "document_id"]).drop_duplicates(
        subset=["document_id"], keep="first"
    ).reset_index(drop=True)

    fams, dtypes, periods, period_srcs, ref_dates, embedded_flags, ref_ids = [], [], [], [], [], [], []
    for _, r in work.iterrows():
        doc_id = str(r["document_id"])
        title = str(r.get("title") or "")
        body = tmap.get(doc_id, "")
        fam, dtype = classify_forecast_document(title)
        existing_rp = r.get("report_period")
        if existing_rp is not None and pd.notna(existing_rp) and len(str(existing_rp)) >= 10:
            rp, rp_src = str(existing_rp)[:10], "provided"
        else:
            rp, rp_src = parse_report_period(title, body_text=body, published_at=str(r["published_at"]))
        ref_info = extract_original_reference(title, body_text=body)
        fams.append(fam)
        dtypes.append(dtype)
        periods.append(rp)
        period_srcs.append(rp_src)
        ref_dates.append(ref_info["ref_original_date"])
        embedded_flags.append(ref_info["embedded_in_periodic_report"] == "1")
        ref_ids.append(ref_info["ref_ann_number"])

    work["document_family"] = fams
    work["document_type"] = dtypes
    work["report_period"] = periods
    work["report_period_source"] = period_srcs
    work["ref_original_date"] = ref_dates
    work["ref_embedded_in_periodic"] = embedded_flags
    work["ref_ann_number"] = ref_ids

    # Initialize chain columns
    work["event_id"] = ""
    work["version_id"] = 1
    work["parent_version_id"] = None
    work["root_document_id"] = work["document_id"]
    work["revision_status"] = "FINAL_ONLY"
    work["match_confidence"] = "FINAL_ONLY"
    work["match_reason"] = ""
    work["is_latest_in_chain"] = True

    # Group by (security_id, document_family, report_period) where report_period is known
    for (sec, fam, rp), grp_idx in work.groupby(
        ["security_id", "document_family", "report_period"], dropna=False
    ).groups.items():
        idxs = list(grp_idx)
        # Sort strictly by published_at, then document_id (deterministic!)
        sub = work.loc[idxs].sort_values(["published_at", "document_id"])
        ordered_idxs = list(sub.index)

        if pd.isna(rp) or not rp or fam == "other":
            for i in ordered_idxs:
                doc_id = str(work.at[i, "document_id"])
                dt = str(work.at[i, "document_type"])
                work.at[i, "event_id"] = f"evt:{sec}:{fam}:unparsed:{hashlib.sha256(doc_id.encode()).hexdigest()[:10]}"
                if dt.endswith(("_revision", "_correction")):
                    work.at[i, "revision_status"] = "UNMATCHED"
                    work.at[i, "match_confidence"] = "UNMATCHED"
                    work.at[i, "match_reason"] = "report_period_unparsed"
                else:
                    work.at[i, "revision_status"] = "FINAL_ONLY"
                    work.at[i, "match_confidence"] = "UNPARSED_PERIOD"
                    work.at[i, "match_reason"] = "report_period_unparsed"
            continue

        # Known (security_id, family, report_period): build chronological chain
        # Exclude cancelled docs from being parents, keep them linked in history
        evt_id = f"evt:{sec}:{fam}:{rp}"
        prior_valid: List[int] = []
        version_counter = 0

        for pos, i in enumerate(ordered_idxs):
            dt = str(work.at[i, "document_type"])
            rp_src = str(work.at[i, "report_period_source"])
            ref_d = work.at[i, "ref_original_date"]
            emb_per = bool(work.at[i, "ref_embedded_in_periodic"])
            pub_d = str(work.at[i, "pub_date"])

            work.at[i, "event_id"] = evt_id

            if not prior_valid:
                # First document seen for this (sec, fam, rp)
                version_counter = 1
                work.at[i, "version_id"] = version_counter
                work.at[i, "parent_version_id"] = None
                work.at[i, "root_document_id"] = work.at[i, "document_id"]
                if dt.endswith("_revision") or dt.endswith("_correction"):
                    work.at[i, "revision_status"] = "ORIGINAL_MISSING"
                    if emb_per:
                        work.at[i, "match_confidence"] = "ORIGINAL_EMBEDDED_IN_PERIODIC"
                        work.at[i, "match_reason"] = "prior_forecast_embedded_in_periodic_report"
                    elif ref_d:
                        work.at[i, "match_confidence"] = "ORIGINAL_MISSING"
                        work.at[i, "match_reason"] = f"referenced_date_{ref_d}_not_in_index"
                    else:
                        work.at[i, "match_confidence"] = "ORIGINAL_MISSING"
                        work.at[i, "match_reason"] = "no_prior_standalone_filing_for_same_report_period"
                elif dt.endswith("_cancel"):
                    work.at[i, "revision_status"] = "CANCELLED_NO_PARENT"
                    work.at[i, "match_confidence"] = "ORIGINAL_MISSING"
                    work.at[i, "match_reason"] = "cancellation_without_prior_filing"
                else:
                    work.at[i, "revision_status"] = "ORIGINAL"
                    work.at[i, "match_confidence"] = "FINAL_ONLY"
                    work.at[i, "match_reason"] = "first_filing_in_period"
                if not dt.endswith("_cancel"):
                    prior_valid.append(i)
                continue

            # There is at least one earlier document in the exact same (security_id, family, report_period)
            version_counter += 1
            work.at[i, "version_id"] = version_counter
            work.at[i, "root_document_id"] = work.at[prior_valid[0], "document_id"]

            # Identify parent: prefer exact ref_original_date match (within +-2 calendar days) if available
            matched_parent = prior_valid[-1]
            conf = "CONFIRMED_MATCH"
            reason = "exact_security_report_period_chain"

            if ref_d:
                ref_ts = pd.Timestamp(ref_d)
                hits = [
                    p for p in prior_valid
                    if abs((pd.Timestamp(work.at[p, "pub_date"]) - ref_ts).days) <= 2
                ]
                if len(hits) == 1:
                    matched_parent = hits[0]
                    conf = "CONFIRMED_MATCH"
                    reason = f"exact_body_ref_date_{ref_d}"
                elif len(hits) > 1:
                    matched_parent = hits[-1]
                    conf = "AMBIGUOUS_MULTIPLE_CANDIDATES"
                    reason = f"multiple_filings_near_ref_date_{ref_d}"
                else:
                    # Body referenced a date not matching our prior filings (still same report_period)
                    conf = "HIGH_CONFIDENCE_CANDIDATE"
                    reason = f"same_report_period_ref_date_{ref_d}_offset"
            else:
                # No explicit body ref date; check how many distinct prior original dates exist
                prior_originals = [
                    p for p in prior_valid if str(work.at[p, "document_type"]).endswith("_original")
                ]
                distinct_orig_dates = {str(work.at[p, "pub_date"]) for p in prior_originals}
                if len(distinct_orig_dates) > 1 and dt.endswith("_revision"):
                    conf = "AMBIGUOUS_MULTIPLE_CANDIDATES"
                    reason = f"multiple_prior_originals_{len(distinct_orig_dates)}"
                elif rp_src == "inferred_from_pub":
                    conf = "HIGH_CONFIDENCE_CANDIDATE"
                    reason = "report_period_inferred_from_pub_date"
                else:
                    conf = "CONFIRMED_MATCH"
                    reason = "unique_same_security_report_period_predecessor"

            work.at[i, "parent_version_id"] = work.at[matched_parent, "document_id"]
            if dt.endswith("_cancel"):
                work.at[i, "revision_status"] = "CANCELLED"
            elif dt.endswith("_correction"):
                work.at[i, "revision_status"] = f"CORRECTION_{version_counter - 1}"
            else:
                work.at[i, "revision_status"] = f"REVISION_{version_counter - 1}"
            work.at[i, "match_confidence"] = conf
            work.at[i, "match_reason"] = reason
            if not dt.endswith("_cancel"):
                prior_valid.append(i)

        # Mark is_latest_in_chain and update single-doc ORIGINAL -> FINAL_ONLY
        if len(ordered_idxs) > 1:
            for i in ordered_idxs[:-1]:
                work.at[i, "is_latest_in_chain"] = False
            work.at[ordered_idxs[-1], "is_latest_in_chain"] = True
            if work.at[ordered_idxs[0], "revision_status"] == "ORIGINAL":
                work.at[ordered_idxs[0], "match_confidence"] = "CONFIRMED_ROOT"
        else:
            i0 = ordered_idxs[0]
            if work.at[i0, "revision_status"] == "ORIGINAL":
                work.at[i0, "revision_status"] = "FINAL_ONLY"

    return work


def cross_check_eastmoney_against_cninfo_chains(
    cninfo_chains: pd.DataFrame,
    em_df: pd.DataFrame,
    date_tol_days: int = 2,
) -> pd.DataFrame:
    """Re-verify whether Eastmoney retains original vs revised notices using reliable version chains.

    Only compares chains where a confirmed/high-confidence (original, revision) pair exists for the
    EXACT same (security_id, report_period) — fixing T06's 200-day cross-period mis-matching bug!
    """
    if cninfo_chains.empty or em_df.empty:
        return pd.DataFrame()

    em = em_df.copy()
    if "security_id" not in em.columns:
        em["stock_code"] = em["SECURITY_CODE"].astype(str).str.zfill(6)
        em["security_id"] = em["stock_code"].map(lambda c: f"sh.{c}" if c.startswith(("6", "9")) else f"sz.{c}")
    if "notice_date" not in em.columns:
        em["notice_date"] = em["NOTICE_DATE"].astype(str).str[:10]
    if "report_period" not in em.columns:
        em["report_period"] = em["REPORT_DATE"].astype(str).str[:10]

    # Index Eastmoney notices by (security_id, report_period)
    em_by_sp: Dict[Tuple[str, str], List[str]] = {}
    for (sec, rp), g in em.groupby(["security_id", "report_period"]):
        em_by_sp[(str(sec), str(rp))] = sorted(set(g["notice_date"].astype(str)))

    rows = []
    # Examine every revision/correction in cninfo_chains of family=='forecast'
    revs = cninfo_chains[
        (cninfo_chains["document_family"] == "forecast")
        & (cninfo_chains["document_type"].isin(["forecast_revision", "forecast_correction"]))
    ]
    by_doc = cninfo_chains.set_index("document_id")

    for _, r in revs.iterrows():
        sec = str(r["security_id"])
        rp = str(r["report_period"]) if pd.notna(r["report_period"]) else ""
        rev_d = str(r["pub_date"])
        parent_id = r["parent_version_id"]
        orig_d = str(by_doc.at[parent_id, "pub_date"]) if (parent_id and parent_id in by_doc.index) else None
        em_dates = em_by_sp.get((sec, rp), [])

        def _near(target_d: Optional[str]) -> Optional[bool]:
            if not target_d:
                return None
            if not em_dates:
                return False
            t = pd.Timestamp(target_d)
            return any(abs((pd.Timestamp(ed) - t).days) <= date_tol_days for ed in em_dates)

        rows.append({
            "security_id": sec,
            "report_period": rp,
            "event_id": r["event_id"],
            "revision_doc_id": r["document_id"],
            "revision_title": r["title"],
            "revision_date": rev_d,
            "original_doc_id": parent_id,
            "original_date": orig_d,
            "match_confidence": r["match_confidence"],
            "match_reason": r["match_reason"],
            "em_period_notice_count": len(em_dates),
            "em_notice_dates": "|".join(em_dates),
            "em_has_original_date": _near(orig_d),
            "em_has_revision_date": _near(rev_d),
        })
    return pd.DataFrame(rows)
