"""TS-T09-C: Full DEV Major Risk Announcement PDF Data Platform, Reversible Cleaning & Attrition Audit.

Reuses all existing cached Cninfo PDFs (`data/text_t08/raw/risk_pdfs/` & `data/text_t07/raw/cninfo_v2/pdf/`)
and expands DEV coverage to:
  1. ALL 1,053 DEV material risk announcements (`is_material_risk=True`);
  2. ~600 PIT-stratified routine / boilerplate / clarification / negative DEV risk announcements
     (stratified strictly by `pub_year x source_category x v2_quintile` — NEVER by future returns!)
     so LLM false positives AND title-rule false negatives are both rigorously measurable!

Outputs (strictly DEV 2013-2021; ZERO 2022-2026 data!):
  - `data/text_t09/corpus/dev_risk_corpus_master.parquet` (4,256 DEV events with full C2 metadata & PDF flags)
  - `data/text_t09/corpus/dev_risk_pdfs_parsed.jsonl` (all downloaded/parsed PDFs with raw_text, clean_text, reversible offset map, section/amount signals)
  - `outputs/v3_research/t09/corpus/c2_pdf_quality_summary.json`
  - `outputs/v3_research/t09/corpus/c3_selection_bias_and_attrition.csv`
  - `outputs/v3_research/t09/corpus/c3_attrition_by_group.csv`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.event_risk.risk_analyzer import (
    compute_causal_risk_severity,
    extract_risk_pdf_signals,
)
from tscs_alpha.v3.paths import (
    panel_13y_path,
    t07_data_dir,
    t08_data_dir,
    t08_out_dir,
    t09_data_dir,
    t09_out_dir,
)
from tscs_alpha.v3.risk_events import (
    clean_announcement_text_with_offsets,
    compute_exact_label_maturity,
)
from tscs_alpha.v3.text_data.cninfo import STATIC, UA
from tscs_alpha.v3.text_data.cninfo_v2 import parse_pdf_with_quality

DEV_START = "2013-01-01"
DEV_END = "2021-12-31"


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - cjk
    return int(round(0.75 * cjk + 0.35 * other))


def _parse_pdf_with_fallback(pdf_path: Path, expected_code6: str) -> Dict[str, Any]:
    """Parse PDF via PyMuPDF with pypdf fallback, image/scan check, table check & reversible cleaning."""
    raw_bytes = pdf_path.read_bytes()
    pdf_hash = hashlib.sha256(raw_bytes).hexdigest()
    is_pdf_header = raw_bytes[:4] == b"%PDF"
    if not is_pdf_header:
        return {
            "pdf_hash": pdf_hash,
            "pdf_pages": 0,
            "parse_status": "INVALID_NOT_PDF",
            "parse_method": "none",
            "raw_text": "",
            "clean_text": "",
            "clean_to_raw": [],
            "garbled_rate": 1.0,
            "code_on_first_2_pages": False,
            "table_indicator_count": 0,
            "removed_header_lines": 0,
            "joined_linebreaks": 0,
        }

    parse_method = "pymupdf"
    try:
        pq = parse_pdf_with_quality(pdf_path, expected_stock_code=expected_code6)
        raw_text = str(pq["text"] or "")
        n_pages = int(pq["pages"])
        garbled = float(pq["garbled_rate"])
        code_ok = bool(pq["code_on_first_2_pages"])
    except Exception:
        raw_text = ""
        n_pages = 0
        garbled = 1.0
        code_ok = False

    # Secondary fallback via pypdf if PyMuPDF yielded very little text
    if len(raw_text.strip()) < 80:
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(pdf_path))
            pages_alt = [pg.extract_text() or "" for pg in reader.pages]
            alt_text = "\n".join(pages_alt)
            if len(alt_text.strip()) > len(raw_text.strip()):
                raw_text = alt_text
                n_pages = len(pages_alt)
                parse_method = "pypdf_fallback"
                garbled_cnt = raw_text.count("\ufffd") + len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", raw_text))
                garbled = garbled_cnt / max(len(raw_text), 1)
                code_ok = expected_code6 in "".join(pages_alt[:2])
        except Exception:
            pass

    n_chars = len(raw_text.strip())
    chars_per_page = n_chars / max(n_pages, 1)

    if n_pages == 0 or n_chars == 0:
        parse_status = "EMPTY_PDF"
    elif chars_per_page < 80 or n_chars < 80:
        parse_status = "SCAN_OR_IMAGE_PDF"
    elif garbled >= 0.02:
        parse_status = "GARBLED_PDF"
    elif expected_code6 and (not code_ok) and (expected_code6 not in raw_text[:2500]):
        # Distinguish genuine stock-code mismatch (e.g., dual-listed / wrong PDF attachment) while still parsing text!
        parse_status = "OK_CODE_UNMATCHED_HEADER"
    else:
        parse_status = "OK"

    cln = clean_announcement_text_with_offsets(raw_text)
    # Count likely tabular lines (multiple numeric/column runs separated by spaces or pipes)
    table_lines = len(re.findall(r"(?m)^.*(?:\d[\d,\.]*\s+){3,}.*$", raw_text))

    return {
        "pdf_hash": pdf_hash,
        "pdf_pages": n_pages,
        "parse_status": parse_status,
        "parse_method": parse_method,
        "raw_text": raw_text,
        "clean_text": cln["clean_text"],
        "clean_to_raw": cln["clean_to_raw"],
        "raw_text_hash": cln["raw_text_hash"],
        "clean_text_hash": cln["clean_text_hash"],
        "garbled_rate": round(garbled, 6),
        "code_on_first_2_pages": code_ok,
        "table_indicator_count": int(table_lines),
        "removed_header_lines": int(cln["removed_header_lines"]),
        "joined_linebreaks": int(cln["joined_linebreaks"]),
    }


def _select_target_pdf_documents(ev: pd.DataFrame, n_negative_target: int = 600, seed: int = 42) -> Tuple[List[str], Dict[str, str]]:
    """Select ALL 1,053 material risk docs + ~600 PIT-stratified routine/negative docs + all legacy cached docs.

    STRICTLY ZERO lookahead: stratification uses ONLY `pub_year`, `source_category`, and PIT `v2_rank_pct`!
    """
    reason_map: Dict[str, str] = {}
    selected: List[str] = []

    # 1. ALL material risk announcements in DEV (1,053)
    mat_df = ev[ev["is_material_risk"]].sort_values(["published_at", "document_id"])
    for did in mat_df["document_id"].astype(str):
        selected.append(did)
        reason_map[did] = "ALL_MATERIAL_RISK"

    # 2. Keep all already-cached T08 PDFs (including the 40 legacy routine samples)
    for did in ev.loc[ev["has_pdf"], "document_id"].astype(str):
        if did not in reason_map:
            selected.append(did)
            reason_map[did] = "LEGACY_T08_CACHED_NONMATERIAL"

    # 3. PIT-stratified negative / routine / boilerplate / clarification notices (NO future returns!)
    rem_neg = ev[(~ev["is_material_risk"]) & (~ev["document_id"].isin(reason_map))].copy()
    rem_neg["pub_year"] = rem_neg["pub_date"].astype(str).str[:4].astype(int)
    rem_neg["v2_bin"] = pd.cut(rem_neg["v2_rank_pct"], bins=[-0.01, 0.33, 0.67, 1.01], labels=["L", "M", "H"]).astype(str)
    rem_neg["stratum"] = rem_neg["pub_year"].astype(str) + "_" + rem_neg["source_category"].astype(str) + "_" + rem_neg["v2_bin"]

    rng = np.random.default_rng(seed)
    # Allocate quota proportionally across non-empty strata (with minimum 1 per stratum)
    strata_counts = rem_neg["stratum"].value_counts()
    n_want = max(0, int(n_negative_target) - sum(1 for v in reason_map.values() if v == "LEGACY_T08_CACHED_NONMATERIAL"))
    total_rem = len(rem_neg)
    chosen_neg: List[str] = []
    if n_want > 0 and total_rem > 0:
        for st_name, grp in rem_neg.groupby("stratum", sort=True):
            q = max(1, int(round(n_want * (len(grp) / total_rem))))
            q = min(q, len(grp))
            idx_pick = rng.choice(len(grp), size=q, replace=False)
            for did in grp.iloc[idx_pick]["document_id"].astype(str):
                chosen_neg.append(did)
        # Trim or top up deterministically to exact n_want
        if len(chosen_neg) > n_want:
            keep_idx = rng.choice(len(chosen_neg), size=n_want, replace=False)
            chosen_neg = [chosen_neg[i] for i in sorted(keep_idx)]
        elif len(chosen_neg) < n_want:
            pool_extra = [d for d in rem_neg["document_id"].astype(str) if d not in set(chosen_neg)]
            add_n = min(n_want - len(chosen_neg), len(pool_extra))
            if add_n > 0:
                extra_idx = rng.choice(len(pool_extra), size=add_n, replace=False)
                chosen_neg.extend(pool_extra[i] for i in sorted(extra_idx))

    for did in chosen_neg:
        if did not in reason_map:
            selected.append(did)
            reason_map[did] = "STRATIFIED_PIT_NONMATERIAL_NEGATIVE"

    return selected, reason_map


def _download_worker(
    item: Tuple[str, str, str, Path, Path, Path],
    rate_lock: threading.Lock,
    last_req_ts: List[float],
    min_interval: float,
    timeout: float = 20.0,
    max_retry: int = 3,
) -> Dict[str, Any]:
    """Thread-safe, politely rate-limited single-PDF fetcher reusing T07/T08/T09 caches."""
    did, code6, source_url, p_t07, p_t08, p_t09 = item

    # Reuse existing valid cache across T07 / T08 / T09 without re-downloading!
    for p_cand, src_tag in [(p_t09, "CACHE_T09"), (p_t08, "CACHE_T08"), (p_t07, "CACHE_T07")]:
        if p_cand.exists() and p_cand.stat().st_size > 100:
            return {
                "document_id": did,
                "code6": code6,
                "pdf_path": str(p_cand),
                "source_version": src_tag,
                "retrieved_at": datetime.fromtimestamp(p_cand.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                "download_status": "CACHED",
            }

    url = source_url if source_url.startswith("http") else (STATIC + source_url.lstrip("/"))
    p_t09.parent.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for attempt in range(max_retry):
        with rate_lock:
            now = time.time()
            wait = min_interval - (now - last_req_ts[0])
            if wait > 0:
                time.sleep(wait)
            last_req_ts[0] = time.time()
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 100:
                tmp = p_t09.with_suffix(f".tmp.{threading.get_ident()}.pdf")
                tmp.write_bytes(r.content)
                os.replace(tmp, p_t09)
                return {
                    "document_id": did,
                    "code6": code6,
                    "pdf_path": str(p_t09),
                    "source_version": "CNINFO_DOWNLOAD_T09",
                    "retrieved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "download_status": "DOWNLOADED",
                }
            last_err = f"HTTP_{r.status_code}"
        except Exception as e:
            last_err = str(e)[:120]
        time.sleep(min(8.0, 0.5 * (2 ** attempt)))

    return {
        "document_id": did,
        "code6": code6,
        "pdf_path": "",
        "source_version": "DOWNLOAD_FAILED",
        "retrieved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "download_status": f"FAILED:{last_err}",
    }


def _assign_duplicate_and_event_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Assign deterministic `duplicate_group_id` (exact text hash / same-firm-day title) and causal `event_group_id`."""
    out = df.sort_values(["security_id", "published_at", "document_id"]).copy().reset_index(drop=True)

    # 1. Duplicate group: same firm + same exact clean_text_hash (when non-empty) OR same firm + same pub_date + normalized title
    dup_key = []
    for r in out.itertuples(index=False):
        cth = str(getattr(r, "clean_text_hash", "") or "")
        norm_t = re.sub(r"[\s关于股份有限公司公告提示性（）()【】\[\]：:，,。.]", "", str(r.title))
        if cth and len(cth) >= 16:
            dup_key.append(f"{r.security_id}:HASH:{cth[:16]}")
        else:
            dup_key.append(f"{r.security_id}:DT:{r.pub_date}:{norm_t[:24]}")
    out["duplicate_group_id"] = dup_key
    dup_sizes = out.groupby("duplicate_group_id")["document_id"].transform("size")
    out["is_exact_or_multichannel_dup"] = dup_sizes > 1

    # 2. Causal event group: same firm + same primary_category within rolling 180-day chain
    ev_gids: List[str] = []
    last_chain: Dict[Tuple[str, str], Tuple[pd.Timestamp, str]] = {}
    chain_counter = 0
    for r in out.itertuples(index=False):
        key = (str(r.security_id), str(r.primary_category))
        ts = pd.Timestamp(str(r.pub_date))
        prev = last_chain.get(key)
        if prev is not None and (ts - prev[0]).days <= 180:
            gid = prev[1]
            last_chain[key] = (ts, gid)
        else:
            chain_counter += 1
            gid = f"EVG_{chain_counter:05d}"
            last_chain[key] = (ts, gid)
        ev_gids.append(gid)
    out["event_group_id"] = ev_gids
    return out


def build_selection_bias_audit(master: pd.DataFrame, panel, out_dir: Path) -> Dict[str, Any]:
    """Quantify TS-T09-C3 attrition funnel & selection bias across years, industries, categories, cap, V2."""
    # Attach PIT industry_id from panel for industry-level selection bias audit
    sig_cal_idx = np.asarray(panel.signal_cal_idx, dtype=int)
    ind_ids = []
    for r in master.itertuples(index=False):
        t0 = int(r.t0)
        sid = int(r.sid)
        k_pos = int(np.searchsorted(sig_cal_idx, t0, side="left")) - 1
        ind_val = -1
        if 0 <= k_pos < len(sig_cal_idx):
            matches = np.where(panel.member_idx[k_pos] == sid)[0]
            if len(matches) > 0:
                ind_val = int(panel.industry_id[k_pos, matches[0]])
        ind_ids.append(ind_val)
    df = master.copy()
    df["industry_id_pit"] = ind_ids
    df["pub_year"] = df["pub_date"].astype(str).str[:4].astype(int)
    df["cap_quintile"] = pd.qcut(df["float_mv_rmb"].rank(method="first"), 5, labels=["Q1_Small", "Q2", "Q3", "Q4", "Q5_Large"]).astype(str)
    df["v2_quintile"] = pd.qcut(df["v2_rank_pct"].rank(method="first"), 5, labels=["V2_Q1_Low", "V2_Q2", "V2_Q3", "V2_Q4", "V2_Q5_High"]).astype(str)

    stages = [
        ("1_ALL_DEV_CSI500_RISK_NOTICES", np.ones(len(df), dtype=bool)),
        ("2a_RULE_MATERIAL_RISK", df["is_material_risk"].to_numpy(dtype=bool)),
        ("2b_RULE_NONMATERIAL_ROUTINE", (~df["is_material_risk"]).to_numpy(dtype=bool)),
        ("3_LEGACY_T08_282_PARSED", df["legacy_t08_pdf_parse_ok"].to_numpy(dtype=bool)),
        ("4_T09_TARGET_SELECTED", df["t09_pdf_selected"].to_numpy(dtype=bool)),
        ("5_T09_PDF_DOWNLOADED", df["t09_has_pdf"].to_numpy(dtype=bool)),
        ("6_T09_PDF_PARSE_OK", df["t09_pdf_parse_ok"].to_numpy(dtype=bool)),
        ("7_T09_PARSE_OK_AND_TRADABLE_DAY0", (df["t09_pdf_parse_ok"] & df["can_sell_day0"]).to_numpy(dtype=bool)),
        ("8_T09_PARSE_OK_WF_2016_2021_MATURE", (df["t09_pdf_parse_ok"] & (df["pub_year"] >= 2016) & df["avoidable_ex_20d"].notna()).to_numpy(dtype=bool)),
    ]

    funnel_rows = []
    n_all = len(df)
    for sname, m in stages:
        sub = df.loc[m]
        n_s = len(sub)
        funnel_rows.append({
            "Stage": sname,
            "N_Events": int(n_s),
            "Share_of_All_Pct": round(100.0 * n_s / max(n_all, 1), 2),
            "N_Unique_Firms": int(sub["security_id"].nunique()) if n_s else 0,
            "Material_Share_Pct": round(100.0 * float(sub["is_material_risk"].mean()), 2) if n_s else np.nan,
            "HighV2_Share_Pct": round(100.0 * float(sub["is_high_v2"].mean()), 2) if n_s else np.nan,
            "Year2018_Share_Pct": round(100.0 * float((sub["pub_year"] == 2018).mean()), 2) if n_s else np.nan,
            "Mean_Log_FloatMV": round(float(np.log1p(sub["float_mv_rmb"].clip(lower=0)).mean()), 3) if n_s else np.nan,
            "Locked_Day0_Pct": round(100.0 * float((~sub["can_sell_day0"]).mean()), 2) if n_s else np.nan,
            "Mean_Text_Chars": round(float(sub.loc[sub["t09_pdf_parse_ok"], "clean_text_length"].mean()), 1) if (n_s and sub["t09_pdf_parse_ok"].any()) else np.nan,
            "Mean_Ex20_Pct": round(100.0 * float(sub["ex_20d"].mean()), 3) if n_s else np.nan,
            "Mean_Avoidable_Ex20_Pct": round(100.0 * float(sub["avoidable_ex_20d"].mean()), 3) if n_s else np.nan,
            "Avoidable_Tail15_Rate_Pct": round(100.0 * float((sub["avoidable_ex_20d"] <= -0.15).mean()), 2) if (n_s and sub["avoidable_ex_20d"].notna().any()) else np.nan,
        })
    df_funnel = pd.DataFrame(funnel_rows)
    df_funnel.to_csv(out_dir / "c3_selection_bias_and_attrition.csv", index=False)

    # Group-level coverage & attrition (by year, category, cap_quintile, v2_quintile, industry)
    grp_rows = []
    for gcol in ["pub_year", "primary_category", "cap_quintile", "v2_quintile", "industry_id_pit"]:
        for gval, g in df.groupby(gcol, sort=True):
            n_sel = int(g["t09_pdf_selected"].sum())
            n_dl = int(g["t09_has_pdf"].sum())
            n_ok = int(g["t09_pdf_parse_ok"].sum())
            n_old = int(g["legacy_t08_pdf_parse_ok"].sum())
            grp_rows.append({
                "Group_Type": gcol,
                "Group_Value": str(gval),
                "N_All": int(len(g)),
                "N_Material": int(g["is_material_risk"].sum()),
                "Legacy_T08_Parsed": n_old,
                "T09_Selected": n_sel,
                "T09_Downloaded": n_dl,
                "T09_Parse_OK": n_ok,
                "T09_Parse_Rate_of_Selected_Pct": round(100.0 * n_ok / max(n_sel, 1), 2) if n_sel else np.nan,
                "T09_Coverage_of_All_Pct": round(100.0 * n_ok / max(len(g), 1), 2),
                "T09_Material_Parse_Rate_Pct": round(
                    100.0 * float(g.loc[g["is_material_risk"], "t09_pdf_parse_ok"].mean()), 2
                ) if g["is_material_risk"].any() else np.nan,
            })
    df_grp = pd.DataFrame(grp_rows)
    df_grp.to_csv(out_dir / "c3_attrition_by_group.csv", index=False)

    return {
        "funnel": funnel_rows,
        "industry_count": int(df["industry_id_pit"].nunique()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-negative-target", type=int, default=600)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-interval", type=float, default=0.10, help="Global min seconds between HTTP requests")
    ap.add_argument("--max-new-downloads", type=int, default=2000)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = t09_out_dir("corpus")
    corp_dir = t09_data_dir("corpus")
    pdf_dir_t09 = t09_data_dir("raw", "risk_pdfs")
    pdf_dir_t08 = t08_data_dir("raw", "risk_pdfs")
    pdf_dir_t07 = t07_data_dir("raw", "cninfo_v2", "pdf")

    print("[TS-T09-C 1/4] Loading DEV risk events & attaching exact calendar label maturity...", flush=True)
    panel = load_v2_panel(panel_13y_path())
    cal_list = np.asarray(panel.cal_dates).astype(str).tolist()
    ev = pd.read_parquet(t08_out_dir("risk_research") / "h1_dev_risk_events_full.parquet")
    ev["pub_year"] = ev["pub_date"].astype(str).str[:4].astype(int)
    ev["legacy_t08_has_pdf"] = ev["has_pdf"].astype(bool)
    ev["legacy_t08_pdf_parse_ok"] = ev["pdf_parse_ok"].astype(bool)

    for h in (5, 10, 20, 60):
        raw_av, avoid_av = [], []
        for row in ev.itertuples(index=False):
            m = compute_exact_label_maturity(cal_list, int(row.t0), int(row.t_first_sell), horizon=h, sample_end_date=DEV_END)
            raw_av.append(m["label_available_at_raw"])
            avoid_av.append(m["label_available_at_avoid"])
        ev[f"label_available_at_ex{h}d"] = raw_av
        ev[f"label_available_at_avoid{h}d"] = avoid_av

    selected_ids, reason_map = _select_target_pdf_documents(ev, n_negative_target=args.n_negative_target, seed=42)
    ev["t09_pdf_selected"] = ev["document_id"].astype(str).isin(set(selected_ids))
    ev["t09_selection_reason"] = ev["document_id"].astype(str).map(lambda d: reason_map.get(d, "NOT_SELECTED"))

    print(
        f"  Selected {len(selected_ids)} target DEV PDFs: "
        f"material={sum(1 for v in reason_map.values() if v == 'ALL_MATERIAL_RISK')}, "
        f"legacy_nonmat={sum(1 for v in reason_map.values() if v == 'LEGACY_T08_CACHED_NONMATERIAL')}, "
        f"stratified_nonmat={sum(1 for v in reason_map.values() if v == 'STRATIFIED_PIT_NONMATERIAL_NEGATIVE')}",
        flush=True,
    )

    print("[TS-T09-C 2/4] Downloading missing Cninfo PDFs (reusing all T07/T08/T09 caches, polite rate limit)...", flush=True)
    sub_sel = ev[ev["t09_pdf_selected"]].copy().reset_index(drop=True)
    work_items = []
    for row in sub_sel.itertuples(index=False):
        did = str(row.document_id)
        safe_did = did.split(":")[-1].replace("/", "_").replace("\\", "_")
        code6 = str(row.stock_code).zfill(6)
        p_t07 = pdf_dir_t07 / code6 / f"{safe_did}.pdf"
        p_t08 = pdf_dir_t08 / code6 / f"{safe_did}.pdf"
        p_t09 = pdf_dir_t09 / code6 / f"{safe_did}.pdf"
        work_items.append((did, code6, str(row.source_url), p_t07, p_t08, p_t09))

    rate_lock = threading.Lock()
    last_req_ts = [0.0]
    dl_results: Dict[str, Dict[str, Any]] = {}
    n_cached = 0
    n_new_dl = 0
    n_fail_dl = 0

    with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
        futs = [pool.submit(_download_worker, it, rate_lock, last_req_ts, float(args.min_interval)) for it in work_items]
        for done_i, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            dl_results[res["document_id"]] = res
            if res["download_status"] == "CACHED":
                n_cached += 1
            elif res["download_status"] == "DOWNLOADED":
                n_new_dl += 1
            else:
                n_fail_dl += 1
            if done_i % 200 == 0 or done_i == len(work_items):
                print(
                    f"    [PDF Progress] {done_i}/{len(work_items)} | cached={n_cached} | newly_downloaded={n_new_dl} | failed={n_fail_dl} | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    print("[TS-T09-C 3/4] Parsing PDFs with reversible cleaning, offset maps & deterministic signals...", flush=True)
    parsed_jsonl_path = corp_dir / "dev_risk_pdfs_parsed.jsonl"
    meta_by_did: Dict[str, Dict[str, Any]] = {}
    parse_status_counts: Dict[str, int] = {}
    parse_method_counts: Dict[str, int] = {}

    with parsed_jsonl_path.open("w", encoding="utf-8") as fout:
        for row in sub_sel.itertuples(index=False):
            did = str(row.document_id)
            code6 = str(row.stock_code).zfill(6)
            dl = dl_results[did]
            pdf_p_str = dl["pdf_path"]
            if not pdf_p_str:
                parse_status_counts["DOWNLOAD_FAILED"] = parse_status_counts.get("DOWNLOAD_FAILED", 0) + 1
                meta_by_did[did] = {
                    "t09_has_pdf": False,
                    "t09_pdf_parse_ok": False,
                    "source_version": dl["source_version"],
                    "retrieved_at": dl["retrieved_at"],
                    "pdf_hash": "",
                    "text_hash": "",
                    "clean_text_hash": "",
                    "pdf_pages": 0,
                    "parse_status": "DOWNLOAD_FAILED",
                    "parse_method": "none",
                    "text_length": 0,
                    "clean_text_length": 0,
                    "token_length": 0,
                    "garbled_rate": np.nan,
                    "code_on_first_2_pages": False,
                    "table_indicator_count": 0,
                    "removed_header_lines": 0,
                    "joined_linebreaks": 0,
                    "t09_n_severe_body_hits": 0,
                    "t09_is_clean_boilerplate": False,
                    "t09_max_amount_rmb": np.nan,
                    "t09_evidence_quote": "",
                }
                continue

            parsed = _parse_pdf_with_fallback(Path(pdf_p_str), code6)
            st = parsed["parse_status"]
            pm = parsed["parse_method"]
            parse_status_counts[st] = parse_status_counts.get(st, 0) + 1
            parse_method_counts[pm] = parse_method_counts.get(pm, 0) + 1
            is_ok = st in ("OK", "OK_CODE_UNMATCHED_HEADER")
            clean_txt = parsed["clean_text"]
            raw_txt = parsed["raw_text"]
            sig = extract_risk_pdf_signals(clean_txt if is_ok else "", title=str(row.title)) if is_ok else {
                "n_severe_body_hits": 0, "is_clean_boilerplate": False, "max_amount_rmb": np.nan, "evidence_quote": ""
            }
            tok_len = _estimate_tokens(clean_txt)
            meta_by_did[did] = {
                "t09_has_pdf": True,
                "t09_pdf_parse_ok": is_ok,
                "source_version": dl["source_version"],
                "retrieved_at": dl["retrieved_at"],
                "pdf_hash": parsed["pdf_hash"],
                "text_hash": parsed.get("raw_text_hash", ""),
                "clean_text_hash": parsed.get("clean_text_hash", ""),
                "pdf_pages": int(parsed["pdf_pages"]),
                "parse_status": st,
                "parse_method": pm,
                "text_length": len(raw_txt),
                "clean_text_length": len(clean_txt),
                "token_length": tok_len,
                "garbled_rate": float(parsed["garbled_rate"]),
                "code_on_first_2_pages": bool(parsed["code_on_first_2_pages"]),
                "table_indicator_count": int(parsed["table_indicator_count"]),
                "removed_header_lines": int(parsed["removed_header_lines"]),
                "joined_linebreaks": int(parsed["joined_linebreaks"]),
                "t09_n_severe_body_hits": int(sig["n_severe_body_hits"]),
                "t09_is_clean_boilerplate": bool(sig["is_clean_boilerplate"]),
                "t09_max_amount_rmb": float(sig["max_amount_rmb"]) if np.isfinite(sig["max_amount_rmb"]) else np.nan,
                "t09_evidence_quote": str(sig["evidence_quote"])[:240],
            }
            if is_ok:
                rec_json = {
                    "document_id": did,
                    "security_id": str(row.security_id),
                    "stock_code": code6,
                    "announcement_title": str(row.title),
                    "announcement_category": str(row.primary_category),
                    "source_category": str(row.source_category),
                    "published_at": str(row.published_at),
                    "pub_date": str(row.pub_date),
                    "first_tradable_at": str(row.first_tradable_at),
                    "is_material_risk": bool(row.is_material_risk),
                    "t09_selection_reason": str(row.t09_selection_reason),
                    "pdf_path": pdf_p_str,
                    "pdf_hash": parsed["pdf_hash"],
                    "raw_text_hash": parsed["raw_text_hash"],
                    "clean_text_hash": parsed["clean_text_hash"],
                    "pdf_pages": int(parsed["pdf_pages"]),
                    "parse_status": st,
                    "parse_method": pm,
                    "token_length": tok_len,
                    "raw_text": raw_txt,
                    "clean_text": clean_txt,
                    "clean_to_raw": parsed["clean_to_raw"],
                }
                fout.write(json.dumps(rec_json, ensure_ascii=False) + "\n")

    # Merge all C2 metadata onto master 4,256 DEV dataframe
    defaults = {
        "t09_has_pdf": False, "t09_pdf_parse_ok": False, "source_version": "METADATA_ONLY",
        "retrieved_at": "", "pdf_hash": "", "text_hash": "", "clean_text_hash": "",
        "pdf_pages": 0, "parse_status": "NOT_REQUESTED", "parse_method": "none",
        "text_length": 0, "clean_text_length": 0, "token_length": 0, "garbled_rate": np.nan,
        "code_on_first_2_pages": False, "table_indicator_count": 0,
        "removed_header_lines": 0, "joined_linebreaks": 0,
        "t09_n_severe_body_hits": 0, "t09_is_clean_boilerplate": False,
        "t09_max_amount_rmb": np.nan, "t09_evidence_quote": "",
    }
    for col, dval in defaults.items():
        ev[col] = ev["document_id"].astype(str).map(lambda d: meta_by_did.get(d, {}).get(col, dval))

    ev["t09_amount_to_mv_ratio"] = np.where(
        ev["t09_max_amount_rmb"].notna() & ev["float_mv_rmb"].notna() & (ev["float_mv_rmb"] > 0),
        ev["t09_max_amount_rmb"] / ev["float_mv_rmb"],
        np.nan,
    )
    ev["t09_severity_pdf_enriched"] = [
        compute_causal_risk_severity(
            r.title_base_weight,
            r.novelty_status,
            n_severe_body_hits=int(r.t09_n_severe_body_hits),
            is_clean_boilerplate=bool(r.t09_is_clean_boilerplate),
            amount_to_mv_ratio=r.t09_amount_to_mv_ratio if np.isfinite(r.t09_amount_to_mv_ratio) else None,
            has_pdf=bool(r.t09_pdf_parse_ok),
        )
        for r in ev.itertuples(index=False)
    ]

    ev = _assign_duplicate_and_event_groups(ev)
    master_path = corp_dir / "dev_risk_corpus_master.parquet"
    ev.to_parquet(master_path, index=False)

    print("[TS-T09-C 4/4] Computing C3 selection-bias & attrition audit across years/industries/caps/V2...", flush=True)
    attr_res = build_selection_bias_audit(ev, panel, out_dir)

    ok_sub = ev[ev["t09_pdf_parse_ok"]]
    mat_sub = ev[ev["is_material_risk"]]
    nonmat_sel = ev[(~ev["is_material_risk"]) & ev["t09_pdf_selected"]]

    quality_summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY (ZERO 2022-2026 touched)",
        "total_dev_csi500_events": int(len(ev)),
        "total_material_events": int(len(mat_sub)),
        "target_pdfs_selected": int(len(sub_sel)),
        "reused_cached_pdfs": int(n_cached),
        "newly_downloaded_pdfs": int(n_new_dl),
        "download_failed_pdfs": int(n_fail_dl),
        "parse_status_counts": parse_status_counts,
        "parse_method_counts": parse_method_counts,
        "total_parse_ok": int(len(ok_sub)),
        "material_parse_ok": int(mat_sub["t09_pdf_parse_ok"].sum()),
        "material_parse_ok_rate_pct": round(100.0 * float(mat_sub["t09_pdf_parse_ok"].mean()), 2),
        "nonmaterial_selected_parse_ok": int(nonmat_sel["t09_pdf_parse_ok"].sum()),
        "nonmaterial_parse_ok_rate_pct": round(100.0 * float(nonmat_sel["t09_pdf_parse_ok"].mean()), 2) if len(nonmat_sel) else 0.0,
        "exact_or_multichannel_dup_events": int(ev["is_exact_or_multichannel_dup"].sum()),
        "unique_event_groups": int(ev["event_group_id"].nunique()),
        "token_length_stats_parse_ok": {
            "median": int(ok_sub["token_length"].median()) if len(ok_sub) else 0,
            "mean": round(float(ok_sub["token_length"].mean()), 1) if len(ok_sub) else 0.0,
            "p90": int(ok_sub["token_length"].quantile(0.90)) if len(ok_sub) else 0,
            "p95": int(ok_sub["token_length"].quantile(0.95)) if len(ok_sub) else 0,
            "max": int(ok_sub["token_length"].max()) if len(ok_sub) else 0,
            "gt_2048_tokens_count": int((ok_sub["token_length"] > 2048).sum()) if len(ok_sub) else 0,
            "gt_2048_tokens_pct": round(100.0 * float((ok_sub["token_length"] > 2048).mean()), 2) if len(ok_sub) else 0.0,
        },
        "ocr_local_engine_available": False,
        "ocr_note": "No local OCR binary (pytesseract/rapidocr) installed; true image/scan PDFs explicitly flagged as SCAN_OR_IMAGE_PDF and audited in C3 attrition.",
        "attrition_funnel": attr_res["funnel"],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "c2_pdf_quality_summary.json").write_text(
        json.dumps(quality_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== TS-T09-C2 Quality Summary ===")
    print(json.dumps({k: v for k, v in quality_summary.items() if k != "attrition_funnel"}, ensure_ascii=False, indent=2))
    print("\n=== TS-T09-C3 Attrition Funnel ===")
    print(pd.DataFrame(attr_res["funnel"])[
        ["Stage", "N_Events", "Share_of_All_Pct", "Material_Share_Pct", "HighV2_Share_Pct", "Year2018_Share_Pct", "Locked_Day0_Pct", "Avoidable_Tail15_Rate_Pct"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
