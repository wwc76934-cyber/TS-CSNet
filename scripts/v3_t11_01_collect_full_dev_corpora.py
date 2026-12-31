"""TS-T11-01: Full-DEV (2013-2021) Dual-Track Corpus Collector (Stream-Parse-and-Evict, Resumable).

Collects and parses 100% of historical dynamic CSI 500 DEV corpora across our 2 Primary Routes + Open B5:
  1. Primary Route 1 (Annual Report MD&A Directional Lazy Prices, 100% SSE+SZSE):
     - All ~5,073 unique Annual Report PDFs (report_year 2013-2020) -> ~3,995 consecutive (t-1, t) YoY pairs
       disclosed across 2015-2021 (covering 100% of 2016-2021 Walk-Forward + 2015 warmup!).
     - Stream-parses MD&A + Outlook in memory from HTTP bytes (reusing T10 cached PDFs) and records `pdf_hash`,
       keeping disk footprint < 250 MB instead of 12+ GB!
  2. Primary Route 2 (SZSE Investor Relations Monthly-Deduplicated PIT Chains, 2014-2021):
     - Full format recovery across `.PDF` + `.DOCX` (OOXML) + legacy `.DOC` (pure-Python OLE2 UTF-16LE)!
     - Applies TS-T10 Case-4-remediated `extract_ir_qa_boilerplate_stripped` to strip front-loaded corporate history.
     - Monthly firm-level deduplication (`YYYY-MM`, keeping latest substantive attachment) eliminates same-week
       redundant broker visits while preserving 100% of monthly firm trajectories across all ~540 SZSE CSI 500 stocks.
  3. Open B5 Supplement (0.00 CU): All dynamic CSI 500 Equity Incentive Plan Drafts (2013-2021).

STRICT GOVERNANCE: `pub_date <= 2021-12-31` hard enforced. ZERO 2022-2026 data touched!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.paths import panel_13y_path, t10_data_dir, t11_data_dir, t11_out_dir
from tscs_alpha.v3.text_data.cninfo import UA
from tscs_alpha.v3.text_sources import (
    compute_lazy_prices_yoy_diff,
    extract_ir_qa_boilerplate_stripped,
    extract_mda_from_bytes,
    parse_equity_incentive_rules,
    parse_ir_activity_record,
    parse_pdf_safe,
)

DEV_END = "2021-12-31"


def _load_dyn_csi500_years(panel) -> Dict[int, Set[str]]:
    all_codes = [str(c) for c in panel.stock_codes]
    yr_m: Dict[int, Set[str]] = {y: set() for y in range(2013, 2022)}
    for k in range(len(panel.signal_dates)):
        yr = int(str(panel.signal_dates[k])[:4])
        if yr in yr_m:
            for sid in panel.member_idx[k, np.where(panel.valid_mask[k])[0]]:
                yr_m[yr].add(all_codes[int(sid)])
    return yr_m


def _fetch_bytes(url: str, timeout: float = 30.0) -> bytes:
    sess = requests.Session()
    sess.headers.update(UA)
    for att in range(3):
        try:
            r = sess.get(url, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 200:
                return r.content
        except Exception:
            pass
        time.sleep(0.4 * (att + 1))
    return b""


def _collect_track1_full_dev_mda(yr_members: Dict[int, Set[str]], corp_dir: Path) -> Dict[str, Any]:
    """Stream-download & parse ALL ~5,073 dynamic CSI 500 Annual Reports (2013-2020) -> ~3,995 YoY MD&A pairs."""
    t0 = time.time()
    idx_path = t10_data_dir("index") / "s3_cninfo_annual_report_2013_2021.parquet"
    t10_ar_raw = t10_data_dir("raw", "ar_pdfs")
    df_ar = pd.read_parquet(idx_path)

    ar = df_ar[
        (~df_ar["title"].str.contains("摘要|英文|更正|补充|取消|修订|审计|社会责任|内部控制|半年度|季度", na=False))
        & (df_ar["title"].str.contains("年度报告", na=False))
        & (df_ar["adjunct_type"].astype(str).str.upper() == "PDF")
        & (df_ar["pub_date"] <= DEV_END)
    ].copy()
    ar["report_year"] = ar["title"].str.extract(r"(201\d|2020)年?年度报告")[0].astype(float)
    ar = ar[ar["report_year"].isin(range(2013, 2021))].copy()
    ar["report_year"] = ar["report_year"].astype(int)
    # Keep earliest (original, non-restated!) filing per (security_id, report_year)
    ar = ar.sort_values("published_at").drop_duplicates(subset=["security_id", "report_year"], keep="first")

    ar_by_fy = {(str(r.security_id), int(r.report_year)): r._asdict() for r in ar.itertuples(index=False)}
    target_pairs = []
    needed_docs: Dict[str, Dict[str, Any]] = {}
    for (fid, ry), rc in sorted(ar_by_fy.items()):
        if ry >= 2014 and (fid, ry - 1) in ar_by_fy and fid in yr_members.get(int(rc["pub_year"]), set()):
            rp = ar_by_fy[(fid, ry - 1)]
            target_pairs.append((fid, ry, rp, rc))
            needed_docs[str(rp["document_id"])] = rp
            needed_docs[str(rc["document_id"])] = rc

    print(f"[Track 1 MD&A] Target consecutive pairs (2014-2020 -> pub 2015-2021): {len(target_pairs)} | unique AR PDFs: {len(needed_docs)}", flush=True)

    # Resumable JSONL cache of extracted MD&A sections
    sec_jsonl = corp_dir / "ar_mda_sections_2013_2020.jsonl"
    parsed_cache: Dict[str, Dict[str, Any]] = {}
    if sec_jsonl.exists():
        with sec_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        o = json.loads(ln)
                        parsed_cache[str(o["document_id"])] = o
                    except Exception:
                        pass

    todo = [d for did, d in needed_docs.items() if did not in parsed_cache]
    print(f"  AR MD&A cache hit={len(parsed_cache)} | todo={len(todo)} (stream-parse-and-evict, 12 workers)...", flush=True)

    def _work_ar(rec: Dict[str, Any]) -> Dict[str, Any]:
        did = str(rec["document_id"])
        aid = str(rec["announcement_id"])
        local_p = t10_ar_raw / f"{aid}.pdf"
        if local_p.exists() and local_p.stat().st_size > 200:
            raw_b = local_p.read_bytes()
        else:
            raw_b = _fetch_bytes(str(rec["source_url"]), timeout=35.0)
        if not raw_b:
            return {"document_id": did, "parse_status": "DOWNLOAD_FAIL", "mda_text": "", "outlook_text": "", "mda_tokens": 0}
        res = extract_mda_from_bytes(raw_b)
        res["document_id"] = did
        res["pdf_hash"] = hashlib.sha256(raw_b).hexdigest()
        res["pdf_bytes"] = len(raw_b)
        return res

    if todo:
        n_done, n_ok = 0, 0
        with sec_jsonl.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=12) as pool:
                futs = [pool.submit(_work_ar, r) for r in todo]
                for fut in as_completed(futs):
                    res = fut.result()
                    did = str(res["document_id"])
                    parsed_cache[did] = res
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    n_done += 1
                    if res.get("parse_status") == "PARSE_OK":
                        n_ok += 1
                    if n_done % 250 == 0 or n_done == len(todo):
                        fout.flush()
                        print(f"    AR MD&A parsed {n_done}/{len(todo)} (ok={n_ok}, {time.time()-t0:.0f}s)", flush=True)

    # Build consecutive YoY MD&A diff pairs!
    yoy_recs = []
    for fid, ry, rp, rc in target_pairs:
        mp = parsed_cache.get(str(rp["document_id"]), {})
        mc = parsed_cache.get(str(rc["document_id"]), {})
        if mp.get("parse_status") == "PARSE_OK" and mc.get("parse_status") == "PARSE_OK" and mp.get("mda_tokens", 0) >= 250 and mc.get("mda_tokens", 0) >= 250:
            diff = compute_lazy_prices_yoy_diff(str(mp["mda_text"]), str(mc["mda_text"]))
            if len(str(diff.get("novel_excerpt", ""))) >= 80:
                yoy_recs.append({
                    "pair_id": f"mda:{fid}:{ry}",
                    "security_id": fid,
                    "stock_code": str(rc["stock_code"]),
                    "exchange": str(rc["exchange"]),
                    "report_year": int(ry),
                    "pub_date": str(rc["pub_date"]),
                    "published_at": str(rc["published_at"]),
                    "pub_year": int(rc["pub_year"]),
                    "prev_document_id": str(rp["document_id"]),
                    "curr_document_id": str(rc["document_id"]),
                    "prev_pdf_hash": str(mp.get("pdf_hash", "")),
                    "curr_pdf_hash": str(mc.get("pdf_hash", "")),
                    "prev_mda_tokens": int(mp["mda_tokens"]),
                    "curr_mda_tokens": int(mc["mda_tokens"]),
                    "curr_outlook_tokens": int(mc.get("outlook_tokens", 0)),
                    "top5_customer_status": str(mc.get("top5_customer_disclosure_status", "UNKNOWN")),
                    "curr_outlook_text": str(mc.get("outlook_text", ""))[:1200],
                    **diff,
                })

    yoy_recs.sort(key=lambda x: (str(x["pub_date"]), str(x["pair_id"])))
    pairs_jsonl = corp_dir / "t11_full_dev_mda_yoy_pairs.jsonl"
    with pairs_jsonl.open("w", encoding="utf-8") as f:
        for rec in yoy_recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    df_meta = pd.DataFrame([{k: v for k, v in x.items() if k not in ("novel_excerpt", "deleted_excerpt", "curr_outlook_text")} for x in yoy_recs])
    df_meta.to_parquet(corp_dir / "t11_full_dev_mda_meta.parquet", index=False)

    st = {
        "n_target_pairs": len(target_pairs),
        "n_unique_pdfs_needed": len(needed_docs),
        "n_pdfs_parse_ok": int(sum(1 for v in parsed_cache.values() if v.get("parse_status") == "PARSE_OK")),
        "n_valid_yoy_pairs": len(yoy_recs),
        "sh_pairs": int(sum(1 for x in yoy_recs if x["exchange"] == "SH")),
        "sz_pairs": int(sum(1 for x in yoy_recs if x["exchange"] == "SZ")),
        "wf_2016_2021_pairs": int(sum(1 for x in yoy_recs if int(x["pub_year"]) >= 2016)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"  [Track 1 DONE] {json.dumps(st)}", flush=True)
    return st


def _collect_track2_full_dev_ir(yr_members: Dict[int, Set[str]], corp_dir: Path) -> Dict[str, Any]:
    """Collect & parse ALL monthly-deduplicated dynamic CSI 500 IR records (2014-2021, .PDF+.DOCX+.DOC!)."""
    t0 = time.time()
    idx_path = t10_data_dir("index") / "s1_cninfo_ir_relation_2013_2021.parquet"
    t10_ir_raw = t10_data_dir("raw", "ir_pdfs")
    df_ir = pd.read_parquet(idx_path)

    ir = df_ir[
        (df_ir["pub_date"] >= "2014-01-01")
        & (df_ir["pub_date"] <= DEV_END)
        & (df_ir["adjunct_type"].astype(str).str.upper().isin(["PDF", "DOCX", "DOC"]))
    ].copy()
    ir["in_dyn"] = [str(r.security_id) in yr_members.get(int(r.pub_year), set()) for r in ir.itertuples(index=False)]
    # Keep all dynamic CSI 500 events (plus 2014 records of any future CSI 500 firm as strictly PIT history anchor!)
    dyn_firms_15_21 = set(ir[(ir["in_dyn"]) & (ir["pub_year"] >= 2015)]["security_id"].astype(str))
    ir_sel = ir[(ir["in_dyn"]) | ((ir["pub_year"] == 2014) & (ir["security_id"].isin(dyn_firms_15_21)))].copy()

    # Monthly deduplication per firm (`YYYY-MM`), preferring PDF/DOCX over legacy DOC within the same month, then latest date!
    ir_sel["ym"] = ir_sel["pub_date"].astype(str).str[:7]
    ir_sel["fmt_prio"] = ir_sel["adjunct_type"].astype(str).str.upper().map({"PDF": 3, "DOCX": 2, "DOC": 1}).fillna(0)
    ir_sel = ir_sel.sort_values(["security_id", "ym", "fmt_prio", "published_at"]).drop_duplicates(
        subset=["security_id", "ym"], keep="last"
    ).sort_values(["published_at", "document_id"]).reset_index(drop=True)

    print(f"[Track 2 IR] Monthly-deduped dynamic CSI500 IR targets (2014-2021): {len(ir_sel)} across {ir_sel['security_id'].nunique()} firms | formats={ir_sel['adjunct_type'].value_counts().to_dict()}", flush=True)

    ir_jsonl = corp_dir / "t11_full_dev_ir_parsed.jsonl"
    parsed_cache: Dict[str, Dict[str, Any]] = {}
    if ir_jsonl.exists():
        with ir_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        o = json.loads(ln)
                        parsed_cache[str(o["document_id"])] = o
                    except Exception:
                        pass

    todo = [r for r in ir_sel.to_dict(orient="records") if str(r["document_id"]) not in parsed_cache]
    print(f"  IR cache hit={len(parsed_cache)} | todo={len(todo)} (PDF+DOCX+DOC + Case-4 boilerplate strip, 12 workers)...", flush=True)

    def _work_ir(r: Dict[str, Any]) -> Dict[str, Any]:
        did = str(r["document_id"])
        aid = str(r["announcement_id"])
        ext = str(r.get("adjunct_type") or "PDF").lower()
        local_p = t10_ir_raw / f"{aid}.{ext}"
        tmp_p = None
        try:
            if local_p.exists() and local_p.stat().st_size > 200:
                use_p = local_p
            else:
                raw_b = _fetch_bytes(str(r["source_url"]), timeout=25.0)
                if not raw_b:
                    return {**r, "parse_status": "DOWNLOAD_FAIL", "clean_excerpt": "", "token_length": 0}
                fd = tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False)
                fd.write(raw_b)
                fd.close()
                tmp_p = Path(fd.name)
                use_p = tmp_p
            pq = parse_pdf_safe(use_p, expected_code6=str(r["stock_code"]))
            if pq["parse_status"] == "PARSE_OK":
                sig = parse_ir_activity_record(pq["clean_text"], str(r["title"]), str(r["pub_date"]))
                clean_ex = extract_ir_qa_boilerplate_stripped(pq["clean_text"], max_chars=2400)
                return {
                    **r,
                    **{k: v for k, v in pq.items() if k not in ("raw_text", "clean_text", "clean_to_raw")},
                    **sig,
                    "clean_excerpt": clean_ex,
                    "excerpt_chars": len(clean_ex),
                }
            return {
                **r,
                **{k: v for k, v in pq.items() if k not in ("raw_text", "clean_text", "clean_to_raw")},
                "clean_excerpt": "",
                "excerpt_chars": 0,
            }
        finally:
            if tmp_p is not None and tmp_p.exists():
                try:
                    tmp_p.unlink()
                except Exception:
                    pass

    if todo:
        n_done, n_ok = 0, 0
        with ir_jsonl.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=12) as pool:
                futs = [pool.submit(_work_ir, r) for r in todo]
                for fut in as_completed(futs):
                    res = fut.result()
                    parsed_cache[str(res["document_id"])] = res
                    fout.write(json.dumps(res, ensure_ascii=False, default=str) + "\n")
                    n_done += 1
                    if res.get("parse_status") == "PARSE_OK":
                        n_ok += 1
                    if n_done % 400 == 0 or n_done == len(todo):
                        fout.flush()
                        print(f"    IR parsed {n_done}/{len(todo)} (ok={n_ok}, {time.time()-t0:.0f}s)", flush=True)

    df_ir_meta = pd.DataFrame([{k: v for k, v in x.items() if k != "clean_excerpt"} for x in parsed_cache.values()])
    df_ir_meta.to_parquet(corp_dir / "t11_full_dev_ir_meta.parquet", index=False)
    ok_df = df_ir_meta[df_ir_meta["parse_status"] == "PARSE_OK"]
    st = {
        "n_target_ir": len(ir_sel),
        "n_parse_ok": int(len(ok_df)),
        "parse_ok_rate_pct": round(100.0 * len(ok_df) / max(len(df_ir_meta), 1), 2),
        "unique_firms": int(ok_df["security_id"].nunique()) if len(ok_df) else 0,
        "parse_methods": ok_df["parse_method"].value_counts().to_dict() if len(ok_df) else {},
        "by_year": {str(k): int(v) for k, v in ok_df["pub_year"].value_counts().sort_index().items()} if len(ok_df) else {},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"  [Track 2 DONE] {json.dumps(st)}", flush=True)
    return st


def _collect_track3_equity_incentives(yr_members: Dict[int, Set[str]], corp_dir: Path) -> Dict[str, Any]:
    """Collect & deterministically parse ALL dynamic CSI 500 Equity Incentive Plan Drafts (2013-2021, 0.00 CU!)."""
    t0 = time.time()
    idx_path = t10_data_dir("index") / "s5_cninfo_equity_incentive_2013_2021.parquet"
    t10_eq_raw = t10_data_dir("raw", "eq_pdfs")
    df_eq = pd.read_parquet(idx_path)
    eq = df_eq[
        (df_eq["pub_date"] <= DEV_END)
        & (df_eq["adjunct_type"].astype(str).str.upper() == "PDF")
        & (df_eq["title"].str.contains("草案", na=False))
        & (~df_eq["title"].str.contains("摘要|意见|自查|名单|修订|管理办法|核查", na=False))
    ].copy()
    eq = eq[[str(r.security_id) in yr_members.get(int(r.pub_year), set()) for r in eq.itertuples(index=False)]].copy()
    eq = eq.sort_values("published_at").drop_duplicates(subset=["security_id", "pub_date"], keep="first").reset_index(drop=True)
    print(f"[Track 3 S5 Equity Incentives] Target dynamic CSI500 drafts (2013-2021): {len(eq)}", flush=True)

    def _work_eq(r: Dict[str, Any]) -> Dict[str, Any]:
        aid = str(r["announcement_id"])
        local_p = t10_eq_raw / f"{aid}.pdf"
        tmp_p = None
        try:
            if local_p.exists() and local_p.stat().st_size > 200:
                use_p = local_p
            else:
                raw_b = _fetch_bytes(str(r["source_url"]), timeout=25.0)
                if not raw_b:
                    return {**r, "parse_status": "DOWNLOAD_FAIL"}
                fd = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
                fd.write(raw_b)
                fd.close()
                tmp_p = Path(fd.name)
                use_p = tmp_p
            pq = parse_pdf_safe(use_p, expected_code6=str(r["stock_code"]))
            sig = parse_equity_incentive_rules(str(r["title"]), pq["clean_text"]) if pq["parse_status"] == "PARSE_OK" else {}
            return {**r, **{k: v for k, v in pq.items() if k not in ("raw_text", "clean_text", "clean_to_raw")}, **sig}
        finally:
            if tmp_p is not None and tmp_p.exists():
                try:
                    tmp_p.unlink()
                except Exception:
                    pass

    rows = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        for res in pool.map(_work_eq, eq.to_dict(orient="records")):
            rows.append(res)
    df_out = pd.DataFrame(rows)
    df_out.to_parquet(corp_dir / "t11_full_dev_equity_incentives.parquet", index=False)
    ok = df_out[df_out["parse_status"] == "PARSE_OK"]
    st = {
        "n_target_eq": len(eq),
        "n_parse_ok": int(len(ok)),
        "pct_with_kpi": round(100.0 * float((ok["n_kpi_growth_hurdles"] > 0).mean()), 2) if len(ok) else 0.0,
        "median_max_kpi_pct": float(ok["max_kpi_growth_pct"].dropna().median()) if len(ok) and ok["max_kpi_growth_pct"].notna().any() else None,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"  [Track 3 DONE] {json.dumps(st)}", flush=True)
    return st


def main() -> None:
    t0 = time.time()
    corp_dir = t11_data_dir("corpus")
    out_dir = t11_out_dir("collection")
    panel = load_v2_panel(panel_13y_path())
    yr_members = _load_dyn_csi500_years(panel)

    st_eq = _collect_track3_equity_incentives(yr_members, corp_dir)
    st_ir = _collect_track2_full_dev_ir(yr_members, corp_dir)
    st_mda = _collect_track1_full_dev_mda(yr_members, corp_dir)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY",
        "track1_mda": st_mda,
        "track2_ir": st_ir,
        "track3_equity_incentives": st_eq,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "t11_full_dev_collection_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== TS-T11-01 FULL-DEV COLLECTION COMPLETE ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
