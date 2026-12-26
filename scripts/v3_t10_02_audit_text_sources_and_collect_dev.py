"""TS-T10-B & C: Comprehensive A-Share High-Value Text Source Audit & Real DEV Corpus Collection (2013-2021).

Audits ALL 4 priority tiers + Open B5 Equity Incentive discovery on the exact historical dynamic CSI 500
DEV universe (2013-2021; ZERO 2022-2026 touched!):
  S1 (B1 Primary): CNINFO Investor Relations Activity Records (`tabName="relation"`, `投资者关系活动记录表`)
  S2 (B2 Primary): CNINFO Operating & Business Events (`category_rcjy_szsh`: Contracts, Bids, Capacity, Sales Flash)
  S3 (B3 Primary): CNINFO Annual & Semi-Annual Reports (`category_ndbg_szsh` + `category_bndbg_szsh` -> YoY MD&A!)
  S4 (B1 SSE Supplement): CNINFO Earnings Briefings (`searchkey="业绩说明会"`)
  S5 (B5 Open Discovery): CNINFO Equity Incentive Plans (`searchkey="股权激励计划"`, legally binding KPI hurdles!)
  S6-S9 (External Probed): EastMoney `RPT_ORG_SURVEYNEW`, EastMoney Research Reports, SZSE EasyIR, SSE e-Interaction.

Then downloads & parses real, PIT-stratified DEV PDF corpora (`data/text_t10/`):
  * ~520 DEV Investor Relations PDFs (prioritizing multi-period firm chains >= 2 records for Pilot A & Pilot B!)
  * ~240 paired Annual Report PDFs (120 consecutive YoY firm-year pairs `(t-1, t)` across SSE & SZSE for Pilot C *Lazy Prices* MD&A!)
  * ~220 DEV Operating Event PDFs (Contracts, Bids, Capacity, Commercialization across SSE & SZSE!)
  * ~80 DEV Equity Incentive Plan Draft PDFs (validating Open B5 forward KPI extraction!)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.paths import panel_13y_path, t07_data_dir, t10_data_dir, t10_out_dir
from tscs_alpha.v3.text_data.cninfo import STATIC, UA
from tscs_alpha.v3.text_sources import (
    CninfoMultiSourceAdapter,
    compute_lazy_prices_yoy_diff,
    extract_mda_and_supply_chain,
    parse_equity_incentive_rules,
    parse_ir_activity_record,
    parse_operating_event_rules,
    parse_pdf_safe,
)

DEV_START = "2013-01-01"
DEV_END = "2021-12-31"
DEV_YEARS = list(range(2013, 2022))


def _load_dynamic_csi500_dev_universe(panel) -> Tuple[pd.DataFrame, Dict[int, Set[str]], Dict[str, Dict[str, Any]]]:
    """Extract exact historical dynamic CSI 500 membership per year (2013-2021) + exchange/size/industry metadata."""
    all_codes = [str(c) for c in panel.stock_codes]  # e.g. 'sh.600000' or 'sz.000001'
    yr_members: Dict[int, Set[str]] = {y: set() for y in DEV_YEARS}
    stock_meta: Dict[str, Dict[str, Any]] = {}

    for k in range(len(panel.signal_dates)):
        ds = str(panel.signal_dates[k])
        yr = int(ds[:4])
        if yr not in yr_members:
            continue
        vm = panel.valid_mask[k]
        slots = np.where(vm)[0]
        sids = panel.member_idx[k, slots]
        fmvs = panel.raw_float_mv[k, slots]
        inds = panel.industry_id[k, slots]
        for sid, fmv, ind in zip(sids, fmvs, inds):
            sec_id = all_codes[int(sid)]
            yr_members[yr].add(sec_id)
            m = stock_meta.setdefault(sec_id, {
                "security_id": sec_id,
                "exchange": sec_id.split(".")[0].upper(),
                "stock_code": sec_id.split(".")[1],
                "sid": int(sid),
                "years_in_csi500": set(),
                "fmv_list": [],
                "industry_id": int(ind),
            })
            m["years_in_csi500"].add(yr)
            if np.isfinite(fmv) and fmv > 0:
                m["fmv_list"].append(float(fmv))

    rows = []
    for sec_id, m in sorted(stock_meta.items()):
        yrs = sorted(m["years_in_csi500"])
        rows.append({
            "security_id": sec_id,
            "exchange": m["exchange"],
            "stock_code": m["stock_code"],
            "sid": m["sid"],
            "n_years_dev": len(yrs),
            "first_yr_dev": yrs[0],
            "last_yr_dev": yrs[-1],
            "exited_before_2021": yrs[-1] < 2021,
            "median_float_mv": float(np.median(m["fmv_list"])) if m["fmv_list"] else np.nan,
            "industry_id": m["industry_id"],
        })
    df_u = pd.DataFrame(rows)
    return df_u, yr_members, stock_meta


def _collect_source_index(
    client: CninfoMultiSourceAdapter,
    df_u: pd.DataFrame,
    org_map: Dict[str, str],
    org_cache: Path,
    source_key: str,
    tab_name: str,
    category: str,
    searchkey: str,
    exchanges: Sequence[str],
    out_parquet: Path,
    batch_size: int = 15,
    max_workers: int = 6,
) -> pd.DataFrame:
    """Resumable, cached, parallel multi-batch full DEV (2013-2021) CNINFO index collector across all dynamic CSI 500 stocks."""
    if out_parquet.exists():
        df_old = pd.read_parquet(out_parquet)
        if len(df_old) > 0:
            print(f"  [CACHE HIT] {source_key}: {len(df_old)} records loaded from {out_parquet.name}", flush=True)
            return df_old

    all_recs: Dict[str, Dict[str, Any]] = {}
    meta_stats = {"batches": 0, "reported_sum": 0, "bisected_batches": 0, "incomplete_batches": 0}
    t_src = time.time()

    # Resolve any missing orgIds once up front
    for r in df_u.itertuples(index=False):
        c6 = str(r.stock_code)
        if c6 not in org_map:
            client.resolve_org_id(c6, org_cache)

    def _run_one_batch(ex: str, batch: List[Tuple[str, str]]):
        w = CninfoMultiSourceAdapter(sleep=0.06, timeout=25.0, max_retry=5)
        w._org = org_map
        return w.fetch_batch(
            batch, ex, DEV_START, DEV_END, source_key=source_key,
            tab_name=tab_name, category=category, searchkey=searchkey,
        )

    for ex in exchanges:
        sub_u = df_u[df_u["exchange"] == ex]
        pairs = [(str(r.stock_code), org_map[str(r.stock_code)]) for r in sub_u.itertuples(index=False) if str(r.stock_code) in org_map]
        batches = [pairs[i : i + batch_size] for i in range(0, len(pairs), batch_size)]
        print(f"  [INDEX {source_key} | {ex}] querying {len(pairs)} stocks in {len(batches)} batches (workers={max_workers})...", flush=True)
        done_b = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_one_batch, ex, b) for b in batches]
            for fut in as_completed(futs):
                recs, st = fut.result()
                done_b += 1
                meta_stats["batches"] += 1
                meta_stats["reported_sum"] += int(st["reported_total"])
                if st["bisected"]:
                    meta_stats["bisected_batches"] += 1
                if not st["complete"]:
                    meta_stats["incomplete_batches"] += 1
                for rec in recs:
                    all_recs[rec["document_id"]] = rec
                if done_b % 10 == 0 or done_b == len(batches):
                    print(f"    {source_key} {ex}: {done_b}/{len(batches)} batches -> {len(all_recs)} unique docs ({time.time()-t_src:.0f}s)", flush=True)

    df = pd.DataFrame(list(all_recs.values()))
    if len(df):
        df = df[(df["pub_date"] >= DEV_START) & (df["pub_date"] <= DEV_END)].copy()
        df = df.sort_values(["published_at", "document_id"]).reset_index(drop=True)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)
    out_parquet.with_suffix(".manifest.json").write_text(
        json.dumps({"source_key": source_key, "n_unique_dev": len(df), "stats": meta_stats}, indent=2),
        encoding="utf-8",
    )
    return df


def _audit_source_coverage(
    source_key: str,
    availability_status: str,
    df: pd.DataFrame,
    df_u: pd.DataFrame,
    yr_members: Dict[int, Set[str]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute complete TS-T10-B6 coverage, exchange/size/industry/exit bias & chain-continuity metrics."""
    if df is None or len(df) == 0:
        return {"source_key": source_key, "status": availability_status, "total_dev_docs": 0}, []

    u_map = df_u.set_index("security_id")
    df_m = df.copy()
    df_m["in_dyn_csi500_yr"] = [
        (str(r.security_id) in yr_members.get(int(r.pub_year), set())) for r in df_m.itertuples(index=False)
    ]
    df_dyn = df_m[df_m["in_dyn_csi500_yr"]].copy()

    yr_rows = []
    dyn_cov_rates = []
    for y in DEV_YEARS:
        mem_y = yr_members[y]
        mem_sz = {s for s in mem_y if s.startswith("sz.")}
        mem_sh = {s for s in mem_y if s.startswith("sh.")}
        sub_y = df_dyn[df_dyn["pub_year"] == y]
        firms_y = set(sub_y["security_id"].astype(str))
        cov_all = len(firms_y) / max(len(mem_y), 1)
        cov_sz = len(firms_y & mem_sz) / max(len(mem_sz), 1)
        cov_sh = len(firms_y & mem_sh) / max(len(mem_sh), 1)
        dyn_cov_rates.append(cov_all)
        yr_rows.append({
            "source_key": source_key, "year": y, "n_docs_dyn_csi500": len(sub_y),
            "n_firms_dyn": len(firms_y), "n_csi500_universe": len(mem_y),
            "cov_all_pct": round(100.0 * cov_all, 2),
            "cov_szse_pct": round(100.0 * cov_sz, 2),
            "cov_sse_pct": round(100.0 * cov_sh, 2),
        })

    # Firm continuity (fraction of docs with at least 1 prior doc from SAME firm in DEV!)
    df_dyn_s = df_dyn.sort_values(["security_id", "published_at", "document_id"])
    prior_cnt = df_dyn_s.groupby("security_id").cumcount()
    has_prior_rate = float((prior_cnt >= 1).mean()) if len(df_dyn_s) else 0.0
    firms_ge2 = int((df_dyn_s.groupby("security_id").size() >= 2).sum())

    # Exchange, Size, Exited-firm & Title-duplicate diagnostics
    firms_covered = set(df_dyn["security_id"].astype(str))
    df_u_tmp = df_u.copy()
    df_u_tmp["covered"] = df_u_tmp["security_id"].isin(firms_covered)
    med_mv = float(df_u_tmp["median_float_mv"].median())
    cov_large = float(df_u_tmp[df_u_tmp["median_float_mv"] >= med_mv]["covered"].mean())
    cov_small = float(df_u_tmp[df_u_tmp["median_float_mv"] < med_mv]["covered"].mean())
    cov_exited = float(df_u_tmp[df_u_tmp["exited_before_2021"]]["covered"].mean())
    cov_stayed = float(df_u_tmp[~df_u_tmp["exited_before_2021"]]["covered"].mean())
    sz_share = float((df_dyn["exchange"] == "SZ").mean()) if len(df_dyn) else 0.0
    sh_share = float((df_dyn["exchange"] == "SH").mean()) if len(df_dyn) else 0.0
    # Same-day duplicate title or repeated title check
    dup_title_rate = float(df_dyn.duplicated(subset=["security_id", "pub_date", "title"]).mean()) if len(df_dyn) else 0.0
    pdf_type_rate = float((df_dyn["adjunct_type"].astype(str).str.upper() == "PDF").mean()) if len(df_dyn) else 0.0

    # Top-5 industry share among covered docs
    df_dyn_ind = df_dyn.merge(df_u[["security_id", "industry_id"]], on="security_id", how="left")
    ind_counts = df_dyn_ind["industry_id"].value_counts(normalize=True)
    top5_ind_share = float(ind_counts.head(5).sum()) if len(ind_counts) else 0.0

    summary = {
        "source_key": source_key,
        "status": availability_status,
        "earliest_pub_date": str(df_dyn["pub_date"].min()) if len(df_dyn) else "",
        "latest_pub_date": str(df_dyn["pub_date"].max()) if len(df_dyn) else "",
        "total_dev_docs_all_hist_members": int(len(df_m)),
        "total_dev_docs_dyn_csi500": int(len(df_dyn)),
        "unique_firms_dyn_csi500": int(len(firms_covered)),
        "total_csi500_dev_firms": int(len(df_u)),
        "ever_covered_firm_pct": round(100.0 * len(firms_covered) / max(len(df_u), 1), 2),
        "mean_annual_csi500_cov_pct": round(100.0 * float(np.mean(dyn_cov_rates)), 2),
        "szse_doc_share_pct": round(100.0 * sz_share, 2),
        "sse_doc_share_pct": round(100.0 * sh_share, 2),
        "mean_docs_per_covered_firm": round(len(df_dyn) / max(len(firms_covered), 1), 2),
        "firms_with_ge2_docs": firms_ge2,
        "docs_with_prior_same_firm_pct": round(100.0 * has_prior_rate, 2),
        "pdf_attachment_pct": round(100.0 * pdf_type_rate, 2),
        "same_day_dup_title_pct": round(100.0 * dup_title_rate, 2),
        "large_cap_firm_cov_pct": round(100.0 * cov_large, 2),
        "small_cap_firm_cov_pct": round(100.0 * cov_small, 2),
        "exited_firm_cov_pct": round(100.0 * cov_exited, 2),
        "stayed_firm_cov_pct": round(100.0 * cov_stayed, 2),
        "top5_industry_doc_share_pct": round(100.0 * top5_ind_share, 2),
    }
    return summary, yr_rows


def _download_pdfs_parallel(records: List[Dict[str, Any]], pdf_dir: Path, max_workers: int = 8) -> Dict[str, Path]:
    """Download CNINFO PDFs politely in parallel with local cache reuse and atomic writes."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    out_paths: Dict[str, Path] = {}
    todo = []
    for r in records:
        did = str(r["document_id"])
        aid = str(r["announcement_id"])
        url = str(r["source_url"])
        ext = str(r.get("adjunct_type") or "PDF").lower()
        if ext not in ("pdf", "doc", "docx"):
            ext = "pdf"
        dest = pdf_dir / f"{aid}.{ext}"
        if dest.exists() and dest.stat().st_size > 200:
            out_paths[did] = dest
        elif url:
            todo.append((did, url, dest))

    if not todo:
        return out_paths

    def _fetch(item):
        did, url, dest = item
        sess = requests.Session()
        sess.headers.update(UA)
        for att in range(3):
            try:
                resp = sess.get(url, timeout=25)
                if resp.status_code == 200 and len(resp.content) > 200:
                    tmp = dest.with_suffix(dest.suffix + ".tmp")
                    tmp.write_bytes(resp.content)
                    tmp.replace(dest)
                    return did, dest
            except Exception:
                pass
            time.sleep(0.5 * (att + 1))
        return did, None

    print(f"    Downloading {len(todo)} new PDFs (reused {len(out_paths)} cached) into {pdf_dir.name}...", flush=True)
    done_n = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch, it) for it in todo]
        for f in as_completed(futs):
            did, p = f.result()
            done_n += 1
            if p is not None:
                out_paths[did] = p
            if done_n % 100 == 0 or done_n == len(todo):
                print(f"      downloaded {done_n}/{len(todo)} (ok={len(out_paths)})", flush=True)
    return out_paths


def main() -> None:
    t0 = time.time()
    idx_dir = t10_data_dir("index")
    raw_dir = t10_data_dir("raw")
    corp_dir = t10_data_dir("corpus")
    out_dir = t10_out_dir("source_audit")
    org_cache = t07_data_dir("raw", "cninfo_v2") / "org_id_map.json"

    print("[TS-T10-B 1/5] Loading dynamic CSI 500 DEV universe (2013-2021)...", flush=True)
    panel = load_v2_panel(panel_13y_path())
    df_u, yr_members, _ = _load_dynamic_csi500_dev_universe(panel)
    df_u.to_parquet(idx_dir / "csi500_dev_dynamic_universe.parquet", index=False)
    print(f"  CSI 500 DEV 2013-2021 dynamic stocks: total={len(df_u)} | SZ={int((df_u['exchange']=='SZ').sum())} | SH={int((df_u['exchange']=='SH').sum())}", flush=True)

    client = CninfoMultiSourceAdapter(sleep=0.20, timeout=25.0)
    org_map = client.load_org_map(org_cache)

    print("[TS-T10-B 2/5] Collecting complete 2013-2021 DEV indexes across S1-S5...", flush=True)
    # S1: Investor Relations Activity Records (SZSE mandatory + probe SSE)
    df_s1_ir = _collect_source_index(
        client, df_u, org_map, org_cache, source_key="S1_CNINFO_IR_RELATION",
        tab_name="relation", category="", searchkey="", exchanges=("SZ", "SH"),
        out_parquet=idx_dir / "s1_cninfo_ir_relation_2013_2021.parquet", batch_size=15,
    )
    # S2: Operating & Business Events (Targeted union of Contracts, Bids, Capacity/Production, Sales Flash, Framework Agreements
    # across BOTH SSE & SZSE — skips ~300k non-operating guarantee/bank-理财 filings inside raw `category_rcjy_szsh`!)
    s2_out = idx_dir / "s2_cninfo_operating_events_2013_2021.parquet"
    if s2_out.exists() and len(pd.read_parquet(s2_out)) > 0:
        df_s2_op = pd.read_parquet(s2_out)
        print(f"  [CACHE HIT] S2_CNINFO_OPERATING_EVENTS: {len(df_s2_op)} records", flush=True)
    else:
        s2_parts = []
        for kw_tag, kw_cn in [("hetong", "合同"), ("zhongbiao", "中标"), ("touchan", "投产"), ("chanxiao", "产销"), ("kuochan", "扩产"), ("kuangjia", "框架协议")]:
            df_p = _collect_source_index(
                client, df_u, org_map, org_cache, source_key=f"S2_OP_{kw_tag}",
                tab_name="fulltext", category="", searchkey=kw_cn, exchanges=("SZ", "SH"),
                out_parquet=idx_dir / f"s2_part_{kw_tag}_2013_2021.parquet", batch_size=25,
            )
            if len(df_p):
                s2_parts.append(df_p)
        df_s2_op = pd.concat(s2_parts, ignore_index=True).drop_duplicates(subset=["document_id"]).sort_values(["published_at", "document_id"]).reset_index(drop=True) if s2_parts else pd.DataFrame()
        df_s2_op["source_key"] = "S2_CNINFO_OPERATING_EVENTS"
        df_s2_op.to_parquet(s2_out, index=False)
        print(f"  [MERGED S2_CNINFO_OPERATING_EVENTS]: {len(df_s2_op)} unique operating/business event docs (SH+SZ)!", flush=True)
    # S3: Annual & Semi-Annual Reports (for YoY MD&A *Lazy Prices* + Outlook across 100% SSE+SZSE!)
    df_s3_ar = _collect_source_index(
        client, df_u, org_map, org_cache, source_key="S3_CNINFO_ANNUAL_REPORT",
        tab_name="fulltext", category="category_ndbg_szsh", searchkey="", exchanges=("SZ", "SH"),
        out_parquet=idx_dir / "s3_cninfo_annual_report_2013_2021.parquet", batch_size=25,
    )
    df_s3_sr = _collect_source_index(
        client, df_u, org_map, org_cache, source_key="S3b_CNINFO_SEMI_REPORT",
        tab_name="fulltext", category="category_bndbg_szsh", searchkey="", exchanges=("SZ", "SH"),
        out_parquet=idx_dir / "s3b_cninfo_semi_report_2013_2021.parquet", batch_size=25,
    )
    # S4: Earnings Briefings (`业绩说明会` across BOTH exchanges, especially SSE!)
    df_s4_eb = _collect_source_index(
        client, df_u, org_map, org_cache, source_key="S4_CNINFO_EARNINGS_BRIEFING",
        tab_name="fulltext", category="", searchkey="业绩说明会", exchanges=("SZ", "SH"),
        out_parquet=idx_dir / "s4_cninfo_earnings_briefing_2013_2021.parquet", batch_size=25,
    )
    # S5 (Open B5 Discovery): Equity Incentive Plans (`股权激励计划`, binding multi-year forward KPIs!)
    df_s5_eq = _collect_source_index(
        client, df_u, org_map, org_cache, source_key="S5_CNINFO_EQUITY_INCENTIVE",
        tab_name="fulltext", category="", searchkey="股权激励计划", exchanges=("SZ", "SH"),
        out_parquet=idx_dir / "s5_cninfo_equity_incentive_2013_2021.parquet", batch_size=25,
    )

    print("[TS-T10-B 3/5] Auditing B6 coverage, exchange asymmetry & selection bias across S1-S9...", flush=True)
    cov_summaries = []
    yr_all = []
    for sk, st_lbl, df_x in [
        ("S1_CNINFO_IR_RELATION", "VERIFIED_AVAILABLE (SZSE_DOMINANT)", df_s1_ir),
        ("S2_CNINFO_OPERATING_RCJY", "VERIFIED_AVAILABLE", df_s2_op),
        ("S3_CNINFO_ANNUAL_REPORT_MDA", "VERIFIED_AVAILABLE", df_s3_ar),
        ("S3b_CNINFO_SEMI_REPORT_MDA", "VERIFIED_AVAILABLE", df_s3_sr),
        ("S4_CNINFO_EARNINGS_BRIEFING", "PARTIALLY_AVAILABLE (LATE_2020_SURGE)", df_s4_eb),
        ("S5_CNINFO_EQUITY_INCENTIVE", "VERIFIED_AVAILABLE", df_s5_eq),
    ]:
        s_row, y_rows = _audit_source_coverage(sk, st_lbl, df_x, df_u, yr_members)
        cov_summaries.append(s_row)
        yr_all.extend(y_rows)

    # Record honestly probed external sources S6-S9!
    for ext_row in [
        {"source_key": "S6_EASTMONEY_RPT_ORG_SURVEYNEW", "status": "INSUFFICIENT_COVERAGE", "earliest_pub_date": "2025-12-27 (trailing ~1yr only; 2013-2021 empty!)", "total_dev_docs_dyn_csi500": 0},
        {"source_key": "S7_EASTMONEY_RESEARCH_REPORTS", "status": "NETWORK_BLOCKED (HTTP 567 WAF)", "earliest_pub_date": "", "total_dev_docs_dyn_csi500": 0},
        {"source_key": "S8_SZSE_EASYIR_INTERACTIVE_QA", "status": "NETWORK_BLOCKED (TLS/SSL EOF)", "earliest_pub_date": "", "total_dev_docs_dyn_csi500": 0},
        {"source_key": "S9_SSE_EHUDONG_INTERACTIVE_QA", "status": "NETWORK_BLOCKED (TLS/SSL EOF)", "earliest_pub_date": "", "total_dev_docs_dyn_csi500": 0},
    ]:
        cov_summaries.append(ext_row)

    df_cov = pd.DataFrame(cov_summaries)
    df_cov.to_csv(out_dir / "b6_text_source_coverage_summary.csv", index=False)
    pd.DataFrame(yr_all).to_csv(out_dir / "b6_yearly_csi500_coverage.csv", index=False)

    print("[TS-T10-B 4/5] Selecting PIT-stratified DEV real PDF corpora (ZERO future-return selection!) & parsing...", flush=True)
    rng = np.random.default_rng(202610)

    # --- Corpus 1: Investor Relations Activity Records (~520 PDFs across 2015-2021, prioritizing multi-period firm chains!) ---
    ir_dyn = df_s1_ir[
        [str(r.security_id) in yr_members.get(int(r.pub_year), set()) for r in df_s1_ir.itertuples(index=False)]
    ].copy()
    ir_dyn = ir_dyn[(ir_dyn["adjunct_type"].astype(str).str.upper() == "PDF") & (ir_dyn["pub_year"] >= 2014)].copy()
    # Select ~95 CSI 500 firms with >= 4 IR PDFs spanning 2015-2021 (stratified by industry & size -> rich PIT chains!)
    firm_cnts = ir_dyn.groupby("security_id").agg(n=("document_id", "size"), n_yrs=("pub_year", "nunique")).reset_index()
    chain_firms = firm_cnts[(firm_cnts["n"] >= 4) & (firm_cnts["n_yrs"] >= 3)]["security_id"].tolist()
    chain_firms = sorted(chain_firms)
    pick_firms = set(rng.choice(chain_firms, size=min(100, len(chain_firms)), replace=False).tolist())
    # Take up to 6 chronologically spaced IR PDFs per selected firm (2015-2021 -> up to 500-550 PDFs with deep firm history!)
    ir_sel_rows = []
    for fid, grp in ir_dyn[ir_dyn["security_id"].isin(pick_firms)].sort_values("published_at").groupby("security_id"):
        if len(grp) <= 6:
            ir_sel_rows.append(grp)
        else:
            idx_pick = np.linspace(0, len(grp) - 1, 6).round().astype(int)
            ir_sel_rows.append(grp.iloc[sorted(set(idx_pick))])
    df_ir_sel = pd.concat(ir_sel_rows, ignore_index=True) if ir_sel_rows else ir_dyn.head(300)
    ir_pdfs = _download_pdfs_parallel(df_ir_sel.to_dict(orient="records"), raw_dir / "ir_pdfs", max_workers=8)

    ir_parsed_recs = []
    for r in df_ir_sel.to_dict(orient="records"):
        did = str(r["document_id"])
        p = ir_pdfs.get(did)
        if p is None:
            continue
        pq = parse_pdf_safe(p, expected_code6=str(r["stock_code"]))
        sig = parse_ir_activity_record(pq["clean_text"], str(r["title"]), str(r["pub_date"])) if pq["parse_status"] == "PARSE_OK" else {}
        ir_parsed_recs.append({**r, **{k: v for k, v in pq.items() if k not in ("raw_text", "clean_to_raw")}, **sig})

    ir_jsonl = corp_dir / "dev_ir_records_parsed.jsonl"
    with ir_jsonl.open("w", encoding="utf-8") as f:
        for rec in ir_parsed_recs:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    df_ir_meta = pd.DataFrame([{k: v for k, v in x.items() if k != "clean_text"} for x in ir_parsed_recs])
    df_ir_meta.to_parquet(corp_dir / "dev_ir_records_meta.parquet", index=False)

    # --- Corpus 2: Paired Annual Report MD&A (120+ consecutive YoY firm-year pairs across BOTH SSE & SZSE!) ---
    ar_full = df_s3_ar[
        (~df_s3_ar["title"].str.contains("摘要|英文|更正|补充|取消|修订|审计|社会责任|内部控制", na=False))
        & (df_s3_ar["title"].str.contains("年度报告", na=False))
        & (df_s3_ar["adjunct_type"].astype(str).str.upper() == "PDF")
    ].copy()
    # Extract report_year from title (e.g. 2018年年度报告 -> 2018)
    ar_full["report_year"] = ar_full["title"].str.extract(r"(201\d|2020)年?年度报告")[0].astype(float)
    ar_full = ar_full[ar_full["report_year"].isin(range(2014, 2021))].copy()
    ar_full["report_year"] = ar_full["report_year"].astype(int)
    # Keep earliest (original!) non-revised filing per (security_id, report_year)
    ar_full = ar_full.sort_values("published_at").drop_duplicates(subset=["security_id", "report_year"], keep="first")
    # Keep only firm-years where firm was in dynamic CSI 500 during disclosure year `pub_year`
    ar_full = ar_full[[str(r.security_id) in yr_members.get(int(r.pub_year), set()) for r in ar_full.itertuples(index=False)]].copy()
    # Build consecutive (t-1, t) pairs balanced 50/50 between SH and SZ!
    ar_by_fy = {(str(r.security_id), int(r.report_year)): r for r in ar_full.itertuples(index=False)}
    yoy_pairs = []
    for (fid, ry), r_curr in ar_by_fy.items():
        if ry >= 2016 and (fid, ry - 1) in ar_by_fy:
            yoy_pairs.append((fid, ry, ar_by_fy[(fid, ry - 1)]._asdict(), r_curr._asdict()))
    # Stratified sample: ~80 SH pairs + ~80 SZ pairs across report years 2016..2020 (~160 pairs -> ~260 unique AR PDFs!)
    sh_pairs = [p for p in yoy_pairs if p[0].startswith("sh.")]
    sz_pairs = [p for p in yoy_pairs if p[0].startswith("sz.")]
    rng.shuffle(sh_pairs); rng.shuffle(sz_pairs)
    sel_pairs = sh_pairs[:85] + sz_pairs[:85]
    ar_needed = {}
    for _, _, rp, rc in sel_pairs:
        ar_needed[str(rp["document_id"])] = rp
        ar_needed[str(rc["document_id"])] = rc
    ar_pdfs = _download_pdfs_parallel(list(ar_needed.values()), raw_dir / "ar_pdfs", max_workers=8)

    ar_mda_cache: Dict[str, Dict[str, Any]] = {}
    print(f"    Parsing MD&A + Supply-Chain sections from {len(ar_pdfs)} Annual Report PDFs...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(extract_mda_and_supply_chain, p): did for did, p in ar_pdfs.items()}
        for fut in as_completed(futs):
            ar_mda_cache[futs[fut]] = fut.result()

    mda_pair_recs = []
    for fid, ry, rp, rc in sel_pairs:
        mp = ar_mda_cache.get(str(rp["document_id"]), {})
        mc = ar_mda_cache.get(str(rc["document_id"]), {})
        if mp.get("parse_status") == "PARSE_OK" and mc.get("parse_status") == "PARSE_OK" and mp.get("mda_tokens", 0) >= 300 and mc.get("mda_tokens", 0) >= 300:
            diff = compute_lazy_prices_yoy_diff(mp["mda_text"], mc["mda_text"])
            mda_pair_recs.append({
                "pair_id": f"mda:{fid}:{ry}",
                "security_id": fid,
                "stock_code": rc["stock_code"],
                "exchange": rc["exchange"],
                "report_year": ry,
                "pub_date": rc["pub_date"],
                "published_at": rc["published_at"],
                "pub_year": rc["pub_year"],
                "prev_document_id": rp["document_id"],
                "curr_document_id": rc["document_id"],
                "prev_mda_tokens": mp["mda_tokens"],
                "curr_mda_tokens": mc["mda_tokens"],
                "curr_outlook_tokens": mc["outlook_tokens"],
                "top5_customer_status": mc["top5_customer_disclosure_status"],
                "curr_outlook_text": mc["outlook_text"][:3500],
                **diff,
            })
    mda_jsonl = corp_dir / "dev_mda_yoy_pairs_parsed.jsonl"
    with mda_jsonl.open("w", encoding="utf-8") as f:
        for rec in mda_pair_recs:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    df_mda_meta = pd.DataFrame([{k: v for k, v in x.items() if k not in ("novel_excerpt", "deleted_excerpt", "curr_outlook_text")} for x in mda_pair_recs])
    df_mda_meta.to_parquet(corp_dir / "dev_mda_yoy_pairs_meta.parquet", index=False)

    # --- Corpus 3: Operating & Business Events (~220 high-signal contract/bid/capacity/sales/cert PDFs across SH & SZ!) ---
    op_dyn = df_s2_op[
        [str(r.security_id) in yr_members.get(int(r.pub_year), set()) for r in df_s2_op.itertuples(index=False)]
    ].copy()
    op_hi = op_dyn[
        (op_dyn["adjunct_type"].astype(str).str.upper() == "PDF")
        & (op_dyn["pub_year"] >= 2015)
        & (op_dyn["title"].str.contains("中标|重大合同|日常经营|销售合同|供货|框架协议|投产|量产|产销|认证|定点|扩产", na=False))
        & (~op_dyn["title"].str.contains("担保|理财|关联交易|银行授信|减持", na=False))
    ].copy()
    op_sh = op_hi[op_hi["exchange"] == "SH"].sample(n=min(110, int((op_hi["exchange"] == "SH").sum())), random_state=42)
    op_sz = op_hi[op_hi["exchange"] == "SZ"].sample(n=min(110, int((op_hi["exchange"] == "SZ").sum())), random_state=42)
    df_op_sel = pd.concat([op_sh, op_sz], ignore_index=True).sort_values("published_at")
    op_pdfs = _download_pdfs_parallel(df_op_sel.to_dict(orient="records"), raw_dir / "op_pdfs", max_workers=8)
    op_parsed = []
    for r in df_op_sel.to_dict(orient="records"):
        p = op_pdfs.get(str(r["document_id"]))
        if p is None:
            continue
        pq = parse_pdf_safe(p, expected_code6=str(r["stock_code"]))
        sig = parse_operating_event_rules(str(r["title"]), pq["clean_text"]) if pq["parse_status"] == "PARSE_OK" else {}
        op_parsed.append({**r, **{k: v for k, v in pq.items() if k not in ("raw_text", "clean_to_raw")}, **sig})
    with (corp_dir / "dev_operating_events_parsed.jsonl").open("w", encoding="utf-8") as f:
        for rec in op_parsed:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    df_op_meta = pd.DataFrame([{k: v for k, v in x.items() if k != "clean_text"} for x in op_parsed])
    df_op_meta.to_parquet(corp_dir / "dev_operating_events_meta.parquet", index=False)

    # --- Corpus 4 (Open B5): Equity Incentive Plan Drafts (~80 PDFs across SH & SZ!) ---
    eq_dyn = df_s5_eq[
        [str(r.security_id) in yr_members.get(int(r.pub_year), set()) for r in df_s5_eq.itertuples(index=False)]
    ].copy()
    eq_drafts = eq_dyn[
        (eq_dyn["adjunct_type"].astype(str).str.upper() == "PDF")
        & (eq_dyn["title"].str.contains("草案", na=False))
        & (~eq_dyn["title"].str.contains("摘要|意见|自查|名单|修订|管理办法", na=False))
    ].copy()
    df_eq_sel = eq_drafts.sample(n=min(80, len(eq_drafts)), random_state=42).sort_values("published_at")
    eq_pdfs = _download_pdfs_parallel(df_eq_sel.to_dict(orient="records"), raw_dir / "eq_pdfs", max_workers=8)
    eq_parsed = []
    for r in df_eq_sel.to_dict(orient="records"):
        p = eq_pdfs.get(str(r["document_id"]))
        if p is None:
            continue
        pq = parse_pdf_safe(p, expected_code6=str(r["stock_code"]))
        sig = parse_equity_incentive_rules(str(r["title"]), pq["clean_text"]) if pq["parse_status"] == "PARSE_OK" else {}
        eq_parsed.append({**r, **{k: v for k, v in pq.items() if k not in ("raw_text", "clean_to_raw")}, **sig})
    df_eq_meta = pd.DataFrame([{k: v for k, v in x.items() if k != "clean_text"} for x in eq_parsed])
    df_eq_meta.to_parquet(corp_dir / "dev_equity_incentives_meta.parquet", index=False)

    print("[TS-T10-B 5/5] Computing PDF parse quality, token distributions & PIT lag diagnostics...", flush=True)
    ir_ok = df_ir_meta[df_ir_meta["parse_status"] == "PARSE_OK"] if len(df_ir_meta) else pd.DataFrame()
    op_ok = df_op_meta[df_op_meta["parse_status"] == "PARSE_OK"] if len(df_op_meta) else pd.DataFrame()
    eq_ok = df_eq_meta[df_eq_meta["parse_status"] == "PARSE_OK"] if len(df_eq_meta) else pd.DataFrame()

    # Supply chain Top-5 customer naming audit across all parsed Annual Report PDFs
    cust_dist = pd.Series([v.get("top5_customer_disclosure_status", "FAIL") for v in ar_mda_cache.values() if v.get("parse_status") == "PARSE_OK"]).value_counts().to_dict()

    quality_summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY",
        "ir_sample_quality": {
            "n_selected": int(len(df_ir_sel)),
            "n_downloaded": int(len(df_ir_meta)),
            "n_parse_ok": int(len(ir_ok)),
            "parse_ok_rate_pct": round(100.0 * len(ir_ok) / max(len(df_ir_meta), 1), 2),
            "unique_firms": int(ir_ok["security_id"].nunique()) if len(ir_ok) else 0,
            "has_qa_rate_pct": round(100.0 * float(ir_ok["has_qa_structure"].mean()), 2) if len(ir_ok) else 0.0,
            "median_qa_turns": float(ir_ok["n_qa_turns"].median()) if len(ir_ok) else 0.0,
            "median_tokens": float(ir_ok["token_length"].median()) if len(ir_ok) else 0.0,
            "p90_tokens": float(ir_ok["token_length"].quantile(0.90)) if len(ir_ok) else 0.0,
            "mean_fwd_sentence_share_pct": round(100.0 * float(ir_ok["fwd_sentence_share"].mean()), 2) if len(ir_ok) else 0.0,
            "survey_date_parsed_pct": round(100.0 * float((ir_ok["survey_date"].astype(str) != "").mean()), 2) if len(ir_ok) else 0.0,
            "median_survey_to_pub_lag_days": float(ir_ok["survey_to_pub_lag_days"].dropna().median()) if len(ir_ok) and ir_ok["survey_to_pub_lag_days"].notna().any() else np.nan,
            "pct_lag_gt0_days": round(100.0 * float((ir_ok["survey_to_pub_lag_days"].dropna() > 0).mean()), 2) if len(ir_ok) and ir_ok["survey_to_pub_lag_days"].notna().any() else np.nan,
        },
        "mda_yoy_quality": {
            "n_pairs_selected": int(len(sel_pairs)),
            "n_unique_ar_pdfs_downloaded": int(len(ar_pdfs)),
            "n_ar_mda_parse_ok": int(sum(1 for v in ar_mda_cache.values() if v.get("parse_status") == "PARSE_OK")),
            "n_valid_yoy_pairs": int(len(df_mda_meta)),
            "sh_pairs": int((df_mda_meta["exchange"] == "SH").sum()) if len(df_mda_meta) else 0,
            "sz_pairs": int((df_mda_meta["exchange"] == "SZ").sum()) if len(df_mda_meta) else 0,
            "median_mda_tokens": float(df_mda_meta["curr_mda_tokens"].median()) if len(df_mda_meta) else 0.0,
            "median_outlook_tokens": float(df_mda_meta["curr_outlook_tokens"].median()) if len(df_mda_meta) else 0.0,
            "mean_jaccard_sim": round(float(df_mda_meta["jaccard_sim"].mean()), 4) if len(df_mda_meta) else np.nan,
            "mean_novel_sent_ratio": round(float(df_mda_meta["novel_sent_ratio"].mean()), 4) if len(df_mda_meta) else np.nan,
            "top5_customer_naming_audit": cust_dist,
        },
        "operating_events_quality": {
            "n_selected": int(len(df_op_sel)),
            "n_parse_ok": int(len(op_ok)),
            "parse_ok_rate_pct": round(100.0 * len(op_ok) / max(len(df_op_meta), 1), 2),
            "subtype_counts": op_ok["op_subtype"].value_counts().to_dict() if len(op_ok) else {},
            "framework_share_pct": round(100.0 * float(op_ok["is_framework_or_nonbinding"].mean()), 2) if len(op_ok) else 0.0,
            "median_tokens": float(op_ok["token_length"].median()) if len(op_ok) else 0.0,
        },
        "equity_incentive_quality": {
            "n_selected": int(len(df_eq_sel)),
            "n_parse_ok": int(len(eq_ok)),
            "parse_ok_rate_pct": round(100.0 * len(eq_ok) / max(len(df_eq_meta), 1), 2),
            "pct_with_parsed_kpi_hurdle": round(100.0 * float((eq_ok["n_kpi_growth_hurdles"] > 0).mean()), 2) if len(eq_ok) else 0.0,
            "median_max_kpi_growth_pct": float(eq_ok["max_kpi_growth_pct"].dropna().median()) if len(eq_ok) and eq_ok["max_kpi_growth_pct"].notna().any() else np.nan,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "b6_pdf_content_and_quality_audit.json").write_text(
        json.dumps(quality_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== TS-T10-B6 Coverage Summary ===")
    show_c = ["source_key", "status", "total_dev_docs_dyn_csi500", "unique_firms_dyn_csi500", "mean_annual_csi500_cov_pct", "szse_doc_share_pct", "sse_doc_share_pct", "docs_with_prior_same_firm_pct"]
    print(df_cov[[c for c in show_c if c in df_cov.columns]].to_string(index=False))
    print("\n=== TS-T10-B6 Real PDF Sample Audit ===")
    print(json.dumps(quality_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
