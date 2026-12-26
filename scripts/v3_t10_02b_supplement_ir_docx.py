"""TS-T10-B Supplement: Add 2014-2020 OOXML (.DOCX) IR Activity Records to Eliminate 2021 PDF-Only Format Bias.

Because TS-T10-B6 empirically discovered that 77.5% of 2013-2020 SZSE IR Activity Records on CNINFO are
`.DOC`/`.DOCX` (with SZSE mandating PDF-only uploads in 2021), filtering strictly on `.PDF` skews the IR
corpus toward 2021. This script supplements the existing 253 IR PDFs with ~280 2014-2020 `.DOCX` IR records
across additional dynamic CSI 500 firms with multi-period chains (parsed losslessly via pure-Python OOXML),
yielding ~480-520 balanced 2014-2021 IR documents across ~100 CSI 500 firms!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.paths import panel_13y_path, t10_data_dir, t10_out_dir
from tscs_alpha.v3.text_data.cninfo import UA
from tscs_alpha.v3.text_sources import parse_ir_activity_record, parse_pdf_safe


def main() -> None:
    t0 = time.time()
    idx_dir = t10_data_dir("index")
    raw_dir = t10_data_dir("raw", "ir_pdfs")
    corp_dir = t10_data_dir("corpus")
    out_dir = t10_out_dir("source_audit")

    panel = load_v2_panel(panel_13y_path())
    all_codes = [str(c) for c in panel.stock_codes]
    yr_members: Dict[int, set] = {y: set() for y in range(2013, 2022)}
    for k in range(len(panel.signal_dates)):
        yr = int(str(panel.signal_dates[k])[:4])
        if yr in yr_members:
            vm = panel.valid_mask[k]
            for sid in panel.member_idx[k, np.where(vm)[0]]:
                yr_members[yr].add(all_codes[int(sid)])

    df_ir_all = pd.read_parquet(idx_dir / "s1_cninfo_ir_relation_2013_2021.parquet")
    # Save exact year x adjunct_type audit table!
    ct = pd.crosstab(df_ir_all["pub_year"], df_ir_all["adjunct_type"].fillna("NONE"))
    ct.to_csv(out_dir / "b6_ir_format_shift_by_year.csv")

    # Load existing parsed IR PDFs
    ir_jsonl = corp_dir / "dev_ir_records_parsed.jsonl"
    existing: Dict[str, Dict[str, Any]] = {}
    if ir_jsonl.exists():
        with ir_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    o = json.loads(ln)
                    existing[str(o["document_id"])] = o
    existing_firms = {str(v["security_id"]) for v in existing.values()}

    # Select dynamic CSI 500 DOCX + PDF records from 2014-2020 across ~60 NEW firms (multi-period chains >= 4!)
    ir_dyn = df_ir_all[
        [str(r.security_id) in yr_members.get(int(r.pub_year), set()) for r in df_ir_all.itertuples(index=False)]
    ].copy()
    ir_docx_pdf = ir_dyn[
        (ir_dyn["adjunct_type"].astype(str).str.upper().isin(["PDF", "DOCX"]))
        & (ir_dyn["pub_year"] >= 2014)
        & (ir_dyn["pub_year"] <= 2021)
        & (~ir_dyn["document_id"].isin(existing.keys()))
    ].copy()

    # Prioritize firms NOT yet in existing_firms that have >= 4 PDF/DOCX records spanning >= 3 years!
    fc = ir_docx_pdf.groupby("security_id").agg(n=("document_id", "size"), ny=("pub_year", "nunique"), n_pre21=("pub_year", lambda s: int((s <= 2020).sum()))).reset_index()
    cand_firms = sorted(fc[(~fc["security_id"].isin(existing_firms)) & (fc["n"] >= 4) & (fc["ny"] >= 3) & (fc["n_pre21"] >= 3)]["security_id"].tolist())
    rng = np.random.default_rng(20261099)
    pick_firms = set(rng.choice(cand_firms, size=min(60, len(cand_firms)), replace=False).tolist())

    sel_rows = []
    for fid, grp in ir_docx_pdf[ir_docx_pdf["security_id"].isin(pick_firms)].sort_values("published_at").groupby("security_id"):
        if len(grp) <= 5:
            sel_rows.append(grp)
        else:
            idx_p = np.linspace(0, len(grp) - 1, 5).round().astype(int)
            sel_rows.append(grp.iloc[sorted(set(idx_p))])
    df_add = pd.concat(sel_rows, ignore_index=True) if sel_rows else pd.DataFrame()
    print(f"Selected {len(df_add)} additional 2014-2021 DOCX/PDF IR records across {len(pick_firms)} firms!", flush=True)

    # Parallel download
    def _dl(r):
        aid = str(r["announcement_id"])
        ext = str(r.get("adjunct_type") or "DOCX").lower()
        dest = raw_dir / f"{aid}.{ext}"
        if dest.exists() and dest.stat().st_size > 200:
            return r, dest
        sess = requests.Session()
        sess.headers.update(UA)
        for att in range(3):
            try:
                resp = sess.get(str(r["source_url"]), timeout=25)
                if resp.status_code == 200 and len(resp.content) > 200:
                    dest.write_bytes(resp.content)
                    return r, dest
            except Exception:
                pass
            time.sleep(0.4 * (att + 1))
        return r, None

    new_recs = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_dl, r) for r in df_add.to_dict(orient="records")]
        for f in as_completed(futs):
            r, p = f.result()
            if p is None:
                continue
            pq = parse_pdf_safe(p, expected_code6=str(r["stock_code"]))
            sig = parse_ir_activity_record(pq["clean_text"], str(r["title"]), str(r["pub_date"])) if pq["parse_status"] == "PARSE_OK" else {}
            rec = {**r, **{k: v for k, v in pq.items() if k not in ("raw_text", "clean_to_raw")}, **sig}
            existing[str(r["document_id"])] = rec
            new_recs.append(rec)

    all_recs = sorted(existing.values(), key=lambda x: (str(x["published_at"]), str(x["document_id"])))
    with ir_jsonl.open("w", encoding="utf-8") as f:
        for rec in all_recs:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    df_meta = pd.DataFrame([{k: v for k, v in x.items() if k != "clean_text"} for x in all_recs])
    df_meta.to_parquet(corp_dir / "dev_ir_records_meta.parquet", index=False)

    ok_df = df_meta[df_meta["parse_status"] == "PARSE_OK"]
    by_yr = ok_df["pub_year"].value_counts().sort_index().to_dict()
    by_meth = ok_df["parse_method"].value_counts().to_dict()

    # Update quality audit JSON with PDF+DOCX expanded stats!
    qa_path = out_dir / "b6_pdf_content_and_quality_audit.json"
    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    qa["ir_expanded_pdf_plus_docx_quality"] = {
        "n_total_downloaded": int(len(df_meta)),
        "n_parse_ok": int(len(ok_df)),
        "parse_ok_rate_pct": round(100.0 * len(ok_df) / max(len(df_meta), 1), 2),
        "unique_firms": int(ok_df["security_id"].nunique()),
        "parse_methods": by_meth,
        "parse_ok_by_year": {str(k): int(v) for k, v in by_yr.items()},
        "has_qa_rate_pct": round(100.0 * float(ok_df["has_qa_structure"].mean()), 2),
        "median_qa_turns": float(ok_df["n_qa_turns"].median()),
        "median_tokens": float(ok_df["token_length"].median()),
        "p90_tokens": float(ok_df["token_length"].quantile(0.90)),
        "mean_fwd_sentence_share_pct": round(100.0 * float(ok_df["fwd_sentence_share"].mean()), 2),
        "survey_date_parsed_pct": round(100.0 * float((ok_df["survey_date"].astype(str) != "").mean()), 2),
        "median_survey_to_pub_lag_days": float(ok_df["survey_to_pub_lag_days"].dropna().median()),
        "pct_lag_gt0_days": round(100.0 * float((ok_df["survey_to_pub_lag_days"].dropna() > 0).mean()), 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    qa_path.write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(qa["ir_expanded_pdf_plus_docx_quality"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
