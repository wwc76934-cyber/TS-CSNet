"""TS-T06-C/E: download a stratified set of original cninfo PDFs, parse, check quality,
measure text length / token distribution, and cross-check Eastmoney structured forecasts.

Needs PyMuPDF (fitz) and HF `tokenizers`. If they are not in the venv, install them into a
side folder and pass it with --pylib, e.g.
  python -m pip install --target D:\\path\\pylib pymupdf tokenizers
  python -B scripts\\v3_t06_04_pdf_quality_and_tokens.py --pylib D:\\path\\pylib

Outputs: outputs/v3_research/t06/text_data/c3_pdf_*.csv|json ; PDFs/text under data/text/ (gitignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

TEXT = PROJECT_ROOT / "data" / "text"
OUT = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "text_data"
QUOTA = {"yjyg": 70, "rcjy": 40, "fxts": 25, "bcgz": 15, "ndbg": 12, "cqdq": 6, "tbclts": 6}
MDA_HEADS = ("管理层讨论与分析", "经营情况讨论与分析", "董事会报告")


def load_index() -> pd.DataFrame:
    frames = []
    for p in (TEXT / "raw" / "cninfo" / "index").glob("*.jsonl"):
        if p.stat().st_size == 0:
            continue
        frames.append(pd.read_json(p, lines=True, convert_dates=False, dtype={"stock_code": str}))
    df = pd.concat(frames, ignore_index=True)
    return df


def pick(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    df = df[df.source_url.notna() & df.source_url.str.lower().str.endswith(".pdf")].copy()
    df["year"] = df.published_at.str[:4]
    out = []
    for cat, q in QUOTA.items():
        sub = df[df.source_category == cat].drop_duplicates("document_id")
        if cat == "ndbg":  # main annual report only, not summaries / English
            sub = sub[~sub.title.str.contains("摘要|英文|已取消|补充|更正")]
        if len(sub) == 0:
            continue
        # spread over years: round-robin by year
        sub = sub.sample(frac=1.0, random_state=seed)
        sub["r"] = sub.groupby("year").cumcount()
        out.append(sub.sort_values(["r", "year"]).head(q))
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pylib", default="")
    args = ap.parse_args()
    if args.pylib:
        sys.path.insert(0, args.pylib)
    import fitz  # PyMuPDF
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    from tscs_alpha.v3.text_data.cninfo import CninfoClient

    toks = {}
    for name, repo in [("qwen3", "Qwen/Qwen3-Embedding-0.6B"), ("bge_m3", "BAAI/bge-m3")]:
        try:
            toks[name] = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        except Exception as e:
            print("tokenizer unavailable", name, e)

    idx = load_index()
    sel = pick(idx)
    print("selected", len(sel), sel.source_category.value_counts().to_dict(), flush=True)
    cli = CninfoClient(sleep=0.8)
    rows = []
    for _, r in sel.iterrows():
        doc = r.document_id.split(":")[1]
        pdf = TEXT / "raw" / "cninfo" / "pdf" / r.stock_code / f"{doc}.pdf"
        t0 = time.time()
        rec = {"document_id": r.document_id, "security_id": r.security_id, "cat": r.source_category,
               "title": r.title, "published_at": r.published_at, "year": r.year}
        try:
            meta = cli.download_pdf(r.source_url.replace("http://static.cninfo.com.cn/", ""), pdf)
            rec.update(meta)
            rec["download_sec"] = round(time.time() - t0, 2)
            d = fitz.open(pdf)
            pages = [p.get_text() for p in d]
            text = "\n".join(pages)
            rec["pages"] = len(pages)
            rec["chars"] = len(text)
            rec["chars_per_page"] = len(text) / max(len(pages), 1)
            rec["parse_ok"] = rec["chars_per_page"] > 150
            first = "".join(pages[:2])
            rec["code_on_first_pages"] = r.stock_code in first
            if r.source_category == "ndbg":
                pos = [text.find(h) for h in MDA_HEADS if text.find(h) >= 0]
                rec["mda_found"] = bool(pos)
            for tn, tk in toks.items():
                rec[f"tokens_{tn}"] = len(tk.encode(text[:400000]).ids)
            txt_path = TEXT / "normalized" / "cninfo_text" / r.stock_code / f"{doc}.txt"
            txt_path.parent.mkdir(parents=True, exist_ok=True)
            txt_path.write_text(text, encoding="utf-8")
            rec["content_hash"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:150]}"
        rows.append(rec)
        print(rec.get("cat"), rec.get("pages"), rec.get("chars"), rec.get("tokens_qwen3"), rec.get("error", ""), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "c3_pdf_quality.csv", index=False)

    # summary + token distribution by category
    ok = df[df.get("parse_ok", False) == True]
    summ = {"selected": len(df), "downloaded": int(df.get("is_pdf", pd.Series(dtype=bool)).fillna(False).sum()),
            "parse_ok": int(len(ok)), "errors": int(df.get("error", pd.Series(dtype=str)).notna().sum()),
            "code_on_first_pages_rate": float(ok.code_on_first_pages.mean()) if len(ok) else None,
            "mean_download_sec": float(df.download_sec.mean()) if "download_sec" in df else None,
            "mean_bytes": float(df.bytes.mean()) if "bytes" in df else None}
    dist = []
    for cat, g in ok.groupby("cat"):
        for tn in toks:
            v = g[f"tokens_{tn}"].dropna().values
            if len(v):
                dist.append({"cat": cat, "tokenizer": tn, "n": len(v), "mean": v.mean(), "p50": np.percentile(v, 50),
                             "p90": np.percentile(v, 90), "p95": np.percentile(v, 95), "max": v.max(),
                             "pages_p50": float(g.pages.median()), "bytes_mean": float(g.bytes.mean())})
    pd.DataFrame(dist).to_csv(OUT / "c3_token_distribution.csv", index=False)
    (OUT / "c3_pdf_quality_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    print(pd.DataFrame(dist).round(0).to_string())


if __name__ == "__main__":
    main()
