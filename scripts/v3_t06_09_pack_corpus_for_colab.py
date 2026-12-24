"""Pack public text corpora into JSONL for Colab (no prices, no credentials, no private data).

  corpus_em_reasons_2012_2021.jsonl  Eastmoney 业绩预告 change-reason texts (public)
  corpus_cninfo_sample_text.jsonl    parsed text of sampled cninfo PDFs (public disclosures)
  SHA256SUMS.txt                     fingerprints for `sha256sum -c`

Usage:
  D:\\QuantProjects\\regime-factor\\.venv\\Scripts\\python.exe -B scripts\\v3_t06_09_pack_corpus_for_colab.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import pandas as pd

TEXT = PROJECT_ROOT / "data" / "text"
OUT = TEXT / "colab_upload"


def write(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    em = pd.read_parquet(TEXT / "raw" / "eastmoney" / "newpredict_full_2012_2021.parquet")
    rows = []
    for _, r in em.iterrows():
        t = str(r.CHANGE_REASON_EXPLAIN or "")
        if len(t) < 5:
            continue
        rows.append({"document_id": f"em_reason:{r.SECURITY_CODE}:{str(r.REPORT_DATE)[:10]}:{str(r.NOTICE_DATE)[:10]}",
                     "security_code": str(r.SECURITY_CODE), "notice_date": str(r.NOTICE_DATE)[:10],
                     "report_date": str(r.REPORT_DATE)[:10], "predict_type": r.PREDICT_TYPE, "text": t,
                     "content_hash": hashlib.sha256(t.encode("utf-8")).hexdigest()})
    write(OUT / "corpus_em_reasons_2012_2021.jsonl", rows)
    rows2 = []
    for f in sorted((TEXT / "normalized" / "cninfo_text").glob("*/*.txt")):
        t = f.read_text(encoding="utf-8")
        rows2.append({"document_id": f"cninfo:{f.stem}", "stock_code": f.parent.name, "text": t,
                      "content_hash": hashlib.sha256(t.encode("utf-8")).hexdigest()})
    write(OUT / "corpus_cninfo_sample_text.jsonl", rows2)
    with (OUT / "SHA256SUMS.txt").open("w", encoding="utf-8", newline="\n") as f:
        for p in sorted(OUT.glob("corpus_*.jsonl")):
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    print(len(rows), "reasons;", len(rows2), "pdf texts ->", OUT)


if __name__ == "__main__":
    main()
