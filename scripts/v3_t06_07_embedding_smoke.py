"""TS-T06-E3: embedding pipeline smoke test (local CPU now, Colab GPU later).

Builds a small corpus from real sample data (Eastmoney forecast change-reason texts and
parsed cninfo PDFs), runs the resumable runner twice (second run must skip all shards),
and verifies output integrity.

Local CPU (small model, pipeline check only -- NOT a model choice):
  python -B scripts\\v3_t06_07_embedding_smoke.py --pylib <pylib> --model BAAI/bge-small-zh-v1.5 --pooling cls --max-len 512
Colab GPU (candidate model):
  python -B scripts/v3_t06_07_embedding_smoke.py --model Qwen/Qwen3-Embedding-0.6B --pooling last --max-len 2048 --n-reason 2000 --n-pdf 150
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_corpus(n_reason: int, n_pdf: int) -> list:
    import pandas as pd

    docs = []
    p = PROJECT_ROOT / "data" / "text" / "raw" / "eastmoney" / "newpredict_full_2012_2021.parquet"
    if p.exists():
        fc = pd.read_parquet(p)
        fc = fc[fc.CHANGE_REASON_EXPLAIN.fillna("").str.len() > 20].sample(n=min(n_reason, len(fc)), random_state=1)
        for _, r in fc.iterrows():
            t = str(r.CHANGE_REASON_EXPLAIN)
            docs.append({"document_id": f"em_reason:{r.SECURITY_CODE}:{str(r.REPORT_DATE)[:10]}:{str(r.NOTICE_DATE)[:10]}",
                         "text": t, "content_hash": hashlib.sha256(t.encode("utf-8")).hexdigest()})
    txt_dir = PROJECT_ROOT / "data" / "text" / "normalized" / "cninfo_text"
    for f in sorted(txt_dir.glob("*/*.txt"))[:n_pdf]:
        t = f.read_text(encoding="utf-8")
        docs.append({"document_id": f"cninfo:{f.stem}", "text": t, "content_hash": hashlib.sha256(t.encode("utf-8")).hexdigest()})
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pylib", default="")
    ap.add_argument("--model", default="BAAI/bge-small-zh-v1.5")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--pooling", default="cls")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n-reason", type=int, default=60)
    ap.add_argument("--n-pdf", type=int, default=12)
    ap.add_argument("--out", default="")
    ap.add_argument("--corpus", default="", help="JSONL files (comma separated) from v3_t06_09_pack_corpus_for_colab.py")
    args = ap.parse_args()
    if args.pylib:
        sys.path.insert(0, args.pylib)
    from tscs_alpha.v3.embeddings.runner import EmbeddingRunner, read_jsonl, verify_output

    if args.corpus:
        docs = []
        for p in args.corpus.split(","):
            docs += read_jsonl(Path(p))
        reasons = [d for d in docs if d["document_id"].startswith("em_reason")][: args.n_reason]
        pdfs = [d for d in docs if d["document_id"].startswith("cninfo")][: args.n_pdf]
        docs = reasons + pdfs
    else:
        docs = build_corpus(args.n_reason, args.n_pdf)
    out = Path(args.out) if args.out else PROJECT_ROOT / "data" / "text" / "embeddings" / ("smoke_" + args.model.replace("/", "__"))
    r = EmbeddingRunner(args.model, args.revision, out, max_len=args.max_len, pooling=args.pooling,
                        batch_size=args.batch, shard_docs=25)
    s1 = r.run(docs)
    s2 = r.run(docs)  # must skip everything
    ver = verify_output(out)
    res = {"model": args.model, "revision_resolved": r.resolved_revision, "device": r.device, "dtype": r.dtype_name,
           "n_docs": len(docs), "first_run": s1, "second_run_skipped_shards": s2["skipped_shards"],
           "second_run_docs_processed": s2["docs"], "integrity": ver}
    rep = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "compute"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"e3_smoke_{r.device}_{args.model.replace('/', '__')}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
