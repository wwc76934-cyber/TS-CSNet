"""Stage 2 Colab L4 Runner: Complete Dual-Model DEV Embeddings (14 Comparable Jobs).

Encodes ALL 7 strictly DEV-only corpora with BOTH:
  1. `Qwen/Qwen3-Embedding-0.6B` (rev 97b0c614..., left padding, last-token pooling, L2 norm)
  2. `BAAI/bge-m3`               (rev 5617a9f6..., right padding, CLS pooling, L2 norm)

Each model is loaded ONCE into VRAM and reused across all 7 corpora to eliminate reload waste,
while preserving resumable `.done` shards, strict DEV partition guards, and token-weighted
multi-chunk L2 aggregation for long risk PDFs!
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

PACK_DIR = Path("/content/t08_dev_pack")
OUT_ROOT = Path("/content/t08_output")
CODE_DIR = Path("/content/tscs_v3_code")
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import torch
from tscs_alpha.v3.embeddings.runner import (
    DEV_ALLOWED_PARTITIONS,
    EmbeddingRunner,
    assert_allowed_partitions,
    read_jsonl,
    verify_output,
)

CORPORA_SPECS = [
    ("dev_forecasts_orig", "dev_forecasts_orig_7041.jsonl", 1024, 500, 128),
    ("dev_forecasts_p4_anon", "dev_forecasts_p4_anon_7041.jsonl", 1024, 500, 128),
    ("dev_forecasts_p5_denum", "dev_forecasts_p5_denum_7041.jsonl", 1024, 500, 128),
    ("dev_risk_titles_all", "dev_risk_titles_all_4256.jsonl", 512, 500, 192),
    ("dev_risk_matched282_title", "dev_risk_matched282_title_only.jsonl", 512, 300, 192),
    ("dev_risk_matched282_body", "dev_risk_matched282_body_only.jsonl", 1024, 150, 48),
    ("dev_risk_matched282_title_body", "dev_risk_matched282_title_body.jsonl", 1024, 150, 48),
]

MODEL_SPECS = [
    ("qwen3_0.6b", "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "last"),
    ("bge_m3", "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "cls"),
]


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    props = torch.cuda.get_device_properties(0)
    cap = torch.cuda.get_device_capability(0)
    dtype = "bfloat16" if (cap[0] >= 8 and torch.cuda.is_bf16_supported()) else "float16"
    emb_root = OUT_ROOT / "embeddings"
    emb_root.mkdir(parents=True, exist_ok=True)

    # Pre-load and partition-verify all 7 DEV corpora once
    corpora_cache = {}
    for cname, cfile, _, _, _ in CORPORA_SPECS:
        docs = read_jsonl(PACK_DIR / cfile)
        assert_allowed_partitions(docs, allowed_partitions=DEV_ALLOWED_PARTITIONS)
        corpora_cache[cname] = docs
    print(f"Pre-loaded & verified {len(corpora_cache)} DEV-only corpora on {props.name} SM={cap} ({dtype})", flush=True)

    t_global = time.time()
    all_summaries = {}

    vram_gb = props.total_memory / (1024 ** 3)
    bs_scale = 1.0 if vram_gb >= 35 else 0.5

    for mtag, mid, rev, pool in MODEL_SPECS:
        print(f"\n=== Loading {mid} (rev={rev[:10]}, pooling={pool}, vram={vram_gb:.1f}GB) ===", flush=True)
        t_m = time.time()
        # Instantiate runner ONCE per model and swap output/max_len/shard_docs cleanly per job!
        first_out = emb_root / f"{CORPORA_SPECS[0][0]}_{mtag}"
        runner = EmbeddingRunner(
            model_id=mid, revision=rev, out_dir=first_out, max_len=1024, overlap=64,
            pooling=pool, batch_size=max(8, int(64 * bs_scale)), dtype=dtype, shard_docs=500, max_chunks_per_doc=32,
        )
        print(f"  Model loaded in {time.time() - t_m:.1f}s | dim={runner.embedding_dimension} | pad={runner.tok.padding_side}", flush=True)

        for cname, cfile, mlen, sdocs, bs in CORPORA_SPECS:
            job_id = f"{cname}_{mtag}"
            out_dir = emb_root / job_id
            out_dir.mkdir(parents=True, exist_ok=True)
            runner.out = out_dir
            runner.max_len = int(mlen)
            runner.shard_docs = int(sdocs)
            runner.batch_size = max(4, int(bs * bs_scale))
            runner.chunking_version = f"tok_slide_v2_max{mlen}_ov64_cap32"

            docs = corpora_cache[cname]
            t0 = time.time()
            stats = runner.run(docs, allowed_partitions=DEV_ALLOWED_PARTITIONS, write_doc_aggregated=True)
            ver = verify_output(out_dir)
            assert not ver["bad_shards"], f"Corrupted shards in {job_id}: {ver['bad_shards']}"
            man = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            dt = time.time() - t0
            all_summaries[job_id] = {
                "model_id": mid,
                "revision_resolved": runner.resolved_revision,
                "pooling": pool,
                "n_docs": len(docs),
                "n_docs_aggregated": man.get("n_docs_aggregated"),
                "n_chunks_total": man.get("n_chunks_total"),
                "multi_chunk_rate": man.get("multi_chunk_rate"),
                "truncation_or_cap_rate": man.get("truncation_or_cap_rate"),
                "input_tokens_mean": man.get("input_tokens_mean"),
                "input_tokens_p95": man.get("input_tokens_p95"),
                "input_tokens_max": man.get("input_tokens_max"),
                "doc_coverage_rate": man.get("doc_coverage_rate"),
                "embedding_dimension": man.get("embedding_dimension"),
                "docs_per_s": round(stats.get("docs_per_s", 0.0), 1),
                "tokens_per_s": round(stats.get("tokens_per_s", 0.0), 1),
                "elapsed_sec": round(dt, 1),
                "shards": ver["shards"],
            }
            print(
                f"  [DONE] {job_id:42s} n={len(docs):4d} chunks={man.get('n_chunks_total',0):5d} "
                f"multi={100*man.get('multi_chunk_rate',0):4.1f}% {dt:5.1f}s ({stats.get('docs_per_s',0):.1f} doc/s)",
                flush=True,
            )

        del runner
        torch.cuda.empty_cache()

    summary = {
        "total_elapsed_sec": round(time.time() - t_global, 1),
        "gpu": props.name,
        "dtype": dtype,
        "n_jobs": len(all_summaries),
        "jobs": all_summaries,
    }
    (emb_root / "batch_embeddings_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSTAGE 2 COMPLETE: {len(all_summaries)}/14 dual-model DEV embedding jobs in {summary['total_elapsed_sec']}s!", flush=True)


if __name__ == "__main__":
    main()
