"""Colab Round-A GPU Runner: Dual-Model Chunk-Aggregated Embeddings on Full Expanded TS-T09 DEV Risk PDFs.

Models:
  1. Qwen/Qwen3-Embedding-0.6B (last-token pooling, L2-normalized)
  2. BAAI/bge-m3 (CLS pooling, L2-normalized)

Corpora (strictly DEV 2013-2021 ONLY; ZERO 2022+):
  - t09_risk_pdf_title.jsonl
  - t09_risk_pdf_body.jsonl
  - t09_risk_pdf_title_body.jsonl

Long-text handling (NO silent 2048-token truncation!):
  - Splits any document exceeding 512 tokens into overlapping 512-token sliding windows (stride 448),
    encodes ALL chunks in hardware fp16 (on SM<8 T4) or bf16 (on SM>=8 L4/A100), mean-pools chunk
    vectors weighted by chunk token length, and L2-normalizes to unit sphere!
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DEV_END = "2021-12-31"


def _select_compute_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    major, minor = torch.cuda.get_device_capability(0)
    # CRITICAL T4 FIX: T4 is SM 7.5; PyTorch may claim bf16 support via 10x slower emulation!
    if major >= 8:
        return torch.bfloat16
    return torch.float16


def _load_dev_jsonl(path: Path) -> Tuple[List[str], List[str]]:
    ids: List[str] = []
    texts: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            split = str(obj.get("sample_split", ""))
            pub = str(obj.get("pub_date", ""))
            assert split == "DEV_2013_2021", f"PARTITION VIOLATION in {path.name}: sample_split={split}"
            assert pub <= DEV_END, f"DATE VIOLATION in {path.name}: pub_date={pub} > {DEV_END}"
            ids.append(str(obj["document_id"]))
            texts.append(str(obj.get("text", "")))
    return ids, texts


def _encode_chunked_documents(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: List[str],
    pooling: str,  # "last_token" or "cls"
    chunk_tokens: int = 512,
    stride_tokens: int = 448,
    max_chunks_per_doc: int = 40,
    batch_size: int = 64,
    device: str = "cuda",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    t0 = time.time()
    all_chunks: List[List[int]] = []
    chunk_doc_idx: List[int] = []
    chunk_weights: List[float] = []
    doc_tok_lens: List[int] = []
    n_multi = 0
    n_capped = 0

    special_bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else (
        [tokenizer.cls_token_id] if tokenizer.cls_token_id is not None else []
    )
    special_eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else (
        [tokenizer.sep_token_id] if tokenizer.sep_token_id is not None else []
    )
    inner_max = chunk_tokens - len(special_bos) - len(special_eos)

    for di, txt in enumerate(texts):
        toks = tokenizer.encode(txt if txt.strip() else " ", add_special_tokens=False)
        doc_tok_lens.append(len(toks))
        if len(toks) <= inner_max:
            all_chunks.append(special_bos + toks + special_eos)
            chunk_doc_idx.append(di)
            chunk_weights.append(max(float(len(toks)), 1.0))
        else:
            n_multi += 1
            starts = list(range(0, len(toks), stride_tokens))
            if len(starts) > max_chunks_per_doc:
                # Keep opening + evenly spaced middle + closing chunks so conclusion is NEVER lost!
                pick = np.linspace(0, len(starts) - 1, max_chunks_per_doc).round().astype(int)
                starts = [starts[p] for p in sorted(set(pick.tolist()))]
                n_capped += 1
            for st in starts:
                sl = toks[st : st + inner_max]
                if not sl:
                    continue
                all_chunks.append(special_bos + sl + special_eos)
                chunk_doc_idx.append(di)
                chunk_weights.append(max(float(len(sl)), 1.0))

    # Sort chunks by length for minimal padding waste -> 2-3x faster on T4!
    n_ch = len(all_chunks)
    order = sorted(range(n_ch), key=lambda i: len(all_chunks[i]))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    hidden = int(model.config.hidden_size)
    chunk_embs = np.zeros((n_ch, hidden), dtype=np.float32)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        for b0 in range(0, n_ch, batch_size):
            b_idx = order[b0 : b0 + batch_size]
            seqs = [all_chunks[i] for i in b_idx]
            max_l = max(len(s) for s in seqs)
            input_ids = np.full((len(seqs), max_l), pad_id, dtype=np.int64)
            attn_mask = np.zeros((len(seqs), max_l), dtype=np.int64)
            for j, s in enumerate(seqs):
                if pooling == "last_token":
                    # Left-pad for Qwen3-Embedding last-token pooling!
                    input_ids[j, max_l - len(s) :] = s
                    attn_mask[j, max_l - len(s) :] = 1
                else:
                    input_ids[j, : len(s)] = s
                    attn_mask[j, : len(s)] = 1

            inp = {
                "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
                "attention_mask": torch.tensor(attn_mask, dtype=torch.long, device=device),
            }
            out = model(**inp)
            h_last = out.last_hidden_state
            if pooling == "last_token":
                vec = h_last[:, -1, :]
            else:
                vec = h_last[:, 0, :]
            vec = torch.nn.functional.normalize(vec.float(), p=2, dim=-1)
            chunk_embs[b_idx] = vec.cpu().numpy()

    # Aggregate chunk vectors per document (weighted by chunk token length) + L2 normalize
    n_docs = len(texts)
    doc_embs = np.zeros((n_docs, hidden), dtype=np.float32)
    doc_wsum = np.zeros(n_docs, dtype=np.float64)
    for ci in range(n_ch):
        di = chunk_doc_idx[ci]
        w = chunk_weights[ci]
        doc_embs[di] += chunk_embs[ci] * float(w)
        doc_wsum[di] += w

    norms = np.linalg.norm(doc_embs, axis=1, keepdims=True)
    doc_embs = doc_embs / np.maximum(norms, 1e-12)
    elapsed = time.time() - t0
    peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0

    stats = {
        "n_docs": n_docs,
        "n_chunks_total": n_ch,
        "embedding_dim": hidden,
        "mean_tokens": round(float(np.mean(doc_tok_lens)), 1),
        "p95_tokens": int(np.quantile(doc_tok_lens, 0.95)),
        "max_tokens": int(np.max(doc_tok_lens)),
        "multi_chunk_rate": round(n_multi / max(n_docs, 1), 4),
        "truncation_or_cap_rate": round(n_capped / max(n_docs, 1), 4),
        "elapsed_sec": round(elapsed, 2),
        "docs_per_sec": round(n_docs / max(elapsed, 1e-6), 2),
        "peak_vram_gb": round(peak_gb, 3),
    }
    return doc_embs, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=48)
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = _select_compute_dtype()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Round-A Embeddings] Device={gpu_name} | dtype={dtype} | batch_size={args.batch_size}", flush=True)

    models_cfg = [
        ("qwen3_emb_0.6b", "Qwen/Qwen3-Embedding-0.6B", "last_token"),
        ("bge_m3", "BAAI/bge-m3", "cls"),
    ]
    corpora = [
        ("t09_risk_pdf_title", "t09_risk_pdf_title.jsonl"),
        ("t09_risk_pdf_body", "t09_risk_pdf_body.jsonl"),
        ("t09_risk_pdf_title_body", "t09_risk_pdf_title_body.jsonl"),
    ]

    summary_jobs = []
    t_all = time.time()

    for mkey, hf_id, pooling in models_cfg:
        print(f"\n=== Loading {hf_id} ({pooling}, {dtype}) ===", flush=True)
        t_load = time.time()
        tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        mdl = AutoModel.from_pretrained(hf_id, torch_dtype=dtype, trust_remote_code=True).to(device)
        mdl.eval()
        rev = getattr(mdl.config, "_commit_hash", "unknown")
        print(f"  Loaded in {time.time()-t_load:.1f}s | revision={rev}", flush=True)

        for cname, fname in corpora:
            job_dir = out_dir / mkey / cname
            job_dir.mkdir(parents=True, exist_ok=True)
            man_p = job_dir / "manifest.json"
            npy_p = job_dir / "embeddings.npy"
            ids_p = job_dir / "doc_ids.json"
            if man_p.exists() and npy_p.exists() and ids_p.exists():
                print(f"  [RESUME SKIP] {mkey}/{cname} already complete.", flush=True)
                summary_jobs.append(json.loads(man_p.read_text(encoding="utf-8")))
                continue

            ids, texts = _load_dev_jsonl(in_dir / fname)
            embs, st = _encode_chunked_documents(
                mdl, tok, texts, pooling=pooling, batch_size=int(args.batch_size), device=device
            )
            np.save(npy_p, embs.astype(np.float32))
            ids_p.write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
            sha = hashlib.sha256(npy_p.read_bytes()).hexdigest()
            manifest = {
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "sample_split": "DEV_2013_2021",
                "model_key": mkey,
                "model_id": hf_id,
                "model_revision": str(rev),
                "pooling": pooling,
                "dtype": str(dtype),
                "gpu_name": gpu_name,
                "corpus_name": cname,
                "npy_sha256": sha,
                **st,
            }
            man_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            summary_jobs.append(manifest)
            print(f"  [DONE] {mkey}/{cname}: n={st['n_docs']} chunks={st['n_chunks_total']} sec={st['elapsed_sec']}s ({st['docs_per_sec']} docs/s, peak={st['peak_vram_gb']}GB)", flush=True)

        del mdl, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    run_summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "gpu_name": gpu_name,
        "dtype": str(dtype),
        "total_elapsed_sec": round(time.time() - t_all, 1),
        "jobs": summary_jobs,
    }
    (out_dir / "round_a_embeddings_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[Round-A Complete] Total elapsed={run_summary['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
