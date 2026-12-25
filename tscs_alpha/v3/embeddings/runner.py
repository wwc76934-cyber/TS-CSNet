"""Resumable, sharded text-embedding runner (local CPU smoke test and Colab GPU).

Design goals (TS-T06-E3):
  * model pinned by repo id + revision; manifest records model, revision, dtype, pooling,
    max_len, data fingerprint (sha256 over document_id + content_hash)
  * input: JSONL with {document_id, text, content_hash, ...}; long text is chunked by
    tokens with overlap; output keeps one vector per chunk plus chunk offsets, so the
    evidence span of every vector stays traceable
  * output shards (npz + parquet meta) written atomically; finished shards are skipped
  * dynamic batch: halves the batch on CUDA OOM and retries; errors go to errors.jsonl
  * throughput statistics (docs/s, tokens/s, peak memory) in stats.json

Pooling: "last" (Qwen3-Embedding: last non-pad token, left padding) or "mean"/"cls".
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Dict, Iterable, List, Optional

import numpy as np


def data_fingerprint(docs: List[dict]) -> str:
    h = hashlib.sha256()
    for d in sorted(docs, key=lambda x: x["document_id"]):
        h.update(d["document_id"].encode())
        h.update((d.get("content_hash") or hashlib.sha256(d["text"].encode("utf-8")).hexdigest()).encode())
    return h.hexdigest()


def read_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


class EmbeddingRunner:
    def __init__(self, model_id: str, revision: Optional[str], out_dir: Path, max_len: int = 1024,
                 overlap: int = 64, pooling: str = "last", batch_size: int = 16, dtype: str = "auto",
                 instruction: str = "", shard_docs: int = 500, device: Optional[str] = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype == "auto":
            # T4 has no bf16; fp16 on any CUDA, fp32 on CPU
            tdtype = torch.float16 if self.device == "cuda" else torch.float32
        else:
            tdtype = getattr(torch, dtype)
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left" if pooling == "last" else "right")
        self.model = AutoModel.from_pretrained(model_id, revision=revision, torch_dtype=tdtype).to(self.device).eval()
        self.model_id, self.revision = model_id, revision
        self.resolved_revision = getattr(self.model.config, "_commit_hash", None) or revision
        self.tokenizer_revision = getattr(self.tok, "init_kwargs", {}).get("revision") or self.resolved_revision
        self.embedding_dimension = int(getattr(self.model.config, "hidden_size", 0) or 0)
        self.max_len, self.overlap, self.pooling = max_len, overlap, pooling
        self.batch_size, self.instruction, self.shard_docs = batch_size, instruction, shard_docs
        self.dtype_name = str(tdtype).replace("torch.", "")
        self.chunking_version = f"tok_slide_v1_max{max_len}_ov{overlap}"
        self.normalization = "l2"
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)

    # ---------- chunking ----------
    def chunk(self, text: str) -> List[Dict]:
        ids = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        tok_ids, offs = ids["input_ids"], ids["offset_mapping"]
        if not tok_ids:
            return []
        step = max(1, self.max_len - 16 - self.overlap)
        chunks = []
        for s in range(0, len(tok_ids), step):
            e = min(len(tok_ids), s + self.max_len - 16)
            chunks.append({"tok_start": s, "tok_end": e, "char_start": offs[s][0], "char_end": offs[e - 1][1],
                           "text": text[offs[s][0]: offs[e - 1][1]]})
            if e == len(tok_ids):
                break
        return chunks

    # ---------- encoding ----------
    def _encode(self, texts: List[str]) -> np.ndarray:
        torch = self.torch
        enc = self.tok([self.instruction + t for t in texts], padding=True, truncation=True,
                       max_length=self.max_len, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            h = self.model(**enc).last_hidden_state
            if self.pooling == "last":
                v = h[:, -1]  # left padding -> last position is the last real token
            elif self.pooling == "cls":
                v = h[:, 0]
            else:
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            v = torch.nn.functional.normalize(v.float(), p=2, dim=-1)
        return v.cpu().numpy().astype(np.float16)

    def encode_batched(self, texts: List[str]) -> np.ndarray:
        out, i, bs = [], 0, self.batch_size
        while i < len(texts):
            try:
                out.append(self._encode(texts[i:i + bs]))
                i += bs
            except RuntimeError as e:  # CUDA OOM -> halve batch
                if "out of memory" in str(e).lower() and bs > 1:
                    self.torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
                    continue
                raise
        self.batch_size = bs
        return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float16)

    # ---------- run ----------
    def run(self, docs: List[dict]) -> dict:
        import pandas as pd

        fp = data_fingerprint(docs)
        parts = sorted({str(d.get("split_partition", "unspecified")) for d in docs})
        manifest = {
            "model_id": self.model_id,
            "revision_requested": getattr(self, "revision", None),
            "revision_resolved": getattr(self, "resolved_revision", "unknown"),
            "tokenizer_revision": getattr(self, "tokenizer_revision", "unknown"),
            "dtype": getattr(self, "dtype_name", "unknown"),
            "pooling": getattr(self, "pooling", "mean"),
            "padding_side": getattr(getattr(self, "tok", None), "padding_side", "unknown"),
            "max_len": getattr(self, "max_len", 512),
            "overlap": getattr(self, "overlap", 64),
            "chunking_version": getattr(self, "chunking_version", "v2_token_stride"),
            "normalization": getattr(self, "normalization", "l2"),
            "embedding_dimension": getattr(self, "embedding_dimension", None),
            "instruction": getattr(self, "instruction", ""),
            "data_fingerprint": fp,
            "n_docs": len(docs),
            "partitions": parts,
            "device": getattr(self, "device", "unknown"),
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        mpath = self.out / "manifest.json"
        if mpath.exists():
            old = json.loads(mpath.read_text(encoding="utf-8"))
            keys = ("model_id", "revision_resolved", "pooling", "max_len", "data_fingerprint")
            if any(old.get(k) != manifest.get(k) for k in keys):
                raise RuntimeError(f"manifest mismatch in {self.out}; use a new out_dir")
        mpath.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        docs = sorted(docs, key=lambda x: x["document_id"])
        stats = {"docs": 0, "chunks": 0, "tokens": 0, "seconds": 0.0, "skipped_shards": 0, "errors": 0}
        if self.device == "cuda":
            self.torch.cuda.reset_peak_memory_stats()
        for si in range(0, len(docs), self.shard_docs):
            name = f"shard_{si // self.shard_docs:05d}"
            if (self.out / f"{name}.done").exists():
                stats["skipped_shards"] += 1
                continue
            part = docs[si: si + self.shard_docs]
            rows, texts = [], []
            for d in part:
                try:
                    for ci, c in enumerate(self.chunk(d["text"])):
                        rows.append({
                            "document_id": d["document_id"],
                            "event_id": d.get("event_id", ""),
                            "content_hash": d.get("content_hash", ""),
                            "partition": d.get("split_partition", ""),
                            "chunk": ci,
                            "tok_start": c["tok_start"],
                            "tok_end": c["tok_end"],
                            "char_start": c["char_start"],
                            "char_end": c["char_end"],
                        })
                        texts.append(c["text"])
                except Exception as e:
                    stats["errors"] += 1
                    with open(self.out / "errors.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"document_id": d["document_id"], "error": str(e)[:300]}) + "\n")
            t0 = time.time()
            vecs = self.encode_batched(texts)
            dt = time.time() - t0
            tmp = self.out / f"{name}.tmp.npz"
            np.savez_compressed(tmp, vectors=vecs)
            os.replace(tmp, self.out / f"{name}.npz")
            pd.DataFrame(rows).to_parquet(self.out / f"{name}.parquet", index=False)
            (self.out / f"{name}.done").write_text(hashlib.sha256(vecs.tobytes()).hexdigest(), encoding="utf-8")
            stats["docs"] += len(part)
            stats["chunks"] += len(texts)
            stats["tokens"] += int(sum(r["tok_end"] - r["tok_start"] for r in rows))
            stats["seconds"] += dt
        if stats["seconds"] > 0:
            stats["docs_per_s"] = stats["docs"] / stats["seconds"]
            stats["tokens_per_s"] = stats["tokens"] / stats["seconds"]
        if self.device == "cuda":
            stats["peak_mem_gb"] = self.torch.cuda.max_memory_allocated() / 1e9
        stats["final_batch_size"] = self.batch_size
        (self.out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
        return stats


def verify_output(out_dir: Path) -> dict:
    """Integrity check: every .done shard has npz+parquet with matching rows and hash."""
    import pandas as pd

    out_dir = Path(out_dir)
    bad, n = [], 0
    for done in sorted(out_dir.glob("shard_*.done")):
        name = done.stem
        v = np.load(out_dir / f"{name}.npz")["vectors"]
        m = pd.read_parquet(out_dir / f"{name}.parquet")
        ok = (len(v) == len(m)) and hashlib.sha256(v.tobytes()).hexdigest() == done.read_text(encoding="utf-8").strip()
        ok = ok and bool(np.isfinite(v.astype(np.float32)).all())
        n += 1
        if not ok:
            bad.append(name)
    return {"shards": n, "bad_shards": bad}
