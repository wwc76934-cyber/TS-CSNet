"""Resumable, sharded text-embedding runner with strict DEV partition guard and chunk-level
token-weighted document aggregation (TS-T07 / TS-T08 Round-1).

Design guarantees:
  * Model pinned by repo id + revision; manifest records model, revision, tokenizer_revision,
    dtype, pooling, padding_side, max_len, overlap, aggregation_method, token length stats,
    truncation stats, and data fingerprint (sha256 over document_id + content_hash).
  * Strict partition guard (`allowed_partitions=("DEV_2013_2021",)` by default): refuses any
    non-DEV document (`TEXT_CONFIRM_2022_2025`, `HOLDOUT_2026`, or unspecified) before
    encoding starts!
  * Long documents are NEVER silently truncated at `max_len`: `chunk()` slides over the full
    token sequence with `overlap` tokens, encodes every chunk, preserves traceable chunk-level
    shards (`shard_*.npz` + `shard_*.parquet` + `.done`), AND aggregates multi-chunk documents
    back into one token-length-weighted L2-normalized document vector (`doc_embeddings.npy` +
    `doc_index.parquet`) via `aggregate_sharded_embeddings()`.
  * Dynamic batch halving on CUDA OOM; corrupted shards fail fast in `verify_output()`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DEV_ALLOWED_PARTITIONS: Tuple[str, ...] = ("DEV_2013_2021",)


def data_fingerprint(docs: List[dict]) -> str:
    h = hashlib.sha256()
    for d in sorted(docs, key=lambda x: str(x["document_id"])):
        h.update(str(d["document_id"]).encode("utf-8"))
        ch = d.get("content_hash") or hashlib.sha256(str(d.get("text", "")).encode("utf-8")).hexdigest()
        h.update(str(ch).encode("utf-8"))
    return h.hexdigest()


def read_jsonl(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def assert_allowed_partitions(
    docs: Sequence[dict],
    allowed_partitions: Optional[Iterable[str]] = DEV_ALLOWED_PARTITIONS,
) -> List[str]:
    """Enforce strict split_partition isolation (blocks 2022-2025 TEXT_CONFIRM / 2026 leakage)."""
    parts = sorted({str(d.get("split_partition", "")).strip() or "MISSING" for d in docs})
    if allowed_partitions is None:
        return parts
    allowed = {str(x).strip() for x in allowed_partitions}
    bad = [p for p in parts if p not in allowed]
    if bad:
        raise ValueError(
            f"Partition guard violation! Found disallowed split_partition values {bad}; "
            f"allowed={sorted(allowed)}."
        )
    return parts


class EmbeddingRunner:
    def __init__(
        self,
        model_id: str,
        revision: Optional[str],
        out_dir: Path,
        max_len: int = 1024,
        overlap: int = 64,
        pooling: str = "last",
        batch_size: int = 16,
        dtype: str = "auto",
        instruction: str = "",
        shard_docs: int = 500,
        device: Optional[str] = None,
        max_chunks_per_doc: int = 32,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype == "auto":
            if self.device == "cuda":
                cap = torch.cuda.get_device_capability(0)
                tdtype = torch.bfloat16 if (cap[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
            else:
                tdtype = torch.float32
        else:
            tdtype = getattr(torch, dtype)
        self.tok = AutoTokenizer.from_pretrained(
            model_id,
            revision=revision,
            padding_side="left" if pooling == "last" else "right",
        )
        self.model = AutoModel.from_pretrained(model_id, revision=revision, dtype=tdtype).to(self.device).eval()
        self.model_id, self.revision = model_id, revision
        self.resolved_revision = getattr(self.model.config, "_commit_hash", None) or revision
        self.tokenizer_revision = getattr(self.tok, "init_kwargs", {}).get("revision") or self.resolved_revision
        self.embedding_dimension = int(getattr(self.model.config, "hidden_size", 0) or 0)
        self.max_len, self.overlap, self.pooling = int(max_len), int(overlap), str(pooling)
        self.batch_size, self.instruction, self.shard_docs = int(batch_size), str(instruction), int(shard_docs)
        self.max_chunks_per_doc = int(max_chunks_per_doc)
        self.dtype_name = str(tdtype).replace("torch.", "")
        self.chunking_version = f"tok_slide_v2_max{max_len}_ov{overlap}_cap{max_chunks_per_doc}"
        self.aggregation_method = "chunk_tok_weighted_mean_l2"
        self.normalization = "l2"
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)

    # ---------- chunking ----------
    def chunk(self, text: str) -> Tuple[List[Dict], int, bool]:
        """Split text into overlapping token windows. Returns (chunks, full_token_count, was_capped)."""
        raw = str(text or "")
        if not raw.strip():
            raw = "无内容"
        # Tokenize full sequence without silent truncation so we measure true length and chunk faithfully
        ids = self.tok(raw, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        tok_ids, offs = ids["input_ids"], ids["offset_mapping"]
        total_tokens = len(tok_ids)
        if total_tokens == 0:
            return [{"tok_start": 0, "tok_end": 1, "char_start": 0, "char_end": len(raw), "text": raw}], 1, False
        usable = max(32, self.max_len - 16)
        step = max(1, usable - self.overlap)
        chunks: List[Dict] = []
        was_capped = False
        for s in range(0, total_tokens, step):
            if len(chunks) >= self.max_chunks_per_doc:
                was_capped = True
                break
            e = min(total_tokens, s + usable)
            c0 = int(offs[s][0])
            c1 = int(offs[e - 1][1])
            seg = raw[c0:c1] if c1 > c0 else raw
            chunks.append({
                "tok_start": int(s),
                "tok_end": int(e),
                "char_start": c0,
                "char_end": c1,
                "text": seg,
            })
            if e == total_tokens:
                break
        return chunks, int(total_tokens), was_capped

    # ---------- encoding ----------
    def _encode(self, texts: List[str]) -> np.ndarray:
        torch = self.torch
        enc = self.tok(
            [self.instruction + t for t in texts],
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        ).to(self.device)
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
        if not texts:
            return np.zeros((0, self.embedding_dimension), dtype=np.float16)
        # Sort by character length to minimize padding waste (3-5x faster), then restore exact original order!
        order = np.argsort([len(t) for t in texts], kind="mergesort")
        texts_sorted = [texts[int(k)] for k in order]
        out, i, bs = [], 0, self.batch_size
        while i < len(texts_sorted):
            try:
                out.append(self._encode(texts_sorted[i : i + bs]))
                i += bs
            except RuntimeError as e:  # CUDA OOM -> halve batch
                if "out of memory" in str(e).lower() and bs > 1:
                    self.torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
                    continue
                raise
        self.batch_size = bs
        mat_sorted = np.concatenate(out)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        return mat_sorted[inv]

    # ---------- run ----------
    def run(
        self,
        docs: List[dict],
        allowed_partitions: Optional[Iterable[str]] = DEV_ALLOWED_PARTITIONS,
        write_doc_aggregated: bool = True,
    ) -> dict:
        import pandas as pd

        parts = assert_allowed_partitions(docs, allowed_partitions=allowed_partitions)
        fp = data_fingerprint(docs)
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
            "max_chunks_per_doc": getattr(self, "max_chunks_per_doc", 32),
            "chunking_version": getattr(self, "chunking_version", "tok_slide_v2"),
            "aggregation_method": getattr(self, "aggregation_method", "chunk_tok_weighted_mean_l2"),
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
        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        docs_sorted = sorted(docs, key=lambda x: str(x["document_id"]))
        stats = {
            "docs": 0,
            "chunks": 0,
            "tokens": 0,
            "seconds": 0.0,
            "skipped_shards": 0,
            "errors": 0,
            "docs_multi_chunk": 0,
            "docs_capped": 0,
        }
        if self.device == "cuda":
            self.torch.cuda.reset_peak_memory_stats()

        for si in range(0, len(docs_sorted), self.shard_docs):
            name = f"shard_{si // self.shard_docs:05d}"
            if (self.out / f"{name}.done").exists():
                stats["skipped_shards"] += 1
                continue
            part = docs_sorted[si : si + self.shard_docs]
            rows, texts = [], []
            for d in part:
                try:
                    chunks, full_toks, was_capped = self.chunk(d.get("text", ""))
                    if len(chunks) > 1:
                        stats["docs_multi_chunk"] += 1
                    if was_capped:
                        stats["docs_capped"] += 1
                    for ci, c in enumerate(chunks):
                        rows.append({
                            "document_id": str(d["document_id"]),
                            "base_document_id": str(d.get("base_document_id", d["document_id"])),
                            "event_id": str(d.get("event_id", "")),
                            "content_hash": str(d.get("content_hash", "")),
                            "partition": str(d.get("split_partition", "")),
                            "chunk": int(ci),
                            "n_chunks_doc": int(len(chunks)),
                            "doc_total_tokens": int(full_toks),
                            "was_capped": bool(was_capped),
                            "tok_start": int(c["tok_start"]),
                            "tok_end": int(c["tok_end"]),
                            "char_start": int(c["char_start"]),
                            "char_end": int(c["char_end"]),
                        })
                        texts.append(c["text"])
                except Exception as e:
                    stats["errors"] += 1
                    with open(self.out / "errors.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"document_id": str(d.get("document_id")), "error": str(e)[:300]}) + "\n")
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

        # Always compute doc-level coverage & token audit across all shards (including resumed ones!)
        if write_doc_aggregated:
            agg_vecs, agg_meta, agg_stats = aggregate_sharded_embeddings(self.out, save_cache=True)
            manifest.update(agg_stats)
            manifest["doc_coverage_rate"] = round(len(agg_meta) / max(len(docs_sorted), 1), 6)
            mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            stats["doc_aggregated_count"] = int(len(agg_meta))
            stats["doc_coverage_rate"] = manifest["doc_coverage_rate"]

        (self.out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        return stats


def verify_output(out_dir: Path) -> dict:
    """Integrity check: every .done shard has npz+parquet with matching rows, finite values, and hash."""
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


def aggregate_sharded_embeddings(
    out_dir: Path,
    save_cache: bool = False,
) -> Tuple[np.ndarray, "pd.DataFrame", Dict[str, object]]:
    """Aggregate verified chunk-level shards into 1 token-weighted L2-normalized vector per document_id.

    Long documents split into K chunks are faithfully aggregated across all K chunks rather than
    silently truncated to the first window!
    """
    import pandas as pd

    out_dir = Path(out_dir)
    ver = verify_output(out_dir)
    if ver["bad_shards"]:
        raise RuntimeError(f"Corrupted shards in {out_dir}: {ver['bad_shards']}")
    if ver["shards"] == 0:
        raise FileNotFoundError(f"No verified shard_*.done files in {out_dir}")

    vec_parts: List[np.ndarray] = []
    meta_parts: List[pd.DataFrame] = []
    for done in sorted(out_dir.glob("shard_*.done")):
        name = done.stem
        vec_parts.append(np.load(out_dir / f"{name}.npz")["vectors"].astype(np.float32))
        meta_parts.append(pd.read_parquet(out_dir / f"{name}.parquet"))

    all_v = np.vstack(vec_parts)
    all_m = pd.concat(meta_parts, ignore_index=True)
    all_m["tok_len"] = np.maximum(all_m["tok_end"].astype(int) - all_m["tok_start"].astype(int), 1)

    dim = int(all_v.shape[1])
    doc_ids: List[str] = []
    doc_rows: List[Dict[str, object]] = []
    doc_vecs: List[np.ndarray] = []

    for did, grp in all_m.groupby("document_id", sort=True):
        idx = grp.index.to_numpy(dtype=int)
        w = grp["tok_len"].to_numpy(dtype=np.float32)
        w = w / max(float(w.sum()), 1.0)
        v_agg = (all_v[idx] * w[:, None]).sum(axis=0)
        norm = float(np.linalg.norm(v_agg))
        if norm > 1e-12:
            v_agg = v_agg / norm
        doc_vecs.append(v_agg.astype(np.float32))
        first = grp.iloc[0]
        full_toks = int(first["doc_total_tokens"]) if "doc_total_tokens" in grp.columns else int(grp["tok_end"].max())
        eff_toks = int(grp["tok_end"].max())
        was_capped = bool(first["was_capped"]) if "was_capped" in grp.columns else False
        doc_ids.append(str(did))
        doc_rows.append({
            "row_idx": len(doc_ids) - 1,
            "document_id": str(did),
            "base_document_id": str(first["base_document_id"]) if "base_document_id" in grp.columns else str(did),
            "partition": str(first.get("partition", "")),
            "n_chunks": int(len(grp)),
            "doc_total_tokens": full_toks,
            "effective_tokens_covered": min(eff_toks, full_toks),
            "was_capped": was_capped,
        })

    mat = np.vstack(doc_vecs) if doc_vecs else np.zeros((0, dim), dtype=np.float32)
    doc_df = pd.DataFrame(doc_rows)
    tok_arr = doc_df["doc_total_tokens"].to_numpy(dtype=np.float64) if len(doc_df) else np.array([0.0])
    agg_stats: Dict[str, object] = {
        "n_docs_aggregated": int(len(doc_df)),
        "n_chunks_total": int(len(all_m)),
        "n_docs_multi_chunk": int((doc_df["n_chunks"] > 1).sum()) if len(doc_df) else 0,
        "multi_chunk_rate": round(float((doc_df["n_chunks"] > 1).mean()), 4) if len(doc_df) else 0.0,
        "n_docs_capped": int(doc_df["was_capped"].sum()) if len(doc_df) else 0,
        "truncation_or_cap_rate": round(float(doc_df["was_capped"].mean()), 4) if len(doc_df) else 0.0,
        "input_tokens_mean": round(float(np.mean(tok_arr)), 1),
        "input_tokens_p50": round(float(np.quantile(tok_arr, 0.50)), 1),
        "input_tokens_p95": round(float(np.quantile(tok_arr, 0.95)), 1),
        "input_tokens_max": int(np.max(tok_arr)),
        "embedding_dimension": dim,
    }
    if save_cache:
        np.save(out_dir / "doc_embeddings.npy", mat.astype(np.float16))
        doc_df.to_parquet(out_dir / "doc_index.parquet", index=False)
    return mat, doc_df, agg_stats
