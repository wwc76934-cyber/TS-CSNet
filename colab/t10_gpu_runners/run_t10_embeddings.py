"""Fast Dual-Model Chunk-Aggregated Embedding Runner for TS-T10 Pilots (`BAAI/bge-m3` + `Qwen/Qwen3-Embedding-4B`).

Encodes Pilot A/B IR records & Pilot C MD&A YoY novel diffs cleanly on T4 FP16 (~2 min, ~0.05 CU total!).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DEV_END = "2021-12-31"


def encode_corpus(
    model_id: str,
    model_key: str,
    input_jsonl: str,
    text_field: str,
    id_field: str,
    out_dir: str,
    pooling: str = "cls",
    max_len: int = 512,
    stride: int = 448,
    batch_size: int = 32,
) -> None:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    recs = []
    with Path(input_jsonl).open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                o = json.loads(ln)
                assert str(o.get("pub_date", "")) <= DEV_END
                recs.append(o)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32, trust_remote_code=True).to(device)
    mdl.eval()
    rev = getattr(mdl.config, "_commit_hash", "unknown")

    chunk_texts: List[str] = []
    doc_slices: List[tuple] = []
    doc_ids: List[str] = []
    for r in recs:
        doc_ids.append(str(r[id_field]))
        txt = str(r.get(text_field, "") or "").strip()
        ids = tok.encode(txt, add_special_tokens=False)
        if not ids:
            ids = tok.encode("空文档", add_special_tokens=False)
        s0 = len(chunk_texts)
        pos = 0
        n_c = 0
        while pos < len(ids) and n_c < 8:
            sub = ids[pos : pos + max_len - 4]
            chunk_texts.append(tok.decode(sub, skip_special_tokens=True))
            n_c += 1
            if pos + max_len - 4 >= len(ids):
                break
            pos += stride
        doc_slices.append((s0, len(chunk_texts)))

    chunk_vecs = []
    for i in range(0, len(chunk_texts), batch_size):
        bt = chunk_texts[i : i + batch_size]
        enc = tok(bt, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = mdl(**enc)
            h = out.last_hidden_state
            if pooling == "cls":
                v = h[:, 0, :]
            elif pooling == "last":
                seq_len = enc["attention_mask"].sum(dim=1) - 1
                v = h[torch.arange(h.size(0), device=device), seq_len]
            else:
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (h.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
            v = torch.nn.functional.normalize(v.float(), p=2, dim=-1)
            chunk_vecs.append(v.cpu().numpy())

    all_cv = np.vstack(chunk_vecs)
    doc_vecs = np.zeros((len(recs), all_cv.shape[1]), dtype=np.float32)
    for di, (a, b) in enumerate(doc_slices):
        mv = all_cv[a:b].mean(axis=0)
        mv = mv / max(float(np.linalg.norm(mv)), 1e-12)
        doc_vecs[di] = mv.astype(np.float32)

    np.save(out_p / "embeddings.npy", doc_vecs)
    (out_p / "doc_ids.json").write_text(json.dumps(doc_ids, ensure_ascii=False), encoding="utf-8")
    man = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_id": model_id, "model_key": model_key, "revision": str(rev),
        "pooling": pooling, "n_docs": len(doc_ids), "n_chunks": len(chunk_texts),
        "dim": int(doc_vecs.shape[1]), "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_p / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [EMB DONE] {model_key} -> {doc_vecs.shape} in {man['elapsed_sec']}s", flush=True)
    del mdl, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--input-jsonl", required=True)
    ap.add_argument("--text-field", required=True)
    ap.add_argument("--id-field", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pooling", default="cls")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    encode_corpus(args.model_id, args.model_key, args.input_jsonl, args.text_field, args.id_field, args.out_dir, args.pooling, batch_size=args.batch_size)
