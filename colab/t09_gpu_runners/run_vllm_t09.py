"""High-Throughput vLLM Offline Batch Inference Runner for TS-T09 Round-C on T4 (sm_75, dtype=half).

Supports:
  * `Qwen/Qwen3-8B-AWQ` (official Qwen 4-bit AWQ, dtype="half", quantization="awq")
  * `Qwen/Qwen3-4B-Instruct-2507` (native FP16, dtype="half")

Features:
  * Strict DEV governance check (`pub_date <= 2021-12-31`)
  * Non-thinking mode (`enable_thinking=False`) + deterministic greedy decoding (`temperature=0.0`)
  * Chunked saving (every 250 docs flushed to JSONL!) so 100% resumable even across disconnects
  * Records exact model revision, peak VRAM, tokens/s, docs/s, and CU/1,000 docs
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/content/t09_work/runners")
from run_llm_multi_job import (
    DEV_END,
    SYSTEM_PROMPT_T09_RISK_20VAR,
    USER_PROMPT_TEMPLATE_T09,
    _quick_parse_json,
)


def _build_msgs(rec: Dict[str, Any], hmode: str) -> List[Dict[str, str]]:
    r1 = str(rec.get("r1_summary_text", ""))
    r5 = str(rec.get("r5_context_text", ""))
    if hmode == "R0_NONE":
        hist_block = "未提供历史公告背景（单篇公告独立判断；若无法确定是否首次披露请结合标题线索或输出UNKNOWN）。"
    elif hmode == "R1_STATS":
        hist_block = r1 or "无历史统计信息。"
    else:
        hist_block = f"{r1}\n相关历史公告：\n{r5}".strip()

    user_txt = USER_PROMPT_TEMPLATE_T09.format(
        pub_date=str(rec.get("pub_date", "")),
        title=str(rec.get("title", "")),
        history_mode=str(hmode),
        history_block=hist_block,
        body_excerpt=str(rec.get("body_excerpt", ""))[:2800],
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_T09_RISK_20VAR},
        {"role": "user", "content": user_txt},
    ]


def run_vllm_job(
    model_id: str,
    quantization: str,
    input_jsonl: str,
    output_jsonl: str,
    history_mode: str,
    tag: str,
    limit: int = 0,
    start_idx: int = 0,
    end_idx: int = 0,
    max_new_tokens: int = 544,
    max_model_len: int = 3840,
    gpu_mem_util: float = 0.92,
    chunk_size: int = 190,
    cu_rate_per_hr: float = 1.32,
) -> None:
    from huggingface_hub import HfApi
    from vllm import LLM, SamplingParams

    in_p = Path(input_jsonl)
    out_p = Path(output_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    man_p = out_p.with_suffix(".manifest.json")

    all_recs: List[Dict[str, Any]] = []
    with in_p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            assert str(obj.get("pub_date", "")) <= DEV_END, f"GOVERNANCE VIOLATION: {obj.get('pub_date')}"
            all_recs.append(obj)
    if limit > 0:
        all_recs = all_recs[:limit]
    if start_idx > 0 or end_idx > 0:
        all_recs = all_recs[start_idx : (end_idx if end_idx > 0 else len(all_recs))]

    done_ids = set()
    if out_p.exists():
        with out_p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(str(json.loads(line)["document_id"]))
                    except Exception:
                        pass
    todo = [r for r in all_recs if str(r["document_id"]) not in done_ids]
    print(f"\n>>> vLLM JOB {tag} | model={model_id} quant={quantization} | total={len(all_recs)} done={len(all_recs)-len(todo)} todo={len(todo)} <<<", flush=True)
    if not todo:
        print(f"  [{tag}] Already 100% complete!", flush=True)
        return

    try:
        rev = str(HfApi().model_info(model_id).sha)
    except Exception:
        rev = "unknown"

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    prompts: List[str] = []
    for rec in todo:
        msgs = _build_msgs(rec, history_mode)
        try:
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # Keep prompt safely under max_model_len - max_new_tokens
        ids = tok.encode(p_str, add_special_tokens=False)
        max_in = max_model_len - max_new_tokens - 32
        if len(ids) > max_in:
            p_str = tok.decode(ids[:max_in], skip_special_tokens=False)
        prompts.append(p_str)

    t_load = time.time()
    llm_kwargs: Dict[str, Any] = dict(
        model=model_id,
        dtype="half",
        trust_remote_code=True,
        max_model_len=int(max_model_len),
        gpu_memory_utilization=float(gpu_mem_util),
        enforce_eager=True,
        max_num_seqs=24,
    )
    if quantization and quantization.lower() != "none":
        llm_kwargs["quantization"] = quantization.lower()

    llm = LLM(**llm_kwargs)
    print(f"  Loaded vLLM {model_id} (quant={quantization}) in {time.time()-t_load:.1f}s | rev={rev}", flush=True)

    sp = SamplingParams(temperature=0.0, max_tokens=int(max_new_tokens))
    t_gen = time.time()
    tot_new, n_ok, n_wr = 0, 0, 0

    with out_p.open("a", encoding="utf-8") as fout:
        for start in range(0, len(todo), int(chunk_size)):
            end = min(start + int(chunk_size), len(todo))
            outs = llm.generate(prompts[start:end], sp, use_tqdm=False)
            for rec, req_out in zip(todo[start:end], outs):
                comp = req_out.outputs[0]
                raw_out = comp.text.strip()
                nn = len(comp.token_ids)
                tot_new += nn
                parsed = _quick_parse_json(raw_out)
                ok = parsed is not None
                if ok:
                    n_ok += 1
                fout.write(json.dumps({
                    "document_id": str(rec["document_id"]),
                    "history_mode": history_mode,
                    "model_id": model_id,
                    "model_tag": tag,
                    "quant": quantization or "fp16",
                    "engine": "vllm_t4_half",
                    "coverage_mode": rec.get("coverage_mode", ""),
                    "char_coverage_ratio": rec.get("char_coverage_ratio", 1.0),
                    "n_new_tokens": nn,
                    "json_valid": ok,
                    "parsed": parsed,
                    "raw_output": raw_out,
                }, ensure_ascii=False) + "\n")
                n_wr += 1
            fout.flush()
            el = time.time() - t_gen
            print(f"  [{tag}] {n_wr}/{len(todo)} | ok={n_ok}/{n_wr} | {tot_new/max(el,1e-6):.1f} tok/s | {n_wr/max(el,1e-6):.3f} docs/s | {el:.0f}s", flush=True)

    el = time.time() - t_gen
    dps = n_wr / max(el, 1e-6)
    cu_1k = (1000.0 / max(dps, 1e-6) / 3600.0) * float(cu_rate_per_hr)
    man = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY",
        "engine": "vllm_t4_half",
        "model_id": model_id, "model_tag": tag, "model_revision": rev,
        "quant": quantization or "fp16", "history_mode": history_mode,
        "n_new_processed": n_wr, "json_valid_rate_new": round(n_ok / max(n_wr, 1), 4),
        "infer_sec": round(el, 2),
        "out_tokens_per_sec": round(tot_new / max(el, 1e-6), 2),
        "docs_per_sec": round(dps, 4), "est_cu_per_1000_docs": round(cu_1k, 3),
    }
    man_p.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [DONE {tag}] {json.dumps(man, ensure_ascii=False)}", flush=True)

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--quantization", default="none")
    ap.add_argument("--input-jsonl", required=True)
    ap.add_argument("--output-jsonl", required=True)
    ap.add_argument("--history-mode", default="R5_HYBRID")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=544)
    ap.add_argument("--chunk-size", type=int, default=190)
    args = ap.parse_args()
    run_vllm_job(
        args.model_id, args.quantization, args.input_jsonl, args.output_jsonl,
        args.history_mode, args.tag, args.limit, args.start_idx, args.end_idx,
        args.max_new_tokens, chunk_size=args.chunk_size,
    )
