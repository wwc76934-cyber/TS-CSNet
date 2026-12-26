"""High-Throughput vLLM Runner for TS-T10 Forward-Looking Pilot Experiments (Pilot A, B, C & F Contamination).

Supports:
  * `Qwen/Qwen3-8B-AWQ` (T09 anchor, awq, half)
  * `Qwen/Qwen3-14B-AWQ` (14B challenger, awq, half — fits T4 15.4 GiB with max_model_len=3584, max_num_seqs=12!)
  * `internlm/internlm3-8b-instruct-awq` (cross-family non-Qwen challenger, awq, half)
  * `casperhansen/deepseek-r1-distill-qwen-7b-awq` (reasoning-distilled challenger, awq, half)

Strictly enforces DEV boundary (`pub_date <= 2021-12-31`), deterministic `temperature=0.0`,
non-thinking mode on Qwen3 (`enable_thinking=False`), chunked JSONL flushing, and complete manifests.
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
os.environ.setdefault("VLLM_USE_V1", "0")

import torch
if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
    os.environ.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")
from transformers import AutoTokenizer

sys.path.insert(0, "/content/t10_work/code")
from pilot_schemas import (
    SYSTEM_PROMPT_PILOT_A,
    SYSTEM_PROMPT_PILOT_B,
    SYSTEM_PROMPT_PILOT_C,
    quick_parse_json,
)

DEV_END = "2021-12-31"


def _build_messages(rec: Dict[str, Any], task: str) -> List[Dict[str, str]]:
    pdate = str(rec.get("prompt_pub_date") or rec.get("pub_date", ""))
    if task == "PILOT_A":
        sys_p = SYSTEM_PROMPT_PILOT_A
        usr_p = (
            f"公告披露日期：{pdate}\n"
            f"调研活动标题：{rec.get('title','')}\n"
            f"调研记录正文摘录：\n{str(rec.get('text_excerpt',''))[:2800]}"
        )
    elif task == "PILOT_B":
        sys_p = SYSTEM_PROMPT_PILOT_B
        prior_blk = str(rec.get("prior_context_text", "")).strip() or "（无历史同期可比调研记录）"
        usr_p = (
            f"当前公告披露日期：{pdate}\n"
            f"当前调研标题：{rec.get('title','')}\n\n"
            f"【严格PIT历史早期调研摘录（披露早于当前）】：\n{prior_blk[:1400]}\n\n"
            f"【当前最新调研记录正文摘录】：\n{str(rec.get('text_excerpt',''))[:2200]}"
        )
    elif task == "PILOT_C":
        sys_p = SYSTEM_PROMPT_PILOT_C
        ry = str(rec.get("prompt_report_year") or rec.get("report_year", ""))
        usr_p = (
            f"年报报告期：{ry}年度 | 披露日期：{pdate}\n"
            f"跨期文本Jaccard相似度：{rec.get('jaccard_sim','')} | 新增句子占比：{rec.get('novel_sent_ratio','')}\n\n"
            f"【相对上一年报 MD&A 的纯新增段落】：\n{str(rec.get('novel_excerpt',''))[:1800]}\n\n"
            f"【相对上一年报 MD&A 删除的段落】：\n{str(rec.get('deleted_excerpt',''))[:700]}\n\n"
            f"【本年度未来发展的展望摘录】：\n{str(rec.get('curr_outlook_text',''))[:1000]}"
        )
    else:
        raise ValueError(f"Unknown task: {task}")
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]


def run_job(
    model_id: str,
    quantization: str,
    task: str,
    input_jsonl: str,
    output_jsonl: str,
    tag: str,
    max_new_tokens: int = 512,
    max_model_len: int = 3584,
    gpu_mem_util: float = 0.90,
    max_num_seqs: int = 16,
    chunk_size: int = 150,
    cu_rate_per_hr: float = 1.32,
) -> None:
    from huggingface_hub import HfApi
    from vllm import LLM, SamplingParams

    in_p = Path(input_jsonl)
    out_p = Path(output_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    man_p = out_p.with_suffix(".manifest.json")

    recs: List[Dict[str, Any]] = []
    with in_p.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            o = json.loads(ln)
            pd_s = str(o.get("pub_date", ""))
            assert pd_s <= DEV_END, f"GOVERNANCE VIOLATION: {pd_s} > {DEV_END}"
            recs.append(o)

    id_key = "item_id" if (recs and "item_id" in recs[0]) else ("pair_id" if (recs and "pair_id" in recs[0]) else "document_id")
    done_ids = set()
    if out_p.exists():
        with out_p.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        done_ids.add(str(json.loads(ln)[id_key]))
                    except Exception:
                        pass
    todo = [r for r in recs if str(r[id_key]) not in done_ids]
    print(f"\n>>> T10 vLLM {tag} | model={model_id} task={task} | total={len(recs)} done={len(recs)-len(todo)} todo={len(todo)} <<<", flush=True)
    if not todo:
        print(f"  [{tag}] Already 100% complete!", flush=True)
        return

    try:
        rev = str(HfApi().model_info(model_id).sha)
    except Exception:
        rev = "unknown"

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    prompts: List[str] = []
    max_in = max_model_len - max_new_tokens - 64
    for r in todo:
        msgs = _build_messages(r, task)
        # Never slice off the closing assistant chat template! Trim user content first if needed.
        for scale in (1.0, 0.80, 0.65, 0.50, 0.35):
            if scale < 1.0:
                u = msgs[1]["content"]
                msgs_try = [msgs[0], {"role": "user", "content": u[: int(len(u) * scale)]}]
            else:
                msgs_try = msgs
            try:
                ps = tok.apply_chat_template(msgs_try, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                ps = tok.apply_chat_template(msgs_try, tokenize=False, add_generation_prompt=True)
            ids = tok.encode(ps, add_special_tokens=False)
            if len(ids) <= max_in or scale == 0.35:
                prompts.append(ps)
                break

    t_ld = time.time()
    kw: Dict[str, Any] = dict(
        model=model_id,
        dtype="half",
        trust_remote_code=True,
        max_model_len=int(max_model_len),
        gpu_memory_utilization=float(gpu_mem_util),
        enforce_eager=True,
        max_num_seqs=int(max_num_seqs),
    )
    if quantization and quantization.lower() != "none":
        kw["quantization"] = quantization.lower()
    llm = LLM(**kw)
    print(f"  Loaded {model_id} ({quantization}) in {time.time()-t_ld:.1f}s | rev={rev[:12]}", flush=True)

    sp = SamplingParams(temperature=0.0, max_tokens=int(max_new_tokens))
    t_gen = time.time()
    tot_new, n_ok, n_wr = 0, 0, 0
    with out_p.open("a", encoding="utf-8") as fout:
        for s0 in range(0, len(todo), int(chunk_size)):
            s1 = min(s0 + int(chunk_size), len(todo))
            outs = llm.generate(prompts[s0:s1], sp, use_tqdm=False)
            for rec, req in zip(todo[s0:s1], outs):
                comp = req.outputs[0]
                raw = comp.text.strip()
                nn = len(comp.token_ids)
                tot_new += nn
                parsed = quick_parse_json(raw)
                ok = parsed is not None
                if ok:
                    n_ok += 1
                row_out = {
                    id_key: str(rec[id_key]),
                    "document_id": str(rec.get("document_id", rec[id_key])),
                    "task": task,
                    "model_id": model_id,
                    "model_tag": tag,
                    "quant": quantization,
                    "n_new_tokens": nn,
                    "json_valid": ok,
                    "parsed": parsed,
                    "raw_output": raw,
                }
                if "transform_type" in rec:
                    row_out["transform_type"] = rec["transform_type"]
                    row_out["base_document_id"] = rec.get("base_document_id", "")
                fout.write(json.dumps(row_out, ensure_ascii=False) + "\n")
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
        "model_id": model_id, "model_tag": tag, "model_revision": rev,
        "quant": quantization, "task": task, "n_processed": n_wr,
        "json_valid_rate": round(n_ok / max(n_wr, 1), 4),
        "infer_sec": round(el, 2),
        "out_tokens_per_sec": round(tot_new / max(el, 1e-6), 2),
        "docs_per_sec": round(dps, 4),
        "est_cu_per_1000_docs": round(cu_1k, 3),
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
    ap.add_argument("--quantization", default="awq")
    ap.add_argument("--task", choices=["PILOT_A", "PILOT_B", "PILOT_C"], required=True)
    ap.add_argument("--input-jsonl", required=True)
    ap.add_argument("--output-jsonl", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=3584)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--chunk-size", type=int, default=150)
    args = ap.parse_args()
    run_job(
        args.model_id, args.quantization, args.task, args.input_jsonl, args.output_jsonl,
        args.tag, args.max_new_tokens, args.max_model_len, max_num_seqs=args.max_num_seqs, chunk_size=args.chunk_size,
    )
