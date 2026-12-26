"""Round-C Scaled Winning LLM Runner (`Qwen/Qwen3-8B` 4-bit NF4) with Length-Bucketed Dynamic Batching.

Fixes single-sticky-OOM slowdown from Round-B by assigning per-bucket safe batch sizes on T4 (15.4 GB):
  * Short prompts  (< 1,400 chars): bs = 6
  * Medium prompts (1,400..2,400 chars): bs = 4
  * Long prompts   (> 2,400 chars): bs = 2 (fallback 1 only for that batch, NOT sticky forever!)

Also supports `--start-idx` / `--end-idx` slicing and full `--resume` idempotency.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import sys
sys.path.insert(0, "/content/t09_work/runners")
from run_llm_multi_job import (
    DEV_END,
    SYSTEM_PROMPT_T09_RISK_20VAR,
    USER_PROMPT_TEMPLATE_T09,
    _quick_parse_json,
    _select_compute_dtype,
)


def _build_msgs_compact(rec: Dict[str, Any], hmode: str) -> List[Dict[str, str]]:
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


def run_scaled_chunk(
    model_id: str,
    quant: str,
    input_jsonl: str,
    output_jsonl: str,
    history_mode: str,
    tag: str,
    start_idx: int = 0,
    end_idx: int = 0,
    max_new_tokens: int = 544,
    cu_rate_per_hr: float = 1.32,
) -> None:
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

    sl_recs = all_recs[start_idx : (end_idx if end_idx > 0 else len(all_recs))]
    done_ids = set()
    if out_p.exists():
        with out_p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(str(json.loads(line)["document_id"]))
                    except Exception:
                        pass
    todo = [r for r in sl_recs if str(r["document_id"]) not in done_ids]
    print(f"\n>>> ROUND-C {tag} [{start_idx}:{end_idx or len(all_recs)}] total_slice={len(sl_recs)} done={len(sl_recs)-len(todo)} todo={len(todo)} <<<", flush=True)
    if not todo:
        print(f"  [{tag}] Slice already 100% complete!", flush=True)
        return

    compute_dtype = _select_compute_dtype()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    t_load = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if quant == "nf4":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype
        )
        mdl = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=True)
    else:
        dt = torch.bfloat16 if (quant == "bf16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else compute_dtype
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
        mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt, attn_implementation="sdpa", device_map="auto", trust_remote_code=True)
    mdl.eval()
    rev = getattr(mdl.config, "_commit_hash", None) or "unknown"
    print(f"  Loaded {model_id} ({quant}) in {time.time()-t_load:.1f}s | rev={rev}", flush=True)

    rendered: List[Tuple[int, Dict[str, Any], str]] = []
    for rec in todo:
        msgs = _build_msgs_compact(rec, history_mode)
        try:
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered.append((len(p_str), rec, p_str))
    rendered.sort(key=lambda x: x[0])

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_gen = time.time()
    tot_new, n_ok, n_wr = 0, 0, 0
    i = 0
    with out_p.open("a", encoding="utf-8") as fout:
        while i < len(rendered):
            max_ch = rendered[i][0]
            # Per-bucket safe batch size accounting for ~1,200-char system+schema prompt overhead!
            # (NON-sticky across buckets so one long doc NEVER slows subsequent medium docs!)
            vram_gb = float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 15.0
            is_l4_plus = vram_gb >= 21.0
            is_small_mdl = ("4B" in model_id or "4b" in model_id)
            if is_l4_plus and is_small_mdl:
                target_bs = 16 if max_ch < 2900 else (12 if max_ch < 3800 else 8)
            elif is_l4_plus and quant in ("bf16", "fp16"):
                target_bs = 8 if max_ch < 2900 else (6 if max_ch < 3800 else 4)
            elif quant in ("fp16", "bf16"):
                target_bs = 8 if max_ch < 2900 else (6 if max_ch < 3800 else 4)
            else:
                target_bs = 6 if max_ch < 2900 else (4 if max_ch < 3800 else 2)
            cur_bs = min(target_bs, len(rendered) - i)

            while cur_bs >= 1:
                batch = rendered[i : i + cur_bs]
                prompts = [b[2] for b in batch]
                try:
                    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=3200).to(mdl.device)
                    in_len = int(enc["input_ids"].shape[1])
                    with torch.inference_mode():
                        gen = mdl.generate(
                            **enc,
                            max_new_tokens=int(max_new_tokens),
                            do_sample=False,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id,
                        )
                    for j, (_, rec, _) in enumerate(batch):
                        new_ids = gen[j, in_len:]
                        raw_out = tok.decode(new_ids, skip_special_tokens=True).strip()
                        nn = int((new_ids != tok.pad_token_id).sum().item())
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
                            "quant": quant,
                            "coverage_mode": rec.get("coverage_mode", ""),
                            "char_coverage_ratio": rec.get("char_coverage_ratio", 1.0),
                            "n_new_tokens": nn,
                            "json_valid": ok,
                            "parsed": parsed,
                            "raw_output": raw_out,
                        }, ensure_ascii=False) + "\n")
                        n_wr += 1
                    fout.flush()
                    del enc, gen
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if cur_bs <= 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    print(f"  [OOM bucket retry] cur_bs -> {cur_bs} (char_len={max_ch})", flush=True)

            i += cur_bs
            if n_wr % 30 < cur_bs or i >= len(rendered):
                el = time.time() - t_gen
                print(f"  [{tag}] {n_wr}/{len(todo)} | ok={n_ok}/{n_wr} | {tot_new/max(el,1):.1f} tok/s | {n_wr/max(el,1):.3f} docs/s | {el:.0f}s", flush=True)

    el = time.time() - t_gen
    peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    dps = n_wr / max(el, 1e-6)
    cu_1k = (1000.0 / max(dps, 1e-6) / 3600.0) * float(cu_rate_per_hr)
    man = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY",
        "model_id": model_id, "model_tag": tag, "model_revision": str(rev), "quant": quant,
        "history_mode": history_mode, "n_new_processed": n_wr, "json_valid_rate_new": round(n_ok / max(n_wr, 1), 4),
        "infer_sec": round(el, 2), "peak_vram_gb": round(peak_gb, 3),
        "out_tokens_per_sec": round(tot_new / max(el, 1e-6), 2),
        "docs_per_sec": round(dps, 4), "est_cu_per_1000_docs": round(cu_1k, 3),
    }
    man_p.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [DONE {tag}] {json.dumps(man, ensure_ascii=False)}", flush=True)
    del mdl, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--quant", choices=["fp16", "bf16", "nf4"], default="bf16")
    ap.add_argument("--input-jsonl", required=True)
    ap.add_argument("--output-jsonl", required=True)
    ap.add_argument("--history-mode", default="R5_HYBRID")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=544)
    ap.add_argument("--cu-rate", type=float, default=2.20)
    args = ap.parse_args()
    run_scaled_chunk(
        args.model_id, args.quant, args.input_jsonl, args.output_jsonl,
        args.history_mode, args.tag, args.start_idx, args.end_idx, args.max_new_tokens,
        cu_rate_per_hr=args.cu_rate,
    )
