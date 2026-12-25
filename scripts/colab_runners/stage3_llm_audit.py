"""Stage 3 Colab L4 Runner: Qwen/Qwen3-4B-Instruct-2507 on Repaired 400-Doc Audit (+ 50 Repeat).

Total = 450 inferences (200 orig + 50 repeat50 + 50 anon + 50 denum + 50 counterfactual + 50 identity_swap).
Uses repaired multi-variable `evaluate_t08_audit_suite`.
STRICTLY DOES NOT run full-DEV forecast LLM extraction in Round 1!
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
from transformers import AutoModelForCausalLM, AutoTokenizer
from tscs_alpha.v3.embeddings.runner import DEV_ALLOWED_PARTITIONS, assert_allowed_partitions, read_jsonl
from tscs_alpha.v3.event_extraction.schema import (
    SYSTEM_PROMPT_T08_ZH,
    build_t08_semantic_prompt,
    evaluate_t08_audit_suite,
    validate_t08_extraction_output,
)

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"


def run_batch(model, tok, resolved_rev: str, docs: list, out_jsonl: Path, batch_size: int = 16, max_new_tokens: int = 512) -> dict:
    done = set()
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done.add(json.loads(ln)["document_id"])
                except Exception:
                    pass
    todo = sorted([d for d in docs if d["document_id"] not in done], key=lambda x: len(str(x.get("text", ""))))
    print(f"  [{out_jsonl.name}] total={len(docs)}, done={len(done)}, todo={len(todo)}", flush=True)
    if not todo:
        return {"skipped": len(done), "processed": 0, "seconds": 0.0}

    t0, i, bs, proc, gen_toks = time.time(), 0, batch_size, 0, 0
    while i < len(todo):
        chunk = todo[i : i + bs]
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT_T08_ZH},
                 {"role": "user", "content": build_t08_semantic_prompt(d["document_id"], d["text"])}],
                tokenize=False, add_generation_prompt=True
            )
            for d in chunk
        ]
        try:
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2560).to(model.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc["input_ids"].shape[1]
            with out_jsonl.open("a", encoding="utf-8") as f:
                for j, d in enumerate(chunk):
                    g_ids = gen[j][in_len:]
                    gen_toks += int(len(g_ids))
                    raw = tok.decode(g_ids, skip_special_tokens=True)
                    val = validate_t08_extraction_output(raw, d["text"], d["document_id"])
                    rec = {
                        "document_id": d["document_id"],
                        "base_document_id": d.get("base_document_id", d["document_id"]),
                        "audit_role": d.get("audit_role", ""),
                        "model_id": MODEL_ID,
                        "revision": resolved_rev,
                        **val,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            i += bs
            proc += len(chunk)
            dt = time.time() - t0
            print(f"    {proc}/{len(todo)} ({proc/max(dt,1e-6):.2f} docs/s, {gen_toks/max(dt,1e-6):.0f} tok/s)", flush=True)
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and bs > 1:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                print(f"    CUDA OOM -> batch_size={bs}", flush=True)
                continue
            raise
    dt = time.time() - t0
    return {
        "skipped": len(done),
        "processed": proc,
        "seconds": round(dt, 1),
        "docs_per_s": round(proc / max(dt, 1e-6), 3),
        "tok_per_s": round(gen_toks / max(dt, 1e-6), 1),
        "final_batch_size": bs,
    }


def main() -> None:
    t_all = time.time()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    audit_docs = read_jsonl(PACK_DIR / "dev_llm_audit_t08_400_v2.jsonl")
    assert_allowed_partitions(audit_docs, allowed_partitions=DEV_ALLOWED_PARTITIONS)

    llm_out = OUT_ROOT / "llm_extraction"
    llm_out.mkdir(parents=True, exist_ok=True)

    cap = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if (cap[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=dtype, device_map="auto").eval()
    resolved_rev = getattr(model.config, "_commit_hash", MODEL_REV)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bs_llm = 32 if vram_gb >= 35 else (16 if vram_gb >= 20 else 8)
    print(f"Loaded {MODEL_ID} ({resolved_rev[:10]}) dtype={dtype} vram={vram_gb:.1f}GB bs={bs_llm}", flush=True)

    by_role = lambda r: [d for d in audit_docs if d.get("audit_role") == r]
    tp = {
        "original": run_batch(model, tok, resolved_rev, by_role("original"), llm_out / "t08_audit_original.jsonl", batch_size=bs_llm),
        "repeat50": run_batch(model, tok, resolved_rev, by_role("original")[:50], llm_out / "t08_audit_repeat50.jsonl", batch_size=bs_llm),
        "anonymized": run_batch(model, tok, resolved_rev, by_role("anonymized"), llm_out / "t08_audit_anonymized.jsonl", batch_size=bs_llm),
        "denumeric": run_batch(model, tok, resolved_rev, by_role("denumeric"), llm_out / "t08_audit_denumeric.jsonl", batch_size=bs_llm),
        "counterfactual": run_batch(model, tok, resolved_rev, by_role("counterfactual"), llm_out / "t08_audit_counterfactual.jsonl", batch_size=bs_llm),
        "identity_swap": run_batch(model, tok, resolved_rev, by_role("identity_swap"), llm_out / "t08_audit_identity_swap.jsonl", batch_size=bs_llm),
    }
    tp["total_stage3_elapsed_sec"] = round(time.time() - t_all, 1)

    _lm = lambda k: {r["document_id"]: r for r in read_jsonl(llm_out / f"t08_audit_{k}.jsonl")}
    report = evaluate_t08_audit_suite(
        audit_docs,
        _lm("original"),
        _lm("repeat50"),
        _lm("anonymized"),
        _lm("denumeric"),
        _lm("counterfactual"),
        _lm("identity_swap"),
        model_id=MODEL_ID,
        revision=resolved_rev,
        throughput_meta=tp,
    )
    (llm_out / "t08_audit_quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSTAGE 3 AUDIT COMPLETE -> gate_pass:", report["gate_pass"], flush=True)
    print(json.dumps({
        "orig_overall": report["original_quality_overall"],
        "repeat50": {k: report["semantic_preserving_transforms"]["repeatability_50"].get(k) for k in ("overall_recurring_agreement", "overall_multi_var_agreement")},
        "p4_anon": {k: report["semantic_preserving_transforms"]["p4_anonymization_50"].get(k) for k in ("overall_recurring_agreement", "overall_multi_var_agreement")},
        "p5_denum": {k: report["semantic_preserving_transforms"]["p5_denumeric_50"].get(k) for k in ("overall_recurring_agreement", "overall_multi_var_agreement")},
        "e5_swap": {k: report["semantic_preserving_transforms"]["e5_identity_swap_50"].get(k) for k in ("overall_recurring_agreement", "overall_multi_var_agreement")},
        "counterfactual": {k: report["semantic_altering_transforms"]["counterfactual_driver_swap_50"].get(k) for k in ("recurring_flip_sensitivity_overall", "recurring_flip_sensitivity_valid", "expected_target_flip_rate_overall")},
        "gate_checks": report["gate_checks"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
