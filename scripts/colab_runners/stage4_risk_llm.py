"""Stage 4 Colab L4 Runner: Qwen/Qwen3-4B-Instruct-2507 Exploratory 10-Field Risk PDF Extraction (120 Docs).

Uses strictly PIT-stratified DEV risk PDFs (`dev_risk_llm_explore_120.jsonl`, ZERO future return selection!),
section-aware full-body/head-salient-tail prompt formatting, and exact verbatim evidence validation.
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
    SYSTEM_PROMPT_T08_RISK_ZH,
    build_t08_risk_pdf_prompt,
    validate_t08_risk_extraction_output,
)

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"


def main() -> None:
    t_all = time.time()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    risk_docs = read_jsonl(PACK_DIR / "dev_risk_llm_explore_120.jsonl")
    assert_allowed_partitions(risk_docs, allowed_partitions=DEV_ALLOWED_PARTITIONS)

    llm_out = OUT_ROOT / "llm_extraction"
    bench_out = OUT_ROOT / "benchmarks"
    llm_out.mkdir(parents=True, exist_ok=True)
    bench_out.mkdir(parents=True, exist_ok=True)

    out_jsonl = llm_out / "t08_risk_pdf_explore_120.jsonl"
    done = set()
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done.add(json.loads(ln)["document_id"])
                except Exception:
                    pass
    todo = sorted([d for d in risk_docs if d["document_id"] not in done], key=lambda x: len(str(x.get("text", ""))))
    print(f"Stage 4 Risk PDF Extraction: total={len(risk_docs)}, done={len(done)}, todo={len(todo)}", flush=True)

    cap = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if (cap[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=dtype, device_map="auto").eval()
    resolved_rev = getattr(model.config, "_commit_hash", MODEL_REV)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    i, bs, proc, gen_toks = 0, (16 if vram_gb >= 35 else (8 if vram_gb >= 20 else 4)), 0, 0
    t_gen = time.time()
    while i < len(todo):
        chunk = todo[i : i + bs]
        prompts, preps = [], []
        for d in chunk:
            up, prep = build_t08_risk_pdf_prompt(
                d["document_id"],
                d["title"],
                d["text"],
                prior_material_count_180d=int(d.get("prior_material_count_180d", 0)),
                published_at=str(d.get("published_at", "")),
                max_chars=5500,
            )
            preps.append(prep)
            prompts.append(
                tok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM_PROMPT_T08_RISK_ZH}, {"role": "user", "content": up}],
                    tokenize=False, add_generation_prompt=True
                )
            )
        try:
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(model.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc["input_ids"].shape[1]
            with out_jsonl.open("a", encoding="utf-8") as f:
                for j, d in enumerate(chunk):
                    g_ids = gen[j][in_len:]
                    gen_toks += int(len(g_ids))
                    raw = tok.decode(g_ids, skip_special_tokens=True)
                    full_src = f"{d['title']}\n{d['text']}"
                    val = validate_t08_risk_extraction_output(raw, full_src, d["document_id"])
                    rec = {
                        "document_id": d["document_id"],
                        "sample_stratum_pit": d.get("sample_stratum_pit", ""),
                        "primary_category_rule": d.get("primary_category", ""),
                        "model_id": MODEL_ID,
                        "revision": resolved_rev,
                        "coverage_mode": preps[j]["coverage_mode"],
                        "orig_body_chars": preps[j]["orig_body_chars"],
                        "kept_body_chars": preps[j]["kept_body_chars"],
                        "char_coverage_ratio": preps[j]["char_coverage_ratio"],
                        **val,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            i += bs
            proc += len(chunk)
            dt = time.time() - t_gen
            print(f"  {proc}/{len(todo)} ({proc/max(dt,1e-6):.2f} docs/s, {gen_toks/max(dt,1e-6):.0f} tok/s)", flush=True)
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and bs > 1:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                print(f"  CUDA OOM -> batch_size={bs}", flush=True)
                continue
            raise

    all_recs = read_jsonl(out_jsonl)
    n = max(len(all_recs), 1)
    summary = {
        "model_id": MODEL_ID,
        "revision": resolved_rev,
        "n_docs": len(all_recs),
        "json_valid_rate": round(sum(1 for r in all_recs if r.get("json_valid")) / n, 4),
        "schema_valid_rate": round(sum(1 for r in all_recs if r.get("schema_valid")) / n, 4),
        "citation_exists_rate": round(sum(float(r.get("citation_exists_rate", 0.0)) for r in all_recs) / n, 4),
        "semantic_consistency_rate": round(sum(1 for r in all_recs if r.get("json_valid") and r.get("semantic_consistency_ok")) / n, 4),
        "full_body_mode_rate": round(sum(1 for r in all_recs if r.get("coverage_mode") == "full_body") / n, 4),
        "elapsed_sec": round(time.time() - t_all, 1),
        "docs_per_s": round(proc / max(time.time() - t_gen, 1e-6), 3),
        "tok_per_s": round(gen_toks / max(time.time() - t_gen, 1e-6), 1),
    }
    (bench_out / "stage4_risk_llm_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSTAGE 4 COMPLETE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
