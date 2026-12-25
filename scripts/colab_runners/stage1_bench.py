"""Stage 1 Colab L4 Runner: Environment, SHA-256 & Strict DEV Partition Audit,
Model Load, VRAM, Throughput & Resume Benchmark (Budget Gate before Stage 2!)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

PACK_DIR = Path("/content/t08_dev_pack")
OUT_ROOT = Path("/content/t08_output")
CODE_DIR = Path("/content/tscs_v3_code")


import tarfile

def bootstrap() -> None:
    bundle = Path("/content/t08_dev_pack_bundle.tar.gz")
    if not PACK_DIR.exists() and bundle.exists():
        PACK_DIR.mkdir(parents=True, exist_ok=True)
        with tarfile.open(bundle, "r:gz") as tf:
            tf.extractall(PACK_DIR)
        print(f"Extracted {bundle} -> {PACK_DIR} ({len(list(PACK_DIR.iterdir()))} files)", flush=True)
    assert PACK_DIR.exists(), f"Missing {PACK_DIR}"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    zp = PACK_DIR / "tscs_v3_colab_code.zip"
    assert zp.exists(), f"Missing {zp}"
    with zipfile.ZipFile(zp, "r") as zf:
        zf.extractall(CODE_DIR)
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    # Ensure transformers >= 4.51 for Qwen3 architecture & pyarrow for parquet shards
    import transformers
    ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    if ver < (4, 51):
        print(f"Upgrading transformers from {transformers.__version__} -> >=4.51.0...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51.0", "accelerate>=0.34.0", "pyarrow>=15.0.0"])


def main() -> None:
    t_all = time.time()
    bootstrap()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tscs_alpha.v3.embeddings.runner import (
        DEV_ALLOWED_PARTITIONS,
        EmbeddingRunner,
        assert_allowed_partitions,
        read_jsonl,
        verify_output,
    )
    from tscs_alpha.v3.event_extraction.schema import (
        SYSTEM_PROMPT_T08_ZH,
        build_t08_semantic_prompt,
        validate_t08_extraction_output,
    )

    assert torch.cuda.is_available(), "CUDA GPU NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    gpu_info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "gpu_name": props.name,
        "vram_gb": round(props.total_memory / (1024 ** 3), 2),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "dtype": "bfloat16" if torch.cuda.is_bf16_supported() else "float16",
    }
    print("GPU:", json.dumps(gpu_info), flush=True)

    # 1. Verify SHA-256 and strict DEV-only partition on ALL pack files!
    sums_path = PACK_DIR / "SHA256SUMS.txt"
    assert sums_path.exists()
    pack_verified = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp_sha, fname = line.strip().split(None, 1)
        fp = PACK_DIR / fname.strip()
        assert fp.exists(), f"Missing {fp}"
        act_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert act_sha == exp_sha, f"SHA256 mismatch on {fname}"
        if fname.endswith(".jsonl"):
            docs = read_jsonl(fp)
            parts = assert_allowed_partitions(docs, allowed_partitions=DEV_ALLOWED_PARTITIONS)
            pack_verified[fname] = {"n_docs": len(docs), "partitions": parts}
    print(f"Verified SHA-256 & DEV-only partitions for {len(pack_verified)} JSONL corpora!", flush=True)

    out_bench = OUT_ROOT / "benchmarks"
    out_bench.mkdir(parents=True, exist_ok=True)

    docs_bench = (
        read_jsonl(PACK_DIR / "dev_forecasts_orig_7041.jsonl")[:200]
        + read_jsonl(PACK_DIR / "dev_risk_matched282_body_only.jsonl")[:20]
    )
    assert_allowed_partitions(docs_bench, allowed_partitions=DEV_ALLOWED_PARTITIONS)

    results = {"gpu_info": gpu_info, "pack_verified": pack_verified, "embeddings_bench": {}, "llm_bench": {}}

    # 2. Benchmark both embedding models + resume skip + chunk aggregation integrity
    for name, mid, rev, pool in [
        ("qwen3_emb_0.6b", "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "last"),
        ("bge_m3", "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "cls"),
    ]:
        od = out_bench / f"bench_{name}"
        if od.exists():
            shutil.rmtree(od)
        t_ld = time.time()
        runner = EmbeddingRunner(
            model_id=mid, revision=rev, out_dir=od, max_len=1024, overlap=64,
            pooling=pool, batch_size=32, dtype=gpu_info["dtype"], shard_docs=110,
        )
        load_sec = time.time() - t_ld
        s1 = runner.run(docs_bench, allowed_partitions=DEV_ALLOWED_PARTITIONS, write_doc_aggregated=True)
        s2 = runner.run(docs_bench, allowed_partitions=DEV_ALLOWED_PARTITIONS, write_doc_aggregated=True)
        ver = verify_output(od)
        assert s2["docs"] == 0 and s2["skipped_shards"] == 2 and not ver["bad_shards"], f"Resume failed on {name}"
        results["embeddings_bench"][name] = {
            "model_id": mid,
            "revision_resolved": runner.resolved_revision,
            "embedding_dim": runner.embedding_dimension,
            "padding_side": runner.tok.padding_side,
            "load_sec": round(load_sec, 1),
            "docs_per_s": round(s1.get("docs_per_s", 0.0), 2),
            "tokens_per_s": round(s1.get("tokens_per_s", 0.0), 1),
            "peak_mem_gb": round(s1.get("peak_mem_gb", 0.0), 3),
            "final_batch_size": s1["final_batch_size"],
            "resume_skipped_shards": s2["skipped_shards"],
            "multi_chunk_docs": s1.get("docs_multi_chunk", 0),
        }
        print(f"  [Bench {name}] load={load_sec:.1f}s | {s1.get('docs_per_s',0):.1f} docs/s | {s1.get('tokens_per_s',0):.0f} tok/s | peak={s1.get('peak_mem_gb',0):.2f}GB", flush=True)
        del runner
        torch.cuda.empty_cache()

    # 3. Benchmark Qwen/Qwen3-4B-Instruct-2507 on 8 real DEV audit docs
    llm_id = "Qwen/Qwen3-4B-Instruct-2507"
    llm_rev = "cdbee75f17c01a7cc42f958dc650907174af0554"
    n_llm_bench = 8 if gpu_info["vram_gb"] >= 20 else 4
    audit_sample = read_jsonl(PACK_DIR / "dev_llm_audit_t08_400_v2.jsonl")[:n_llm_bench]
    t_ld = time.time()
    tok = AutoTokenizer.from_pretrained(llm_id, revision=llm_rev, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tdtype = torch.bfloat16 if gpu_info["bf16_supported"] else torch.float16
    model = AutoModelForCausalLM.from_pretrained(llm_id, revision=llm_rev, torch_dtype=tdtype, device_map="auto").eval()
    llm_load_sec = time.time() - t_ld
    torch.cuda.reset_peak_memory_stats()

    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT_T08_ZH},
             {"role": "user", "content": build_t08_semantic_prompt(d["document_id"], d["text"])}],
            tokenize=False, add_generation_prompt=True
        )
        for d in audit_sample
    ]
    t_gen = time.time()
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2560).to(model.device)
    with torch.inference_mode():
        gen = model.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=tok.pad_token_id)
    dt_gen = time.time() - t_gen
    in_len = enc["input_ids"].shape[1]
    gen_toks = 0
    n_json_ok = 0
    for j, d in enumerate(audit_sample):
        g_ids = gen[j][in_len:]
        gen_toks += int(len(g_ids))
        raw = tok.decode(g_ids, skip_special_tokens=True)
        v = validate_t08_extraction_output(raw, d["text"], d["document_id"])
        n_json_ok += int(v["json_valid"])
    llm_peak = torch.cuda.max_memory_allocated() / 1e9
    docs_per_s_llm = len(audit_sample) / max(dt_gen, 1e-6)
    results["llm_bench"] = {
        "model_id": llm_id,
        "revision_resolved": getattr(model.config, "_commit_hash", llm_rev),
        "load_sec": round(llm_load_sec, 1),
        "batch_size_tested": len(audit_sample),
        "gen_sec": round(dt_gen, 2),
        "docs_per_s": round(docs_per_s_llm, 3),
        "gen_tokens_per_s": round(gen_toks / max(dt_gen, 1e-6), 1),
        "peak_mem_gb": round(llm_peak, 3),
        "json_valid_8docs": f"{n_json_ok}/{len(audit_sample)}",
    }
    print(f"  [Bench Qwen3-4B] load={llm_load_sec:.1f}s | {docs_per_s_llm:.2f} docs/s | {gen_toks/max(dt_gen,1e-6):.0f} tok/s | peak={llm_peak:.2f}GB | json={n_json_ok}/8", flush=True)

    # Project remaining runtime for Stages 2 + 3 + 4
    gpu_name_u = str(gpu_info["gpu_name"]).upper()
    cu_rate_est = 13.0 if "A100" in gpu_name_u else (4.8 if "L4" in gpu_name_u else 1.96)
    est_s2_min = (26250.0 / max(results["embeddings_bench"]["qwen3_emb_0.6b"]["docs_per_s"], 5.0)
                  + 26250.0 / max(results["embeddings_bench"]["bge_m3"]["docs_per_s"], 5.0)) / 60.0 + 1.5
    est_s3_min = (450.0 / max(docs_per_s_llm, 0.05)) / 60.0 + 0.5
    est_s4_min = (120.0 / max(docs_per_s_llm * 0.55, 0.04)) / 60.0 + 0.5
    est_total_min = est_s2_min + est_s3_min + est_s4_min
    results["projection"] = {
        "est_stage2_dual_emb_min": round(est_s2_min, 2),
        "est_stage3_audit450_min": round(est_s3_min, 2),
        "est_stage4_risk120_min": round(est_s4_min, 2),
        "est_remaining_total_min": round(est_total_min, 2),
        "assumed_cu_per_hr": cu_rate_est,
        "est_cu_remaining": round(est_total_min / 60.0 * cu_rate_est, 2),
        "stage1_elapsed_sec": round(time.time() - t_all, 1),
    }
    (out_bench / "stage1_benchmark_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSTAGE 1 COMPLETE! Projection:", json.dumps(results["projection"], indent=2), flush=True)


if __name__ == "__main__":
    main()
