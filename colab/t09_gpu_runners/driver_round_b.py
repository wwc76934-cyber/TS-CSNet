"""Colab remote driver for TS-T09 Round-B: Multi-Model 160-Doc Eval + Retrieval Ablation + 8-Way Contamination."""

import subprocess
import sys
import tarfile
from pathlib import Path
import time

t0 = time.time()
work = Path("/content/t09_work")
up = work / "upload"
runner = work / "runners" / "run_round_b_llm_benchmark.py"
out_b = Path("/content/t09_out/llm_round_b")
out_b.mkdir(parents=True, exist_ok=True)
arc = Path("/content/t09_round_b_llm.tar.gz")

# Refresh work/upload & work/runners from v2 bundle (body-embedding-upgraded R5 contexts!)
v2_bundle = Path("/content/t09_colab_bundle_v2.tar.gz")
if v2_bundle.exists():
    with tarfile.open(v2_bundle, "r:gz") as tf:
        tf.extractall(work)
    print("Extracted upgraded v2 bundle with body-embedding R5 contexts!", flush=True)

def _run(model_id: str, tag: str, quant: str, in_file: str, out_file: str, hmode: str,
         id_field: str = "document_id", max_docs: int = 0, bs: int = 6):
    print(f"\n>>> STARTING {tag} ({model_id}, {quant}, {hmode}, bs={bs}) <<<", flush=True)
    cmd = [
        sys.executable, str(runner),
        "--model-id", model_id,
        "--model-tag", tag,
        "--quant", quant,
        "--input-jsonl", str(up / in_file),
        "--output-jsonl", str(out_b / out_file),
        "--history-mode", hmode,
        "--id-field", id_field,
        "--batch-size", str(bs),
        "--max-new-tokens", "768",
    ]
    if max_docs > 0:
        cmd += ["--max-docs", str(max_docs)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"{tag} failed with exit code {ret}")
    # Refresh archive after each job for crash safety!
    with tarfile.open(arc, "w:gz") as tf:
        tf.add(out_b, arcname="llm_round_b")

# 1. Baseline: Qwen3-4B-Instruct-2507 (fp16) — R0 / R1 / R5 / Repeat40 / F4_160 + NF4 QuantCheck30
_run("Qwen/Qwen3-4B-Instruct-2507", "Qwen3_4B_fp16_R0", "fp16", "t09_f1_risk_eval_160.jsonl", "qwen3_4b_fp16_r0_160.jsonl", "R0_NONE", bs=8)
_run("Qwen/Qwen3-4B-Instruct-2507", "Qwen3_4B_fp16_R1", "fp16", "t09_f1_risk_eval_160.jsonl", "qwen3_4b_fp16_r1_160.jsonl", "R1_STATS", bs=8)
_run("Qwen/Qwen3-4B-Instruct-2507", "Qwen3_4B_fp16_R5", "fp16", "t09_f1_risk_eval_160.jsonl", "qwen3_4b_fp16_r5_160.jsonl", "R5_HYBRID", bs=8)
_run("Qwen/Qwen3-4B-Instruct-2507", "Qwen3_4B_fp16_Repeat40", "fp16", "t09_f1_risk_eval_160.jsonl", "qwen3_4b_fp16_r5_repeat40.jsonl", "R5_HYBRID", max_docs=40, bs=8)
_run("Qwen/Qwen3-4B-Instruct-2507", "Qwen3_4B_fp16_F4", "fp16", "t09_f4_contamination_160.jsonl", "qwen3_4b_fp16_f4_160.jsonl", "FROM_RECORD", id_field="audit_id", bs=8)
_run("Qwen/Qwen3-4B-Instruct-2507", "Qwen3_4B_nf4_QCheck30", "nf4", "t09_f1_risk_eval_160.jsonl", "qwen3_4b_nf4_r5_qcheck30.jsonl", "R5_HYBRID", max_docs=30, bs=8)

# 2. Candidate 2: Qwen2.5-7B-Instruct (4-bit NF4 fp16 compute) — R0 / R5 / F4_160
_run("Qwen/Qwen2.5-7B-Instruct", "Qwen25_7B_nf4_R0", "nf4", "t09_f1_risk_eval_160.jsonl", "qwen25_7b_nf4_r0_160.jsonl", "R0_NONE", bs=6)
_run("Qwen/Qwen2.5-7B-Instruct", "Qwen25_7B_nf4_R5", "nf4", "t09_f1_risk_eval_160.jsonl", "qwen25_7b_nf4_r5_160.jsonl", "R5_HYBRID", bs=6)
_run("Qwen/Qwen2.5-7B-Instruct", "Qwen25_7B_nf4_F4", "nf4", "t09_f4_contamination_160.jsonl", "qwen25_7b_nf4_f4_160.jsonl", "FROM_RECORD", id_field="audit_id", bs=6)

# 3. Candidate 3: Qwen3-8B (4-bit NF4 fp16 compute, non-thinking) — R5 / F4_160
_run("Qwen/Qwen3-8B", "Qwen3_8B_nf4_R5", "nf4", "t09_f1_risk_eval_160.jsonl", "qwen3_8b_nf4_r5_160.jsonl", "R5_HYBRID", bs=6)
_run("Qwen/Qwen3-8B", "Qwen3_8B_nf4_F4", "nf4", "t09_f4_contamination_160.jsonl", "qwen3_8b_nf4_f4_160.jsonl", "FROM_RECORD", id_field="audit_id", bs=6)

print(f"\nROUND_B_ALL_DONE | ARCHIVE_MB={arc.stat().st_size / 1e6:.2f} | TOTAL_SEC={time.time() - t0:.1f}", flush=True)
