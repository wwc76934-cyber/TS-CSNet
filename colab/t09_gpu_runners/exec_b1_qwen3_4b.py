"""Foreground kernel driver B1: Setup + Qwen3-4B-Instruct-2507 (fp16) R0 / R1 / R5 / Repeat40 / F4_160."""

import subprocess, sys, tarfile
from pathlib import Path

work = Path("/content/t09_work")
out_b = Path("/content/t09_out/llm_round_b")
work.mkdir(parents=True, exist_ok=True)
out_b.mkdir(parents=True, exist_ok=True)

with tarfile.open("/content/t09_colab_bundle_v2.tar.gz", "r:gz") as tf:
    tf.extractall(work)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes", "accelerate"], check=True)

sys.path.insert(0, str(work / "runners"))
from run_llm_multi_job import run_model_jobs_in_memory

up = work / "upload"
run_model_jobs_in_memory(
    model_id="Qwen/Qwen3-4B-Instruct-2507",
    quant="fp16",
    batch_size=6,
    max_new_tokens=640,
    jobs=[
        {"tag": "Qwen3_4B_fp16_R0", "input_jsonl": str(up / "t09_f1_risk_eval_160.jsonl"), "output_jsonl": str(out_b / "qwen3_4b_fp16_r0_160.jsonl"), "history_mode": "R0_NONE"},
        {"tag": "Qwen3_4B_fp16_R1", "input_jsonl": str(up / "t09_f1_risk_eval_160.jsonl"), "output_jsonl": str(out_b / "qwen3_4b_fp16_r1_160.jsonl"), "history_mode": "R1_STATS"},
        {"tag": "Qwen3_4B_fp16_R5", "input_jsonl": str(up / "t09_f1_risk_eval_160.jsonl"), "output_jsonl": str(out_b / "qwen3_4b_fp16_r5_160.jsonl"), "history_mode": "R5_HYBRID"},
        {"tag": "Qwen3_4B_fp16_Repeat40", "input_jsonl": str(up / "t09_f1_risk_eval_160.jsonl"), "output_jsonl": str(out_b / "qwen3_4b_fp16_r5_repeat40.jsonl"), "history_mode": "R5_HYBRID", "max_docs": 40},
        {"tag": "Qwen3_4B_fp16_F4", "input_jsonl": str(up / "t09_f4_contamination_160.jsonl"), "output_jsonl": str(out_b / "qwen3_4b_fp16_f4_160.jsonl"), "history_mode": "FROM_RECORD", "id_field": "audit_id"},
    ],
)

arc = Path("/content/t09_b1_qwen3_4b.tar.gz")
with tarfile.open(arc, "w:gz") as tf:
    tf.add(out_b, arcname="llm_round_b")
print(f"B1_DONE ARCHIVE_MB={arc.stat().st_size / 1e6:.2f}", flush=True)
