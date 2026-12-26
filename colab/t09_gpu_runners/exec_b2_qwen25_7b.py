"""Foreground kernel driver B2: Qwen2.5-7B-Instruct (4-bit NF4 fp16 compute) R0 / R5 / F4_160."""

import sys, tarfile
from pathlib import Path

work = Path("/content/t09_work")
out_b = Path("/content/t09_out/llm_round_b")
out_b.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(work / "runners"))
from run_llm_multi_job import run_model_jobs_in_memory

up = work / "upload"
run_model_jobs_in_memory(
    model_id="Qwen/Qwen2.5-7B-Instruct",
    quant="nf4",
    batch_size=6,
    max_new_tokens=640,
    jobs=[
        {"tag": "Qwen25_7B_nf4_R0", "input_jsonl": str(up / "t09_f1_risk_eval_160.jsonl"), "output_jsonl": str(out_b / "qwen25_7b_nf4_r0_160.jsonl"), "history_mode": "R0_NONE"},
        {"tag": "Qwen25_7B_nf4_R5", "input_jsonl": str(up / "t09_f1_risk_eval_160.jsonl"), "output_jsonl": str(out_b / "qwen25_7b_nf4_r5_160.jsonl"), "history_mode": "R5_HYBRID"},
        {"tag": "Qwen25_7B_nf4_F4", "input_jsonl": str(up / "t09_f4_contamination_160.jsonl"), "output_jsonl": str(out_b / "qwen25_7b_nf4_f4_160.jsonl"), "history_mode": "FROM_RECORD", "id_field": "audit_id"},
    ],
)

arc = Path("/content/t09_b2_qwen25_7b.tar.gz")
with tarfile.open(arc, "w:gz") as tf:
    tf.add(out_b, arcname="llm_round_b")
print(f"B2_DONE ARCHIVE_MB={arc.stat().st_size / 1e6:.2f}", flush=True)
