"""Foreground kernel driver B3: Qwen3-4B NF4 QuantCheck30 + Qwen3-8B (4-bit NF4 non-thinking) R5 / F4_160."""

import sys, tarfile
from pathlib import Path

work = Path("/content/t09_work")
out_b = Path("/content/t09_out/llm_round_b")
out_b.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(work / "runners"))
from run_llm_multi_job import run_model_jobs_in_memory

up = work / "upload"
run_model_jobs_in_memory(
    model_id="Qwen/Qwen3-4B-Instruct-2507",
    quant="nf4",
    batch_size=6,
    max_new_tokens=640,
    jobs=[
        {"tag": "Qwen3_4B_nf4_QCheck30", "input_jsonl": str(up / "t09_f1_risk_eval_160.jsonl"), "output_jsonl": str(out_b / "qwen3_4b_nf4_r5_qcheck30.jsonl"), "history_mode": "R5_HYBRID", "max_docs": 30},
    ],
)
run_model_jobs_in_memory(
    model_id="Qwen/Qwen3-8B",
    quant="nf4",
    batch_size=6,
    max_new_tokens=640,
    jobs=[
        {"tag": "Qwen3_8B_nf4_R5", "input_jsonl": str(up / "t09_f1_risk_eval_160.jsonl"), "output_jsonl": str(out_b / "qwen3_8b_nf4_r5_160.jsonl"), "history_mode": "R5_HYBRID"},
        {"tag": "Qwen3_8B_nf4_F4", "input_jsonl": str(up / "t09_f4_contamination_160.jsonl"), "output_jsonl": str(out_b / "qwen3_8b_nf4_f4_160.jsonl"), "history_mode": "FROM_RECORD", "id_field": "audit_id"},
    ],
)

arc = Path("/content/t09_b3_qwen3_8b.tar.gz")
with tarfile.open(arc, "w:gz") as tf:
    tf.add(out_b, arcname="llm_round_b")
print(f"B3_DONE ARCHIVE_MB={arc.stat().st_size / 1e6:.2f}", flush=True)
