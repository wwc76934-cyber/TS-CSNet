"""Foreground kernel driver C2: Full 1,494 DEV PDFs R0_NONE (M7 Single-Doc Ablation)!

Uses fast fp16 Qwen3-4B (or Qwen3-8B if budget permits) — defaults to Qwen3-8B nf4 for exact apples-to-apples
M8(R5) vs M7(R0) on the EXACT SAME Round-B winning model (`Qwen/Qwen3-8B`), guarded strictly inside 35 CU!
"""

import sys, tarfile
from pathlib import Path

sys.path.insert(0, "/content/t09_work/runners")
from run_round_c_chunk import run_scaled_chunk

out_c = Path("/content/t09_out/llm_round_c")
out_c.mkdir(parents=True, exist_ok=True)
in_p = "/content/t09_work/upload/t09_full_dev_risk_llm_input.jsonl"
out_r0 = str(out_c / "winner_full_dev_r0.jsonl")

run_scaled_chunk(
    model_id="Qwen/Qwen3-8B",
    quant="nf4",
    input_jsonl=in_p,
    output_jsonl=out_r0,
    history_mode="R0_NONE",
    tag="Qwen3_8B_nf4_FullDEV_R0",
    start_idx=0,
    end_idx=0,
    max_new_tokens=544,
)

arc = Path("/content/t09_c2_qwen3_8b_r0.tar.gz")
with tarfile.open(arc, "w:gz") as tf:
    tf.add(out_c, arcname="llm_round_c")
print(f"C2_R0_DONE ARCHIVE_MB={arc.stat().st_size / 1e6:.2f}", flush=True)
