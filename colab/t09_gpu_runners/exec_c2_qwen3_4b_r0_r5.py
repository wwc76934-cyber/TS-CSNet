"""Foreground kernel driver C2: Run Qwen/Qwen3-4B-Instruct-2507 (fp16) across ALL 1,494 DEV PDFs
for R0_NONE (`M7` Single-Doc baseline) AND R5_HYBRID (`M8d_4B` apples-to-apples H2 & Q3 comparison)!

Runs both passes sequentially inside the active Jupyter kernel (zero idle reclaim!) with:
  * Per-pass resumability (checks existing JSONL document_ids)
  * Non-sticky bucketed fp16 batching (bs=8/6/4 on T4 15.4 GB -> ~0.13-0.16 docs/s, ~4.0-4.3 CU/pass)
  * Separate archive saved immediately after R0_NONE (`t09_c2_qwen3_4b_r0.tar.gz`) AND after R5_HYBRID (`t09_c2_qwen3_4b_r0_r5.tar.gz`)!
"""

import os
import subprocess
import sys
import tarfile
from pathlib import Path

work = Path("/content/t09_work")
work.mkdir(parents=True, exist_ok=True)
if not (work / "upload" / "t09_full_dev_risk_llm_input.jsonl").exists():
    with tarfile.open("/content/t09_colab_bundle_v2.tar.gz", "r:gz") as tf:
        tf.extractall(work)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "accelerate"], check=True)

sys.path.insert(0, str(work / "runners"))
from run_round_c_chunk import run_scaled_chunk

out_c = Path("/content/t09_out/llm_round_c")
out_c.mkdir(parents=True, exist_ok=True)
in_p = "/content/t09_work/upload/t09_full_dev_risk_llm_input.jsonl"
out_r0 = str(out_c / "qwen3_4b_full_dev_r0.jsonl")
out_r5 = str(out_c / "qwen3_4b_full_dev_r5.jsonl")
run_r5 = os.environ.get("T09_RUN_4B_R5", "1") == "1"

# Pass 1: Qwen3-4B (fp16) R0_NONE across ALL 1,494 DEV PDFs (M7 Single-Doc baseline!)
run_scaled_chunk(
    model_id="Qwen/Qwen3-4B-Instruct-2507",
    quant="fp16",
    input_jsonl=in_p,
    output_jsonl=out_r0,
    history_mode="R0_NONE",
    tag="Qwen3_4B_fp16_FullDEV_R0",
    start_idx=0,
    end_idx=0,
    max_new_tokens=512,
)

arc_r0 = Path("/content/t09_c2_qwen3_4b_r0.tar.gz")
with tarfile.open(arc_r0, "w:gz") as tf:
    tf.add(out_c / "qwen3_4b_full_dev_r0.jsonl", arcname="llm_round_c/qwen3_4b_full_dev_r0.jsonl")
    if (out_c / "qwen3_4b_full_dev_r0.manifest.json").exists():
        tf.add(out_c / "qwen3_4b_full_dev_r0.manifest.json", arcname="llm_round_c/qwen3_4b_full_dev_r0.manifest.json")
print(f"C2_4B_R0_DONE ARCHIVE_MB={arc_r0.stat().st_size / 1e6:.2f}", flush=True)

# Pass 2: Qwen3-4B (fp16) R5_HYBRID across ALL 1,494 DEV PDFs (apples-to-apples H2 & Q3!)
if run_r5:
    run_scaled_chunk(
        model_id="Qwen/Qwen3-4B-Instruct-2507",
        quant="fp16",
        input_jsonl=in_p,
        output_jsonl=out_r5,
        history_mode="R5_HYBRID",
        tag="Qwen3_4B_fp16_FullDEV_R5",
        start_idx=0,
        end_idx=0,
        max_new_tokens=512,
    )

arc_all = Path("/content/t09_c2_qwen3_4b_r0_r5.tar.gz")
with tarfile.open(arc_all, "w:gz") as tf:
    for fn in [
        "qwen3_4b_full_dev_r0.jsonl",
        "qwen3_4b_full_dev_r0.manifest.json",
        "qwen3_4b_full_dev_r5.jsonl",
        "qwen3_4b_full_dev_r5.manifest.json",
    ]:
        fp = out_c / fn
        if fp.exists():
            tf.add(fp, arcname=f"llm_round_c/{fn}")
print(f"C2_4B_ALL_DONE ARCHIVE_MB={arc_all.stat().st_size / 1e6:.2f}", flush=True)
