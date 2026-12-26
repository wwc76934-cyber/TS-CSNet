"""Foreground kernel driver C1: Scale Round-B Winner Qwen3-8B (nf4) R5_HYBRID across ALL 1,494 DEV PDFs!

Note: Saves to `/content/t09_out/llm_round_c/winner_full_dev_r5.jsonl` line-by-line (100% resumable!)
and packs `/content/t09_c1_qwen3_8b_r5.tar.gz` at completion.
"""

import subprocess, sys, tarfile
from pathlib import Path

work = Path("/content/t09_work")
work.mkdir(parents=True, exist_ok=True)
if not (work / "upload" / "t09_full_dev_risk_llm_input.jsonl").exists():
    with tarfile.open("/content/t09_colab_bundle_v2.tar.gz", "r:gz") as tf:
        tf.extractall(work)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes", "accelerate"], check=True)

sys.path.insert(0, str(work / "runners"))
from run_round_c_chunk import run_scaled_chunk

out_c = Path("/content/t09_out/llm_round_c")
out_c.mkdir(parents=True, exist_ok=True)
in_p = "/content/t09_work/upload/t09_full_dev_risk_llm_input.jsonl"
out_r5 = str(out_c / "winner_full_dev_r5.jsonl")

# Run full 1,494 DEV PDFs with non-sticky length-bucketed batching (loads Qwen3-8B from local cache in ~40s!)
run_scaled_chunk(
    model_id="Qwen/Qwen3-8B",
    quant="nf4",
    input_jsonl=in_p,
    output_jsonl=out_r5,
    history_mode="R5_HYBRID",
    tag="Qwen3_8B_nf4_FullDEV_R5",
    start_idx=0,
    end_idx=0,
    max_new_tokens=544,
)

arc = Path("/content/t09_c1_qwen3_8b_r5.tar.gz")
with tarfile.open(arc, "w:gz") as tf:
    tf.add(out_c, arcname="llm_round_c")
print(f"C1_R5_DONE ARCHIVE_MB={arc.stat().st_size / 1e6:.2f}", flush=True)
