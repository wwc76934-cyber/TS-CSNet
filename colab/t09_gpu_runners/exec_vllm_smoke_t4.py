"""4-minute T4 vLLM speed & compatibility probe:
  1) Qwen/Qwen3-8B-AWQ (quantization=awq, dtype=half) on 30 eval docs
  2) Qwen/Qwen3-4B-Instruct-2507 (native fp16, dtype=half) on 30 eval docs (fallback / comparison!)
"""

import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

work = Path("/content/t09_work")
work.mkdir(parents=True, exist_ok=True)
if not (work / "upload" / "t09_f1_eval_160.jsonl").exists():
    with tarfile.open("/content/t09_colab_bundle_v2.tar.gz", "r:gz") as tf:
        tf.extractall(work)
if Path("/content/run_vllm_t09.py").exists():
    shutil.copy("/content/run_vllm_t09.py", work / "runners" / "run_vllm_t09.py")

print("[1/3] Installing vLLM...", flush=True)
r_pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=False)
print(f"  pip vllm exit={r_pip.returncode}", flush=True)

in_160 = "/content/t09_work/upload/t09_f1_eval_160.jsonl"
out_smoke = "/content/t09_out/vllm_smoke"
Path(out_smoke).mkdir(parents=True, exist_ok=True)

print("[2/3] Testing vLLM + Qwen/Qwen3-8B-AWQ (awq, half) on 30 docs...", flush=True)
r1 = subprocess.run([
    sys.executable, "/content/t09_work/runners/run_vllm_t09.py",
    "--model-id", "Qwen/Qwen3-8B-AWQ",
    "--quantization", "awq",
    "--input-jsonl", in_160,
    "--output-jsonl", f"{out_smoke}/qwen3_8b_awq_smoke30.jsonl",
    "--history-mode", "R5_HYBRID",
    "--tag", "Qwen3_8B_AWQ_vLLM_Smoke30",
    "--limit", "30",
    "--chunk-size", "30",
], capture_output=False)
print(f"  AWQ_8B_EXIT={r1.returncode}", flush=True)

print("[3/3] Testing vLLM + Qwen/Qwen3-4B-Instruct-2507 (native fp16, half) on 30 docs...", flush=True)
r2 = subprocess.run([
    sys.executable, "/content/t09_work/runners/run_vllm_t09.py",
    "--model-id", "Qwen/Qwen3-4B-Instruct-2507",
    "--quantization", "none",
    "--input-jsonl", in_160,
    "--output-jsonl", f"{out_smoke}/qwen3_4b_fp16_smoke30.jsonl",
    "--history-mode", "R5_HYBRID",
    "--tag", "Qwen3_4B_FP16_vLLM_Smoke30",
    "--limit", "30",
    "--chunk-size", "30",
], capture_output=False)
print(f"  FP16_4B_EXIT={r2.returncode}", flush=True)
