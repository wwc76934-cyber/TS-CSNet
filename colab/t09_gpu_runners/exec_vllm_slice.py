"""Single-slice vLLM foreground runner driven by `/content/t09_vllm_slice.json`.

Auto-bootstraps `/content/t09_work` and `vllm` on a fresh T4 runtime, reads UTF-8-SIG safely,
streams live child progress lines to Jupyter iopub (zero idle timeout!), and appends JSONL cleanly.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

work = Path("/content/t09_work")
work.mkdir(parents=True, exist_ok=True)
if not (work / "upload" / "t09_full_dev_risk_llm_input.jsonl").exists():
    with tarfile.open("/content/t09_colab_bundle_v2.tar.gz", "r:gz") as tf:
        tf.extractall(work)
if Path("/content/run_vllm_t09.py").exists():
    shutil.copy("/content/run_vllm_t09.py", work / "runners" / "run_vllm_t09.py")
if importlib.util.find_spec("vllm") is None:
    print("[BOOTSTRAP] Installing vLLM...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)

cfg = json.loads(Path("/content/t09_vllm_slice.json").read_text(encoding="utf-8-sig"))
env = os.environ.copy()
env["VLLM_USE_V1"] = "0"
env["VLLM_ATTENTION_BACKEND"] = "XFORMERS"
env["PYTHONUNBUFFERED"] = "1"

cmd = [
    sys.executable, "/content/t09_work/runners/run_vllm_t09.py",
    "--model-id", cfg["model_id"],
    "--quantization", cfg["quantization"],
    "--input-jsonl", cfg["input_jsonl"],
    "--output-jsonl", cfg["output_jsonl"],
    "--history-mode", cfg["history_mode"],
    "--tag", cfg["tag"],
    "--start-idx", str(cfg.get("start_idx", 0)),
    "--end-idx", str(cfg.get("end_idx", 0)),
    "--max-new-tokens", str(cfg.get("max_new_tokens", 544)),
    "--chunk-size", str(cfg.get("chunk_size", 190)),
]

proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
tail_lines = []
for line in proc.stdout:
    s = line.rstrip()
    tail_lines.append(s)
    if len(tail_lines) > 30:
        tail_lines.pop(0)
    if any(k in s for k in [">>>", "Loaded vLLM", "ok=", "[DONE", "Traceback", "Error", "Exception", "SLICE_"]):
        print(s, flush=True)
rc = proc.wait()
out_p = Path(cfg["output_jsonl"])
n_tot = sum(1 for ln in out_p.open("r", encoding="utf-8") if ln.strip()) if out_p.exists() else 0
print(f"SLICE_FINISH rc={rc} file={out_p.name} total_lines={n_tot}", flush=True)
if rc != 0:
    print("--- LAST 30 CHILD LINES ---", flush=True)
    for tl in tail_lines:
        print(tl, flush=True)
    raise RuntimeError(f"vLLM slice failed with exit code {rc}")
