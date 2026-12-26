"""Parameterized foreground-kernel slice driver for L4 BF16 Round-C inference.

Reads `/content/t09_slice_cfg.json` so each slice finishes well inside the ~55-min websocket window,
checkpoints every doc line-by-line, and avoids duplicate scripts or sticky OOM drops.
"""

import json
import subprocess
import sys
import tarfile
from pathlib import Path

work = Path("/content/t09_work")
work.mkdir(parents=True, exist_ok=True)
if not (work / "upload" / "t09_full_dev_risk_llm_input.jsonl").exists():
    with tarfile.open("/content/t09_colab_bundle_v2.tar.gz", "r:gz") as tf:
        tf.extractall(work)

cfg_p = Path("/content/t09_slice_cfg.json")
cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
if cfg.get("quant") == "nf4":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes", "accelerate"], check=True)
else:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "accelerate"], check=True)

sys.path.insert(0, str(work / "runners"))
import importlib
import run_round_c_chunk
importlib.reload(run_round_c_chunk)

out_c = Path("/content/t09_out/llm_round_c")
out_c.mkdir(parents=True, exist_ok=True)
in_p = "/content/t09_work/upload/t09_full_dev_risk_llm_input.jsonl"
out_p = str(out_c / cfg["output_filename"])

run_round_c_chunk.run_scaled_chunk(
    model_id=cfg["model_id"],
    quant=cfg["quant"],
    input_jsonl=in_p,
    output_jsonl=out_p,
    history_mode=cfg["history_mode"],
    tag=cfg["tag"],
    start_idx=int(cfg.get("start_idx", 0)),
    end_idx=int(cfg.get("end_idx", 0)),
    max_new_tokens=int(cfg.get("max_new_tokens", 544)),
    cu_rate_per_hr=float(cfg.get("cu_rate_per_hr", 2.20)),
)

# Count total unique lines saved so far
n_lines = sum(1 for ln in Path(out_p).open("r", encoding="utf-8") if ln.strip()) if Path(out_p).exists() else 0
print(f"SLICE_OK file={cfg['output_filename']} total_lines_so_far={n_lines}", flush=True)
