"""Colab remote driver for TS-T09 Round-A: Environment verify + Dual Full-DEV Risk Embeddings."""

import subprocess
import sys
import tarfile
from pathlib import Path
import time

t0 = time.time()
work = Path("/content/t09_work")
out_emb = Path("/content/t09_out/embeddings")
work.mkdir(parents=True, exist_ok=True)
out_emb.mkdir(parents=True, exist_ok=True)

print("=== [1/4] Extracting t09_colab_bundle.tar.gz ===", flush=True)
with tarfile.open("/content/t09_colab_bundle.tar.gz", "r:gz") as tf:
    tf.extractall(work)

print("=== [2/4] Verifying GPU & installing bitsandbytes/accelerate ===", flush=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
import torch, transformers
print(f"PyTorch={torch.__version__} | transformers={transformers.__version__} | cap={torch.cuda.get_device_capability(0)}", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes", "accelerate"], check=True)

print("=== [3/4] Running Round-A Dual-Model Chunked Embeddings (1,494 DEV PDFs x 3 views x 2 models) ===", flush=True)
cmd = [
    sys.executable,
    str(work / "runners" / "run_round_a_embeddings.py"),
    "--input-dir", str(work / "upload"),
    "--output-dir", str(out_emb),
    "--batch-size", "48",
]
subprocess.run(cmd, check=True)

print("=== [4/4] Packing Round-A Embeddings Archive ===", flush=True)
arc = Path("/content/t09_round_a_embeddings.tar.gz")
with tarfile.open(arc, "w:gz") as tf:
    tf.add(out_emb, arcname="embeddings")
print(f"ROUND_A_ARCHIVE_MB={arc.stat().st_size / 1e6:.2f} | TOTAL_SEC={time.time() - t0:.1f}", flush=True)
