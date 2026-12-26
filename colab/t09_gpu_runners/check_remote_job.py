"""Lightweight Colab remote status checker for detached Round-B / Round-C GPU runs."""

import os
import subprocess
from pathlib import Path

for tag, pid_p, log_p, arc_p in [
    ("ROUND_B", Path("/content/t09_round_b.pid"), Path("/content/t09_round_b.log"), Path("/content/t09_round_b_llm.tar.gz")),
    ("ROUND_C", Path("/content/t09_round_c.pid"), Path("/content/t09_round_c.log"), Path("/content/t09_round_c_llm.tar.gz")),
]:
    if pid_p.exists():
        pid = int(pid_p.read_text().strip())
        alive = os.path.exists(f"/proc/{pid}")
        arc_mb = round(arc_p.stat().st_size / 1e6, 2) if arc_p.exists() else 0.0
        print(f"=== {tag}: PID={pid} | ALIVE={alive} | ARCHIVE_MB={arc_mb} ===", flush=True)
        if log_p.exists():
            lines = log_p.read_text(encoding="utf-8", errors="ignore").splitlines()
            print("\n".join(lines[-30:]), flush=True)

r_nv = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=False)
print("GPU:", r_nv.stdout.strip(), flush=True)
