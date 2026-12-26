"""Detached launcher for TS-T09 Round-B on Colab T4 (immune to local WebSocket hiccups!)."""

import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

work = Path("/content/t09_work")
v2 = Path("/content/t09_colab_bundle_v2.tar.gz")
assert v2.exists(), "Missing /content/t09_colab_bundle_v2.tar.gz"
with tarfile.open(v2, "r:gz") as tf:
    tf.extractall(work)

pid_file = Path("/content/t09_round_b.pid")
log_file = Path("/content/t09_round_b.log")

# Avoid double-launching if already running
if pid_file.exists():
    old_pid = int(pid_file.read_text().strip())
    if os.path.exists(f"/proc/{old_pid}"):
        print(f"ALREADY RUNNING PID={old_pid}", flush=True)
        print(log_file.read_text(encoding="utf-8", errors="ignore")[-2000:], flush=True)
        sys.exit(0)

fout = log_file.open("w", encoding="utf-8")
proc = subprocess.Popen(
    [sys.executable, "-u", str(work / "runners" / "driver_round_b.py")],
    stdout=fout,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    cwd="/content",
)
pid_file.write_text(str(proc.pid), encoding="utf-8")
print(f"LAUNCHED_ROUND_B_DETACHED PID={proc.pid}", flush=True)
time.sleep(5)
alive = proc.poll() is None
print(f"ALIVE_AFTER_5S={alive} | POLL={proc.poll()}", flush=True)
print(log_file.read_text(encoding="utf-8", errors="ignore")[-1500:], flush=True)
