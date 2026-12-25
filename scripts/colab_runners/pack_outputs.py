"""Pack verified /content/t08_output into /content/t08_output_round1.tar.gz with SHA-256."""
import hashlib, tarfile
from pathlib import Path

src = Path("/content/t08_output")
dst = Path("/content/t08_output_round1.tar.gz")
with tarfile.open(dst, "w:gz") as tf:
    tf.add(src, arcname="t08_output")
sha = hashlib.sha256(dst.read_bytes()).hexdigest()
Path("/content/t08_output_round1.sha256").write_text(sha, encoding="utf-8")
print(f"PACKED {dst} -> {dst.stat().st_size / 1e6:.2f} MB | sha256={sha}", flush=True)
