"""TS-T08-D5: One-command SHA-256 verified importer for Colab GPU outputs (embeddings + LLM extractions).

Usage:
  python -B scripts\\v3_t08_09_import_colab_outputs.py --src <path_to_downloaded_t08_output>
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tscs_alpha.v3.embeddings.runner import verify_output


def import_t08_colab_outputs(src_dir: Path, data_root: Path | None = None, out_dir: Path | None = None) -> Dict[str, object]:
    src = Path(src_dir)
    if not src.exists():
        raise FileNotFoundError(f"Colab output directory not found: {src}")

    base = Path(data_root) if data_root else (PROJECT_ROOT / "data" / "text_t08" / "feature")
    emb_root = base / "embeddings"
    llm_root = base / "llm_extractions"
    bench_root = base / "benchmarks"
    for d in (emb_root, llm_root, bench_root):
        d.mkdir(parents=True, exist_ok=True)

    rep_dir = Path(out_dir) if out_dir else (PROJECT_ROOT / "outputs" / "v3_research" / "t08" / "compute")
    rep_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, object] = {
        "imported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": str(src),
        "embeddings": {},
        "llm_extractions": [],
        "benchmarks": [],
    }

    # 1. Verify & import sharded embeddings (refuse corrupted shards or conflicting manifests!)
    for mpath in sorted(src.rglob("manifest.json")):
        cand = mpath.parent
        if not list(cand.glob("shard_*.done")):
            continue
        ver = verify_output(cand)
        if ver["bad_shards"]:
            raise RuntimeError(f"Corrupted embedding shards in {cand}: {ver['bad_shards']}")
        dest = emb_root / cand.name
        new_m = json.loads(mpath.read_text(encoding="utf-8"))
        if dest.exists() and (dest / "manifest.json").exists():
            old_m = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
            for key in ("model_id", "revision_resolved", "data_fingerprint", "pooling", "max_len"):
                if old_m.get(key) != new_m.get(key):
                    raise RuntimeError(f"Manifest conflict on {dest} key={key}: {old_m.get(key)} != {new_m.get(key)}")
        shutil.copytree(cand, dest, dirs_exist_ok=True)
        ver2 = verify_output(dest)
        assert not ver2["bad_shards"]
        report["embeddings"][cand.name] = {
            "shards": ver2["shards"],
            "model_id": new_m.get("model_id"),
            "revision_resolved": new_m.get("revision_resolved"),
            "n_docs": new_m.get("n_docs"),
            "embedding_dimension": new_m.get("embedding_dimension"),
            "dest": str(dest),
        }

    # 2. Import LLM extraction jsonls & quality reports
    for jf in sorted(src.rglob("*.jsonl")):
        if any(k in jf.name for k in ("t08_audit_", "t08_dev_", "audit_", "full_em_reasons")):
            dest_f = llm_root / jf.name
            shutil.copy2(jf, dest_f)
            n_lines = sum(1 for ln in dest_f.read_text(encoding="utf-8").splitlines() if ln.strip())
            report["llm_extractions"].append({
                "file": jf.name,
                "n_records": n_lines,
                "sha256": hashlib.sha256(dest_f.read_bytes()).hexdigest(),
                "dest": str(dest_f),
            })
    for qf in sorted(src.rglob("*quality_report.json")):
        dest_q = llm_root / qf.name
        shutil.copy2(qf, dest_q)
        shutil.copy2(qf, rep_dir / qf.name)

    # 3. Import benchmark summaries
    for bf in sorted(src.rglob("benchmark_summary.json")):
        dest_b = bench_root / bf.name
        shutil.copy2(bf, dest_b)
        shutil.copy2(bf, rep_dir / "d1_colab_benchmark_summary.json")
        report["benchmarks"].append(str(dest_b))

    (rep_dir / "d5_colab_import_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Local directory containing downloaded MyDrive/tscs_v3/t08_output/")
    args = ap.parse_args()
    rep = import_t08_colab_outputs(Path(args.src))
    print("TS-T08 COLAB IMPORT VERIFIED OK:")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
