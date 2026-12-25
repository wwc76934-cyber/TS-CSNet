"""TS-T08-D5 / Part IV: Unified SHA-256 Verified Importer for Colab GPU Outputs.

Unifies import target strictly to `t08_colab_imported_dir()` (`data/text_t08/colab_imported/`),
verifies every shard SHA-256, verifies strictly DEV-only partitions (`DEV_2013_2021`), generates
chunk-aggregated document matrices (`doc_embeddings.npy` + `doc_index.parquet`) when absent,
and imports Stage-3 audit JSONLs, Stage-4 risk PDF JSONLs, and Stage-1 benchmark reports.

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
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tscs_alpha.v3.embeddings.runner import (
    DEV_ALLOWED_PARTITIONS,
    aggregate_sharded_embeddings,
    verify_output,
)
from tscs_alpha.v3.paths import t08_colab_imported_dir, t08_out_dir


def import_t08_colab_outputs(
    src_dir: Path,
    data_root: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    require_dev_only: bool = True,
) -> Dict[str, object]:
    src = Path(src_dir)
    if not src.exists():
        raise FileNotFoundError(f"Colab output directory not found: {src}")

    base = Path(data_root) if data_root is not None else t08_colab_imported_dir()
    emb_root = base / "embeddings"
    llm_root = base / "llm_extractions"
    bench_root = base / "benchmarks"
    for d in (emb_root, llm_root, bench_root):
        d.mkdir(parents=True, exist_ok=True)

    rep_dir = Path(out_dir) if out_dir is not None else t08_out_dir("compute")
    rep_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, object] = {
        "imported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": str(src),
        "target_root": str(base),
        "embeddings": {},
        "llm_extractions": [],
        "benchmarks": [],
    }

    # 1. Verify & import sharded embeddings (refuse corrupted shards, non-DEV partitions, or manifest conflicts!)
    for mpath in sorted(src.rglob("manifest.json")):
        cand = mpath.parent
        # Skip benchmark scratch subdirs
        if "benchmarks" in cand.parts or cand.name.startswith("bench_"):
            continue
        if not list(cand.glob("shard_*.done")):
            continue
        ver = verify_output(cand)
        if ver["bad_shards"]:
            raise RuntimeError(f"Corrupted embedding shards in {cand}: {ver['bad_shards']}")
        new_m = json.loads(mpath.read_text(encoding="utf-8"))
        if require_dev_only:
            parts = new_m.get("partitions", [])
            bad = [p for p in parts if p not in set(DEV_ALLOWED_PARTITIONS)]
            if not parts or bad:
                raise ValueError(f"Refusing non-DEV embedding job {cand.name}: partitions={parts}")

        dest = emb_root / cand.name
        if dest.exists() and (dest / "manifest.json").exists():
            old_m = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
            for key in ("model_id", "revision_resolved", "data_fingerprint", "pooling", "max_len"):
                if old_m.get(key) != new_m.get(key):
                    raise RuntimeError(f"Manifest conflict on {dest} key={key}: {old_m.get(key)} != {new_m.get(key)}")

        shutil.copytree(cand, dest, dirs_exist_ok=True)
        ver2 = verify_output(dest)
        assert not ver2["bad_shards"]
        # Ensure chunk-aggregated doc_embeddings.npy + doc_index.parquet exist and match shards!
        if not ((dest / "doc_embeddings.npy").exists() and (dest / "doc_index.parquet").exists()):
            _, _, agg_stats = aggregate_sharded_embeddings(dest, save_cache=True)
            new_m.update(agg_stats)
            (dest / "manifest.json").write_text(json.dumps(new_m, ensure_ascii=False, indent=2), encoding="utf-8")

        report["embeddings"][cand.name] = {
            "shards": ver2["shards"],
            "model_id": new_m.get("model_id"),
            "revision_resolved": new_m.get("revision_resolved"),
            "pooling": new_m.get("pooling"),
            "aggregation_method": new_m.get("aggregation_method", "chunk_tok_weighted_mean_l2"),
            "n_docs": new_m.get("n_docs"),
            "n_docs_aggregated": new_m.get("n_docs_aggregated"),
            "embedding_dimension": new_m.get("embedding_dimension"),
            "partitions": new_m.get("partitions"),
            "dest": str(dest),
        }

    # 2. Import LLM extraction JSONLs (Stage-3 audit, Stage-4 risk PDF, optional Round-2 DEV) & quality reports
    for jf in sorted(src.rglob("*.jsonl")):
        if any(k in jf.name for k in ("t08_audit_", "t08_risk_pdf_", "t08_dev_")):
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

    # 3. Import benchmark & runtime summaries
    for pat, out_name in [
        ("benchmark_summary.json", "d1_colab_benchmark_summary.json"),
        ("batch_embeddings_summary.json", "d2_colab_embeddings_summary.json"),
        ("stage1_benchmark_summary.json", "d1_colab_stage1_summary.json"),
        ("stage4_risk_llm_summary.json", "d4_colab_stage4_risk_summary.json"),
    ]:
        for bf in sorted(src.rglob(pat)):
            dest_b = bench_root / bf.name
            shutil.copy2(bf, dest_b)
            shutil.copy2(bf, rep_dir / out_name)
            report["benchmarks"].append(str(dest_b))

    (rep_dir / "d5_colab_import_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Local directory containing downloaded t08_output/")
    ap.add_argument("--target", default=None, help="Optional override target import root")
    args = ap.parse_args()
    rep = import_t08_colab_outputs(Path(args.src), data_root=Path(args.target) if args.target else None)
    print("TS-T08 COLAB IMPORT VERIFIED OK:")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
