"""TS-T07-G5/G7: Pack clean, verified public-text corpora for Colab & import verified GPU outputs back locally.

Strict Privacy & Isolation Policy:
  * Only public corporate disclosure texts (Eastmoney change reasons & parsed Cninfo PDFs) are packed.
  * ZERO market prices, ZERO V2 scores, ZERO private data, ZERO credentials.
  * 2010-2025 historical texts and 2026 texts are packed into SEPARATE files!
  * Import mode verifies every shard's `.done` SHA-256 hash and manifest before copying into
    `data/text_t07/feature/embeddings/` or `data/text_t07/feature/llm_extractions/`.

Usage:
  python -B scripts\\v3_t07_09_pack_and_import_colab.py --mode pack
  python -B scripts\\v3_t07_09_pack_and_import_colab.py --mode import --src <path_to_downloaded_drive_folder>
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v3.embeddings.runner import verify_output
from tscs_alpha.v3.event_extraction.schema import anonymize_disclosure_text, make_counterfactual_text
from tscs_alpha.v3.paths import t06_raw_text_dir, t07_data_dir, t07_out_dir, v2_extended_data_dir


def _write_jsonl(path: Path, rows: List[dict]) -> Dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    raw = path.read_bytes()
    return {
        "file": path.name,
        "n_docs": len(rows),
        "bytes": len(raw),
        "size_mb": round(len(raw) / 1e6, 3),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _csi500_code6_set() -> set[str]:
    mem_dir = v2_extended_data_dir() / "members"
    s = set()
    if mem_dir.exists():
        for f in mem_dir.glob("*.parquet"):
            for c in pd.read_parquet(f, columns=["code"])["code"].astype(str):
                s.add(c.split(".")[1])
    return s


def run_pack() -> None:
    norm_dir = t07_data_dir("normalized")
    upload_dir = t07_data_dir("colab_upload")
    out_dir = t07_out_dir("compute")
    csi500 = _csi500_code6_set()

    em_hist_p = norm_dir / "eastmoney_forecasts_004_2010_2025.parquet"
    em_26_p = norm_dir / "eastmoney_forecasts_004_2026.parquet"
    if not em_hist_p.exists():
        raise FileNotFoundError(f"Normalized Eastmoney forecasts not yet built: {em_hist_p}")

    em_hist = pd.read_parquet(em_hist_p)
    em_hist = em_hist[em_hist["stock_code"].isin(csi500) & (em_hist["change_reason"].str.len() >= 10)].copy()
    em_hist = em_hist.sort_values(["notice_date", "document_id"]).drop_duplicates(subset=["document_id"]).reset_index(drop=True)

    rows_hist, rows_anon = [], []
    for _, r in em_hist.iterrows():
        txt = str(r["change_reason"]).strip()
        nd = str(r["notice_date"])[:10]
        split = "DEV_2013_2021" if ("2013-01-01" <= nd <= "2021-12-31") else ("WARMUP_2010_2012" if nd < "2013-01-01" else "TEXT_CONFIRM_2022_2025")
        rows_hist.append({
            "document_id": str(r["document_id"]),
            "security_id": str(r["security_id"]),
            "stock_code": str(r["stock_code"]),
            "notice_date": nd,
            "report_period": str(r["report_period"]),
            "predict_type": str(r["predict_type"]),
            "split_partition": split,
            "text": txt,
            "content_hash": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
        })
        anon_txt = anonymize_disclosure_text(txt, str(r["stock_code"]), str(r.get("sec_name_at_source", "")))
        rows_anon.append({
            "document_id": "anon:" + str(r["document_id"]),
            "base_document_id": str(r["document_id"]),
            "split_partition": split,
            "text": anon_txt,
            "content_hash": hashlib.sha256(anon_txt.encode("utf-8")).hexdigest(),
        })

    manifest_corpora: Dict[str, object] = {}
    manifest_corpora["corpus_em_reasons_2010_2025_csi500.jsonl"] = _write_jsonl(
        upload_dir / "corpus_em_reasons_2010_2025_csi500.jsonl", rows_hist
    )
    manifest_corpora["corpus_em_reasons_2010_2025_anonymized.jsonl"] = _write_jsonl(
        upload_dir / "corpus_em_reasons_2010_2025_anonymized.jsonl", rows_anon
    )

    # Separate 2026 partition (strictly isolated)
    if em_26_p.exists():
        em26 = pd.read_parquet(em_26_p)
        em26 = em26[em26["stock_code"].isin(csi500) & (em26["change_reason"].str.len() >= 10)].copy()
        rows_26 = [
            {
                "document_id": str(r["document_id"]),
                "security_id": str(r["security_id"]),
                "notice_date": str(r["notice_date"])[:10],
                "report_period": str(r["report_period"]),
                "predict_type": str(r["predict_type"]),
                "split_partition": "ISOLATED_2026",
                "text": str(r["change_reason"]).strip(),
                "content_hash": hashlib.sha256(str(r["change_reason"]).strip().encode("utf-8")).hexdigest(),
            }
            for _, r in em26.iterrows()
        ]
        manifest_corpora["corpus_em_reasons_2026_isolated.jsonl"] = _write_jsonl(
            upload_dir / "corpus_em_reasons_2026_isolated.jsonl", rows_26
        )

    # Parsed Cninfo PDF texts (combine T07 parsed PDFs + T06 verified sample PDFs without duplicates)
    pdf_map: Dict[str, dict] = {}
    for root_txt in (t07_data_dir("normalized", "cninfo_pdf_text"), t06_raw_text_dir() / "normalized" / "cninfo_text"):
        if not root_txt.exists():
            continue
        for f in sorted(root_txt.glob("*/*.txt")):
            did = f"cninfo:{f.stem}"
            if did in pdf_map:
                continue
            txt = f.read_text(encoding="utf-8").strip()
            if len(txt) < 50:
                continue
            pdf_map[did] = {
                "document_id": did,
                "stock_code": f.parent.name,
                "text": txt,
                "content_hash": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
            }
    if pdf_map:
        manifest_corpora["corpus_cninfo_pdfs_parsed.jsonl"] = _write_jsonl(
            upload_dir / "corpus_cninfo_pdfs_parsed.jsonl", list(pdf_map.values())
        )

    # Stratified 200-doc LLM audit pack (strictly from DEV 2013-2021!) + 50 anonymized + 50 counterfactuals
    dev_only = [r for r in rows_hist if r["split_partition"] == "DEV_2013_2021" and len(r["text"]) >= 40]
    rng = np.random.default_rng(20261225)
    pick_idx = rng.choice(len(dev_only), size=min(200, len(dev_only)), replace=False)
    audit_rows = []
    for k_i, idx in enumerate(sorted(pick_idx.tolist())):
        r = dict(dev_only[idx])
        r["audit_role"] = "original"
        audit_rows.append(r)
        if k_i < 50:
            at = anonymize_disclosure_text(r["text"], r["stock_code"], "")
            audit_rows.append({
                "document_id": f"audit_anon:{r['document_id']}",
                "base_document_id": r["document_id"],
                "audit_role": "anonymized",
                "text": at,
                "content_hash": hashlib.sha256(at.encode("utf-8")).hexdigest(),
            })
            cft, cf_dir = make_counterfactual_text(r["text"])
            audit_rows.append({
                "document_id": f"audit_cf:{r['document_id']}",
                "base_document_id": r["document_id"],
                "audit_role": "counterfactual",
                "cf_direction": cf_dir,
                "text": cft,
                "content_hash": hashlib.sha256(cft.encode("utf-8")).hexdigest(),
            })
    manifest_corpora["corpus_llm_audit_200.jsonl"] = _write_jsonl(
        upload_dir / "corpus_llm_audit_200.jsonl", audit_rows
    )

    # Write SHA256SUMS.txt & pack_manifest.json (to BOTH upload_dir and outputs/v3_research/t07/compute/)
    with (upload_dir / "SHA256SUMS.txt").open("w", encoding="utf-8", newline="\n") as f:
        for fname in sorted(manifest_corpora.keys()):
            f.write(f"{manifest_corpora[fname]['sha256']}  {fname}\n")

    pack_meta = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "upload_dir": str(upload_dir),
        "privacy_guarantee": "Public corporate disclosures only; zero prices, zero private data, zero credentials.",
        "corpora": manifest_corpora,
    }
    (upload_dir / "pack_manifest.json").write_text(json.dumps(pack_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "g5_colab_pack_manifest.json").write_text(json.dumps(pack_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PACK COMPLETE ->", upload_dir)
    print(json.dumps(pack_meta, ensure_ascii=False, indent=2))


def run_import(src_dir: Path) -> None:
    """Verify & import downloaded Colab embedding shards or LLM extraction JSONLs into data/text_t07/feature/."""
    src = Path(src_dir)
    if not src.exists():
        raise FileNotFoundError(f"Source directory not found: {src}")

    emb_dest_root = t07_data_dir("feature", "embeddings")
    llm_dest_root = t07_data_dir("feature", "llm_extractions")
    out_dir = t07_out_dir("compute")
    report: Dict[str, object] = {"imported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "source": str(src), "embeddings": {}, "llm_extractions": []}

    # Detect embedding directories (containing manifest.json + shard_*.done)
    for mpath in sorted(src.rglob("manifest.json")):
        cand_dir = mpath.parent
        done_files = list(cand_dir.glob("shard_*.done"))
        if not done_files:
            continue
        ver = verify_output(cand_dir)
        if ver["bad_shards"]:
            raise RuntimeError(f"Refusing to import corrupted embedding dir {cand_dir}: bad_shards={ver['bad_shards']}")
        dest = emb_dest_root / cand_dir.name
        if dest.exists():
            # Never silently overwrite conflicting manifest!
            old_m = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
            new_m = json.loads(mpath.read_text(encoding="utf-8"))
            if old_m.get("data_fingerprint") != new_m.get("data_fingerprint") or old_m.get("model_id") != new_m.get("model_id"):
                raise RuntimeError(f"Manifest conflict at {dest}! Move or rename before importing.")
        shutil.copytree(cand_dir, dest, dirs_exist_ok=True)
        ver_dest = verify_output(dest)
        assert not ver_dest["bad_shards"]
        report["embeddings"][cand_dir.name] = {
            "shards": ver_dest["shards"],
            "manifest": json.loads(mpath.read_text(encoding="utf-8")),
            "dest": str(dest),
        }

    # Detect LLM extraction JSONLs
    for jf in sorted(src.rglob("*.jsonl")):
        if any(k in jf.name for k in ("audit_", "full_em_reasons")):
            dest_f = llm_dest_root / jf.name
            shutil.copy2(jf, dest_f)
            n_lines = sum(1 for line in dest_f.read_text(encoding="utf-8").splitlines() if line.strip())
            report["llm_extractions"].append({
                "file": jf.name, "n_records": n_lines,
                "sha256": hashlib.sha256(dest_f.read_bytes()).hexdigest(), "dest": str(dest_f),
            })

    (out_dir / "g5_colab_import_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("IMPORT VERIFIED OK:")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pack", "import"], required=True)
    ap.add_argument("--src", default="", help="Downloaded Colab output folder (for --mode import)")
    args = ap.parse_args()
    if args.mode == "pack":
        run_pack()
    else:
        if not args.src:
            raise SystemExit("--src is required for --mode import")
        run_import(Path(args.src))


if __name__ == "__main__":
    main()
