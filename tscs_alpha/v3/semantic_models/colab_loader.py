"""Canonical Unified Loader for Colab GPU Semantic Assets (TS-T08 Part IV).

Strictly enforces:
  1. Single unified import root (`data/text_t08/colab_imported/` by default, overridable via
     `imported_root` for isolated mock E2E testing).
  2. Strict `document_id` / `base_document_id` alignment and DEV-only partition verification.
  3. ZERO silent fallback to local `BAAI/bge-small-zh-v1.5` when `Qwen3-Embedding-0.6B`,
     `BAAI/bge-m3`, or `Qwen3-4B-Instruct-2507` outputs are absent — explicitly returns
     `status="PENDING"`!
  4. Strict coverage guard on LLM features (`M7_Qwen3_4B_Extraction`): refuses to report
     200-doc audit-only extractions as full-DEV M7 operating/portfolio evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tscs_alpha.v3.embeddings.runner import (
    DEV_ALLOWED_PARTITIONS,
    aggregate_sharded_embeddings,
)
from tscs_alpha.v3.paths import t08_colab_imported_dir

COLAB_EMBEDDING_JOB_MAP: Dict[str, Dict[str, str]] = {
    "qwen3_emb_0.6b": {
        "orig": "dev_forecasts_orig_qwen3_0.6b",
        "p4_anon": "dev_forecasts_p4_anon_qwen3_0.6b",
        "p5_denum": "dev_forecasts_p5_denum_qwen3_0.6b",
        "risk_titles_all": "dev_risk_titles_all_qwen3_0.6b",
        "risk_matched282_title": "dev_risk_matched282_title_qwen3_0.6b",
        "risk_matched282_body": "dev_risk_matched282_body_qwen3_0.6b",
        "risk_matched282_title_body": "dev_risk_matched282_title_body_qwen3_0.6b",
    },
    "bge_m3": {
        "orig": "dev_forecasts_orig_bge_m3",
        "p4_anon": "dev_forecasts_p4_anon_bge_m3",
        "p5_denum": "dev_forecasts_p5_denum_bge_m3",
        "risk_titles_all": "dev_risk_titles_all_bge_m3",
        "risk_matched282_title": "dev_risk_matched282_title_bge_m3",
        "risk_matched282_body": "dev_risk_matched282_body_bge_m3",
        "risk_matched282_title_body": "dev_risk_matched282_title_body_bge_m3",
    },
}

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "qwen3_emb_0.6b": "M6_Qwen3_Embedding_0.6B",
    "bge_m3": "M6_BGE_M3",
    "qwen3_4b": "M7_Qwen3_4B_Extraction",
}

# Deterministic ordinal encodings for TS-T08-E1 15-variable ontology (ZERO label peeking!)
_ONTOLOGY_ORDINAL: Dict[str, Dict[str, float]] = {
    "demand_outlook": {"improving": 1.0, "stable": 0.2, "mixed": 0.0, "deteriorating": -1.0, "unknown": 0.0},
    "sales_volume": {"up": 1.0, "stable": 0.2, "mixed": 0.0, "down": -1.0, "unknown": 0.0},
    "pricing_power": {"up": 1.0, "stable": 0.2, "mixed": 0.0, "down": -1.0, "unknown": 0.0},
    "margin_pressure": {"easing": 1.0, "stable": 0.0, "mixed": 0.0, "intensifying": -1.0, "unknown": 0.0},
    "capacity_utilization": {"high_or_expanding": 1.0, "stable": 0.2, "low_or_idle": -1.0, "unknown": 0.0},
    "order_growth": {"strong": 1.0, "stable": 0.2, "weak": -1.0, "unknown": 0.0},
    "cost_pressure": {"easing": 1.0, "stable": 0.0, "rising": -1.0, "unknown": 0.0},
    "business_expansion": {"expanding": 1.0, "stable": 0.2, "contracting": -1.0, "unknown": 0.0},
    "recurring_earnings": {"sustainable_core": 1.0, "cyclical": 0.2, "mixed": -0.2, "one_off_driven": -1.0, "unknown": 0.0},
    "non_recurring_gains": {"positive_material": -1.0, "immaterial": 0.2, "negative_material": -0.5, "unknown": 0.0},
    "cashflow_risk": {"none": 0.5, "low": 0.2, "medium": -0.5, "high": -1.0, "unknown": 0.0},
    "credit_risk": {"none": 0.5, "low": 0.2, "medium": -0.5, "high": -1.0, "unknown": 0.0},
    "earnings_uncertainty": {"low": 0.5, "medium": -0.3, "high": -1.0, "unknown": 0.0},
    "management_confidence": {"high": 1.0, "moderate": 0.3, "cautious": -0.5, "low": -1.0, "unknown": 0.0},
    "disclosure_specificity": {"high_quantified": 1.0, "medium_qualitative": 0.3, "low_generic": -0.5, "unknown": 0.0},
}

LLM_FEATURE_COLUMNS: List[str] = [
    "llm_op_dir_score",
    "llm_is_sustainable",
    "llm_is_cyclical",
    "llm_is_oneoff",
    "llm_is_mixed",
    "llm_basis_fact",
    "llm_basis_claim",
    "llm_insufficient_flag",
    "llm_citation_rate",
] + [f"llm_sf_{k}" for k in _ONTOLOGY_ORDINAL.keys()]


def resolve_imported_root(imported_root: Optional[Path] = None) -> Path:
    return Path(imported_root) if imported_root is not None else t08_colab_imported_dir()


def load_colab_embedding_matrix(
    model_key: str,
    variant: str,
    doc_ids: Sequence[str],
    imported_root: Optional[Path] = None,
    require_dev_only: bool = True,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Load and align a Colab embedding job strictly to `doc_ids`.

    Returns `(aligned_float64_matrix, meta)` when present and verified; otherwise returns
    `(None, {"status": "PENDING", ...})` — NEVER falls back to local `bge-small-zh-v1.5`!
    """
    if model_key not in COLAB_EMBEDDING_JOB_MAP or variant not in COLAB_EMBEDDING_JOB_MAP[model_key]:
        raise KeyError(f"Unknown Colab embedding spec: model_key={model_key}, variant={variant}")

    root = resolve_imported_root(imported_root)
    job_id = COLAB_EMBEDDING_JOB_MAP[model_key][variant]
    job_dir = root / "embeddings" / job_id
    manifest_p = job_dir / "manifest.json"
    if not job_dir.exists() or not manifest_p.exists():
        return None, {
            "status": "PENDING",
            "model_key": model_key,
            "display_name": MODEL_DISPLAY_NAMES.get(model_key, model_key),
            "variant": variant,
            "job_id": job_id,
            "expected_dir": str(job_dir),
        }

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    parts = manifest.get("partitions", [])
    if require_dev_only:
        bad_parts = [p for p in parts if p not in set(DEV_ALLOWED_PARTITIONS)]
        if not parts or bad_parts:
            raise ValueError(f"Non-DEV partition detected in {job_dir}: partitions={parts}")

    # Load pre-aggregated cache if present, else aggregate directly from verified shards
    cache_npy = job_dir / "doc_embeddings.npy"
    cache_idx = job_dir / "doc_index.parquet"
    if cache_npy.exists() and cache_idx.exists():
        raw_mat = np.load(cache_npy).astype(np.float64)
        idx_df = pd.read_parquet(cache_idx)
    else:
        raw_mat, idx_df, agg_stats = aggregate_sharded_embeddings(job_dir, save_cache=False)
        raw_mat = raw_mat.astype(np.float64)
        manifest.update(agg_stats)

    if len(raw_mat) != len(idx_df):
        raise RuntimeError(f"Row mismatch in {job_dir}: vectors={len(raw_mat)} vs index={len(idx_df)}")

    # Build dual lookup: exact document_id AND base_document_id (for p4_anon:/p5_denum: prefixed corpora)
    exact_map: Dict[str, int] = {}
    base_map: Dict[str, int] = {}
    for row in idx_df.itertuples(index=False):
        ridx = int(row.row_idx)
        did = str(row.document_id)
        exact_map[did] = ridx
        bdid = str(getattr(row, "base_document_id", did))
        if bdid not in base_map:
            base_map[bdid] = ridx

    dim = int(raw_mat.shape[1]) if raw_mat.ndim == 2 else 0
    aligned = np.zeros((len(doc_ids), dim), dtype=np.float64)
    matched_mask = np.zeros(len(doc_ids), dtype=bool)
    for i, target_id in enumerate(doc_ids):
        tid = str(target_id)
        pos = exact_map.get(tid)
        if pos is None:
            pos = base_map.get(tid)
        if pos is not None:
            aligned[i] = raw_mat[pos]
            matched_mask[i] = True

    n_matched = int(matched_mask.sum())
    cov = n_matched / max(len(doc_ids), 1)
    meta: Dict[str, Any] = {
        "status": "LOADED" if n_matched > 0 else "EMPTY_MATCH",
        "model_key": model_key,
        "display_name": MODEL_DISPLAY_NAMES.get(model_key, model_key),
        "variant": variant,
        "job_id": job_id,
        "model_id": manifest.get("model_id", "unknown"),
        "revision_resolved": manifest.get("revision_resolved", "unknown"),
        "pooling": manifest.get("pooling", "unknown"),
        "padding_side": manifest.get("padding_side", "unknown"),
        "normalization": manifest.get("normalization", "l2"),
        "aggregation_method": manifest.get("aggregation_method", "chunk_tok_weighted_mean_l2"),
        "embedding_dimension": dim,
        "n_requested": int(len(doc_ids)),
        "n_matched": n_matched,
        "coverage_rate": round(cov, 6),
        "partitions": parts,
        "input_tokens_mean": manifest.get("input_tokens_mean"),
        "input_tokens_p95": manifest.get("input_tokens_p95"),
        "input_tokens_max": manifest.get("input_tokens_max"),
        "multi_chunk_rate": manifest.get("multi_chunk_rate"),
        "truncation_or_cap_rate": manifest.get("truncation_or_cap_rate"),
        "matched_mask": matched_mask,
    }
    return aligned, meta


def _encode_single_llm_record(rec: Dict[str, Any]) -> np.ndarray:
    """Convert one validated Qwen3-4B JSONL record into a deterministic 24-dim numeric vector."""
    vec = np.zeros(len(LLM_FEATURE_COLUMNS), dtype=np.float64)
    if not rec or not rec.get("json_valid"):
        vec[7] = 1.0  # insufficient_flag
        return vec
    p = rec.get("parsed") or {}
    op_map = {"positive": 1.0, "neutral": 0.0, "mixed": 0.0, "negative": -1.0, "insufficient_information": 0.0}
    vec[0] = op_map.get(str(p.get("operating_direction", "")), 0.0)
    rs = str(p.get("recurring_status", ""))
    vec[1] = 1.0 if rs == "sustainable_operating" else 0.0
    vec[2] = 1.0 if rs == "cyclical_operating" else 0.0
    vec[3] = 1.0 if rs == "one_off_nonrecurring" else 0.0
    vec[4] = 1.0 if rs == "mixed" else 0.0
    basis = str(p.get("statement_basis", ""))
    vec[5] = 1.0 if basis == "FACT" else 0.0
    vec[6] = 1.0 if basis == "MANAGEMENT_CLAIM" else 0.0
    vec[7] = 1.0 if bool(p.get("insufficient_information", False)) else 0.0
    vec[8] = float(rec.get("citation_exists_rate", 0.0))

    sf = p.get("semantic_factors") if isinstance(p.get("semantic_factors"), dict) else {}
    for j, (k, mapping) in enumerate(_ONTOLOGY_ORDINAL.items()):
        vec[9 + j] = mapping.get(str(sf.get(k, "unknown")), 0.0)
    return vec


def load_colab_llm_features(
    doc_ids: Sequence[str],
    imported_root: Optional[Path] = None,
    filename: str = "t08_dev_2013_2021_extracted.jsonl",
    min_coverage_for_full: float = 0.80,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    """Load M7_Qwen3_4B_Extraction features aligned to `doc_ids`.

    Strictly refuses to treat 200-doc audit extractions as full-DEV M7 operating/portfolio evaluation:
    returns `(None, None, {"status": "PENDING_ROUND2_APPROVAL", ...})` when full DEV file is absent
    or coverage < `min_coverage_for_full`!
    """
    root = resolve_imported_root(imported_root)
    fpath = root / "llm_extractions" / filename
    if not fpath.exists():
        audit_exists = (root / "llm_extractions" / "t08_audit_original.jsonl").exists()
        return None, None, {
            "status": "PENDING_ROUND2_APPROVAL" if audit_exists else "PENDING",
            "display_name": MODEL_DISPLAY_NAMES["qwen3_4b"],
            "expected_file": str(fpath),
            "audit_200_present": audit_exists,
            "note": (
                "Round-1 only executed the 400-doc audit (200 unique DEV originals); "
                "full DEV M7 operating/portfolio tests require Round-2 approval."
                if audit_exists
                else "No Colab Qwen3-4B extraction file imported yet."
            ),
        }

    records: Dict[str, Dict[str, Any]] = {}
    model_ids, revisions = set(), set()
    for ln in fpath.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        key = str(r.get("base_document_id") or r.get("document_id"))
        records[key] = r
        if r.get("model_id"):
            model_ids.add(str(r["model_id"]))
        if r.get("revision"):
            revisions.add(str(r["revision"]))

    mat = np.zeros((len(doc_ids), len(LLM_FEATURE_COLUMNS)), dtype=np.float64)
    matched = np.zeros(len(doc_ids), dtype=bool)
    for i, did in enumerate(doc_ids):
        rec = records.get(str(did))
        if rec is not None:
            mat[i] = _encode_single_llm_record(rec)
            matched[i] = True

    n_matched = int(matched.sum())
    cov = n_matched / max(len(doc_ids), 1)
    if cov < float(min_coverage_for_full):
        return None, None, {
            "status": "INSUFFICIENT_COVERAGE_AUDIT_ONLY",
            "display_name": MODEL_DISPLAY_NAMES["qwen3_4b"],
            "file": str(fpath),
            "n_requested": len(doc_ids),
            "n_matched": n_matched,
            "coverage_rate": round(cov, 4),
            "min_required_coverage": min_coverage_for_full,
        }

    return mat, matched, {
        "status": "LOADED",
        "display_name": MODEL_DISPLAY_NAMES["qwen3_4b"],
        "file": str(fpath),
        "model_ids": sorted(model_ids),
        "revisions": sorted(revisions),
        "n_requested": len(doc_ids),
        "n_matched": n_matched,
        "coverage_rate": round(cov, 6),
        "feature_columns": list(LLM_FEATURE_COLUMNS),
    }


def load_colab_llm_audit_outputs(
    imported_root: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Dict[str, Dict[str, Any]]]], Dict[str, Any]]:
    """Load all 6 Stage-3 audit JSONL outputs (`original`, `repeat50`, `anonymized`, `denumeric`, `counterfactual`, `identity_swap`)."""
    root = resolve_imported_root(imported_root)
    llm_dir = root / "llm_extractions"
    roles = ("original", "repeat50", "anonymized", "denumeric", "counterfactual", "identity_swap")
    files = {r: llm_dir / f"t08_audit_{r}.jsonl" for r in roles}
    missing = [r for r, p in files.items() if not p.exists()]
    if missing:
        return None, {"status": "PENDING", "missing_roles": missing, "expected_dir": str(llm_dir)}

    loaded: Dict[str, Dict[str, Dict[str, Any]]] = {}
    counts: Dict[str, int] = {}
    for r, p in files.items():
        m: Dict[str, Dict[str, Any]] = {}
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                m[str(obj["document_id"])] = obj
        loaded[r] = m
        counts[r] = len(m)
    return loaded, {"status": "LOADED", "counts": counts, "dir": str(llm_dir)}


def load_colab_risk_llm_outputs(
    imported_root: Optional[Path] = None,
    filename: str = "t08_risk_pdf_explore_120.jsonl",
) -> Tuple[Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """Load Stage-4 120-doc risk announcement PDF LLM extractions."""
    root = resolve_imported_root(imported_root)
    fpath = root / "llm_extractions" / filename
    if not fpath.exists():
        return None, {"status": "PENDING", "expected_file": str(fpath)}
    rows = [json.loads(ln) for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows, {"status": "LOADED", "n_records": len(rows), "file": str(fpath)}
