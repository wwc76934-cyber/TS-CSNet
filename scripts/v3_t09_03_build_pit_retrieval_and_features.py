"""TS-T09-D: Strict PIT Historical Risk Event Retrieval (R0-R5), 8-State Lifecycle & M0 Structured Risk Features.

Uses ALL 22,305 Cninfo risk notices from 2010-01-01 to 2021-12-31 (2010-2012 warmup + 2013-2021 DEV)
as the historical retrieval pool so even 2013 events have a full 2-3 year PIT lookback!
Automatically uses dense Colab embeddings (R4/R5) when imported (`data/text_t09/colab_imported/embeddings/` or
T08 `risk_titles_all`), and can be re-run cleanly after Colab Round A finishes to upgrade R4/R5 with
full expanded PDF body embeddings!

Outputs:
  - `data/text_t09/corpus/dev_risk_enriched_master.parquet` (4,256 DEV events + R1-R5 + 8-state lifecycle + 10 change factors + 20 M0 PIT structured factors + PIT balance sheet denominators)
  - `data/text_t09/corpus/dev_risk_pit_retrieval_contexts.jsonl` (R1/R2/R3/R4/R5 contexts per document for Colab LLM & ablation)
  - `outputs/v3_research/t09/retrieval/d_retrieval_and_lifecycle_summary.json`
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.event_risk.risk_analyzer import classify_risk_announcement
from tscs_alpha.v3.paths import (
    panel_13y_path,
    t07_data_dir,
    t08_colab_imported_dir,
    t08_fundamentals_dir,
    t09_colab_imported_dir,
    t09_data_dir,
    t09_out_dir,
)
from tscs_alpha.v3.risk_features import (
    M0_STRUCTURED_RISK_COLS,
    attach_pit_structured_features_and_balance_sheet,
)
from tscs_alpha.v3.risk_retrieval import retrieve_pit_history_for_event
from tscs_alpha.v3.semantic_models.colab_loader import load_colab_embedding_matrix

DEV_END = "2021-12-31"


def _load_full_warmup_history_pool(norm_dir: Path, parsed_text_map: Dict[str, str], dev_amt_map: Dict[str, float]) -> Dict[str, List[Dict[str, Any]]]:
    """Load ALL 2010-2021 Cninfo risk notices across fxts/tbclts/cqdq/bcgz grouped by security_id."""
    frames = []
    for cat in ("fxts", "tbclts", "cqdq", "bcgz"):
        p = norm_dir / f"cninfo_{cat}_2010_2025.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        df = df[df["pub_date"].astype(str) <= DEV_END].copy()
        df["source_category"] = cat
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    all_df = all_df.sort_values(["published_at", "document_id"]).drop_duplicates(subset=["document_id"], keep="first").reset_index(drop=True)

    cls_df = pd.DataFrame([classify_risk_announcement(t, c) for t, c in zip(all_df["title"], all_df["source_category"])])
    for col in cls_df.columns:
        all_df[col] = cls_df[col].values
    all_df = all_df[all_df["primary_category"] != "OTHER_NON_MATERIAL"].copy().reset_index(drop=True)

    by_firm: Dict[str, List[Dict[str, Any]]] = {}
    for r in all_df.itertuples(index=False):
        did = str(r.document_id)
        rec = {
            "document_id": did,
            "security_id": str(r.security_id),
            "published_at": str(r.published_at),
            "pub_date": str(r.pub_date),
            "title": str(r.title),
            "primary_category": str(r.primary_category),
            "is_material_risk": bool(r.is_material_risk),
            "is_routine_trading": bool(r.is_routine_trading),
            "title_base_weight": float(r.title_base_weight),
            "clean_text": parsed_text_map.get(did, ""),
            "t09_max_amount_rmb": dev_amt_map.get(did, np.nan),
        }
        by_firm.setdefault(str(r.security_id), []).append(rec)
    return by_firm


def _load_available_risk_embeddings(doc_ids: List[str]) -> Tuple[Dict[str, np.ndarray], str]:
    """Load best available dense embeddings strictly from T09 imported (body+title) or T08 imported (all titles)."""
    # Prefer T09 full-corpus BGE-M3 title+body -> T09 Qwen3 -> T08 all 4,256 risk titles BGE-M3
    t09_imp = t09_colab_imported_dir()
    t08_imp = t08_colab_imported_dir()

    emb_map: Dict[str, np.ndarray] = {}
    src_used = "NONE"

    # First load T08 all-4256 titles (BGE-M3) as universal dense backbone covering all 4,256 DEV events
    mat_t, meta_t = load_colab_embedding_matrix("bge_m3", "risk_titles_all", doc_ids, imported_root=t08_imp)
    if mat_t is not None:
        m_mask = meta_t.get("matched_mask", np.ones(len(doc_ids), dtype=bool))
        for i, did in enumerate(doc_ids):
            if m_mask[i] and np.all(np.isfinite(mat_t[i])):
                emb_map[did] = mat_t[i].astype(np.float64)
        src_used = "T08_BGE_M3_ALL_4256_TITLES"

    # Override with T09 Round-A expanded PDF title+body BGE-M3 embeddings wherever available!
    t09_job = t09_imp / "embeddings" / "bge_m3" / "t09_risk_pdf_title_body"
    npy_p = t09_job / "embeddings.npy"
    ids_p = t09_job / "doc_ids.json"
    if npy_p.exists() and ids_p.exists():
        mat_b = np.load(npy_p)
        ids_b = json.loads(ids_p.read_text(encoding="utf-8"))
        id_to_row = {str(d): i for i, d in enumerate(ids_b)}
        n_over = 0
        for did in doc_ids:
            ri = id_to_row.get(did)
            if ri is not None and np.all(np.isfinite(mat_b[ri])):
                emb_map[did] = mat_b[ri].astype(np.float64)
                n_over += 1
        if n_over > 0:
            src_used = f"T09_BGE_M3_TITLE_BODY_PLUS_T08_TITLES (n_body={n_over})"

    return emb_map, src_used


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookback-days", type=int, default=730)
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()

    t0 = time.time()
    corp_dir = t09_data_dir("corpus")
    out_dir = t09_out_dir("retrieval")
    master_p = corp_dir / "dev_risk_corpus_master.parquet"
    parsed_p = corp_dir / "dev_risk_pdfs_parsed.jsonl"

    print("[TS-T09-D 1/4] Loading T09 master corpus & parsed clean texts...", flush=True)
    master = pd.read_parquet(master_p)
    parsed_text_map: Dict[str, str] = {}
    if parsed_p.exists():
        with parsed_p.open("r", encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                obj = json.loads(line)
                parsed_text_map[str(obj["document_id"])] = str(obj.get("clean_text", ""))

    dev_amt_map = {
        str(r.document_id): float(r.t09_max_amount_rmb)
        for r in master.itertuples(index=False)
        if pd.notna(r.t09_max_amount_rmb)
    }

    print("[TS-T09-D 2/4] Loading 2010-2021 warmup+DEV firm risk history pool & dense embeddings...", flush=True)
    by_firm = _load_full_warmup_history_pool(t07_data_dir("normalized"), parsed_text_map, dev_amt_map)
    all_dids = master["document_id"].astype(str).tolist()
    emb_map, emb_src = _load_available_risk_embeddings(all_dids)
    print(f"  History pool firms={len(by_firm)} | dense embeddings matched={len(emb_map)}/{len(all_dids)} ({emb_src})", flush=True)

    print("[TS-T09-D 3/4] Running strict PIT retrieval (R0-R5), 8-state lifecycle & 10 change factors...", flush=True)
    ctx_path = corp_dir / "dev_risk_pit_retrieval_contexts.jsonl"
    ret_rows = []
    with ctx_path.open("w", encoding="utf-8") as fctx:
        for r in master.itertuples(index=False):
            did = str(r.document_id)
            sid_str = str(r.security_id)
            cur_dict = {
                "document_id": did,
                "security_id": sid_str,
                "published_at": str(r.published_at),
                "pub_date": str(r.pub_date),
                "title": str(r.title),
                "clean_text": parsed_text_map.get(did, ""),
                "primary_category": str(r.primary_category),
                "is_material_risk": bool(r.is_material_risk),
                "is_routine_trading": bool(r.is_routine_trading),
                "title_base_weight": float(r.title_base_weight),
                "t09_max_amount_rmb": r.t09_max_amount_rmb,
            }
            firm_hist = by_firm.get(sid_str, [])
            res = retrieve_pit_history_for_event(
                cur_row=cur_dict,
                firm_history_rows=firm_hist,
                cur_embedding=emb_map.get(did),
                hist_embeddings=emb_map if emb_map else None,
                lookback_days=int(args.lookback_days),
                top_k=int(args.top_k),
            )
            fctx.write(json.dumps({
                "document_id": did,
                "security_id": sid_str,
                "pub_date": str(r.pub_date),
                "lifecycle_stage_rule": res["lifecycle_stage_rule"],
                "risk_direction_rule": res["risk_direction_rule"],
                "r1_summary_text": res["r1_summary_text"],
                "r5_context_text": res["r5_context_text"],
                "r2_recent_titles": res["r2_recent_titles"],
                "r3_bm25_top": res["r3_bm25_top"],
                "r4_emb_top": res["r4_emb_top"],
                "r5_hybrid_top": res["r5_hybrid_top"],
            }, ensure_ascii=False) + "\n")

            # Scalar columns for master parquet
            scalar = {
                k: v for k, v in res.items()
                if not isinstance(v, list) and k not in ("r1_summary_text", "r5_context_text")
            }
            scalar["r3_top1_score"] = res["r3_bm25_top"][0]["score"] if res["r3_bm25_top"] else 0.0
            scalar["r4_top1_cos"] = res["r4_emb_top"][0]["emb_cosine"] if (res["r4_emb_top"] and res["r4_emb_top"][0].get("emb_cosine") is not None) else np.nan
            scalar["r5_top1_score"] = res["r5_hybrid_top"][0]["score"] if res["r5_hybrid_top"] else 0.0
            scalar["has_r5_retrieved_history"] = len(res["r5_hybrid_top"]) > 0
            ret_rows.append(scalar)

    ret_df = pd.DataFrame(ret_rows)
    enriched = master.merge(ret_df, on="document_id", how="left")

    print("[TS-T09-D 4/4] Attaching M0 strong PIT structured market & fundamental risk features...", flush=True)
    panel = load_v2_panel(panel_13y_path())
    pit_fund_p = t08_fundamentals_dir("research") / "pit_quarterly_operators_2009_2026.parquet"
    enriched = attach_pit_structured_features_and_balance_sheet(enriched, panel, pit_fund_p, dev_end=DEV_END)

    out_master = corp_dir / "dev_risk_enriched_master.parquet"
    enriched.to_parquet(out_master, index=False)

    # Summary diagnostics
    lc_dist = enriched["lifecycle_stage_rule"].value_counts().to_dict()
    lc_mat_dist = enriched.loc[enriched["is_material_risk"], "lifecycle_stage_rule"].value_counts().to_dict()
    dir_dist = enriched["risk_direction_rule"].value_counts().to_dict()

    # Check M0 coverage rate
    m0_cov = {c: round(100.0 * float(enriched[c].notna().mean()), 2) for c in M0_STRUCTURED_RISK_COLS if c in enriched.columns}
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY (2010-2012 warmup for causal retrieval)",
        "n_dev_events": int(len(enriched)),
        "embedding_source_for_r4_r5": emb_src,
        "dense_embedding_coverage_pct": round(100.0 * len(emb_map) / max(len(all_dids), 1), 2),
        "events_with_prior_365d_history_pct": round(100.0 * float((enriched["prior_all_365d"] > 0).mean()), 2),
        "material_events_with_prior_mat_365d_pct": round(100.0 * float((enriched.loc[enriched["is_material_risk"], "prior_mat_365d"] > 0).mean()), 2),
        "case_id_match_events": int(enriched["has_case_id_match"].sum()),
        "lifecycle_stage_distribution_all": {str(k): int(v) for k, v in lc_dist.items()},
        "lifecycle_stage_distribution_material": {str(k): int(v) for k, v in lc_mat_dist.items()},
        "risk_direction_distribution": {str(k): int(v) for k, v in dir_dist.items()},
        "m0_structured_feature_coverage_pct": m0_cov,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "d_retrieval_and_lifecycle_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== TS-T09-D Retrieval, 8-State Lifecycle & M0 Coverage Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
