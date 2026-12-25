"""TS-T08 Round-1 (Parts I, II, III): Rebuild Strictly DEV-Only Colab Data Pack,
Verified 282-Doc Risk PDF Full-Body Assets, Repaired 400-Doc Audit Set & Audited Notebooks.

Fixes EVERY pre-GPU audit item:
  Part I (Strict DEV-Only Pack):
    * Writes strictly isolated `data/text_t08/colab_upload_dev/` with ZERO 2022-2025 TEXT_CONFIRM
      and ZERO 2026 records!
    * Explicit `split_partition="DEV_2013_2021"` & `lineage_tier` on every record.
    * Preserves `document_id`, `published_at`, `source`, `content_hash`, and `lineage_tier`.
    * Uploads ZERO return labels, ZERO future operating labels, ZERO trade outcomes, ZERO credentials!
    * Generates independent `dev_pack_manifest.json` and `SHA256SUMS.txt`.
  Part II (Verified Risk Announcement Full-Body Assets):
    * Re-parses all 300 downloaded risk PDFs on disk (`data/text_t08/raw/risk_pdfs/`), verifying
      exact 1-to-1 `document_id` mapping for all 282 `pdf_parse_ok` risk PDFs!
    * Builds 3 matched same-event corpora on the EXACT SAME 282 risk events:
        - `dev_risk_matched282_title_only.jsonl`
        - `dev_risk_matched282_body_only.jsonl`
        - `dev_risk_matched282_title_body.jsonl`
      plus all 4,256 DEV CSI 500 risk titles (`dev_risk_titles_all_4256.jsonl`)!
    * Builds Stage-4 stratified 120-doc DEV risk PDF LLM exploration corpus
      (`dev_risk_llm_explore_120.jsonl`) sampled STRICTLY on PIT category/novelty/boilerplate
      (NEVER future returns or ex-post severity!).
    * Reports coverage rate, parse failure rate, duplicate rate, char/token lengths & chunk plan.
  Part III (Repaired 400-Doc Audit Set):
    * Includes ALL 100 docs from `e3_stratified_review_sample_100.csv` inside the 200 originals!
    * Guarantees 50/50 (100.0%) genuine text modification on ALL 4 perturbation groups:
        - `anonymized` (50/50): masks real `SECURITY_NAME_ABBR` / corporate entities / codes / years
        - `denumeric` (50/50): strips real numbers / percentages / amounts
        - `identity_swap` (50/50): swaps real company/subsidiary entity mentions (NO empty swaps!)
        - `counterfactual` (50/50): 100% genuine IN-PLACE driver clause replacement (30 sustainable->oneoff
          + 20 oneoff->sustainable; ZERO blind suffix templates!)
    * Explicitly tags `transform_type` (`semantic_preserving` vs `semantic_altering`) and `was_modified`.
  Notebooks 01, 02, 03:
    * Explicit DEV partition assertions in ALL 3 notebooks;
    * Adds missing `BAAI/bge-m3` anonymized, denumeric, risk title & risk PDF body jobs in NB02;
    * Uses repaired `evaluate_t08_audit_suite` + adds Stage-4 120-doc Risk PDF cell in NB03!
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v3.embeddings.runner import DEV_ALLOWED_PARTITIONS, assert_allowed_partitions
from tscs_alpha.v3.event_extraction.schema import (
    anonymize_disclosure_text,
    make_counterfactual_text_v2,
    strip_numbers_from_text,
    swap_company_identity,
)
from tscs_alpha.v3.paths import (
    t07_data_dir,
    t08_colab_upload_dev_dir,
    t08_data_dir,
    t08_fundamentals_dir,
    t08_out_dir,
)
from tscs_alpha.v3.text_data.cninfo_v2 import parse_pdf_with_quality


def _sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _approx_zh_tokens(text: str) -> int:
    """Fast conservative Chinese/mixed token estimator (~1.35 chars per token)."""
    s = str(text or "")
    if not s:
        return 0
    return max(1, int(round(len(s) / 1.35)))


def _write_jsonl_strict_dev(path: Path, rows: List[dict]) -> Dict[str, Any]:
    """Validate strictly DEV partition + zero forbidden label fields before writing JSONL."""
    assert_allowed_partitions(rows, allowed_partitions=DEV_ALLOWED_PARTITIONS)
    forbidden_keys = {
        "ex_5d", "ex_10d", "ex_20d", "ex_60d", "avoidable_ex_20d", "post_ex_20d",
        "car_20", "raw_20", "f0_actual_cum_np_yoy", "f1_deduct_np_yoy_scaled",
        "f2_deduct_np_yoy_scaled", "f3_persist_binary", "f4_downside_risk_binary",
        "future_roe_chg_6m", "severity_pdf_enriched", "lockup_loss_ex",
    }
    for r in rows:
        leak = forbidden_keys.intersection(r.keys())
        if leak:
            raise ValueError(f"FORBIDDEN LABEL LEAK in {path.name}: {sorted(leak)}")
        pub = str(r.get("published_at", ""))[:10]
        if pub and (pub < "2010-01-01" or pub > "2021-12-31"):
            raise ValueError(f"Non-DEV date {pub} in {path.name} doc={r.get('document_id')}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    raw = path.read_bytes()
    toks = np.array([_approx_zh_tokens(r.get("text", "")) for r in rows], dtype=np.float64) if rows else np.array([0.0])
    return {
        "file": path.name,
        "n_docs": len(rows),
        "partitions": sorted({str(r["split_partition"]) for r in rows}),
        "lineage_tiers": sorted({str(r.get("lineage_tier", "")) for r in rows}),
        "approx_tokens_mean": round(float(np.mean(toks)), 1),
        "approx_tokens_p95": round(float(np.quantile(toks, 0.95)), 1),
        "approx_tokens_max": int(np.max(toks)),
        "bytes": len(raw),
        "size_mb": round(len(raw) / 1e6, 3),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def build_standalone_code_zip(dest_zip: Path) -> Dict[str, Any]:
    """Bundle self-contained V3 Python library for zero-GitHub Colab execution."""
    files_to_pack = [
        "tscs_alpha/__init__.py",
        "tscs_alpha/v3/__init__.py",
        "tscs_alpha/v3/paths.py",
        "tscs_alpha/v3/embeddings/__init__.py",
        "tscs_alpha/v3/embeddings/runner.py",
        "tscs_alpha/v3/event_extraction/__init__.py",
        "tscs_alpha/v3/event_extraction/schema.py",
        "tscs_alpha/v3/semantic_models/__init__.py",
        "tscs_alpha/v3/semantic_models/colab_loader.py",
        "colab/requirements-v3-colab.txt",
    ]
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    packed = []
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in files_to_pack:
            p = PROJECT_ROOT / rel
            if p.exists():
                zf.write(p, arcname=rel)
                packed.append(rel)
    raw = dest_zip.read_bytes()
    return {
        "file": dest_zip.name,
        "n_files": len(packed),
        "files": packed,
        "bytes": len(raw),
        "size_mb": round(len(raw) / 1e6, 4),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _build_dev_forecast_corpora(
    dev_df: pd.DataFrame,
    sec_name_map: Dict[str, str],
) -> Tuple[List[dict], List[dict], List[dict], Dict[str, Any]]:
    """Build strictly DEV (2013-2021) CSI 500 forecast original, P4 anon, and P5 denum corpora."""
    orig_rows, anon_rows, denum_rows = [], [], []
    n_anon_mod, n_denum_mod = 0, 0
    tier_counts: Dict[str, int] = {}

    for r in dev_df.sort_values(["published_at", "document_id"]).itertuples(index=False):
        did = str(r.document_id)
        code6 = str(r.stock_code).zfill(6)
        sec_nm = sec_name_map.get(did, "")
        pub_at = str(r.published_at)
        pub_yr = int(r.pub_year)
        txt = str(r.reason_text or "").strip()
        if not txt:
            txt = "无披露业绩变动原因"

        # Explicit data lineage tiering (Part I #3)
        has_f1 = pd.notna(getattr(r, "f1_deduct_np_yoy_scaled", np.nan))
        if pub_yr >= 2016 and has_f1:
            tier = "formal_operating_wf_2016_2021"
        elif pub_yr >= 2016:
            tier = "valid_csi500_dev_2016_2021_no_f1"
        else:
            tier = "dev_train_warmup_2013_2015"
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

        orig_rows.append({
            "document_id": did,
            "base_document_id": did,
            "security_id": str(r.security_id),
            "stock_code": code6,
            "published_at": pub_at,
            "report_period": str(r.report_period),
            "predict_type": str(r.predict_type),
            "source": "eastmoney_004",
            "split_partition": "DEV_2013_2021",
            "lineage_tier": tier,
            "text": txt,
            "content_hash": _sha256_text(txt),
        })

        a_txt = anonymize_disclosure_text(txt, stock_code=code6, sec_name=sec_nm, mask_entities=True)
        a_mod = (a_txt != txt)
        n_anon_mod += int(a_mod)
        anon_rows.append({
            "document_id": f"p4_anon:{did}",
            "base_document_id": did,
            "security_id": str(r.security_id),
            "stock_code": code6,
            "published_at": pub_at,
            "source": "eastmoney_004_p4_anonymized",
            "split_partition": "DEV_2013_2021",
            "lineage_tier": tier,
            "transform_type": "semantic_preserving",
            "was_modified": a_mod,
            "text": a_txt,
            "content_hash": _sha256_text(a_txt),
        })

        d_txt = strip_numbers_from_text(txt)
        d_mod = (d_txt != txt)
        n_denum_mod += int(d_mod)
        denum_rows.append({
            "document_id": f"p5_denum:{did}",
            "base_document_id": did,
            "security_id": str(r.security_id),
            "stock_code": code6,
            "published_at": pub_at,
            "source": "eastmoney_004_p5_denumeric",
            "split_partition": "DEV_2013_2021",
            "lineage_tier": tier,
            "transform_type": "semantic_preserving",
            "was_modified": d_mod,
            "text": d_txt,
            "content_hash": _sha256_text(d_txt),
        })

    audit = {
        "n_dev_csi500_events": len(orig_rows),
        "lineage_tier_counts": tier_counts,
        "p4_anon_modified_count": n_anon_mod,
        "p4_anon_modified_rate": round(n_anon_mod / max(len(orig_rows), 1), 4),
        "p5_denum_modified_count": n_denum_mod,
        "p5_denum_modified_rate": round(n_denum_mod / max(len(orig_rows), 1), 4),
    }
    return orig_rows, anon_rows, denum_rows, audit


def _build_verified_risk_corpora() -> Tuple[List[dict], List[dict], List[dict], List[dict], List[dict], Dict[str, Any]]:
    """Part II: Rebuild verified DEV risk title & 282-doc matched full-body PDF assets + Stage-4 120-doc sample.

    Zero future returns, zero ex-post outcomes, zero ex-post severity passed into ANY corpus!
    """
    rk_path = t08_out_dir("risk_research") / "h1_dev_risk_events_full.parquet"
    rk = pd.read_parquet(rk_path).sort_values(["published_at", "document_id"]).reset_index(drop=True)

    # Verify strict DEV date range
    assert (rk["pub_date"].astype(str) >= "2013-01-01").all() and (rk["pub_date"].astype(str) <= "2021-12-31").all()

    pdf_dir_t08 = t08_data_dir("raw", "risk_pdfs")
    pdf_dir_t07 = t07_data_dir("raw", "cninfo_v2", "pdf")

    # 1. All 4,256 DEV CSI 500 risk titles (clean PIT metadata only!)
    all_title_rows: List[dict] = []
    for r in rk.itertuples(index=False):
        did = str(r.document_id)
        title_txt = f"【{r.source_category}】{str(r.title).strip()}"
        all_title_rows.append({
            "document_id": did,
            "base_document_id": did,
            "security_id": str(r.security_id),
            "stock_code": str(r.stock_code).zfill(6),
            "published_at": str(r.published_at),
            "source_category": str(r.source_category),
            "primary_category": str(r.primary_category),
            "novelty_status": str(r.novelty_status),
            "source": "cninfo_risk_title",
            "split_partition": "DEV_2013_2021",
            "lineage_tier": "dev_csi500_risk_title",
            "text": title_txt,
            "content_hash": _sha256_text(title_txt),
        })

    # 2. Verify and re-parse ALL 300 downloaded risk PDFs -> exact 282 `pdf_parse_ok` matched corpora!
    pdf_candidates = rk[rk["has_pdf"]].copy()
    matched_title_rows: List[dict] = []
    matched_body_rows: List[dict] = []
    matched_joint_rows: List[dict] = []
    parsed_meta_records: List[dict] = []

    n_on_disk = 0
    n_parse_ok = 0
    n_parse_fail = 0
    body_hashes: List[str] = []
    body_char_lens: List[int] = []
    body_tok_lens: List[int] = []

    for r in pdf_candidates.itertuples(index=False):
        did = str(r.document_id)
        code6 = str(r.stock_code).zfill(6)
        safe_did = did.split(":")[-1].replace("/", "_").replace("\\", "_")
        p8 = pdf_dir_t08 / code6 / f"{safe_did}.pdf"
        p7 = pdf_dir_t07 / code6 / f"{safe_did}.pdf"
        pdf_path = p8 if (p8.exists() and p8.stat().st_size > 100) else p7
        if not (pdf_path.exists() and pdf_path.stat().st_size > 100):
            n_parse_fail += 1
            continue
        n_on_disk += 1
        pq = parse_pdf_with_quality(pdf_path, expected_stock_code=code6)
        if not pq["parse_ok"] or len(str(pq["text"]).strip()) < 40:
            n_parse_fail += 1
            continue
        n_parse_ok += 1

        title_clean = str(r.title).strip()
        body_clean = str(pq["text"]).strip()
        joint_clean = f"【{r.source_category}】{title_clean}\n{body_clean}"
        b_hash = _sha256_text(body_clean)
        body_hashes.append(b_hash)
        body_char_lens.append(len(body_clean))
        body_tok_lens.append(_approx_zh_tokens(body_clean))

        common_meta = {
            "document_id": did,
            "base_document_id": did,
            "security_id": str(r.security_id),
            "stock_code": code6,
            "published_at": str(r.published_at),
            "source_category": str(r.source_category),
            "primary_category": str(r.primary_category),
            "novelty_status": str(r.novelty_status),
            "prior_material_count_180d": int(r.prior_material_count_180d),
            "source_url": str(r.source_url),
            "split_partition": "DEV_2013_2021",
            "lineage_tier": "dev_t08h_verified_risk_pdf_282",
            "pdf_pages": int(pq["pages"]),
            "pdf_chars": int(len(body_clean)),
            "pdf_approx_tokens": int(_approx_zh_tokens(body_clean)),
        }

        matched_title_rows.append({
            **common_meta,
            "source": "cninfo_risk_matched282_title",
            "text": f"【{r.source_category}】{title_clean}",
            "content_hash": _sha256_text(f"【{r.source_category}】{title_clean}"),
        })
        matched_body_rows.append({
            **common_meta,
            "source": "cninfo_risk_matched282_pdf_body",
            "text": body_clean,
            "content_hash": b_hash,
        })
        matched_joint_rows.append({
            **common_meta,
            "source": "cninfo_risk_matched282_title_body",
            "text": joint_clean,
            "content_hash": _sha256_text(joint_clean),
        })
        parsed_meta_records.append({
            **common_meta,
            "title": title_clean,
            "body_text": body_clean,
            "is_material_risk": bool(r.is_material_risk),
            "is_routine_trading": bool(r.is_routine_trading),
            "is_clean_boilerplate_rule": bool(r.is_clean_boilerplate),
            "content_hash": b_hash,
        })

    # Verify exact 1-to-1 document_id alignment across all 3 matched corpora!
    ids_t = [x["document_id"] for x in matched_title_rows]
    ids_b = [x["document_id"] for x in matched_body_rows]
    ids_j = [x["document_id"] for x in matched_joint_rows]
    assert ids_t == ids_b == ids_j and len(set(ids_b)) == len(ids_b)

    # 3. Stage-4 Exploratory LLM Risk Corpus: 120 stratified DEV risk PDFs
    # Sampled STRICTLY on PIT title/category/rule-boilerplate strata (NEVER future returns!)
    pdf_meta_df = pd.DataFrame(parsed_meta_records)
    rng = np.random.default_rng(20261226)
    selected_llm_rows: List[dict] = []
    used_llm_ids = set()

    def _take(mask: pd.Series, quota: int, stratum_label: str) -> None:
        pool = pdf_meta_df[mask & (~pdf_meta_df["document_id"].isin(used_llm_ids))]
        if len(pool) == 0:
            return
        k = min(quota, len(pool))
        idxs = sorted(rng.choice(len(pool), size=k, replace=False).tolist())
        for row in pool.iloc[idxs].to_dict(orient="records"):
            used_llm_ids.add(row["document_id"])
            selected_llm_rows.append({
                "document_id": row["document_id"],
                "base_document_id": row["document_id"],
                "security_id": row["security_id"],
                "stock_code": row["stock_code"],
                "published_at": row["published_at"],
                "source_category": row["source_category"],
                "primary_category": row["primary_category"],
                "novelty_status": row["novelty_status"],
                "prior_material_count_180d": int(row["prior_material_count_180d"]),
                "sample_stratum_pit": stratum_label,
                "source": "cninfo_risk_pdf_stage4_explore",
                "split_partition": "DEV_2013_2021",
                "lineage_tier": "dev_risk_llm_explore_120",
                "title": row["title"],
                "text": row["body_text"],
                "pdf_pages": int(row["pdf_pages"]),
                "pdf_chars": int(row["pdf_chars"]),
                "content_hash": row["content_hash"],
            })

    # Stratified across 4 PIT risk regimes (total = 120):
    # A) Material severe risks (50): investigation, delisting/ST, debt default, controller pledge
    _take(pdf_meta_df["primary_category"] == "REGULATORY_INVESTIGATION", 20, "01_material_severe_investigation")
    _take(pdf_meta_df["primary_category"] == "DELISTING_ST_WARNING", 18, "02_material_severe_delisting_st")
    _take(pdf_meta_df["primary_category"] == "DEBT_DEFAULT_GUARANTEE", 7, "03_material_severe_debt_default")
    _take(pdf_meta_df["primary_category"] == "CONTROLLER_PLEDGE_RISK", 5, "04_material_severe_controller_pledge")
    # B) General / medium risks (35): penalty/inquiry, clarification negative, litigation, impairment
    _take(pdf_meta_df["primary_category"] == "REGULATORY_PENALTY_INQUIRY", 15, "05_general_regulatory_penalty")
    _take(pdf_meta_df["primary_category"] == "CLARIFICATION_NEGATIVE", 18, "06_general_clarification_negative")
    _take(pdf_meta_df["primary_category"].isin(["MAJOR_LITIGATION_ARBITRATION", "IMPAIRMENT_LOSS_SHOCK"]), 2, "07_general_litigation_impairment")
    # C) Routine boilerplate abnormal trading (20)
    _take((pdf_meta_df["primary_category"] == "ROUTINE_ABNORMAL_TRADING") & pdf_meta_df["is_clean_boilerplate_rule"], 20, "08_routine_boilerplate_trading")
    # D) Hard / ambiguous negative cases (15): non-boilerplate abnormal trading + boilerplate-flagged material notices
    _take((pdf_meta_df["primary_category"] == "ROUTINE_ABNORMAL_TRADING") & (~pdf_meta_df["is_clean_boilerplate_rule"]), 10, "09_hard_ambiguous_abnormal_trading")
    _take(pdf_meta_df["is_material_risk"] & pdf_meta_df["is_clean_boilerplate_rule"], 5, "10_hard_ambiguous_material_boilerplate")
    # Top up cleanly to exact 120 if any stratum fell short by 1-2
    if len(selected_llm_rows) < 120:
        _take(pd.Series(True, index=pdf_meta_df.index), 120 - len(selected_llm_rows), "11_stratified_fill")

    tok_arr = np.array(body_tok_lens, dtype=np.float64) if body_tok_lens else np.array([0.0])
    chr_arr = np.array(body_char_lens, dtype=np.float64) if body_char_lens else np.array([0.0])
    n_unique_body = len(set(body_hashes))
    dup_rate = 1.0 - (n_unique_body / max(len(body_hashes), 1))

    risk_audit = {
        "total_dev_csi500_risk_events": len(rk),
        "downloaded_pdfs_attempted": len(pdf_candidates),
        "pdfs_verified_on_disk": n_on_disk,
        "pdf_parse_ok_count": n_parse_ok,
        "pdf_parse_fail_count": n_parse_fail,
        "pdf_parse_fail_rate": round(n_parse_fail / max(len(pdf_candidates), 1), 4),
        "body_coverage_of_all_4256": round(n_parse_ok / max(len(rk), 1), 4),
        "body_coverage_of_downloaded_300": round(n_parse_ok / max(len(pdf_candidates), 1), 4),
        "matched_1to1_document_id_verified": True,
        "exact_body_duplicate_count": len(body_hashes) - n_unique_body,
        "exact_body_duplicate_rate": round(dup_rate, 4),
        "body_chars_mean": round(float(np.mean(chr_arr)), 1),
        "body_chars_p50": round(float(np.quantile(chr_arr, 0.50)), 1),
        "body_chars_p95": round(float(np.quantile(chr_arr, 0.95)), 1),
        "body_chars_max": int(np.max(chr_arr)),
        "body_approx_tokens_mean": round(float(np.mean(tok_arr)), 1),
        "body_approx_tokens_p50": round(float(np.quantile(tok_arr, 0.50)), 1),
        "body_approx_tokens_p95": round(float(np.quantile(tok_arr, 0.95)), 1),
        "body_approx_tokens_max": int(np.max(tok_arr)),
        "pct_exceeding_1024_tokens_need_chunking": round(float(np.mean(tok_arr > 1024)), 4),
        "pct_exceeding_2048_tokens_would_truncate_naively": round(float(np.mean(tok_arr > 2048)), 4),
        "embedding_long_text_strategy": "tok_slide_v2_max1024_ov64_chunk_tok_weighted_mean_l2 (ZERO silent 2048-token truncation!)",
        "llm_long_text_strategy": "full_body if <=5500 chars else head(1800)+salient_risk_paragraphs+tail(1200) with explicit coverage ratio",
        "stage4_llm_explore_count": len(selected_llm_rows),
        "stage4_llm_strata_counts": pd.Series([x["sample_stratum_pit"] for x in selected_llm_rows]).value_counts().sort_index().to_dict(),
    }
    return all_title_rows, matched_title_rows, matched_body_rows, matched_joint_rows, selected_llm_rows, risk_audit


def _build_repaired_400_audit_set(
    dev_df: pd.DataFrame,
    sec_name_map: Dict[str, str],
) -> Tuple[List[dict], Dict[str, Any]]:
    """Part III: Build repaired 400-doc audit set with 100% (50/50) effective modification on ALL 4 perturbations!

    Structure:
      * 200 original DEV docs = ALL 100 E3 stratified review docs + 100 stratified DEV docs ensuring rich
        candidate pools for every perturbation group.
      * 50 `anonymized` (P4, semantic_preserving) — 50/50 strictly modified!
      * 50 `denumeric` (P5, semantic_preserving) — 50/50 strictly modified!
      * 50 `identity_swap` (E5, semantic_preserving) — 50/50 strictly modified on REAL company/entity mentions!
      * 50 `counterfactual` (semantic_altering) — 50/50 genuine IN-PLACE driver replacement (ZERO blind suffix!).
    """
    e3_path = t08_out_dir("semantic_eval") / "e3_stratified_review_sample_100.csv"
    e3_ids: List[str] = []
    if e3_path.exists():
        e3_df = pd.read_csv(e3_path, dtype={"stock_code": str})
        e3_ids = e3_df["document_id"].astype(str).tolist()

    # Precompute eligibility flags for EVERY DEV event
    candidates = []
    for r in dev_df.sort_values(["published_at", "document_id"]).itertuples(index=False):
        did = str(r.document_id)
        code6 = str(r.stock_code).zfill(6)
        sec_nm = sec_name_map.get(did, "")
        txt = str(r.reason_text or "").strip()
        if len(txt) < 20 and did not in set(e3_ids):
            continue
        anon_t = anonymize_disclosure_text(txt, stock_code=code6, sec_name=sec_nm, mask_entities=True)
        denum_t = strip_numbers_from_text(txt)
        # Require real financial quantities (percentages, amounts, decimals, or >=2-digit numbers), not merely "1、" bullets!
        has_real_fin_num = bool(re.search(r"\d+(?:\.\d+)?\s*(?:%|％|亿元|万元|千元|元|倍|个百分点|万股|亿股)|\d{2,}", txt))
        swap_t = swap_company_identity(txt, orig_code=code6, orig_name=sec_nm)
        cf_res = make_counterfactual_text_v2(txt)
        candidates.append({
            "document_id": did,
            "security_id": str(r.security_id),
            "stock_code": code6,
            "sec_name": sec_nm,
            "published_at": str(r.published_at),
            "report_period": str(r.report_period),
            "predict_type": str(r.predict_type),
            "text": txt,
            "in_e3_100": did in set(e3_ids),
            "anon_text": anon_t,
            "anon_ok": (anon_t != txt),
            "denum_text": denum_t,
            "denum_ok": (denum_t != txt) and has_real_fin_num,
            "swap_text": swap_t,
            "swap_ok": (swap_t != txt),
            "cf_text": cf_res["text"],
            "cf_ok": bool(cf_res["changed"]),
            "cf_direction": cf_res["direction"],
            "expected_orig_recurring": cf_res["expected_orig_recurring"],
            "expected_cf_recurring": cf_res["expected_cf_recurring"],
        })

    cand_df = pd.DataFrame(candidates)
    rng = np.random.default_rng(20261225)

    # 1. Start 200 originals with ALL 100 E3 review docs!
    chosen_ids: List[str] = []
    seen = set()
    e3_pool = cand_df[cand_df["in_e3_100"]]
    for did in e3_pool["document_id"].tolist():
        if did not in seen:
            chosen_ids.append(did)
            seen.add(did)

    # 2. Ensure at least 55 swap_ok, 55 anon_ok, 55 denum_ok, 35 cf_s2o, 25 cf_o2s inside the 200 originals!
    def _add_from(mask: pd.Series, target_min_in_chosen: int) -> None:
        cur = int(cand_df[cand_df["document_id"].isin(seen) & mask].shape[0])
        need = max(0, target_min_in_chosen - cur)
        if need == 0:
            return
        pool = cand_df[mask & (~cand_df["document_id"].isin(seen))]
        if len(pool) == 0:
            return
        take = min(need, len(pool), 200 - len(chosen_ids))
        if take <= 0:
            return
        idxs = sorted(rng.choice(len(pool), size=take, replace=False).tolist())
        for did in pool.iloc[idxs]["document_id"].tolist():
            chosen_ids.append(did)
            seen.add(did)

    _add_from(cand_df["swap_ok"], 55)
    _add_from(cand_df["cf_direction"] == "sustainable_to_oneoff", 35)
    _add_from(cand_df["cf_direction"] == "oneoff_to_sustainable", 25)
    _add_from(cand_df["anon_ok"], 60)
    _add_from(cand_df["denum_ok"], 60)

    # Fill remainder to exact 200 stratified by predict_type
    if len(chosen_ids) < 200:
        rem_pool = cand_df[(~cand_df["document_id"].isin(seen)) & (cand_df["text"].str.len() >= 35)]
        take = min(200 - len(chosen_ids), len(rem_pool))
        idxs = sorted(rng.choice(len(rem_pool), size=take, replace=False).tolist())
        for did in rem_pool.iloc[idxs]["document_id"].tolist():
            chosen_ids.append(did)
            seen.add(did)

    orig_df = cand_df[cand_df["document_id"].isin(seen)].copy().reset_index(drop=True)
    assert len(orig_df) == 200, f"Expected 200 original audit docs, got {len(orig_df)}"

    # Sample EXACTLY 50 strictly-modified base docs for each of the 4 perturbation groups
    def _sample_50(mask: pd.Series, seed_off: int) -> pd.DataFrame:
        sub = orig_df[mask]
        assert len(sub) >= 50, f"Insufficient eligible docs ({len(sub)} < 50) for perturbation group!"
        r_loc = np.random.default_rng(20261225 + seed_off)
        idxs = sorted(r_loc.choice(len(sub), size=50, replace=False).tolist())
        return sub.iloc[idxs]

    g_anon = _sample_50(orig_df["anon_ok"], 1)
    g_denum = _sample_50(orig_df["denum_ok"], 2)
    g_swap = _sample_50(orig_df["swap_ok"], 3)

    # Balanced counterfactual: 30 sustainable_to_oneoff + 20 oneoff_to_sustainable (ALL 50 genuine in-place!)
    cf_s2o = orig_df[orig_df["cf_direction"] == "sustainable_to_oneoff"]
    cf_o2s = orig_df[orig_df["cf_direction"] == "oneoff_to_sustainable"]
    n_o2s = min(20, len(cf_o2s))
    n_s2o = 50 - n_o2s
    assert len(cf_s2o) >= n_s2o and n_o2s >= 15
    r_cf = np.random.default_rng(20261229)
    g_cf = pd.concat([
        cf_s2o.iloc[sorted(r_cf.choice(len(cf_s2o), size=n_s2o, replace=False).tolist())],
        cf_o2s.iloc[sorted(r_cf.choice(len(cf_o2s), size=n_o2s, replace=False).tolist())],
    ], ignore_index=True)

    audit_rows: List[dict] = []
    # 200 originals
    for row in orig_df.to_dict(orient="records"):
        audit_rows.append({
            "document_id": row["document_id"],
            "base_document_id": row["document_id"],
            "security_id": row["security_id"],
            "stock_code": row["stock_code"],
            "published_at": row["published_at"],
            "report_period": row["report_period"],
            "predict_type": row["predict_type"],
            "source": "eastmoney_004_audit_orig",
            "split_partition": "DEV_2013_2021",
            "lineage_tier": "dev_audit_e3_100" if row["in_e3_100"] else "dev_audit_extra_100",
            "in_e3_review_100": bool(row["in_e3_100"]),
            "audit_role": "original",
            "transform_type": "baseline_original",
            "was_modified": False,
            "text": row["text"],
            "content_hash": _sha256_text(row["text"]),
        })

    # 4 x 50 perturbations (assert 100% modified!)
    pert_specs = [
        ("t08_anon:", "anonymized", "semantic_preserving", g_anon, "anon_text"),
        ("t08_denum:", "denumeric", "semantic_preserving", g_denum, "denum_text"),
        ("t08_swap:", "identity_swap", "semantic_preserving", g_swap, "swap_text"),
        ("t08_cf:", "counterfactual", "semantic_altering", g_cf, "cf_text"),
    ]
    mod_summary: Dict[str, Any] = {}
    for prefix, role, ttype, grp, txt_col in pert_specs:
        n_changed = 0
        for row in grp.to_dict(orient="records"):
            ptxt = str(row[txt_col])
            changed = (ptxt != str(row["text"]))
            assert changed, f"Unchanged doc in {role}: {row['document_id']}"
            n_changed += 1
            rec = {
                "document_id": prefix + row["document_id"],
                "base_document_id": row["document_id"],
                "security_id": row["security_id"],
                "stock_code": row["stock_code"],
                "published_at": row["published_at"],
                "source": f"eastmoney_004_audit_{role}",
                "split_partition": "DEV_2013_2021",
                "lineage_tier": f"dev_audit_{role}",
                "audit_role": role,
                "transform_type": ttype,
                "was_modified": True,
                "text": ptxt,
                "content_hash": _sha256_text(ptxt),
            }
            if role == "counterfactual":
                rec["cf_direction"] = row["cf_direction"]
                rec["expected_orig_recurring"] = row["expected_orig_recurring"]
                rec["expected_cf_recurring"] = row["expected_cf_recurring"]
            audit_rows.append(rec)
        mod_summary[role] = {
            "n_docs": len(grp),
            "n_actually_modified": n_changed,
            "modification_rate": round(n_changed / len(grp), 4),
            "transform_type": ttype,
        }

    assert len(audit_rows) == 400
    audit_meta = {
        "total_audit_docs": len(audit_rows),
        "n_unique_originals": 200,
        "n_e3_review_100_included": int(orig_df["in_e3_100"].sum()),
        "counterfactual_direction_split": g_cf["cf_direction"].value_counts().to_dict(),
        "perturbation_verification": mod_summary,
    }
    return audit_rows, audit_meta


# ---------------------------------------------------------------------------
# Audited DEV-Only Colab Notebooks (01, 02, 03)
# ---------------------------------------------------------------------------

def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().splitlines()]}


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def _notebook(cells: list) -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


_DEV_BOOTSTRAP_CELL = """
# Cell 1: Mount Drive / Locate DEV-Only Pack & Load Self-Contained Code Bundle (Strict DEV Guard!)
import hashlib, json, os, shutil, sys, time, zipfile
from pathlib import Path
import torch

if Path('/content/t08_dev_pack').exists():
    PACK_DIR = Path('/content/t08_dev_pack')
    OUT_ROOT = Path('/content/t08_output')
else:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_ROOT = Path('/content/drive/MyDrive/tscs_v3')
    PACK_DIR = DRIVE_ROOT / 't08_dev_pack'
    OUT_ROOT = DRIVE_ROOT / 't08_output'

assert PACK_DIR.exists(), f'Missing strict DEV pack directory: {PACK_DIR}'
OUT_ROOT.mkdir(parents=True, exist_ok=True)

CODE_DIR = Path('/content/tscs_v3_code')
CODE_DIR.mkdir(parents=True, exist_ok=True)
ZIP_PATH = PACK_DIR / 'tscs_v3_colab_code.zip'
assert ZIP_PATH.exists(), f'Missing standalone code zip: {ZIP_PATH}'
with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
    zf.extractall(CODE_DIR)
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

!pip install -q -r {CODE_DIR}/colab/requirements-v3-colab.txt
from tscs_alpha.v3.embeddings.runner import DEV_ALLOWED_PARTITIONS, assert_allowed_partitions, read_jsonl
print('Loaded DEV-only pack:', PACK_DIR, '| Allowed partitions:', DEV_ALLOWED_PARTITIONS)
"""


def build_nb01_dev() -> dict:
    return _notebook([
        _md("""
# TS-CSNet V3.0 (TS-T08 Round-1) — Notebook 01: DEV 分区校验、SHA-256 核验与 L4 吞吐量实测

**严格研究治理：**
- 显式验证上传包内全部语料仅属于 `DEV_2013_2021`（零 `2022–2025 TEXT_CONFIRM`、零 `2026`、零收益/经营标签）；
- 在 L4 上加载全部 3 个冻结权重（`Qwen3-Embedding-0.6B`、`BAAI/bge-m3`、`Qwen3-4B-Instruct-2507`），实测显存、Token 吞吐量与断点续跑，重新校准总 CU 消耗（上限 `<= 6.0 CU`）。
        """),
        _code(_DEV_BOOTSTRAP_CELL),
        _code("""
# Cell 2: Verify Hardware, SHA-256 Checksums & Strict DEV-Only Partition Isolation
assert torch.cuda.is_available(), 'GPU required!'
props = torch.cuda.get_device_properties(0)
gpu_info = {
    'gpu_name': props.name,
    'vram_gb': round(props.total_memory / (1024 ** 3), 2),
    'bf16_supported': bool(torch.cuda.is_bf16_supported()),
    'recommended_dtype': 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16',
}
sums_file = PACK_DIR / 'SHA256SUMS.txt'
assert sums_file.exists(), f'Missing {sums_file}'
for line in sums_file.read_text(encoding='utf-8').splitlines():
    if not line.strip():
        continue
    expected_sha, fname = line.strip().split(None, 1)
    fpath = PACK_DIR / fname.strip()
    assert fpath.exists(), f'Missing {fpath}'
    assert hashlib.sha256(fpath.read_bytes()).hexdigest() == expected_sha, f'SHA256 mismatch: {fname}'
    if fname.endswith('.jsonl'):
        docs_chk = read_jsonl(fpath)
        parts = assert_allowed_partitions(docs_chk, allowed_partitions=DEV_ALLOWED_PARTITIONS)
        print(f'  VERIFIED DEV-ONLY {fname:44s} n={len(docs_chk):5d} partitions={parts}')
print('Hardware:', json.dumps(gpu_info, indent=2))
        """),
        _code("""
# Cell 3: Stage 1 Benchmark (Qwen3-Embedding-0.6B + BAAI/bge-m3 + Resume Verification)
from tscs_alpha.v3.embeddings.runner import EmbeddingRunner, verify_output

OUT_BENCH = OUT_ROOT / 'benchmarks'
OUT_BENCH.mkdir(parents=True, exist_ok=True)
docs_bench = read_jsonl(PACK_DIR / 'dev_forecasts_orig_7041.jsonl')[:200] + read_jsonl(PACK_DIR / 'dev_risk_matched282_body_only.jsonl')[:20]
assert_allowed_partitions(docs_bench, allowed_partitions=DEV_ALLOWED_PARTITIONS)

BENCH_MODELS = [
    {'name': 'qwen3_emb_0.6b', 'model_id': 'Qwen/Qwen3-Embedding-0.6B', 'revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', 'pooling': 'last', 'max_len': 1024, 'init_batch': 32},
    {'name': 'bge_m3',         'model_id': 'BAAI/bge-m3',               'revision': '5617a9f61b028005a4858fdac845db406aefb181', 'pooling': 'cls',  'max_len': 1024, 'init_batch': 32},
]
bench = {'gpu_info': gpu_info, 'models': {}}
for spec in BENCH_MODELS:
    od = OUT_BENCH / f"bench_{spec['name']}"
    if od.exists():
        shutil.rmtree(od)
    runner = EmbeddingRunner(
        model_id=spec['model_id'], revision=spec['revision'], out_dir=od,
        max_len=spec['max_len'], pooling=spec['pooling'], batch_size=spec['init_batch'],
        dtype=gpu_info['recommended_dtype'], shard_docs=100,
    )
    s1 = runner.run(docs_bench, allowed_partitions=DEV_ALLOWED_PARTITIONS)
    s2 = runner.run(docs_bench, allowed_partitions=DEV_ALLOWED_PARTITIONS)
    ver = verify_output(od)
    assert s2['docs'] == 0 and not ver['bad_shards']
    bench['models'][spec['name']] = {'stats': s1, 'embedding_dim': runner.embedding_dimension, 'revision': runner.resolved_revision}
    del runner
    torch.cuda.empty_cache()

(OUT_BENCH / 'benchmark_summary.json').write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(bench, indent=2))
        """),
    ])


def build_nb02_dev() -> dict:
    return _notebook([
        _md("""
# TS-CSNet V3.0 (TS-T08 Round-1) — Notebook 02: 双模型可比 DEV Embedding 全套生产

**严格双模型全配齐（`Qwen/Qwen3-Embedding-0.6B` + `BAAI/bge-m3`）：**
- 全部语料显式校验 `split_partition == "DEV_2013_2021"`；
- 覆盖 7 套可比语料（均执行双模型对照）：
  1. `dev_forecasts_orig_7041`（DEV 业绩预告原文）
  2. `dev_forecasts_p4_anon_7041`（P4 实体匿名化）
  3. `dev_forecasts_p5_denum_7041`（P5 去数值纯语义）
  4. `dev_risk_titles_all_4256`（DEV 4,256 条风险公告标题）
  5. `dev_risk_matched282_title_only`（282 篇同样本风险标题）
  6. `dev_risk_matched282_body_only`（282 篇完整 PDF 正文，滑窗分块+Token加权均值L2聚合，零静默截断！）
  7. `dev_risk_matched282_title_body`（282 篇标题+正文联合，滑窗分块聚合！）
        """),
        _code(_DEV_BOOTSTRAP_CELL),
        _code("""
# Cell 2: Configure Complete Comparable Dual-Model DEV Embedding Matrix (14 Resumable Jobs)
assert torch.cuda.is_available(), 'GPU required!'
props = torch.cuda.get_device_properties(0)
VRAM_GB = props.total_memory / (1024 ** 3)
DTYPE = 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
INIT_BS = 64 if VRAM_GB >= 35 else (32 if VRAM_GB >= 20 else 16)
EMB_OUT_ROOT = OUT_ROOT / 'embeddings'
EMB_OUT_ROOT.mkdir(parents=True, exist_ok=True)

CORPORA_SPECS = [
    ('dev_forecasts_orig',          'dev_forecasts_orig_7041.jsonl',         1024, 500),
    ('dev_forecasts_p4_anon',       'dev_forecasts_p4_anon_7041.jsonl',      1024, 500),
    ('dev_forecasts_p5_denum',      'dev_forecasts_p5_denum_7041.jsonl',     1024, 500),
    ('dev_risk_titles_all',         'dev_risk_titles_all_4256.jsonl',        512,  500),
    ('dev_risk_matched282_title',   'dev_risk_matched282_title_only.jsonl',  512,  300),
    ('dev_risk_matched282_body',    'dev_risk_matched282_body_only.jsonl',   1024, 150),
    ('dev_risk_matched282_title_body','dev_risk_matched282_title_body.jsonl',1024, 150),
]
MODEL_SPECS = [
    ('qwen3_0.6b', 'Qwen/Qwen3-Embedding-0.6B', '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', 'last'),
    ('bge_m3',     'BAAI/bge-m3',               '5617a9f61b028005a4858fdac845db406aefb181', 'cls'),
]
JOBS = [
    {'job_id': f'{cname}_{mtag}', 'corpus_file': cfile, 'model_id': mid, 'revision': rev,
     'pooling': pool, 'max_len': mlen, 'shard_docs': sdocs}
    for mtag, mid, rev, pool in MODEL_SPECS
    for cname, cfile, mlen, sdocs in CORPORA_SPECS
]
print(f'Configured {len(JOBS)} strictly DEV-only comparable embedding jobs (7 corpora x 2 models).')
        """),
        _code("""
# Cell 3: Execute All 14 Jobs (Keeping Each Model Loaded Once Across All 7 Corpora for Speed!)
from tscs_alpha.v3.embeddings.runner import EmbeddingRunner, verify_output

all_summaries = {}
t_global = time.time()
for idx, job in enumerate(JOBS, 1):
    cpath = PACK_DIR / job['corpus_file']
    docs = read_jsonl(cpath)
    assert_allowed_partitions(docs, allowed_partitions=DEV_ALLOWED_PARTITIONS)
    out_dir = EMB_OUT_ROOT / job['job_id']
    print(f"[{idx}/{len(JOBS)}] {job['job_id']} ({len(docs)} DEV docs)")
    t0 = time.time()
    runner = EmbeddingRunner(
        model_id=job['model_id'], revision=job['revision'], out_dir=out_dir,
        max_len=job['max_len'], overlap=64, pooling=job['pooling'], batch_size=INIT_BS,
        dtype=DTYPE, shard_docs=job['shard_docs'],
    )
    stats = runner.run(docs, allowed_partitions=DEV_ALLOWED_PARTITIONS, write_doc_aggregated=True)
    ver = verify_output(out_dir)
    assert not ver['bad_shards'], f"Corrupted shard in {job['job_id']}"
    all_summaries[job['job_id']] = {'n_docs': len(docs), 'stats': stats, 'integrity': ver, 'elapsed_sec': round(time.time() - t0, 1)}
    del runner
    torch.cuda.empty_cache()

(EMB_OUT_ROOT / 'batch_embeddings_summary.json').write_text(
    json.dumps({'total_elapsed_sec': round(time.time() - t_global, 1), 'gpu': props.name, 'jobs': all_summaries}, ensure_ascii=False, indent=2),
    encoding='utf-8'
)
print('ALL 14 DUAL-MODEL DEV EMBEDDING JOBS COMPLETE & VERIFIED!')
        """),
    ])


def build_nb03_dev() -> dict:
    return _notebook([
        _md("""
# TS-CSNet V3.0 (TS-T08 Round-1) — Notebook 03: Stage-3 400条审计（+50重复）与 Stage-4 120条风险公告正文抽取

**严格治理与修复：**
- 显式验证所有输入语料仅属于 `DEV_2013_2021`；
- Stage 3 使用修复后的 400 条 100% 有效变换审计集 + 50 条重复推理（共 450 次），并调用修复后的多变量评测器 `evaluate_t08_audit_suite`（禁止 `None==None` 计一致、修复反事实 `0.0 or 1.0` Bug、多变量多门控验收）；
- Stage 4 对 120 条分层 DEV 重大风险公告 PDF 正文执行 10 字段结构化抽取（仅使用公告前历史上下文，未知一律输出 `UNKNOWN`）；
- **默认禁止全量 DEV 业绩预告 LLM 推理（`RUN_FULL_DEV_EXTRACTION = False`）**，等待 Round-1 汇报与用户批准！
        """),
        _code(_DEV_BOOTSTRAP_CELL),
        _code("""
# Cell 2: Load Revision-Pinned Qwen/Qwen3-4B-Instruct-2507 (bf16)
from transformers import AutoModelForCausalLM, AutoTokenizer

assert torch.cuda.is_available(), 'GPU required!'
props = torch.cuda.get_device_properties(0)
VRAM_GB = props.total_memory / (1024 ** 3)
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
LLM_OUT_DIR = OUT_ROOT / 'llm_extraction'
LLM_OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = 'Qwen/Qwen3-4B-Instruct-2507'
MODEL_REV = 'cdbee75f17c01a7cc42f958dc650907174af0554'
RUN_FULL_DEV_EXTRACTION = False  # Strictly OFF in Round-1!

tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, padding_side='left')
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, torch_dtype=DTYPE, device_map='auto').eval()
RESOLVED_REV = getattr(model.config, '_commit_hash', None) or MODEL_REV
print(f'Loaded {MODEL_ID} ({RESOLVED_REV[:10]}) on {props.name} ({VRAM_GB:.1f} GB)')
        """),
        _code("""
# Cell 3: Stage 3 — 400-Doc Repaired Audit (+ 50 Repeat) & Multi-Variable Contamination Report
from tscs_alpha.v3.event_extraction.schema import (
    SYSTEM_PROMPT_T08_ZH,
    build_t08_semantic_prompt,
    evaluate_t08_audit_suite,
    validate_t08_extraction_output,
)

audit_docs = read_jsonl(PACK_DIR / 'dev_llm_audit_t08_400_v2.jsonl')
assert_allowed_partitions(audit_docs, allowed_partitions=DEV_ALLOWED_PARTITIONS)

def run_forecast_batch(docs: list, out_jsonl: Path, batch_size: int = 12, max_new_tokens: int = 512):
    done = set()
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding='utf-8').splitlines():
            if ln.strip():
                done.add(json.loads(ln)['document_id'])
    todo = [d for d in docs if d['document_id'] not in done]
    if not todo:
        return {'skipped': len(done), 'processed': 0, 'seconds': 0.0}
    t0, i, bs, gen_toks, proc = time.time(), 0, batch_size, 0, 0
    while i < len(todo):
        chunk = todo[i : i + bs]
        prompts = [
            tok.apply_chat_template(
                [{'role': 'system', 'content': SYSTEM_PROMPT_T08_ZH},
                 {'role': 'user', 'content': build_t08_semantic_prompt(d['document_id'], d['text'])}],
                tokenize=False, add_generation_prompt=True
            )
            for d in chunk
        ]
        try:
            enc = tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=2560).to(model.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc['input_ids'].shape[1]
            with out_jsonl.open('a', encoding='utf-8') as f:
                for j, d in enumerate(chunk):
                    g_ids = gen[j][in_len:]
                    gen_toks += int(len(g_ids))
                    raw = tok.decode(g_ids, skip_special_tokens=True)
                    val = validate_t08_extraction_output(raw, d['text'], d['document_id'])
                    rec = {'document_id': d['document_id'], 'base_document_id': d.get('base_document_id', d['document_id']),
                           'audit_role': d.get('audit_role', ''), 'model_id': MODEL_ID, 'revision': RESOLVED_REV, **val}
                    f.write(json.dumps(rec, ensure_ascii=False) + '\\n')
            i += bs
            proc += len(chunk)
        except RuntimeError as e:
            if 'out of memory' in str(e).lower() and bs > 1:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                continue
            raise
    dt = time.time() - t0
    return {'skipped': len(done), 'processed': proc, 'seconds': round(dt, 1), 'docs_per_s': round(proc/max(dt,1e-6), 3), 'tok_per_s': round(gen_toks/max(dt,1e-6), 1)}

by_role = lambda r: [d for d in audit_docs if d.get('audit_role') == r]
bs_init = 12 if VRAM_GB >= 20 else 4
tp = {
    'original': run_forecast_batch(by_role('original'), LLM_OUT_DIR / 't08_audit_original.jsonl', bs_init),
    'repeat50': run_forecast_batch(by_role('original')[:50], LLM_OUT_DIR / 't08_audit_repeat50.jsonl', bs_init),
    'anonymized': run_forecast_batch(by_role('anonymized'), LLM_OUT_DIR / 't08_audit_anonymized.jsonl', bs_init),
    'denumeric': run_forecast_batch(by_role('denumeric'), LLM_OUT_DIR / 't08_audit_denumeric.jsonl', bs_init),
    'counterfactual': run_forecast_batch(by_role('counterfactual'), LLM_OUT_DIR / 't08_audit_counterfactual.jsonl', bs_init),
    'identity_swap': run_forecast_batch(by_role('identity_swap'), LLM_OUT_DIR / 't08_audit_identity_swap.jsonl', bs_init),
}
_lm = lambda k: {r['document_id']: r for r in read_jsonl(LLM_OUT_DIR / f't08_audit_{k}.jsonl')}
audit_report = evaluate_t08_audit_suite(
    audit_docs, _lm('original'), _lm('repeat50'), _lm('anonymized'), _lm('denumeric'), _lm('counterfactual'), _lm('identity_swap'),
    model_id=MODEL_ID, revision=RESOLVED_REV, throughput_meta=tp,
)
(LLM_OUT_DIR / 't08_audit_quality_report.json').write_text(json.dumps(audit_report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(audit_report, ensure_ascii=False, indent=2))
        """),
        _code("""
# Cell 4: Stage 4 — 120 Stratified DEV Risk Announcement PDF Structured Extraction (10 Fields)
from tscs_alpha.v3.event_extraction.schema import (
    SYSTEM_PROMPT_T08_RISK_ZH,
    build_t08_risk_pdf_prompt,
    validate_t08_risk_extraction_output,
)

risk_docs = read_jsonl(PACK_DIR / 'dev_risk_llm_explore_120.jsonl')
assert_allowed_partitions(risk_docs, allowed_partitions=DEV_ALLOWED_PARTITIONS)
out_risk = LLM_OUT_DIR / 't08_risk_pdf_explore_120.jsonl'
done_r = {json.loads(ln)['document_id'] for ln in out_risk.read_text(encoding='utf-8').splitlines() if ln.strip()} if out_risk.exists() else set()
todo_r = [d for d in risk_docs if d['document_id'] not in done_r]
bs_r, i = (6 if VRAM_GB >= 20 else 2), 0
while i < len(todo_r):
    chunk = todo_r[i : i + bs_r]
    prompts, preps = [], []
    for d in chunk:
        up, prep = build_t08_risk_pdf_prompt(
            d['document_id'], d['title'], d['text'],
            prior_material_count_180d=d.get('prior_material_count_180d', 0),
            published_at=d.get('published_at', ''),
        )
        preps.append(prep)
        prompts.append(tok.apply_chat_template(
            [{'role': 'system', 'content': SYSTEM_PROMPT_T08_RISK_ZH}, {'role': 'user', 'content': up}],
            tokenize=False, add_generation_prompt=True
        ))
    try:
        enc = tok(prompts, return_tensors='pt', padding=True, truncation=True, max_length=4096).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = enc['input_ids'].shape[1]
        with out_risk.open('a', encoding='utf-8') as f:
            for j, d in enumerate(chunk):
                raw = tok.decode(gen[j][in_len:], skip_special_tokens=True)
                full_src = f"{d['title']}\\n{d['text']}"
                val = validate_t08_risk_extraction_output(raw, full_src, d['document_id'])
                rec = {
                    'document_id': d['document_id'], 'sample_stratum_pit': d.get('sample_stratum_pit', ''),
                    'primary_category_rule': d.get('primary_category', ''), 'model_id': MODEL_ID, 'revision': RESOLVED_REV,
                    'coverage_mode': preps[j]['coverage_mode'], 'char_coverage_ratio': preps[j]['char_coverage_ratio'],
                    **val,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + '\\n')
        i += bs_r
    except RuntimeError as e:
        if 'out of memory' in str(e).lower() and bs_r > 1:
            torch.cuda.empty_cache()
            bs_r = max(1, bs_r // 2)
            continue
        raise
print('Stage 4 Risk PDF exploration complete:', out_risk)
        """),
    ])


def main() -> None:
    dev_pack_dir = t08_colab_upload_dev_dir()
    out_comp = t08_out_dir("compute")

    # 1. Load DEV CSI 500 forecast events + real company names from T07 normalized Eastmoney
    dev_df = pd.read_parquet(t08_fundamentals_dir("research") / "dev_events_with_pit_f0_f4_2013_2021.parquet")
    em_norm = pd.read_parquet(
        t07_data_dir("normalized") / "eastmoney_forecasts_004_2010_2025.parquet",
        columns=["document_id", "SECURITY_NAME_ABBR"],
    )
    sec_name_map = (
        em_norm.dropna(subset=["SECURITY_NAME_ABBR"])
        .drop_duplicates("document_id")
        .set_index("document_id")["SECURITY_NAME_ABBR"]
        .astype(str)
        .to_dict()
    )

    corpora_meta: Dict[str, Any] = {}
    corpora_meta["tscs_v3_colab_code.zip"] = build_standalone_code_zip(dev_pack_dir / "tscs_v3_colab_code.zip")

    # 2. Build DEV forecast corpora (7,041 orig / P4 anon / P5 denum)
    f_orig, f_anon, f_denum, fc_audit = _build_dev_forecast_corpora(dev_df, sec_name_map)
    corpora_meta["dev_forecasts_orig_7041.jsonl"] = _write_jsonl_strict_dev(dev_pack_dir / "dev_forecasts_orig_7041.jsonl", f_orig)
    corpora_meta["dev_forecasts_p4_anon_7041.jsonl"] = _write_jsonl_strict_dev(dev_pack_dir / "dev_forecasts_p4_anon_7041.jsonl", f_anon)
    corpora_meta["dev_forecasts_p5_denum_7041.jsonl"] = _write_jsonl_strict_dev(dev_pack_dir / "dev_forecasts_p5_denum_7041.jsonl", f_denum)

    # 3. Build verified DEV risk title + 282 matched PDF full-body + Stage-4 120-doc LLM explore corpora
    rk_all_t, rk_m_t, rk_m_b, rk_m_j, rk_llm120, rk_audit = _build_verified_risk_corpora()
    corpora_meta["dev_risk_titles_all_4256.jsonl"] = _write_jsonl_strict_dev(dev_pack_dir / "dev_risk_titles_all_4256.jsonl", rk_all_t)
    corpora_meta["dev_risk_matched282_title_only.jsonl"] = _write_jsonl_strict_dev(dev_pack_dir / "dev_risk_matched282_title_only.jsonl", rk_m_t)
    corpora_meta["dev_risk_matched282_body_only.jsonl"] = _write_jsonl_strict_dev(dev_pack_dir / "dev_risk_matched282_body_only.jsonl", rk_m_b)
    corpora_meta["dev_risk_matched282_title_body.jsonl"] = _write_jsonl_strict_dev(dev_pack_dir / "dev_risk_matched282_title_body.jsonl", rk_m_j)
    corpora_meta["dev_risk_llm_explore_120.jsonl"] = _write_jsonl_strict_dev(dev_pack_dir / "dev_risk_llm_explore_120.jsonl", rk_llm120)

    # 4. Build repaired 400-doc audit set (100% 50/50 effective modification + 100/100 E3 review docs!)
    audit_400, audit_400_meta = _build_repaired_400_audit_set(dev_df, sec_name_map)
    corpora_meta["dev_llm_audit_t08_400_v2.jsonl"] = _write_jsonl_strict_dev(dev_pack_dir / "dev_llm_audit_t08_400_v2.jsonl", audit_400)

    # 5. Write SHA256SUMS.txt & dev_pack_manifest.json
    with (dev_pack_dir / "SHA256SUMS.txt").open("w", encoding="utf-8", newline="\n") as f:
        for fname in sorted(corpora_meta.keys()):
            f.write(f"{corpora_meta[fname]['sha256']}  {fname}\n")

    total_mb = round(sum(float(v["size_mb"]) for v in corpora_meta.values()), 3)
    manifest = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "pack_version": "TS_T08_ROUND1_STRICT_DEV_V2",
        "upload_dir": str(dev_pack_dir),
        "allowed_partitions": list(DEV_ALLOWED_PARTITIONS),
        "text_confirm_2022_2025_excluded": True,
        "holdout_2026_excluded": True,
        "zero_return_or_operating_labels_verified": True,
        "total_size_mb": total_mb,
        "forecast_audit": fc_audit,
        "risk_pdf_audit": rk_audit,
        "audit_400_v2_verification": audit_400_meta,
        "corpora": corpora_meta,
    }
    (dev_pack_dir / "dev_pack_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_comp / "d5_dev_pack_audit.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # 6. Rebuild audited DEV-only Colab notebooks 01, 02, 03
    colab_dir = PROJECT_ROOT / "colab"
    colab_dir.mkdir(parents=True, exist_ok=True)
    for fname, nb in [
        ("01_environment_and_benchmark.ipynb", build_nb01_dev()),
        ("02_batch_embeddings.ipynb", build_nb02_dev()),
        ("03_structured_event_extraction.ipynb", build_nb03_dev()),
    ]:
        p = colab_dir / fname
        p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        chk = json.loads(p.read_text(encoding="utf-8"))
        assert chk["nbformat"] == 4 and len(chk["cells"]) >= 4
        print(f"Rebuilt DEV-strict Colab notebook: {p.name} ({len(chk['cells'])} cells)")

    print(f"\nSTRICT DEV-ONLY COLAB PACK READY ({total_mb:.3f} MB) -> {dev_pack_dir}")
    print("Forecast audit:", json.dumps(fc_audit, ensure_ascii=False, indent=2))
    print("Risk PDF audit:", json.dumps(rk_audit, ensure_ascii=False, indent=2))
    print("400-doc Audit v2:", json.dumps(audit_400_meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
