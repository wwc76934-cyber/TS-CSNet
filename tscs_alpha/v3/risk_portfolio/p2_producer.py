"""Standalone Production P2 Deterministic Risk Signal Producer (TS-T13-B).

Generates `P2_Title_Rules_HardExcl` risk exclusion signals strictly from raw CNINFO
announcement metadata (`title`, `source_category`, `published_at`, `pub_date`,
`document_id`, `security_id`) and the trading calendar — ZERO dependency on:
  * historical `t09_g_oof_risk_scores_2016_2021.parquet`
  * LLM / Embedding / PDF parsing artifacts
  * execution-day `hfq_open[t0]` suspension filtering or future return/label validity!

Preserves the exact frozen 10-category `classify_risk_announcement(title, source_category)`
classifier from `tscs_alpha/v3/event_risk/risk_analyzer.py` and the exact 3-clock PIT rule
`first_tradable_date(published_at, cal_dates, pipeline_mode="close_only", date_only_rule="after_close")`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tscs_alpha.v3.event_risk.risk_analyzer import classify_risk_announcement
from tscs_alpha.v3.risk_portfolio import build_event_risk_policy_hook
from tscs_alpha.v3.text_data.pit import first_tradable_date

P2_PRODUCER_VERSION = "p2_standalone_pure_pit_v1.0"
P2_SOURCE_CATEGORIES: Tuple[str, ...] = ("fxts", "tbclts", "cqdq", "bcgz")
# Deterministic precedence if identical document_id appears in multiple CNINFO category exports:
# preserves exact order used during T08/T09 construction ("fxts", "tbclts", "cqdq", "bcgz")
# while recording any cross-category overlaps for full auditability.
_CAT_ORDER_LEGACY = {"fxts": 0, "tbclts": 1, "cqdq": 2, "bcgz": 3}
_CAT_ORDER_SEVERITY = {"tbclts": 0, "cqdq": 1, "fxts": 2, "bcgz": 3}


def load_raw_cninfo_risk_indices(
    norm_dir: Path,
    categories: Sequence[str] = P2_SOURCE_CATEGORIES,
    file_suffixes: Sequence[str] = ("2010_2025",),
    min_pub_date: Optional[str] = None,
    max_pub_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load raw normalized CNINFO risk announcement indices with strict date boundaries & audit stats."""
    frames: List[pd.DataFrame] = []
    files_meta: List[Dict[str, Any]] = []

    for cat in categories:
        for suf in file_suffixes:
            fp = norm_dir / f"cninfo_{cat}_{suf}.parquet"
            if not fp.exists():
                continue
            df = pd.read_parquet(fp)
            n_orig = len(df)
            if "pub_date" not in df.columns and "published_at" in df.columns:
                df["pub_date"] = df["published_at"].astype(str).str[:10]
            df["pub_date"] = df["pub_date"].astype(str).str[:10]
            if min_pub_date is not None:
                df = df[df["pub_date"] >= str(min_pub_date)]
            if max_pub_date is not None:
                df = df[df["pub_date"] <= str(max_pub_date)]
            df = df.copy()
            df["source_category"] = str(cat)
            frames.append(df)
            files_meta.append({
                "file": fp.name,
                "category": str(cat),
                "rows_total_in_file": int(n_orig),
                "rows_within_date_bounds": int(len(df)),
            })

    if not frames:
        return pd.DataFrame(), {"files": files_meta, "n_raw_concat": 0}

    raw_all = pd.concat(frames, ignore_index=True)
    # Audit cross-category duplicates BEFORE deduplication
    dup_doc_mask = raw_all.duplicated(subset=["document_id"], keep=False)
    n_cross_cat_dups = int(
        raw_all[dup_doc_mask].groupby("document_id")["source_category"].nunique().gt(1).sum()
    ) if dup_doc_mask.any() else 0

    meta = {
        "files": files_meta,
        "n_raw_concat": int(len(raw_all)),
        "n_duplicate_doc_rows": int(raw_all.duplicated(subset=["document_id"]).sum()),
        "n_cross_category_doc_ids": n_cross_cat_dups,
    }
    return raw_all, meta


def build_p2_risk_events_standalone(
    raw_df: pd.DataFrame,
    cal_dates: Sequence[str],
    stock_codes: Sequence[str],
    min_pub_date: Optional[str] = None,
    max_pub_date: Optional[str] = None,
    max_first_tradable_date: Optional[str] = None,
    dedup_mode: str = "severity_priority",
    pipeline_mode: str = "close_only",
    date_only_rule: str = "after_close",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build strictly causal, zero-lookahead P2 material risk events directly from raw CNINFO metadata.

    Parameters
    ----------
    dedup_mode : {"severity_priority", "legacy_cat_order"}
        When the same `document_id` appears in multiple CNINFO categories, `"severity_priority"`
        keeps the highest-severity category (`tbclts > cqdq > fxts > bcgz`) deterministically,
        whereas `"legacy_cat_order"` reproduces T08's `("fxts", "tbclts", "cqdq", "bcgz")` order.
    """
    if raw_df.empty:
        return pd.DataFrame(), {"n_output_material_events": 0}

    df = raw_df.copy()
    df["pub_date"] = df["pub_date"].astype(str).str[:10]
    df["published_at"] = df["published_at"].astype(str)
    df["document_id"] = df["document_id"].astype(str)
    df["security_id"] = df["security_id"].astype(str)
    df["source_category"] = df["source_category"].astype(str)
    df["title"] = df["title"].astype(str)

    if min_pub_date is not None:
        df = df[df["pub_date"] >= str(min_pub_date)]
    if max_pub_date is not None:
        df = df[df["pub_date"] <= str(max_pub_date)]

    cat_ord = _CAT_ORDER_SEVERITY if dedup_mode == "severity_priority" else _CAT_ORDER_LEGACY
    df["_cat_rank"] = df["source_category"].map(lambda c: cat_ord.get(c, 99))
    df = (
        df.sort_values(["published_at", "document_id", "_cat_rank"], kind="mergesort")
        .drop_duplicates(subset=["document_id"], keep="first")
        .drop(columns=["_cat_rank"])
        .reset_index(drop=True)
    )
    n_dedup = len(df)

    # Apply frozen deterministic classifier (preserving BOTH title AND source_category!)
    cls_list = [classify_risk_announcement(t, c) for t, c in zip(df["title"], df["source_category"])]
    cls_df = pd.DataFrame(cls_list)
    for col in ("primary_category", "is_material_risk", "is_routine_trading", "is_progress_notice", "title_base_weight", "severity_rank"):
        df[col] = cls_df[col].values

    # Audit how many material risks depend on source_category fallback (title alone would NOT match)
    cls_title_only = [classify_risk_announcement(t, "")["is_material_risk"] for t in df["title"]]
    df["material_via_title_only"] = cls_title_only
    n_mat_all = int(df["is_material_risk"].sum())
    n_mat_source_cat_only = int((df["is_material_risk"] & (~df["material_via_title_only"])).sum())

    # Map security_id -> panel sid and trading calendar index (NO open-price or return filter!)
    cal_list = [str(d)[:10] for d in cal_dates]
    cal_to_idx = {d: i for i, d in enumerate(cal_list)}
    code_to_sid = {str(c): i for i, c in enumerate(stock_codes)}

    df["sid"] = df["security_id"].map(lambda s: code_to_sid.get(s, -1)).astype(int)
    n_in_stock_universe = int((df["sid"] >= 0).sum())
    df = df[df["sid"] >= 0].copy().reset_index(drop=True)

    df["first_tradable_at"] = [
        first_tradable_date(pa, cal_list, lag_days=0, pipeline_mode=pipeline_mode, date_only_rule=date_only_rule) or ""
        for pa in df["published_at"]
    ]
    if max_first_tradable_date is not None:
        df = df[(df["first_tradable_at"] != "") & (df["first_tradable_at"] <= str(max_first_tradable_date))].copy()
    else:
        df = df[df["first_tradable_at"] != ""].copy()

    df["t_avail"] = df["first_tradable_at"].map(lambda d: cal_to_idx.get(d, -1)).astype(int)
    df = df[df["t_avail"] >= 0].copy().reset_index(drop=True)

    # Keep non-OTHER_NON_MATERIAL for full event auditability, plus flag_P2 = is_material_risk
    df_non_other = df[df["primary_category"] != "OTHER_NON_MATERIAL"].copy().reset_index(drop=True)
    df_non_other["flag_P2"] = df_non_other["is_material_risk"].astype(float)

    mat_df = df_non_other[df_non_other["is_material_risk"]].copy().reset_index(drop=True)
    # Deterministic content hash of material event IDs + t_avail
    h_str = "\n".join(f"{r.document_id}|{r.security_id}|{r.first_tradable_at}|{r.primary_category}" for r in mat_df.itertuples(index=False))
    fp_hash = hashlib.sha256(h_str.encode("utf-8")).hexdigest()[:16]

    stats = {
        "producer_version": P2_PRODUCER_VERSION,
        "dedup_mode": dedup_mode,
        "pipeline_mode": pipeline_mode,
        "date_only_rule": date_only_rule,
        "n_dedup_raw_notices": int(n_dedup),
        "n_material_all_a_shares": int(n_mat_all),
        "n_material_source_category_dependent_all": int(n_mat_source_cat_only),
        "n_mapped_to_panel_stock_codes": int(n_in_stock_universe),
        "n_non_other_mapped_with_t_avail": int(len(df_non_other)),
        "n_material_mapped_with_t_avail": int(len(mat_df)),
        "n_material_source_cat_dependent_mapped": int((mat_df["is_material_risk"] & (~mat_df["material_via_title_only"])).sum()),
        "material_events_sha256_16": fp_hash,
    }
    return df_non_other, stats


def make_standalone_p2_hook(
    events_df: pd.DataFrame,
    lookback_td: int = 20,
):
    """Build the frozen `P2_Title_Rules_HardExcl` risk policy hook from standalone P2 events DataFrame."""
    mat = events_df[events_df["is_material_risk"]].copy()
    mat["flag_P2"] = 1.0
    ev_by_sid: Dict[int, List[Dict[str, Any]]] = {}
    for r in mat.itertuples(index=False):
        ev_by_sid.setdefault(int(r.sid), []).append({
            "document_id": str(r.document_id),
            "security_id": str(r.security_id),
            "t_avail": int(r.t_avail),
            "first_tradable_at": str(r.first_tradable_at),
            "primary_category": str(getattr(r, "primary_category", "")),
            "source_category": str(getattr(r, "source_category", "")),
            "flag_P2": 1.0,
        })
    return build_event_risk_policy_hook(
        ev_by_sid,
        mode="HARD_EXCLUDE",
        score_key="flag_P2",
        high_thresh=0.5,
        lookback_td=int(lookback_td),
    ), ev_by_sid


def compute_p2_trigger_sets_by_rebal(
    panel,
    scores: np.ndarray,
    rebal_indices: Sequence[int],
    ev_by_sid: Dict[int, List[Dict[str, Any]]],
    lookback_td: int = 20,
) -> Dict[int, set]:
    """Compute exact triggered `sid` set on every rebalance index `k` (restricted to valid_mask & finite score)."""
    out: Dict[int, set] = {}
    for k_raw in rebal_indices:
        k = int(k_raw)
        d_sig = int(panel.signal_cal_idx[k])
        lo_td = d_sig - int(lookback_td)
        vm = panel.valid_mask[k] & np.isfinite(scores[k])
        sids = panel.member_idx[k, np.where(vm)[0]]
        trig = set()
        for s_raw in sids:
            sid = int(s_raw)
            recs = ev_by_sid.get(sid)
            if recs and any(lo_td < int(r["t_avail"]) <= d_sig and float(r.get("flag_P2", 1.0)) >= 0.5 for r in recs):
                trig.add(sid)
        out[k] = trig
    return out
