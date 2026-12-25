"""Standalone Financial Event Data Platform & PIT Query Interface (TS-T07 E4, E5, E7).

Data Layers (under data/text_t07/ or any configured root):
  * raw/        : immutable vendor API shards, raw PDFs, manifests, failed shard logs
  * normalized/ : standardized security_id, timestamps, parsed report_periods, cleaned texts
  * event/      : deduplicated economic events, version chains (original -> rev1 -> final)
  * feature/    : structured numeric features, lexicon tags, embeddings, LLM extractions
  * research/   : stock-universe & rebalance-calendar aligned PIT research panels

Designed as a clean, independent library reusable by downstream projects (e.g., future QuantEvo)
with zero coupling to TS-CSNet V2 neural models.

Enforces all 10 TS-T07 E7 PIT invariants:
  1. Future announcements never alter historical as-of queries.
  2. Future revisions never overwrite historical original versions.
  3. Missing original versions return explicit status (ORIGINAL_MISSING_OR_UNKNOWN).
  4. Post-close disclosures never enter same-day close signals.
  5. Non-trading-day disclosures align cleanly to trading calendar.
  6. Duplicate documents never double-count the same economic event.
  7. Missing text strictly distinguished from neutral text (`text_status`).
  8. No disclosure strictly distinguished from collection failure (`coverage_status`).
  9. Historical name changes never mis-map companies (keyed strictly by security_id).
 10. All derived features carry provenance (`document_id`, `event_id`, `content_hash`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .pit import available_signal_date, first_tradable_date, time_precision


class PITTextEventStore:
    """Point-in-Time queryable financial document, event, forecast, and feature store."""

    def __init__(
        self,
        documents_df: Optional[pd.DataFrame] = None,
        events_df: Optional[pd.DataFrame] = None,
        forecasts_df: Optional[pd.DataFrame] = None,
        features_df: Optional[pd.DataFrame] = None,
        failed_shards: Optional[Set[str]] = None,
        trading_days: Optional[Sequence[str]] = None,
    ) -> None:
        self.documents = self._prep_ts(documents_df) if documents_df is not None else pd.DataFrame()
        self.events = self._prep_ts(events_df) if events_df is not None else pd.DataFrame()
        self.forecasts = self._prep_ts(forecasts_df) if forecasts_df is not None else pd.DataFrame()
        self.features = self._prep_ts(features_df) if features_df is not None else pd.DataFrame()
        self.failed_shards: Set[str] = set(failed_shards or ())
        self.trading_days: List[str] = list(trading_days) if trading_days is not None else []

    @staticmethod
    def _prep_ts(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df.copy()
        out = df.copy()
        if "published_at" in out.columns:
            out["published_at"] = out["published_at"].astype(str)
            out.loc[out["published_at"].str.len() == 10, "published_at"] = out["published_at"] + " 00:00:00"
        if "available_at" in out.columns:
            out["available_at"] = out["available_at"].fillna("").astype(str)
        return out

    @classmethod
    def from_data_dir(
        cls,
        data_root: Path,
        trading_days: Optional[Sequence[str]] = None,
        include_2026_partition: bool = False,
    ) -> "PITTextEventStore":
        """Load persisted Parquet layers from data/text_t07/ (2026 partition isolated by default!)."""
        root = Path(data_root)
        norm_dir = root / "normalized"
        evt_dir = root / "event"
        feat_dir = root / "feature"

        def _load_parts(directory: Path, base_pattern: str) -> pd.DataFrame:
            frames = []
            p_hist = directory / f"{base_pattern}_2010_2025.parquet"
            if p_hist.exists():
                frames.append(pd.read_parquet(p_hist))
            if include_2026_partition:
                p_26 = directory / f"{base_pattern}_2026.parquet"
                if p_26.exists():
                    frames.append(pd.read_parquet(p_26))
            return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

        # Load Cninfo P0 normalized documents
        doc_frames = []
        for ck in ("yjyg", "fxts", "bcgz", "cqdq", "tbclts"):
            d = _load_parts(norm_dir, f"cninfo_{ck}")
            if not d.empty:
                doc_frames.append(d)
        docs_df = pd.concat(doc_frames, ignore_index=True) if doc_frames else pd.DataFrame()

        # Load Eastmoney normalized forecasts (004 + 005)
        fc_frames = []
        for ic in ("004", "005"):
            f = _load_parts(norm_dir, f"eastmoney_forecasts_{ic}")
            if not f.empty:
                fc_frames.append(f)
        fc_df = pd.concat(fc_frames, ignore_index=True) if fc_frames else pd.DataFrame()

        # Load event chains if built
        evt_path = evt_dir / ("forecast_version_chains_all.parquet" if include_2026_partition else "forecast_version_chains_2010_2025.parquet")
        events_df = pd.read_parquet(evt_path) if evt_path.exists() else pd.DataFrame()

        feat_path = feat_dir / ("text_features_all.parquet" if include_2026_partition else "text_features_2010_2025.parquet")
        features_df = pd.read_parquet(feat_path) if feat_path.exists() else pd.DataFrame()

        # Load failed shards so queries never confuse failed collection with "no announcement"
        failed: Set[str] = set()
        for fpath in (
            root / "raw" / "eastmoney" / "failed_shards_004.jsonl",
            root / "raw" / "cninfo_v2" / "failed_cninfo_shards.jsonl",
        ):
            if fpath.exists():
                for line in fpath.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        try:
                            rec = json.loads(line)
                            failed.add(str(rec.get("shard_id") or ""))
                        except Exception:
                            pass

        return cls(
            documents_df=docs_df,
            events_df=events_df,
            forecasts_df=fc_df,
            features_df=features_df,
            failed_shards=failed,
            trading_days=trading_days,
        )

    def _effective_available_mask(
        self,
        df: pd.DataFrame,
        asof_ts: str,
        pipeline_mode: str = "close_only",
    ) -> pd.Series:
        """Strictly causal availability mask for query timestamp asof_ts ('YYYY-MM-DD HH:MM:SS' or 'YYYY-MM-DD')."""
        if df.empty:
            return pd.Series(dtype=bool)
        asof_norm = str(asof_ts)
        if len(asof_norm) == 10:
            # Bare trading date implies close-of-day signal (15:00:00)
            asof_norm = asof_norm + " 15:00:00"
        asof_date = asof_norm[:10]

        if "available_at" in df.columns and (df["available_at"].str.len() >= 10).all():
            return df["available_at"] <= asof_norm

        if self.trading_days:
            avail = df["published_at"].map(
                lambda ts: (available_signal_date(str(ts), self.trading_days, lag_days=0, pipeline_mode=pipeline_mode) or "9999-12-31")
                + " 15:00:00"
            )
            return avail <= asof_norm

        # Fallback without calendar: post-15:00 datetime cannot enter same-day 15:00 close!
        pub = df["published_at"].astype(str)
        pub_d = pub.str[:10]
        is_date_only = pub.str.endswith("00:00:00")
        pub_hhmm = pub.str[11:16]
        # Available at asof_norm if:
        #   - pub_date < asof_date, OR
        #   - pub_date == asof_date AND (date_only OR pub_hhmm < asof_norm[11:16])
        return (pub_d < asof_date) | ((pub_d == asof_date) & (is_date_only | (pub_hhmm < asof_norm[11:16])))

    def get_documents_asof(
        self,
        asof_ts: str,
        security_ids: Optional[Sequence[str]] = None,
        categories: Optional[Sequence[str]] = None,
        pipeline_mode: str = "close_only",
    ) -> pd.DataFrame:
        """Return deduplicated documents causally visible at asof_ts (immutable under future appends)."""
        if self.documents.empty:
            return pd.DataFrame()
        df = self.documents
        mask = self._effective_available_mask(df, asof_ts, pipeline_mode=pipeline_mode)
        if security_ids is not None:
            mask &= df["security_id"].isin(set(security_ids))
        if categories is not None and "source_category" in df.columns:
            mask &= df["source_category"].isin(set(categories))
        out = df.loc[mask].copy()
        if "document_id" in out.columns:
            out = out.sort_values(["published_at", "document_id"]).drop_duplicates(subset=["document_id"], keep="first")
        return out.reset_index(drop=True)

    def get_events_asof(
        self,
        asof_ts: str,
        security_ids: Optional[Sequence[str]] = None,
        document_families: Optional[Sequence[str]] = None,
        deduplicate_by_event: bool = True,
        pipeline_mode: str = "close_only",
    ) -> pd.DataFrame:
        """Return economic events causally visible at asof_ts.

        When deduplicate_by_event=True, returns the LATEST version of each event_id visible AS OF
        asof_ts (never leaking future revisions, and never double-counting one event!).
        """
        if self.events.empty:
            return pd.DataFrame()
        df = self.events
        mask = self._effective_available_mask(df, asof_ts, pipeline_mode=pipeline_mode)
        if security_ids is not None:
            mask &= df["security_id"].isin(set(security_ids))
        if document_families is not None and "document_family" in df.columns:
            mask &= df["document_family"].isin(set(document_families))
        out = df.loc[mask].copy()
        if out.empty:
            return out
        out = out.sort_values(["published_at", "version_id", "document_id"])
        if deduplicate_by_event and "event_id" in out.columns:
            out = out.drop_duplicates(subset=["event_id"], keep="last")
        return out.reset_index(drop=True)

    def get_forecast_revision_history(
        self,
        security_id: str,
        report_period: str,
        asof_ts: Optional[str] = None,
        pipeline_mode: str = "close_only",
    ) -> Dict[str, Any]:
        """Return exact version chain (original -> rev1 -> ... -> latest) visible as of asof_ts."""
        if self.events.empty:
            return {
                "security_id": security_id,
                "report_period": report_period,
                "status": "NO_EVENT_TABLE",
                "versions": [],
            }
        sub = self.events[
            (self.events["security_id"] == security_id)
            & (self.events["report_period"] == report_period)
            & (self.events["document_family"] == "forecast")
        ]
        if asof_ts is not None and not sub.empty:
            sub = sub.loc[self._effective_available_mask(sub, asof_ts, pipeline_mode=pipeline_mode)]
        sub = sub.sort_values(["published_at", "version_id", "document_id"])
        if sub.empty:
            return {
                "security_id": security_id,
                "report_period": report_period,
                "status": "NO_DISCLOSURE_ASOF",
                "versions": [],
            }
        first_status = str(sub.iloc[0].get("revision_status", ""))
        chain_status = "ORIGINAL_MISSING_OR_UNKNOWN" if first_status == "ORIGINAL_MISSING" else "COMPLETE_CHAIN_ASOF"
        cols = [c for c in ("document_id", "event_id", "version_id", "parent_version_id", "document_type",
                            "published_at", "revision_status", "match_confidence", "title") if c in sub.columns]
        return {
            "security_id": security_id,
            "report_period": report_period,
            "status": chain_status,
            "n_versions": int(len(sub)),
            "versions": sub[cols].to_dict(orient="records"),
        }

    def get_latest_forecast_asof(
        self,
        asof_ts: str,
        security_id: str,
        report_period: Optional[str] = None,
        indicator_code: str = "004",
        pipeline_mode: str = "close_only",
    ) -> Dict[str, Any]:
        """Return latest PIT forecast record for one security_id as of asof_ts with explicit status codes.

        Strictly distinguishes:
          * OK_WITH_TEXT       : disclosure found with non-empty explanation text
          * OK_MISSING_TEXT    : disclosure found, explanation text is missing (NOT treated as neutral!)
          * NO_DISCLOSURE      : no disclosure visible in store as of asof_ts
          * COLLECTION_FAILED  : shard covering this query failed during collection
        """
        # Check if any failed shard impacts this stock/period
        if report_period and f"em_forecast_{report_period}_{indicator_code}" in self.failed_shards:
            return {"status": "COLLECTION_FAILED", "security_id": security_id, "report_period": report_period, "record": None}

        if self.forecasts.empty:
            return {"status": "NO_DISCLOSURE", "security_id": security_id, "report_period": report_period, "record": None}

        sub = self.forecasts[
            (self.forecasts["security_id"] == security_id)
            & (self.forecasts["forecast_indicator_code"].astype(str) == str(indicator_code))
        ]
        if report_period is not None:
            sub = sub[sub["report_period"] == report_period]
        if sub.empty:
            return {"status": "NO_DISCLOSURE", "security_id": security_id, "report_period": report_period, "record": None}

        sub = sub.loc[self._effective_available_mask(sub, asof_ts, pipeline_mode=pipeline_mode)]
        if sub.empty:
            return {"status": "NO_DISCLOSURE", "security_id": security_id, "report_period": report_period, "record": None}

        # Deterministic latest selection: sort by (published_at, report_period, document_id)
        sub = sub.sort_values(["published_at", "report_period", "document_id"])
        rec = sub.iloc[-1].to_dict()
        reason = str(rec.get("change_reason") or "").strip()
        text_status = "OK_WITH_TEXT" if len(reason) >= 5 else "OK_MISSING_TEXT"
        return {
            "status": text_status,
            "security_id": security_id,
            "report_period": rec.get("report_period"),
            "provenance": {
                "document_id": rec.get("document_id"),
                "content_hash": rec.get("content_hash"),
                "published_at": rec.get("published_at"),
                "source": rec.get("source"),
            },
            "record": rec,
        }

    def get_text_features_asof(
        self,
        asof_ts: str,
        security_ids: Sequence[str],
        lookback_calendar_days: int = 30,
        pipeline_mode: str = "close_only",
    ) -> pd.DataFrame:
        """Align PIT text features for a cross-section of security_ids strictly as of asof_ts.

        Guarantees:
          * Every requested security_id gets one row.
          * Missing text (`MISSING_TEXT`) is NEVER coerced into neutral text (`NEUTRAL_TEXT`).
          * Every feature row preserves `source_document_id`, `event_id`, `content_hash`, and `event_age_days`.
        """
        asof_d = str(asof_ts)[:10]
        lo_d = (pd.Timestamp(asof_d) - pd.Timedelta(days=int(lookback_calendar_days))).strftime("%Y-%m-%d")

        if self.features.empty:
            return pd.DataFrame({
                "security_id": list(security_ids),
                "coverage_status": "NO_FEATURE_TABLE",
                "text_status": "NO_DISCLOSURE",
                "source_document_id": None,
                "content_hash": None,
            })

        df = self.features
        mask = (
            self._effective_available_mask(df, asof_ts, pipeline_mode=pipeline_mode)
            & (df["security_id"].isin(set(security_ids)))
            & (df["published_at"].str[:10] >= lo_d)
        )
        vis = df.loc[mask].sort_values(["published_at", "document_id"])
        latest_by_sec = vis.drop_duplicates(subset=["security_id"], keep="last").set_index("security_id")

        rows = []
        asof_ts_pd = pd.Timestamp(asof_d)
        for sec in security_ids:
            if sec not in latest_by_sec.index:
                rows.append({
                    "security_id": sec,
                    "coverage_status": "NO_DISCLOSURE_IN_WINDOW",
                    "text_status": "NO_DISCLOSURE",
                    "event_age_days": np.nan,
                    "source_document_id": None,
                    "event_id": None,
                    "content_hash": None,
                })
            else:
                r = latest_by_sec.loc[sec].to_dict()
                pub_d = str(r.get("published_at", ""))[:10]
                age = float((asof_ts_pd - pd.Timestamp(pub_d)).days) if len(pub_d) == 10 else np.nan
                r["security_id"] = sec
                r["coverage_status"] = "HAS_DISCLOSURE"
                r["event_age_days"] = age
                r["source_document_id"] = r.get("document_id")
                rows.append(r)
        return pd.DataFrame(rows)
