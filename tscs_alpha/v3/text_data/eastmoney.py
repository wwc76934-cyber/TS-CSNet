"""Reliable, deterministic Eastmoney earnings forecast & express collector (TS-T07 A1 & E3).

Root cause of TS-T06 A1 bug:
  * scripts/v3_t06_06_forecast_event_study.py sorted Eastmoney API queries solely by
    `sortColumns="NOTICE_DATE", sortTypes="-1"`. Because hundreds of companies disclose on the
    exact same calendar date (e.g., Jan 30 / Apr 30 / Oct 30), the backend SQL pagination
    returned non-deterministic row order across pages.
  * Consequence: 4,096 duplicate rows appeared across page boundaries AND an approximately equal
    number of real records were silently dropped from the pagination window!
  * Worse, failed requests were swallowed as empty data and written permanently to cache.

TS-T07 fixes:
  1. Deterministic multi-key sorting: `NOTICE_DATE,SECURITY_CODE,REPORT_DATE,PREDICT_FINANCE_CODE`.
  2. Automatic sub-sharding whenever a shard exceeds safe page count or fails completeness check
     (`len(unique_fetched) != reported_api_count`), splitting by NOTICE_DATE / SECURITY_CODE prefix.
  3. Strict raw-record identity & separation of exact duplicates vs key conflicts vs business revisions.
  4. Exponential backoff retries, failed-shard queue, atomic shard saves, resumable manifest,
     and SHA-256 content fingerprints.
  5. Immutable raw layer (`raw/eastmoney/...`) separate from normalized layer (`normalized/...`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

EM_ENDPOINT = "https://datacenter-web.eastmoney.com/api/data/v1/get"
DEFAULT_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TSCSNet-research/0.3"}

FORECAST_IDENTITY_COLS = ("SECURITY_CODE", "REPORT_DATE", "PREDICT_FINANCE_CODE", "NOTICE_DATE")
FORECAST_BUSINESS_KEY = ("SECURITY_CODE", "REPORT_DATE", "PREDICT_FINANCE_CODE")
EXPRESS_IDENTITY_COLS = ("SECURITY_CODE", "REPORT_DATE", "UPDATE_DATE")


def canonical_record_hash(rec: Dict[str, Any]) -> str:
    """Deterministic SHA-256 hash of a raw API record."""
    blob = json.dumps(rec, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def record_identity_key(rec: Dict[str, Any], key_cols: Sequence[str] = FORECAST_IDENTITY_COLS) -> Tuple[str, ...]:
    out = []
    for c in key_cols:
        v = rec.get(c)
        s = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
        if c in ("REPORT_DATE", "NOTICE_DATE", "UPDATE_DATE"):
            s = s[:10]
        out.append(s)
    return tuple(out)


@dataclass
class ShardFetchResult:
    shard_id: str
    filter_expr: str
    reported_count: int
    raw_rows_fetched: int
    unique_rows: int
    exact_duplicates: int
    key_conflicts: int
    pages_fetched: int
    complete: bool
    subsharded: bool
    content_sha256: str
    error: Optional[str] = None


def classify_and_deduplicate_records(
    records: List[Dict[str, Any]],
    key_cols: Sequence[str] = FORECAST_IDENTITY_COLS,
    business_cols: Sequence[str] = FORECAST_BUSINESS_KEY,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Separate exact duplicates, identity-key conflicts, and distinct business notices.

    Returns (cleaned_records_sorted_deterministically, diagnostics_dict).
    """
    seen_hash: set[str] = set()
    by_id_key: Dict[Tuple[str, ...], List[Dict[str, Any]]] = {}
    exact_dups = 0
    key_conflicts = 0

    for rec in records:
        h = canonical_record_hash(rec)
        if h in seen_hash:
            exact_dups += 1
            continue
        seen_hash.add(h)
        k = record_identity_key(rec, key_cols)
        if k in by_id_key:
            key_conflicts += 1
            by_id_key[k].append(rec)
        else:
            by_id_key[k] = [rec]

    # Deterministic resolution for rare same-key differing-field conflicts:
    # prefer IS_LATEST=='1' if present, then non-null CHANGE_REASON_EXPLAIN length, then canonical hash.
    cleaned: List[Dict[str, Any]] = []
    for k in sorted(by_id_key.keys()):
        cands = by_id_key[k]
        if len(cands) == 1:
            cleaned.append(cands[0])
        else:
            cands_sorted = sorted(
                cands,
                key=lambda r: (
                    str(r.get("IS_LATEST", "")),
                    len(str(r.get("CHANGE_REASON_EXPLAIN") or "")),
                    canonical_record_hash(r),
                ),
                reverse=True,
            )
            cleaned.append(cands_sorted[0])

    # Count business-level multi-notice groups (different NOTICE_DATE for same stock/period/indicator)
    biz_counts: Dict[Tuple[str, ...], int] = {}
    for r in cleaned:
        bk = record_identity_key(r, business_cols)
        biz_counts[bk] = biz_counts.get(bk, 0) + 1
    biz_multi = sum(1 for v in biz_counts.values() if v > 1)

    diag = {
        "raw_rows": len(records),
        "unique_rows": len(cleaned),
        "exact_duplicates": exact_dups,
        "key_conflicts": key_conflicts,
        "business_groups": len(biz_counts),
        "business_multi_notice_groups": biz_multi,
    }
    return cleaned, diag


class EastmoneyClient:
    """Resilient, deterministic Eastmoney DataCenter API client."""

    def __init__(
        self,
        sleep: float = 0.35,
        timeout: float = 25.0,
        max_retry: int = 5,
        page_size: int = 500,
        requester: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_UA)
        self.sleep = float(sleep)
        self.timeout = float(timeout)
        self.max_retry = int(max_retry)
        self.page_size = int(page_size)
        self._requester = requester
        self.n_requests = 0
        self.n_errors = 0

    def _get_json(self, params: Dict[str, Any]) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retry):
            if self.sleep > 0:
                delay = self.sleep if attempt == 0 else min(20.0, self.sleep * (2 ** (attempt + 1)))
                time.sleep(delay)
            self.n_requests += 1
            try:
                if self._requester is not None:
                    js = self._requester(params)
                else:
                    resp = self.session.get(EM_ENDPOINT, params=params, timeout=self.timeout)
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    js = resp.json()
                if not isinstance(js, dict):
                    raise RuntimeError("Non-dict JSON payload")
                # Eastmoney returns code=9201 or success=False with message='返回数据为空' when 0 rows exist
                if js.get("success") is False:
                    msg = str(js.get("message") or "")
                    if "空" in msg or js.get("code") == 9201:
                        return {"success": True, "result": {"count": 0, "pages": 0, "data": []}}
                    raise RuntimeError(f"Eastmoney API error code={js.get('code')} msg={msg}")
                return js
            except Exception as e:
                last_err = e
                self.n_errors += 1
        raise RuntimeError(f"Eastmoney API failed after {self.max_retry} attempts: {last_err}")

    def fetch_query_paginated(
        self,
        report_name: str,
        filter_expr: str,
        sort_columns: str,
        sort_types: str,
        key_cols: Sequence[str],
        business_cols: Sequence[str],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Fetch all pages for one filter expression and verify exact API count completeness."""
        page = 1
        raw_rows: List[Dict[str, Any]] = []
        reported_count: Optional[int] = None
        total_pages: int = 1

        while True:
            params = {
                "reportName": report_name,
                "columns": "ALL",
                "pageSize": self.page_size,
                "pageNumber": page,
                "sortColumns": sort_columns,
                "sortTypes": sort_types,
                "filter": filter_expr,
            }
            js = self._get_json(params)
            res = js.get("result") or {}
            cnt = int(res.get("count") or 0)
            pages = int(res.get("pages") or 0)
            data = res.get("data") or []
            if reported_count is None:
                reported_count = cnt
                total_pages = max(pages, 1) if cnt > 0 else 0
            if cnt == 0:
                break
            if not data and page <= total_pages:
                raise RuntimeError(f"Unexpected empty page {page}/{total_pages} for filter={filter_expr}")
            raw_rows.extend(data)
            if page >= total_pages:
                break
            page += 1

        cleaned, diag = classify_and_deduplicate_records(raw_rows, key_cols=key_cols, business_cols=business_cols)
        rep_c = int(reported_count or 0)
        # Note: if Eastmoney itself holds duplicate rows with same key, raw_rows == rep_c while unique <= rep_c;
        # true pagination drop manifests as exact_duplicates > 0 AND unique_rows < rep_c!
        complete = (len(cleaned) == rep_c) or (len(raw_rows) == rep_c and diag["exact_duplicates"] == 0)
        meta = {
            "reported_count": rep_c,
            "pages_fetched": page if rep_c > 0 else 0,
            "complete": bool(complete),
            **diag,
        }
        return cleaned, meta

    def fetch_forecast_shard(
        self,
        report_date: str,
        indicator_code: str = "004",
        subshard_prefixes: Sequence[str] = ("0", "3", "6", "4", "8", "9", "2"),
    ) -> Tuple[List[Dict[str, Any]], ShardFetchResult]:
        """Fetch one (report_date, indicator_code) shard with completeness check & fallback sub-sharding."""
        shard_id = f"em_forecast_{report_date}_{indicator_code}"
        base_filter = f"(REPORT_DATE='{report_date}')(PREDICT_FINANCE_CODE=\"{indicator_code}\")"
        sort_cols = "NOTICE_DATE,SECURITY_CODE,REPORT_DATE,PREDICT_FINANCE_CODE"
        sort_types = "-1,1,1,1"

        rows, meta = self.fetch_query_paginated(
            report_name="RPT_PUBLIC_OP_NEWPREDICT",
            filter_expr=base_filter,
            sort_columns=sort_cols,
            sort_types=sort_types,
            key_cols=FORECAST_IDENTITY_COLS,
            business_cols=FORECAST_BUSINESS_KEY,
        )
        subsharded = False
        if not meta["complete"] and meta["reported_count"] > 0:
            # Fallback: sub-shard by NOTICE_DATE calendar year-month buckets or SECURITY_CODE ranges
            # Eastmoney supports >= and <= on SECURITY_CODE strings: e.g., ("000000" to "099999"), etc.
            subsharded = True
            combined_raw: List[Dict[str, Any]] = []
            pages_sum = 0
            for pfx in subshard_prefixes:
                lo, hi = f"{pfx}00000", f"{pfx}99999"
                sub_f = f"{base_filter}(SECURITY_CODE>=\"{lo}\")(SECURITY_CODE<=\"{hi}\")"
                sub_rows, sub_meta = self.fetch_query_paginated(
                    report_name="RPT_PUBLIC_OP_NEWPREDICT",
                    filter_expr=sub_f,
                    sort_columns=sort_cols,
                    sort_types=sort_types,
                    key_cols=FORECAST_IDENTITY_COLS,
                    business_cols=FORECAST_BUSINESS_KEY,
                )
                combined_raw.extend(sub_rows)
                pages_sum += int(sub_meta["pages_fetched"])
            rows, diag2 = classify_and_deduplicate_records(
                combined_raw, key_cols=FORECAST_IDENTITY_COLS, business_cols=FORECAST_BUSINESS_KEY
            )
            meta["unique_rows"] = diag2["unique_rows"]
            meta["exact_duplicates"] = diag2["exact_duplicates"]
            meta["key_conflicts"] = diag2["key_conflicts"]
            meta["raw_rows"] = diag2["raw_rows"]
            meta["pages_fetched"] = pages_sum
            meta["complete"] = len(rows) >= meta["reported_count"]

        blob = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True, default=str) for r in rows)
        sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        res = ShardFetchResult(
            shard_id=shard_id,
            filter_expr=base_filter,
            reported_count=int(meta["reported_count"]),
            raw_rows_fetched=int(meta["raw_rows"]),
            unique_rows=int(meta["unique_rows"]),
            exact_duplicates=int(meta["exact_duplicates"]),
            key_conflicts=int(meta["key_conflicts"]),
            pages_fetched=int(meta["pages_fetched"]),
            complete=bool(meta["complete"]),
            subsharded=subsharded,
            content_sha256=sha,
        )
        return rows, res

    def fetch_express_shard(self, report_date: str) -> Tuple[List[Dict[str, Any]], ShardFetchResult]:
        """Fetch Eastmoney 业绩快报 (RPT_FCI_PERFORMANCEE) for one report_date with deterministic sorting."""
        shard_id = f"em_express_{report_date}"
        base_filter = f"(REPORT_DATE='{report_date}')"
        sort_cols = "UPDATE_DATE,SECURITY_CODE,REPORT_DATE"
        sort_types = "-1,1,1"
        rows, meta = self.fetch_query_paginated(
            report_name="RPT_FCI_PERFORMANCEE",
            filter_expr=base_filter,
            sort_columns=sort_cols,
            sort_types=sort_types,
            key_cols=EXPRESS_IDENTITY_COLS,
            business_cols=("SECURITY_CODE", "REPORT_DATE"),
        )
        blob = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True, default=str) for r in rows)
        sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
        res = ShardFetchResult(
            shard_id=shard_id,
            filter_expr=base_filter,
            reported_count=int(meta["reported_count"]),
            raw_rows_fetched=int(meta["raw_rows"]),
            unique_rows=int(meta["unique_rows"]),
            exact_duplicates=int(meta["exact_duplicates"]),
            key_conflicts=int(meta["key_conflicts"]),
            pages_fetched=int(meta["pages_fetched"]),
            complete=bool(meta["complete"]),
            subsharded=False,
            content_sha256=sha,
        )
        return rows, res


def collect_eastmoney_forecasts_sharded(
    report_dates: Sequence[str],
    out_raw_dir: Path,
    indicator_code: str = "004",
    client: Optional[EastmoneyClient] = None,
    force_refetch: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Resumable, atomic, verified collection of Eastmoney forecasts into raw shards + manifest."""
    cli = client or EastmoneyClient()
    shards_dir = Path(out_raw_dir) / f"shards_{indicator_code}"
    shards_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(out_raw_dir) / f"manifest_forecasts_{indicator_code}.json"
    failed_path = Path(out_raw_dir) / f"failed_shards_{indicator_code}.jsonl"

    manifest: Dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"indicator_code": indicator_code, "schema_version": "em_v2_t07", "shards": {}}
    )

    all_frames: List[pd.DataFrame] = []
    failed: List[Dict[str, Any]] = []

    for rd in report_dates:
        shard_id = f"em_forecast_{rd}_{indicator_code}"
        pq_path = shards_dir / f"{shard_id}.parquet"
        existing = manifest["shards"].get(shard_id)
        if not force_refetch and existing and existing.get("complete") and pq_path.exists():
            # Verify file hash matches manifest
            if existing.get("parquet_sha256") == hashlib.sha256(pq_path.read_bytes()).hexdigest():
                df_s = pd.read_parquet(pq_path)
                if len(df_s) > 0:
                    all_frames.append(df_s)
                continue

        try:
            rows, res = cli.fetch_forecast_shard(rd, indicator_code=indicator_code)
            if not res.complete:
                raise RuntimeError(
                    f"Incomplete shard {shard_id}: unique={res.unique_rows} vs reported={res.reported_count}"
                )
            df_s = pd.DataFrame(rows)
            tmp_pq = shards_dir / f"{shard_id}.tmp.parquet"
            df_s.to_parquet(tmp_pq, index=False)
            os.replace(tmp_pq, pq_path)
            pq_sha = hashlib.sha256(pq_path.read_bytes()).hexdigest()
            manifest["shards"][shard_id] = {
                "report_date": rd,
                "indicator_code": indicator_code,
                "reported_count": res.reported_count,
                "raw_rows_fetched": res.raw_rows_fetched,
                "unique_rows": res.unique_rows,
                "exact_duplicates": res.exact_duplicates,
                "key_conflicts": res.key_conflicts,
                "pages_fetched": res.pages_fetched,
                "complete": res.complete,
                "subsharded": res.subsharded,
                "content_sha256": res.content_sha256,
                "parquet_sha256": pq_sha,
                "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            tmp_m = manifest_path.with_suffix(".tmp.json")
            tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_m, manifest_path)
            if len(df_s) > 0:
                all_frames.append(df_s)
        except Exception as e:
            err_rec = {
                "shard_id": shard_id,
                "report_date": rd,
                "indicator_code": indicator_code,
                "error": str(e)[:400],
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            failed.append(err_rec)
            with failed_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(err_rec, ensure_ascii=False) + "\n")

    combined = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
    manifest["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    manifest["total_shards_requested"] = len(report_dates)
    manifest["total_shards_complete"] = sum(
        1 for rd in report_dates if manifest["shards"].get(f"em_forecast_{rd}_{indicator_code}", {}).get("complete")
    )
    manifest["failed_count"] = len(failed)
    manifest["total_rows_combined"] = int(len(combined))
    tmp_m = manifest_path.with_suffix(".tmp.json")
    tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_m, manifest_path)
    return combined, manifest


def normalize_eastmoney_forecasts(df_raw: pd.DataFrame, fetched_at: Optional[str] = None) -> pd.DataFrame:
    """Transform immutable raw Eastmoney forecast DataFrame into normalized V3 schema."""
    if df_raw.empty:
        return pd.DataFrame()
    df = df_raw.copy()
    df["stock_code"] = df["SECURITY_CODE"].astype(str).str.zfill(6)

    def _to_sec_id(row: pd.Series) -> str:
        sc = str(row.get("SECUCODE") or "")
        code6 = str(row["stock_code"])
        if sc.endswith(".SH"):
            return f"sh.{code6}"
        if sc.endswith(".SZ"):
            return f"sz.{code6}"
        if sc.endswith(".BJ"):
            return f"bj.{code6}"
        if code6.startswith(("6", "9")):
            return f"sh.{code6}"
        if code6.startswith(("0", "2", "3")):
            return f"sz.{code6}"
        return f"bj.{code6}"

    df["security_id"] = df.apply(_to_sec_id, axis=1)
    df["notice_date"] = df["NOTICE_DATE"].astype(str).str[:10]
    df["published_at"] = df["NOTICE_DATE"].astype(str).str[:19]
    df.loc[df["published_at"].str.len() == 10, "published_at"] = df["published_at"] + " 00:00:00"
    df["published_precision"] = np.where(df["published_at"].str.endswith("00:00:00"), "date", "datetime")
    df["report_period"] = df["REPORT_DATE"].astype(str).str[:10]
    df["forecast_indicator_code"] = df["PREDICT_FINANCE_CODE"].astype(str)
    df["forecast_indicator"] = df["PREDICT_FINANCE"].astype(str)
    df["predict_type"] = df["PREDICT_TYPE"].fillna("").astype(str)
    for col in ("ADD_AMP_LOWER", "ADD_AMP_UPPER", "PREDICT_AMT_LOWER", "PREDICT_AMT_UPPER", "PREYEAR_SAME_PERIOD"):
        if col in df.columns:
            df[col.lower()] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col.lower()] = np.nan
    df["amp_mid"] = (df["add_amp_lower"] + df["add_amp_upper"]) / 2.0
    df["amp_mid"] = df["amp_mid"].fillna(df["add_amp_lower"]).fillna(df["add_amp_upper"])
    df["amt_mid"] = (df["predict_amt_lower"] + df["predict_amt_upper"]) / 2.0
    df["amt_mid"] = df["amt_mid"].fillna(df["predict_amt_lower"]).fillna(df["predict_amt_upper"])
    df["change_reason"] = df.get("CHANGE_REASON_EXPLAIN", pd.Series("", index=df.index)).fillna("").astype(str)
    df["predict_content"] = df.get("PREDICT_CONTENT", pd.Series("", index=df.index)).fillna("").astype(str)
    df["is_latest_vendor_flag"] = df.get("IS_LATEST", pd.Series("", index=df.index)).astype(str)
    df["sec_name_at_source"] = df.get("SECURITY_NAME_ABBR", pd.Series("", index=df.index)).fillna("").astype(str)

    # Deterministic document_id & content_hash
    df["document_id"] = (
        "eastmoney:newpredict:"
        + df["stock_code"]
        + ":"
        + df["report_period"]
        + ":"
        + df["forecast_indicator_code"]
        + ":"
        + df["notice_date"]
    )
    df["source"] = "eastmoney"
    df["source_document_id"] = df["document_id"]
    df["first_seen_at"] = None
    df["fetched_at"] = fetched_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    df["content_hash"] = [
        hashlib.sha256(f"{r}|{c}|{t}".encode("utf-8")).hexdigest()
        for r, c, t in zip(df["change_reason"], df["predict_content"], df["predict_type"])
    ]
    # Deterministic sort and final exact-identity dedup guard
    df = df.sort_values(
        ["notice_date", "security_id", "report_period", "forecast_indicator_code", "document_id"]
    ).drop_duplicates(subset=["document_id"], keep="last").reset_index(drop=True)
    return df
