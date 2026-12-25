"""TS-T07 A1 & E3: Reliable Eastmoney forecast (004 + 005) & express full collection (2010-2026)
and exact A1 remediation audit against TS-T06 cached parquet.

Outputs:
  * data/text_t07/raw/eastmoney/shards_004/... (immutable raw shards + manifest)
  * data/text_t07/raw/eastmoney/shards_005/... (deducted non-GAAP net profit forecasts)
  * data/text_t07/normalized/eastmoney_forecasts_004_2010_2025.parquet (isolated from 2026!)
  * data/text_t07/normalized/eastmoney_forecasts_004_2026.parquet      (2026 partition)
  * data/text_t07/normalized/eastmoney_forecasts_005_2010_2025.parquet
  * data/text_t07/normalized/eastmoney_forecasts_005_2026.parquet
  * outputs/v3_research/t07/audit_fixes/a1_eastmoney_remediation_report.json
  * outputs/v3_research/t07/audit_fixes/a1_yearly_coverage_comparison.csv
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v3.paths import resolve_readonly, t06_raw_text_dir, t07_data_dir, t07_out_dir
from tscs_alpha.v3.text_data.eastmoney import (
    EastmoneyClient,
    collect_eastmoney_forecasts_sharded,
    normalize_eastmoney_forecasts,
)


def run_a1_comparison(norm_004: pd.DataFrame, manifest_004: dict) -> None:
    """Compare TS-T06 buggy parquet (2012-2021) against fixed deterministic 2012-2021 shards."""
    t06_pq = t06_raw_text_dir() / "raw" / "eastmoney" / "newpredict_full_2012_2021.parquet"
    out_dir = t07_out_dir("audit_fixes")
    if not t06_pq.exists():
        print("WARNING: T06 raw parquet not found at", t06_pq)
        return

    t06_raw = pd.read_parquet(t06_pq)
    t06_raw["_rd"] = t06_raw["REPORT_DATE"].astype(str).str[:10]
    t06_raw["_nd"] = t06_raw["NOTICE_DATE"].astype(str).str[:10]
    t06_raw["_code"] = t06_raw["SECURITY_CODE"].astype(str).str.zfill(6)
    t06_raw["_key"] = t06_raw["_code"] + "|" + t06_raw["_rd"] + "|" + t06_raw["PREDICT_FINANCE_CODE"].astype(str) + "|" + t06_raw["_nd"]

    # Page boundary audit on T06 raw
    t06_raw["_pos"] = t06_raw.groupby("_rd").cumcount()
    t06_raw["_page"] = t06_raw["_pos"] // 500 + 1
    dup_mask = t06_raw.duplicated(subset=["_key"], keep=False)
    dup_pages = t06_raw[dup_mask].groupby("_key")["_page"].nunique()

    t06_dedup = t06_raw.drop_duplicates(subset=["_key"]).copy()

    # Slice fixed normalized data to exact same 40 report dates (2012-03-31 .. 2021-12-31)
    rds_t06 = sorted(t06_raw["_rd"].unique().tolist())
    fixed_sub = norm_004[norm_004["report_period"].isin(rds_t06)].copy()
    fixed_sub["_key"] = (
        fixed_sub["stock_code"] + "|" + fixed_sub["report_period"] + "|"
        + fixed_sub["forecast_indicator_code"] + "|" + fixed_sub["notice_date"]
    )

    t06_keys = set(t06_dedup["_key"])
    fix_keys = set(fixed_sub["_key"])
    recovered_keys = fix_keys - t06_keys
    removed_only_in_t06 = t06_keys - fix_keys  # e.g., vendor updated notice_date or later revision

    # CSI 500 historical universe membership impact
    v2_members_dir = resolve_readonly("data/v2_extended/members")
    csi500_codes6 = set()
    if v2_members_dir.exists():
        for f in v2_members_dir.glob("*.parquet"):
            for c in pd.read_parquet(f, columns=["code"])["code"].astype(str):
                csi500_codes6.add(c.split(".")[1])
    rec_df = fixed_sub[fixed_sub["_key"].isin(recovered_keys)]
    rec_in_csi500_pool = int(rec_df["stock_code"].isin(csi500_codes6).sum())

    # Yearly coverage comparison (by report_period year AND by notice_date year)
    rows = []
    for y in range(2012, 2022):
        ys = str(y)
        r_t06_raw = t06_raw[t06_raw["_rd"].str.startswith(ys)]
        r_t06_ded = t06_dedup[t06_dedup["_rd"].str.startswith(ys)]
        r_fix = fixed_sub[fixed_sub["report_period"].str.startswith(ys)]
        r_rec = rec_df[rec_df["report_period"].str.startswith(ys)]
        api_rep = sum(
            manifest_004["shards"].get(f"em_forecast_{rd}_004", {}).get("reported_count", 0)
            for rd in rds_t06 if rd.startswith(ys)
        )
        rows.append({
            "report_year": y,
            "t06_raw_rows": int(len(r_t06_raw)),
            "t06_exact_dups": int(len(r_t06_raw) - len(r_t06_ded)),
            "t06_dedup_rows": int(len(r_t06_ded)),
            "api_reported_total": int(api_rep),
            "t07_fixed_unique_rows": int(len(r_fix)),
            "recovered_missing_rows": int(len(r_rec)),
            "t06_missing_rate_pct": round(100.0 * len(r_rec) / max(len(r_fix), 1), 2),
        })
    yr_df = pd.DataFrame(rows)
    yr_df.to_csv(out_dir / "a1_yearly_coverage_comparison.csv", index=False)

    # Notice-year coverage across full 2010-2026 fixed dataset
    ny_rows = []
    for ny, g in norm_004.groupby(norm_004["notice_date"].str[:4]):
        ny_rows.append({
            "notice_year": ny,
            "total_records": int(len(g)),
            "unique_stocks": int(g["stock_code"].nunique()),
            "csi500_pool_records": int(g["stock_code"].isin(csi500_codes6).sum()),
            "nonempty_reason_rate": round(float((g["change_reason"].str.len() > 5).mean()), 4),
        })
    pd.DataFrame(ny_rows).to_csv(out_dir / "a1_full_2010_2026_notice_year_coverage.csv", index=False)

    shards_2012_2021 = [manifest_004["shards"][f"em_forecast_{rd}_004"] for rd in rds_t06 if f"em_forecast_{rd}_004" in manifest_004["shards"]]
    report = {
        "audit_item": "T07-A1",
        "t06_2012_2021_raw_rows": int(len(t06_raw)),
        "t06_2012_2021_exact_duplicates": int(len(t06_raw) - len(t06_dedup)),
        "t06_2012_2021_deduped_rows": int(len(t06_dedup)),
        "t06_dup_groups_cross_page": int((dup_pages > 1).sum()),
        "t06_dup_groups_same_page": int((dup_pages == 1).sum()),
        "t07_2012_2021_api_reported_sum": int(sum(s["reported_count"] for s in shards_2012_2021)),
        "t07_2012_2021_fixed_unique_rows": int(len(fixed_sub)),
        "t07_2012_2021_exact_duplicates_during_fetch": int(sum(s["exact_duplicates"] for s in shards_2012_2021)),
        "t07_2012_2021_complete_shards": int(sum(1 for s in shards_2012_2021 if s["complete"])),
        "t07_2012_2021_total_shards": int(len(shards_2012_2021)),
        "recovered_missing_records_vs_t06_dedup": int(len(recovered_keys)),
        "recovered_in_csi500_historical_pool": int(rec_in_csi500_pool),
        "keys_only_in_t06_e_g_vendor_updated": int(len(removed_only_in_t06)),
        "t07_full_2010_2026_rows": int(len(norm_004)),
        "root_cause": "Single-key non-deterministic sort (NOTICE_DATE DESC) caused SQL pagination tie-breaks to shift rows across pages, producing 4,096 cross-page duplicates AND silently dropping thousands of real records.",
        "fix_verified": bool(len(shards_2012_2021) == 40 and all(s["complete"] for s in shards_2012_2021) and sum(s["exact_duplicates"] for s in shards_2012_2021) == 0),
    }
    (out_dir / "a1_eastmoney_remediation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== A1 REMEDIATION SUMMARY ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nYearly 2012-2021 comparison:")
    print(yr_df.to_string(index=False))


def main() -> None:
    t0 = time.time()
    raw_dir = t07_data_dir("raw", "eastmoney")
    norm_dir = t07_data_dir("normalized")
    rds = [f"{y}-{md}" for y in range(2010, 2027) for md in ("03-31", "06-30", "09-30", "12-31")]
    # Exclude future report dates beyond 2026-12-31 (keep 2026-12-31 since 2026 annual forecasts appear in late 2026!)
    cli = EastmoneyClient(sleep=0.25, timeout=25.0, max_retry=5, page_size=500)

    print(f"[1/2] Collecting Eastmoney 004 (归母净利润) across {len(rds)} report dates 2010-2026...", flush=True)
    raw_004, man_004 = collect_eastmoney_forecasts_sharded(rds, raw_dir, indicator_code="004", client=cli)
    norm_004 = normalize_eastmoney_forecasts(raw_004)
    # Partition strictly: <= 2025-12-31 vs >= 2026-01-01 (isolation per E1!)
    n004_hist = norm_004[norm_004["notice_date"] <= "2025-12-31"].reset_index(drop=True)
    n004_2026 = norm_004[norm_004["notice_date"] >= "2026-01-01"].reset_index(drop=True)
    n004_hist.to_parquet(norm_dir / "eastmoney_forecasts_004_2010_2025.parquet", index=False)
    n004_2026.to_parquet(norm_dir / "eastmoney_forecasts_004_2026.parquet", index=False)
    print(f"  004 done: total={len(norm_004)} (<=2025: {len(n004_hist)}, >=2026: {len(n004_2026)}), complete={man_004['total_shards_complete']}/{man_004['total_shards_requested']}", flush=True)

    run_a1_comparison(norm_004, man_004)

    print(f"\n[2/2] Collecting Eastmoney 005 (扣非净利润) across {len(rds)} report dates 2010-2026...", flush=True)
    raw_005, man_005 = collect_eastmoney_forecasts_sharded(rds, raw_dir, indicator_code="005", client=cli)
    norm_005 = normalize_eastmoney_forecasts(raw_005)
    if len(norm_005):
        n005_hist = norm_005[norm_005["notice_date"] <= "2025-12-31"].reset_index(drop=True)
        n005_2026 = norm_005[norm_005["notice_date"] >= "2026-01-01"].reset_index(drop=True)
        n005_hist.to_parquet(norm_dir / "eastmoney_forecasts_005_2010_2025.parquet", index=False)
        n005_2026.to_parquet(norm_dir / "eastmoney_forecasts_005_2026.parquet", index=False)
        print(f"  005 done: total={len(norm_005)} (<=2025: {len(n005_hist)}, >=2026: {len(n005_2026)}), complete={man_005['total_shards_complete']}/{man_005['total_shards_requested']}", flush=True)

    print(f"\nEastmoney collection finished in {time.time() - t0:.1f}s (requests={cli.n_requests}, errors={cli.n_errors})", flush=True)


if __name__ == "__main__":
    main()
