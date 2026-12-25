"""TS-T08-B1: Collect full real PIT quarterly financial statements for all 1,710 historical CSI 500 stocks (2009Q1-2026Q3).

Outputs under data/fundamentals_t08/ (gitignored raw + normalized parquets) and
outputs/v3_research/t08/fundamentals/b1_collection_summary.json|csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from tscs_alpha.v3.fundamentals.collector import EastmoneyFundamentalsClient, collect_table_sharded
from tscs_alpha.v3.paths import v2_extended_data_dir


def load_full_historical_csi500_codes() -> List[str]:
    mem_dir = v2_extended_data_dir() / "members"
    codes = set()
    for f in sorted(mem_dir.glob("*.parquet")):
        codes.update(pd.read_parquet(f, columns=["code"])["code"].astype(str).tolist())
    mem26 = v2_extended_data_dir().parent / "v2_holdout_2026" / "members"
    if mem26.exists():
        for f in sorted(mem26.glob("*.parquet")):
            codes.update(pd.read_parquet(f, columns=["code"])["code"].astype(str).tolist())
    return sorted(codes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="cpd,mainfinadata,gincome,gbalance,gcashflow")
    ap.add_argument("--sleep", type=float, default=0.18)
    args = ap.parse_args()

    t0 = time.time()
    universe = load_full_historical_csi500_codes()
    sec_by_code6 = {s.split(".")[1]: s for s in universe}
    code6_list = sorted(sec_by_code6.keys())
    print(f"Historical CSI 500 universe: {len(code6_list)} stocks (including all delisted/removed members)", flush=True)

    base_dir = PROJECT_ROOT / "data" / "fundamentals_t08"
    raw_dir = base_dir / "raw"
    norm_dir = base_dir / "normalized"
    raw_dir.mkdir(parents=True, exist_ok=True)
    norm_dir.mkdir(parents=True, exist_ok=True)

    out_dir = PROJECT_ROOT / "outputs" / "v3_research" / "t08" / "fundamentals"
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = [t.strip() for t in args.tables.split(",") if t.strip()]
    cli = EastmoneyFundamentalsClient(sleep=args.sleep, timeout=25.0, max_retry=5)
    summaries = []

    for tk in tables:
        t_s = time.time()
        print(f"\n=== Collecting Eastmoney PIT table: {tk} ===", flush=True)
        df, summ = collect_table_sharded(tk, code6_list, raw_dir, min_report_date="2009-03-31", client=cli)
        if not df.empty:
            df["security_id"] = df["stock_code"].map(sec_by_code6)
            # Strictly partition <= 2025 vs 2026 report periods (and keep full for causal trailing lookup)
            df.to_parquet(norm_dir / f"em_{tk}_2009_2026.parquet", index=False)
        summ["elapsed_s"] = round(time.time() - t_s, 1)
        summaries.append(summ)
        print(f"[DONE {tk}] rows={summ['n_rows']} stocks={summ['n_stocks']} shards={summ['shards_complete']}/{summ['shards_total']} sec={summ['elapsed_s']}s", flush=True)

    pd.DataFrame(summaries).to_csv(out_dir / "b1_collection_summary.csv", index=False)
    (out_dir / "b1_collection_summary.json").write_text(
        json.dumps({"total_elapsed_s": round(time.time() - t0, 1), "universe_size": len(code6_list), "tables": summaries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nAll PIT fundamental tables collected in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
