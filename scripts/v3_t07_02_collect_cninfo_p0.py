"""TS-T07 E2/E3: Batched, completeness-verified Cninfo P0 collection for ALL 1,681 historical CSI 500 members (2010-2026).

P0 Categories collected:
  * yjyg   : 业绩预告（含业绩预告修正、业绩快报）
  * fxts   : 风险提示
  * bcgz   : 补充更正
  * cqdq   : 澄清致歉
  * tbclts : 特别处理和退市

Batching: 10 stocks per exchange batch (exactness verified against single-stock sums),
with automatic date-range bisection whenever totalAnnouncement > 1,500 so pagination
truncation cannot happen. Resumable via atomic shards + SHA-256 manifest.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import glob
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from tscs_alpha.v3.paths import t07_data_dir, t07_out_dir, v2_extended_data_dir
from tscs_alpha.v3.text_data.cninfo import CATEGORIES
from tscs_alpha.v3.text_data.cninfo_v2 import CninfoV2Client


P0_CATS = ("yjyg", "fxts", "bcgz", "cqdq", "tbclts")


def load_historical_csi500_universe() -> List[str]:
    mem_dir = v2_extended_data_dir() / "members"
    codes = set()
    for f in sorted(mem_dir.glob("*.parquet")):
        codes.update(pd.read_parquet(f, columns=["code"])["code"].astype(str).tolist())
    # Also include 2026 holdout members if present (strictly partitioned in normalized output)
    mem26 = v2_extended_data_dir().parent / "v2_holdout_2026" / "members"
    if mem26.exists():
        for f in sorted(mem26.glob("*.parquet")):
            codes.update(pd.read_parquet(f, columns=["code"])["code"].astype(str).tolist())
    return sorted(codes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats", default=",".join(P0_CATS))
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2026-12-24")
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--sleep", type=float, default=0.35)
    args = ap.parse_args()

    t0 = time.time()
    raw_dir = t07_data_dir("raw", "cninfo_v2")
    shards_dir = raw_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    norm_dir = t07_data_dir("normalized")
    out_dir = t07_out_dir("text_data")

    universe = load_historical_csi500_universe()
    print(f"Historical CSI 500 universe size: {len(universe)} stocks", flush=True)

    cli = CninfoV2Client(sleep=args.sleep, timeout=25.0, max_retry=5, max_shard_records=1500)
    org_cache = raw_dir / "org_id_map.json"
    org_map = cli.load_org_map(org_cache)

    by_ex: Dict[str, List[Tuple[str, str]]] = {"SH": [], "SZ": []}
    missing_org: List[str] = []
    for sec in universe:
        ex, c6 = sec.split(".")
        oid = org_map.get(c6) or cli.resolve_org_id(c6, org_cache)
        if not oid:
            missing_org.append(sec)
            continue
        by_ex[ex.upper()].append((c6, oid))
    print(f"Resolved orgIds: SH={len(by_ex['SH'])}, SZ={len(by_ex['SZ'])}, missing={len(missing_org)}", flush=True)

    cats = [c.strip() for c in args.cats.split(",") if c.strip() in CATEGORIES]
    manifest_path = raw_dir / "manifest_cninfo_p0.json"
    failed_path = raw_dir / "failed_cninfo_shards.jsonl"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"schema_version": "cninfo_v2_t07", "universe_size": len(universe), "missing_org_ids": missing_org, "shards": {}}
    )
    manifest["missing_org_ids"] = missing_org

    all_records_by_cat: Dict[str, List[dict]] = {c: [] for c in cats}

    for ck in cats:
        cat_code = CATEGORIES[ck]
        cat_t0 = time.time()
        batches_total = 0
        batches_done = 0
        for ex in ("SH", "SZ"):
            items = by_ex[ex]
            for bi in range(0, len(items), args.batch_size):
                batch = items[bi : bi + args.batch_size]
                batches_total += 1
                shard_id = f"{ck}_{ex}_b{bi // args.batch_size:04d}_{args.start}_{args.end}"
                pq_path = shards_dir / f"{shard_id}.jsonl"
                prev = manifest["shards"].get(shard_id)
                if prev and prev.get("complete") and pq_path.exists():
                    if prev.get("sha256") == hashlib.sha256(pq_path.read_bytes()).hexdigest():
                        with pq_path.open(encoding="utf-8") as f:
                            all_records_by_cat[ck].extend(json.loads(line) for line in f if line.strip())
                        batches_done += 1
                        continue
                try:
                    rows, meta = cli.fetch_batch_range(
                        batch, ex, args.start, args.end, cat_code, ck
                    )
                    tmp = shards_dir / f"{shard_id}.tmp.jsonl"
                    with tmp.open("w", encoding="utf-8", newline="\n") as f:
                        for r in rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    os.replace(tmp, pq_path)
                    sha = hashlib.sha256(pq_path.read_bytes()).hexdigest()
                    manifest["shards"][shard_id] = {
                        "cat": ck,
                        "exchange": ex,
                        "n_stocks": len(batch),
                        "first_code": batch[0][0],
                        "last_code": batch[-1][0],
                        "sha256": sha,
                        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        **meta,
                    }
                    all_records_by_cat[ck].extend(rows)
                    batches_done += 1
                    if batches_done % 15 == 0:
                        tmp_m = manifest_path.with_suffix(".tmp.json")
                        tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
                        os.replace(tmp_m, manifest_path)
                        print(f"  [{ck}] {batches_done}/{batches_total} batches, recs={len(all_records_by_cat[ck])}, reqs={cli.n_requests}, errs={cli.n_errors}", flush=True)
                except Exception as e:
                    err = {"shard_id": shard_id, "cat": ck, "exchange": ex, "codes": [x[0] for x in batch], "error": str(e)[:300], "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
                    with failed_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(err, ensure_ascii=False) + "\n")
                    print(f"  ERR {shard_id}: {e}", flush=True)

        # Save normalized parquet per category (strictly partitioning <=2025 vs >=2026)
        df_cat = pd.DataFrame(all_records_by_cat[ck])
        if not df_cat.empty:
            df_cat = df_cat.sort_values(["published_at", "document_id"]).drop_duplicates(subset=["document_id"], keep="first").reset_index(drop=True)
            df_cat["pub_date"] = df_cat["published_at"].astype(str).str[:10]
            df_hist = df_cat[df_cat["pub_date"] <= "2025-12-31"].reset_index(drop=True)
            df_2026 = df_cat[df_cat["pub_date"] >= "2026-01-01"].reset_index(drop=True)
            df_hist.to_parquet(norm_dir / f"cninfo_{ck}_2010_2025.parquet", index=False)
            df_2026.to_parquet(norm_dir / f"cninfo_{ck}_2026.parquet", index=False)
            print(f"[DONE {ck}] total={len(df_cat)} (<=2025: {len(df_hist)}, >=2026: {len(df_2026)}), stocks={df_cat['security_id'].nunique()}, sec={time.time()-cat_t0:.1f}s", flush=True)
        tmp_m = manifest_path.with_suffix(".tmp.json")
        tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp_m, manifest_path)

    # Save coverage summary
    summary_rows = []
    for ck in cats:
        df_h = pd.read_parquet(norm_dir / f"cninfo_{ck}_2010_2025.parquet") if (norm_dir / f"cninfo_{ck}_2010_2025.parquet").exists() else pd.DataFrame()
        df_26 = pd.read_parquet(norm_dir / f"cninfo_{ck}_2026.parquet") if (norm_dir / f"cninfo_{ck}_2026.parquet").exists() else pd.DataFrame()
        df_all = pd.concat([df_h, df_26], ignore_index=True)
        shards_c = [v for v in manifest["shards"].values() if v.get("cat") == ck]
        summary_rows.append({
            "category": ck,
            "docs_2010_2025": int(len(df_h)),
            "docs_2026": int(len(df_26)),
            "docs_total": int(len(df_all)),
            "unique_stocks": int(df_all["security_id"].nunique()) if len(df_all) else 0,
            "shards_complete": int(sum(1 for s in shards_c if s.get("complete"))),
            "shards_total": int(len(shards_c)),
            "reported_sum": int(sum(s.get("reported_total", 0) for s in shards_c)),
            "bisected_shards": int(sum(1 for s in shards_c if s.get("bisected"))),
        })
    pd.DataFrame(summary_rows).to_csv(out_dir / "e3_cninfo_p0_collection_summary.csv", index=False)
    print(f"\nCninfo P0 collection finished in {time.time() - t0:.1f}s (requests={cli.n_requests}, errors={cli.n_errors})", flush=True)
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
