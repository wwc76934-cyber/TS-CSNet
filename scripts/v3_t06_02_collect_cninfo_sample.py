"""TS-T06-C: stratified real-sample collection of cninfo announcement indexes.

Sample: 48 historical CSI 500 members from the TS-CSNet universe, stratified by exchange
/ board, Shenwan L1 industry, size and index status (still member at 2025-12 vs left earlier).
Seed is fixed so the sample is reproducible. Resume-safe: finished (stock, category) keys
are logged; rerunning continues. Output goes to data/text/ (gitignored).

Usage:
  D:\\QuantProjects\\regime-factor\\.venv\\Scripts\\python.exe -B scripts\\v3_t06_02_collect_cninfo_sample.py
  (optional) --start 2010-01-01 --end 2025-12-31 --sleep 0.8 --all-subset 8
"""

from __future__ import annotations

import argparse
from datetime import datetime
import glob
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v3.text_data.cninfo import CATEGORIES, CninfoClient, ResumeLog, append_jsonl, normalize

DATA = PROJECT_ROOT / "data" / "v2_extended"
TEXT = PROJECT_ROOT / "data" / "text" / "raw" / "cninfo"
OUT = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "text_data"
# NOTE: cninfo has no separate 业绩快报 category; an unknown category code silently returns
# ALL announcements, so only verified codes are used here (checked on 2026-12-24).
CATS = ["yjyg", "ndbg", "rcjy", "fxts", "bcgz", "cqdq", "tbclts"]


def build_sample(seed: int = 20261224, n: int = 48) -> pd.DataFrame:
    files = sorted(glob.glob(str(DATA / "members" / "*.parquet")))
    rows = []
    for f in files:
        m = pd.read_parquet(f, columns=["code", "code_name"])
        snap = os.path.basename(f)[:10]
        rows.append(m.assign(snap=snap))
    mem = pd.concat(rows)
    spell = mem.groupby("code").agg(first=("snap", "min"), last=("snap", "max"), n_snap=("snap", "size"),
                                    name=("code_name", "last")).reset_index()
    last_snap = mem.snap.max()
    spell["status"] = np.where(spell["last"] == last_snap, "member_2025", "left_index")
    ind = pd.read_parquet(DATA / "reference" / "industry_map_pit.parquet").sort_values("start_date")
    spell = spell.merge(ind.groupby("code").industry.last().reset_index(), on="code", how="left")
    spell["board"] = np.select([spell.code.str.startswith("sh.688"), spell.code.str.startswith("sz.300"),
                                spell.code.str.startswith("sh."), spell.code.str.startswith("sz.")],
                               ["STAR", "ChiNext", "SH_main", "SZ_main"], "other")
    # size: median float mv over membership (from valuations file, cheap read)
    mv = []
    for c in spell.code:
        p = DATA / "valuations" / f"{c}.parquet"
        if p.exists():
            v = pd.read_parquet(p, columns=["float_mv"])
            mv.append(float(np.nanmedian(v.float_mv.values)))
        else:
            mv.append(np.nan)
    spell["median_float_mv"] = mv
    spell["size_tercile"] = pd.qcut(spell.median_float_mv.rank(method="first"), 3, labels=["small", "mid", "large"])
    rng = np.random.default_rng(seed)
    # stratify: board x status, then spread over industries
    picks = []
    quota = {("SH_main", "member_2025"): 9, ("SH_main", "left_index"): 9, ("SZ_main", "member_2025"): 8,
             ("SZ_main", "left_index"): 8, ("ChiNext", "member_2025"): 5, ("ChiNext", "left_index"): 5,
             ("STAR", "member_2025"): 2, ("STAR", "left_index"): 2}
    for (b, s), q in quota.items():
        pool = spell[(spell.board == b) & (spell.status == s)].copy()
        pool = pool.sample(frac=1.0, random_state=int(rng.integers(1e9)))
        chosen, seen_ind = [], set()
        for _, r in pool.iterrows():  # first pass: distinct industries
            if r.industry not in seen_ind:
                chosen.append(r)
                seen_ind.add(r.industry)
            if len(chosen) >= q:
                break
        for _, r in pool.iterrows():
            if len(chosen) >= q:
                break
            if r.code not in {c.code for c in chosen}:
                chosen.append(r)
        picks += chosen
    out = pd.DataFrame(picks).reset_index(drop=True)
    return out.head(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--sleep", type=float, default=0.8)
    ap.add_argument("--all-subset", type=int, default=8)
    ap.add_argument("--universe", choices=["sample", "all"], default="sample",
                    help="all = every historical CSI 500 member in data/v2_extended/members (TS-T07 full collection)")
    ap.add_argument("--cats", default=",".join(CATS), help="comma separated category keys")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cats_run = [c for c in args.cats.split(",") if c in CATEGORIES and c != "all"]
    if args.universe == "all":
        codes = sorted({c for f in glob.glob(str(DATA / "members" / "*.parquet")) for c in pd.read_parquet(f, columns=["code"]).code})
        sample = pd.DataFrame({"code": codes, "board": "", "status": ""})
        args.all_subset = 0
    else:
        sample_path = OUT / "c3_sample_stocks.csv"
        if sample_path.exists():
            sample = pd.read_csv(sample_path)
        else:
            sample = build_sample()
            sample.to_csv(sample_path, index=False)
    print(sample.groupby(["board", "status"]).size().to_string(), flush=True)
    cli = CninfoClient(sleep=args.sleep)
    log = ResumeLog(TEXT / "_resume_index.txt")
    stats = []
    for i, r in sample.iterrows():
        ex, code6 = r.code.split(".")
        cats = cats_run + (["all"] if i < args.all_subset else [])
        for ck in cats:
            key = f"{r.code}|{ck}|{args.start}|{args.end}"
            if key in log:
                continue
            t0 = datetime.now()
            try:
                fetched = t0.strftime("%Y-%m-%d %H:%M:%S")
                recs = [normalize(a, code6, ex, ck, fetched) for a in cli.announcements(code6, ex, args.start, args.end, CATEGORIES[ck])]
            except Exception as e:  # keep going; record the failure
                stats.append({"code": r.code, "cat": ck, "n": -1, "error": str(e)[:200]})
                print(f"  ERR {r.code} {ck}: {e}", flush=True)
                continue
            append_jsonl(TEXT / "index" / f"{ck}.jsonl", recs)
            log.add(key)
            stats.append({"code": r.code, "cat": ck, "n": len(recs), "sec": (datetime.now() - t0).total_seconds()})
            print(f"  {i:02d} {r.code} {ck:7s} {len(recs):5d}", flush=True)
    pd.DataFrame(stats).to_csv(OUT / f"c3_collect_log_{datetime.now():%Y%m%d_%H%M%S}.csv", index=False)
    print(json.dumps({"requests": cli.n_requests, "errors": cli.n_errors}), flush=True)


if __name__ == "__main__":
    main()
