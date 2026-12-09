"""Offline Data Asset & Quality Validator for TS-T02 (zero network access)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

DEFAULT_EXT_DIR = PROJECT_ROOT / "data" / "v2_extended"
DEFAULT_IND_PATH = Path(r"D:\QuantProjects\dfl-csi-alpha\data\incremental\industry_map.parquet")
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "v2_research" / "t02_data_audit"


def validate_dataset(data_dir: Path, industry_path: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {"data_dir": str(data_dir)}
    critical_errors: List[str] = []

    cal_p = data_dir / "calendar.parquet"
    i0_p = data_dir / "000905.parquet"
    h0_p = data_dir / "H00905.parquet"
    sched_p = data_dir / "schedule.parquet"

    for p in (cal_p, i0_p, h0_p, sched_p):
        if not p.exists():
            critical_errors.append(f"Missing core file: {p}")
    if critical_errors:
        report["critical_errors"] = critical_errors
        (out_dir / "validation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[FAIL]", critical_errors)
        return 2

    cal_df = pd.read_parquet(cal_p)
    cal_ts = pd.to_datetime(cal_df["date"]).sort_values().drop_duplicates()
    weekend_cnt = int((cal_ts.dt.day_of_week >= 5).sum())
    cal_strs = set(cal_ts.dt.strftime("%Y-%m-%d"))

    i0_df = pd.read_parquet(i0_p)
    h0_df = pd.read_parquet(h0_p)
    i0_dates = set(pd.to_datetime(i0_df["date"]).dt.strftime("%Y-%m-%d"))
    h0_dates = set(pd.to_datetime(h0_df["date"]).dt.strftime("%Y-%m-%d"))
    h0_valid_years = sorted(
        int(y)
        for y, grp in h0_df.assign(y=pd.to_datetime(h0_df["date"]).dt.year).groupby("y")
        if grp["close"].notna().sum() >= 200
    )

    report["calendar"] = {
        "rows": int(len(cal_ts)),
        "min_date": str(cal_ts.min())[:10],
        "max_date": str(cal_ts.max())[:10],
        "weekend_rows": weekend_cnt,
    }
    report["indices"] = {
        "000905_rows": int(len(i0_df)),
        "000905_missing_cal_days": int(len(cal_strs - i0_dates)),
        "H00905_rows": int(len(h0_df)),
        "H00905_missing_cal_days": int(len(cal_strs - h0_dates)),
        "H00905_complete_years": h0_valid_years,
    }

    mem_dir = data_dir / "members"
    mem_files = sorted(mem_dir.glob("20*.parquet"))
    mem_by_year: Dict[int, Dict[str, int]] = {}
    all_codes: set[str] = set()
    yearly_codes: Dict[int, set[str]] = {}
    for f in mem_files:
        yr = int(f.stem[:4])
        dfm = pd.read_parquet(f, columns=["code"])
        cset = set(dfm["code"].astype(str))
        all_codes.update(cset)
        yearly_codes.setdefault(yr, set()).update(cset)
        st = mem_by_year.setdefault(yr, {"snapshots": 0, "min_cnt": 9999, "max_cnt": 0})
        st["snapshots"] += 1
        st["min_cnt"] = min(st["min_cnt"], len(cset))
        st["max_cnt"] = max(st["max_cnt"], len(cset))

    report["members"] = {
        "total_snapshots": len(mem_files),
        "first_snapshot": mem_files[0].stem if mem_files else None,
        "last_snapshot": mem_files[-1].stem if mem_files else None,
        "unique_historical_codes": len(all_codes),
        "by_year": {str(k): v for k, v in sorted(mem_by_year.items())},
    }

    raw_dir = data_dir / "bars_raw"
    hfq_dir = data_dir / "bars_hfq"
    val_dir = data_dir / "valuations"

    missing_bars = []
    mismatch_bars = []
    year_bar_stats: Dict[int, Dict[str, float]] = {}

    for yr in sorted(yearly_codes):
        year_bar_stats[yr] = {"codes_needed": len(yearly_codes[yr]), "codes_present": 0, "pe_ok_sum": 0.0, "pb_ok_sum": 0.0, "fmv_ok_sum": 0.0}

    code_year_presence: Dict[str, set[int]] = {}
    code_pe_rate: Dict[Tuple[str, int], float] = {}
    code_pb_rate: Dict[Tuple[str, int], float] = {}
    code_fmv_rate: Dict[Tuple[str, int], float] = {}

    for c in sorted(all_codes):
        rp, hp, vp = raw_dir / f"{c}.parquet", hfq_dir / f"{c}.parquet", val_dir / f"{c}.parquet"
        if not (rp.exists() and hp.exists() and vp.exists()):
            missing_bars.append(c)
            continue
        r_df = pd.read_parquet(rp, columns=["date", "close"])
        h_df = pd.read_parquet(hp, columns=["date", "close"])
        v_df = pd.read_parquet(vp, columns=["date", "pe_ttm", "pb_mrq", "float_mv"])
        if len(r_df) != len(h_df):
            mismatch_bars.append((c, len(r_df), len(h_df)))
        v_df["y"] = pd.to_datetime(v_df["date"]).dt.year
        yrs_present = set(v_df["y"].unique().tolist())
        code_year_presence[c] = yrs_present
        for yr, grp in v_df.groupby("y"):
            code_pe_rate[(c, int(yr))] = float(grp["pe_ttm"].notna().mean())
            code_pb_rate[(c, int(yr))] = float(grp["pb_mrq"].notna().mean())
            code_fmv_rate[(c, int(yr))] = float(grp["float_mv"].notna().mean())

    for yr, cset in sorted(yearly_codes.items()):
        present_cnt = 0
        pe_rates, pb_rates, fmv_rates = [], [], []
        for c in cset:
            if yr in code_year_presence.get(c, set()):
                present_cnt += 1
                pe_rates.append(code_pe_rate.get((c, yr), 0.0))
                pb_rates.append(code_pb_rate.get((c, yr), 0.0))
                fmv_rates.append(code_fmv_rate.get((c, yr), 0.0))
        year_bar_stats[yr] = {
            "codes_needed": len(cset),
            "codes_present": present_cnt,
            "coverage_ratio": round(present_cnt / max(len(cset), 1), 4),
            "mean_pe_nonnull": round(float(np.mean(pe_rates)) if pe_rates else 0.0, 4),
            "mean_pb_nonnull": round(float(np.mean(pb_rates)) if pb_rates else 0.0, 4),
            "mean_fmv_nonnull": round(float(np.mean(fmv_rates)) if fmv_rates else 0.0, 4),
        }

    # Industry coverage
    ind_file = data_dir / "reference" / "industry_map_pit.parquet"
    if not ind_file.exists():
        ind_file = industry_path
    ind_cov = {}
    if ind_file.exists():
        idf = pd.read_parquet(ind_file, columns=["code"])
        icodes = set(idf["code"].astype(str))
        covered = len(all_codes & icodes)
        ind_cov = {
            "path": str(ind_file),
            "unique_codes_in_map": len(icodes),
            "constituent_coverage_count": covered,
            "constituent_coverage_ratio": round(covered / max(len(all_codes), 1), 4),
        }
    else:
        ind_cov = {"error": f"Industry file missing: {ind_file}"}

    # Determine eligible OOS span per T02-01 fallback hierarchy (13y -> 12y -> 11y -> 9y)
    eligible_horizon = None
    for data_start_yr, oos_start_yr, label in [
        (2010, 2013, "13y_OOS_2013_2025"),
        (2011, 2014, "12y_OOS_2014_2025"),
        (2012, 2015, "11y_OOS_2015_2025"),
        (2015, 2017, "9y_Legacy_2017_2025"),
    ]:
        ok_years = all(
            (yr in mem_by_year and mem_by_year[yr]["snapshots"] >= 40 and mem_by_year[yr]["min_cnt"] >= 450)
            and (yr in h0_valid_years)
            and (year_bar_stats.get(yr, {}).get("coverage_ratio", 0.0) >= 0.98)
            for yr in range(data_start_yr, 2026)
        )
        warmup_yr = data_start_yr - 1
        warmup_h0 = warmup_yr in h0_valid_years or label == "9y_Legacy_2017_2025"
        if ok_years and warmup_h0:
            eligible_horizon = {"label": label, "data_start_year": data_start_yr, "oos_start_year": oos_start_yr, "oos_end_year": 2025, "oos_years": 2025 - oos_start_yr + 1}
            break

    report["bars"] = {
        "missing_codes_count": len(missing_bars),
        "missing_codes_sample": missing_bars[:20],
        "row_mismatch_count": len(mismatch_bars),
        "row_mismatch_sample": mismatch_bars[:10],
        "by_year": {str(k): v for k, v in sorted(year_bar_stats.items())},
    }
    report["industry"] = ind_cov
    report["eligible_horizon"] = eligible_horizon

    out_json = out_dir / "validation_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== TS-T02 Dataset Validation: {data_dir} ===")
    print(f"Calendar       : {report['calendar']['min_date']} .. {report['calendar']['max_date']} ({report['calendar']['rows']} days, weekends={weekend_cnt})")
    print(f"H00905 / 000905: {len(h0_df)} / {len(i0_df)} rows | complete H00905 years: {h0_valid_years[:3]}..{h0_valid_years[-2:] if h0_valid_years else []}")
    print(f"PIT Members    : {len(mem_files)} snapshots ({report['members']['first_snapshot']} .. {report['members']['last_snapshot']}), unique codes={len(all_codes)}")
    print(f"Bars / Mismatch: missing={len(missing_bars)}, len_mismatch={len(mismatch_bars)}")
    print(f"Shenwan L1 Ind : {ind_cov.get('constituent_coverage_count', 0)}/{len(all_codes)} ({ind_cov.get('constituent_coverage_ratio', 0):.2%})")
    print(f"Eligible OOS   : {eligible_horizon}")
    print(f"Saved report   : {out_json}")

    return 0 if (eligible_horizon is not None and len(missing_bars) == 0) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="TS-T02 Offline Dataset Validator")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_EXT_DIR)
    parser.add_argument("--industry-path", type=Path, default=DEFAULT_IND_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    code = validate_dataset(args.data_dir, args.industry_path, args.out_dir)
    sys.exit(code)


if __name__ == "__main__":
    main()
