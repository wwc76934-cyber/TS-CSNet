"""TS-T06-A: how far is the V2 benchmark-proxy base book from the official H00905 index?

The V2 tilt is applied on top of a float-mv (2% cap) proxy of CSI 500 weights, while
excess is measured against the official H00905 total-return index. This script runs the
passive proxy book (and equal weight) through the V2 engine and reports proxy - H00905.

Usage:
  D:\\QuantProjects\\regime-factor\\.venv\\Scripts\\python.exe -B scripts\\v3_t06_01b_benchmark_proxy_gap.py
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v2 import V2ResearchConfig, load_v2_panel, run_v2_backtest
from tscs_alpha.v2.backtest import make_equal_weight_fn
from tscs_alpha.v2.portfolio import make_base_only_weight_fn
from tscs_alpha.v3.evaluation import perf_slice

V2_DIR = PROJECT_ROOT / "outputs" / "v2_research"
OUT = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "audit"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p13 = V2_DIR / "b_extended" / "panel_extended_2009_2025.npz"
    p26 = V2_DIR / "holdout_2026" / "panel_holdout_2026.npz"
    cfg = V2ResearchConfig(version_tag="T06-proxy", cache_path=p13, output_dir=OUT, test_years=tuple(range(2013, 2026)))
    rows = []
    for tag, path, c in [("13y", p13, cfg), ("2026", p26, replace(cfg, cache_path=p26, test_years=(2026,)))]:
        panel = load_v2_panel(path)
        for name, fn in [("Proxy_FloatMV_Cap2_NoFee", make_base_only_weight_fn("raw_float_mv_cap2")),
                         ("EqualWeight_NoFee", make_equal_weight_fn())]:
            bt = run_v2_backtest(name, panel, fn, c, flat_single_side_fee=0.0)
            d = np.asarray(bt.dates).astype(str)
            years = sorted({x[:4] for x in d})
            periods = [(f"Y{y}", f"{y}-01-01", f"{y}-12-31") for y in years]
            if tag == "13y":
                periods = [("FULL_2013_2025", "2013-01-01", "2025-12-31"), ("DEV_2013_2021", "2013-01-01", "2021-12-31"),
                           ("CONFIRM_2022_2025", "2022-01-01", "2025-12-31")] + periods
            else:
                periods = [("H26_UNTOUCHED_0101_1123", "2026-01-01", "2026-11-23")]
            for pn, a, e in periods:
                rows.append({"Book": name, "Period": pn, **perf_slice(d, bt.nav, bt.bench_nav, a, e)})
        del panel
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "a3_benchmark_proxy_gap.csv", index=False)
    cols = ["Book", "Period", "Total_Excess_Geo", "Ann_Excess_Geo", "TE", "Beta", "CAPM_Alpha_Ann"]
    print(df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
