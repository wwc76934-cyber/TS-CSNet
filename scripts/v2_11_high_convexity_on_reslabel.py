"""Step V2-11: Fast Controlled Sweep of High-Convexity Mapping directly on Residual-Label Alpha (A1 & A2).

Motivation from V2-10 interim diagnostics:
  - A1_ResLabel alone lifted P2 DEV IR 1.348 -> 1.471, 13y IR 0.833 -> 0.923, 13y RelDD -11.04% -> -9.36%,
    and halved 2025 loss (-10.64% -> -5.07%) while preserving 2026 untouched holdout IR (0.76).
  - Post-hoc 75%-100% style stripping (1B) on top of A1 over-stripped valid residual Alpha.
  - Here we test Scalpel 2B (higher tail drop 25%-45%, higher cap 3.5x-5.0x, linear & exp tilt,
    targeting holdings 200-350 and Active Share 40%-55%) with orth_strength in {0.0, 0.30, 0.50},
    judged strictly on DEV (2013-2021).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v2 import V2ResearchConfig, load_v2_panel, run_v2_backtest
from tscs_alpha.v2.portfolio import make_soft_tilt_v2_weight_fn
from scripts.v2_10_double_orth_and_barra_qp import (
    A0_SCORES_13Y,
    OUT_DIR,
    PANEL_13Y,
    PANEL_2026,
    _build_blend_scores,
    _compute_slice_metrics,
    _portfolio_diagnostics,
)


def main() -> None:
    t0 = time.time()
    panel_13y = load_v2_panel(PANEL_13Y)
    panel_26 = load_v2_panel(PANEL_2026)

    cfg_13y = V2ResearchConfig(
        version_tag="V2-Upgrade-Convex",
        cache_path=PANEL_13Y,
        output_dir=OUT_DIR,
        test_years=tuple(range(2013, 2026)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )
    cfg_26 = replace(cfg_13y, cache_path=PANEL_2026, test_years=(2026,))

    a0_13y = np.load(A0_SCORES_13Y)["oos_scores"]
    a0_26 = np.load(OUT_DIR / "a0_oos_scores_2026.npz")["oos_scores"]
    a1_13y = np.load(OUT_DIR / "res_label_oos_scores_13y.npz")["oos_scores"]
    a1_26 = np.load(OUT_DIR / "res_label_oos_scores_2026.npz")["oos_scores"]
    a2_13y = _build_blend_scores(a0_13y, a1_13y, panel_13y.valid_mask, w1=0.5)
    a2_26 = _build_blend_scores(a0_26, a1_26, panel_26.valid_mask, w1=0.5)

    sig_map = {"A0": (a0_13y, a0_26), "A1": (a1_13y, a1_26), "A2": (a2_13y, a2_26)}

    specs: List[Tuple[str, str, Dict[str, Any]]] = [
        # Baseline P2 reference on A0, A1, A2
        ("A0_P2_Ref", "A0", dict(orth_strength=0.0, tilt_mode="linear", gamma=1.0, cap_mult=2.5, tail_drop_pct=None, ind_dev_cap=None, max_stock_weight=0.02, apply_max_cap=False)),
        ("A1_P2_Ref", "A1", dict(orth_strength=0.0, tilt_mode="linear", gamma=1.0, cap_mult=2.5, tail_drop_pct=None, ind_dev_cap=None, max_stock_weight=0.02, apply_max_cap=False)),
        # Gentle orth (0.30 / 0.50) on A1_P2
        ("A1_P2_Orth30", "A1", dict(orth_strength=0.30, tilt_mode="linear", gamma=1.0, cap_mult=2.5, tail_drop_pct=None, ind_dev_cap=None, max_stock_weight=0.02, apply_max_cap=False)),
        ("A1_P2_Orth50", "A1", dict(orth_strength=0.50, tilt_mode="linear", gamma=1.0, cap_mult=2.5, tail_drop_pct=None, ind_dev_cap=None, max_stock_weight=0.02, apply_max_cap=False)),
        # High-convexity directly on A1 (orth=0.0) targeting Active Share 40-55%, Holdings 200-350
        ("A1_Exp_Drop25_G10_Cap40_Orth0", "A1", dict(orth_strength=0.0, tilt_mode="exp", gamma=1.0, cap_mult=4.0, tail_drop_pct=0.25, ind_dev_cap=0.015, max_stock_weight=0.025, apply_max_cap=True)),
        ("A1_Exp_Drop30_G12_Cap45_Orth0", "A1", dict(orth_strength=0.0, tilt_mode="exp", gamma=1.2, cap_mult=4.5, tail_drop_pct=0.30, ind_dev_cap=0.015, max_stock_weight=0.025, apply_max_cap=True)),
        ("A1_Exp_Drop40_G14_Cap50_Orth0", "A1", dict(orth_strength=0.0, tilt_mode="exp", gamma=1.4, cap_mult=5.0, tail_drop_pct=0.40, ind_dev_cap=0.015, max_stock_weight=0.025, apply_max_cap=True)),
        ("A1_Exp_Drop50_G15_Cap60_Orth0", "A1", dict(orth_strength=0.0, tilt_mode="exp", gamma=1.5, cap_mult=6.0, tail_drop_pct=0.50, ind_dev_cap=0.015, max_stock_weight=0.030, apply_max_cap=True)),
        ("A1_Lin_Drop30_G18_Cap40_Orth0", "A1", dict(orth_strength=0.0, tilt_mode="linear", gamma=1.8, cap_mult=4.0, tail_drop_pct=0.30, ind_dev_cap=0.015, max_stock_weight=0.025, apply_max_cap=True)),
        # High-convexity on A1 with gentle orth=0.35
        ("A1_Exp_Drop30_G12_Cap45_Orth35", "A1", dict(orth_strength=0.35, tilt_mode="exp", gamma=1.2, cap_mult=4.5, tail_drop_pct=0.30, ind_dev_cap=0.015, max_stock_weight=0.025, apply_max_cap=True)),
        ("A1_Exp_Drop40_G14_Cap50_Orth35", "A1", dict(orth_strength=0.35, tilt_mode="exp", gamma=1.4, cap_mult=5.0, tail_drop_pct=0.40, ind_dev_cap=0.015, max_stock_weight=0.025, apply_max_cap=True)),
        ("A1_Exp_Drop50_G15_Cap60_Orth35", "A1", dict(orth_strength=0.35, tilt_mode="exp", gamma=1.5, cap_mult=6.0, tail_drop_pct=0.50, ind_dev_cap=0.015, max_stock_weight=0.030, apply_max_cap=True)),
        # High-convexity on A2 (50/50 Raw+Residual Blend)
        ("A2_Exp_Drop30_G12_Cap45_Orth0", "A2", dict(orth_strength=0.0, tilt_mode="exp", gamma=1.2, cap_mult=4.5, tail_drop_pct=0.30, ind_dev_cap=0.015, max_stock_weight=0.025, apply_max_cap=True)),
        ("A2_Exp_Drop40_G14_Cap50_Orth0", "A2", dict(orth_strength=0.0, tilt_mode="exp", gamma=1.4, cap_mult=5.0, tail_drop_pct=0.40, ind_dev_cap=0.015, max_stock_weight=0.025, apply_max_cap=True)),
        ("A2_Exp_Drop50_G15_Cap60_Orth0", "A2", dict(orth_strength=0.0, tilt_mode="exp", gamma=1.5, cap_mult=6.0, tail_drop_pct=0.50, ind_dev_cap=0.015, max_stock_weight=0.030, apply_max_cap=True)),
        ("A2_Exp_Drop40_G14_Cap50_Orth35", "A2", dict(orth_strength=0.35, tilt_mode="exp", gamma=1.4, cap_mult=5.0, tail_drop_pct=0.40, ind_dev_cap=0.015, max_stock_weight=0.025, apply_max_cap=True)),
    ]

    rows = []
    for name, s_tag, kw in specs:
        sc13, sc26 = sig_map[s_tag]
        wfn13 = make_soft_tilt_v2_weight_fn(sc13, cfg_13y, base_method="raw_float_mv_cap2", score_std_mode="within_industry", **kw)
        bt13 = run_v2_backtest(name, panel_13y, wfn13, cfg_13y)
        diag = _portfolio_diagnostics(panel_13y, bt13, cfg_13y)
        d13 = np.asarray(bt13.dates, dtype="<U10")
        m_dev = _compute_slice_metrics(d13, bt13.nav, bt13.bench_nav, "2013-01-01", "2021-12-31")
        m_conf = _compute_slice_metrics(d13, bt13.nav, bt13.bench_nav, "2022-01-01", "2025-12-31")
        m_full = _compute_slice_metrics(d13, bt13.nav, bt13.bench_nav, "2013-01-01", "2025-12-31")
        m_25 = _compute_slice_metrics(d13, bt13.nav, bt13.bench_nav, "2025-01-01", "2025-12-31")

        wfn26 = make_soft_tilt_v2_weight_fn(sc26, cfg_26, base_method="raw_float_mv_cap2", score_std_mode="within_industry", **kw)
        bt26 = run_v2_backtest(name + "_26", panel_26, wfn26, cfg_26)
        d26 = np.asarray(bt26.dates, dtype="<U10")
        m_26 = _compute_slice_metrics(d26, bt26.nav, bt26.bench_nav, "2026-01-01", "2026-11-23")

        rec = {
            "Variant": name,
            "Signal": s_tag,
            "DEV_Excess": m_dev["Ann_Excess"],
            "DEV_IR": m_dev["IR"],
            "DEV_TE": m_dev["TE"],
            "DEV_Beta": m_dev["Beta"],
            "DEV_RelDD": m_dev["Rel_MaxDD"],
            "Full13y_Excess": m_full["Ann_Excess"],
            "Full13y_IR": m_full["IR"],
            "Full13y_TE": m_full["TE"],
            "Full13y_Beta": m_full["Beta"],
            "Full13y_RelDD": m_full["Rel_MaxDD"],
            "CONFIRM_Excess": m_conf["Ann_Excess"],
            "CONFIRM_IR": m_conf["IR"],
            "Y2025_Excess": m_25["Total_Excess"],
            "Y2025_Beta": m_25["Beta"],
            "H26_Unt_Excess": m_26["Total_Excess"],
            "H26_Unt_IR": m_26["IR"],
            "H26_Unt_Beta": m_26["Beta"],
            **diag,
        }
        rows.append(rec)
        print(
            f"  {name:32s} | "
            f"DEV: Ex={rec['DEV_Excess']*100:+5.2f}% IR={rec['DEV_IR']:.3f} DD={rec['DEV_RelDD']*100:+6.2f}% β={rec['DEV_Beta']:.2f} | "
            f"13y: Ex={rec['Full13y_Excess']*100:+5.2f}% IR={rec['Full13y_IR']:.3f} DD={rec['Full13y_RelDD']*100:+6.2f}% β={rec['Full13y_Beta']:.2f} | "
            f"25={rec['Y2025_Excess']*100:+5.2f}% | 26U: Ex={rec['H26_Unt_Excess']*100:+5.1f}% IR={rec['H26_Unt_IR']:.2f} | "
            f"AS={rec['Active_Share']*100:.0f}% H={rec['Avg_Holdings']:.0f} Ind={rec['Avg_Max_Ind_Dev']*100:.2f}% T={rec['Ann_Turnover']:.2f}x",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v2_convexity_sweep.csv", index=False)
    print(f"\nDone in {time.time() - t0:.1f}s -> saved {OUT_DIR / 'v2_convexity_sweep.csv'}", flush=True)


if __name__ == "__main__":
    main()
