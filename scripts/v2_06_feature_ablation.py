"""Step V2-06: Input Feature-Group Ablation F0-F5 on 13-Year TS-CSNet (2013-2025)."""

from __future__ import annotations

from dataclasses import replace
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.models import TSCSNet, count_parameters
from tscs_alpha.v2 import (
    V2ModelRunResult,
    V2ResearchConfig,
    evaluate_signal_ic_v2,
    get_oos_rebalance_indices_v2,
    load_v2_panel,
    make_soft_tilt_weight_fn,
    run_neural_rolling_v2,
    run_v2_backtest,
)


ABLATION_SPECS: List[Tuple[str, Optional[Tuple[int, ...]], Optional[Tuple[int, ...]], str]] = [
    ("F0_Full14", None, None, "Full 6 seq + 8 static features (reuses B-Extended M5_TSCSNet)"),
    ("F1_SeqOnly6", (0, 1, 2, 3, 4, 5), (), "20-day 6-channel temporal sequence only (no static features)"),
    ("F2_StatOnly8", (), (0, 1, 2, 3, 4, 5, 6, 7), "8 static PIT features only (no sequence dynamics)"),
    ("F3_NoValProf", (0, 1, 2, 3, 4, 5), (4, 5, 6, 7), "Drop ep_ttm, bp_mrq, roe_ttm, roe_chg_60d"),
    ("F4_NoMomRev", (2, 3, 4, 5), (0, 1, 2, 3, 4, 6, 7), "Drop ret_1d, gap_oc, mom_60d"),
    ("F5_NoVolLiq", (0, 1, 3), (0, 1, 2, 3, 4, 5), "Drop log_hl, log_turn, amt_ratio, vol_60d, turn_cv_20d"),
]


def _save_ckpt(ckpt_dir: Path, name: str, res: V2ModelRunResult) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ckpt_dir / f"{name}.npz", oos_scores=res.oos_scores)
    meta = {
        "model_name": res.model_name,
        "num_params": res.num_params,
        "gate_history": res.gate_history,
        "yearly_val_ic": {str(k): v for k, v in res.yearly_val_ic.items()},
        "elapsed_seconds": res.elapsed_seconds,
    }
    (ckpt_dir / f"{name}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _load_ckpt(ckpt_dir: Path, name: str) -> Optional[V2ModelRunResult]:
    zp = ckpt_dir / f"{name}.npz"
    mp = ckpt_dir / f"{name}_meta.json"
    if not (zp.exists() and mp.exists()):
        return None
    meta = json.loads(mp.read_text(encoding="utf-8"))
    scores = np.load(zp)["oos_scores"]
    return V2ModelRunResult(
        model_name=str(meta["model_name"]),
        num_params=int(meta["num_params"]),
        oos_scores=scores,
        gate_history={str(k): float(v) for k, v in meta.get("gate_history", {}).items()},
        yearly_val_ic={int(k): float(v) for k, v in meta.get("yearly_val_ic", {}).items()},
        elapsed_seconds=float(meta.get("elapsed_seconds", 0.0)),
    )


def main() -> None:
    t0 = time.time()
    ext_dir = PROJECT_ROOT / "data" / "v2_extended"
    b_ext_dir = PROJECT_ROOT / "outputs" / "v2_research" / "b_extended"
    out_dir = PROJECT_ROOT / "outputs" / "v2_research" / "t03_ablation"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = V2ResearchConfig(
        version_tag="TS-T03-Ablation",
        source_data_dir=ext_dir,
        industry_map_path=ext_dir / "reference" / "industry_map_pit.parquet",
        cache_path=b_ext_dir / "panel_extended_2009_2025.npz",
        output_dir=out_dir,
        max_signal_date="2025-12-31",
        test_years=tuple(range(2013, 2026)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )

    panel = load_v2_panel(base_cfg.cache_path)
    results: Dict[str, V2ModelRunResult] = {}

    for ab_name, seq_idx, stat_idx, desc in ABLATION_SPECS:
        if ab_name == "F0_Full14":
            f0_ckpt = b_ext_dir / "checkpoints" / "M5_TSCSNet.npz"
            if f0_ckpt.exists():
                res = _load_ckpt(b_ext_dir / "checkpoints", "M5_TSCSNet")
                assert res is not None
                results[ab_name] = res
                print(f"--- [Ablation] Reusing B-Extended M5_TSCSNet as {ab_name} ---", flush=True)
                continue

        cached = _load_ckpt(ckpt_dir, ab_name)
        if cached is not None:
            results[ab_name] = cached
            print(f"--- [Ablation] Loaded checkpoint for {ab_name} ---", flush=True)
            continue

        print(f"\n--- [Ablation] Running {ab_name}: {desc} ---", flush=True)
        ab_cfg = replace(base_cfg, seq_feature_indices=seq_idx, stat_feature_indices=stat_idx)
        res = run_neural_rolling_v2("M5_TSCSNet", panel, ab_cfg, verbose=True, max_workers=6)
        _save_ckpt(ckpt_dir, ab_name, res)
        results[ab_name] = res
        print(f"  Saved checkpoint {ab_name} ({res.elapsed_seconds:.1f}s)", flush=True)

    np.savez_compressed(out_dir / "oos_scores_f0_f5.npz", **{k: v.oos_scores for k, v in results.items()})

    subperiods = [
        ("Full_13y_2013_2025", tuple(range(2013, 2026))),
        ("DEV_9y_2013_2021", tuple(range(2013, 2022))),
        ("CONFIRM_4y_2022_2025", (2022, 2023, 2024, 2025)),
    ]

    summary_rows = []
    yearly_frames = []
    for ab_name, seq_idx, stat_idx, desc in ABLATION_SPECS:
        res = results[ab_name]
        for sp_name, sp_years in subperiods:
            sp_cfg = replace(base_cfg, test_years=sp_years)
            sp_rebal = get_oos_rebalance_indices_v2(panel, sp_cfg)
            ic = evaluate_signal_ic_v2(panel, res.oos_scores, sp_rebal, top_k=base_cfg.top_k)
            bt = run_v2_backtest(ab_name, panel, make_soft_tilt_weight_fn(res.oos_scores, sp_cfg), sp_cfg)
            if sp_name == "Full_13y_2013_2025":
                yearly_frames.append(bt.yearly_table.assign(Variant=ab_name))
            m = bt.metrics
            summary_rows.append({
                "Variant": ab_name,
                "Description": desc,
                "Subperiod": sp_name,
                "Params": res.num_params,
                "RankIC": ic["RankIC"],
                "RankICIR_Ann": ic["RankICIR_Ann"],
                "RankIC_WinRate": ic["RankIC_WinRate"],
                "Top50_Biweekly_Excess": ic["Top50_Biweekly_Excess"],
                "TopMinusBot50_Biweekly": ic["TopMinusBot50_Biweekly"],
                "Ann_Return": m["Ann_Return"],
                "Ann_Excess": m["Ann_Excess"],
                "IR": m["IR"],
                "ExPost_Beta": m["ExPost_Beta"],
                "Rel_MaxDD": m["Rel_MaxDD"],
                "Ann_OneWay_Turnover": m["Ann_OneWay_Turnover"],
                "Train_Sec": round(res.elapsed_seconds, 1),
            })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "ablation_f0_f5_summary.csv", index=False)
    pd.concat(yearly_frames, ignore_index=True).to_csv(out_dir / "ablation_f0_f5_yearly.csv", index=False)

    print(f"\n=== F0-F5 Ablation Complete ({time.time() - t0:.1f}s) ===")
    print(df_sum[df_sum["Subperiod"] == "DEV_9y_2013_2021"][["Variant", "RankIC", "RankICIR_Ann", "Ann_Excess", "IR", "ExPost_Beta", "Rel_MaxDD"]].to_string(index=False))


if __name__ == "__main__":
    main()
