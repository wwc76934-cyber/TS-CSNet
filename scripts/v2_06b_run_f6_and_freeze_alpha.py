"""Step V2-06b: Run F6_Pruned12 ablation, apply pre-registered DEV rule, and freeze Alpha signal."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import hashlib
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

from scripts.v2_06_feature_ablation import ABLATION_SPECS, _load_ckpt, _save_ckpt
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


F6_SPEC: Tuple[str, Tuple[int, ...], Tuple[int, ...], str] = (
    "F6_Pruned12",
    (0, 1, 2, 4, 5),
    (0, 1, 3, 4, 5, 6, 7),
    "Pruned 12-feature variant: drop redundant/noisy close_pos (seq#3) and implied roe_ttm (stat#2)",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    ext_dir = PROJECT_ROOT / "data" / "v2_extended"
    b_ext_dir = PROJECT_ROOT / "outputs" / "v2_research" / "b_extended"
    out_dir = PROJECT_ROOT / "outputs" / "v2_research" / "t03_ablation"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = V2ResearchConfig(
        version_tag="TS-T03-Ablation-F6",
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
    all_specs = list(ABLATION_SPECS) + [F6_SPEC]
    results: Dict[str, V2ModelRunResult] = {}

    for ab_name, seq_idx, stat_idx, desc in all_specs:
        if ab_name == "F0_Full14":
            res = _load_ckpt(b_ext_dir / "checkpoints", "M5_TSCSNet")
            if res is None:
                raise FileNotFoundError("Missing B-Extended M5_TSCSNet checkpoint for F0_Full14.")
            results[ab_name] = res
            print(f"--- [F6/Freeze] Reusing B-Extended M5_TSCSNet as {ab_name} ---", flush=True)
            continue

        cached = _load_ckpt(ckpt_dir, ab_name)
        if cached is not None:
            results[ab_name] = cached
            print(f"--- [F6/Freeze] Loaded checkpoint for {ab_name} ---", flush=True)
            continue

        print(f"\n--- [F6/Freeze] Training {ab_name}: {desc} ---", flush=True)
        ab_cfg = replace(base_cfg, seq_feature_indices=seq_idx, stat_feature_indices=stat_idx)
        res = run_neural_rolling_v2("M5_TSCSNet", panel, ab_cfg, verbose=True, max_workers=6)
        _save_ckpt(ckpt_dir, ab_name, res)
        results[ab_name] = res
        print(f"  Saved checkpoint {ab_name} ({res.elapsed_seconds:.1f}s)", flush=True)

    scores_npz = out_dir / "oos_scores_f0_f6.npz"
    np.savez_compressed(scores_npz, **{k: v.oos_scores for k, v in results.items()})

    subperiods = [
        ("Full_13y_2013_2025", tuple(range(2013, 2026))),
        ("DEV_9y_2013_2021", tuple(range(2013, 2022))),
        ("CONFIRM_4y_2022_2025", (2022, 2023, 2024, 2025)),
    ]

    summary_rows = []
    yearly_frames = []
    for ab_name, seq_idx, stat_idx, desc in all_specs:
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
    df_sum.to_csv(out_dir / "ablation_f0_f6_summary.csv", index=False)
    pd.concat(yearly_frames, ignore_index=True).to_csv(out_dir / "ablation_f0_f6_yearly.csv", index=False)

    dev_df = df_sum[df_sum["Subperiod"] == "DEV_9y_2013_2021"].set_index("Variant")
    f0_dev = dev_df.loc["F0_Full14"]
    f6_dev = dev_df.loc["F6_Pruned12"]

    d_rankic = float(f6_dev["RankIC"] - f0_dev["RankIC"])
    d_ir = float(f6_dev["IR"] - f0_dev["IR"])
    f6_wins = (d_rankic >= 0.0010) and (d_ir >= 0.03)

    chosen_variant = "F6_Pruned12" if f6_wins else "F0_Full14"
    chosen_seq = list(F6_SPEC[1]) if f6_wins else [0, 1, 2, 3, 4, 5]
    chosen_stat = list(F6_SPEC[2]) if f6_wins else [0, 1, 2, 3, 4, 5, 6, 7]

    frozen_npz = out_dir / "frozen_alpha_oos_scores.npz"
    np.savez_compressed(
        frozen_npz,
        oos_scores=results[chosen_variant].oos_scores,
        signal_dates=panel.signal_dates,
    )

    manifest = {
        "frozen_variant": chosen_variant,
        "decision_rule": "DEV RankIC(F6) >= DEV RankIC(F0) + 0.0010 AND DEV IR(F6) >= DEV IR(F0) + 0.03",
        "selection_split": "DEV_9y_2013_2021",
        "dev_delta_f6_minus_f0": {
            "RankIC": round(d_rankic, 6),
            "IR": round(d_ir, 6),
            "threshold_met": bool(f6_wins),
        },
        "dev_metrics_f0": {
            "RankIC": float(f0_dev["RankIC"]),
            "RankICIR_Ann": float(f0_dev["RankICIR_Ann"]),
            "Ann_Excess": float(f0_dev["Ann_Excess"]),
            "IR": float(f0_dev["IR"]),
            "ExPost_Beta": float(f0_dev["ExPost_Beta"]),
            "Rel_MaxDD": float(f0_dev["Rel_MaxDD"]),
        },
        "dev_metrics_f6": {
            "RankIC": float(f6_dev["RankIC"]),
            "RankICIR_Ann": float(f6_dev["RankICIR_Ann"]),
            "Ann_Excess": float(f6_dev["Ann_Excess"]),
            "IR": float(f6_dev["IR"]),
            "ExPost_Beta": float(f6_dev["ExPost_Beta"]),
            "Rel_MaxDD": float(f6_dev["Rel_MaxDD"]),
        },
        "seq_feature_indices": chosen_seq,
        "stat_feature_indices": chosen_stat,
        "oos_scores_path": str(frozen_npz.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "oos_scores_key": "oos_scores",
        "oos_scores_sha256": _sha256_file(frozen_npz),
        "all_ablation_scores_path": str(scores_npz.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "frozen_alpha_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n=== F0-F6 Ablation & Alpha Freeze Complete ({time.time() - t0:.1f}s) ===")
    print(
        df_sum[df_sum["Subperiod"] == "DEV_9y_2013_2021"][
            ["Variant", "RankIC", "RankICIR_Ann", "Ann_Excess", "IR", "ExPost_Beta", "Rel_MaxDD"]
        ].to_string(index=False)
    )
    print(f"\nDecision: frozen_variant = {chosen_variant} (dRankIC={d_rankic:+.4f}, dIR={d_ir:+.4f}, met={f6_wins})")


if __name__ == "__main__":
    main()
