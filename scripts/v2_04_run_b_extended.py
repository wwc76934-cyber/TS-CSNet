"""Step V2-04: Run 13-Year (2013-2025) Long-Horizon Baseline Reproduction (B-Extended).

Supports per-model resumable checkpointing under outputs/v2_research/b_extended/checkpoints/
and produces Full_13y, New_4y (2013-2016), Common_9y (2017-2025), DEV (2013-2021),
and CONFIRM (2022-2025) evaluation tables.
"""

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

from tscs_alpha.models import GRUScorer, MLPScorer, TSCSNet, count_parameters
from tscs_alpha.v2 import (
    V2ModelRunResult,
    V2PanelData,
    V2ResearchConfig,
    evaluate_signal_ic_v2,
    get_oos_rebalance_indices_v2,
    load_v2_panel,
    make_equal_weight_fn,
    make_soft_tilt_weight_fn,
    run_neural_rolling_v2,
    run_ridge_rolling_v2,
    run_v2_backtest,
)


def _param_count_v2(model_name: str, cfg: V2ResearchConfig) -> int:
    sc = len(cfg.seq_features)
    stc = len(cfg.static_features)
    tc = stc + 3 * sc
    if model_name in ("M1_Ridge", "M1_Ridge_TrainOnly"):
        return tc
    if model_name == "M2_MLP_MSE":
        return count_parameters(MLPScorer(in_dim=tc, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout))
    if model_name in ("M3_GRU_MSE", "M4_GRU_ICRank"):
        return count_parameters(GRUScorer(seq_dim=sc, static_dim=stc, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout))
    if model_name == "M5_TSCSNet":
        return count_parameters(TSCSNet(seq_dim=sc, static_dim=stc, hidden_dim=cfg.hidden_dim, num_heads=cfg.num_heads, dropout=cfg.dropout))
    return 0


def _b0_row(b0_nav: np.ndarray, subperiod_name: str) -> Dict[str, float | str]:
    n_years = len(b0_nav) / 242.0
    b0_ext = np.concatenate([[1.0], b0_nav])
    b0_ret = b0_ext[1:] / b0_ext[:-1] - 1.0
    b0_ann = float(b0_nav[-1] ** (1.0 / n_years) - 1.0)
    b0_vol = float(np.std(b0_ret, ddof=1) * np.sqrt(242.0))
    b0_peak = np.maximum.accumulate(b0_nav)
    b0_mdd = float((b0_nav / b0_peak - 1.0).min())
    return {
        "Subperiod": subperiod_name,
        "Model": "B0_CSI500_TR",
        "Params": 0,
        "RankIC": np.nan,
        "RankICIR_Ann": np.nan,
        "RankIC_WinRate": np.nan,
        "Top50_Biweekly_Excess": np.nan,
        "TopMinusBot50_Biweekly": np.nan,
        "Ann_Return": b0_ann,
        "Bench_Ann_Return": b0_ann,
        "Ann_Excess": 0.0,
        "Ann_Arith_Excess": 0.0,
        "Simple_Ret_Diff": 0.0,
        "Tracking_Error": 0.0,
        "IR": 0.0,
        "ExPost_Beta": 1.0,
        "Sharpe": b0_ann / (b0_vol + 1e-12),
        "MaxDD": b0_mdd,
        "Rel_MaxDD": 0.0,
        "Ann_OneWay_Turnover": 0.0,
        "Yearly_Excess_WinRate": np.nan,
        "Stress20bp_Ann_Excess": 0.0,
        "Stress20bp_IR": 0.0,
        "Train_Sec": 0.0,
    }


def _eval_row(
    subperiod_name: str,
    model_name: str,
    n_params: int,
    ic: Optional[Dict[str, float]],
    bt,
    bt20,
    train_sec: float,
) -> Dict[str, float | str]:
    m = bt.metrics
    return {
        "Subperiod": subperiod_name,
        "Model": model_name,
        "Params": n_params,
        "RankIC": ic["RankIC"] if ic else np.nan,
        "RankICIR_Ann": ic["RankICIR_Ann"] if ic else np.nan,
        "RankIC_WinRate": ic["RankIC_WinRate"] if ic else np.nan,
        "Top50_Biweekly_Excess": ic["Top50_Biweekly_Excess"] if ic else np.nan,
        "TopMinusBot50_Biweekly": ic["TopMinusBot50_Biweekly"] if ic else np.nan,
        "Ann_Return": m["Ann_Return"],
        "Bench_Ann_Return": m["Bench_Ann_Return"],
        "Ann_Excess": m["Ann_Excess"],
        "Ann_Arith_Excess": m["Ann_Arith_Excess"],
        "Simple_Ret_Diff": m["Simple_Ret_Diff"],
        "Tracking_Error": m["Tracking_Error"],
        "IR": m["IR"],
        "ExPost_Beta": m["ExPost_Beta"],
        "Sharpe": m["Sharpe"],
        "MaxDD": m["MaxDD"],
        "Rel_MaxDD": m["Rel_MaxDD"],
        "Ann_OneWay_Turnover": m["Ann_OneWay_Turnover"],
        "Yearly_Excess_WinRate": m["Yearly_Excess_WinRate"],
        "Stress20bp_Ann_Excess": bt20.metrics["Ann_Excess"],
        "Stress20bp_IR": bt20.metrics["IR"],
        "Train_Sec": round(train_sec, 1),
    }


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
    out_dir = PROJECT_ROOT / "outputs" / "v2_research" / "b_extended"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = V2ResearchConfig(
        version_tag="B-Extended-13y",
        source_data_dir=ext_dir,
        industry_map_path=ext_dir / "reference" / "industry_map_pit.parquet",
        cache_path=out_dir / "panel_extended_2009_2025.npz",
        output_dir=out_dir,
        max_signal_date="2025-12-31",
        test_years=tuple(range(2013, 2026)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )

    panel = load_v2_panel(cfg.cache_path)
    rebal_13y = get_oos_rebalance_indices_v2(panel, cfg)
    print(f"[B-Extended] Loaded panel: K={len(panel.signal_dates)}, D={len(panel.cal_dates)}, S={len(panel.stock_codes)}, 13y_rebal={len(rebal_13y)}", flush=True)

    results: Dict[str, V2ModelRunResult] = {}
    all_models = ["M1_Ridge", "M1_Ridge_TrainOnly", "M2_MLP_MSE", "M3_GRU_MSE", "M4_GRU_ICRank", "M5_TSCSNet"]

    for m_name in all_models:
        cached = _load_ckpt(ckpt_dir, m_name)
        if cached is not None:
            print(f"--- [B-Extended] Loaded checkpoint for {m_name} ---", flush=True)
            results[m_name] = cached
            continue

        print(f"\n--- [B-Extended] Training {m_name} (2013-2025, 13y) ---", flush=True)
        if m_name == "M1_Ridge":
            res = run_ridge_rolling_v2(panel, cfg, train_only_fit=False)
        elif m_name == "M1_Ridge_TrainOnly":
            res = run_ridge_rolling_v2(panel, cfg, train_only_fit=True)
            res = V2ModelRunResult(
                model_name="M1_Ridge_TrainOnly",
                num_params=res.num_params,
                oos_scores=res.oos_scores,
                gate_history={},
                yearly_val_ic=res.yearly_val_ic,
                elapsed_seconds=res.elapsed_seconds,
            )
        else:
            res = run_neural_rolling_v2(m_name, panel, cfg, verbose=True, max_workers=6)

        _save_ckpt(ckpt_dir, m_name, res)
        results[m_name] = res
        print(f"  Saved checkpoint {m_name} ({res.elapsed_seconds:.1f}s)", flush=True)

    # Save combined OOS scores, val ICs, gate history
    np.savez_compressed(out_dir / "oos_scores_b_extended.npz", **{k: v.oos_scores for k, v in results.items()})
    (out_dir / "yearly_val_ic_b_extended.json").write_text(
        json.dumps({k: {str(yr): val for yr, val in r.yearly_val_ic.items()} for k, r in results.items()}, indent=2),
        encoding="utf-8",
    )
    if results["M5_TSCSNet"].gate_history:
        pd.DataFrame(
            list(results["M5_TSCSNet"].gate_history.items()),
            columns=["signal_date", "gate_temporal_weight"],
        ).to_csv(out_dir / "tscsnet_gate_history_b_extended.csv", index=False)

    # Subperiods evaluation
    subperiods: List[Tuple[str, Tuple[int, ...]]] = [
        ("Full_13y_2013_2025", tuple(range(2013, 2026))),
        ("New_4y_2013_2016", (2013, 2014, 2015, 2016)),
        ("Common_9y_2017_2025", tuple(range(2017, 2026))),
        ("DEV_9y_2013_2021", tuple(range(2013, 2022))),
        ("CONFIRM_4y_2022_2025", (2022, 2023, 2024, 2025)),
    ]

    sub_rows: List[Dict[str, float | str]] = []
    full_13y_rows: List[Dict[str, float | str]] = []
    yearly_frames: List[pd.DataFrame] = []

    for sp_name, sp_years in subperiods:
        sub_cfg = replace(cfg, test_years=sp_years)
        sub_rebal = get_oos_rebalance_indices_v2(panel, sub_cfg)

        bt_ew = run_v2_backtest("B1_CSI500_EW", panel, make_equal_weight_fn(), sub_cfg)
        bt_ew20 = run_v2_backtest("B1_CSI500_EW", panel, make_equal_weight_fn(), sub_cfg, flat_single_side_fee=cfg.stress_single_side_fee)

        r_b0 = _b0_row(bt_ew.bench_nav, sp_name)
        r_ew = _eval_row(sp_name, "B1_CSI500_EW", 0, None, bt_ew, bt_ew20, 0.0)
        sub_rows.extend([r_b0, r_ew])
        if sp_name == "Full_13y_2013_2025":
            full_13y_rows.extend([r_b0, r_ew])
            yearly_frames.append(bt_ew.yearly_table.assign(Model="B1_CSI500_EW"))

        for m_name in all_models:
            res = results[m_name]
            ic = evaluate_signal_ic_v2(panel, res.oos_scores, sub_rebal, top_k=cfg.top_k)
            bt = run_v2_backtest(m_name, panel, make_soft_tilt_weight_fn(res.oos_scores, sub_cfg), sub_cfg)
            bt20 = run_v2_backtest(
                m_name, panel, make_soft_tilt_weight_fn(res.oos_scores, sub_cfg), sub_cfg,
                flat_single_side_fee=cfg.stress_single_side_fee,
            )
            row = _eval_row(sp_name, m_name, _param_count_v2(m_name, cfg), ic, bt, bt20, res.elapsed_seconds)
            sub_rows.append(row)
            if sp_name == "Full_13y_2013_2025":
                full_13y_rows.append(row)
                yearly_frames.append(bt.yearly_table.assign(Model=m_name))

    df_13y = pd.DataFrame(full_13y_rows).drop(columns=["Subperiod"])
    df_sub = pd.DataFrame(sub_rows)
    df_yearly = pd.concat(yearly_frames, ignore_index=True)

    df_13y.to_csv(out_dir / "b_extended_summary_13y.csv", index=False)
    df_sub.to_csv(out_dir / "b_extended_summary_subperiods.csv", index=False)
    df_yearly.to_csv(out_dir / "b_extended_yearly.csv", index=False)

    manifest = {
        "version_tag": "B-Extended-13y",
        "elapsed_seconds": round(time.time() - t0, 2),
        "oos_years": list(cfg.test_years),
        "rebal_periods_13y": int(len(rebal_13y)),
    }
    (out_dir / "b_extended_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n=== B-Extended 13y (2013-2025) Complete ({time.time() - t0:.1f}s) ===")
    print(df_13y[["Model", "RankIC", "RankICIR_Ann", "Ann_Return", "Ann_Excess", "IR", "ExPost_Beta", "Rel_MaxDD", "Ann_OneWay_Turnover", "Yearly_Excess_WinRate"]].to_string(index=False))


if __name__ == "__main__":
    main()
