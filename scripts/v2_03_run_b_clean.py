"""Step V2-03: Run B-Clean Verification on 2014-2025 Data (ExecOnly vs Full Retrain).

Saves all outputs under outputs/v2_research/b_clean/ without modifying any legacy
or V1.0 paper trading files.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.config import ExperimentConfig
from tscs_alpha.dataset import load_panel as load_legacy_panel
from tscs_alpha.models import GRUScorer, MLPScorer, TSCSNet, count_parameters
from tscs_alpha.v2 import (
    V2PanelData,
    V2ResearchConfig,
    build_v2_panel,
    evaluate_signal_ic_v2,
    get_oos_rebalance_indices_v2,
    make_equal_weight_fn,
    make_soft_tilt_weight_fn,
    run_neural_rolling_v2,
    run_ridge_rolling_v2,
    run_v2_backtest,
)


def _align_legacy_scores_to_v2(
    legacy_scores: np.ndarray,
    legacy_cfg: ExperimentConfig,
    v2_panel: V2PanelData,
) -> np.ndarray:
    """Safely map frozen B-Legacy (K, M) scores by exact (signal_date, stock_code)."""
    leg_panel = load_legacy_panel(legacy_cfg)
    sig_to_lk = {str(d): i for i, d in enumerate(leg_panel.signal_dates)}
    out = np.full_like(v2_panel.y_raw, np.nan, dtype=np.float32)

    for k, d_str in enumerate(v2_panel.signal_dates):
        lk = sig_to_lk.get(str(d_str))
        if lk is None:
            continue
        code_to_score: Dict[str, float] = {}
        for m in range(leg_panel.member_idx.shape[1]):
            sid = int(leg_panel.member_idx[lk, m])
            if sid >= 0 and np.isfinite(legacy_scores[lk, m]):
                code_to_score[str(leg_panel.stock_codes[sid])] = float(legacy_scores[lk, m])
        for m in range(v2_panel.member_idx.shape[1]):
            sid = int(v2_panel.member_idx[k, m])
            if sid >= 0:
                code = str(v2_panel.stock_codes[sid])
                if code in code_to_score:
                    out[k, m] = code_to_score[code]
    return out


def _b0_row_v2(b0_nav: np.ndarray) -> Dict[str, float | str]:
    n_years = len(b0_nav) / 242.0
    b0_ext = np.concatenate([[1.0], b0_nav])
    b0_ret = b0_ext[1:] / b0_ext[:-1] - 1.0
    b0_ann = float(b0_nav[-1] ** (1.0 / n_years) - 1.0)
    b0_vol = float(np.std(b0_ret, ddof=1) * np.sqrt(242.0))
    b0_peak = np.maximum.accumulate(b0_nav)
    b0_mdd = float((b0_nav / b0_peak - 1.0).min())
    return {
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
        "Avg_Holdings": 500.0,
        "Avg_Cash_Ratio": 0.0,
        "Avg_Unfilled_Buy_Ratio": 0.0,
        "Avg_Locked_Sell_Ratio": 0.0,
        "Train_Sec": 0.0,
    }


def _row_from_bt(
    model_name: str,
    n_params: int,
    ic: Optional[Dict[str, float]],
    bt,
    bt_20,
    train_sec: float,
) -> Dict[str, float | str]:
    m = bt.metrics
    d = bt.diagnostics
    return {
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
        "Stress20bp_Ann_Excess": bt_20.metrics["Ann_Excess"],
        "Stress20bp_IR": bt_20.metrics["IR"],
        "Avg_Holdings": d["Avg_Holdings"],
        "Avg_Cash_Ratio": d["Avg_Cash_Ratio"],
        "Avg_Unfilled_Buy_Ratio": d["Avg_Unfilled_Buy_Ratio"],
        "Avg_Locked_Sell_Ratio": d["Avg_Locked_Sell_Ratio"],
        "Train_Sec": round(train_sec, 1),
    }


def main() -> None:
    t_start = time.time()
    cfg = V2ResearchConfig()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    print("[V2-03] Building/loading clean PIT V2 panel on 2014-2025 raw data...")
    panel = build_v2_panel(cfg, force_rebuild=False)
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)
    print(
        f"Loaded V2 panel: K={len(panel.signal_dates)} weeks, D={len(panel.cal_dates)} days, "
        f"S={len(panel.stock_codes)} stocks, OOS biweekly={len(rebal_indices)}"
    )

    # Equal-weight benchmark
    bt_ew = run_v2_backtest("B1_CSI500_EW", panel, make_equal_weight_fn(), cfg)
    bt_ew_20 = run_v2_backtest("B1_CSI500_EW", panel, make_equal_weight_fn(), cfg, flat_single_side_fee=cfg.stress_single_side_fee)

    # 1. B-Clean-ExecOnly: Frozen B-Legacy OOS scores evaluated on clean execution engine
    legacy_cfg = ExperimentConfig()
    frozen_dir = cfg.project_root / "outputs" / "v2_research" / "frozen_legacy"
    saved_leg = np.load(frozen_dir / "oos_scores.npz")
    leg_sum_df = pd.read_csv(frozen_dir / "ablation_summary.csv")

    exec_only_rows = [_b0_row_v2(bt_ew.bench_nav), _row_from_bt("B1_CSI500_EW", 0, None, bt_ew, bt_ew_20, 0.0)]
    for m_name in cfg.model_names:
        aligned_s = _align_legacy_scores_to_v2(saved_leg[m_name], legacy_cfg, panel)
        ic = evaluate_signal_ic_v2(panel, aligned_s, rebal_indices, top_k=cfg.top_k)
        bt = run_v2_backtest(m_name, panel, make_soft_tilt_weight_fn(aligned_s, cfg), cfg)
        bt20 = run_v2_backtest(m_name, panel, make_soft_tilt_weight_fn(aligned_s, cfg), cfg, flat_single_side_fee=cfg.stress_single_side_fee)
        n_p = int(leg_sum_df.loc[leg_sum_df["Model"] == m_name, "Params"].iloc[0])
        exec_only_rows.append(_row_from_bt(m_name, n_p, ic, bt, bt20, 0.0))

    exec_only_df = pd.DataFrame(exec_only_rows)
    exec_only_df.to_csv(cfg.output_dir / "b_clean_exec_only_summary.csv", index=False)

    # 2. B-Clean-Full: Retrain all 5 models under clean PIT + separated attention mask + strict < purge gap
    full_rows = [_b0_row_v2(bt_ew.bench_nav), _row_from_bt("B1_CSI500_EW", 0, None, bt_ew, bt_ew_20, 0.0)]
    full_scores: Dict[str, np.ndarray] = {}
    val_ic_json: Dict[str, Dict[str, float]] = {}
    yearly_frames = [bt_ew.yearly_table.assign(Model="B1_CSI500_EW")]
    gate_hist: Dict[str, float] = {}

    for m_name in cfg.model_names:
        print(f"\n--- [B-Clean-Full] Running {m_name} ---", flush=True)
        if m_name == "M1_Ridge":
            res = run_ridge_rolling_v2(panel, cfg, train_only_fit=False)
            # Also audit train-only Ridge to isolate train+val budget difference
            res_tr = run_ridge_rolling_v2(panel, cfg, train_only_fit=True)
            ic_tr = evaluate_signal_ic_v2(panel, res_tr.oos_scores, rebal_indices, top_k=cfg.top_k)
            bt_tr = run_v2_backtest("M1_Ridge_TrainOnly", panel, make_soft_tilt_weight_fn(res_tr.oos_scores, cfg), cfg)
            bt_tr20 = run_v2_backtest("M1_Ridge_TrainOnly", panel, make_soft_tilt_weight_fn(res_tr.oos_scores, cfg), cfg, flat_single_side_fee=cfg.stress_single_side_fee)
            full_scores["M1_Ridge_TrainOnly"] = res_tr.oos_scores
        else:
            res = run_neural_rolling_v2(m_name, panel, cfg, verbose=True)
            if m_name == "M5_TSCSNet":
                gate_hist = res.gate_history

        full_scores[m_name] = res.oos_scores
        val_ic_json[m_name] = {str(k): v for k, v in res.yearly_val_ic.items()}
        ic = evaluate_signal_ic_v2(panel, res.oos_scores, rebal_indices, top_k=cfg.top_k)
        bt = run_v2_backtest(m_name, panel, make_soft_tilt_weight_fn(res.oos_scores, cfg), cfg)
        bt20 = run_v2_backtest(m_name, panel, make_soft_tilt_weight_fn(res.oos_scores, cfg), cfg, flat_single_side_fee=cfg.stress_single_side_fee)
        full_rows.append(_row_from_bt(m_name, res.num_params, ic, bt, bt20, res.elapsed_seconds))
        yearly_frames.append(bt.yearly_table.assign(Model=m_name))

        if m_name == "M1_Ridge":
            full_rows.append(_row_from_bt("M1_Ridge_TrainOnly", res_tr.num_params, ic_tr, bt_tr, bt_tr20, res_tr.elapsed_seconds))
            yearly_frames.append(bt_tr.yearly_table.assign(Model="M1_Ridge_TrainOnly"))

    full_df = pd.DataFrame(full_rows)
    full_df.to_csv(cfg.output_dir / "b_clean_summary.csv", index=False)
    pd.concat(yearly_frames, ignore_index=True).to_csv(cfg.output_dir / "b_clean_yearly.csv", index=False)
    np.savez_compressed(cfg.output_dir / "oos_scores_b_clean.npz", **full_scores)
    (cfg.output_dir / "yearly_val_ic_b_clean.json").write_text(json.dumps(val_ic_json, indent=2), encoding="utf-8")
    if gate_hist:
        pd.DataFrame(list(gate_hist.items()), columns=["signal_date", "gate_temporal_weight"]).to_csv(
            cfg.output_dir / "tscsnet_gate_history_b_clean.csv", index=False
        )

    # 3. Side-by-side comparison table (B-Legacy vs B-Clean-ExecOnly vs B-Clean-Full)
    comp_rows = []
    for m_name in ["B1_CSI500_EW", *cfg.model_names]:
        r_leg = leg_sum_df[leg_sum_df["Model"] == m_name].iloc[0]
        r_ex = exec_only_df[exec_only_df["Model"] == m_name].iloc[0]
        r_fl = full_df[full_df["Model"] == m_name].iloc[0]
        for ver, r in [("B-Legacy", r_leg), ("B-Clean-ExecOnly", r_ex), ("B-Clean-Full", r_fl)]:
            comp_rows.append({
                "Model": m_name,
                "Version": ver,
                "RankIC": r["RankIC"],
                "RankICIR_Ann": r["RankICIR_Ann"],
                "Ann_Return": r["Ann_Return"],
                "Ann_Excess": r["Ann_Excess"],
                "IR": r["IR"],
                "Rel_MaxDD": r["Rel_MaxDD"],
                "ExPost_Beta": r["ExPost_Beta"] if "ExPost_Beta" in r else np.nan,
                "Ann_OneWay_Turnover": r["Ann_OneWay_Turnover"],
            })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(cfg.output_dir / "b_legacy_vs_b_clean_comparison.csv", index=False)

    manifest = {
        "version_tag": "B-Clean",
        "elapsed_seconds": round(time.time() - t_start, 2),
        "panel_cache": str(cfg.cache_path),
        "test_years": list(cfg.test_years),
        "rebal_periods": int(len(rebal_indices)),
    }
    (cfg.output_dir / "b_clean_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n=== B-Clean Verification Complete ({time.time() - t_start:.1f}s) ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
