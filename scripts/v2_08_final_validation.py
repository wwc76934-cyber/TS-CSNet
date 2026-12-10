"""Step V2-08: TS-T05 Final Validation, Holdout-2026, Regimes, Stress/Capacity, Robustness & Brinson Attribution."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
from dataclasses import replace
from datetime import datetime
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
import torch

from tscs_alpha.v2 import (
    V2BacktestResult,
    V2PanelData,
    V2ResearchConfig,
    evaluate_signal_ic_v2,
    get_oos_rebalance_indices_v2,
    load_v2_panel,
    make_equal_weight_fn,
    run_v2_backtest,
)
from tscs_alpha.v2.factors import block_bootstrap_ci, newey_west_tstat
from tscs_alpha.v2.portfolio import (
    compute_base_weights,
    make_qp_weight_fn,
    make_soft_tilt_v2_weight_fn,
)
from tscs_alpha.v2.trainer import (
    _build_model_and_loss,
    _init_worker_v2,
    _rank_ic,
    _worker_train_job_v2,
    _zscore_1d,
    compute_rolling_splits_v2,
    extract_cross_section_features,
)


def _compute_curve_metrics(
    dates: np.ndarray,
    nav: np.ndarray,
    bench: np.ndarray,
    base_nav: Optional[float] = None,
    base_bench: Optional[float] = None,
) -> Dict[str, float]:
    """Compute exact standardized performance metrics on any contiguous daily curve slice."""
    n_days = len(dates)
    if n_days < 5:
        return {}
    s0 = float(nav[0]) if base_nav is None else float(base_nav)
    bs0 = float(bench[0]) if base_bench is None else float(base_bench)
    n_s = nav / s0
    b_s = bench / bs0
    prev_n = np.concatenate([[1.0], n_s[:-1]])
    prev_b = np.concatenate([[1.0], b_s[:-1]])
    r_s = n_s / prev_n - 1.0
    r_b = b_s / prev_b - 1.0
    r_ex = r_s - r_b

    n_yr = n_days / 242.0
    ex_curve = n_s / b_s
    ann_ret = float(n_s[-1] ** (1.0 / n_yr) - 1.0)
    b_ann_ret = float(b_s[-1] ** (1.0 / n_yr) - 1.0)
    ann_geo_ex = float(ex_curve[-1] ** (1.0 / n_yr) - 1.0)
    ann_arith_ex = float(np.mean(r_ex) * 242.0)
    te = float(np.std(r_ex, ddof=1) * np.sqrt(242.0))
    ir = float(ann_arith_ex / (te + 1e-12))
    beta = float(np.cov(r_s, r_b, ddof=1)[0, 1] / (np.var(r_b, ddof=1) + 1e-12)) if n_days > 3 else float("nan")
    vol = float(np.std(r_s, ddof=1) * np.sqrt(242.0))
    sharpe = float(ann_ret / (vol + 1e-12))
    peak = np.maximum.accumulate(n_s)
    mdd = float(np.min(n_s / np.maximum(peak, 1e-12) - 1.0))
    ex_peak = np.maximum.accumulate(ex_curve)
    rel_mdd = float(np.min(ex_curve / np.maximum(ex_peak, 1e-12) - 1.0))
    return {
        "Days": int(n_days),
        "Total_Ret": float(n_s[-1] - 1.0),
        "Bench_Total_Ret": float(b_s[-1] - 1.0),
        "Total_Excess_Geo": float(ex_curve[-1] - 1.0),
        "Ann_Return": ann_ret,
        "Bench_Ann_Return": b_ann_ret,
        "Ann_Excess": ann_geo_ex,
        "Ann_Arith_Excess": ann_arith_ex,
        "TE": te,
        "IR": ir,
        "ExPost_Beta": beta,
        "Sharpe": sharpe,
        "MaxDD": mdd,
        "Rel_MaxDD": rel_mdd,
    }


def make_candidate_weight_fn(
    candidate_name: str,
    oos_scores: np.ndarray,
    cfg: V2ResearchConfig,
    beta_lb: int = 120,
    diag_log: Optional[List[Dict[str, Any]]] = None,
):
    """Instantiate exact WeightFn corresponding to TS-T04 frozen V2-Candidate."""
    n = candidate_name
    if n == "P0_OrigSoftTilt":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="legacy_exp", score_std_mode="global")
    if n == "P1_BaseFloatMVCap2":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", score_std_mode="global")
    if n == "P2_IndStd_SoftTilt":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", score_std_mode="within_industry")
    if n == "P2_EMA03":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", score_std_mode="within_industry", ema_alpha=0.3)
    if n == "P2_EMA07":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", score_std_mode="within_industry", ema_alpha=0.7)
    if n == "P2_Gamma075":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", score_std_mode="within_industry", gamma=0.75)
    if n == "P2_Gamma125":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", score_std_mode="within_industry", gamma=1.25)
    if n == "P2_NoTailDrop":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", score_std_mode="within_industry", min_mult=0.10)
    if n == "P3a_IndCap3pct":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", ind_dev_cap=0.03)
    if n == "P3b_IndCap2pct":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", ind_dev_cap=0.02)
    if n == "P3c_IndCap1pct":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", ind_dev_cap=0.01)
    if n == "P4a_BetaGe092":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", beta_bounds=(0.92, 1.15), beta_lookback=beta_lb)
    if n == "P4b_Beta092_108":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", beta_bounds=(0.92, 1.08), beta_lookback=beta_lb)
    if n == "P4c_Beta095_105":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", beta_bounds=(0.95, 1.05), beta_lookback=beta_lb)
    if n == "P5_Ind2pct_Beta092_108":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=beta_lb)
    if n == "P5b_IndStd_Ind2_Beta092_108":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", score_std_mode="within_industry", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=beta_lb)
    if n.startswith("P6_QP_"):
        ind_std = "IndStd" in n
        parts = n.replace("IndStd_", "").split("_")
        lam = float(parts[2].replace("lam", ""))
        kap = float(parts[3].replace("kap", ""))
        return make_qp_weight_fn(
            oos_scores,
            cfg,
            score_std_mode="within_industry" if ind_std else "global",
            lam=lam,
            kappa=kap,
            ind_dev_cap=0.02,
            beta_bounds=(0.92, 1.08),
            beta_lookback=beta_lb,
            diag_log=diag_log,
        )
    if n == "D1_P5_NoTailDrop":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=beta_lb, min_mult=0.10)
    if n == "D2_P5_TailDrop30pct":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=beta_lb, tail_drop_pct=0.30)
    if n == "D3_P5_NoEMA":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=beta_lb, ema_alpha=1.0)
    if n == "D4_P5_StrongEMA03":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=beta_lb, ema_alpha=0.3)
    if n == "D5_P5_Monthly4w":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=beta_lb, rebalance_stride=2)
    if n == "D6_P5_Gamma150":
        return make_soft_tilt_v2_weight_fn(oos_scores, cfg, base_method="raw_float_mv_cap2", ind_dev_cap=0.02, beta_bounds=(0.92, 1.08), beta_lookback=beta_lb, gamma=1.50)
    raise ValueError(f"Unsupported candidate name: {candidate_name}")


def _score_holdout_2026(
    panel_ext: V2PanelData,
    panel_holdout: V2PanelData,
    cfg: V2ResearchConfig,
    ckpt_path: Path,
) -> np.ndarray:
    """Train end-of-2025 3-seed TSCSNet strictly <= 2025-12-31 and score 2026 holdout panel."""
    if ckpt_path.exists():
        data = np.load(ckpt_path)
        return data["oos_scores"]

    sig_ext = np.asarray(panel_ext.signal_dates, dtype="<U10")
    end_ext = np.asarray(panel_ext.label_end_dates, dtype="<U10")
    cand_mask = (sig_ext >= "2023-01-01") & (end_ext != "") & (end_ext < "2026-01-01") & (panel_ext.label_valid.sum(axis=1) >= 50)
    cand_idx = np.where(cand_mask)[0]
    n_val = min(cfg.val_weeks, max(12, len(cand_idx) // 4))
    val_idx = cand_idx[-n_val:]
    first_val_sig = str(sig_ext[val_idx[0]])
    train_idx = np.array([k for k in cand_idx if str(end_ext[k]) < first_val_sig], dtype=np.int64)

    sig_ho = np.asarray(panel_holdout.signal_dates, dtype="<U10")
    ho_2026_idx = np.where(np.char.startswith(sig_ho, "2026-"))[0]
    k_ho, m_ho = panel_holdout.member_idx.shape
    accum_scores = np.zeros((k_ho, m_ho), dtype=np.float64)
    counts = np.zeros((k_ho, m_ho), dtype=np.int32)

    torch.set_num_threads(2)
    for seed in cfg.seeds:
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(int(seed))
        model, loss_fn = _build_model_and_loss("M5_TSCSNet", cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.1)

        train_batches = []
        for k in train_idx:
            vis = panel_ext.valid_mask[k]
            lbl = panel_ext.label_valid[k, vis]
            xs, xst, xt = extract_cross_section_features(panel_ext, int(k), vis, cfg)
            train_batches.append((
                torch.from_numpy(xs),
                torch.from_numpy(xst),
                torch.from_numpy(xt),
                torch.from_numpy(panel_ext.y_rank[k, vis][lbl]),
                torch.from_numpy(lbl),
            ))

        val_batches = []
        for k in val_idx:
            vis = panel_ext.valid_mask[k]
            lbl = panel_ext.label_valid[k, vis]
            xs, xst, xt = extract_cross_section_features(panel_ext, int(k), vis, cfg)
            val_batches.append((
                torch.from_numpy(xs),
                torch.from_numpy(xst),
                torch.from_numpy(xt),
                panel_ext.y_raw[k, vis][lbl],
                lbl,
            ))

        best_ic = -1e9
        best_state = copy.deepcopy(model.state_dict())
        no_imp = 0
        accum = max(1, cfg.grad_accum_dates)
        for _ep in range(cfg.epochs):
            model.train()
            order = rng.permutation(len(train_batches))
            optimizer.zero_grad()
            sc = 0
            for pos, i_b in enumerate(order):
                xs, xst, xt, yt, lb = train_batches[int(i_b)]
                pred = model(xs, xst, xt)
                loss = loss_fn(pred[lb], yt) / accum
                loss.backward()
                sc += 1
                if sc == accum or pos == len(order) - 1:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    optimizer.step()
                    optimizer.zero_grad()
                    sc = 0
            scheduler.step()
            model.eval()
            ics = []
            with torch.no_grad():
                for xs, xst, xt, yraw, lb in val_batches:
                    p = model(xs, xst, xt).numpy()[lb]
                    ics.append(_rank_ic(p, yraw))
            mic = float(np.mean(ics))
            if mic > best_ic + 1e-4:
                best_ic = mic
                best_state = copy.deepcopy(model.state_dict())
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= cfg.patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            for k in ho_2026_idx:
                vis = panel_holdout.valid_mask[k]
                if not np.any(vis):
                    continue
                xs, xst, xt = extract_cross_section_features(panel_holdout, int(k), vis, cfg)
                pred = model(torch.from_numpy(xs), torch.from_numpy(xst), torch.from_numpy(xt)).numpy()
                accum_scores[k, vis] += _zscore_1d(pred)
                counts[k, vis] += 1

    oos = np.full((k_ho, m_ho), np.nan, dtype=np.float32)
    ok = counts > 0
    oos[ok] = (accum_scores[ok] / counts[ok]).astype(np.float32)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ckpt_path, oos_scores=oos)
    return oos


def _score_single_seeds_13y(
    panel: V2PanelData,
    cfg: V2ResearchConfig,
    ckpt_path: Path,
) -> Dict[int, np.ndarray]:
    """Train/load per-seed OOS score matrices in parallel (ProcessPoolExecutor) for seed stability."""
    if ckpt_path.exists():
        z = np.load(ckpt_path)
        return {int(s): z[f"seed_{s}"] for s in cfg.seeds}
    k_len, m_len = panel.member_idx.shape
    per_seed: Dict[int, np.ndarray] = {int(s): np.full((k_len, m_len), np.nan, dtype=np.float32) for s in cfg.seeds}
    jobs = [("M5_TSCSNet", int(yr), int(seed), cfg) for yr in cfg.test_years for seed in cfg.seeds]

    with ProcessPoolExecutor(
        max_workers=6,
        initializer=_init_worker_v2,
        initargs=(str(cfg.cache_path),),
    ) as pool:
        for _yr, seed, preds, _gates, _val_ic, _n_params in pool.map(_worker_train_job_v2, jobs):
            for k, arr in preds.items():
                m = panel.valid_mask[k]
                per_seed[int(seed)][k, m] = arr

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ckpt_path, **{f"seed_{s}": arr for s, arr in per_seed.items()})
    return per_seed


def _regime_and_episode_tables(
    bt_p0: V2BacktestResult,
    bt_v2: V2BacktestResult,
    panel: V2PanelData,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Classify days strictly ex-ante (using trailing H00905 up to t-1) and evaluate market regimes & historical episodes."""
    dates = np.asarray(bt_p0.dates, dtype="<U10")
    cal_str = np.asarray(panel.cal_dates, dtype="<U10")
    d2i = {str(d): i for i, d in enumerate(cal_str)}

    # Trailing ex-ante 60d return & 20d vol strictly ending at d - 1
    r_60_prev = np.zeros(len(dates), dtype=np.float64)
    vol_20_prev = np.zeros(len(dates), dtype=np.float64)
    bx = panel.bench_h00905.astype(np.float64)
    for i, d_str in enumerate(dates):
        idx = d2i[str(d_str)]
        t_end = max(1, idx - 1)
        t_60 = max(0, t_end - 60)
        r_60_prev[i] = bx[t_end] / bx[t_60] - 1.0
        t_20 = max(1, t_end - 20)
        sub_b = bx[t_20 - 1 : t_end + 1]
        rb = sub_b[1:] / sub_b[:-1] - 1.0
        vol_20_prev[i] = float(np.std(rb, ddof=1) * np.sqrt(252.0)) if len(rb) > 5 else 0.20

    r_p0 = np.diff(np.concatenate([[1.0], bt_p0.nav])) / np.concatenate([[1.0], bt_p0.nav[:-1]])
    r_v2 = np.diff(np.concatenate([[1.0], bt_v2.nav])) / np.concatenate([[1.0], bt_v2.nav[:-1]])
    r_b = np.diff(np.concatenate([[1.0], bt_p0.bench_nav])) / np.concatenate([[1.0], bt_p0.bench_nav[:-1]])

    regimes = {
        "Bull_Mkt (Trail60d > +5%)": r_60_prev > 0.05,
        "Bear_Mkt (Trail60d < -5%)": r_60_prev < -0.05,
        "Sideways (|Trail60d| <= 5%)": np.abs(r_60_prev) <= 0.05,
        "HighVol (Trail20d > 22%)": vol_20_prev > 0.22,
        "LowVol (Trail20d <= 22%)": vol_20_prev <= 0.22,
    }

    reg_rows = []
    for rname, m in regimes.items():
        n_d = int(np.sum(m))
        if n_d < 10:
            continue
        for vname, rs in (("P0_OrigSoftTilt", r_p0), ("V2_Candidate", r_v2)):
            rex = rs[m] - r_b[m]
            ann_ex = float(np.mean(rex) * 242.0)
            te = float(np.std(rex, ddof=1) * np.sqrt(242.0))
            ir = float(ann_ex / (te + 1e-12))
            beta = float(np.cov(rs[m], r_b[m], ddof=1)[0, 1] / (np.var(r_b[m], ddof=1) + 1e-12))
            reg_rows.append({
                "Regime": rname,
                "Days": n_d,
                "Variant": vname,
                "Bench_Ann_Arith": float(np.mean(r_b[m]) * 242.0),
                "Ann_Arith_Excess": ann_ex,
                "TE": te,
                "IR": ir,
                "ExPost_Beta": beta,
                "Day_WinRate_vs_Bench": float(np.mean(rex > 0)),
            })

    episodes = [
        ("2014-2015_Leverage_Bull", "2014-07-01", "2015-06-12"),
        ("2015-2016_Crash_and_Shock", "2015-06-15", "2016-02-29"),
        ("2018_Bear_Market", "2018-01-02", "2018-12-28"),
        ("2019-2020_Recovery_Rebound", "2019-01-02", "2020-12-31"),
        ("2022-2024_Volatile_Chop", "2022-01-04", "2024-12-31"),
        ("2025_Tech_Growth_Rally", "2025-01-02", "2025-12-31"),
    ]
    ep_rows = []
    for ename, d0, d1 in episodes:
        m = (dates >= d0) & (dates <= d1)
        idx_m = np.where(m)[0]
        if len(idx_m) < 10:
            continue
        i0 = int(idx_m[0])
        for vname, nav_arr in (("P0_OrigSoftTilt", bt_p0.nav), ("V2_Candidate", bt_v2.nav)):
            b_nav = 1.0 if i0 == 0 else float(nav_arr[i0 - 1])
            b_ben = 1.0 if i0 == 0 else float(bt_p0.bench_nav[i0 - 1])
            cm = _compute_curve_metrics(dates[m], nav_arr[m], bt_p0.bench_nav[m], base_nav=b_nav, base_bench=b_ben)
            ep_rows.append({
                "Episode": ename,
                "Start": d0,
                "End": d1,
                "Variant": vname,
                **cm,
            })
    return pd.DataFrame(reg_rows), pd.DataFrame(ep_rows)


def _capacity_analysis(
    panel: V2PanelData,
    rebal_indices: List[int],
    rebal_weights: List[Dict[int, float]],
    variant_name: str,
) -> pd.DataFrame:
    """Estimate liquidity & sqrt-impact cost across AUM levels using PIT trailing_amt_20d."""
    aums = [1e6, 1e7, 5e7, 1e8, 5e8]
    rows = []
    # Collect per-rebalance order deltas against trailing_amt_20d
    for aum in aums:
        gt_1pct = []
        gt_5pct = []
        gt_10pct = []
        max_adv_ratios = []
        est_ann_impact_bps = []
        prev_w: Dict[int, float] = {}
        for k, w_map in zip(rebal_indices, rebal_weights):
            slots = np.where(panel.valid_mask[k])[0]
            sid_to_adv = {}
            for m in slots:
                sid = int(panel.member_idx[k, m])
                adv = float(panel.trailing_amt_20d[k, m])
                if np.isfinite(adv) and adv > 1e4:
                    sid_to_adv[sid] = adv
            all_sids = set(prev_w.keys()) | set(w_map.keys())
            turn_impact = 0.0
            for sid in all_sids:
                dw = abs(float(w_map.get(sid, 0.0)) - float(prev_w.get(sid, 0.0)))
                if dw < 1e-6:
                    continue
                order_rmb = dw * aum
                adv = sid_to_adv.get(sid, np.nan)
                if np.isfinite(adv):
                    ratio = order_rmb / adv
                    gt_1pct.append(ratio > 0.01)
                    gt_5pct.append(ratio > 0.05)
                    gt_10pct.append(ratio > 0.10)
                    max_adv_ratios.append(ratio)
                    # Conservative Almgren-style sqrt-impact proxy: Y=0.35, daily_sigma=2.5%
                    turn_impact += dw * (0.35 * 0.025 * math.sqrt(ratio))
            est_ann_impact_bps.append(turn_impact * 26.0 * 10000.0)
            prev_w = w_map
        rows.append({
            "Variant": variant_name,
            "AUM_RMB_Million": aum / 1e6,
            "Pct_Orders_GT_1pct_ADV": float(np.mean(gt_1pct)) if gt_1pct else 0.0,
            "Pct_Orders_GT_5pct_ADV": float(np.mean(gt_5pct)) if gt_5pct else 0.0,
            "Pct_Orders_GT_10pct_ADV": float(np.mean(gt_10pct)) if gt_10pct else 0.0,
            "P99_Order_ADV_Ratio": float(np.percentile(max_adv_ratios, 99)) if max_adv_ratios else 0.0,
            "Proxy_Ann_Sqrt_Impact_bps": float(np.mean(est_ann_impact_bps)) if est_ann_impact_bps else 0.0,
            "Note": "Approximate ADV & Almgren sqrt-impact proxy; not L2 orderbook simulation",
        })
    return pd.DataFrame(rows)


def _brinson_attribution(
    panel: V2PanelData,
    rebal_indices: List[int],
    rebal_weights: List[Dict[int, float]],
    variant_name: str,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Compute period-by-period Brinson-Fachler attribution vs PIT FloatMV_Cap2 benchmark proxy."""
    ind_names = panel.industry_names
    n_ind = len(ind_names)
    alloc_sum = np.zeros(n_ind, dtype=np.float64)
    sel_sum = np.zeros(n_ind, dtype=np.float64)
    inter_sum = np.zeros(n_ind, dtype=np.float64)
    wp_avg = np.zeros(n_ind, dtype=np.float64)
    wb_avg = np.zeros(n_ind, dtype=np.float64)
    n_periods = 0

    for idx_pos in range(len(rebal_indices) - 1):
        k = rebal_indices[idx_pos]
        k_next = rebal_indices[idx_pos + 1]
        d0 = int(panel.exec_cal_idx[k])
        d1 = int(panel.exec_cal_idx[k_next])
        mask = panel.valid_mask[k]
        slots = np.where(mask)[0]
        if len(slots) == 0:
            continue

        # Benchmark proxy weights over signal-eligible stocks
        elig_mask = panel.valid_mask[k] & panel.sig_eligible[k]
        wb_full = compute_base_weights(panel, k, elig_mask, method="raw_float_mv_cap2", float_mv_cap=0.02)
        wb = wb_full[slots]
        sids = panel.member_idx[k, slots]
        w_map = rebal_weights[idx_pos]
        wp = np.array([float(w_map.get(int(sid), 0.0)) for sid in sids], dtype=np.float64)
        if wp.sum() > 1e-8:
            wp /= wp.sum()
        else:
            continue

        # Open-to-open realized HFQ returns for holdings from exec[k] to exec[k+1]
        o0 = panel.hfq_open[d0, sids].astype(np.float64)
        o1 = panel.hfq_open[d1, sids].astype(np.float64)
        valid_r = np.isfinite(o0) & (o0 > 0) & np.isfinite(o1) & (o1 > 0)
        r_stk = np.where(valid_r, o1 / np.where(valid_r, o0, 1.0) - 1.0, 0.0)
        r_b_tot = float(wb @ r_stk)

        ind_sub = panel.industry_id[k, slots]
        for g in range(n_ind):
            m = ind_sub == g
            wpg = float(wp[m].sum())
            wbg = float(wb[m].sum())
            rpg = float((wp[m] @ r_stk[m]) / wpg) if wpg > 1e-9 else r_b_tot
            rbg = float((wb[m] @ r_stk[m]) / wbg) if wbg > 1e-9 else r_b_tot
            if wpg <= 1e-9 and wbg <= 1e-9:
                continue
            alloc_sum[g] += (wpg - wbg) * (rbg - r_b_tot)
            sel_sum[g] += wbg * (rpg - rbg)
            inter_sum[g] += (wpg - wbg) * (rpg - rbg)
            wp_avg[g] += wpg
            wb_avg[g] += wbg
        n_periods += 1

    scale_ann = 26.0 / max(n_periods, 1)
    ind_rows = []
    for g in range(n_ind):
        if wp_avg[g] + wb_avg[g] < 1e-6:
            continue
        ind_rows.append({
            "Variant": variant_name,
            "Industry": str(ind_names[g]),
            "Avg_Port_Wt": float(wp_avg[g] / max(n_periods, 1)),
            "Avg_Bench_Wt": float(wb_avg[g] / max(n_periods, 1)),
            "Active_Wt": float((wp_avg[g] - wb_avg[g]) / max(n_periods, 1)),
            "Ann_Allocation_Bps": float(alloc_sum[g] * scale_ann * 10000.0),
            "Ann_Selection_Bps": float(sel_sum[g] * scale_ann * 10000.0),
            "Ann_Interaction_Bps": float(inter_sum[g] * scale_ann * 10000.0),
            "Ann_Total_Active_Bps": float((alloc_sum[g] + sel_sum[g] + inter_sum[g]) * scale_ann * 10000.0),
        })
    ind_df = pd.DataFrame(ind_rows).sort_values("Ann_Total_Active_Bps", ascending=False)
    summary = {
        "Variant": variant_name,
        "Periods_Evaluated": n_periods,
        "Ann_Allocation_Pct": float(alloc_sum.sum() * scale_ann),
        "Ann_Selection_Pct": float(sel_sum.sum() * scale_ann),
        "Ann_Interaction_Pct": float(inter_sum.sum() * scale_ann),
        "Ann_Gross_Active_vs_Proxy_Pct": float((alloc_sum.sum() + sel_sum.sum() + inter_sum.sum()) * scale_ann),
    }
    return summary, ind_df


def main() -> None:
    t0 = time.time()
    ext_dir = PROJECT_ROOT / "data" / "v2_extended"
    ho_dir = PROJECT_ROOT / "data" / "v2_holdout_2026"
    b_ext_dir = PROJECT_ROOT / "outputs" / "v2_research" / "b_extended"
    t03_dir = PROJECT_ROOT / "outputs" / "v2_research" / "t03_ablation"
    t04_dir = PROJECT_ROOT / "outputs" / "v2_research" / "t04_portfolio"
    out_dir = PROJECT_ROOT / "outputs" / "v2_research" / "t05_validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    alpha_manifest = json.loads((t03_dir / "frozen_alpha_manifest.json").read_text(encoding="utf-8"))
    cand_manifest = json.loads((t04_dir / "v2_candidate_frozen_config.json").read_text(encoding="utf-8"))

    cand_name = str(cand_manifest["v2_candidate_name"])
    beta_lb = int(cand_manifest.get("beta_lookback_days", 120))
    seq_idx = tuple(alpha_manifest["seq_feature_indices"])
    stat_idx = tuple(alpha_manifest["stat_feature_indices"])
    oos_scores = np.load(PROJECT_ROOT / alpha_manifest["oos_scores_path"])[alpha_manifest["oos_scores_key"]]

    base_cfg = V2ResearchConfig(
        version_tag="TS-T05-Validation",
        source_data_dir=ext_dir,
        industry_map_path=ext_dir / "reference" / "industry_map_pit.parquet",
        cache_path=b_ext_dir / "panel_extended_2009_2025.npz",
        output_dir=out_dir,
        max_signal_date="2025-12-31",
        seq_feature_indices=seq_idx,
        stat_feature_indices=stat_idx,
        test_years=tuple(range(2013, 2026)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )
    panel = load_v2_panel(base_cfg.cache_path)

    print(f"[TS-T05] Frozen Alpha={alpha_manifest['frozen_variant']}, V2-Candidate={cand_name}", flush=True)

    # 1. Lineage Comparison & Full-Period + Subperiod Runs
    subperiods = [
        ("Full_13y_2013_2025", tuple(range(2013, 2026))),
        ("Common_9y_2017_2025", tuple(range(2017, 2026))),
        ("DEV_9y_2013_2021", tuple(range(2013, 2022))),
        ("CONFIRM_4y_2022_2025", (2022, 2023, 2024, 2025)),
    ]
    lineage_rows = []
    bt_p0_full: Optional[V2BacktestResult] = None
    bt_v2_full: Optional[V2BacktestResult] = None
    yearly_frames = []

    for sp_name, sp_years in subperiods:
        sp_cfg = replace(base_cfg, test_years=sp_years)
        rebal_idx = get_oos_rebalance_indices_v2(panel, sp_cfg)
        ic = evaluate_signal_ic_v2(panel, oos_scores, rebal_idx, top_k=sp_cfg.top_k)

        for vlabel, vname in (
            ("B1_CSI500_EW", "EW"),
            ("B_Extended_P0_OrigSoftTilt", "P0_OrigSoftTilt"),
            (f"V2_Candidate ({cand_name})", cand_name),
        ):
            wfn = make_equal_weight_fn() if vname == "EW" else make_candidate_weight_fn(vname, oos_scores, sp_cfg, beta_lb=beta_lb)
            bt = run_v2_backtest(vlabel, panel, wfn, sp_cfg)
            m = bt.metrics
            lineage_rows.append({
                "Subperiod": sp_name,
                "Strategy": vlabel,
                "RankIC": ic["RankIC"] if vname != "EW" else float("nan"),
                "RankICIR_Ann": ic["RankICIR_Ann"] if vname != "EW" else float("nan"),
                "Ann_Return": m["Ann_Return"],
                "Bench_Ann_Return": m["Bench_Ann_Return"],
                "Ann_Excess": m["Ann_Excess"],
                "Ann_Arith_Excess": m["Ann_Arith_Excess"],
                "TE": m["Tracking_Error"],
                "IR": m["IR"],
                "ExPost_Beta": m["ExPost_Beta"],
                "Sharpe": m["Sharpe"],
                "MaxDD": m["MaxDD"],
                "Rel_MaxDD": m["Rel_MaxDD"],
                "Yearly_WinRate": m["Yearly_Excess_WinRate"],
                "Ann_OneWay_Turnover": m["Ann_OneWay_Turnover"],
            })
            if sp_name == "Full_13y_2013_2025":
                yearly_frames.append(bt.yearly_table.assign(Strategy=vlabel))
                if vname == "P0_OrigSoftTilt":
                    bt_p0_full = bt
                elif vname == cand_name:
                    bt_v2_full = bt

    assert bt_p0_full is not None and bt_v2_full is not None

    # Save daily NAV curves for plotting & audit
    pd.DataFrame({
        "date": bt_p0_full.dates,
        "B0_H00905_NAV": bt_p0_full.bench_nav,
        "P0_OrigSoftTilt_NAV": bt_p0_full.nav,
        "V2_Candidate_NAV": bt_v2_full.nav,
        "P0_Excess_NAV": bt_p0_full.excess_nav,
        "V2_Excess_NAV": bt_v2_full.excess_nav,
    }).to_csv(out_dir / "t05_daily_nav_13y.csv", index=False)

    # Append B-Clean 9y reference row from outputs/v2_research/b_clean/b_clean_summary.csv if present
    bclean_p = PROJECT_ROOT / "outputs" / "v2_research" / "b_clean" / "b_clean_summary.csv"
    if bclean_p.exists():
        bc_df = pd.read_csv(bclean_p)
        m5_bc = bc_df[bc_df["Model"] == "M5_TSCSNet"]
        if not m5_bc.empty:
            r = m5_bc.iloc[0]
            lineage_rows.append({
                "Subperiod": "Common_9y_2017_2025 (B-Clean Lookback=3y)",
                "Strategy": "B_Clean_9y_M5",
                "RankIC": float(r["RankIC"]),
                "RankICIR_Ann": float(r["RankICIR_Ann"]),
                "Ann_Return": float(r["Ann_Return"]),
                "Bench_Ann_Return": float(r["Bench_Ann_Return"]),
                "Ann_Excess": float(r["Ann_Excess"]),
                "Ann_Excess_Arith": float(r.get("Ann_Arith_Excess", np.nan)),
                "TE": float(r["Tracking_Error"]),
                "IR": float(r["IR"]),
                "ExPost_Beta": float(r["ExPost_Beta"]),
                "Sharpe": float(r["Sharpe"]),
                "MaxDD": float(r["MaxDD"]),
                "Rel_MaxDD": float(r["Rel_MaxDD"]),
                "Yearly_WinRate": float(r["Yearly_Excess_WinRate"]),
                "Ann_OneWay_Turnover": float(r["Ann_OneWay_Turnover"]),
            })

    pd.DataFrame(lineage_rows).to_csv(out_dir / "t05_lineage_comparison.csv", index=False)
    pd.concat(yearly_frames, ignore_index=True).to_csv(out_dir / "t05_yearly_comparison.csv", index=False)

    # 2. Isolated Holdout 2026 Evaluation (Untouched 2026-01-01..2026-11-23 vs Full 2026-01-01..2026-12-08)
    print("[TS-T05] Evaluating Isolated Holdout 2026...", flush=True)
    panel_ho = load_v2_panel(PROJECT_ROOT / "outputs" / "v2_research" / "holdout_2026" / "panel_holdout_2026.npz")
    cfg_2026 = replace(
        base_cfg,
        source_data_dir=ho_dir,
        industry_map_path=ho_dir / "reference" / "industry_map_pit.parquet",
        max_signal_date="2026-12-08",
        test_years=(2026,),
    )
    ho_scores = _score_holdout_2026(panel, panel_ho, cfg_2026, out_dir / "checkpoints" / "tscsnet_2025end_holdout2026.npz")
    rebal_2026 = get_oos_rebalance_indices_v2(panel_ho, cfg_2026)
    rebal_2026_untouched = [k for k in rebal_2026 if str(panel_ho.signal_dates[k]) <= "2026-11-23" and str(panel_ho.label_end_dates[k]) <= "2026-11-23"]
    ic_ho_untouched = evaluate_signal_ic_v2(panel_ho, ho_scores, rebal_2026_untouched, top_k=cfg_2026.top_k)
    ic_ho_full = evaluate_signal_ic_v2(panel_ho, ho_scores, rebal_2026, top_k=cfg_2026.top_k)

    ho_rows = []
    for vlabel, vname in (
        ("B1_CSI500_EW", "EW"),
        ("P0_OrigSoftTilt", "P0_OrigSoftTilt"),
        (f"V2_Candidate ({cand_name})", cand_name),
    ):
        wfn = make_equal_weight_fn() if vname == "EW" else make_candidate_weight_fn(vname, ho_scores, cfg_2026, beta_lb=beta_lb)
        bt26 = run_v2_backtest(vlabel, panel_ho, wfn, cfg_2026)
        d26 = np.asarray(bt26.dates, dtype="<U10")
        m_un = d26 <= "2026-11-23"
        cm_un = _compute_curve_metrics(d26[m_un], bt26.nav[m_un], bt26.bench_nav[m_un], base_nav=1.0, base_bench=1.0)
        cm_all = _compute_curve_metrics(d26, bt26.nav, bt26.bench_nav, base_nav=1.0, base_bench=1.0)
        ho_rows.append({
            "Window": "Untouched_2026_01_to_1123",
            "Strategy": vlabel,
            "RankIC": ic_ho_untouched["RankIC"] if vname != "EW" else float("nan"),
            "RankICIR_Ann": ic_ho_untouched["RankICIR_Ann"] if vname != "EW" else float("nan"),
            **cm_un,
        })
        ho_rows.append({
            "Window": "Full_YTD_2026_to_1208 (includes V1 overlap from 1124)",
            "Strategy": vlabel,
            "RankIC": ic_ho_full["RankIC"] if vname != "EW" else float("nan"),
            "RankICIR_Ann": ic_ho_full["RankICIR_Ann"] if vname != "EW" else float("nan"),
            "Ann_OneWay_Turnover_Full26": bt26.metrics["Ann_OneWay_Turnover"],
            **cm_all,
        })
    pd.DataFrame(ho_rows).to_csv(out_dir / "t05_holdout_2026_summary.csv", index=False)

    # 3. Regimes & Historical Episodes
    reg_df, ep_df = _regime_and_episode_tables(bt_p0_full, bt_v2_full, panel)
    reg_df.to_csv(out_dir / "t05_regimes.csv", index=False)
    ep_df.to_csv(out_dir / "t05_episodes.csv", index=False)

    # 4. Cost Stress & Capacity
    print("[TS-T05] Running Cost Stress & Capacity Analysis...", flush=True)
    cost_rows = []
    cost_scenarios = [
        ("0bp_Gross", 0.0),
        ("Legacy_10_20to15bp", None),
        ("Flat_10bp", 0.0010),
        ("Flat_20bp", 0.0020),
        ("Flat_30bp", 0.0030),
        ("Flat_50bp", 0.0050),
    ]
    for cname, fee in cost_scenarios:
        for vlabel, vname in (("P0_OrigSoftTilt", "P0_OrigSoftTilt"), ("V2_Candidate", cand_name)):
            wfn = make_candidate_weight_fn(vname, oos_scores, base_cfg, beta_lb=beta_lb)
            bt_c = run_v2_backtest(f"{vlabel}_{cname}", panel, wfn, base_cfg, flat_single_side_fee=fee)
            m = bt_c.metrics
            cost_rows.append({
                "Cost_Scenario": cname,
                "Single_Side_Fee": fee if fee is not None else -1.0,
                "Variant": vlabel,
                "Ann_Return": m["Ann_Return"],
                "Ann_Excess": m["Ann_Excess"],
                "Ann_Arith_Excess": m["Ann_Arith_Excess"],
                "IR": m["IR"],
                "Rel_MaxDD": m["Rel_MaxDD"],
                "Ann_OneWay_Turnover": m["Ann_OneWay_Turnover"],
            })
    pd.DataFrame(cost_rows).to_csv(out_dir / "t05_cost_stress.csv", index=False)

    rebal_13y = get_oos_rebalance_indices_v2(panel, base_cfg)
    cap_df = pd.concat([
        _capacity_analysis(panel, rebal_13y, bt_p0_full.rebal_weights, "P0_OrigSoftTilt"),
        _capacity_analysis(panel, rebal_13y, bt_v2_full.rebal_weights, f"V2_Candidate ({cand_name})"),
    ], ignore_index=True)
    cap_df.to_csv(out_dir / "t05_capacity_proxy.csv", index=False)

    # 5. Statistical Robustness: Block Bootstrap + HAC Paired Tests + Deflated IR Note + Seed & Neighborhood Sensitivity
    print("[TS-T05] Running Block Bootstrap, Seed Stability & Neighborhood Sensitivity...", flush=True)
    r_p0 = np.diff(np.concatenate([[1.0], bt_p0_full.nav])) / np.concatenate([[1.0], bt_p0_full.nav[:-1]])
    r_v2 = np.diff(np.concatenate([[1.0], bt_v2_full.nav])) / np.concatenate([[1.0], bt_v2_full.nav[:-1]])
    r_b = np.diff(np.concatenate([[1.0], bt_p0_full.bench_nav])) / np.concatenate([[1.0], bt_p0_full.bench_nav[:-1]])

    ex_p0 = r_p0 - r_b
    ex_v2 = r_v2 - r_b
    diff_v2_p0 = r_v2 - r_p0

    # Group daily active returns into 10-day non-overlapping blocks for clean block bootstrap
    def _to_blocks(x: np.ndarray, blk: int = 10) -> np.ndarray:
        n_b = len(x) // blk
        return x[: n_b * blk].reshape(n_b, blk).sum(axis=1)

    b_ex_p0 = _to_blocks(ex_p0, 10)
    b_ex_v2 = _to_blocks(ex_v2, 10)
    b_diff = _to_blocks(diff_v2_p0, 10)

    rob_rows = []
    for label, blk_series, daily_series in (
        ("P0_OrigSoftTilt_Active_vs_B0", b_ex_p0, ex_p0),
        ("V2_Candidate_Active_vs_B0", b_ex_v2, ex_v2),
        ("Paired_Diff_V2_minus_P0", b_diff, diff_v2_p0),
    ):
        mean_hac, se_hac, t_hac, p_hac = newey_west_tstat(daily_series * 242.0, max_lag=10)
        bs = block_bootstrap_ci(blk_series, block_len=4, n_boot=3000, seed=42, ann_periods=24.2)
        # Deflated IR / Sharpe approximation across 26 portfolio configurations tested in TS-T04
        obs_ir = float((daily_series.mean() * 242.0) / (daily_series.std(ddof=1) * np.sqrt(242.0) + 1e-12))
        n_yr = len(daily_series) / 242.0
        # Bailey-Lopez de Prado threshold SR0 approximation with Var(IR_trials) ~= 0.08^2 across correlated rules on fixed alpha
        n_trials = 26
        sr_std = 0.08
        z_max = (1.0 - 0.5772) * norm.ppf(1.0 - 1.0 / n_trials) + 0.5772 * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        sr0 = sr_std * z_max
        deflated_prob = float(norm.cdf((obs_ir - sr0) * math.sqrt(n_yr)))
        rob_rows.append({
            "Series": label,
            "Ann_Arith_Pct": mean_hac,
            "HAC_t": t_hac,
            "HAC_p": p_hac,
            "Bootstrap_Mean": float(bs["mean"] * 24.2),
            "Bootstrap_CI_Low": float(bs["mean_ci95_lo"] * 24.2),
            "Bootstrap_CI_High": float(bs["mean_ci95_hi"] * 24.2),
            "Bootstrap_IR_Ann": float(bs["ir_ann"]),
            "Bootstrap_IR_CI_Low": float(bs["ir_ci95_lo"]),
            "Bootstrap_IR_CI_High": float(bs["ir_ci95_hi"]),
            "Observed_IR": obs_ir,
            "Deflated_Prob_N26": deflated_prob,
        })
    pd.DataFrame(rob_rows).to_csv(out_dir / "t05_robustness.csv", index=False)

    # Seed stability & Parameter sensitivity
    per_seed = _score_single_seeds_13y(panel, base_cfg, out_dir / "checkpoints" / "m5_single_seeds_13y.npz")
    seed_rows = []
    for s_key, s_scores in per_seed.items():
        ic_s = evaluate_signal_ic_v2(panel, s_scores, rebal_13y, top_k=base_cfg.top_k)
        for vlabel, vname in (("P0_OrigSoftTilt", "P0_OrigSoftTilt"), ("V2_Candidate", cand_name)):
            wfn = make_candidate_weight_fn(vname, s_scores, base_cfg, beta_lb=beta_lb)
            bt_s = run_v2_backtest(f"{vlabel}_seed{s_key}", panel, wfn, base_cfg)
            m = bt_s.metrics
            seed_rows.append({
                "Seed": s_key,
                "Variant": vlabel,
                "RankIC": ic_s["RankIC"],
                "Ann_Excess": m["Ann_Excess"],
                "IR": m["IR"],
                "ExPost_Beta": m["ExPost_Beta"],
                "Rel_MaxDD": m["Rel_MaxDD"],
            })
    pd.DataFrame(seed_rows).to_csv(out_dir / "t05_seed_stability.csv", index=False)

    # Parameter neighborhood sensitivity around chosen architecture
    sens_specs = [
        ("V2_Base_Selected", cand_name),
        ("P2_EMA_030", "P2_EMA03"),
        ("P2_EMA_070", "P2_EMA07"),
        ("P2_Gamma_075", "P2_Gamma075"),
        ("P2_Gamma_125", "P2_Gamma125"),
        ("P2_NoTailDrop", "P2_NoTailDrop"),
        ("P3b_IndCap2pct", "P3b_IndCap2pct"),
        ("P5b_IndStd_Ind2_Beta092_108", "P5b_IndStd_Ind2_Beta092_108"),
    ]
    sens_rows = []
    for s_label, s_vname in sens_specs:
        wfn = make_candidate_weight_fn(s_vname, oos_scores, base_cfg, beta_lb=beta_lb)
        bt_sn = run_v2_backtest(s_label, panel, wfn, base_cfg)
        m = bt_sn.metrics
        sens_rows.append({
            "Neighborhood_Variant": s_label,
            "Code_Variant": s_vname,
            "Ann_Excess": m["Ann_Excess"],
            "IR": m["IR"],
            "TE": m["Tracking_Error"],
            "ExPost_Beta": m["ExPost_Beta"],
            "Rel_MaxDD": m["Rel_MaxDD"],
            "Ann_OneWay_Turnover": m["Ann_OneWay_Turnover"],
        })
    pd.DataFrame(sens_rows).to_csv(out_dir / "t05_param_sensitivity.csv", index=False)

    # 6. Brinson-Fachler & CAPM Attribution (P0 vs V2_Candidate)
    print("[TS-T05] Computing Brinson-Fachler & CAPM Attribution...", flush=True)
    bs_p0, bi_p0 = _brinson_attribution(panel, rebal_13y, bt_p0_full.rebal_weights, "P0_OrigSoftTilt")
    bs_v2, bi_v2 = _brinson_attribution(panel, rebal_13y, bt_v2_full.rebal_weights, f"V2_Candidate ({cand_name})")
    pd.DataFrame([bs_p0, bs_v2]).to_csv(out_dir / "t05_brinson_summary.csv", index=False)
    pd.concat([bi_p0, bi_v2], ignore_index=True).to_csv(out_dir / "t05_brinson_industries.csv", index=False)

    capm_rows = []
    up_d = r_b > 0
    dn_d = r_b < 0
    for vlabel, rs in (("P0_OrigSoftTilt", r_p0), (f"V2_Candidate ({cand_name})", r_v2)):
        slope, intercept = np.polyfit(r_b, rs, 1)
        resids = rs - (intercept + slope * r_b)
        r2 = 1.0 - float(np.var(resids) / (np.var(rs) + 1e-12))
        capm_rows.append({
            "Variant": vlabel,
            "CAPM_Alpha_Ann": float(intercept * 242.0),
            "CAPM_Beta": float(slope),
            "CAPM_R2": r2,
            "Up_Day_Ann_Excess": float(np.mean((rs - r_b)[up_d]) * 242.0),
            "Down_Day_Ann_Excess": float(np.mean((rs - r_b)[dn_d]) * 242.0),
            "Up_Capture": float(np.mean(rs[up_d]) / (np.mean(r_b[up_d]) + 1e-12)),
            "Down_Capture": float(np.mean(rs[dn_d]) / (np.mean(r_b[dn_d]) + 1e-12)),
        })
    pd.DataFrame(capm_rows).to_csv(out_dir / "t05_capm_attribution.csv", index=False)

    print(f"\n=== TS-T05 Final Validation Complete ({time.time() - t0:.1f}s) ===")
    print("Lineage (Full_13y / CONFIRM / Untouched_2026) written to outputs/v2_research/t05_validation/")


if __name__ == "__main__":
    main()
