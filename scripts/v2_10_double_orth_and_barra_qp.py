"""Step V2-10: V2.0 Deep Upgrade — Double Beta/Vol Orthogonalization + Barra-Style Structured Factor QP & High-Convexity Mapping.

Strictly adheres to V2.0 pre-registered DEV (2013-2021) selection discipline:
  - Part 1 (First Scalpel 1A): Retrain TS-CSNet (3 seeds, 2013-2025 rolling + 2025end->2026 holdout)
    using PIT residual forward return targets (regressed on Shenwan L1 + log_float_mv + vol_60d + beta_120d).
  - Part 2 (First Scalpel 1B + Second Scalpel 2A/2B): Controlled ablation matrix across
    A0 (raw-label F0_Full14), A1 (residual-label), and A2 (50/50 blend), comparing:
      * P0 / P2 baselines
      * S1/S2: Within-industry + 75%/100% Beta & Vol signal orthogonalization
      * C1..C4: Minimalist high-convexity linear/exp tilt (drop 25%-30%, cap 3.5x-4.0x)
      * B1..B5: Barra-style structured factor covariance Sigma = B F B^T + D constrained ADMM QP
  - Part 3: Full reporting across DEV (2013-2021), CONFIRM (2022-2025), Full 13y (2013-2025),
    Year 2025, and Untouched Holdout-2026 (2026-01-01..2026-11-23).
"""

from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from tscs_alpha.v2 import (
    V2BacktestResult,
    V2PanelData,
    V2ResearchConfig,
    evaluate_signal_ic_v2,
    get_oos_rebalance_indices_v2,
    load_v2_panel,
    run_v2_backtest,
)
from tscs_alpha.v2.portfolio import (
    compute_base_weights,
    make_qp_weight_fn,
    make_soft_tilt_v2_weight_fn,
)
from tscs_alpha.v2.trainer import (
    _build_model_and_loss,
    _rank_ic,
    _zscore_1d,
    compute_residual_label_matrices,
    extract_cross_section_features,
    run_neural_rolling_v2,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "v2_research" / "t04b_v2_upgrade"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PANEL_13Y = PROJECT_ROOT / "outputs" / "v2_research" / "b_extended" / "panel_extended_2009_2025.npz"
PANEL_2026 = PROJECT_ROOT / "outputs" / "v2_research" / "holdout_2026" / "panel_holdout_2026.npz"
A0_SCORES_13Y = PROJECT_ROOT / "outputs" / "v2_research" / "t03_ablation" / "frozen_alpha_oos_scores.npz"
A0_SCORES_2026 = PROJECT_ROOT / "outputs" / "v2_research" / "t05_validation" / "holdout_2026_oos_scores.npz"


def _compute_slice_metrics(
    dates: np.ndarray,
    nav: np.ndarray,
    bench: np.ndarray,
    start_date: str,
    end_date: str,
) -> Dict[str, float]:
    mask = (dates >= start_date) & (dates <= end_date)
    if int(np.sum(mask)) < 10:
        return {}
    idx = np.where(mask)[0]
    i0 = int(idx[0])
    s0 = float(nav[i0 - 1]) if i0 > 0 else 1.0
    b0 = float(bench[i0 - 1]) if i0 > 0 else 1.0
    n_s = nav[idx] / s0
    b_s = bench[idx] / b0
    prev_n = np.concatenate([[1.0], n_s[:-1]])
    prev_b = np.concatenate([[1.0], b_s[:-1]])
    r_s = n_s / prev_n - 1.0
    r_b = b_s / prev_b - 1.0
    r_ex = r_s - r_b

    n_days = len(idx)
    n_yr = n_days / 242.0
    ex_curve = n_s / b_s
    ann_ret = float(n_s[-1] ** (1.0 / n_yr) - 1.0)
    ann_geo_ex = float(ex_curve[-1] ** (1.0 / n_yr) - 1.0)
    ann_arith_ex = float(np.mean(r_ex) * 242.0)
    te = float(np.std(r_ex, ddof=1) * np.sqrt(242.0))
    ir = float(ann_arith_ex / (te + 1e-12))
    beta = float(np.cov(r_s, r_b, ddof=1)[0, 1] / (np.var(r_b, ddof=1) + 1e-12))
    ex_peak = np.maximum.accumulate(ex_curve)
    rel_mdd = float(np.min(ex_curve / np.maximum(ex_peak, 1e-12) - 1.0))
    return {
        "Ann_Ret": ann_ret,
        "Ann_Excess": ann_geo_ex,
        "Total_Excess": float(ex_curve[-1] - 1.0),
        "Ann_Arith_Excess": ann_arith_ex,
        "TE": te,
        "IR": ir,
        "Beta": beta,
        "Rel_MaxDD": rel_mdd,
    }


def _train_2025end_and_infer_2026(
    panel_13y: V2PanelData,
    panel_26: V2PanelData,
    cfg: V2ResearchConfig,
) -> np.ndarray:
    """Train 3-seed TS-CSNet on 2023-2025 with cfg.target_mode, infer strictly forward on 2026."""
    sig = np.asarray(panel_13y.signal_dates, dtype="<U10")
    end = np.asarray(panel_13y.label_end_dates, dtype="<U10")
    cand_mask = (sig >= "2023-01-01") & (end != "") & (end < "2026-01-01") & (panel_13y.label_valid.sum(axis=1) >= 50)
    cand_idx = np.where(cand_mask)[0]
    n_val = min(cfg.val_weeks, max(12, len(cand_idx) // 4))
    val_idx = cand_idx[-n_val:]
    first_val_sig = str(sig[val_idx[0]])
    train_idx = np.array([k for k in cand_idx if str(end[k]) < first_val_sig], dtype=np.int64)

    custom_y_rank = None
    custom_y_val = None
    if cfg.target_mode == "residual_ind_mv_vol_beta":
        custom_y_val, custom_y_rank = compute_residual_label_matrices(panel_13y, include_beta=True)

    target_mat = custom_y_rank if custom_y_rank is not None else panel_13y.y_rank
    val_mat = custom_y_val if custom_y_val is not None else panel_13y.y_raw

    train_batches = []
    for k in train_idx:
        vis = panel_13y.valid_mask[k]
        lbl_sub = panel_13y.label_valid[k, vis] & np.isfinite(target_mat[k, vis])
        if int(np.sum(lbl_sub)) < 20:
            continue
        xs, xst, xt = extract_cross_section_features(panel_13y, int(k), vis, cfg)
        train_batches.append((
            torch.from_numpy(xs),
            torch.from_numpy(xst),
            torch.from_numpy(xt),
            torch.from_numpy(target_mat[k, vis][lbl_sub]),
            torch.from_numpy(lbl_sub),
        ))

    val_batches = []
    for k in val_idx:
        vis = panel_13y.valid_mask[k]
        lbl_sub = panel_13y.label_valid[k, vis] & np.isfinite(val_mat[k, vis])
        if int(np.sum(lbl_sub)) < 20:
            continue
        xs, xst, xt = extract_cross_section_features(panel_13y, int(k), vis, cfg)
        val_batches.append((
            torch.from_numpy(xs),
            torch.from_numpy(xst),
            torch.from_numpy(xt),
            val_mat[k, vis][lbl_sub],
            lbl_sub,
        ))

    sig26 = np.asarray(panel_26.signal_dates, dtype="<U10")
    test26_idx = np.where(np.char.startswith(sig26, "2026-"))[0]
    n_s26, m26 = panel_26.valid_mask.shape
    seed_preds: Dict[int, List[np.ndarray]] = {}

    torch.set_num_threads(1)
    for seed in cfg.seeds:
        torch.manual_seed(seed + 2026)
        rng = np.random.default_rng(seed + 2026)
        model, loss_fn = _build_model_and_loss("M5_TSCSNet", cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.1)
        best_ic, best_st, no_imp = -1e9, copy.deepcopy(model.state_dict()), 0
        accum = max(1, cfg.grad_accum_dates)
        for _ep in range(cfg.epochs):
            model.train()
            order = rng.permutation(len(train_batches))
            opt.zero_grad()
            sc = 0
            for pos, i_b in enumerate(order):
                x_s, x_st, x_t, y_t, lbl_t = train_batches[int(i_b)]
                pred = model(x_s, x_st, x_t)
                loss = loss_fn(pred[lbl_t], y_t) / accum
                loss.backward()
                sc += 1
                if sc == accum or pos == len(order) - 1:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    opt.step()
                    opt.zero_grad()
                    sc = 0
            sched.step()
            model.eval()
            vics = []
            with torch.no_grad():
                for x_s, x_st, x_t, y_v, lbl_np in val_batches:
                    p_np = model(x_s, x_st, x_t).numpy()[lbl_np]
                    vics.append(_rank_ic(p_np, y_v))
            m_ic = float(np.mean(vics))
            if m_ic > best_ic + 1e-4:
                best_ic, best_st, no_imp = m_ic, copy.deepcopy(model.state_dict()), 0
            else:
                no_imp += 1
                if no_imp >= cfg.patience:
                    break
        model.load_state_dict(best_st)
        model.eval()
        with torch.no_grad():
            for k in test26_idx:
                m = panel_26.valid_mask[k]
                xs, xst, xt = extract_cross_section_features(panel_26, int(k), m, cfg)
                p = model(torch.from_numpy(xs), torch.from_numpy(xst), torch.from_numpy(xt)).numpy()
                seed_preds.setdefault(int(k), []).append(_zscore_1d(p))

    oos26 = np.full((n_s26, m26), np.nan, dtype=np.float32)
    for k in test26_idx:
        m = panel_26.valid_mask[k]
        oos26[k, m] = _zscore_1d(np.mean(np.stack(seed_preds[int(k)], axis=0), axis=0))
    return oos26


def _portfolio_diagnostics(panel: V2PanelData, bt: V2BacktestResult, cfg: V2ResearchConfig) -> Dict[str, float]:
    """Compute average Active Share, Max Industry Deviation, Avg Holdings & Avg Turnover."""
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)
    act_shares, max_ind_devs, holdings = [], [], []
    for k, w_dict in zip(rebal_indices, bt.rebal_weights):
        vm = panel.valid_mask[k]
        slots = np.where(vm)[0]
        if len(slots) == 0:
            continue
        wb_full = compute_base_weights(panel, int(k), vm, method="raw_float_mv_cap2", float_mv_cap=0.02)
        wb = wb_full[slots]
        sids = panel.member_idx[k, slots]
        w = np.array([float(w_dict.get(int(s), 0.0)) for s in sids], dtype=np.float64)
        ws = float(w.sum())
        if ws > 1e-8:
            w /= ws
        holdings.append(int(np.sum(w > 1e-6)))
        act_shares.append(float(0.5 * np.sum(np.abs(w - wb))))
        ind = panel.industry_id[k, slots]
        m_dev = 0.0
        for u in np.unique(ind):
            if u < 0:
                continue
            grp = ind == u
            m_dev = max(m_dev, abs(float(w[grp].sum() - wb[grp].sum())))
        max_ind_devs.append(m_dev)
    return {
        "Avg_Holdings": float(np.mean(holdings)) if holdings else 0.0,
        "Active_Share": float(np.mean(act_shares)) if act_shares else 0.0,
        "Avg_Max_Ind_Dev": float(np.mean(max_ind_devs)) if max_ind_devs else 0.0,
        "Ann_Turnover": float(bt.metrics.get("Ann_OneWay_Turnover", 0.0)),
    }


def _build_blend_scores(a0: np.ndarray, a1: np.ndarray, valid_mask: np.ndarray, w1: float = 0.5) -> np.ndarray:
    out = np.full_like(a0, np.nan, dtype=np.float32)
    for k in range(a0.shape[0]):
        m = valid_mask[k] & np.isfinite(a0[k]) & np.isfinite(a1[k])
        if int(np.sum(m)) >= 10:
            v = (1.0 - w1) * a0[k, m] + w1 * a1[k, m]
            out[k, m] = _zscore_1d(v)
    return out


def main() -> None:
    t_all = time.time()
    print("=== Loading 13y Extended & 2026 Holdout Panels ===", flush=True)
    panel_13y = load_v2_panel(PANEL_13Y)
    panel_26 = load_v2_panel(PANEL_2026)

    cfg_13y = V2ResearchConfig(
        version_tag="V2-Upgrade",
        cache_path=PANEL_13Y,
        output_dir=OUT_DIR,
        test_years=tuple(range(2013, 2026)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
        target_mode="residual_ind_mv_vol_beta",
    )
    cfg_26 = replace(cfg_13y, cache_path=PANEL_2026, test_years=(2026,))

    # 1. Load A0 (frozen raw-label F0_Full14)
    a0_13y = np.load(A0_SCORES_13Y)["oos_scores"]
    a0_26_local = OUT_DIR / "a0_oos_scores_2026.npz"
    if A0_SCORES_2026.exists():
        a0_26 = np.load(A0_SCORES_2026)["oos_scores"]
    elif a0_26_local.exists():
        print("Loading cached A0 2025end->2026 scores...", flush=True)
        a0_26 = np.load(a0_26_local)["oos_scores"]
    else:
        print("Training A0 2025end->2026 scores...", flush=True)
        a0_26 = _train_2025end_and_infer_2026(panel_13y, panel_26, replace(cfg_13y, target_mode="raw"))
        np.savez_compressed(a0_26_local, oos_scores=a0_26)

    # 2. Train or load A1 (First Scalpel 1A: residual-label TS-CSNet 13y + 2026)
    a1_path_13y = OUT_DIR / "res_label_oos_scores_13y.npz"
    a1_path_26 = OUT_DIR / "res_label_oos_scores_2026.npz"
    if a1_path_13y.exists():
        print("Loading cached A1 (residual-label) 13y scores...", flush=True)
        a1_13y = np.load(a1_path_13y)["oos_scores"]
    else:
        print("=== Part 1A: Rolling 13y Retrain of TS-CSNet on PIT Residual Labels (Ind+MV+Vol+Beta) ===", flush=True)
        res_a1 = run_neural_rolling_v2("M5_TSCSNet", panel_13y, cfg_13y, verbose=True, max_workers=4)
        a1_13y = res_a1.oos_scores
        np.savez_compressed(a1_path_13y, oos_scores=a1_13y)
        (OUT_DIR / "res_label_train_meta.json").write_text(
            json.dumps(
                {
                    "target_mode": cfg_13y.target_mode,
                    "num_params": res_a1.num_params,
                    "elapsed_sec": round(res_a1.elapsed_seconds, 2),
                    "yearly_val_res_ic": {str(k): round(v, 5) for k, v in res_a1.yearly_val_ic.items()},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"A1 13y retrain finished in {res_a1.elapsed_seconds:.1f}s", flush=True)

    if a1_path_26.exists():
        a1_26 = np.load(a1_path_26)["oos_scores"]
    else:
        print("=== Part 1A-Holdout: Training 2025end Residual-Label TS-CSNet -> 2026 ===", flush=True)
        a1_26 = _train_2025end_and_infer_2026(panel_13y, panel_26, cfg_13y)
        np.savez_compressed(a1_path_26, oos_scores=a1_26)

    # Blend A2 = 50% A0 + 50% A1
    a2_13y = _build_blend_scores(a0_13y, a1_13y, panel_13y.valid_mask, w1=0.5)
    a2_26 = _build_blend_scores(a0_26, a1_26, panel_26.valid_mask, w1=0.5)

    # Signal IC comparison on raw forward returns AND residual forward returns
    rebal_13y = get_oos_rebalance_indices_v2(panel_13y, cfg_13y)
    rebal_dev = [k for k in rebal_13y if str(panel_13y.signal_dates[k]) <= "2021-12-31"]
    rebal_conf = [k for k in rebal_13y if str(panel_13y.signal_dates[k]) >= "2022-01-01"]
    rebal_26_all = get_oos_rebalance_indices_v2(panel_26, cfg_26)
    rebal_26_untouched = [k for k in rebal_26_all if str(panel_26.signal_dates[k]) <= "2026-11-23"]

    print("\n=== Signal-Level Raw RankIC Comparison ===", flush=True)
    signal_rows = []
    for s_name, s13, s26 in [("A0_RawLabel", a0_13y, a0_26), ("A1_ResLabel", a1_13y, a1_26), ("A2_Blend50", a2_13y, a2_26)]:
        ic_full = evaluate_signal_ic_v2(panel_13y, s13, rebal_13y)
        ic_dev = evaluate_signal_ic_v2(panel_13y, s13, rebal_dev)
        ic_conf = evaluate_signal_ic_v2(panel_13y, s13, rebal_conf)
        ic_26 = evaluate_signal_ic_v2(panel_26, s26, rebal_26_untouched)
        row = {
            "Signal": s_name,
            "Full13y_RankIC": ic_full["RankIC"],
            "Full13y_ICIR": ic_full["RankICIR_Ann"],
            "DEV_RankIC": ic_dev["RankIC"],
            "DEV_ICIR": ic_dev["RankICIR_Ann"],
            "CONFIRM_RankIC": ic_conf["RankIC"],
            "CONFIRM_ICIR": ic_conf["RankICIR_Ann"],
            "Holdout26_RankIC": ic_26["RankIC"],
            "Holdout26_ICIR": ic_26["RankICIR_Ann"],
        }
        signal_rows.append(row)
        print(
            f"  {s_name:12s} | 13y IC={row['Full13y_RankIC']*100:.2f}% (ICIR {row['Full13y_ICIR']:.2f}) "
            f"| DEV={row['DEV_RankIC']*100:.2f}% | CONF={row['CONFIRM_RankIC']*100:.2f}% "
            f"| 26_Unt={row['Holdout26_RankIC']*100:.2f}%",
            flush=True,
        )
    pd.DataFrame(signal_rows).to_csv(OUT_DIR / "signal_ic_comparison.csv", index=False)

    # 3. Portfolio Ablation Matrix (Scalpel 1B + Scalpel 2A Barra QP + Scalpel 2B High-Convexity)
    signals_map = {
        "A0": (a0_13y, a0_26),
        "A1": (a1_13y, a1_26),
        "A2": (a2_13y, a2_26),
    }

    def make_specs() -> List[Tuple[str, str, str, Any]]:
        specs: List[Tuple[str, str, str, Any]] = []
        # Baseline controls
        specs.append(("A0_P0_OrigSoftTilt", "A0", "Baseline", lambda sc, c: make_soft_tilt_v2_weight_fn(sc, c, base_method="legacy_exp", score_std_mode="global")))
        specs.append(("A0_P2_IndStd_SoftTilt", "A0", "Baseline_V2", lambda sc, c: make_soft_tilt_v2_weight_fn(sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry")))
        specs.append(("A1_P2_IndStd_SoftTilt", "A1", "Scalpel1A_ResLabel", lambda sc, c: make_soft_tilt_v2_weight_fn(sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry")))
        specs.append(("A2_P2_IndStd_SoftTilt", "A2", "Scalpel1A_Blend", lambda sc, c: make_soft_tilt_v2_weight_fn(sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry")))

        # Scalpel 1B: Style orthogonalization on P2
        for s_tag in ("A0", "A1", "A2"):
            specs.append((f"{s_tag}_S1_Orth75_SoftTilt", s_tag, "Scalpel1B_Orth", lambda sc, c: make_soft_tilt_v2_weight_fn(sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry", orth_strength=0.75)))
            specs.append((f"{s_tag}_S2_Orth100_SoftTilt", s_tag, "Scalpel1B_Orth", lambda sc, c: make_soft_tilt_v2_weight_fn(sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry", orth_strength=1.00)))

        # Scalpel 2B: Minimalist High-Convexity Linear & Exp Tilt on Orthogonalized Signal
        for s_tag in ("A0", "A1", "A2"):
            specs.append((
                f"{s_tag}_C1_LinDrop25_Cap35_Orth75",
                s_tag,
                "Scalpel2B_Convex",
                lambda sc, c: make_soft_tilt_v2_weight_fn(
                    sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
                    orth_strength=0.75, tilt_mode="linear", gamma=1.4, cap_mult=3.5,
                    tail_drop_pct=0.25, max_stock_weight=0.025, apply_max_cap=True, ind_dev_cap=0.015,
                ),
            ))
            specs.append((
                f"{s_tag}_C2_LinDrop30_Cap40_Orth100",
                s_tag,
                "Scalpel2B_Convex",
                lambda sc, c: make_soft_tilt_v2_weight_fn(
                    sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
                    orth_strength=1.00, tilt_mode="linear", gamma=1.6, cap_mult=4.0,
                    tail_drop_pct=0.30, max_stock_weight=0.025, apply_max_cap=True, ind_dev_cap=0.015,
                ),
            ))
            specs.append((
                f"{s_tag}_C3_ExpDrop25_B10_Orth75",
                s_tag,
                "Scalpel2B_Convex",
                lambda sc, c: make_soft_tilt_v2_weight_fn(
                    sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
                    orth_strength=0.75, tilt_mode="exp", gamma=1.0, cap_mult=4.0,
                    tail_drop_pct=0.25, max_stock_weight=0.025, apply_max_cap=True, ind_dev_cap=0.015,
                ),
            ))
            specs.append((
                f"{s_tag}_C4_ExpDrop30_B12_Orth100",
                s_tag,
                "Scalpel2B_Convex",
                lambda sc, c: make_soft_tilt_v2_weight_fn(
                    sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
                    orth_strength=1.00, tilt_mode="exp", gamma=1.2, cap_mult=4.0,
                    tail_drop_pct=0.30, max_stock_weight=0.025, apply_max_cap=True, ind_dev_cap=0.015,
                ),
            ))

        # Scalpel 2A: Barra-Style Structured Factor Risk Model QP (Sigma = B F B^T + D)
        for s_tag in ("A0", "A1", "A2"):
            specs.append((
                f"{s_tag}_B1_BarraQP_lam2_kap002_Orth75",
                s_tag,
                "Scalpel2A_BarraQP",
                lambda sc, c: make_qp_weight_fn(
                    sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
                    cov_mode="structured_barra", orth_strength=0.75,
                    lam=2.0, kappa=0.02, active_stock_cap=0.015, max_stock_weight=0.025,
                    ind_dev_cap=0.010, beta_bounds=(0.97, 1.03),
                ),
            ))
            specs.append((
                f"{s_tag}_B2_BarraQP_lam4_kap002_Orth75",
                s_tag,
                "Scalpel2A_BarraQP",
                lambda sc, c: make_qp_weight_fn(
                    sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
                    cov_mode="structured_barra", orth_strength=0.75,
                    lam=4.0, kappa=0.02, active_stock_cap=0.015, max_stock_weight=0.025,
                    ind_dev_cap=0.010, beta_bounds=(0.97, 1.03),
                ),
            ))
            specs.append((
                f"{s_tag}_B3_BarraQP_lam8_kap003_Orth100",
                s_tag,
                "Scalpel2A_BarraQP",
                lambda sc, c: make_qp_weight_fn(
                    sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
                    cov_mode="structured_barra", orth_strength=1.00,
                    lam=8.0, kappa=0.03, active_stock_cap=0.015, max_stock_weight=0.025,
                    ind_dev_cap=0.010, beta_bounds=(0.97, 1.03),
                ),
            ))
        for s_tag in ("A0", "A1"):
            specs.append((
                f"{s_tag}_B4_BarraQP_lam4_kap002_NoOrth",
                s_tag,
                "Scalpel2A_BarraQP",
                lambda sc, c: make_qp_weight_fn(
                    sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
                    cov_mode="structured_barra", orth_strength=0.0,
                    lam=4.0, kappa=0.02, active_stock_cap=0.015, max_stock_weight=0.025,
                    ind_dev_cap=0.010, beta_bounds=(0.97, 1.03),
                ),
            ))
            specs.append((
                f"{s_tag}_B5_BarraQP_lam2_kap002_NoOrth",
                s_tag,
                "Scalpel2A_BarraQP",
                lambda sc, c: make_qp_weight_fn(
                    sc, c, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
                    cov_mode="structured_barra", orth_strength=0.0,
                    lam=2.0, kappa=0.02, active_stock_cap=0.015, max_stock_weight=0.025,
                    ind_dev_cap=0.010, beta_bounds=(0.97, 1.03),
                ),
            ))
        return specs

    specs = make_specs()
    print(f"\n=== Running {len(specs)} Controlled Portfolio Experiments (13y + 2026 Holdout) ===", flush=True)
    rows: List[Dict[str, Any]] = []
    for idx_e, (name, s_tag, grp, fn_builder) in enumerate(specs, 1):
        t0 = time.time()
        sc13, sc26 = signals_map[s_tag]
        wfn13 = fn_builder(sc13, cfg_13y)
        bt13 = run_v2_backtest(name, panel_13y, wfn13, cfg_13y)
        diag = _portfolio_diagnostics(panel_13y, bt13, cfg_13y)

        dates13 = np.asarray(bt13.dates, dtype="<U10")
        m_dev = _compute_slice_metrics(dates13, bt13.nav, bt13.bench_nav, "2013-01-01", "2021-12-31")
        m_conf = _compute_slice_metrics(dates13, bt13.nav, bt13.bench_nav, "2022-01-01", "2025-12-31")
        m_full = _compute_slice_metrics(dates13, bt13.nav, bt13.bench_nav, "2013-01-01", "2025-12-31")
        m_2025 = _compute_slice_metrics(dates13, bt13.nav, bt13.bench_nav, "2025-01-01", "2025-12-31")

        # 2026 Untouched Holdout (2026-01-01..2026-11-23)
        wfn26 = fn_builder(sc26, cfg_26)
        bt26 = run_v2_backtest(name + "_26", panel_26, wfn26, cfg_26)
        dates26 = np.asarray(bt26.dates, dtype="<U10")
        m_26 = _compute_slice_metrics(dates26, bt26.nav, bt26.bench_nav, "2026-01-01", "2026-11-23")

        rec = {
            "Variant": name,
            "Signal": s_tag,
            "Group": grp,
            "DEV_Excess": m_dev["Ann_Excess"],
            "DEV_IR": m_dev["IR"],
            "DEV_TE": m_dev["TE"],
            "DEV_Beta": m_dev["Beta"],
            "DEV_RelDD": m_dev["Rel_MaxDD"],
            "Full13y_Excess": m_full["Ann_Excess"],
            "Full13y_ArithEx": m_full["Ann_Arith_Excess"],
            "Full13y_IR": m_full["IR"],
            "Full13y_TE": m_full["TE"],
            "Full13y_Beta": m_full["Beta"],
            "Full13y_RelDD": m_full["Rel_MaxDD"],
            "CONFIRM_Excess": m_conf["Ann_Excess"],
            "CONFIRM_IR": m_conf["IR"],
            "CONFIRM_Beta": m_conf["Beta"],
            "Y2025_Excess": m_2025["Total_Excess"],
            "Y2025_Beta": m_2025["Beta"],
            "H26_Unt_Excess": m_26["Total_Excess"],
            "H26_Unt_IR": m_26["IR"],
            "H26_Unt_Beta": m_26["Beta"],
            "H26_Unt_RelDD": m_26["Rel_MaxDD"],
            **diag,
            "Elapsed_s": round(time.time() - t0, 1),
        }
        rows.append(rec)
        print(
            f"  [{idx_e:02d}/{len(specs)}] {name:34s} | "
            f"DEV: Ex={rec['DEV_Excess']*100:+5.2f}% IR={rec['DEV_IR']:.3f} DD={rec['DEV_RelDD']*100:+6.2f}% β={rec['DEV_Beta']:.2f} | "
            f"13y: Ex={rec['Full13y_Excess']*100:+5.2f}% IR={rec['Full13y_IR']:.3f} DD={rec['Full13y_RelDD']*100:+6.2f}% β={rec['Full13y_Beta']:.2f} | "
            f"25={rec['Y2025_Excess']*100:+5.2f}% (β={rec['Y2025_Beta']:.2f}) | "
            f"26U: IR={rec['H26_Unt_IR']:.2f} β={rec['H26_Unt_Beta']:.2f} | AS={rec['Active_Share']*100:.0f}% H={rec['Avg_Holdings']:.0f} T={rec['Ann_Turnover']:.2f}x",
            flush=True,
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "v2_upgrade_experiments.csv", index=False)
    print("\n=== Top 10 Variants Ranked Strictly by DEV_IR ===", flush=True)
    cols_show = [
        "Variant", "DEV_Excess", "DEV_IR", "DEV_RelDD", "Full13y_Excess", "Full13y_IR",
        "Full13y_Beta", "Full13y_RelDD", "Y2025_Excess", "H26_Unt_IR", "Active_Share", "Avg_Holdings", "Ann_Turnover"
    ]
    print(res_df.sort_values("DEV_IR", ascending=False).head(12)[cols_show].to_string(index=False), flush=True)
    print(f"\nTotal runtime: {time.time() - t_all:.1f}s -> saved to {OUT_DIR / 'v2_upgrade_experiments.csv'}", flush=True)


if __name__ == "__main__":
    main()
