"""Clean Rolling Trainer for TS-CSNet V2.0 (TS-T02 PIT & Mask Fixes).

Key integrity guarantees:
  1. Strict `<` purge gap: all training and validation labels end strictly BEFORE
     the first signal date of the validation / test fold.
  2. Separated Cross-Sectional Attention visibility vs Label Loss mask:
     During both training and validation, TSCSNet sees the exact same cross-section
     `valid_mask[k]` (all active CSI 500 constituents on signal_date k) as inference;
     only loss computation and RankIC evaluation are restricted to `label_valid[k]`.
  3. Supports clean feature-group ablation via `seq_feature_indices` and `stat_feature_indices`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import copy
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch

from ..losses import CompositeICRankLoss, CrossSectionalMSELoss
from ..models import GRUScorer, MLPScorer, TSCSNet, count_parameters
from .config import V2ResearchConfig
from .panel import V2PanelData, load_v2_panel


@dataclass
class V2ModelRunResult:
    model_name: str
    num_params: int
    oos_scores: np.ndarray          # (K, M) float32; NaN outside OOS test years
    gate_history: Dict[str, float]  # signal_date -> mean gate value
    yearly_val_ic: Dict[int, float] # test_year -> validation RankIC
    elapsed_seconds: float


def compute_rolling_splits_v2(
    panel: V2PanelData,
    test_year: int,
    train_years_window: int,
    val_weeks: int,
    strict_lt: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly purged (train_idx, val_idx, test_idx) schedule indices for test_year."""
    sig = np.asarray(panel.signal_dates, dtype="<U10")
    end = np.asarray(panel.label_end_dates, dtype="<U10")

    test_idx = np.where(np.char.startswith(sig, f"{test_year}-"))[0]
    if len(test_idx) == 0:
        raise ValueError(f"No schedule dates found for test year {test_year}")

    first_test_sig = str(sig[test_idx[0]])
    lookback_start = f"{test_year - train_years_window}-01-01"

    if strict_lt:
        end_ok = (end != "") & (end < first_test_sig)
    else:
        end_ok = (end != "") & (end <= first_test_sig)

    cand_mask = (
        (sig >= lookback_start)
        & end_ok
        & (panel.label_valid.sum(axis=1) >= 50)
    )
    cand_idx = np.where(cand_mask)[0]
    if len(cand_idx) < 25:
        raise ValueError(f"Insufficient candidate samples ({len(cand_idx)}) for test_year={test_year}")

    n_val = min(val_weeks, max(12, len(cand_idx) // 4))
    val_idx = cand_idx[-n_val:]
    first_val_sig = str(sig[val_idx[0]])

    if strict_lt:
        train_idx = np.array([k for k in cand_idx if str(end[k]) < first_val_sig], dtype=np.int64)
    else:
        train_idx = np.array([k for k in cand_idx if str(end[k]) <= first_val_sig], dtype=np.int64)

    if len(train_idx) < 15:
        raise ValueError(f"Insufficient purged train samples ({len(train_idx)}) for test_year={test_year}")

    return train_idx, val_idx, test_idx


def _zscore_1d(x: np.ndarray) -> np.ndarray:
    m = float(np.mean(x))
    s = float(np.std(x))
    if s < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - m) / s).astype(np.float32)


def _rank_ic(pred: np.ndarray, target: np.ndarray) -> float:
    if len(pred) < 10 or np.std(pred) < 1e-10 or np.std(target) < 1e-10:
        return 0.0
    r = spearmanr(pred, target).statistic
    return 0.0 if not np.isfinite(r) else float(r)


def _symmetric_rank_target(vals: np.ndarray) -> np.ndarray:
    """Map finite 1D array to symmetric rank target in [-1, 1] matching panel.y_rank."""
    n = len(vals)
    if n < 2:
        return np.zeros(n, dtype=np.float32)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return (2.0 * ranks / float(n - 1) - 1.0).astype(np.float32)


def compute_residual_label_matrices(
    panel: V2PanelData,
    include_beta: bool = True,
    beta_lookback: int = 120,
    ridge_eps: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute strictly PIT cross-sectional residual targets (y_res_raw, y_res_rank).

    At each schedule date k, regresses winsorized forward return y_raw[k, lbl] on
    strictly PIT date-k exposures: Shenwan L1 industry dummies + log_float_mv + vol_60d
    (+ trailing 120d Vasicek-shrunk Beta when include_beta=True).
    """
    from .portfolio import estimate_pit_stock_betas

    n_sched, max_m = panel.y_raw.shape
    y_res_raw = np.full((n_sched, max_m), np.nan, dtype=np.float32)
    y_res_rank = np.full((n_sched, max_m), np.nan, dtype=np.float32)

    for k in range(n_sched):
        lbl = panel.label_valid[k]
        slots = np.where(lbl)[0]
        n = len(slots)
        if n < 30:
            continue

        y = panel.y_raw[k, slots].astype(np.float64)
        if not np.all(np.isfinite(y)):
            fin = np.isfinite(y)
            if int(np.sum(fin)) < 30:
                continue
            slots = slots[fin]
            y = y[fin]
            n = len(slots)

        lo_q, hi_q = np.percentile(y, [1.0, 99.0])
        y_w = np.clip(y, lo_q, hi_q)

        # Industry dummies (group rare <3 or missing <0 into residual bucket)
        ind = panel.industry_id[k, slots].astype(np.int64)
        uniq, cnts = np.unique(ind, return_counts=True)
        valid_inds = [int(u) for u, c in zip(uniq, cnts) if u >= 0 and c >= 3]
        ind_cols = []
        covered = np.zeros(n, dtype=bool)
        for u in valid_inds:
            col = (ind == u).astype(np.float64)
            ind_cols.append(col)
            covered |= (ind == u)
        if not np.all(covered) or len(ind_cols) == 0:
            ind_cols.append((~covered).astype(np.float64))

        # PIT style controls: log_float_mv (idx 4), vol_60d (idx 6), optional beta_120d
        mv = panel.X_stat[k, slots, 4].astype(np.float64)
        vol = panel.X_stat[k, slots, 6].astype(np.float64)
        mv = np.where(np.isfinite(mv), np.clip(mv, -3.0, 3.0), 0.0)
        vol = np.where(np.isfinite(vol), np.clip(vol, -3.0, 3.0), 0.0)
        mv = (mv - np.mean(mv)) / (np.std(mv) + 1e-8)
        vol = (vol - np.mean(vol)) / (np.std(vol) + 1e-8)

        style_cols = [mv, vol]
        if include_beta:
            b120 = estimate_pit_stock_betas(panel, k, slots, lookback_days=beta_lookback)
            b120 = np.where(np.isfinite(b120), b120, 1.0)
            b120 = (b120 - np.mean(b120)) / (np.std(b120) + 1e-8)
            style_cols.append(np.clip(b120, -3.0, 3.0))

        X = np.column_stack(ind_cols + style_cols)
        p_dim = X.shape[1]
        coef = np.linalg.solve(X.T @ X + ridge_eps * np.eye(p_dim, dtype=np.float64), X.T @ y_w)
        resid = y_w - X @ coef

        y_res_raw[k, slots] = resid.astype(np.float32)
        y_res_rank[k, slots] = _symmetric_rank_target(resid)

    return y_res_raw, y_res_rank


def _effective_dims(cfg: V2ResearchConfig) -> Tuple[int, int, int]:
    seq_c = len(cfg.seq_features) if cfg.seq_feature_indices is None else max(1, len(cfg.seq_feature_indices))
    stat_c = len(cfg.static_features) if cfg.stat_feature_indices is None else max(1, len(cfg.stat_feature_indices))
    tab_c = (
        (len(cfg.static_features) if cfg.stat_feature_indices is None else len(cfg.stat_feature_indices))
        + 3 * (len(cfg.seq_features) if cfg.seq_feature_indices is None else len(cfg.seq_feature_indices))
    )
    return seq_c, stat_c, max(1, tab_c)


def extract_cross_section_features(
    panel: V2PanelData,
    k: int,
    mask: np.ndarray,
    cfg: V2ResearchConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice (X_seq, X_stat, X_tab) cleanly supporting TS-T03 feature-group ablations."""
    if cfg.seq_feature_indices is None and cfg.stat_feature_indices is None:
        return panel.X_seq[k, mask], panel.X_stat[k, mask], panel.X_tab[k, mask]

    n_vis = int(mask.sum())
    t_len = panel.X_seq.shape[2]
    if cfg.seq_feature_indices is None:
        xs = panel.X_seq[k, mask]
        xs_for_tab = xs
    elif len(cfg.seq_feature_indices) == 0:
        xs = np.zeros((n_vis, t_len, 1), dtype=np.float32)
        xs_for_tab = np.zeros((n_vis, t_len, 0), dtype=np.float32)
    else:
        xs = panel.X_seq[k, mask][:, :, list(cfg.seq_feature_indices)]
        xs_for_tab = xs

    if cfg.stat_feature_indices is None:
        xst = panel.X_stat[k, mask]
        xst_for_tab = xst
    elif len(cfg.stat_feature_indices) == 0:
        xst = np.zeros((n_vis, 1), dtype=np.float32)
        xst_for_tab = np.zeros((n_vis, 0), dtype=np.float32)
    else:
        xst = panel.X_stat[k, mask][:, list(cfg.stat_feature_indices)]
        xst_for_tab = xst

    parts = [xst_for_tab]
    if xs_for_tab.shape[2] > 0:
        parts.extend([xs_for_tab.mean(axis=1), xs_for_tab.std(axis=1), xs_for_tab[:, -1, :]])
    xt = np.concatenate(parts, axis=1).astype(np.float32) if sum(p.shape[1] for p in parts) > 0 else np.zeros((n_vis, 1), dtype=np.float32)
    return np.ascontiguousarray(xs), np.ascontiguousarray(xst), np.ascontiguousarray(xt)


def _build_model_and_loss(model_name: str, cfg: V2ResearchConfig) -> Tuple[torch.nn.Module, torch.nn.Module]:
    seq_dim, stat_dim, tab_dim = _effective_dims(cfg)
    if model_name == "M2_MLP_MSE":
        return MLPScorer(in_dim=tab_dim, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout), CrossSectionalMSELoss()
    if model_name == "M3_GRU_MSE":
        return GRUScorer(seq_dim=seq_dim, static_dim=stat_dim, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout), CrossSectionalMSELoss()
    if model_name == "M4_GRU_ICRank":
        return GRUScorer(seq_dim=seq_dim, static_dim=stat_dim, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout), CompositeICRankLoss(ranknet_weight=cfg.ranknet_weight, num_pairs=cfg.ranknet_pairs)
    if model_name == "M5_TSCSNet":
        return TSCSNet(seq_dim=seq_dim, static_dim=stat_dim, hidden_dim=cfg.hidden_dim, num_heads=cfg.num_heads, dropout=cfg.dropout), CompositeICRankLoss(ranknet_weight=cfg.ranknet_weight, num_pairs=cfg.ranknet_pairs)
    raise ValueError(f"Unknown neural model: {model_name}")


def run_ridge_rolling_v2(
    panel: V2PanelData,
    cfg: V2ResearchConfig,
    train_only_fit: Optional[bool] = None,
) -> V2ModelRunResult:
    """Rolling Ridge regression baseline with configurable train-only vs train+val fit budget."""
    t0 = time.time()
    n_sched, max_m = panel.valid_mask.shape
    oos_scores = np.full((n_sched, max_m), np.nan, dtype=np.float32)
    yearly_val_ic: Dict[int, float] = {}
    use_train_only = cfg.ridge_match_neural_budget if train_only_fit is None else bool(train_only_fit)

    _, _, n_feat = _effective_dims(cfg)
    eye = np.eye(n_feat, dtype=np.float64)

    for year in cfg.test_years:
        train_idx, val_idx, test_idx = compute_rolling_splits_v2(
            panel, year, cfg.train_years_window, cfg.val_weeks, strict_lt=cfg.strict_purge_lt
        )
        x_tr_list, y_tr_list = [], []
        for k in train_idx:
            m = panel.label_valid[k]
            _, _, xt = extract_cross_section_features(panel, int(k), m, cfg)
            x_tr_list.append(xt)
            y_tr_list.append(panel.y_norm[k, m])
        X_tr = np.concatenate(x_tr_list, axis=0).astype(np.float64)
        y_tr = np.concatenate(y_tr_list, axis=0).astype(np.float64)
        w_val = np.linalg.solve(X_tr.T @ X_tr + cfg.ridge_alpha * eye, X_tr.T @ y_tr)

        val_ics = []
        for k in val_idx:
            m = panel.label_valid[k]
            _, _, xt = extract_cross_section_features(panel, int(k), m, cfg)
            val_ics.append(_rank_ic(xt @ w_val, panel.y_raw[k, m]))
        yearly_val_ic[year] = float(np.mean(val_ics))

        if use_train_only:
            w_use = w_val
        else:
            x_full_list, y_full_list = [X_tr], [y_tr]
            for k in val_idx:
                m = panel.label_valid[k]
                _, _, xt = extract_cross_section_features(panel, int(k), m, cfg)
                x_full_list.append(xt.astype(np.float64))
                y_full_list.append(panel.y_norm[k, m].astype(np.float64))
            X_full = np.concatenate(x_full_list, axis=0)
            y_full = np.concatenate(y_full_list, axis=0)
            w_use = np.linalg.solve(X_full.T @ X_full + cfg.ridge_alpha * eye, X_full.T @ y_full)

        for k in test_idx:
            m = panel.valid_mask[k]
            _, _, xt = extract_cross_section_features(panel, int(k), m, cfg)
            preds = (xt.astype(np.float64) @ w_use).astype(np.float32)
            oos_scores[k, m] = _zscore_1d(preds)

    return V2ModelRunResult(
        model_name="M1_Ridge",
        num_params=n_feat,
        oos_scores=oos_scores,
        gate_history={},
        yearly_val_ic=yearly_val_ic,
        elapsed_seconds=time.time() - t0,
    )


def _train_single_seed_year_v2(
    model_name: str,
    panel: V2PanelData,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    cfg: V2ResearchConfig,
    seed: int,
    custom_y_rank: Optional[np.ndarray] = None,
    custom_y_val: Optional[np.ndarray] = None,
) -> Tuple[Dict[int, np.ndarray], Dict[str, float], float, int]:
    """Train one neural model using separated attention visibility & label masks."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model, loss_fn = _build_model_and_loss(model_name, cfg)
    n_params = count_parameters(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.1
    )

    use_rank_target = model_name in ("M4_GRU_ICRank", "M5_TSCSNet")
    if custom_y_rank is not None:
        target_mat = custom_y_rank
    else:
        target_mat = panel.y_rank if use_rank_target else panel.y_norm
    val_target_mat = custom_y_val if custom_y_val is not None else panel.y_raw

    train_batches = []
    for k in train_idx:
        vis = panel.valid_mask[k] if cfg.separate_attention_mask else panel.label_valid[k]
        lbl_sub = panel.label_valid[k, vis] & np.isfinite(target_mat[k, vis])
        if int(np.sum(lbl_sub)) < 20:
            continue
        xs, xst, xt = extract_cross_section_features(panel, int(k), vis, cfg)
        train_batches.append((
            torch.from_numpy(xs),
            torch.from_numpy(xst),
            torch.from_numpy(xt),
            torch.from_numpy(target_mat[k, vis][lbl_sub]),
            torch.from_numpy(lbl_sub),
        ))

    val_batches = []
    for k in val_idx:
        vis = panel.valid_mask[k] if cfg.separate_attention_mask else panel.label_valid[k]
        lbl_sub = panel.label_valid[k, vis] & np.isfinite(val_target_mat[k, vis])
        if int(np.sum(lbl_sub)) < 20:
            continue
        xs, xst, xt = extract_cross_section_features(panel, int(k), vis, cfg)
        val_batches.append((
            torch.from_numpy(xs),
            torch.from_numpy(xst),
            torch.from_numpy(xt),
            val_target_mat[k, vis][lbl_sub],
            lbl_sub,
        ))

    best_val_ic = -1e9
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    accum = max(1, cfg.grad_accum_dates)

    for _epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(len(train_batches))
        optimizer.zero_grad()

        step_count = 0
        for pos, idx in enumerate(order):
            x_seq, x_stat, x_tab, y_t, lbl_sub_t = train_batches[int(idx)]
            scores = model(x_seq, x_stat, x_tab)
            loss = loss_fn(scores[lbl_sub_t], y_t) / accum
            loss.backward()
            step_count += 1

            if step_count == accum or pos == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                optimizer.zero_grad()
                step_count = 0

        scheduler.step()

        model.eval()
        val_ics = []
        with torch.no_grad():
            for x_seq, x_stat, x_tab, y_raw_np, lbl_sub_np in val_batches:
                pred = model(x_seq, x_stat, x_tab).numpy()[lbl_sub_np]
                val_ics.append(_rank_ic(pred, y_raw_np))
        mean_val_ic = float(np.mean(val_ics))

        if mean_val_ic > best_val_ic + 1e-4:
            best_val_ic = mean_val_ic
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    test_preds: Dict[int, np.ndarray] = {}
    gate_vals: Dict[str, float] = {}

    with torch.no_grad():
        for k in test_idx:
            m = panel.valid_mask[k]
            xs, xst, xt = extract_cross_section_features(panel, int(k), m, cfg)
            scores_t, gate_mean = model(
                torch.from_numpy(xs),
                torch.from_numpy(xst),
                torch.from_numpy(xt),
                return_gate=True,
            )
            test_preds[int(k)] = _zscore_1d(scores_t.numpy())
            if np.isfinite(gate_mean):
                gate_vals[str(panel.signal_dates[k])] = gate_mean

    return test_preds, gate_vals, best_val_ic, n_params


_WORKER_PANEL_V2: Optional[V2PanelData] = None
_WORKER_CUSTOM_Y_RANK: Optional[np.ndarray] = None
_WORKER_CUSTOM_Y_VAL: Optional[np.ndarray] = None


def _init_worker_v2(cache_path_str: str, target_mode: str = "raw", target_cache_str: str = "") -> None:
    global _WORKER_PANEL_V2, _WORKER_CUSTOM_Y_RANK, _WORKER_CUSTOM_Y_VAL
    torch.set_num_threads(1)
    _WORKER_PANEL_V2 = load_v2_panel(Path(cache_path_str))
    _WORKER_CUSTOM_Y_RANK = None
    _WORKER_CUSTOM_Y_VAL = None
    if target_cache_str and Path(target_cache_str).exists():
        z = np.load(target_cache_str)
        _WORKER_CUSTOM_Y_RANK = z["y_res_rank"]
        _WORKER_CUSTOM_Y_VAL = z["y_res_raw"]
    elif target_mode == "residual_ind_mv_vol_beta":
        y_res_raw, y_res_rank = compute_residual_label_matrices(_WORKER_PANEL_V2, include_beta=True)
        _WORKER_CUSTOM_Y_RANK = y_res_rank
        _WORKER_CUSTOM_Y_VAL = y_res_raw
    elif target_mode == "residual_ind_mv_vol":
        y_res_raw, y_res_rank = compute_residual_label_matrices(_WORKER_PANEL_V2, include_beta=False)
        _WORKER_CUSTOM_Y_RANK = y_res_rank
        _WORKER_CUSTOM_Y_VAL = y_res_raw


def _worker_train_job_v2(
    args: Tuple[str, int, int, V2ResearchConfig]
) -> Tuple[int, int, Dict[int, np.ndarray], Dict[str, float], float, int]:
    model_name, year, seed, cfg = args
    assert _WORKER_PANEL_V2 is not None
    panel = _WORKER_PANEL_V2
    train_idx, val_idx, test_idx = compute_rolling_splits_v2(
        panel, year, cfg.train_years_window, cfg.val_weeks, strict_lt=cfg.strict_purge_lt
    )
    preds, gates, val_ic, n_params = _train_single_seed_year_v2(
        model_name=model_name,
        panel=panel,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        cfg=cfg,
        seed=seed + year,
        custom_y_rank=_WORKER_CUSTOM_Y_RANK,
        custom_y_val=_WORKER_CUSTOM_Y_VAL,
    )
    return year, seed, preds, gates, val_ic, n_params


def run_neural_rolling_v2(
    model_name: str,
    panel: V2PanelData,
    cfg: V2ResearchConfig,
    verbose: bool = True,
    max_workers: Optional[int] = None,
) -> V2ModelRunResult:
    """Run rolling annual PyTorch training + multi-seed ensemble under V2 clean protocol."""
    t0 = time.time()
    n_sched, max_m = panel.valid_mask.shape
    oos_scores = np.full((n_sched, max_m), np.nan, dtype=np.float32)
    gate_accum: Dict[str, List[float]] = {}
    yearly_val_ic: Dict[int, float] = {}
    n_params = 0

    jobs = [(model_name, year, seed, cfg) for year in cfg.test_years for seed in cfg.seeds]
    n_workers = max_workers if max_workers is not None else min(6, max(1, (os.cpu_count() or 2) // 2))

    year_seed_preds: Dict[int, Dict[int, List[np.ndarray]]] = {y: {} for y in cfg.test_years}
    year_val_ics: Dict[int, List[float]] = {y: [] for y in cfg.test_years}

    if n_workers > 1 and cfg.cache_path.exists():
        target_cache_str = ""
        if cfg.target_mode in ("residual_ind_mv_vol_beta", "residual_ind_mv_vol"):
            inc_b = cfg.target_mode == "residual_ind_mv_vol_beta"
            y_res_raw, y_res_rank = compute_residual_label_matrices(panel, include_beta=inc_b)
            tc_path = cfg.output_dir / f"_tmp_{cfg.target_mode}_targets.npz"
            tc_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(tc_path, y_res_raw=y_res_raw, y_res_rank=y_res_rank)
            target_cache_str = str(tc_path)
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker_v2,
            initargs=(str(cfg.cache_path), cfg.target_mode, target_cache_str),
        ) as pool:
            done_cnt = 0
            for year, _seed, preds, gates, val_ic, n_p in pool.map(_worker_train_job_v2, jobs):
                n_params = n_p
                done_cnt += 1
                year_val_ics[year].append(val_ic)
                for k_int, arr in preds.items():
                    year_seed_preds[year].setdefault(k_int, []).append(arr)
                for d_str, g_val in gates.items():
                    gate_accum.setdefault(d_str, []).append(g_val)
                if verbose and (done_cnt % len(cfg.seeds) == 0):
                    print(f"    -> completed {done_cnt}/{len(jobs)} jobs (year {year} done, elapsed {time.time()-t0:.0f}s)", flush=True)
    else:
        torch.set_num_threads(1)
        custom_y_rank = None
        custom_y_val = None
        if cfg.target_mode == "residual_ind_mv_vol_beta":
            custom_y_val, custom_y_rank = compute_residual_label_matrices(panel, include_beta=True)
        elif cfg.target_mode == "residual_ind_mv_vol":
            custom_y_val, custom_y_rank = compute_residual_label_matrices(panel, include_beta=False)
        for year in cfg.test_years:
            train_idx, val_idx, test_idx = compute_rolling_splits_v2(
                panel, year, cfg.train_years_window, cfg.val_weeks, strict_lt=cfg.strict_purge_lt
            )
            for seed in cfg.seeds:
                preds, gates, val_ic, n_params = _train_single_seed_year_v2(
                    model_name=model_name,
                    panel=panel,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    test_idx=test_idx,
                    cfg=cfg,
                    seed=seed + year,
                    custom_y_rank=custom_y_rank,
                    custom_y_val=custom_y_val,
                )
                year_val_ics[year].append(val_ic)
                for k_int, arr in preds.items():
                    year_seed_preds[year].setdefault(k_int, []).append(arr)
                for d_str, g_val in gates.items():
                    gate_accum.setdefault(d_str, []).append(g_val)

    for year in cfg.test_years:
        _, _, test_idx = compute_rolling_splits_v2(
            panel, year, cfg.train_years_window, cfg.val_weeks, strict_lt=cfg.strict_purge_lt
        )
        for k in test_idx:
            m = panel.valid_mask[k]
            avg_pred = np.mean(np.stack(year_seed_preds[year][int(k)], axis=0), axis=0)
            oos_scores[k, m] = _zscore_1d(avg_pred)
        yearly_val_ic[year] = float(np.mean(year_val_ics[year]))
        if verbose:
            print(f"  [{model_name}] Year {year}: val_RankIC={yearly_val_ic[year]:+.4f}", flush=True)

    gate_history = {d: float(np.mean(v)) for d, v in sorted(gate_accum.items())}
    return V2ModelRunResult(
        model_name=model_name,
        num_params=n_params,
        oos_scores=oos_scores,
        gate_history=gate_history,
        yearly_val_ic=yearly_val_ic,
        elapsed_seconds=time.time() - t0,
    )
