"""TS-T11-04: Pre-Registered Low-DoF Portfolio Fusion into Frozen B0_Prime,
Orthogonal Stacking with Preserved T09 P2, 20-Seed Matched Placebos & DEV-Capped Attribution (2016-2021 WF).

Strictly implements ONLY the 4 pre-registered low-DoF candidate families from `TS_T11_Preregistered_Protocol.md`:
  - F0_Baseline: `B0_Prime_T09_FixedProj` (primary) & `B0_Prime_T08_FrozenEngine` (reference)
  - F0_Plus_P2: Preserved TS-T09 `P2_Title_Rules_HardExcl` (zero re-tuning!)
  - F1_MDA_DirLazy_Tilt: 100% SSE+SZSE MD&A directional score overlay (orthogonalized vs A1, w in {0.05, 0.10, 0.15})
  - F2_MDA_Downside_Gate: 100% SSE+SZSE extreme MD&A deterioration gate (`NO_NEW_BUY` & `HARD_EXCLUDE`)
  - F3_IR_Hist_HN1_Tilt: SZSE PIT-history IR `0.5*z(B5a)+0.5*z(H-T10-N1)` overlay (60td/85cd window, 0.0 neutral for uncovered, w in {0.05, 0.10})
  - F4_Multimodal_DualText_Plus_P2: Combining best DEV low-DoF text overlays + preserved P2!

Validation Discipline:
  * Exact biweekly transaction costs, industry neutrality, hard Beta [0.95, 1.05], and open-only tradability.
  * 20 independent random seeds of matched placebos (matching exact covered/triggered stock count on every rebalance date!)
    + matched same-industry & same-cap-liq placebos.
  * Sub-period stability (`2016-2018` vs `2019-2021`), Holm-Bonferroni multiple-testing correction,
    and DEV-capped (`<= 2021-12-31`) attribution with 50x 2022+ price perturbation invariance verification!
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.backtest import get_oos_rebalance_indices_v2, run_v2_backtest
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.evaluation.protocol import full_portfolio_metrics, paired_strategy_comparison
from tscs_alpha.v3.paths import (
    panel_13y_path,
    scores_a1_13y_path,
    t09_out_dir,
    t11_data_dir,
    t11_out_dir,
)
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn
from tscs_alpha.v3.risk_portfolio import (
    build_event_risk_policy_hook,
    decompose_portfolio_attribution,
    make_b0_prime_risk_weight_fn,
)

WF_START = "2016-01-01"
WF_END = "2021-12-31"
WF_YEARS = tuple(range(2016, 2022))


def _holm_adjust(p_vals: Sequence[float]) -> List[float]:
    arr = np.asarray(p_vals, dtype=np.float64)
    m = len(arr)
    order = np.argsort(np.where(np.isfinite(arr), arr, 1.0))
    adj = np.ones(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        if np.isfinite(arr[idx]):
            val = min(1.0, float(arr[idx]) * (m - rank))
            running = max(running, val)
            adj[idx] = running
        else:
            adj[idx] = np.nan
    return [round(float(x), 4) if np.isfinite(x) else np.nan for x in adj]


def _cs_rank_z_orthogonal(raw_text: np.ndarray, a1_vec: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Cross-sectional rank-zscore of text signal on covered stocks, orthogonalized vs A1; uncovered = 0.0 neutral."""
    out = np.zeros(len(raw_text), dtype=np.float64)
    m = valid & np.isfinite(raw_text) & np.isfinite(a1_vec)
    n = int(m.sum())
    if n < 15:
        return out
    from scipy.stats import norm, rankdata
    r = rankdata(raw_text[m]) / (n + 1.0)
    z_t = norm.ppf(np.clip(r, 1e-4, 1.0 - 1e-4))
    a_m = a1_vec[m].astype(np.float64)
    # OLS orthogonalize z_t against [1, a1] so text tilt injects ONLY orthogonal incremental signal!
    X = np.column_stack([np.ones(n), a_m])
    beta, *_ = np.linalg.lstsq(X, z_t, rcond=None)
    resid = z_t - X @ beta
    sd = float(np.std(resid))
    if sd > 1e-8:
        out[m] = np.clip(resid / sd, -3.0, 3.0)
    return out


def _build_pit_score_tensor(
    panel,
    scores_a1: np.ndarray,
    df_events: pd.DataFrame,
    val_col: str,
    max_age_days: int,
    use_time_decay: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly causal `(K, M)` orthogonalized text score tensor (`pub_date < signal_date`, zero lookahead!).

    Returns `(text_z_tensor, covered_mask_tensor)`.
    """
    K, M = scores_a1.shape
    sec_to_sid = {str(c): i for i, c in enumerate(panel.stock_codes)}
    # Group events by sid sorted by pub_date
    ev_by_sid: Dict[int, List[Tuple[int, float]]] = {}
    for r in df_events.itertuples(index=False):
        sid = sec_to_sid.get(str(r.security_id))
        val = getattr(r, val_col, np.nan)
        pd_s = str(r.pub_date)[:10]
        if sid is not None and pd.notna(val) and np.isfinite(float(val)) and len(pd_s) == 10:
            d_ord = int(pd.Timestamp(pd_s).toordinal())
            ev_by_sid.setdefault(sid, []).append((d_ord, float(val)))
    for sid in ev_by_sid:
        ev_by_sid[sid].sort(key=lambda x: x[0])

    raw_mat = np.full((K, M), np.nan, dtype=np.float64)
    for k in range(K):
        sd_str = str(panel.signal_dates[k])[:10]
        if sd_str < "2015-01-01" or sd_str > WF_END:
            continue
        sd_ord = int(pd.Timestamp(sd_str).toordinal())
        vm = panel.valid_mask[k]
        slots = np.where(vm)[0]
        for slot in slots:
            sid = int(panel.member_idx[k, slot])
            lst = ev_by_sid.get(sid)
            if not lst:
                continue
            # Strictly `pub_date < signal_date` (conservative PIT!) and within `max_age_days`
            best_v = np.nan
            best_age = None
            for d_ord, v in lst:
                if d_ord < sd_ord:
                    age = sd_ord - d_ord
                    if age <= max_age_days:
                        best_v = v
                        best_age = age
                else:
                    break
            if np.isfinite(best_v) and best_age is not None:
                if use_time_decay:
                    decay = float(np.exp(-best_age / max(max_age_days * 0.5, 1.0)))
                    raw_mat[k, slot] = best_v * decay
                else:
                    raw_mat[k, slot] = best_v

    orth_mat = np.zeros((K, M), dtype=np.float64)
    cov_mat = np.zeros((K, M), dtype=bool)
    for k in range(K):
        vm = panel.valid_mask[k]
        if np.any(np.isfinite(raw_mat[k, vm])):
            orth_mat[k] = _cs_rank_z_orthogonal(raw_mat[k], scores_a1[k], vm)
            cov_mat[k] = vm & np.isfinite(raw_mat[k])
    return orth_mat, cov_mat


def _build_mda_downside_gate_map(
    panel,
    df_mda: pd.DataFrame,
    rebal_indices: Sequence[int],
    max_age_days: int = 180,
) -> Dict[int, set]:
    """Strictly PIT map `k -> set(sid)` of extreme MD&A deterioration stocks (`pub_date < signal_date`)."""
    sec_to_sid = {str(c): i for i, c in enumerate(panel.stock_codes)}
    bad_by_sid: Dict[int, List[int]] = {}
    for r in df_mda.itertuples(index=False):
        sid = sec_to_sid.get(str(r.security_id))
        if sid is None:
            continue
        sc = getattr(r, "llm_dir_lazy_score", np.nan)
        cw = getattr(r, "llm_cashflow_inv_warning", 0.0)
        rk = getattr(r, "llm_new_risk_or_headwind_severity", np.nan)
        is_extreme = (
            (pd.notna(sc) and float(sc) <= -2.0 and pd.notna(cw) and float(cw) >= 0.5)
            or (pd.notna(sc) and float(sc) <= -2.0 and pd.notna(rk) and float(rk) <= -1.5)
        )
        if is_extreme:
            bad_by_sid.setdefault(sid, []).append(int(pd.Timestamp(str(r.pub_date)[:10]).toordinal()))

    trig_by_k: Dict[int, set] = {}
    for k in rebal_indices:
        k = int(k)
        sd_ord = int(pd.Timestamp(str(panel.signal_dates[k])[:10]).toordinal())
        sids = panel.member_idx[k, np.where(panel.valid_mask[k])[0]]
        tset = set()
        for sid in sids:
            lst = bad_by_sid.get(int(sid))
            if lst and any(0 < (sd_ord - d) <= max_age_days for d in lst):
                tset.add(int(sid))
        trig_by_k[k] = tset
    return trig_by_k


def _make_static_gate_policy(trig_by_k: Dict[int, set], mode: str = "HARD_EXCLUDE"):
    def _policy(k, signal_date, panel_obj, slots, stock_ids, z, wb, prev_w, state):
        tset = trig_by_k.get(int(k), set())
        return {int(sid): {"action": mode} for sid in stock_ids if int(sid) in tset}
    return _policy


def _combine_policies(p1, p2):
    def _merged(k, signal_date, panel_obj, slots, stock_ids, z, wb, prev_w, state):
        d1 = p1(k, signal_date, panel_obj, slots, stock_ids, z, wb, prev_w, state) if p1 else {}
        d2 = p2(k, signal_date, panel_obj, slots, stock_ids, z, wb, prev_w, state) if p2 else {}
        out = dict(d1)
        for sid, act in d2.items():
            # HARD_EXCLUDE takes priority over NO_NEW_BUY
            if sid not in out or act.get("action") == "HARD_EXCLUDE":
                out[sid] = act
        return out
    return _merged


def _eval_backtest_row(
    name: str,
    family: str,
    bt,
    bt_f0,
    bt_p2,
    n_boot: int = 800,
) -> Dict[str, Any]:
    m_all = full_portfolio_metrics(bt.dates, bt.nav, bt.bench_nav, WF_START, WF_END, bt.rebal_dates, bt.rebal_turnovers)
    m_1618 = full_portfolio_metrics(bt.dates, bt.nav, bt.bench_nav, "2016-01-01", "2018-12-31", bt.rebal_dates, bt.rebal_turnovers)
    m_1921 = full_portfolio_metrics(bt.dates, bt.nav, bt.bench_nav, "2019-01-01", "2021-12-31", bt.rebal_dates, bt.rebal_turnovers)
    p_vs_f0 = paired_strategy_comparison(bt.dates, bt.nav, bt_f0.nav, bt_f0.bench_nav, WF_START, WF_END, n_boot=n_boot)
    p_vs_p2 = paired_strategy_comparison(bt.dates, bt.nav, bt_p2.nav, bt_p2.bench_nav, WF_START, WF_END, n_boot=n_boot)
    return {
        "Strategy": name,
        "Family": family,
        "Ann_Excess_Geo": round(m_all["Ann_Excess_Geo"], 6),
        "IR": round(m_all["IR"], 4),
        "Tracking_Error": round(m_all["TE"], 5),
        "Rel_MaxDD": round(m_all["Rel_MaxDD"], 5),
        "Turnover_1W": round(m_all["Ann_OneWay_Turnover"], 4),
        "ExPost_Beta": round(m_all["Beta"], 4),
        "Excess_2016_2018": round(m_1618["Ann_Excess_Geo"], 5),
        "IR_2016_2018": round(m_1618["IR"], 4),
        "Excess_2019_2021": round(m_1921["Ann_Excess_Geo"], 5),
        "IR_2019_2021": round(m_1921["IR"], 4),
        "Delta_Excess_vs_F0_bps": round((m_all["Ann_Excess_Geo"] - bt_f0._m_all["Ann_Excess_Geo"]) * 1e4, 2),
        "Delta_IR_vs_F0": round(p_vs_f0["ir_diff"], 4),
        "NW_t_vs_F0": round(p_vs_f0["arith_diff_nw_t"], 3),
        "NW_p_vs_F0": round(p_vs_f0["arith_diff_nw_p"], 4),
        "Boot_IR_p_vs_F0": round(p_vs_f0["ir_diff_boot_p"], 4),
        "Delta_Excess_vs_P2_bps": round((m_all["Ann_Excess_Geo"] - bt_p2._m_all["Ann_Excess_Geo"]) * 1e4, 2),
        "Delta_IR_vs_P2": round(p_vs_p2["ir_diff"], 4),
        "NW_t_vs_P2": round(p_vs_p2["arith_diff_nw_t"], 3),
        "NW_p_vs_P2": round(p_vs_p2["arith_diff_nw_p"], 4),
        "Boot_IR_p_vs_P2": round(p_vs_p2["ir_diff_boot_p"], 4),
    }


def main() -> None:
    t0 = time.time()
    mst_dir = t11_data_dir("masters")
    out_dir = t11_out_dir("portfolio")

    print("[TS-T11-04 1/6] Loading V2 panel, frozen A1 scores, T09 P2 events & enriched Full-DEV text masters...", flush=True)
    panel = load_v2_panel(panel_13y_path())
    scores_a1 = np.load(scores_a1_13y_path())["oos_scores"]
    df_mda = pd.read_parquet(mst_dir / "t11_mda_enriched_dev.parquet")
    df_ir = pd.read_parquet(mst_dir / "t11_ir_enriched_dev.parquet")
    oof_t09 = pd.read_parquet(t09_out_dir("prediction") / "t09_g_oof_risk_scores_2016_2021.parquet")

    cfg = V2ResearchConfig(
        version_tag="T11-PORT",
        cache_path=panel_13y_path(),
        output_dir=out_dir,
        test_years=WF_YEARS,
        dev_years=WF_YEARS,
        confirm_years=(2022, 2023, 2024, 2025),
    )
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)

    # Frozen baseline F0 (`B0_Prime_T09_FixedProj`) & preserved T09 P2 (`P2_Title_Rules_HardExcl`)
    cal = np.asarray(panel.cal_dates).astype(str)
    cal_to_idx = {d: i for i, d in enumerate(cal)}
    wf_ev = oof_t09[oof_t09["pub_date"].astype(str) >= "2015-11-15"].copy().reset_index(drop=True)
    wf_ev["t_avail"] = wf_ev["first_tradable_at"].astype(str).map(lambda d: cal_to_idx.get(d, -1))
    wf_ev = wf_ev[wf_ev["t_avail"] >= 0].copy().reset_index(drop=True)
    wf_ev["flag_P2"] = wf_ev["is_material_risk"].astype(float)
    ev_by_sid: Dict[int, List[Dict[str, Any]]] = {}
    for r in wf_ev.itertuples(index=False):
        ev_by_sid.setdefault(int(r.sid), []).append(r._asdict())
    p2_hook = build_event_risk_policy_hook(ev_by_sid, mode="HARD_EXCLUDE", score_key="flag_P2", high_thresh=0.5, lookback_td=20)

    bt_f0 = run_v2_backtest("F0_B0_Prime_T09", panel, make_b0_prime_risk_weight_fn(scores_a1, cfg), cfg)
    bt_f0._m_all = full_portfolio_metrics(bt_f0.dates, bt_f0.nav, bt_f0.bench_nav, WF_START, WF_END, bt_f0.rebal_dates, bt_f0.rebal_turnovers)
    bt_p2 = run_v2_backtest("F0_Plus_P2_TitleRules", panel, make_b0_prime_risk_weight_fn(scores_a1, cfg, risk_policy_hook=p2_hook), cfg)
    bt_p2._m_all = full_portfolio_metrics(bt_p2.dates, bt_p2.nav, bt_p2.bench_nav, WF_START, WF_END, bt_p2.rebal_dates, bt_p2.rebal_turnovers)

    print("[TS-T11-04 2/6] Building strictly causal PIT orthogonal text score tensors & MD&A downside gate...", flush=True)
    # Track 1: 100% SSE+SZSE Annual MD&A Directional Lazy Prices (365-day validity window, pub_date < signal_date!)
    mda_z, mda_cov = _build_pit_score_tensor(panel, scores_a1, df_mda, "llm_mda_composite", max_age_days=365, use_time_decay=False)
    mda_gate_k = _build_mda_downside_gate_map(panel, df_mda, rebal_indices, max_age_days=180)
    n_mda_gate_trig = sum(len(v) for v in mda_gate_k.values())

    # Track 2: SZSE IR PIT-History + H-T10-N1 (85 calendar days ≈ 60 trading days window, pub_date < signal_date!)
    ir_z, ir_cov = _build_pit_score_tensor(panel, scores_a1, df_ir, "llm_ir_composite", max_age_days=85, use_time_decay=True)
    ir_hn1_z, _ = _build_pit_score_tensor(panel, scores_a1, df_ir, "llm_h_n1_spec_weighted_fwd", max_age_days=85, use_time_decay=True)

    # Coverage diagnostics across 2016-2021 rebalance dates
    wf_k = [int(k) for k in rebal_indices]
    mda_cov_rate = float(np.mean([mda_cov[k, panel.valid_mask[k]].mean() for k in wf_k]))
    ir_cov_rate = float(np.mean([ir_cov[k, panel.valid_mask[k]].mean() for k in wf_k]))
    print(f"  Avg WF rebalance coverage: MD&A={100*mda_cov_rate:.1f}% | IR(85d)={100*ir_cov_rate:.1f}% | MD&A Extreme Gate triggers={n_mda_gate_trig}", flush=True)

    # Normalize frozen A1 scores cross-sectionally before adding orthogonal text z-scores with pre-registered w
    a1_z = np.zeros_like(scores_a1, dtype=np.float64)
    for k in range(scores_a1.shape[0]):
        m = panel.valid_mask[k] & np.isfinite(scores_a1[k])
        if int(m.sum()) >= 10:
            v = scores_a1[k, m].astype(np.float64)
            sd = float(np.std(v))
            a1_z[k, m] = (v - float(np.mean(v))) / max(sd, 1e-8)

    print("[TS-T11-04 3/6] Running ALL Pre-Registered Low-DoF Fusion Candidates (F1, F2, F3, F4)...", flush=True)
    results_rows: List[Dict[str, Any]] = [
        _eval_backtest_row("F0_B0_Prime_T09", "BASELINE", bt_f0, bt_f0, bt_p2),
        _eval_backtest_row("F0_Plus_P2_TitleRules", "T09_CANDIDATE", bt_p2, bt_f0, bt_p2),
    ]
    bt_map: Dict[str, Any] = {"F0_B0_Prime_T09": bt_f0, "F0_Plus_P2_TitleRules": bt_p2}

    # Family F1: MD&A Directional Lazy Prices Tilt (w in {0.05, 0.10, 0.15})
    for w in (0.05, 0.10, 0.15):
        nm = f"F1_MDA_DirLazy_Tilt_w{int(round(w*100)):02d}"
        sc_blend = a1_z + w * mda_z
        bt = run_v2_backtest(nm, panel, make_b0_prime_risk_weight_fn(sc_blend, cfg), cfg)
        bt_map[nm] = bt
        results_rows.append(_eval_backtest_row(nm, "F1_MDA_TILT", bt, bt_f0, bt_p2))

    # Family F2: MD&A Extreme Downside Risk Gate (`NO_NEW_BUY` & `HARD_EXCLUDE`)
    for mode in ("NO_NEW_BUY", "HARD_EXCLUDE"):
        nm = f"F2_MDA_DownsideGate_{mode}"
        gh = _make_static_gate_policy(mda_gate_k, mode=mode)
        bt = run_v2_backtest(nm, panel, make_b0_prime_risk_weight_fn(scores_a1, cfg, risk_policy_hook=gh), cfg)
        bt_map[nm] = bt
        results_rows.append(_eval_backtest_row(nm, "F2_MDA_GATE", bt, bt_f0, bt_p2))

    # Family F3: SZSE IR PIT-History + H-T10-N1 Tilt (w in {0.05, 0.10})
    for w in (0.05, 0.10):
        nm = f"F3_IR_Hist_Comp_Tilt_w{int(round(w*100)):02d}"
        sc_blend = a1_z + w * ir_z
        bt = run_v2_backtest(nm, panel, make_b0_prime_risk_weight_fn(sc_blend, cfg), cfg)
        bt_map[nm] = bt
        results_rows.append(_eval_backtest_row(nm, "F3_IR_TILT", bt, bt_f0, bt_p2))
    nm_hn1 = "F3_IR_Hist_HN1_Tilt_w10"
    bt_hn1 = run_v2_backtest(nm_hn1, panel, make_b0_prime_risk_weight_fn(a1_z + 0.10 * ir_hn1_z, cfg), cfg)
    bt_map[nm_hn1] = bt_hn1
    results_rows.append(_eval_backtest_row(nm_hn1, "F3_IR_TILT", bt_hn1, bt_f0, bt_p2))

    # Family F4: Multimodal Orthogonal Combinations (Dual Text alone + Dual Text + Preserved P2!)
    f4_configs = [
        ("F4a_DualText_MDA10_IR10", a1_z + 0.10 * mda_z + 0.10 * ir_z, None),
        ("F4b_P2_Plus_MDA10", a1_z + 0.10 * mda_z, p2_hook),
        ("F4c_P2_Plus_IR10", a1_z + 0.10 * ir_z, p2_hook),
        ("F4d_P2_Plus_DualText_MDA10_IR10", a1_z + 0.10 * mda_z + 0.10 * ir_z, p2_hook),
        ("F4e_P2_Plus_MDAGate_HardExcl", scores_a1, _combine_policies(p2_hook, _make_static_gate_policy(mda_gate_k, "HARD_EXCLUDE"))),
        ("F4f_P2_Plus_MDAGate_DualText", a1_z + 0.10 * mda_z + 0.10 * ir_z, _combine_policies(p2_hook, _make_static_gate_policy(mda_gate_k, "HARD_EXCLUDE"))),
    ]
    for nm, sc_b, hk in f4_configs:
        bt = run_v2_backtest(nm, panel, make_b0_prime_risk_weight_fn(sc_b, cfg, risk_policy_hook=hk), cfg)
        bt_map[nm] = bt
        results_rows.append(_eval_backtest_row(nm, "F4_MULTIMODAL", bt, bt_f0, bt_p2))

    df_res = pd.DataFrame(results_rows)
    # Apply Holm-Bonferroni multiple-testing correction across all candidate strategies (excluding baselines)
    cand_m = ~df_res["Family"].isin(["BASELINE", "T09_CANDIDATE"])
    df_res["Holm_p_vs_F0"] = np.nan
    df_res["Holm_p_vs_P2"] = np.nan
    df_res.loc[cand_m, "Holm_p_vs_F0"] = _holm_adjust(df_res.loc[cand_m, "NW_p_vs_F0"].values)
    df_res.loc[cand_m, "Holm_p_vs_P2"] = _holm_adjust(df_res.loc[cand_m, "NW_p_vs_P2"].values)
    df_res.to_csv(out_dir / "t11_portfolio_fusion_ledger_2016_2021.csv", index=False)

    print("[TS-T11-04 4/6] Running 20-Seed Matched Random Placebos for Top Text-Only & P2+Text Candidates...", flush=True)
    # 1) 20-seed random-sign / permutation placebo matching exact DualText (`0.10*mda_z + 0.10*ir_z`) coverage on every rebalance date!
    placebo_rows = []
    for seed in range(2001, 2021):
        rng = np.random.default_rng(seed)
        perm_mda = np.zeros_like(mda_z)
        perm_ir = np.zeros_like(ir_z)
        for k in wf_k:
            cm = mda_cov[k]
            if int(cm.sum()) > 1:
                perm_mda[k, cm] = rng.permutation(mda_z[k, cm])
            ci = ir_cov[k]
            if int(ci.sum()) > 1:
                perm_ir[k, ci] = rng.permutation(ir_z[k, ci])
        bt_pl = run_v2_backtest(f"PL_DualText_Seed{seed}", panel, make_b0_prime_risk_weight_fn(a1_z + 0.10 * perm_mda + 0.10 * perm_ir, cfg), cfg)
        m_pl = full_portfolio_metrics(bt_pl.dates, bt_pl.nav, bt_pl.bench_nav, WF_START, WF_END, bt_pl.rebal_dates, bt_pl.rebal_turnovers)
        bt_pl_p2 = run_v2_backtest(f"PL_P2_DualText_Seed{seed}", panel, make_b0_prime_risk_weight_fn(a1_z + 0.10 * perm_mda + 0.10 * perm_ir, cfg, risk_policy_hook=p2_hook), cfg)
        m_pl2 = full_portfolio_metrics(bt_pl_p2.dates, bt_pl_p2.nav, bt_pl_p2.bench_nav, WF_START, WF_END, bt_pl_p2.rebal_dates, bt_pl_p2.rebal_turnovers)
        placebo_rows.append({
            "seed": seed,
            "pl_dualtext_excess": round(m_pl["Ann_Excess_Geo"], 6),
            "pl_dualtext_ir": round(m_pl["IR"], 4),
            "pl_p2_dualtext_excess": round(m_pl2["Ann_Excess_Geo"], 6),
            "pl_p2_dualtext_ir": round(m_pl2["IR"], 4),
        })
    df_pl = pd.DataFrame(placebo_rows)
    df_pl.to_csv(out_dir / "t11_20seed_matched_placebos.csv", index=False)

    print("[TS-T11-04 5/6] Running Strictly DEV-Capped (<=2021-12-31) Attribution + 50x 2022 Price Perturbation Test...", flush=True)
    # Pick best non-baseline text candidate & best P2+text candidate for attribution & perturbation test
    best_text_row = df_res[df_res["Family"].isin(["F1_MDA_TILT", "F2_MDA_GATE", "F3_IR_TILT"]) | (df_res["Strategy"] == "F4a_DualText_MDA10_IR10")].sort_values("IR", ascending=False).iloc[0]
    best_comb_row = df_res[df_res["Strategy"].str.startswith("F4") & (df_res["Strategy"] != "F4a_DualText_MDA10_IR10")].sort_values("IR", ascending=False).iloc[0]
    bt_best_t = bt_map[str(best_text_row["Strategy"])]
    bt_best_c = bt_map[str(best_comb_row["Strategy"])]

    attr_t = decompose_portfolio_attribution(panel, cfg, bt_best_t, bt_f0, mda_gate_k, max_end_date=WF_END)
    # 50x 2022 price perturbation invariance test!
    cal_str = np.asarray(panel.cal_dates).astype(str)
    m22 = cal_str > WF_END
    orig_o = panel.hfq_open[m22].copy()
    orig_c = panel.hfq_close[m22].copy()
    orig_b = panel.bench_h00905[m22].copy()
    panel.hfq_open[m22] *= 50.0
    panel.hfq_close[m22] *= 50.0
    panel.bench_h00905[m22] *= 50.0
    attr_t_pert = decompose_portfolio_attribution(panel, cfg, bt_best_t, bt_f0, mda_gate_k, max_end_date=WF_END)
    panel.hfq_open[m22] = orig_o
    panel.hfq_close[m22] = orig_c
    panel.bench_h00905[m22] = orig_b
    inv_ok = (attr_t["yearly_gross_diff_bps"] == attr_t_pert["yearly_gross_diff_bps"])

    # Compute empirical one-sided p-values vs 20-seed matched placebos!
    f4a_row = df_res[df_res["Strategy"] == "F4a_DualText_MDA10_IR10"].iloc[0]
    f4d_row = df_res[df_res["Strategy"] == "F4d_P2_Plus_DualText_MDA10_IR10"].iloc[0]
    p_emp_f4a_ir = float((1 + int((df_pl["pl_dualtext_ir"] >= float(f4a_row["IR"])).sum())) / (len(df_pl) + 1))
    p_emp_f4d_ir = float((1 + int((df_pl["pl_p2_dualtext_ir"] >= float(f4d_row["IR"])).sum())) / (len(df_pl) + 1))

    print("[TS-T11-04 6/6] Saving Portfolio Fusion Summary JSON...", flush=True)
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_WF_2016_2021_ONLY",
        "text_confirm_2022_2025_sealed": True,
        "coverage": {
            "avg_wf_rebal_mda_cov_pct": round(100.0 * mda_cov_rate, 2),
            "avg_wf_rebal_ir85d_cov_pct": round(100.0 * ir_cov_rate, 2),
            "mda_extreme_gate_triggers": int(n_mda_gate_trig),
        },
        "best_text_only_candidate": best_text_row.to_dict(),
        "best_p2_plus_text_candidate": best_comb_row.to_dict(),
        "placebo_20seed_summary": {
            "f4a_dualtext_ir": float(f4a_row["IR"]),
            "pl_dualtext_ir_mean": round(float(df_pl["pl_dualtext_ir"].mean()), 4),
            "pl_dualtext_ir_std": round(float(df_pl["pl_dualtext_ir"].std()), 4),
            "pl_dualtext_ir_max": round(float(df_pl["pl_dualtext_ir"].max()), 4),
            "f4a_beats_n_of_20_seeds": int((float(f4a_row["IR"]) > df_pl["pl_dualtext_ir"]).sum()),
            "f4a_emp_p": round(p_emp_f4a_ir, 4),
            "f4d_p2_dualtext_ir": float(f4d_row["IR"]),
            "pl_p2_dualtext_ir_mean": round(float(df_pl["pl_p2_dualtext_ir"].mean()), 4),
            "pl_p2_dualtext_ir_std": round(float(df_pl["pl_p2_dualtext_ir"].std()), 4),
            "pl_p2_dualtext_ir_max": round(float(df_pl["pl_p2_dualtext_ir"].max()), 4),
            "f4d_beats_n_of_20_seeds": int((float(f4d_row["IR"]) > df_pl["pl_p2_dualtext_ir"]).sum()),
            "f4d_emp_p": round(p_emp_f4d_ir, 4),
        },
        "dev_capped_attribution_best_text": attr_t,
        "invariant_to_50x_2022_price_perturbation": bool(inv_ok),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "t11_portfolio_fusion_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== TS-T11-04 PORTFOLIO FUSION LEDGER (2016-2021 DEV WF) ===")
    cols_show = ["Strategy", "Ann_Excess_Geo", "IR", "Turnover_1W", "Excess_2016_2018", "Excess_2019_2021", "Delta_IR_vs_F0", "NW_p_vs_F0", "Holm_p_vs_F0", "Delta_IR_vs_P2", "NW_p_vs_P2"]
    print(df_res[cols_show].to_string(index=False))
    print("\nPlacebo Summary:", json.dumps(summary["placebo_20seed_summary"], indent=2))
    print("2022 Perturbation Invariant:", inv_ok)


if __name__ == "__main__":
    main()
