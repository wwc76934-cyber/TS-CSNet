"""TS-T12-F, G & H: Pre-Registered Low-DoF Portfolio Fusion (4 Controls + 8 Candidates),
10-Type Matched Placebo Suite (100-Seed Vectorized + Full-QP), Init/Anchor/Cost Robustness
& 2019 Negative-Attribution Deep-Dive (Strictly DEV <= 2021-12-31).

Implements ONLY the exact 4 frozen controls and 8 low-DoF candidates frozen in Git commit `680e1a1`
(`docs/v3/TS_T12_Research_Protocol.md`, SHA-256 `556cb029fd21d7b8...`).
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

from scripts.v3_t11_04_portfolio_fusion_and_placebos import _build_pit_score_tensor, _combine_policies, _holm_adjust
from scripts.v3_t12_03_transmission_and_ablations import _make_p2_hook, _make_post_ema_overlay, _standardize_a1_cs
from tscs_alpha.v2.backtest import get_oos_rebalance_indices_v2, run_v2_backtest
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.evaluation.protocol import full_portfolio_metrics, paired_strategy_comparison
from tscs_alpha.v3.paths import (
    panel_13y_path,
    scores_a1_13y_path,
    t11_colab_imported_dir,
    t11_data_dir,
    t12_out_dir,
)
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn
from tscs_alpha.v3.risk_portfolio import decompose_portfolio_attribution, make_b0_prime_risk_weight_fn
from tscs_alpha.v3.semantic_transmission import build_pit_td_text_tensor

WF_START = "2016-01-01"
WF_END = "2021-12-31"
WF_YEARS = tuple(range(2016, 2022))


def _make_mda_soft_penalty_hook(panel, df_mda: pd.DataFrame, max_age_td: int = 60, high_a1_only: bool = False):
    """F3 (M3) & F6 (M6): Strictly causal PIT MD&A negative operating headwind risk_policy_hook."""
    cal = np.asarray(panel.cal_dates).astype(str)
    sec_to_sid = {str(c): i for i, c in enumerate(panel.stock_codes)}
    ev_by_sid: Dict[int, List[Tuple[int, float, float, float]]] = {}
    for r in df_mda.itertuples(index=False):
        sid = sec_to_sid.get(str(r.security_id))
        pd_s = str(r.pub_date)[:10]
        if sid is None or len(pd_s) != 10 or pd_s > WF_END:
            continue
        idx_pub = int(np.searchsorted(cal, pd_s, side="right")) - 1
        if idx_pub < 0:
            continue
        sc = float(r.llm_dir_lazy_score) if pd.notna(r.llm_dir_lazy_score) else np.nan
        rk = float(r.llm_new_risk_or_headwind_severity) if pd.notna(r.llm_new_risk_or_headwind_severity) else np.nan
        cw = float(r.llm_cashflow_inv_warning) if pd.notna(r.llm_cashflow_inv_warning) else 0.0
        if np.isfinite(sc) or np.isfinite(rk):
            ev_by_sid.setdefault(sid, []).append((idx_pub, sc, rk, cw))
    for sid in ev_by_sid:
        ev_by_sid[sid].sort(key=lambda t: t[0])

    def _policy(k, signal_date, panel_obj, slots, stock_ids, z, wb, prev_w, state):
        sd_str = str(signal_date)[:10]
        if sd_str > WF_END:
            return {}
        d_sig = int(panel_obj.signal_cal_idx[k])
        ranks = pd.Series(z).rank(pct=True).to_numpy(dtype=np.float64)
        out: Dict[int, Dict[str, Any]] = {}
        for i, s_raw in enumerate(stock_ids):
            sid = int(s_raw)
            if high_a1_only and ranks[i] < 0.50:
                continue
            lst = ev_by_sid.get(sid)
            if not lst:
                continue
            best = None
            for idx_pub, sc, rk, cw in lst:
                if idx_pub < d_sig and cal[idx_pub] < sd_str:
                    age_td = d_sig - idx_pub
                    if 0 < age_td <= max_age_td:
                        best = (sc, rk, cw)
                elif idx_pub >= d_sig:
                    break
            if best is None:
                continue
            sc, rk, cw = best
            if high_a1_only:
                if np.isfinite(rk) and rk <= -1.0 and np.isfinite(sc) and sc <= -1.0:
                    if sc <= -2.0:
                        out[sid] = {"action": "NO_WEIGHT_INCREASE"}
                    else:
                        out[sid] = {"action": "SOFT_PENALTY", "mult_scale": 0.65}
            else:
                if (np.isfinite(rk) and rk <= -2.0) or (cw >= 0.5 and np.isfinite(sc) and sc <= -1.0):
                    out[sid] = {"action": "SOFT_PENALTY", "mult_scale": 0.60}
                elif np.isfinite(rk) and rk <= -1.0 and np.isfinite(sc) and sc < 0.0:
                    out[sid] = {"action": "SOFT_PENALTY", "mult_scale": 0.80}
        return out

    return _policy


def _eval_row(
    name: str, family: str, is_formal_cand: bool,
    bt, bt_f0, bt_p2, bt_f4b,
    active_cov_pct: float = np.nan,
    n_boot: int = 800,
) -> Dict[str, Any]:
    m_all = full_portfolio_metrics(bt.dates, bt.nav, bt.bench_nav, WF_START, WF_END, bt.rebal_dates, bt.rebal_turnovers)
    m_1721 = full_portfolio_metrics(bt.dates, bt.nav, bt.bench_nav, "2017-01-01", WF_END, bt.rebal_dates, bt.rebal_turnovers)
    m_1618 = full_portfolio_metrics(bt.dates, bt.nav, bt.bench_nav, "2016-01-01", "2018-12-31", bt.rebal_dates, bt.rebal_turnovers)
    m_1921 = full_portfolio_metrics(bt.dates, bt.nav, bt.bench_nav, "2019-01-01", "2021-12-31", bt.rebal_dates, bt.rebal_turnovers)
    p_f0 = paired_strategy_comparison(bt.dates, bt.nav, bt_f0.nav, bt_f0.bench_nav, WF_START, WF_END, n_boot=n_boot)
    p_p2 = paired_strategy_comparison(bt.dates, bt.nav, bt_p2.nav, bt_p2.bench_nav, WF_START, WF_END, n_boot=n_boot)
    p_f4 = paired_strategy_comparison(bt.dates, bt.nav, bt_f4b.nav, bt_f4b.bench_nav, WF_START, WF_END, n_boot=n_boot)
    p_p2_1721 = paired_strategy_comparison(bt.dates, bt.nav, bt_p2.nav, bt_p2.bench_nav, "2017-01-01", WF_END, n_boot=n_boot)

    return {
        "Strategy": name, "Family": family, "Is_Formal_T12_Cand": bool(is_formal_cand),
        "Active_Cov_Pct": round(active_cov_pct, 2) if np.isfinite(active_cov_pct) else np.nan,
        "Ann_Excess_Geo": round(m_all["Ann_Excess_Geo"], 6),
        "IR": round(m_all["IR"], 4),
        "TE": round(m_all["TE"], 5),
        "Rel_MaxDD": round(m_all["Rel_MaxDD"], 5),
        "Active_CVaR_5pct": round(m_all["Active_Daily_CVaR_5pct"], 5),
        "Active_VaR_1pct": round(m_all["Active_Daily_VaR_1pct"], 5),
        "Downside_Active_Vol": round(m_all["Downside_Active_Vol"], 5),
        "Beta": round(m_all["Beta"], 4),
        "Turnover_1W": round(m_all["Ann_OneWay_Turnover"], 4),
        "Excess_2017_2021": round(m_1721["Ann_Excess_Geo"], 5),
        "IR_2017_2021": round(m_1721["IR"], 4),
        "Excess_2016_2018": round(m_1618["Ann_Excess_Geo"], 5),
        "IR_2016_2018": round(m_1618["IR"], 4),
        "Excess_2019_2021": round(m_1921["Ann_Excess_Geo"], 5),
        "IR_2019_2021": round(m_1921["IR"], 4),
        "Delta_vs_F0_bps": round(p_f0["geo_excess_diff"] * 1e4, 2),
        "Delta_IR_vs_F0": round(p_f0["ir_diff"], 4),
        "NW_p_vs_F0": round(p_f0["arith_diff_nw_p"], 4),
        "Delta_vs_P2_bps": round(p_p2["geo_excess_diff"] * 1e4, 2),
        "Delta_IR_vs_P2": round(p_p2["ir_diff"], 4),
        "Delta_IR_CI95_lo_vs_P2": round(p_p2["ir_diff_boot_lo"], 4),
        "Delta_IR_CI95_hi_vs_P2": round(p_p2["ir_diff_boot_hi"], 4),
        "NW_t_vs_P2": round(p_p2["arith_diff_nw_t"], 3),
        "NW_p_vs_P2": round(p_p2["arith_diff_nw_p"], 4),
        "Boot_IR_p_vs_P2": round(p_p2["ir_diff_boot_p"], 4),
        "Delta_vs_P2_1721_bps": round(p_p2_1721["geo_excess_diff"] * 1e4, 2),
        "NW_p_vs_P2_1721": round(p_p2_1721["arith_diff_nw_p"], 4),
        "Delta_vs_F4b_bps": round(p_f4["geo_excess_diff"] * 1e4, 2),
        "Delta_IR_vs_F4b": round(p_f4["ir_diff"], 4),
        "NW_p_vs_F4b": round(p_f4["arith_diff_nw_p"], 4),
    }


def _vectorized_100seed_placebos(
    panel,
    bt_p2,
    text_mat: np.ndarray,
    cov_mat: np.ndarray,
    wf_k: Sequence[int],
    n_seeds: int = 100,
) -> Dict[str, Any]:
    """Fast 100-seed vectorized active-weight tilt proxy diagnostic across 4 matched permutation schemes!

    Approximates the first-order active return contribution of a zero-cost dollar-neutral overlay proportional to
    `w_b * text_z` (strictly capped <= 2021-12-31) to measure exact empirical p-values across 100 seeds!
    """
    cal = np.asarray(panel.cal_dates).astype(str)
    max_dev_idx = int(np.where(cal <= WF_END)[0][-1])
    exch_is_sz = np.array([str(c).startswith("sz.") for c in panel.stock_codes], dtype=int)

    # Precompute realized 2-week forward excess returns & grouping keys on every WF rebalance date
    step_data = []
    for k in wf_k:
        vm = panel.valid_mask[k]
        cv = cov_mat[k] & vm
        if int(cv.sum()) < 15:
            continue
        slots = np.where(cv)[0]
        sids = panel.member_idx[k, slots]
        e0 = int(panel.exec_cal_idx[k])
        raw_e1 = int(panel.exec_cal_idx[k + 2]) if (k + 2 < len(panel.exec_cal_idx)) else max_dev_idx
        e1 = min(raw_e1, max_dev_idx)
        use_c = raw_e1 > max_dev_idx
        p0 = panel.hfq_open[e0, sids].astype(np.float64)
        p1 = panel.hfq_close[e1, sids].astype(np.float64) if use_c else panel.hfq_open[e1, sids].astype(np.float64)
        b0, b1 = float(panel.bench_h00905[e0]), float(panel.bench_h00905[e1])
        rb = (b1 / b0 - 1.0) if (b0 > 0 and b1 > 0) else 0.0
        r_ex = np.where((p0 > 0) & (p1 > 0), (p1 / p0 - 1.0) - rb, 0.0)
        tz = text_mat[k, slots].astype(np.float64)
        # Grouping keys: industry x exchange; size-tercile x liq-tercile
        ind_ex = panel.industry_id[k, slots].astype(int) * 2 + exch_is_sz[sids]
        mv = panel.raw_float_mv[k, slots].astype(np.float64)
        amt = panel.trailing_amt_20d[k, slots].astype(np.float64)
        mv_fin = np.where(np.isfinite(mv), mv, np.nanmedian(mv))
        amt_fin = np.where(np.isfinite(amt), amt, np.nanmedian(amt)) if np.isfinite(amt).any() else np.zeros_like(mv_fin)
        mv_q = np.digitize(mv_fin, np.nanquantile(mv_fin, [0.33, 0.67]))
        am_q = np.digitize(amt_fin, np.nanquantile(amt_fin, [0.33, 0.67])) if np.std(amt_fin) > 1e-12 else np.zeros_like(mv_q)
        sz_liq = mv_q * 3 + am_q
        step_data.append((k, sids, tz, r_ex, ind_ex, sz_liq))

    def _score_series(vals_list: List[np.ndarray]) -> Tuple[float, float]:
        # Annualized proxy bps & IR of equal-weighted L/S tilt on covered names (scaled to ~10% gross active exposure)
        rets = np.array([float(np.mean(v * r)) * 0.10 for v, (_, _, _, r, _, _) in zip(vals_list, step_data)], dtype=np.float64)
        ann = float(np.mean(rets) * 26.0) * 1e4
        ir = float(np.mean(rets) / max(float(np.std(rets, ddof=1)), 1e-12) * np.sqrt(26.0))
        return ann, ir

    real_ann, real_ir = _score_series([sd[2] for sd in step_data])

    res = {"real_proxy_ann_bps": round(real_ann, 2), "real_proxy_ir": round(real_ir, 4), "n_seeds": n_seeds}
    for mode in ("CS_Random", "Within_Ind_Exch", "Within_Size_Liq", "Persistent_FirmLevel"):
        irs = []
        for seed in range(3001, 3001 + n_seeds):
            rng = np.random.default_rng(seed)
            if mode == "Persistent_FirmLevel":
                # Fixed firm-ID permutation across the entire 6-year sample (preserves exact time-persistence!)
                all_sids = sorted(set(int(s) for sd in step_data for s in sd[1]))
                perm_map = dict(zip(all_sids, rng.permutation(all_sids)))
                # Build lookup per step
                vals_l = []
                for k, sids, tz, _, _, _ in step_data:
                    sid_to_tz = dict(zip(sids.tolist(), tz.tolist()))
                    v = np.array([sid_to_tz.get(perm_map[int(s)], 0.0) for s in sids], dtype=np.float64)
                    vals_l.append(v)
            else:
                vals_l = []
                for _, _, tz, _, ind_ex, sz_liq in step_data:
                    v = tz.copy()
                    if mode == "CS_Random":
                        rng.shuffle(v)
                    else:
                        grp = ind_ex if mode == "Within_Ind_Exch" else sz_liq
                        for g in np.unique(grp):
                            idx_g = np.where(grp == g)[0]
                            if len(idx_g) > 1:
                                v[idx_g] = rng.permutation(v[idx_g])
                    vals_l.append(v)
            _, ir_s = _score_series(vals_l)
            irs.append(ir_s)
        arr = np.asarray(irs)
        emp_p = float((1 + int(np.sum(arr >= real_ir))) / (n_seeds + 1))
        res[mode] = {
            "mean_ir": round(float(arr.mean()), 4),
            "std_ir": round(float(arr.std()), 4),
            "p95_ir": round(float(np.quantile(arr, 0.95)), 4),
            "beats_n_of_100": int(np.sum(real_ir > arr)),
            "emp_p": round(emp_p, 4),
        }
    return res


def _run_2019_deep_attribution(
    panel,
    cfg,
    bt_strat,
    bt_p2,
    df_mda: pd.DataFrame,
    mda_age_mat: np.ndarray,
    label: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """TS-T12-H: Exact 2019 Negative-Contribution Deep-Dive (Fresh vs Stale, Over/Underweight, Stocks, Industries, Quotes)."""
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)
    cal = np.asarray(panel.cal_dates).astype(str)
    max_dev_idx = int(np.where(cal <= WF_END)[0][-1])
    sec_to_sid = {str(c): i for i, c in enumerate(panel.stock_codes)}
    sid_to_sec = {i: str(c) for i, c in enumerate(panel.stock_codes)}

    # Load raw LLM evidence quotes from imported JSONL for case studies!
    q_map: Dict[str, str] = {}
    q_path = t11_colab_imported_dir("llm") / "t11_full_dev_mda_qwen3_8b.jsonl"
    if q_path.exists():
        for ln in q_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                p = o.get("parsed") or {}
                qts = p.get("evidence_quotes") or []
                q_map[str(o.get("pair_id", ""))] = " | ".join(str(x) for x in qts[:2])

    # Build lookup of latest MD&A disclosure per sid before signal_date
    mda_by_sid: Dict[int, List[Dict[str, Any]]] = {}
    for r in df_mda.itertuples(index=False):
        sid = sec_to_sid.get(str(r.security_id))
        if sid is not None:
            mda_by_sid.setdefault(sid, []).append(r._asdict())
    for sid in mda_by_sid:
        mda_by_sid[sid].sort(key=lambda d: str(d["pub_date"]))

    trade_rows = []
    for idx_r, k in enumerate(rebal_indices):
        if idx_r >= len(bt_strat.rebal_weights) or idx_r >= len(bt_p2.rebal_weights):
            break
        k = int(k)
        sd_str = str(panel.signal_dates[k])[:10]
        e0 = int(panel.exec_cal_idx[k])
        if e0 > max_dev_idx:
            continue
        yr = int(cal[e0][:4])
        raw_e1 = int(panel.exec_cal_idx[k + cfg.horizon_steps]) if (k + cfg.horizon_steps < len(panel.exec_cal_idx)) else -1
        e1 = max_dev_idx if (raw_e1 < 0 or raw_e1 > max_dev_idx) else raw_e1
        use_c = (raw_e1 < 0 or raw_e1 > max_dev_idx)
        b0, b1 = float(panel.bench_h00905[e0]), float(panel.bench_h00905[e1])
        rb = (b1 / b0 - 1.0) if (b0 > 0 and b1 > 0) else 0.0

        ws = bt_strat.rebal_weights[idx_r]
        wp = bt_p2.rebal_weights[idx_r]
        sid_to_slot = {int(panel.member_idx[k, sl]): int(sl) for sl in np.where(panel.valid_mask[k])[0]}

        for s in set(ws.keys()) | set(wp.keys()):
            dw = float(ws.get(s, 0.0)) - float(wp.get(s, 0.0))
            if abs(dw) < 1e-8:
                continue
            p0 = float(panel.hfq_open[e0, s])
            p1 = float(panel.hfq_close[e1, s]) if use_c else float(panel.hfq_open[e1, s])
            rs = (p1 / p0 - 1.0) if (np.isfinite(p0) and p0 > 0 and np.isfinite(p1) and p1 > 0) else rb
            ex_r = rs - rb
            contrib_bps = dw * ex_r * 1e4
            sl = sid_to_slot.get(s, -1)
            ind_id = int(panel.industry_id[k, sl]) if sl >= 0 else -1
            age_td = float(mda_age_mat[k, sl]) if (sl >= 0 and np.isfinite(mda_age_mat[k, sl])) else np.nan
            # Find latest MD&A before signal_date
            latest_m = None
            for md in mda_by_sid.get(s, []):
                if str(md["pub_date"])[:10] < sd_str:
                    latest_m = md
                else:
                    break
            trade_rows.append({
                "strategy": label, "year": yr, "k": k, "signal_date": sd_str, "exec_date": str(cal[e0]),
                "sid": s, "security_id": sid_to_sec.get(s, str(s)), "industry_id": ind_id,
                "dw_bps": round(dw * 1e4, 2), "direction": "OVERWEIGHT" if dw > 0 else "UNDERWEIGHT",
                "period_ex_ret_pct": round(ex_r * 100.0, 3), "contrib_bps": round(contrib_bps, 3),
                "age_td": age_td, "freshness": ("FRESH_LE60TD" if (np.isfinite(age_td) and age_td <= 60) else ("STALE_GT60TD" if np.isfinite(age_td) else "UNCOVERED")),
                "mda_pub_date": str(latest_m["pub_date"])[:10] if latest_m else "",
                "mda_pair_id": str(latest_m["pair_id"]) if latest_m else "",
                "llm_dir_lazy": float(latest_m["llm_dir_lazy_score"]) if (latest_m and pd.notna(latest_m["llm_dir_lazy_score"])) else np.nan,
                "llm_risk_headwind": float(latest_m["llm_new_risk_or_headwind_severity"]) if (latest_m and pd.notna(latest_m["llm_new_risk_or_headwind_severity"])) else np.nan,
                "b0_a1_pct_rank": float(latest_m["b0_a1_pct_rank"]) if (latest_m and pd.notna(latest_m["b0_a1_pct_rank"])) else np.nan,
            })

    df_tr = pd.DataFrame(trade_rows)
    yr_bps = df_tr.groupby("year")["contrib_bps"].sum().round(2).to_dict()
    df_19 = df_tr[df_tr["year"] == 2019].copy()
    fresh_19 = df_19.groupby("freshness")["contrib_bps"].sum().round(2).to_dict()
    dir_19 = df_19.groupby("direction")["contrib_bps"].sum().round(2).to_dict()
    ind_19 = df_19.groupby("industry_id")["contrib_bps"].sum().sort_values().round(2).to_dict()

    # Aggregate 2019 by stock
    st19 = df_19.groupby("security_id").agg(
        total_contrib_bps=("contrib_bps", "sum"),
        avg_dw_bps=("dw_bps", "mean"),
        n_rebals=("k", "nunique"),
        industry_id=("industry_id", "first"),
        mda_pub_date=("mda_pub_date", "last"),
        mda_pair_id=("mda_pair_id", "last"),
        llm_dir_lazy=("llm_dir_lazy", "last"),
        llm_risk_headwind=("llm_risk_headwind", "last"),
        b0_a1_pct_rank=("b0_a1_pct_rank", "last"),
        pct_stale=("freshness", lambda s: round(100.0 * float((s == "STALE_GT60TD").mean()), 1)),
    ).reset_index().sort_values("total_contrib_bps")
    st19["evidence_quotes"] = st19["mda_pair_id"].map(lambda pid: q_map.get(str(pid), ""))

    # Rebalance-date breakdown in 2019
    reb19 = df_19.groupby("signal_date")["contrib_bps"].sum().round(2).to_dict()

    info = {
        "strategy": label,
        "yearly_gross_diff_bps": yr_bps,
        "y2019_total_gross_bps": round(float(df_19["contrib_bps"].sum()), 2),
        "y2019_by_freshness_bps": fresh_19,
        "y2019_by_direction_bps": dir_19,
        "y2019_worst5_industries_bps": dict(list(ind_19.items())[:5]),
        "y2019_best5_industries_bps": dict(list(ind_19.items())[-5:]),
        "y2019_by_rebalance_date_bps": reb19,
        "y2019_top10_negative_stocks": st19.head(10).to_dict(orient="records"),
        "y2019_top5_positive_stocks": st19.tail(5).iloc[::-1].to_dict(orient="records"),
    }
    return df_tr, info


def main() -> None:
    t0 = time.time()
    mst_dir = t11_data_dir("masters")
    out_dir = t12_out_dir("fusion")

    print("[TS-T12-FGH 1/6] Loading Panel, Frozen A1, P2 & Full-DEV Enriched Masters...", flush=True)
    panel = load_v2_panel(panel_13y_path())
    scores_a1 = np.load(scores_a1_13y_path())["oos_scores"]
    a1_z = _standardize_a1_cs(panel, scores_a1)
    df_mda = pd.read_parquet(mst_dir / "t11_mda_enriched_dev.parquet")
    df_ir = pd.read_parquet(mst_dir / "t11_ir_enriched_dev.parquet")

    # Pre-registered clean signals (strictly matching commit 680e1a1!)
    df_mda["mda_dir_risk_clean"] = df_mda["llm_dir_lazy_score"].fillna(0.0) + 0.5 * df_mda["llm_new_risk_or_headwind_severity"].fillna(0.0)
    df_mda.loc[df_mda["llm_dir_lazy_score"].isna(), "mda_dir_risk_clean"] = np.nan
    df_mda["mda_abs_nodir"] = df_mda["llm_dir_lazy_score"].abs()
    df_ir["ir_hn1_negevas"] = (
        0.5 * (df_ir["llm_h_n1_spec_weighted_fwd"] - df_ir["llm_h_n1_spec_weighted_fwd"].mean()) / max(df_ir["llm_h_n1_spec_weighted_fwd"].std(), 1e-8)
        + 0.5 * (df_ir["llm_neg_evasiveness"] - df_ir["llm_neg_evasiveness"].mean()) / max(df_ir["llm_neg_evasiveness"].std(), 1e-8)
    )

    cfg = V2ResearchConfig(
        version_tag="T12-FUSION", cache_path=panel_13y_path(), output_dir=out_dir,
        test_years=WF_YEARS, dev_years=WF_YEARS, confirm_years=(2022, 2023, 2024, 2025),
    )
    wf_k = [int(k) for k in get_oos_rebalance_indices_v2(panel, cfg)]
    p2_hook = _make_p2_hook(panel)

    # Build strictly causal PIT trading-day tensors
    mda_365_z, mda_365_cov = _build_pit_score_tensor(panel, scores_a1, df_mda, "llm_mda_composite", max_age_days=365, use_time_decay=False)
    _, _, mda_365_age = build_pit_td_text_tensor(panel, scores_a1, df_mda, "llm_mda_composite", max_age_td=255, half_life_td=None)
    mda_60_z, mda_60_cov, _ = build_pit_td_text_tensor(panel, scores_a1, df_mda, "llm_mda_composite", max_age_td=60, half_life_td=None)
    mda_dec_z, mda_dec_cov, _ = build_pit_td_text_tensor(panel, scores_a1, df_mda, "llm_mda_composite", max_age_td=120, half_life_td=30.0)
    mda_clean_dec_z, mda_clean_dec_cov, _ = build_pit_td_text_tensor(panel, scores_a1, df_mda, "mda_dir_risk_clean", max_age_td=120, half_life_td=30.0)
    ir_60_z, ir_60_cov, _ = build_pit_td_text_tensor(panel, scores_a1, df_ir, "ir_hn1_negevas", max_age_td=60, half_life_td=None, extra_orth_cols=["b0_ir_count_180d"])

    def _avg_cov(cmat):
        return 100.0 * float(np.mean([cmat[k, panel.valid_mask[k]].mean() for k in wf_k]))

    print("[TS-T12-FGH 2/6] Running 4 Frozen Controls + 8 Pre-Registered Low-DoF Candidates...", flush=True)
    def _run_bt(name, sc, hook=None, post_fn=None, cfg_use=None, fee=None):
        c_u = cfg_use or cfg
        wfn = make_t07_portfolio_weight_fn(
            sc, c_u, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20,
            beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp",
            exact_ind_projection=True, ind_dev_cap=0.015, risk_policy_hook=hook, post_ema_overlay_fn=post_fn,
        )
        return run_v2_backtest(name, panel, wfn, c_u, flat_single_side_fee=fee)

    # Exact 8 pre-registered formal candidates from commit 680e1a1!
    m3_hook = _combine_policies(p2_hook, _make_mda_soft_penalty_hook(panel, df_mda, max_age_td=60, high_a1_only=False))
    m6_hook = _combine_policies(p2_hook, _make_mda_soft_penalty_hook(panel, df_mda, max_age_td=60, high_a1_only=True))
    cand_defs = [
        ("T12_M1_MDA_60td_Window", "F1_SHORT_WINDOW", a1_z + 0.10 * mda_60_z, p2_hook, None, _avg_cov(mda_60_cov)),
        ("T12_M2_MDA_Decay_PostScale", "F2_TIME_DECAY", a1_z + 0.15 * mda_dec_z, p2_hook, None, _avg_cov(mda_dec_cov)),
        ("T12_M3_MDA_RiskHeadwind_SoftPen", "F3_NEG_RISK_PEN", scores_a1, m3_hook, None, _avg_cov(mda_60_cov)),
        ("T12_M4_MDA_PostEMA_60td", "F4_POST_EMA", scores_a1, p2_hook, _make_post_ema_overlay(mda_60_z, 0.12), _avg_cov(mda_60_cov)),
        ("T12_M5_MDA_PostEMA_Decay", "F4_F2_POST_EMA_DECAY", scores_a1, p2_hook, _make_post_ema_overlay(mda_clean_dec_z, 0.15), _avg_cov(mda_clean_dec_cov)),
        ("T12_M6_MDA_HighA1_ConflictCut", "F6_CONFLICT_CUT", scores_a1, m6_hook, None, _avg_cov(mda_60_cov)),
        ("T12_M7_IR_PostEMA_NegEvas_HN1", "F5_IR_QUALITY", scores_a1, p2_hook, _make_post_ema_overlay(ir_60_z, 0.10), _avg_cov(ir_60_cov)),
        ("T12_M8_Dual_PostEMA_60td_Clean", "F4_DUAL_CLEAN", scores_a1, p2_hook, _make_post_ema_overlay(0.10 * mda_clean_dec_z + 0.08 * ir_60_z, 1.0), _avg_cov(mda_clean_dec_cov | ir_60_cov)),
    ]

    # Reuse already-completed Step 2 ledger if present to save 10 minutes while still building exact bt objects needed!
    ledger_p = out_dir / "t12_f_fusion_ledger_2016_2021.csv"
    if ledger_p.exists() and (out_dir / "t12_cumulative_excess_curves.csv").exists():
        print("  [CACHE HIT] Loading completed Step 2 ledger; running only core reference BTs (P2, F4b, M4, M7) for Steps 3-6...", flush=True)
        df_res = pd.read_csv(ledger_p)
        fm = df_res["Is_Formal_T12_Cand"] == True
        bt_f0 = _run_bt("C0_F0_B0_Prime_T09", scores_a1, hook=None)
        bt_p2 = _run_bt("C1_P2_TitleRules", scores_a1, hook=p2_hook)
        bt_f4b = _run_bt("C2_F4b_T11_MDA10_365d", a1_z + 0.10 * mda_365_z, hook=p2_hook)
        best_t12_row = df_res[fm].sort_values("IR", ascending=False).iloc[0]
        best_t12_name = str(best_t12_row["Strategy"])
        best_def_tmp = [c for c in cand_defs if c[0] == best_t12_name][0]
        bt_best_t12 = _run_bt(best_t12_name, best_def_tmp[2], hook=best_def_tmp[3], post_fn=best_def_tmp[4])
    else:
        bt_f0 = _run_bt("C0_F0_B0_Prime_T09", scores_a1, hook=None)
        bt_p2 = _run_bt("C1_P2_TitleRules", scores_a1, hook=p2_hook)
        bt_f4b = _run_bt("C2_F4b_T11_MDA10_365d", a1_z + 0.10 * mda_365_z, hook=p2_hook)
        bt_p2_std = _run_bt("C3_P2_StdA1_ZeroText", a1_z, hook=p2_hook)

        bt_map: Dict[str, Any] = {
            "C0_F0_B0_Prime_T09": bt_f0,
            "C1_P2_TitleRules": bt_p2,
            "C2_F4b_T11_MDA10_365d": bt_f4b,
            "C3_P2_StdA1_ZeroText": bt_p2_std,
        }
        rows: List[Dict[str, Any]] = [
            _eval_row("C0_F0_B0_Prime_T09", "FROZEN_CONTROL", False, bt_f0, bt_f0, bt_p2, bt_f4b, 0.0),
            _eval_row("C1_P2_TitleRules", "FROZEN_CONTROL", False, bt_p2, bt_f0, bt_p2, bt_f4b, 0.0),
            _eval_row("C2_F4b_T11_MDA10_365d", "T11_HISTORICAL", False, bt_f4b, bt_f0, bt_p2, bt_f4b, _avg_cov(mda_365_cov)),
            _eval_row("C3_P2_StdA1_ZeroText", "ZERO_TEXT_INVARIANCE", False, bt_p2_std, bt_f0, bt_p2, bt_f4b, 0.0),
        ]
        for nm, fam, sc, hk, pfn, covp in cand_defs:
            bt = _run_bt(nm, sc, hook=hk, post_fn=pfn)
            bt_map[nm] = bt
            rows.append(_eval_row(nm, fam, True, bt, bt_f0, bt_p2, bt_f4b, covp))

        df_res = pd.DataFrame(rows)
        fm = df_res["Is_Formal_T12_Cand"] == True
        df_res["Holm_p_vs_P2_M8"] = np.nan
        df_res["Holm_p_vs_P2_M22_MergedT11"] = np.nan
        p_m8 = df_res.loc[fm, "NW_p_vs_P2"].to_numpy(dtype=np.float64)
        df_res.loc[fm, "Holm_p_vs_P2_M8"] = _holm_adjust(p_m8)
        df_res.loc[fm, "Holm_p_vs_P2_M22_MergedT11"] = [round(min(1.0, float(pv) * 22.0), 4) for pv in p_m8]
        df_res.to_csv(ledger_p, index=False)

        curve_d = {"date": list(bt_p2.dates)}
        bn = np.asarray(bt_p2.bench_nav, dtype=np.float64)
        for k_nm, bt_obj in bt_map.items():
            nav_a = np.asarray(bt_obj.nav, dtype=np.float64)
            curve_d[k_nm] = np.round((nav_a / bn) - 1.0, 6)
        pd.DataFrame(curve_d).to_csv(out_dir / "t12_cumulative_excess_curves.csv", index=False)

        best_t12_row = df_res[fm].sort_values("IR", ascending=False).iloc[0]
        best_t12_name = str(best_t12_row["Strategy"])
        bt_best_t12 = bt_map[best_t12_name]
    print(f"  Best T12 formal candidate on DEV WF: {best_t12_name} (IR={best_t12_row['IR']}, ΔvsP2={best_t12_row['Delta_vs_P2_bps']}bp, NW_p={best_t12_row['NW_p_vs_P2']})", flush=True)

    print("[TS-T12-FGH 3/6] Running G3 10-Type Matched Placebos (F4b + Best T12 + 100-Seed Vectorized)...", flush=True)
    # First: 100-seed vectorized active-tilt placebos for BOTH F4b (365d) AND MDA 60td AND IR 60td!
    vec_pl = {
        "F4b_MDA_365d": _vectorized_100seed_placebos(panel, bt_p2, mda_365_z, mda_365_cov, wf_k, n_seeds=100),
        "T12_MDA_60td": _vectorized_100seed_placebos(panel, bt_p2, mda_60_z, mda_60_cov, wf_k, n_seeds=100),
        "T12_MDA_Clean_Decay": _vectorized_100seed_placebos(panel, bt_p2, mda_clean_dec_z, mda_clean_dec_cov, wf_k, n_seeds=100),
        "T12_IR_60td": _vectorized_100seed_placebos(panel, bt_p2, ir_60_z, ir_60_cov, wf_k, n_seeds=100),
    }

    # Full-QP 10-Type Placebo Battery for F4b (filling T11's gap!) AND Best T12 candidate (M7 IR)!
    # Types 1-4: 12-seed Full-QP for F4b (CS_Perm, WithinIndExch_Perm, Persistent_EventLevel) + M7 IR (CS_Perm)!
    exch_is_sz = np.array([str(c).startswith("sz.") for c in panel.stock_codes], dtype=int)
    pl_qp_rows = []
    for seed in range(4001, 4013):
        rng = np.random.default_rng(seed)
        p_f4b_cs = np.zeros_like(mda_365_z)
        p_f4b_ie = np.zeros_like(mda_365_z)
        p_m7_cs = np.zeros_like(ir_60_z)
        for k in wf_k:
            cm = mda_365_cov[k]
            if int(cm.sum()) > 1:
                p_f4b_cs[k, cm] = rng.permutation(mda_365_z[k, cm])
                slots = np.where(cm)[0]
                sids = panel.member_idx[k, slots]
                ie = panel.industry_id[k, slots].astype(int) * 2 + exch_is_sz[sids]
                vals = mda_365_z[k, slots].copy()
                for g in np.unique(ie):
                    ig = np.where(ie == g)[0]
                    if len(ig) > 1:
                        vals[ig] = rng.permutation(vals[ig])
                p_f4b_ie[k, slots] = vals
            cir = ir_60_cov[k]
            if int(cir.sum()) > 1:
                p_m7_cs[k, cir] = rng.permutation(ir_60_z[k, cir])

        # PL4: Persistent event-level firm-year shuffle (preserves EXACT autocorrelation & turnover profile!)
        df_mda_shuf = df_mda.copy()
        df_mda_shuf["llm_mda_composite"] = df_mda_shuf.groupby("pub_year")["llm_mda_composite"].transform(lambda s: rng.permutation(s.values))
        p_f4b_pers, _ = _build_pit_score_tensor(panel, scores_a1, df_mda_shuf, "llm_mda_composite", max_age_days=365)

        for pl_name, sc_p, pfn_p in [
            ("F4b_PL1_CS_Perm", a1_z + 0.10 * p_f4b_cs, None),
            ("F4b_PL2_Within_IndExch_Perm", a1_z + 0.10 * p_f4b_ie, None),
            ("F4b_PL4_Persistent_EventLevel", a1_z + 0.10 * p_f4b_pers, None),
            ("M7_IR_60td_PL1_CS_Perm", scores_a1, _make_post_ema_overlay(p_m7_cs, 0.10)),
        ]:
            bt_p = _run_bt(f"{pl_name}_s{seed}", sc_p, hook=p2_hook, post_fn=pfn_p)
            mp = full_portfolio_metrics(bt_p.dates, bt_p.nav, bt_p.bench_nav, WF_START, WF_END, bt_p.rebal_dates, bt_p.rebal_turnovers)
            pl_qp_rows.append({
                "placebo_type": pl_name, "seed": seed,
                "ann_excess": round(mp["Ann_Excess_Geo"], 6), "ir": round(mp["IR"], 4),
                "turnover_1w": round(mp["Ann_OneWay_Turnover"], 4),
            })

    # Types 5-10 Deterministic Mechanistic Placebos (Full QP!)
    # PL6: Date-delayed +60td (shift pub_date forward by 90 calendar days ~ 60td!)
    df_mda_del = df_mda.copy()
    df_mda_del["pub_date"] = (pd.to_datetime(df_mda_del["pub_date"]) + pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d")
    mda_del_60, _, _ = build_pit_td_text_tensor(panel, scores_a1, df_mda_del[df_mda_del["pub_date"] <= WF_END], "llm_mda_composite", max_age_td=60)
    # PL7: Event presence dummy (+1 for covered, 0 uncovered)
    mda_pres_60 = np.where(mda_60_cov, 1.0, 0.0)
    # PL8: Traditional lexical/similarity baseline (neg_novel_sent_ratio for MD&A; rule_net_score for IR!)
    mda_lex_365, _ = _build_pit_score_tensor(panel, scores_a1, df_mda, "neg_novel_sent_ratio", max_age_days=365)
    mda_lex_60, _, _ = build_pit_td_text_tensor(panel, scores_a1, df_mda, "neg_novel_sent_ratio", max_age_td=60)
    ir_lex_60, _, _ = build_pit_td_text_tensor(panel, scores_a1, df_ir, "rule_net_score", max_age_td=60, extra_orth_cols=["b0_ir_count_180d"])
    # PL9: No-history IR (raw single-doc rule / forward score without prior delta)
    ir_nohist_60, _, _ = build_pit_td_text_tensor(panel, scores_a1, df_ir, "llm_forward_outlook_score", max_age_td=60, extra_orth_cols=["b0_ir_count_180d"])
    # PL10: Unsigned magnitude (no directionality: abs(dir_lazy))
    mda_nodir_60, _, _ = build_pit_td_text_tensor(panel, scores_a1, df_mda, "mda_abs_nodir", max_age_td=60)
    # PL5: Turnover-matched non-semantic persistent signal (annualized trailing 20d volatility rank orthogonalized vs A1)
    df_mda_nonsem = df_mda.copy()
    df_mda_nonsem["nonsem_neg_vol"] = -pd.to_numeric(df_mda_nonsem["b0_pre_vol_20d"], errors="coerce")
    mda_nonsem_365, _ = _build_pit_score_tensor(panel, scores_a1, df_mda_nonsem, "nonsem_neg_vol", max_age_days=365)

    det_placebos = [
        ("PL5_NonSemantic_Persistent_365d", a1_z + 0.10 * mda_nonsem_365, None),
        ("PL6_DateDelayed_Plus60td_PostEMA", scores_a1, _make_post_ema_overlay(mda_del_60, 0.12)),
        ("PL7_EventPresence_Dummy_60td", scores_a1, _make_post_ema_overlay(mda_pres_60, 0.12)),
        ("PL8a_Trad_RawLazyPrices_365d", a1_z + 0.10 * mda_lex_365, None),
        ("PL8b_Trad_RawLazyPrices_60td_PostEMA", scores_a1, _make_post_ema_overlay(mda_lex_60, 0.12)),
        ("PL8c_Trad_IR_LexicalRule_60td_PostEMA", scores_a1, _make_post_ema_overlay(ir_lex_60, 0.10)),
        ("PL9_IR_SingleFwd_60td_PostEMA", scores_a1, _make_post_ema_overlay(ir_nohist_60, 0.10)),
        ("PL10_NoDirection_AbsChange_60td_PostEMA", scores_a1, _make_post_ema_overlay(mda_nodir_60, 0.12)),
    ]
    det_pl_rows = []
    for nm, sc_d, pfn_d in det_placebos:
        bt_d = _run_bt(nm, sc_d, hook=p2_hook, post_fn=pfn_d)
        det_pl_rows.append(_eval_row(nm, "DETERMINISTIC_PLACEBO", False, bt_d, bt_f0, bt_p2, bt_f4b))
    pd.DataFrame(pl_qp_rows).to_csv(out_dir / "t12_g3_full_qp_random_placebos.csv", index=False)
    pd.DataFrame(det_pl_rows).to_csv(out_dir / "t12_g3_deterministic_placebos.csv", index=False)

    print("[TS-T12-FGH 4/6] Running G1/G4 Init-Period (2013 vs 2016), Anchor-Shift & Cost-Stress Robustness...", flush=True)
    rob_rows = []
    # 1. Cost stress (0.0x, 1.0x, 1.5x, 2.0x) on P2, F4b, and Best T12 candidate!
    best_def = [c for c in cand_defs if c[0] == best_t12_name][0]
    for mult_c, fee_val in [("0.0x_ZeroCost", 0.0), ("1.0x_BaseCost", None), ("1.5x_StressCost", 0.00225), ("2.0x_HeavyCost", 0.0030)]:
        bt_p2_c = _run_bt(f"P2_{mult_c}", scores_a1, hook=p2_hook, fee=fee_val)
        bt_f4_c = _run_bt(f"F4b_{mult_c}", a1_z + 0.10 * mda_365_z, hook=p2_hook, fee=fee_val)
        bt_bt_c = _run_bt(f"BestT12_{mult_c}", best_def[2], hook=best_def[3], post_fn=best_def[4], fee=fee_val)
        for snm, bts in [("P2", bt_p2_c), ("F4b", bt_f4_c), (best_t12_name, bt_bt_c)]:
            ms = full_portfolio_metrics(bts.dates, bts.nav, bts.bench_nav, WF_START, WF_END, bts.rebal_dates, bts.rebal_turnovers)
            pr = paired_strategy_comparison(bts.dates, bts.nav, bt_p2_c.nav, bt_p2_c.bench_nav, WF_START, WF_END, n_boot=400)
            rob_rows.append({
                "check": f"CostStress_{mult_c}", "strategy": snm,
                "ann_excess": round(ms["Ann_Excess_Geo"], 5), "ir": round(ms["IR"], 4),
                "turnover_1w": round(ms["Ann_OneWay_Turnover"], 4),
                "delta_vs_p2_bps": round(pr["geo_excess_diff"] * 1e4, 2),
                "delta_ir_vs_p2": round(pr["ir_diff"], 4), "nw_p_vs_p2": round(pr["arith_diff_nw_p"], 4),
            })

    # 2. Full 2013-2021 Init sliced to 2016-2021!
    cfg_13 = V2ResearchConfig(
        version_tag="T12-INIT13", cache_path=panel_13y_path(), output_dir=out_dir,
        test_years=tuple(range(2013, 2022)), dev_years=tuple(range(2013, 2022)), confirm_years=(2022, 2023, 2024, 2025),
    )
    bt_p2_13 = _run_bt("P2_Init2013", scores_a1, hook=p2_hook, cfg_use=cfg_13)
    bt_f4_13 = _run_bt("F4b_Init2013", a1_z + 0.10 * mda_365_z, hook=p2_hook, cfg_use=cfg_13)
    bt_bt_13 = _run_bt("BestT12_Init2013", best_def[2], hook=best_def[3], post_fn=best_def[4], cfg_use=cfg_13)
    for snm, bts in [("P2", bt_p2_13), ("F4b", bt_f4_13), (best_t12_name, bt_bt_13)]:
        ms = full_portfolio_metrics(bts.dates, bts.nav, bts.bench_nav, WF_START, WF_END, bts.rebal_dates, bts.rebal_turnovers)
        pr = paired_strategy_comparison(bts.dates, bts.nav, bt_p2_13.nav, bt_p2_13.bench_nav, WF_START, WF_END, n_boot=400)
        rob_rows.append({
            "check": "Init2013_Sliced_2016_2021", "strategy": snm,
            "ann_excess": round(ms["Ann_Excess_Geo"], 5), "ir": round(ms["IR"], 4),
            "turnover_1w": round(ms["Ann_OneWay_Turnover"], 4),
            "delta_vs_p2_bps": round(pr["geo_excess_diff"] * 1e4, 2),
            "delta_ir_vs_p2": round(pr["ir_diff"], 4), "nw_p_vs_p2": round(pr["arith_diff_nw_p"], 4),
        })

    # 2b. Biweekly Anchor-Date Shift Sensitivity (rebalance on odd vs even weekly step!)
    def _run_bt_anchor_shift(name, sc, hook=None, post_fn=None):
        wfn = make_t07_portfolio_weight_fn(
            sc, cfg, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20,
            beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp",
            exact_ind_projection=True, ind_dev_cap=0.015, risk_policy_hook=hook, post_ema_overlay_fn=post_fn,
            rebalance_stride=2,
        )
        cfg_wk = V2ResearchConfig(
            version_tag="T12-ANCHOR", cache_path=panel_13y_path(), output_dir=out_dir,
            test_years=WF_YEARS, dev_years=WF_YEARS, confirm_years=(2022, 2023, 2024, 2025),
            horizon_steps=1,
        )
        # Wrapper skips step 0 to shift biweekly anchor by +1 week!
        def _shifted_fn(k, signal_date, panel_obj, cur_w, state):
            c_step = int(state.get("_shift_step", 0))
            state["_shift_step"] = c_step + 1
            if c_step == 0:
                return wfn(k, signal_date, panel_obj, cur_w, state)
            if c_step % 2 == 1:
                return wfn(k, signal_date, panel_obj, cur_w, state)
            return dict(cur_w) if cur_w else wfn(k, signal_date, panel_obj, cur_w, state)
        return run_v2_backtest(name, panel, _shifted_fn, cfg_wk)

    bt_p2_sh = _run_bt_anchor_shift("P2_Shift1W", scores_a1, hook=p2_hook)
    bt_f4_sh = _run_bt_anchor_shift("F4b_Shift1W", a1_z + 0.10 * mda_365_z, hook=p2_hook)
    bt_bt_sh = _run_bt_anchor_shift("BestT12_Shift1W", best_def[2], hook=best_def[3], post_fn=best_def[4])
    for snm, bts in [("P2", bt_p2_sh), ("F4b", bt_f4_sh), (best_t12_name, bt_bt_sh)]:
        ms = full_portfolio_metrics(bts.dates, bts.nav, bts.bench_nav, WF_START, WF_END, bts.rebal_dates, bts.rebal_turnovers)
        pr = paired_strategy_comparison(bts.dates, bts.nav, bt_p2_sh.nav, bt_p2_sh.bench_nav, WF_START, WF_END, n_boot=400)
        rob_rows.append({
            "check": "Biweekly_Anchor_Shift_Plus1W", "strategy": snm,
            "ann_excess": round(ms["Ann_Excess_Geo"], 5), "ir": round(ms["IR"], 4),
            "turnover_1w": round(ms["Ann_OneWay_Turnover"], 4),
            "delta_vs_p2_bps": round(pr["geo_excess_diff"] * 1e4, 2),
            "delta_ir_vs_p2": round(pr["ir_diff"], 4), "nw_p_vs_p2": round(pr["arith_diff_nw_p"], 4),
        })

    # 3. Leave-One-Year-Out (LOYO) on daily active return diff (BestT12 - P2 and F4b - P2)
    loyo_rows = []
    dates_arr = np.asarray(bt_p2.dates).astype(str)
    yrs_arr = np.array([int(d[:4]) for d in dates_arr])
    r_p2 = np.diff(bt_p2.nav) / bt_p2.nav[:-1]
    r_bn = np.diff(bt_p2.bench_nav) / bt_p2.bench_nav[:-1]
    for snm, bts in [("F4b", bt_f4b), (best_t12_name, bt_best_t12)]:
        r_s = np.diff(bts.nav) / bts.nav[:-1]
        for drop_y in range(2016, 2022):
            m_y = yrs_arr[1:] != drop_y
            ex_s = r_s[m_y] - r_bn[m_y]
            ex_p = r_p2[m_y] - r_bn[m_y]
            d_ann = float(np.mean(ex_s - ex_p) * 242.0 * 1e4)
            ir_s = float(np.mean(ex_s) / max(np.std(ex_s, ddof=1), 1e-12) * np.sqrt(242.0))
            ir_p = float(np.mean(ex_p) / max(np.std(ex_p, ddof=1), 1e-12) * np.sqrt(242.0))
            loyo_rows.append({"strategy": snm, "dropped_year": drop_y, "delta_arith_bps_vs_p2": round(d_ann, 2), "delta_ir_vs_p2": round(ir_s - ir_p, 4)})
    pd.DataFrame(rob_rows).to_csv(out_dir / "t12_g4_cost_and_init_robustness.csv", index=False)
    pd.DataFrame(loyo_rows).to_csv(out_dir / "t12_g4_loyo_robustness.csv", index=False)

    print("[TS-T12-FGH 5/6] Running TS-T12-H 2019 Negative-Contribution Deep-Dive Attribution + 50x 2022 Perturbation Check...", flush=True)
    df_tr_f4b, attr_f4b_19 = _run_2019_deep_attribution(panel, cfg, bt_f4b, bt_p2, df_mda, mda_365_age, "C2_F4b_T11_MDA10_365d")
    df_tr_best, attr_best_19 = _run_2019_deep_attribution(panel, cfg, bt_best_t12, bt_p2, df_mda, mda_365_age, best_t12_name)
    df_tr_f4b[df_tr_f4b["year"] == 2019].to_csv(out_dir / "t12_h_2019_f4b_trade_attribution.csv", index=False)
    df_tr_best[df_tr_best["year"] == 2019].to_csv(out_dir / "t12_h_2019_best_t12_trade_attribution.csv", index=False)

    # 50x 2022 price perturbation invariance test!
    cal_str = np.asarray(panel.cal_dates).astype(str)
    m22 = cal_str > WF_END
    orig_o, orig_c, orig_b = panel.hfq_open[m22].copy(), panel.hfq_close[m22].copy(), panel.bench_h00905[m22].copy()
    panel.hfq_open[m22] *= 50.0; panel.hfq_close[m22] *= 50.0; panel.bench_h00905[m22] *= 50.0
    _, attr_best_19_pert = _run_2019_deep_attribution(panel, cfg, bt_best_t12, bt_p2, df_mda, mda_365_age, best_t12_name)
    panel.hfq_open[m22], panel.hfq_close[m22], panel.bench_h00905[m22] = orig_o, orig_c, orig_b
    inv_2022 = (attr_best_19["yearly_gross_diff_bps"] == attr_best_19_pert["yearly_gross_diff_bps"])

    # Drop top-5 stocks / top-1 industry / top-3 rebalance dates concentration check on Best T12 & F4b!
    conc_checks = {}
    for nm_c, df_tc in [("F4b", df_tr_f4b), (best_t12_name, df_tr_best)]:
        tot_bp = float(df_tc["contrib_bps"].sum()) / 6.0
        by_s = df_tc.groupby("security_id")["contrib_bps"].sum().sort_values(ascending=False)
        by_i = df_tc.groupby("industry_id")["contrib_bps"].sum().sort_values(ascending=False)
        by_r = df_tc.groupby("signal_date")["contrib_bps"].sum().sort_values(ascending=False)
        conc_checks[nm_c] = {
            "ann_gross_diff_bps": round(tot_bp, 2),
            "ex_top5_stocks_ann_bps": round((float(df_tc["contrib_bps"].sum()) - float(by_s.head(5).sum())) / 6.0, 2),
            "ex_top1_ind_ann_bps": round((float(df_tc["contrib_bps"].sum()) - float(by_i.head(1).sum())) / 6.0, 2),
            "ex_top3_rebals_ann_bps": round((float(df_tc["contrib_bps"].sum()) - float(by_r.head(3).sum())) / 6.0, 2),
        }

    # Summarize Full-QP random placebo distributions cleanly
    df_plq = pd.DataFrame(pl_qp_rows)
    qp_pl_summary = {}
    ref_irs = {
        "F4b_PL1_CS_Perm": float(df_res.loc[df_res["Strategy"] == "C2_F4b_T11_MDA10_365d", "IR"].iloc[0]),
        "F4b_PL2_Within_IndExch_Perm": float(df_res.loc[df_res["Strategy"] == "C2_F4b_T11_MDA10_365d", "IR"].iloc[0]),
        "F4b_PL4_Persistent_EventLevel": float(df_res.loc[df_res["Strategy"] == "C2_F4b_T11_MDA10_365d", "IR"].iloc[0]),
        "M7_IR_60td_PL1_CS_Perm": float(df_res.loc[df_res["Strategy"] == "T12_M7_IR_PostEMA_NegEvas_HN1", "IR"].iloc[0]),
    }
    for ptype, g in df_plq.groupby("placebo_type"):
        ri = ref_irs[str(ptype)]
        arr = g["ir"].to_numpy(dtype=np.float64)
        qp_pl_summary[str(ptype)] = {
            "real_ir": ri, "n_seeds": int(len(arr)),
            "pl_mean_ir": round(float(arr.mean()), 4), "pl_std_ir": round(float(arr.std()), 4),
            "pl_max_ir": round(float(arr.max()), 4),
            "pl_mean_to": round(float(g["turnover_1w"].mean()), 4),
            "beats_n": int(np.sum(ri > arr)),
            "emp_p": round(float((1 + int(np.sum(arr >= ri))) / (len(arr) + 1)), 4),
        }

    print("[TS-T12-FGH 6/6] Saving Complete Fusion, Placebo & 2019 Attribution Summary JSON...", flush=True)
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "protocol_git_commit": "680e1a1d651c1d7604f31c7e3ce41865970409e8",
        "sample_split": "DEV_WF_2016_2021_ONLY",
        "text_confirm_2022_2025_sealed": True,
        "best_t12_formal_candidate": best_t12_row.to_dict(),
        "vectorized_100seed_placebos": vec_pl,
        "full_qp_random_placebos": qp_pl_summary,
        "concentration_drop_checks": conc_checks,
        "attribution_2019_f4b": attr_f4b_19,
        "attribution_2019_best_t12": attr_best_19,
        "invariant_to_50x_2022_price_perturbation": bool(inv_2022),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "t12_fgh_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== TS-T12-F COMPLETE FUSION LEDGER (4 CONTROLS + 8 PRE-REGISTERED CANDIDATES) ===")
    cols = ["Strategy", "Ann_Excess_Geo", "IR", "Turnover_1W", "Excess_2017_2021", "Delta_vs_P2_bps", "Delta_IR_vs_P2", "NW_t_vs_P2", "NW_p_vs_P2", "Holm_p_vs_P2_M8", "Delta_vs_F4b_bps"]
    print(df_res[cols].to_string(index=False))
    print("\n=== DETERMINISTIC PLACEBOS (PL5-PL10) ===")
    print(pd.DataFrame(det_pl_rows)[["Strategy", "Ann_Excess_Geo", "IR", "Turnover_1W", "Delta_vs_P2_bps", "NW_p_vs_P2"]].to_string(index=False))
    print("\n=== FULL-QP RANDOM PLACEBOS (PL1, PL2, PL4) ===")
    print(json.dumps(qp_pl_summary, indent=2))
    print("\n=== 2019 ATTRIBUTION SUMMARY (F4b vs Best T12) ===")
    print("F4b 2019:", attr_f4b_19["yearly_gross_diff_bps"], attr_f4b_19["y2019_by_freshness_bps"], attr_f4b_19["y2019_by_direction_bps"])
    print(best_t12_name, "2019:", attr_best_19["yearly_gross_diff_bps"], attr_best_19["y2019_by_freshness_bps"], attr_best_19["y2019_by_direction_bps"])
    print("2022 Perturbation Invariant:", inv_2022)


if __name__ == "__main__":
    main()
