"""TS-T08-G: Two-Stage Alpha Modeling, Market Pre-Pricing Forensics, Conditional Event-Subset
Factor Tests & Frozen B0_Prime Portfolio Fusion (Strictly DEV OOF 2016-2021!).

Upgraded for TS-T08 Round-1 (Part IV):
  - Automatically detects and evaluates real Colab `M6_Qwen3_Embedding_0.6B`, `M6_BGE_M3`,
    and (when full-DEV exists) `M7_Qwen3_4B_Extraction` OOF factors from TS-T08-F across G2, G3, and G4!
  - Explicitly marks absent Colab models as `PENDING` (ZERO silent fallback to local `bge-small-zh`!).
  - Supports `--oof-path`, `--out-dir`, and `--skip-portfolio` for isolated synthetic mock E2E verification!
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.backtest import get_oos_rebalance_indices_v2, run_v2_backtest
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v2.portfolio import compute_base_weights
from tscs_alpha.v3.evaluation.event_study import two_way_clustered_mean_inference
from tscs_alpha.v3.evaluation.metrics import newey_west_t, rank_ic
from tscs_alpha.v3.evaluation.protocol import full_portfolio_metrics, paired_strategy_comparison
from tscs_alpha.v3.paths import (
    panel_13y_path,
    scores_a1_13y_path,
    t08_fundamentals_dir,
    t08_out_dir,
)
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn

DEV_OOF_START = "2016-01-01"
DEV_OOF_END = "2021-12-31"


def make_b0_prime_weight_fn(scores: np.ndarray, cfg: V2ResearchConfig, custom_hook=None):
    return make_t07_portfolio_weight_fn(
        scores,
        cfg,
        ema_alpha=0.30,
        hyst_buy_pct=0.65,
        hyst_sell_pct=0.35,
        ntr_rel=0.20,
        beta_method="ewma_shrunk",
        beta_bounds=(0.95, 1.05),
        beta_ctrl_mode="hard_qp",
        exact_ind_projection=True,
        custom_hook=custom_hook,
    )


def _compute_post_open_returns_and_vol(panel, df: pd.DataFrame, lag_days: int = 0) -> pd.DataFrame:
    cal = np.asarray(panel.cal_dates).astype(str)
    cal_to_idx = {d: i for i, d in enumerate(cal)}
    codes = np.asarray(panel.stock_codes).astype(str)
    code_to_sid = {c.split(".")[1]: i for i, c in enumerate(codes)}
    n_cal = len(cal)

    out = df.copy()
    ex_cols: Dict[int, List[float]] = {h: [] for h in (1, 2, 5, 10, 20, 60)}
    can_buy_l = []
    for row in out.itertuples(index=False):
        sid = code_to_sid.get(str(row.stock_code).zfill(6))
        t0_str = str(getattr(row, "t0", ""))[:10]
        t0 = cal_to_idx.get(t0_str)
        if sid is None or t0 is None or (t0 + lag_days) >= n_cal - 1:
            can_buy_l.append(False)
            for h in ex_cols:
                ex_cols[h].append(np.nan)
            continue
        t_exec = t0 + int(lag_days)
        p0 = float(panel.hfq_open[t_exec, sid])
        b0 = float(panel.bench_h00905[t_exec])
        can_buy_l.append(bool(panel.can_buy_open[t_exec, sid]))
        for h in ex_cols:
            te = t_exec + h
            if te < n_cal and cal[te] <= DEV_OOF_END and np.isfinite(p0) and p0 > 0 and np.isfinite(b0) and b0 > 0:
                pe = float(panel.hfq_open[te, sid])
                be = float(panel.bench_h00905[te])
                ex_cols[h].append(float((pe / p0 - 1.0) - (be / b0 - 1.0)) if (np.isfinite(pe) and pe > 0 and np.isfinite(be)) else np.nan)
            else:
                ex_cols[h].append(np.nan)

    suffix = "" if lag_days == 0 else f"_lag{lag_days}"
    out[f"can_buy_exec{suffix}"] = can_buy_l
    for h, vals in ex_cols.items():
        out[f"post_ex_{h}d{suffix}"] = vals
    return out


def _residualize_series(y: np.ndarray, ind: np.ndarray, controls: np.ndarray) -> np.ndarray:
    m = np.isfinite(y) & np.all(np.isfinite(controls), axis=1)
    out = np.full(len(y), np.nan, dtype=np.float64)
    if int(m.sum()) < 25:
        return out
    yi, indi, ci = y[m], ind[m], controls[m]
    uniq = np.unique(indi)
    X = np.hstack([(indi[:, None] == uniq[None, :]).astype(np.float64), ci])
    beta, *_ = np.linalg.lstsq(X, yi, rcond=None)
    out[m] = yi - X @ beta
    return out


def run_g2_prepricing_audit(df: pd.DataFrame) -> pd.DataFrame:
    cand_factors = [
        ("OOF_F1_Numeric_Quality", "oof_f1_num"),
        ("OOF_F1_TFIDF_Text_Resid", "oof_f1_tfidf_resid"),
        ("OOF_F1_BGE_Small_Resid", "oof_f1_bge_resid"),
        ("OOF_F1_BGE_Small_Full", "oof_f1_bge_full"),
        ("OOF_F1_Qwen3_0.6B_Resid", "oof_f1_qwen3_resid"),
        ("OOF_F1_Qwen3_0.6B_Full", "oof_f1_qwen3_full"),
        ("OOF_F1_BGE_M3_Resid", "oof_f1_bgem3_resid"),
        ("OOF_F1_BGE_M3_Full", "oof_f1_bgem3_full"),
        ("OOF_F1_M7_Qwen3_4B_Resid", "oof_f1_m7_llm_resid"),
    ]
    rows = []
    for f_label, col in cand_factors:
        if col not in df.columns:
            continue
        sub = df[df[col].notna()].copy()
        if len(sub) < 100:
            continue
        sub["q_bin"] = sub.groupby("quarter_key")[col].transform(
            lambda s: pd.qcut(s.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]) if len(s) >= 15 else np.nan
        )
        for qv in (1, 3, 5):
            g = sub[sub["q_bin"] == qv]
            rows.append({
                "Factor": f_label,
                "Quintile": f"Q{qv}",
                "N": int(len(g)),
                "Pre10_Ret_Pct": round(100.0 * float(g["pre10"].mean()), 3),
                "React_Gap_Pct": round(100.0 * float(g["react"].mean()), 3),
                "Can_Buy_Open_Pct": round(100.0 * float(g["can_buy_exec"].mean()), 2),
                "Post_Ex_1d_Pct": round(100.0 * float(g["post_ex_1d"].mean()), 3),
                "Post_Ex_5d_Pct": round(100.0 * float(g["post_ex_5d"].mean()), 3),
                "Post_Ex_20d_Pct": round(100.0 * float(g["post_ex_20d"].mean()), 3),
                "Post_Ex_60d_Pct": round(100.0 * float(g["post_ex_60d"].mean()), 3),
            })
        g5, g1 = sub[sub["q_bin"] == 5], sub[sub["q_bin"] == 1]
        tw5 = two_way_clustered_mean_inference(g5["post_ex_20d"].to_numpy(), g5["t0"].to_numpy(), g5["stock_code"].to_numpy())
        tw1 = two_way_clustered_mean_inference(g1["post_ex_20d"].to_numpy(), g1["t0"].to_numpy(), g1["stock_code"].to_numpy())
        se_diff = float(np.sqrt(max(tw5.get("se", 0.0) ** 2 + tw1.get("se", 0.0) ** 2, 1e-12)))
        diff20 = float(g5["post_ex_20d"].mean() - g1["post_ex_20d"].mean())
        rows.append({
            "Factor": f_label,
            "Quintile": "Q5_minus_Q1",
            "N": int(len(g5) + len(g1)),
            "Pre10_Ret_Pct": round(100.0 * float(g5["pre10"].mean() - g1["pre10"].mean()), 3),
            "React_Gap_Pct": round(100.0 * float(g5["react"].mean() - g1["react"].mean()), 3),
            "Can_Buy_Open_Pct": round(100.0 * float(g5["can_buy_exec"].mean() - g1["can_buy_exec"].mean()), 2),
            "Post_Ex_1d_Pct": round(100.0 * float(g5["post_ex_1d"].mean() - g1["post_ex_1d"].mean()), 3),
            "Post_Ex_5d_Pct": round(100.0 * float(g5["post_ex_5d"].mean() - g1["post_ex_5d"].mean()), 3),
            "Post_Ex_20d_Pct": round(100.0 * diff20, 3),
            "Post_Ex_60d_Pct": round(100.0 * float(g5["post_ex_60d"].mean() - g1["post_ex_60d"].mean()), 3),
            "Spread20_TwoWay_t": round(diff20 / se_diff, 3),
        })
    return pd.DataFrame(rows)


def run_g3_event_subset_factor_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Conditional event-stock factor tests (NEVER zero-fills non-event stocks!)."""
    factors = [
        ("OOF_F1_Numeric_Quality", "oof_f1_num", 1.0),
        ("OOF_F1_TFIDF_Resid", "oof_f1_tfidf_resid", 1.0),
        ("OOF_F1_DeNum_Resid", "oof_f1_denum_resid", 1.0),
        ("OOF_F1_BGE_Small_Resid", "oof_f1_bge_resid", 1.0),
        ("OOF_F1_BGE_Small_Full", "oof_f1_bge_full", 1.0),
        ("OOF_F1_Qwen3_0.6B_Resid", "oof_f1_qwen3_resid", 1.0),
        ("OOF_F1_Qwen3_0.6B_Full", "oof_f1_qwen3_full", 1.0),
        ("OOF_F1_BGE_M3_Resid", "oof_f1_bgem3_resid", 1.0),
        ("OOF_F1_BGE_M3_Full", "oof_f1_bgem3_full", 1.0),
        ("OOF_F1_M7_Qwen3_4B_Resid", "oof_f1_m7_llm_resid", 1.0),
        ("OOF_F2_BGE_Small_Resid", "oof_f2_bge_resid", 1.0),
        ("OOF_F2_Qwen3_0.6B_Resid", "oof_f2_qwen3_resid", 1.0),
        ("OOF_F2_BGE_M3_Resid", "oof_f2_bgem3_resid", 1.0),
        ("OOF_F4_Downside_Risk_Neg", "oof_f4_downside_prob", -1.0),
    ]
    rows = []
    for fname, fcol, sign in factors:
        if fcol not in df.columns:
            rows.append({"Factor": fname, "Horizon": "20d", "Status": "PENDING"})
            continue
        for h, lag_tag in [(1, ""), (2, ""), (5, ""), (10, ""), (20, ""), (60, ""), (20, "_lag1")]:
            rcol = f"post_ex_{h}d{lag_tag}"
            sub = df[df[fcol].notna() & df[rcol].notna() & df["v2_z_pit"].notna()].copy()
            if len(sub) < 60:
                continue
            q_raw, q_part_v2, q_style_v2 = [], [], []
            for _, g in sub.groupby("quarter_key", sort=True):
                if len(g) < 20:
                    continue
                f_v = sign * g[fcol].to_numpy(dtype=np.float64)
                y_v = g[rcol].to_numpy(dtype=np.float64)
                ind_v = g["industry_id_pit"].fillna(-1).to_numpy(dtype=int)
                ctrl_v2 = g["v2_z_pit"].to_numpy(dtype=np.float64)[:, None]
                ctrl_st = g[["v2_z_pit", "size_z", "beta_z", "vol_z", "turn_z"]].fillna(0.0).to_numpy(dtype=np.float64)

                ic_r = float(rank_ic(f_v, y_v))
                ic_p = float(rank_ic(_residualize_series(f_v, ind_v, ctrl_v2), _residualize_series(y_v, ind_v, ctrl_v2)))
                ic_s = float(rank_ic(_residualize_series(f_v, ind_v, ctrl_st), _residualize_series(y_v, ind_v, ctrl_st)))
                if np.isfinite(ic_r):
                    q_raw.append(ic_r)
                if np.isfinite(ic_p):
                    q_part_v2.append(ic_p)
                if np.isfinite(ic_s):
                    q_style_v2.append(ic_s)

            nw_r = newey_west_t(np.array(q_raw), lag=2) if len(q_raw) >= 6 else {"mean": np.nan, "t": np.nan, "p": np.nan}
            nw_p = newey_west_t(np.array(q_part_v2), lag=2) if len(q_part_v2) >= 6 else {"mean": np.nan, "t": np.nan, "p": np.nan}
            nw_s = newey_west_t(np.array(q_style_v2), lag=2) if len(q_style_v2) >= 6 else {"mean": np.nan, "t": np.nan, "p": np.nan}
            rows.append({
                "Factor": fname,
                "Horizon": f"{h}d{lag_tag}",
                "Status": "EVALUATED",
                "N_Events": int(len(sub)),
                "Valid_Quarters": int(len(q_raw)),
                "Raw_Q_IC": round(float(nw_r["mean"]), 5),
                "Raw_NW_t": round(float(nw_r["t"]), 3),
                "Partial_V2_Q_IC": round(float(nw_p["mean"]), 5),
                "Partial_V2_NW_t": round(float(nw_p["t"]), 3),
                "Partial_V2_NW_p": round(float(nw_p["p"]), 5),
                "Style_V2_Q_IC": round(float(nw_s["mean"]), 5),
                "Style_V2_NW_t": round(float(nw_s["t"]), 3),
            })
    return pd.DataFrame(rows)


def run_g4_b0_prime_portfolio_fusion(
    panel,
    scores: np.ndarray,
    df_oof: pd.DataFrame,
    risk_ev_path: Path,
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dev_cfg = V2ResearchConfig(
        version_tag="T08-G-DEV-OOF",
        cache_path=panel_13y_path(),
        output_dir=out_dir,
        test_years=tuple(range(2016, 2022)),
        dev_years=tuple(range(2016, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )

    cal = np.asarray(panel.cal_dates).astype(str)
    cal_to_idx = {d: i for i, d in enumerate(cal)}
    codes = np.asarray(panel.stock_codes).astype(str)
    code_to_sid = {c.split(".")[1]: i for i, c in enumerate(codes)}

    df_s = df_oof.sort_values(["pub_date", "document_id"]).copy().reset_index(drop=True)
    rng = np.random.default_rng(777)
    df_s["oof_f1_placebo_shuf"] = df_s["oof_f1_bge_resid"].copy()
    for _, idx_grp in df_s.groupby(["industry_id_pit", "quarter_key"]).groups.items():
        vals = df_s.loc[idx_grp, "oof_f1_bge_resid"].to_numpy()
        if len(vals) >= 2:
            df_s.loc[idx_grp, "oof_f1_placebo_shuf"] = rng.permutation(vals)

    cand_fcols = [
        "oof_f1_num", "oof_f1_tfidf_resid", "oof_f1_bge_resid", "oof_f1_bge_full",
        "oof_f1_qwen3_resid", "oof_f1_qwen3_full",
        "oof_f1_bgem3_resid", "oof_f1_bgem3_full",
        "oof_f1_m7_llm_resid", "oof_f4_downside_prob", "oof_f1_placebo_shuf",
    ]
    factor_cols = [c for c in cand_fcols if c in df_s.columns]
    for fc in factor_cols:
        vals = df_s[fc].to_numpy(dtype=np.float64)
        z_arr = np.full(len(vals), np.nan, dtype=np.float64)
        hist_vals: List[float] = []
        for i, v in enumerate(vals):
            if np.isfinite(v):
                if len(hist_vals) >= 30:
                    z_arr[i] = float(np.clip((v - np.mean(hist_vals)) / max(float(np.std(hist_vals)), 1e-8), -2.5, 2.5))
                hist_vals.append(float(v))
        df_s[f"z_{fc}"] = z_arr

    ev_by_sid: Dict[int, List[Tuple[int, Dict[str, float]]]] = {}
    for row in df_s.itertuples(index=False):
        sid = code_to_sid.get(str(row.stock_code).zfill(6))
        t0_idx = cal_to_idx.get(str(getattr(row, "t0", ""))[:10])
        if sid is None or t0_idx is None:
            continue
        fmap = {fc: float(getattr(row, f"z_{fc}")) for fc in factor_cols if np.isfinite(getattr(row, f"z_{fc}"))}
        if fmap:
            ev_by_sid.setdefault(int(sid), []).append((int(t0_idx), fmap))

    risk_by_sid: Dict[int, List[Tuple[int, bool, str, float]]] = {}
    if risk_ev_path.exists():
        rdf = pd.read_parquet(risk_ev_path)
        for r in rdf.itertuples(index=False):
            t_av = cal_to_idx.get(str(r.first_tradable_at))
            if t_av is not None:
                risk_by_sid.setdefault(int(r.sid), []).append((
                    int(t_av), bool(r.is_material_risk), str(r.novelty_status), float(r.severity_pdf_enriched)
                ))

    def _make_fused_scores(factor_key: Optional[str], weight_lambda: float = 0.15, sign: float = 1.0, lookback_td: int = 25) -> np.ndarray:
        sc_new = scores.copy()
        if factor_key is None:
            return sc_new
        for k in range(len(panel.signal_cal_idx)):
            d_sig = int(panel.signal_cal_idx[k])
            if cal[d_sig] < DEV_OOF_START or cal[d_sig] > DEV_OOF_END:
                continue
            vm = panel.valid_mask[k] & np.isfinite(scores[k])
            slots = np.where(vm)[0]
            if len(slots) < 50:
                continue
            sc_k = scores[k, slots].astype(np.float64)
            sd_k = float(np.std(sc_k))
            if sd_k < 1e-10:
                continue
            lo_td = d_sig - int(lookback_td)
            for j, sl in enumerate(slots):
                sid = int(panel.member_idx[k, sl])
                recs = ev_by_sid.get(sid)
                if not recs:
                    continue
                recent = [fmap[factor_key] for t_i, fmap in recs if lo_td < t_i <= d_sig and factor_key in fmap]
                if recent:
                    sc_new[k, sl] = sc_k[j] + sign * float(weight_lambda) * sd_k * float(recent[-1])
        return sc_new

    def _make_pdf_risk_hook(lookback_td: int = 20):
        def _hook(k, signal_date, panel_obj, slots, stock_ids, z, wb, mult, keep_mask, prev_w, state):
            d_sig = int(panel_obj.signal_cal_idx[k])
            lo_td = d_sig - int(lookback_td)
            new_mult, new_keep = mult.copy(), keep_mask.copy()
            for j, sid_raw in enumerate(stock_ids):
                recs = risk_by_sid.get(int(sid_raw))
                if not recs:
                    continue
                recent = [x for x in recs if lo_td < x[0] <= d_sig]
                if recent and any(x[1] and x[2] in ("FIRST_DISCLOSURE", "ESCALATION") for x in recent):
                    new_keep[j] = False
            return new_mult, new_keep
        return _hook

    variants: List[Tuple[str, Optional[np.ndarray], Any, str]] = [
        ("G0_B0_Prime_Frozen", scores, None, "EVALUATED"),
        ("G1_B0Prime_Plus_Numeric_F1", _make_fused_scores("oof_f1_num", 0.15, 1.0), None, "EVALUATED"),
        ("G2_B0Prime_Plus_TFIDF_Resid", _make_fused_scores("oof_f1_tfidf_resid", 0.15, 1.0), None, "EVALUATED"),
        ("G3_B0Prime_Plus_BGE_Small_Resid", _make_fused_scores("oof_f1_bge_resid", 0.15, 1.0), None, "EVALUATED"),
        ("G4_B0Prime_Plus_BGE_Small_Full", _make_fused_scores("oof_f1_bge_full", 0.15, 1.0), None, "EVALUATED"),
    ]
    # Real Colab dual-embedding & M7 portfolio variants (explicit PENDING when absent!)
    for vname, fkey in [
        ("G3b_B0Prime_Plus_Qwen3_0.6B_Resid", "oof_f1_qwen3_resid"),
        ("G4b_B0Prime_Plus_Qwen3_0.6B_Full", "oof_f1_qwen3_full"),
        ("G3c_B0Prime_Plus_BGE_M3_Resid", "oof_f1_bgem3_resid"),
        ("G4c_B0Prime_Plus_BGE_M3_Full", "oof_f1_bgem3_full"),
        ("G3d_B0Prime_Plus_M7_Qwen3_4B_Resid", "oof_f1_m7_llm_resid"),
    ]:
        if fkey in factor_cols:
            variants.append((vname, _make_fused_scores(fkey, 0.15, 1.0), None, "EVALUATED"))
        else:
            variants.append((vname, None, None, "PENDING_ROUND2_APPROVAL" if "M7" in vname else "PENDING"))

    if "oof_f4_downside_prob" in factor_cols:
        variants.append(("G4d_B0Prime_Plus_F4_Downside", _make_fused_scores("oof_f4_downside_prob", 0.15, -1.0), None, "EVALUATED"))
    variants += [
        ("G5_B0Prime_Plus_DeepRisk_PDF", scores, _make_pdf_risk_hook() if risk_by_sid else None, "EVALUATED"),
        ("G6_B0Prime_Plus_BGE_And_Risk", _make_fused_scores("oof_f1_bge_resid", 0.15, 1.0), _make_pdf_risk_hook() if risk_by_sid else None, "EVALUATED"),
        ("G7_Placebo_ShuffledText_Overlay", _make_fused_scores("oof_f1_placebo_shuf", 0.15, 1.0), None, "EVALUATED"),
    ]
    if "oof_f1_qwen3_resid" in factor_cols:
        variants.append(("G6b_B0Prime_Plus_Qwen3_And_Risk", _make_fused_scores("oof_f1_qwen3_resid", 0.15, 1.0), _make_pdf_risk_hook() if risk_by_sid else None, "EVALUATED"))

    bt_base = run_v2_backtest("G0_B0_Prime_Frozen", panel, make_b0_prime_weight_fn(scores, dev_cfg, None), dev_cfg)
    d_oof = bt_base.dates
    rebal_oof = get_oos_rebalance_indices_v2(panel, dev_cfg)

    rows, stress_rows = [], []
    for name, sc_use, hook, st_flag in variants:
        if st_flag != "EVALUATED" or sc_use is None:
            rows.append({"Variant": name, "Status": st_flag})
            continue
        bt = bt_base if name == "G0_B0_Prime_Frozen" else run_v2_backtest(name, panel, make_b0_prime_weight_fn(sc_use, dev_cfg, hook), dev_cfg)
        m = full_portfolio_metrics(d_oof, bt.nav, bt.bench_nav, DEV_OOF_START, DEV_OOF_END, bt.rebal_dates, bt.rebal_turnovers)
        pair = paired_strategy_comparison(d_oof, bt.nav, bt_base.nav, bt_base.bench_nav, DEV_OOF_START, DEV_OOF_END, n_boot=800)

        acts, inds = [], []
        for k, wp_d in zip(rebal_oof, bt.rebal_weights):
            vm = panel.valid_mask[int(k)]
            slots = np.where(vm)[0]
            sids = panel.member_idx[int(k), slots]
            wb = compute_base_weights(panel, int(k), vm, method="raw_float_mv_cap2", float_mv_cap=0.02)[slots]
            wp = np.array([wp_d.get(int(s), 0.0) for s in sids])
            wp = wp / max(wp.sum(), 1e-12)
            acts.append(float(0.5 * np.abs(wp - wb).sum()))
            ind_a = panel.industry_id[int(k), slots].astype(int)
            inds.append(max((abs(float(wp[ind_a == g].sum() - wb[ind_a == g].sum())) for g in np.unique(ind_a) if g >= 0), default=0.0))

        act = pd.Series(bt.nav).pct_change().dropna().to_numpy() - pd.Series(bt.bench_nav).pct_change().dropna().to_numpy()
        cvar5 = float(act[act <= float(np.quantile(act, 0.05))].mean())

        rows.append({
            "Variant": name,
            "Status": "EVALUATED",
            "OOF_Net_Excess_Ann": round(m["Ann_Excess_Geo"], 5),
            "OOF_IR": round(m["IR"], 4),
            "OOF_Alpha_Ann": round(m["CAPM_Alpha_Ann"], 5),
            "OOF_Beta": round(m["Beta"], 4),
            "OOF_TE": round(m["TE"], 5),
            "OOF_Rel_MaxDD": round(m["Rel_MaxDD"], 5),
            "OOF_Active_CVaR5": round(cvar5, 6),
            "OOF_Turnover_1W": round(m["Ann_OneWay_Turnover"], 4),
            "Active_Share": round(float(np.mean(acts)), 4),
            "Avg_Max_Ind_Dev": round(float(np.mean(inds)), 4),
            "Pair_NetDiff_Ann": round(pair["arith_diff_ann"], 5),
            "Pair_IR_Diff": round(pair["ir_diff"], 4),
            "Pair_NW_t": round(pair["arith_diff_nw_t"], 3),
            "Pair_NW_p": round(pair["arith_diff_nw_p"], 4),
            "Pair_Boot_Lo": round(pair["arith_diff_boot_lo"], 5),
            "Pair_Boot_Hi": round(pair["arith_diff_boot_hi"], 5),
        })

        base_to = float(m["Ann_OneWay_Turnover"])
        for extra_bp in (0, 5, 15):
            st_net = float(m["Ann_Excess_Geo"]) - base_to * 2.0 * (extra_bp / 1e4)
            stress_rows.append({
                "Variant": name,
                "Cost_1W_bp": 15 + extra_bp,
                "Stressed_Net_Excess": round(st_net, 5),
                "Stressed_IR": round(st_net / max(float(m["TE"]), 1e-9), 4),
            })

    return pd.DataFrame(rows), pd.DataFrame(stress_rows)


def run_two_stage_alpha(
    oof_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    skip_portfolio: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    res_dir = t08_fundamentals_dir("research")
    out_d = Path(out_dir) if out_dir is not None else t08_out_dir("two_stage_alpha")
    out_d.mkdir(parents=True, exist_ok=True)
    risk_ev_path = t08_out_dir("risk_research") / "h1_dev_risk_events_full.parquet"
    oof_p = Path(oof_path) if oof_path is not None else (res_dir / "dev_oof_operating_quality_factors_2016_2021.parquet")

    master = pd.read_parquet(res_dir / "dev_events_with_pit_f0_f4_2013_2021.parquet")
    oof = pd.read_parquet(oof_p)
    add_cols = [c for c in oof.columns if c.startswith("oof_")]
    df = master.merge(oof[["document_id"] + add_cols], on="document_id", how="inner")
    df_oof = df[df["pub_year"] >= 2016].copy().reset_index(drop=True)

    panel = load_v2_panel(panel_13y_path())
    scores = np.load(scores_a1_13y_path())["oos_scores"]

    df_oof = _compute_post_open_returns_and_vol(panel, df_oof, lag_days=0)
    df_oof = _compute_post_open_returns_and_vol(panel, df_oof, lag_days=1)

    df_g2 = run_g2_prepricing_audit(df_oof)
    df_g2.to_csv(out_d / "g2_market_prepricing_and_drift_dev.csv", index=False)

    df_g3 = run_g3_event_subset_factor_tests(df_oof)
    df_g3.to_csv(out_d / "g3_conditional_event_factor_tests_dev.csv", index=False)

    cal = np.asarray(panel.cal_dates).astype(str)
    sig_cal = np.asarray(panel.signal_cal_idx, dtype=int)
    codes = np.asarray(panel.stock_codes).astype(str)
    code_to_sid = {c.split(".")[1]: i for i, c in enumerate(codes)}
    cal_to_idx = {d: i for i, d in enumerate(cal)}
    ev_t0_by_sid: Dict[int, List[int]] = {}
    for r in df_oof.itertuples(index=False):
        sid = code_to_sid.get(str(r.stock_code).zfill(6))
        ti = cal_to_idx.get(str(r.t0)[:10])
        if sid is not None and ti is not None:
            ev_t0_by_sid.setdefault(int(sid), []).append(int(ti))
    cov_rates = []
    for k in range(0, len(sig_cal), 2):
        d_sig = int(sig_cal[k])
        if cal[d_sig] < DEV_OOF_START or cal[d_sig] > DEV_OOF_END:
            continue
        sids = panel.member_idx[k, panel.valid_mask[k]]
        hit = sum(1 for s in sids if any((d_sig - 25) < ti <= d_sig for ti in ev_t0_by_sid.get(int(s), [])))
        cov_rates.append(hit / max(len(sids), 1))

    df_g4, df_stress = pd.DataFrame(), pd.DataFrame()
    if not skip_portfolio:
        df_g4, df_stress = run_g4_b0_prime_portfolio_fusion(panel, scores, df_oof, risk_ev_path, out_d)
        df_g4.to_csv(out_d / "g4_b0_prime_portfolio_fusion_dev.csv", index=False)
        df_stress.to_csv(out_d / "g4_b0_prime_cost_stress_dev.csv", index=False)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_OOF_2016_2021_ONLY (ZERO 2022-2025 confirmation data touched!)",
        "detected_oof_factors": add_cols,
        "mean_biweekly_event_coverage_pct": round(100.0 * float(np.mean(cov_rates)), 2) if cov_rates else 0.0,
        "g2_prepricing_spreads": df_g2[df_g2["Quintile"] == "Q5_minus_Q1"].to_dict(orient="records"),
        "g3_factor_tests_20d": df_g3[df_g3["Horizon"].isin(["20d", "20d_lag1"])].to_dict(orient="records"),
        "g4_portfolio_fusion": df_g4.to_dict(orient="records") if len(df_g4) else [],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_d / "t08_g_two_stage_alpha_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-path", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--skip-portfolio", action="store_true")
    args = ap.parse_args()
    res = run_two_stage_alpha(
        oof_path=Path(args.oof_path) if args.oof_path else None,
        out_dir=Path(args.out_dir) if args.out_dir else None,
        skip_portfolio=args.skip_portfolio,
    )
    print("\n=== G3 Event-Subset Factor IC (20d) ===")
    print(pd.DataFrame(res["g3_factor_tests_20d"]).to_string(index=False))
    if res["g4_portfolio_fusion"]:
        print("\n=== G4 Frozen B0_Prime Portfolio Fusion ===")
        df4 = pd.DataFrame(res["g4_portfolio_fusion"])
        cols = [c for c in ["Variant", "Status", "OOF_Net_Excess_Ann", "OOF_IR", "OOF_Rel_MaxDD", "OOF_Turnover_1W", "Pair_IR_Diff", "Pair_NW_t", "Pair_NW_p"] if c in df4.columns]
        print(df4[cols].to_string(index=False))


if __name__ == "__main__":
    main()
