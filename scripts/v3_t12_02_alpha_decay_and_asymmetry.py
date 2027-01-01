"""TS-T12-C & D: Semantic Alpha Signal Decay, 2D Age x Horizon Matrix, Asymmetric Pos/Neg Pricing,
A1 x Text 4-Quadrant Interaction & Strong-Model Horse Race (Strictly DEV <= 2021-12-31).

Strictly caps ALL price/return windows at `2021-12-31` (ZERO 2022+ prices ever read!).
Uses exact trading-day calendar (`panel.cal_dates`) and open-to-open executable prices (`panel.hfq_open`).
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.paths import panel_13y_path, t11_data_dir, t12_out_dir
from tscs_alpha.v3.semantic_transmission import (
    build_control_matrix,
    descriptive_fwl_residualize,
    oof_fwl_residualize,
    twoway_clustered_ols,
)

DEV_END = "2021-12-31"
RET_CTRL = ["b0_a1_score", "b0_log_float_mv", "b0_pre_ex_20d", "b0_pre_vol_20d", "b0_ir_count_180d"]


def _compute_full_event_returns(panel, df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly DEV-capped (`<= 2021-12-31`) pre-event, open-gap, post-event & marginal returns."""
    cal = np.asarray(panel.cal_dates).astype(str)
    max_dev_idx = int(np.where(cal <= DEV_END)[0][-1])
    sec_to_sid = {str(c): i for i, c in enumerate(panel.stock_codes)}

    n = len(df)
    pre_horizons = [60, 20, 10, 5, 1]
    post_horizons = [1, 3, 5, 10, 20, 40, 60, 90, 120, 180]
    seg_pairs = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 60), (60, 90), (90, 120), (120, 180)]

    out: Dict[str, np.ndarray] = {f"pre_ex_{h}d": np.full(n, np.nan) for h in pre_horizons}
    out["open_gap_ex"] = np.full(n, np.nan)
    out["t0_idx"] = np.full(n, -1, dtype=int)
    for h in post_horizons:
        out[f"ex_{h}d"] = np.full(n, np.nan)
    for a, b in seg_pairs:
        out[f"seg_{a}_{b}d"] = np.full(n, np.nan)

    # Also build Age x Forward Horizon matrix columns cleanly!
    age_buckets = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 60), (60, 90), (90, 120), (120, 180), (180, 240)]
    fwd_hs = [5, 10, 20]
    for a0, a1 in age_buckets:
        mid_a = a0  # evaluate entry at open[t0 + a0] for holding horizon H!
        for fh in fwd_hs:
            out[f"age{a0}_fwd{fh}"] = np.full(n, np.nan)

    hfq_o = panel.hfq_open
    hfq_c = panel.hfq_close
    bench = panel.bench_h00905

    for idx_r, r in enumerate(df.itertuples(index=False)):
        sid = sec_to_sid.get(str(r.security_id))
        pd_s = str(r.pub_date)[:10]
        if sid is None or len(pd_s) != 10 or pd_s > DEV_END:
            continue
        # First strictly post-disclosure executable trading day: cal[t0] > pub_date!
        t0 = int(np.searchsorted(cal, pd_s, side="right"))
        if t0 <= 0 or t0 > max_dev_idx:
            continue
        out["t0_idx"][idx_r] = t0
        p_t0 = float(hfq_o[t0, sid])
        b_t0 = float(bench[t0])
        p_prev = float(hfq_c[t0 - 1, sid])
        b_prev = float(bench[t0 - 1])
        if np.isfinite(p_t0) and p_t0 > 0 and np.isfinite(p_prev) and p_prev > 0 and np.isfinite(b_t0) and b_prev > 0:
            out["open_gap_ex"][idx_r] = (p_t0 / p_prev - 1.0) - (b_t0 / b_prev - 1.0)

        for h in pre_horizons:
            t_pre = t0 - 1 - h
            if t_pre >= 0:
                pp0, pp1 = float(hfq_c[t_pre, sid]), p_prev
                bb0, bb1 = float(bench[t_pre]), b_prev
                if np.isfinite(pp0) and pp0 > 0 and np.isfinite(pp1) and pp1 > 0 and bb0 > 0:
                    out[f"pre_ex_{h}d"][idx_r] = (pp1 / pp0 - 1.0) - (bb1 / bb0 - 1.0)

        if not (np.isfinite(p_t0) and p_t0 > 0 and np.isfinite(b_t0) and b_t0 > 0):
            continue
        for h in post_horizons:
            t1 = t0 + h
            if t1 <= max_dev_idx:
                p1, b1 = float(hfq_o[t1, sid]), float(bench[t1])
                if np.isfinite(p1) and p1 > 0 and np.isfinite(b1) and b1 > 0:
                    out[f"ex_{h}d"][idx_r] = (p1 / p_t0 - 1.0) - (b1 / b_t0 - 1.0)

        for a, b in seg_pairs:
            ta, tb = t0 + a, t0 + b
            if tb <= max_dev_idx:
                pa, pb = float(hfq_o[ta, sid]), float(hfq_o[tb, sid])
                ba, bb = float(bench[ta]), float(bench[tb])
                if np.isfinite(pa) and pa > 0 and np.isfinite(pb) and pb > 0 and ba > 0 and bb > 0:
                    out[f"seg_{a}_{b}d"][idx_r] = (pb / pa - 1.0) - (bb / ba - 1.0)

        for a0, _ in age_buckets:
            ta = t0 + a0
            if ta <= max_dev_idx:
                pa, ba = float(hfq_o[ta, sid]), float(bench[ta])
                if np.isfinite(pa) and pa > 0 and np.isfinite(ba) and ba > 0:
                    for fh in fwd_hs:
                        tb = ta + fh
                        if tb <= max_dev_idx:
                            pb, bb = float(hfq_o[tb, sid]), float(bench[tb])
                            if np.isfinite(pb) and pb > 0 and np.isfinite(bb) and bb > 0:
                                out[f"age{a0}_fwd{fh}"][idx_r] = (pb / pa - 1.0) - (bb / ba - 1.0)

    df_out = df.copy().reset_index(drop=True)
    for k, v in out.items():
        df_out[k] = v
    return df_out


def _eval_signal_curve(
    track: str,
    df: pd.DataFrame,
    signals: Sequence[Tuple[str, str]],
    horizons: Sequence[Tuple[str, str]],
) -> List[Dict[str, Any]]:
    """Evaluate RankIC, Partial RankIC (ctrl real A1+Controls+Ind+YM), 2-way t/p, L/S spread, tail loss across curve."""
    firms = df["security_id"].astype(str).to_numpy()
    yms = df["pub_date"].astype(str).str[:7].to_numpy()
    C_ret, vm_c = build_control_matrix(df, RET_CTRL, add_industry_fe=True, add_ym_fe=True, drop_missing_cont=True)

    rows: List[Dict[str, Any]] = []
    for sig_col, sig_label in signals:
        if sig_col not in df.columns:
            continue
        x = pd.to_numeric(df[sig_col], errors="coerce").to_numpy(dtype=np.float64)
        for h_col, h_label in horizons:
            y = pd.to_numeric(df[h_col], errors="coerce").to_numpy(dtype=np.float64)
            m0 = np.isfinite(x) & np.isfinite(y)
            n0 = int(m0.sum())
            if n0 < 50:
                continue
            raw_ic = float(spearmanr(x[m0], y[m0]).statistic)
            xr, yr, mc = descriptive_fwl_residualize(x, y, C_ret, vm_c)
            nc = int(mc.sum())
            part_ic, t2, p2 = np.nan, np.nan, np.nan
            if nc >= 50:
                part_ic = float(spearmanr(xr[mc], yr[mc]).statistic)
                xs = (xr[mc] - np.mean(xr[mc])) / max(float(np.std(xr[mc])), 1e-12)
                ys = (yr[mc] - np.mean(yr[mc])) / max(float(np.std(yr[mc])), 1e-12)
                tw = twoway_clustered_ols(ys, xs, firms[mc], yms[mc])
                t2, p2 = tw["t_2way"], tw["p_2way"]

            # Top vs Bottom quartile spread & tail-loss (< -15%) rate diff
            xm, ym = x[m0], y[m0]
            q75, q25 = float(np.quantile(xm, 0.75)), float(np.quantile(xm, 0.25))
            hi = ym[xm >= q75]
            lo = ym[xm <= q25]
            ls = float(np.mean(hi) - np.mean(lo)) if (len(hi) >= 10 and len(lo) >= 10) else np.nan
            tail_diff = float(np.mean(lo < -0.15) - np.mean(hi < -0.15)) if (len(hi) >= 10 and len(lo) >= 10) else np.nan
            hit_top = float(np.mean(hi > 0.0)) if len(hi) >= 10 else np.nan

            rows.append({
                "track": track, "signal": sig_label, "signal_col": sig_col,
                "horizon_col": h_col, "horizon_label": h_label,
                "n_raw": n0, "n_ctrl": nc,
                "raw_rank_ic": round(raw_ic, 4),
                "partial_rank_ic": round(part_ic, 4) if np.isfinite(part_ic) else np.nan,
                "t_2way": t2, "p_2way": p2,
                "top_bot_spread": round(ls, 5) if np.isfinite(ls) else np.nan,
                "top_hit_rate": round(hit_top, 4) if np.isfinite(hit_top) else np.nan,
                "bot_minus_top_tail15_rate": round(tail_diff, 4) if np.isfinite(tail_diff) else np.nan,
            })
    return rows


def _eval_age_x_horizon_matrix(track: str, df: pd.DataFrame, signals: Sequence[Tuple[str, str]]) -> List[Dict[str, Any]]:
    """C3: 2D Signal Age x Forward Horizon Matrix (distinguishing cumulative drift vs marginal future predictability!)."""
    age_buckets = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 60), (60, 90), (90, 120), (120, 180), (180, 240)]
    fwd_hs = [5, 10, 20]
    firms = df["security_id"].astype(str).to_numpy()
    yms = df["pub_date"].astype(str).str[:7].to_numpy()
    C_ret, vm_c = build_control_matrix(df, RET_CTRL, add_industry_fe=True, add_ym_fe=True, drop_missing_cont=True)

    rows: List[Dict[str, Any]] = []
    for sig_col, sig_label in signals:
        x = pd.to_numeric(df[sig_col], errors="coerce").to_numpy(dtype=np.float64)
        for a0, a1 in age_buckets:
            for fh in fwd_hs:
                col = f"age{a0}_fwd{fh}"
                y = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
                m0 = np.isfinite(x) & np.isfinite(y)
                if int(m0.sum()) < 50:
                    continue
                raw_ic = float(spearmanr(x[m0], y[m0]).statistic)
                xr, yr, mc = descriptive_fwl_residualize(x, y, C_ret, vm_c)
                part_ic, t2, p2 = np.nan, np.nan, np.nan
                if int(mc.sum()) >= 50:
                    part_ic = float(spearmanr(xr[mc], yr[mc]).statistic)
                    xs = (xr[mc] - np.mean(xr[mc])) / max(float(np.std(xr[mc])), 1e-12)
                    ys = (yr[mc] - np.mean(yr[mc])) / max(float(np.std(yr[mc])), 1e-12)
                    tw = twoway_clustered_ols(ys, xs, firms[mc], yms[mc])
                    t2, p2 = tw["t_2way"], tw["p_2way"]
                q75, q25 = float(np.quantile(x[m0], 0.75)), float(np.quantile(x[m0], 0.25))
                ls = float(np.mean(y[m0][x[m0] >= q75]) - np.mean(y[m0][x[m0] <= q25]))
                rows.append({
                    "track": track, "signal": sig_label, "age_start_td": a0, "age_bucket": f"{a0+1}-{a1}td" if a0 > 0 else "0-5td",
                    "fwd_horizon_td": fh, "n_raw": int(m0.sum()), "n_ctrl": int(mc.sum()),
                    "raw_rank_ic": round(raw_ic, 4),
                    "partial_rank_ic": round(part_ic, 4) if np.isfinite(part_ic) else np.nan,
                    "t_2way": t2, "p_2way": p2, "top_bot_spread": round(ls, 5),
                })
    return rows


def _eval_4quadrant_and_interaction(track: str, df: pd.DataFrame, text_col: str, text_label: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """D2: 2x2 (High/Low A1 x Pos/Neg Text) Four-Quadrant Analysis + Formal Interaction OLS (2-way clustered)."""
    sub = df.dropna(subset=["b0_a1_score", text_col, "ex_20d", "ex_60d"]).copy().reset_index(drop=True)
    # Use cross-sectional year-median for A1 and economically meaningful 0-split / median split for Text!
    a1_hi = sub["b0_a1_pct_rank"] >= 0.50
    t_med = float(sub[text_col].median())
    # For risk_headwind (<= 0), split at <= -1.0 (Explicit Risk) vs >= -0.2 (Minor/None); else split at median/0
    if "risk_or_headwind" in text_col:
        txt_pos = sub[text_col] > -0.5
        pos_lbl, neg_lbl = "Low/No_RiskHeadwind", "Explicit_RiskHeadwind(<= -1)"
    elif "evasiveness" in text_col:
        txt_pos = sub[text_col] >= -0.35
        pos_lbl, neg_lbl = "Direct_NonEvasive", "Evasive_Deflective"
    elif "dir_lazy" in text_col or "forward_outlook" in text_col:
        txt_pos = sub[text_col] >= 1.0
        pos_lbl, neg_lbl = "Positive(>=+1)", "Neutral/Negative(<=0)"
    else:
        txt_pos = sub[text_col] > t_med if t_med != 0.0 else sub[text_col] > 0.0
        pos_lbl, neg_lbl = "Pos_Text", "Neg/Weak_Text"

    q_rows = []
    for a_flag, a_lbl in [(True, "High_A1"), (False, "Low_A1")]:
        for t_flag, t_lbl in [(True, pos_lbl), (False, neg_lbl)]:
            g = sub[(a1_hi == a_flag) & (txt_pos == t_flag)]
            q_rows.append({
                "track": track, "signal": text_label, "a1_group": a_lbl, "text_group": t_lbl,
                "quadrant": f"{a_lbl} + {t_lbl}", "n": int(len(g)),
                "mean_ex_20d": round(float(g["ex_20d"].mean()), 5) if len(g) else np.nan,
                "mean_ex_60d": round(float(g["ex_60d"].mean()), 5) if len(g) else np.nan,
                "mean_ex_120d": round(float(g["ex_120d"].mean()), 5) if g["ex_120d"].notna().any() else np.nan,
                "hit_rate_60d": round(float((g["ex_60d"] > 0).mean()), 4) if len(g) else np.nan,
                "tail_loss15_60d": round(float((g["ex_60d"] < -0.15).mean()), 4) if len(g) else np.nan,
            })

    # Formal interaction test inside High_A1 vs Low_A1 + Full OLS y ~ A1 + Text + A1*Text + Controls (2-way clustered!)
    sub_hi = sub[a1_hi].reset_index(drop=True)
    sub_lo = sub[~a1_hi].reset_index(drop=True)
    def _cond_2way(g: pd.DataFrame, hcol: str):
        if len(g) < 40:
            return {"beta": np.nan, "t_2way": np.nan, "p_2way": np.nan}
        xg = (g[text_col].to_numpy() - g[text_col].mean()) / max(float(g[text_col].std()), 1e-8)
        C_g, vm_g = build_control_matrix(g, ["b0_a1_score", "b0_log_float_mv", "b0_pre_ex_20d", "b0_pre_vol_20d"], add_industry_fe=True, add_ym_fe=True, drop_missing_cont=True)
        return twoway_clustered_ols(g[hcol].to_numpy()[vm_g], xg[vm_g], g["security_id"].astype(str).to_numpy()[vm_g], g["pub_date"].astype(str).str[:7].to_numpy()[vm_g], C_g[vm_g])

    a1_s = (sub["b0_a1_score"].to_numpy() - sub["b0_a1_score"].mean()) / max(float(sub["b0_a1_score"].std()), 1e-8)
    tx_s = (sub[text_col].to_numpy() - sub[text_col].mean()) / max(float(sub[text_col].std()), 1e-8)
    inter = a1_s * tx_s
    C_i, vm_i = build_control_matrix(sub, ["b0_log_float_mv", "b0_pre_ex_20d", "b0_pre_vol_20d"], add_industry_fe=True, add_ym_fe=True, drop_missing_cont=True)
    C_full = np.column_stack([a1_s, tx_s, C_i])
    tw_int60 = twoway_clustered_ols(sub["ex_60d"].to_numpy()[vm_i], inter[vm_i], sub["security_id"].astype(str).to_numpy()[vm_i], sub["pub_date"].astype(str).str[:7].to_numpy()[vm_i], C_full[vm_i])

    inter_stat = {
        "track": track, "signal": text_label,
        "cond_high_a1_ex60d": _cond_2way(sub_hi, "ex_60d"),
        "cond_low_a1_ex60d": _cond_2way(sub_lo, "ex_60d"),
        "interaction_a1_x_text_ex60d": tw_int60,
    }
    return q_rows, inter_stat


def _eval_heterogeneity(track: str, df: pd.DataFrame, sig_col: str, tgt_col: str) -> List[Dict[str, Any]]:
    """C4: Heterogeneity splits across exchange, period, earnings season, size, liq, vol, IR attention, A1 tercile."""
    sub = df.dropna(subset=[sig_col, tgt_col, "b0_a1_score"]).copy().reset_index(drop=True)
    sub["mo"] = sub["pub_date"].astype(str).str[5:7].astype(int)
    mv_med = float(sub["b0_log_float_mv"].median())
    liq_med = float(sub["b0_log_amt_20d"].median())
    vol_med = float(sub["b0_pre_vol_20d"].median())
    ir_med = float(sub["b0_ir_count_180d"].median())

    splits = [
        ("Exchange_SH", sub["exchange"] == "SH"),
        ("Exchange_SZ", sub["exchange"] == "SZ"),
        ("Period_2016_2018", sub["pub_year"] <= 2018),
        ("Period_2019_2021", sub["pub_year"] >= 2019),
        ("Season_Peak_Earnings", sub["mo"].isin([3, 4] if track == "MDA" else [4, 5, 8, 10])),
        ("Season_Off_Peak", ~sub["mo"].isin([3, 4] if track == "MDA" else [4, 5, 8, 10])),
        ("Size_Large", sub["b0_log_float_mv"] >= mv_med),
        ("Size_Small", sub["b0_log_float_mv"] < mv_med),
        ("Liq_High", sub["b0_log_amt_20d"] >= liq_med),
        ("Liq_Low", sub["b0_log_amt_20d"] < liq_med),
        ("Vol_High", sub["b0_pre_vol_20d"] >= vol_med),
        ("Vol_Low", sub["b0_pre_vol_20d"] < vol_med),
        ("IR_Attn_High", sub["b0_ir_count_180d"] > ir_med),
        ("IR_Attn_Low", sub["b0_ir_count_180d"] <= ir_med),
        ("A1_Top_Tercile", sub["b0_a1_pct_rank"] >= 0.667),
        ("A1_Mid_Tercile", (sub["b0_a1_pct_rank"] >= 0.333) & (sub["b0_a1_pct_rank"] < 0.667)),
        ("A1_Bot_Tercile", sub["b0_a1_pct_rank"] < 0.333),
    ]
    rows = []
    for name, mask in splits:
        g = sub[mask].reset_index(drop=True)
        if len(g) < 50:
            continue
        x = g[sig_col].to_numpy(dtype=np.float64)
        y = g[tgt_col].to_numpy(dtype=np.float64)
        raw_ic = float(spearmanr(x, y).statistic)
        C_g, vm_g = build_control_matrix(g, RET_CTRL, add_industry_fe=True, add_ym_fe=True, drop_missing_cont=True)
        xr, yr, mc = descriptive_fwl_residualize(x, y, C_g, vm_g)
        part_ic, t2, p2 = np.nan, np.nan, np.nan
        if int(mc.sum()) >= 50:
            part_ic = float(spearmanr(xr[mc], yr[mc]).statistic)
            xs = (xr[mc] - np.mean(xr[mc])) / max(float(np.std(xr[mc])), 1e-12)
            ys = (yr[mc] - np.mean(yr[mc])) / max(float(np.std(yr[mc])), 1e-12)
            tw = twoway_clustered_ols(ys, xs, g["security_id"].astype(str).to_numpy()[mc], g["pub_date"].astype(str).str[:7].to_numpy()[mc])
            t2, p2 = tw["t_2way"], tw["p_2way"]
        rows.append({
            "track": track, "signal": sig_col, "target": tgt_col, "subgroup": name,
            "n": int(len(g)), "raw_rank_ic": round(raw_ic, 4),
            "partial_rank_ic": round(part_ic, 4) if np.isfinite(part_ic) else np.nan,
            "t_2way": t2, "p_2way": p2,
        })
    return rows


def _eval_d3_horse_race(track: str, df_all: pd.DataFrame, text_col: str, rule_col: str) -> List[Dict[str, Any]]:
    """D3: Causal expanding OOF competition on post_ex_20d & post_ex_60d vs A1, Structured Fin & Rules."""
    fin_cols = ["b0_sq_rev_yoy", "b0_sq_deduct_np_yoy_scaled", "b0_sq_gm_yoy_chg", "b0_ttm_roe", "b0_accruals_ttm", "b0_ocf_to_np_ttm"]
    rows = []
    for y_col, avail_col in [("ex_20d", "ret_20d_end_date"), ("ex_60d", "ret_60d_end_date")]:
        eff_avail = avail_col if avail_col in df_all.columns else "pub_date"
        configs = [
            ("M1_Text_Only_Raw", [text_col], False),
            ("M2_Rule_Only_Raw", [rule_col], False),
            ("M3_A1_Only_Raw", ["b0_a1_score"], False),
            ("M4_StructFin_OOF", fin_cols, True),
            ("M5_A1_Plus_StructFin_OOF", ["b0_a1_score"] + fin_cols, True),
            ("M6_A1_StructFin_Plus_Rule_OOF", ["b0_a1_score"] + fin_cols + [rule_col], True),
            ("M7_A1_StructFin_Plus_LLM_OOF", ["b0_a1_score"] + fin_cols + [text_col], True),
        ]
        # Build unified OOF mask on WF years (2017-2021 for MDA, 2016-2021 for IR)
        wf_y0 = 2017 if track == "MDA" else 2016
        df_c = df_all.copy()
        df_c["dummy_zero"] = 0.0
        for mname, cols, use_oof in configs:
            if not use_oof:
                sub = df_c[(df_c["pub_year"] >= wf_y0) & df_c[cols[0]].notna() & df_c[y_col].notna() & df_c["b0_a1_score"].notna()]
                if len(sub) < 50:
                    continue
                ic = float(spearmanr(sub[cols[0]], sub[y_col]).statistic)
                xs = (sub[cols[0]].to_numpy() - sub[cols[0]].mean()) / max(float(sub[cols[0]].std()), 1e-8)
                ys = (sub[y_col].to_numpy() - sub[y_col].mean()) / max(float(sub[y_col].std()), 1e-8)
                tw = twoway_clustered_ols(ys, xs, sub["security_id"].astype(str).to_numpy(), sub["pub_date"].astype(str).str[:7].to_numpy())
                rows.append({"track": track, "target": y_col, "model": mname, "n": int(len(sub)), "rank_ic": round(ic, 4), "t_2way": tw["t_2way"], "p_2way": tw["p_2way"]})
            else:
                oof = oof_fwl_residualize(
                    df_c, x_col="dummy_zero", y_col=y_col, avail_col=eff_avail,
                    cont_cols=cols, add_industry_fe=False, nonlinear=False, min_train=60,
                    eval_years=tuple(range(wf_y0, 2022)), ridge_alpha=40.0,
                )
                wf_m = (df_c["pub_year"].astype(int).to_numpy() >= wf_y0) & df_c["b0_a1_score"].notna().to_numpy()
                yh = oof["y_hat_oof"][wf_m]
                yt = pd.to_numeric(df_c[y_col], errors="coerce").to_numpy()[wf_m]
                m_ok = np.isfinite(yh) & np.isfinite(yt)
                if int(m_ok.sum()) < 50:
                    continue
                ic = float(spearmanr(yh[m_ok], yt[m_ok]).statistic)
                xs = (yh[m_ok] - np.mean(yh[m_ok])) / max(float(np.std(yh[m_ok])), 1e-8)
                ys = (yt[m_ok] - np.mean(yt[m_ok])) / max(float(np.std(yt[m_ok])), 1e-8)
                tw = twoway_clustered_ols(ys, xs, df_c["security_id"].astype(str).to_numpy()[wf_m][m_ok], df_c["pub_date"].astype(str).str[:7].to_numpy()[wf_m][m_ok])
                rows.append({"track": track, "target": y_col, "model": mname, "n": int(m_ok.sum()), "rank_ic": round(ic, 4), "t_2way": tw["t_2way"], "p_2way": tw["p_2way"]})
    return rows


def main() -> None:
    mst_dir = t11_data_dir("masters")
    out_dir = t12_out_dir("decay_asymmetry")

    print("[TS-T12-CD 1/5] Loading V2 panel (strictly capped <= 2021-12-31) & Full-DEV enriched text masters...", flush=True)
    panel = load_v2_panel(panel_13y_path())
    df_mda_raw = pd.read_parquet(mst_dir / "t11_mda_enriched_dev.parquet")
    df_ir_raw = pd.read_parquet(mst_dir / "t11_ir_enriched_dev.parquet")
    # Negative sign for cashflow_inv_warning so higher = healthier (consistent positive polarity!)
    df_mda_raw["llm_neg_cashflow_warn"] = -pd.to_numeric(df_mda_raw["llm_cashflow_inv_warning"], errors="coerce")

    df_mda = _compute_full_event_returns(panel, df_mda_raw)
    df_ir = _compute_full_event_returns(panel, df_ir_raw)

    mda_wf = df_mda[df_mda["pub_year"] >= 2017].copy().reset_index(drop=True)
    ir_wf = df_ir[df_ir["pub_year"] >= 2016].copy().reset_index(drop=True)

    print("[TS-T12-CD 2/5] Computing Full Event Price Reaction Curves (-60d .. OpenGap .. +180d + Marginal Segments)...", flush=True)
    cum_horizons = [
        ("pre_ex_60d", "-60d..-1d"), ("pre_ex_20d", "-20d..-1d"), ("pre_ex_10d", "-10d..-1d"), ("pre_ex_5d", "-5d..-1d"), ("pre_ex_1d", "-1d"),
        ("open_gap_ex", "OpenGap"),
        ("ex_1d", "+1d"), ("ex_3d", "+3d"), ("ex_5d", "+5d"), ("ex_10d", "+10d"), ("ex_20d", "+20d"),
        ("ex_40d", "+40d"), ("ex_60d", "+60d"), ("ex_90d", "+90d"), ("ex_120d", "+120d"), ("ex_180d", "+180d"),
    ]
    seg_horizons = [
        ("seg_0_5d", "[0,5]"), ("seg_5_10d", "[5,10]"), ("seg_10_20d", "[10,20]"), ("seg_20_40d", "[20,40]"),
        ("seg_40_60d", "[40,60]"), ("seg_60_90d", "[60,90]"), ("seg_90_120d", "[90,120]"), ("seg_120_180d", "[120,180]"),
    ]
    mda_sigs = [
        ("llm_dir_lazy_score", "MDA_DirLazy"),
        ("llm_new_growth_driver_strength", "MDA_PosGrowthDriver"),
        ("llm_new_risk_or_headwind_severity", "MDA_NegRiskHeadwind"),
        ("llm_cost_or_competition_pressure_shift", "MDA_CostCompShift"),
        ("llm_neg_cashflow_warn", "MDA_NegCashflowWarn"),
        ("llm_mda_composite", "MDA_Composite"),
        ("neg_novel_sent_ratio", "MDA_RawLazyPrices"),
    ]
    ir_sigs = [
        ("llm_forward_outlook_score", "IR_FwdOutlook"),
        ("llm_h_n1_spec_weighted_fwd", "IR_HN1_SpecWeighted"),
        ("llm_neg_evasiveness", "IR_NegEvasiveness"),
        ("llm_demand_order_trend", "IR_DemandOrder"),
        ("llm_guidance_revision_vs_prior", "IR_GuidanceRevision"),
        ("llm_incremental_delta", "IR_IncrDelta"),
        ("rule_net_score", "IR_LexicalRule"),
    ]
    df_curves = pd.DataFrame(
        _eval_signal_curve("MDA", mda_wf, mda_sigs, cum_horizons + seg_horizons)
        + _eval_signal_curve("IR", ir_wf, ir_sigs, cum_horizons + seg_horizons)
    )
    df_curves.to_csv(out_dir / "t12_c2_event_curves_and_asymmetry.csv", index=False)

    print("[TS-T12-CD 3/5] Computing 2D Signal Age x Forward Horizon Decay Matrix...", flush=True)
    df_mat = pd.DataFrame(
        _eval_age_x_horizon_matrix("MDA", mda_wf, [("llm_dir_lazy_score", "MDA_DirLazy"), ("llm_new_risk_or_headwind_severity", "MDA_NegRiskHeadwind"), ("llm_new_growth_driver_strength", "MDA_PosGrowthDriver"), ("llm_mda_composite", "MDA_Composite")])
        + _eval_age_x_horizon_matrix("IR", ir_wf, [("llm_forward_outlook_score", "IR_FwdOutlook"), ("llm_h_n1_spec_weighted_fwd", "IR_HN1_SpecWeighted"), ("llm_neg_evasiveness", "IR_NegEvasiveness")])
    )
    df_mat.to_csv(out_dir / "t12_c3_age_x_horizon_matrix.csv", index=False)

    print("[TS-T12-CD 4/5] Computing C4 Heterogeneity & D2 Four-Quadrant A1 x Text Interaction...", flush=True)
    df_het = pd.DataFrame(
        _eval_heterogeneity("MDA", mda_wf, "llm_new_risk_or_headwind_severity", "ex_60d")
        + _eval_heterogeneity("MDA", mda_wf, "llm_dir_lazy_score", "ex_60d")
        + _eval_heterogeneity("IR", ir_wf, "llm_forward_outlook_score", "ex_20d")
        + _eval_heterogeneity("IR", ir_wf, "llm_neg_evasiveness", "ex_60d")
    )
    df_het.to_csv(out_dir / "t12_c4_heterogeneity.csv", index=False)

    q_all = []
    int_all = []
    for tr, dfx, col, lbl in [
        ("MDA", mda_wf, "llm_new_risk_or_headwind_severity", "MDA_NegRiskHeadwind"),
        ("MDA", mda_wf, "llm_dir_lazy_score", "MDA_DirLazy"),
        ("IR", ir_wf, "llm_neg_evasiveness", "IR_NegEvasiveness"),
        ("IR", ir_wf, "llm_forward_outlook_score", "IR_FwdOutlook"),
    ]:
        qr, ist = _eval_4quadrant_and_interaction(tr, dfx, col, lbl)
        q_all.extend(qr)
        int_all.append(ist)
    pd.DataFrame(q_all).to_csv(out_dir / "t12_d2_four_quadrants.csv", index=False)

    print("[TS-T12-CD 5/5] Computing D3 Competition vs A1 + Structured PIT Financials...", flush=True)
    df_d3 = pd.DataFrame(
        _eval_d3_horse_race("MDA", df_mda, "llm_new_risk_or_headwind_severity", "neg_novel_sent_ratio")
        + _eval_d3_horse_race("IR", df_ir, "llm_neg_evasiveness", "rule_net_score")
    )
    df_d3.to_csv(out_dir / "t12_d3_strong_model_competition.csv", index=False)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_ONLY_LE_2021_12_31",
        "interaction_tests": int_all,
    }
    (out_dir / "t12_cd_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== C3 KEY 2D AGE x FWD=20d MARGINAL PARTIAL IC ===")
    m20 = df_mat[df_mat["fwd_horizon_td"] == 20][["track", "signal", "age_bucket", "n_ctrl", "raw_rank_ic", "partial_rank_ic", "t_2way", "p_2way"]]
    print(m20.to_string(index=False))
    print("\n=== D2 FOUR-QUADRANT A1 x TEXT (60d Excess & Tail Loss) ===")
    print(pd.DataFrame(q_all)[["track", "signal", "quadrant", "n", "mean_ex_20d", "mean_ex_60d", "tail_loss15_60d"]].to_string(index=False))
    print("\n=== D3 STRONG MODEL HORSE RACE ===")
    print(df_d3.to_string(index=False))


if __name__ == "__main__":
    main()
