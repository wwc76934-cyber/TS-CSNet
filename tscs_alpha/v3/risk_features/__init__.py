"""PIT Structured Risk Factors (M0), Secondary Tail Targets & PIT Balance-Sheet Denominators (TS-T09-E2 & G1).

Every feature uses strictly pre-event market & PIT fundamental data:
  * Price/volatility/drawdown/Beta features use strictly daily closes `<= t0 - 1` (zero event-day lookahead!).
  * Fundamental features use strictly `pit_quarterly_operators_2009_2026.parquet` filtered by
    `first_available_date <= pub_date` (exact PIT announcement date, NEVER report_period end!).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

M0_STRUCTURED_RISK_COLS: Tuple[str, ...] = (
    "ret_past_5d",
    "ret_past_20d",
    "ret_past_60d",
    "vol_20d",
    "vol_60d",
    "downside_vol_60d",
    "max_dd_60d",
    "turnover_20d_pit",
    "amihud_proxy_20d",
    "log_float_mv",
    "beta_ewma_pit",
    "pit_roe_ttm",
    "pit_roa_ttm",
    "pit_leverage",
    "pit_ocf_to_assets",
    "pit_np_yoy",
    "prior_all_365d",
    "prior_mat_365d",
    "v2_z",
    "v2_rank_pct",
)


def _compute_pit_market_risk_for_event(
    panel,
    sid: int,
    t0: int,
    t_first_sell: int,
    k_pos: int,
    dev_end: str = "2021-12-31",
) -> Dict[str, float]:
    """Compute strictly causal pre-event (<= t0-1) market risk factors + post-sellable secondary risk targets."""
    cal = np.asarray(panel.cal_dates).astype(str)
    n_cal = len(cal)
    c_s = panel.hfq_close[:, sid].astype(np.float64)
    b_s = panel.bench_h00905.astype(np.float64)

    out: Dict[str, float] = {
        "ret_past_5d": np.nan,
        "ret_past_20d": np.nan,
        "ret_past_60d": np.nan,
        "pre10_ex_ret": np.nan,
        "vol_20d": np.nan,
        "vol_60d": np.nan,
        "downside_vol_60d": np.nan,
        "max_dd_60d": np.nan,
        "turnover_20d_pit": np.nan,
        "amihud_proxy_20d": np.nan,
        "beta_ewma_pit": np.nan,
        "future_rel_maxdd_20d": np.nan,
        "future_downside_vol_20d": np.nan,
    }

    t_end_pre = t0 - 1
    if t_end_pre < 5:
        return out

    def _ret(a: int, b: int) -> float:
        if a < 0 or b >= n_cal:
            return float("nan")
        pa, pb = float(c_s[a]), float(c_s[b])
        if np.isfinite(pa) and pa > 0 and np.isfinite(pb) and pb > 0:
            return float(pb / pa - 1.0)
        return float("nan")

    out["ret_past_5d"] = _ret(t_end_pre - 5, t_end_pre)
    out["ret_past_20d"] = _ret(t_end_pre - 20, t_end_pre)
    out["ret_past_60d"] = _ret(t_end_pre - 60, t_end_pre)

    # Pre-10d excess return (pre-pricing diagnostic)
    if t_end_pre >= 10:
        rs10 = _ret(t_end_pre - 10, t_end_pre)
        ba, bb = float(b_s[t_end_pre - 10]), float(b_s[t_end_pre])
        rb10 = (bb / ba - 1.0) if (np.isfinite(ba) and ba > 0 and np.isfinite(bb) and bb > 0) else np.nan
        if np.isfinite(rs10) and np.isfinite(rb10):
            out["pre10_ex_ret"] = float(rs10 - rb10)

    # Trailing daily returns up to t0-1
    lb = min(120, t_end_pre)
    p_win = c_s[t_end_pre - lb : t_end_pre + 1]
    b_win = b_s[t_end_pre - lb : t_end_pre + 1]
    ok_p = np.isfinite(p_win[:-1]) & (p_win[:-1] > 0) & np.isfinite(p_win[1:]) & (p_win[1:] > 0)
    ok_b = np.isfinite(b_win[:-1]) & (b_win[:-1] > 0) & np.isfinite(b_win[1:]) & (b_win[1:] > 0)
    r_day = np.where(ok_p, p_win[1:] / np.where(ok_p, p_win[:-1], 1.0) - 1.0, np.nan)
    b_day = np.where(ok_b, b_win[1:] / np.where(ok_b, b_win[:-1], 1.0) - 1.0, np.nan)

    r20 = r_day[-20:]
    r20 = r20[np.isfinite(r20)]
    if len(r20) >= 10:
        out["vol_20d"] = float(np.std(r20, ddof=1) * np.sqrt(242.0))

    r60 = r_day[-60:]
    r60 = r60[np.isfinite(r60)]
    if len(r60) >= 20:
        out["vol_60d"] = float(np.std(r60, ddof=1) * np.sqrt(242.0))
        neg60 = r60[r60 < 0.0]
        out["downside_vol_60d"] = float(np.sqrt(np.mean(neg60 ** 2)) * np.sqrt(242.0)) if len(neg60) >= 3 else 0.0
        p60 = p_win[-61:]
        p60 = p60[np.isfinite(p60) & (p60 > 0)]
        if len(p60) >= 10:
            pk = np.maximum.accumulate(p60)
            out["max_dd_60d"] = float(np.min(p60 / pk - 1.0))

    # Causal EWMA Shrunk Beta (halflife=40d, Vasicek shrink toward 1.0)
    obs = np.isfinite(r_day) & np.isfinite(b_day)
    if int(np.sum(obs)) >= 25:
        T = len(r_day)
        age = np.arange(T - 1, -1, -1, dtype=np.float64)
        w = np.where(obs, np.exp(-np.log(2.0) / 40.0) ** age, 0.0)
        ws = float(w.sum())
        if ws > 1e-12:
            wn = w / ws
            rs_z = np.where(obs, r_day, 0.0)
            rb_z = np.where(obs, b_day, 0.0)
            ms = float(np.sum(wn * rs_z))
            mb = float(np.sum(wn * rb_z))
            ds = np.where(obs, rs_z - ms, 0.0)
            db = np.where(obs, rb_z - mb, 0.0)
            vb = float(np.sum(wn * db * db))
            if vb > 1e-10:
                raw_b = float(np.clip(np.sum(wn * ds * db) / vb, -0.5, 2.5))
                out["beta_ewma_pit"] = float(0.75 * raw_b + 0.25 * 1.0)

    # PIT turnover & liquidity proxy from panel.X_tab at strictly causal step k_pos
    if 0 <= k_pos < len(panel.signal_cal_idx):
        matches = np.where(panel.member_idx[k_pos] == sid)[0]
        if len(matches) > 0:
            sl = int(matches[0])
            # panel.X_tab[:, :, 12] is 20d turnover feature (matching constraints.py line 295: 8 + 4)
            t20 = float(panel.X_tab[k_pos, sl, 12])
            if np.isfinite(t20):
                out["turnover_20d_pit"] = t20
            fmv = float(panel.raw_float_mv[k_pos, sl])
            if np.isfinite(out["vol_20d"]) and np.isfinite(fmv) and fmv > 0:
                # Higher vol & lower cap/turnover -> higher Amihud-style illiquidity risk proxy
                out["amihud_proxy_20d"] = float(out["vol_20d"] / max(np.log1p(fmv / 1e8), 0.5))

    # Secondary Future Risk Targets strictly starting at t_first_sell open -> t_first_sell + 20 (DEV purged!)
    ts = int(t_first_sell)
    te = ts + 20
    if ts >= 1 and te < n_cal and cal[te] <= dev_end:
        # Daily close path normalized from open[ts] vs benchmark open[ts]
        p_o = float(panel.hfq_open[ts, sid])
        b_o = float(b_s[ts])
        if np.isfinite(p_o) and p_o > 0 and np.isfinite(b_o) and b_o > 0:
            p_path = np.concatenate([[p_o], c_s[ts : te + 1]])
            b_path = np.concatenate([[b_o], b_s[ts : te + 1]])
            ok_path = np.isfinite(p_path) & (p_path > 0) & np.isfinite(b_path) & (b_path > 0)
            if int(np.sum(ok_path)) >= 10:
                rel_curve = (p_path[ok_path] / p_o) / (b_path[ok_path] / b_o)
                pk_r = np.maximum.accumulate(rel_curve)
                out["future_rel_maxdd_20d"] = float(np.min(rel_curve / np.maximum(pk_r, 1e-12) - 1.0))
                act_d = rel_curve[1:] / rel_curve[:-1] - 1.0
                neg_d = act_d[act_d < 0.0]
                out["future_downside_vol_20d"] = float(np.sqrt(np.mean(neg_d ** 2)) * np.sqrt(242.0)) if len(neg_d) >= 2 else 0.0

    return out


def attach_pit_structured_features_and_balance_sheet(
    events_df: pd.DataFrame,
    panel,
    pit_fund_path: Path,
    dev_end: str = "2021-12-31",
) -> pd.DataFrame:
    """Attach all M0 PIT market/fundamental risk features, secondary targets & PIT balance-sheet denominators."""
    df = events_df.copy().reset_index(drop=True)
    sig_cal_idx = np.asarray(panel.signal_cal_idx, dtype=int)

    # 1. Market risk features + secondary targets
    mkt_rows = []
    for r in df.itertuples(index=False):
        t0 = int(r.t0)
        k_pos = int(np.searchsorted(sig_cal_idx, t0, side="left")) - 1
        mkt_rows.append(_compute_pit_market_risk_for_event(panel, int(r.sid), t0, int(r.t_first_sell), k_pos, dev_end=dev_end))
    mkt_df = pd.DataFrame(mkt_rows)
    for col in mkt_df.columns:
        df[col] = mkt_df[col].to_numpy()
    df["log_float_mv"] = np.log1p(np.maximum(df["float_mv_rmb"].astype(float).fillna(0.0), 0.0))

    # 2. Strictly PIT quarterly fundamentals (`first_available_date <= pub_date`)
    fund_cols_out = [
        "pit_roe_ttm", "pit_roa_ttm", "pit_leverage", "pit_ocf_to_assets", "pit_np_yoy",
        "pit_total_assets", "pit_parent_equity", "pit_ttm_parent_np", "pit_ttm_ocf",
    ]
    for c in fund_cols_out:
        df[c] = np.nan

    if pit_fund_path.exists():
        f_df = pd.read_parquet(pit_fund_path)
        avail_col = "first_available_date" if "first_available_date" in f_df.columns else "announcement_date"
        f_df = f_df[f_df[avail_col].notna()].copy()
        f_df["avail_dt"] = f_df[avail_col].astype(str).str[:10]
        f_df["code6"] = f_df["stock_code"].astype(str).str.zfill(6) if "stock_code" in f_df.columns else f_df["security_id"].astype(str).str.split(".").str[-1].str.zfill(6)
        f_df = f_df.sort_values(["code6", "avail_dt", "report_period"]).reset_index(drop=True)

        # Group by code6 for O(log N) PIT as-of lookup
        by_code: Dict[str, Tuple[np.ndarray, pd.DataFrame]] = {}
        for c6, g in f_df.groupby("code6", sort=False):
            by_code[str(c6)] = (g["avail_dt"].to_numpy(dtype=str), g.reset_index(drop=True))

        # Detect available numeric column names cleanly
        col_assets = next((c for c in ["total_assets", "pit_total_assets", "tot_assets"] if c in f_df.columns), None)
        col_equity = next((c for c in ["parent_equity", "total_equity", "pit_parent_equity"] if c in f_df.columns), None)
        col_np = next((c for c in ["ttm_parent_np", "net_profit_ttm", "parent_np_ttm", "q_parent_np"] if c in f_df.columns), None)
        col_ocf = next((c for c in ["ttm_ocf", "ocf_ttm", "q_ocf"] if c in f_df.columns), None)
        col_roe = next((c for c in ["ttm_roe", "roe_ttm", "pit_roe_ttm", "sq_roe"] if c in f_df.columns), None)
        col_roa = next((c for c in ["ttm_roa", "roa_ttm", "pit_roa_ttm", "sq_roa"] if c in f_df.columns), None)
        col_yoy = next((c for c in ["cum_parent_np_yoy", "sq_core_np_yoy_pct", "q_np_yoy", "ttm_np_yoy"] if c in f_df.columns), None)

        vals_out = {c: np.full(len(df), np.nan, dtype=np.float64) for c in fund_cols_out}
        for i, r in enumerate(df.itertuples(index=False)):
            c6 = str(r.stock_code).zfill(6)
            pub_d = str(r.pub_date)[:10]
            pair = by_code.get(c6)
            if pair is None:
                continue
            dts, g = pair
            idx = int(np.searchsorted(dts, pub_d, side="right")) - 1
            if idx < 0:
                continue
            row_f = g.iloc[idx]
            ta = float(row_f[col_assets]) if col_assets and pd.notna(row_f[col_assets]) else np.nan
            eq = float(row_f[col_equity]) if col_equity and pd.notna(row_f[col_equity]) else np.nan
            np_v = float(row_f[col_np]) if col_np and pd.notna(row_f[col_np]) else np.nan
            ocf_v = float(row_f[col_ocf]) if col_ocf and pd.notna(row_f[col_ocf]) else np.nan
            vals_out["pit_total_assets"][i] = ta
            vals_out["pit_parent_equity"][i] = eq
            vals_out["pit_ttm_parent_np"][i] = np_v
            vals_out["pit_ttm_ocf"][i] = ocf_v
            if col_roe and pd.notna(row_f[col_roe]):
                vals_out["pit_roe_ttm"][i] = float(row_f[col_roe])
            elif np.isfinite(np_v) and np.isfinite(eq) and eq > 1e5:
                vals_out["pit_roe_ttm"][i] = float(np.clip(np_v / eq, -3.0, 3.0))
            if col_roa and pd.notna(row_f[col_roa]):
                vals_out["pit_roa_ttm"][i] = float(row_f[col_roa])
            elif np.isfinite(np_v) and np.isfinite(ta) and ta > 1e5:
                vals_out["pit_roa_ttm"][i] = float(np.clip(np_v / ta, -2.0, 2.0))
            if np.isfinite(ta) and ta > 1e5 and np.isfinite(eq):
                vals_out["pit_leverage"][i] = float(np.clip((ta - eq) / ta, 0.0, 2.0))
            if np.isfinite(ocf_v) and np.isfinite(ta) and ta > 1e5:
                vals_out["pit_ocf_to_assets"][i] = float(np.clip(ocf_v / ta, -2.0, 2.0))
            if col_yoy and pd.notna(row_f[col_yoy]):
                vals_out["pit_np_yoy"][i] = float(np.clip(float(row_f[col_yoy]), -5.0, 5.0))

        for c, arr in vals_out.items():
            df[c] = arr

    return df
