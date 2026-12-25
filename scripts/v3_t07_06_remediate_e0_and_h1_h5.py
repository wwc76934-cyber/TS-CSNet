"""TS-T07 A2/A3/A5 + F1/F2/F3: Repaired E0 Event Study, H1 Earnings Quality (B1-B3 + Future Operating),
and Strictly Controlled H5 Tail-Drop Exemption Experiments.

STRICT SAMPLE DISCIPLINE:
  * ALL analyses, regressions, and portfolio experiments run STRICTLY on DEV (2013-01-01 .. 2021-12-31)
    with strict label-end boundary enforcement (label_end_date <= 2021-12-31).
  * 2022-2025 TEXT CONFIRMATION IS NEVER READ, COMPUTED, OR TOUCHED HERE!
  * All outputs written under outputs/v3_research/t07/audit_fixes/ and outputs/v3_research/t07/event_study/.
"""

from __future__ import annotations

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

from tscs_alpha.v2 import V2ResearchConfig, get_oos_rebalance_indices_v2, load_v2_panel, run_v2_backtest
from tscs_alpha.v2.portfolio import compute_base_weights, estimate_pit_stock_betas, standardize_scores
from tscs_alpha.v3.evaluation.event_study import (
    buildable_calendar_time_event_portfolio,
    cross_sectional_ols_identifiable,
    holm_bonferroni_adjust,
    summarize_event_window_all_estimands,
)
from tscs_alpha.v3.evaluation.metrics import newey_west_t, perf_slice, rank_ic
from tscs_alpha.v3.evaluation.protocol import (
    append_experiment_ledger,
    full_portfolio_metrics,
    paired_strategy_comparison,
)
from tscs_alpha.v3.paths import (
    panel_13y_path,
    resolve_readonly,
    scores_a1_13y_path,
    t07_data_dir,
    t07_out_dir,
)
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn
from tscs_alpha.v3.text_data.pit import (
    first_tradable_date,
    is_label_within_boundary,
    is_trading_day,
    label_end_date,
    market_first_tradable_date,
)
from tscs_alpha.v3.text_features.earnings_quality import (
    WalkForwardTfidfRidge,
    classify_change_reason_lexicon,
)

GOOD_TYPES = {"预增", "略增", "扭亏", "续盈", "减亏"}
BAD_TYPES = {"预减", "略减", "首亏", "增亏", "续亏"}
HORIZONS = [1, 2, 5, 10, 20, 60]
DEV_START = "2013-01-01"
DEV_END = "2021-12-31"
ALL_DEV_MONTHS = [f"{y}-{m:02d}" for y in range(2013, 2022) for m in range(1, 13)]


def build_clean_dev_events(
    panel,
    scores: np.ndarray,
    em_004: pd.DataFrame,
    em_005: Optional[pd.DataFrame],
    pipeline_mode: str = "close_only",
    date_only_rule: str = "after_close",
    lag_days: int = 0,
    enforce_label_end_dev: bool = True,
) -> pd.DataFrame:
    """Build CSI 500 PIT forecast event table for DEV (2013-2021) with multi-benchmark returns & H1 features."""
    cal = np.asarray(panel.cal_dates).astype(str)
    cal_list = list(cal)
    cal_idx = {d: i for i, d in enumerate(cal)}
    codes = np.asarray(panel.stock_codes).astype(str)
    code6_to_col = {c.split(".")[1]: i for i, c in enumerate(codes)}
    sig = np.asarray(panel.signal_dates).astype(str)
    O = panel.hfq_open.astype(np.float64)
    C = panel.hfq_close.astype(np.float64)
    CB = panel.can_buy_open

    # Restrict strictly to notices in [DEV_START, DEV_END]
    fc = em_004[(em_004["notice_date"] >= DEV_START) & (em_004["notice_date"] <= DEV_END)].copy()
    fc = fc.sort_values(["notice_date", "security_id", "report_period", "document_id"]).drop_duplicates(
        subset=["document_id"], keep="last"
    ).reset_index(drop=True)

    # Map deducted net profit (005) by (stock_code, report_period, notice_date) if available
    map_005: Dict[Tuple[str, str, str], float] = {}
    if em_005 is not None and not em_005.empty:
        sub5 = em_005[(em_005["notice_date"] >= DEV_START) & (em_005["notice_date"] <= DEV_END)]
        for _, r5 in sub5.iterrows():
            if np.isfinite(r5["amp_mid"]):
                map_005[(str(r5["stock_code"]), str(r5["report_period"]), str(r5["notice_date"]))] = float(r5["amp_mid"])

    # Pre-compute firm's historical prior-year amp_mid (strictly causal: earlier report_period!)
    hist_amp_by_code: Dict[str, List[Tuple[str, float]]] = {}
    all_hist = em_004[em_004["notice_date"] <= DEV_END].sort_values(["notice_date", "report_period"])
    for _, r in all_hist.iterrows():
        if np.isfinite(r["amp_mid"]):
            hist_amp_by_code.setdefault(str(r["stock_code"]), []).append((str(r["notice_date"]), float(r["amp_mid"])))

    rows: List[Dict[str, Any]] = []
    # Cache per-k style residualizers so style-adjusted returns are fast
    k_cache: Dict[int, Dict[str, Any]] = {}

    for _, r in fc.iterrows():
        c6 = str(r["stock_code"])
        col = code6_to_col.get(c6)
        if col is None:
            continue
        nd = str(r["notice_date"])[:10]
        pub = str(r["published_at"])
        k = int(np.searchsorted(sig, nd, side="right")) - 1
        if k < 0:
            continue

        if k not in k_cache:
            vm = panel.valid_mask[k]
            slots = np.where(vm)[0]
            sids = panel.member_idx[k, slots]
            wb = compute_base_weights(panel, k, vm, method="raw_float_mv_cap2", float_mv_cap=0.02)[slots]
            ind = panel.industry_id[k, slots].astype(int)
            betas = estimate_pit_stock_betas(panel, k, slots, lookback_days=120)
            turn20 = np.nanmean(panel.X_seq[k, slots, :, 4], axis=1)
            S_style = np.column_stack([
                np.nan_to_num(panel.X_stat[k, slots, 4]),  # size
                np.nan_to_num((betas - betas.mean()) / (betas.std() + 1e-8)),
                np.nan_to_num(panel.X_stat[k, slots, 6]),  # vol60
                np.nan_to_num(turn20),
            ])
            k_cache[k] = {
                "slots": slots, "sids": sids, "sid_to_pos": {int(s): j for j, s in enumerate(sids)},
                "wb": wb, "ind": ind, "S_style": S_style,
                "scores": scores[k, slots].astype(np.float64),
                "roe": panel.X_stat[k, slots, 2].astype(np.float64),
                "ep": panel.X_stat[k, slots, 0].astype(np.float64),
            }
        kc = k_cache[k]
        pos_in_k = kc["sid_to_pos"].get(col)
        if pos_in_k is None:
            continue

        t0 = first_tradable_date(pub, cal_list, lag_days=lag_days, pipeline_mode=pipeline_mode, date_only_rule=date_only_rule)
        if t0 is None or t0 not in cal_idx:
            continue
        i0 = cal_idx[t0]
        mkt_t0 = market_first_tradable_date(pub, cal_list, date_only_rule=date_only_rule)
        i_mkt = cal_idx[mkt_t0] if (mkt_t0 and mkt_t0 in cal_idx) else i0
        on_td = is_trading_day(nd, cal_list)

        # Pre-reaction anchor: close strictly before market could know the notice
        # If non-trading day, close of trading day immediately preceding nd (= i_mkt - 1)
        # If trading day: if date_only_rule=='pre_open', i_mkt - 1; if after_close, close(nd - 1) or close(nd)
        if not on_td:
            i_pre_close = i_mkt - 1
        elif nd in cal_idx:
            i_pre_close = cal_idx[nd] - 1
        else:
            i_pre_close = i_mkt - 1

        mem = kc["sids"]
        ind_mem = kc["ind"]
        my_ind = int(ind_mem[pos_in_k])
        same_ind_mask = ind_mem == my_ind
        wb_mem = kc["wb"]

        # Lexicon classification (H1 B2)
        reason_txt = str(r["change_reason"] or "").strip()
        lex = classify_change_reason_lexicon(reason_txt)

        # Deducted profit growth (005) & historical growth delta
        amp_004 = float(r["amp_mid"]) if pd.notna(r["amp_mid"]) else np.nan
        amp_005 = map_005.get((c6, str(r["report_period"]), nd), np.nan)
        amp_005_minus_004 = (amp_005 - amp_004) if (np.isfinite(amp_005) and np.isfinite(amp_004)) else np.nan
        prior_list = [v for (pd_d, v) in hist_amp_by_code.get(c6, []) if pd_d < nd]
        amp_chg_vs_hist = (amp_004 - prior_list[-1]) if (np.isfinite(amp_004) and prior_list) else np.nan

        # Standardized V2 score at latest weekly snapshot k
        sc_k = kc["scores"]
        fin_sc = np.isfinite(sc_k)
        v2_z = float((sc_k[pos_in_k] - np.mean(sc_k[fin_sc])) / (np.std(sc_k[fin_sc]) + 1e-12)) if (fin_sc.sum() > 20 and np.isfinite(sc_k[pos_in_k])) else np.nan

        # Future operating metric (strictly inside DEV): change in PIT ROE_TTM & EP_TTM ~120 trading days later (k+24 weeks)
        future_roe_chg = np.nan
        future_ep_chg = np.nan
        k_fut = k + 24
        if k_fut < len(sig) and str(sig[k_fut]) <= DEV_END:
            vm_f = panel.valid_mask[k_fut]
            sids_f = panel.member_idx[k_fut, vm_f]
            hit_f = np.where(sids_f == col)[0]
            if len(hit_f) > 0:
                slot_f = np.where(vm_f)[0][hit_f[0]]
                r0, r1 = kc["roe"][pos_in_k], float(panel.X_stat[k_fut, slot_f, 2])
                e0_v, e1_v = kc["ep"][pos_in_k], float(panel.X_stat[k_fut, slot_f, 0])
                if np.isfinite(r0) and np.isfinite(r1):
                    future_roe_chg = r1 - r0
                if np.isfinite(e0_v) and np.isfinite(e1_v):
                    future_ep_chg = e1_v - e0_v

        rec: Dict[str, Any] = {
            "document_id": str(r["document_id"]),
            "security_id": str(r["security_id"]),
            "code": c6,
            "stock_col": int(col),
            "notice": nd,
            "published_at": pub,
            "report_period": str(r["report_period"]),
            "month": nd[:7],
            "year": nd[:4],
            "is_non_trading_day": not on_td,
            "t0": t0,
            "i0": int(i0),
            "mkt_t0": mkt_t0,
            "can_buy_at_t0": bool(CB[i0, col]),
            "predict_type": str(r["predict_type"]),
            "good": 1.0 if str(r["predict_type"]) in GOOD_TYPES else 0.0,
            "bad": 1.0 if str(r["predict_type"]) in BAD_TYPES else 0.0,
            "amp_004": amp_004,
            "amp_005": amp_005,
            "amp_005_minus_004": amp_005_minus_004,
            "amp_chg_vs_hist": amp_chg_vs_hist,
            "reason_text": reason_txt,
            "reason_len": len(reason_txt),
            "v2_z": v2_z,
            "k": int(k),
            "industry_id": my_ind,
            "size_z": float(kc["S_style"][pos_in_k, 0]),
            "beta_z": float(kc["S_style"][pos_in_k, 1]),
            "vol_z": float(kc["S_style"][pos_in_k, 2]),
            "turn_z": float(kc["S_style"][pos_in_k, 3]),
            "future_roe_chg_6m": future_roe_chg,
            "future_ep_chg_6m": future_ep_chg,
            **lex,
        }

        # Pre-10d & reaction returns
        if i_pre_close >= 11:
            s_pre = C[i_pre_close, col] / O[i_pre_close - 10, col] - 1.0
            m_pre = C[i_pre_close, mem] / O[i_pre_close - 10, mem] - 1.0
            rec["pre10"] = float(s_pre - np.nanmean(m_pre)) if np.isfinite(s_pre) else np.nan
        else:
            rec["pre10"] = np.nan

        if i_pre_close >= 0 and i0 > i_pre_close:
            s_re = O[i0, col] / C[i_pre_close, col] - 1.0
            m_re = O[i0, mem] / C[i_pre_close, mem] - 1.0
            rec["react"] = float(s_re - np.nanmean(m_re)) if np.isfinite(s_re) else np.nan
        else:
            rec["react"] = np.nan

        # Post-t0 tradable returns at horizons [1, 2, 5, 10, 20, 60]
        for h in HORIZONS:
            end_d = label_end_date(t0, h, cal_list)
            within = (end_d is not None) and ((not enforce_label_end_dev) or (end_d <= DEV_END))
            rec[f"end_date_{h}"] = end_d or ""
            rec[f"within_dev_{h}"] = bool(within)
            if not within or i0 + h >= O.shape[0]:
                rec[f"raw_{h}"] = np.nan
                rec[f"car_{h}"] = np.nan
                rec[f"car_proxy_{h}"] = np.nan
                rec[f"car_ind_{h}"] = np.nan
                rec[f"car_style_{h}"] = np.nan
                continue
            p0_s, p1_s = O[i0, col], O[i0 + h, col]
            if not (np.isfinite(p0_s) and p0_s > 0 and np.isfinite(p1_s) and p1_s > 0):
                for pref in ("raw", "car", "car_proxy", "car_ind", "car_style"):
                    rec[f"{pref}_{h}"] = np.nan
                continue
            rs = float(p1_s / p0_s - 1.0)
            rm = np.where((O[i0, mem] > 0) & (O[i0 + h, mem] > 0), O[i0 + h, mem] / np.where(O[i0, mem] > 0, O[i0, mem], 1.0) - 1.0, np.nan)
            ew_m = float(np.nanmean(rm))
            ok_m = np.isfinite(rm)
            prx_m = float(np.sum(wb_mem[ok_m] * rm[ok_m]) / max(float(wb_mem[ok_m].sum()), 1e-12)) if ok_m.any() else ew_m
            ind_ok = ok_m & same_ind_mask
            ind_m = float(np.nanmean(rm[ind_ok])) if int(ind_ok.sum()) >= 3 else ew_m

            # Style-adjusted return via cross-sectional OLS of rm on [1, size, beta, vol, turn]
            if int(ok_m.sum()) >= 30:
                Xs = np.column_stack([np.ones(int(ok_m.sum())), kc["S_style"][ok_m]])
                bs, *_ = np.linalg.lstsq(Xs, rm[ok_m], rcond=None)
                exp_s = float(np.concatenate([[1.0], kc["S_style"][pos_in_k]]) @ bs)
                style_adj = rs - exp_s
            else:
                style_adj = rs - ew_m

            rec[f"raw_{h}"] = rs
            rec[f"car_{h}"] = rs - ew_m
            rec[f"car_proxy_{h}"] = rs - prx_m
            rec[f"car_ind_{h}"] = rs - ind_m
            rec[f"car_style_{h}"] = style_adj

        rows.append(rec)

    df = pd.DataFrame(rows)
    if not df.empty:
        # Industry-relative amp_004 within same (year, report_period, industry)
        df["amp_ind_rel"] = df["amp_004"] - df.groupby(["report_period", "industry_id"])["amp_004"].transform("median")
    return df


def run_a3_fama_macbeth_remediation(panel, scores: np.ndarray, ev_clean: pd.DataFrame, out_audit: Path, out_ev: Path) -> Dict[str, Any]:
    """A3: Repair Fama-MacBeth cross-sectional regressions (no zero-fill for unidentified columns!)."""
    sig = np.asarray(panel.signal_dates).astype(str)
    cal = np.asarray(panel.cal_dates).astype(str)
    codes = np.asarray(panel.stock_codes).astype(str)
    oos = [
        k for k in range(len(sig))
        if DEV_START <= sig[k] <= DEV_END
        and np.isfinite(scores[k]).sum() > 100
        and str(panel.label_end_dates[k]) <= DEV_END  # strict A5 label-end cutoff!
    ][::2]

    # Deterministic sort by (published_at, document_id) so latest event selection never depends on accidental order!
    ev_sorted = ev_clean.sort_values(["published_at", "document_id"]).copy()
    ev_by_code = {c: g for c, g in ev_sorted.groupby("code")}

    # Run sensitivity across min_nonzero_binary in (1, 3, 5)
    summary_all: Dict[str, Any] = {}
    for min_grp in (1, 3, 5):
        per_reb = []
        for k in oos:
            vm = panel.label_valid[k] & np.isfinite(scores[k])
            slots = np.where(vm)[0]
            sids = panel.member_idx[k, slots]
            y = panel.y_raw[k, slots].astype(np.float64)
            s = scores[k, slots].astype(np.float64)
            z = (s - s.mean()) / (s.std() + 1e-12)
            yr = np.argsort(np.argsort(y)) / (len(y) - 1) - 0.5
            d_sig = sig[k]
            lo = cal[max(0, int(panel.signal_cal_idx[k]) - 10)]

            good = np.zeros(len(slots))
            bad = np.zeros(len(slots))
            amp = np.full(len(slots), np.nan)
            q_lex = np.full(len(slots), np.nan)
            sus_pos = np.zeros(len(slots))
            one_pos = np.zeros(len(slots))

            for j, sid in enumerate(sids):
                c6 = codes[sid].split(".")[1]
                g = ev_by_code.get(c6)
                if g is None:
                    continue
                g = g[(g["notice"] > lo) & (g["notice"] <= d_sig)]
                if len(g):
                    last = g.iloc[-1]  # strictly latest by (published_at, document_id)
                    good[j] = float(last["good"])
                    bad[j] = float(last["bad"])
                    amp[j] = float(last["amp_004"]) if pd.notna(last["amp_004"]) else np.nan
                    q_lex[j] = float(last["quality_lexicon_score"]) if pd.notna(last["quality_lexicon_score"]) else np.nan
                    if last["good"] == 1 and last["driver_regime"] == "sustainable_operating":
                        sus_pos[j] = 1.0
                    if last["good"] == 1 and last["driver_regime"] == "one_off_nonrecurring":
                        one_pos[j] = 1.0

            ind = panel.industry_id[k, slots].astype(int)
            ols_res = cross_sectional_ols_identifiable(
                yr, ind, {"v2_z": z, "good": good, "bad": bad}, min_nonzero_binary=min_grp
            )
            ols_h1 = cross_sectional_ols_identifiable(
                yr, ind, {"v2_z": z, "good_sus": sus_pos, "good_oneoff": one_pos, "bad": bad}, min_nonzero_binary=min_grp
            )

            # Residual return controlling industry + V2 score for event-subset IC
            uniq_ind = np.unique(ind)
            Xb = np.column_stack([(ind[:, None] == uniq_ind[None, :]).astype(float), z])
            bb, *_ = np.linalg.lstsq(Xb, yr, rcond=None)
            resid_yr = yr - Xb @ bb
            has = (good + bad) > 0
            per_reb.append({
                "k": int(k), "date": d_sig, "n_obs": len(slots),
                "n_event": int(has.sum()), "n_good": int(good.sum()), "n_bad": int(bad.sum()),
                "n_good_sus": int(sus_pos.sum()), "n_good_oneoff": int(one_pos.sum()),
                "design_rank": ols_res["design_rank"], "design_cols": ols_res["design_cols"],
                "coef_score": ols_res["coefs"]["v2_z"],
                "coef_good": ols_res["coefs"]["good"],
                "coef_bad": ols_res["coefs"]["bad"],
                "coef_good_sus": ols_h1["coefs"]["good_sus"],
                "coef_good_oneoff": ols_h1["coefs"]["good_oneoff"],
                "ic_amp_events": rank_ic(np.where(has, amp, np.nan), y) if int(has.sum()) >= 20 else np.nan,
                "ic_amp_resid_events": rank_ic(np.where(has, amp, np.nan), resid_yr) if int(has.sum()) >= 20 else np.nan,
                "ic_lex_events": rank_ic(np.where(has, q_lex, np.nan), y) if int(np.isfinite(np.where(has, q_lex, np.nan)).sum()) >= 20 else np.nan,
                "ic_lex_resid_events": rank_ic(np.where(has, q_lex, np.nan), resid_yr) if int(np.isfinite(np.where(has, q_lex, np.nan)).sum()) >= 20 else np.nan,
                "mean_v2_z_good": float(z[good == 1].mean()) if good.sum() else np.nan,
                "mean_v2_z_bad": float(z[bad == 1].mean()) if bad.sum() else np.nan,
            })
        df_fm = pd.DataFrame(per_reb)
        if min_grp == 1:
            df_fm.to_csv(out_ev / "e0_fixed_fama_macbeth_by_rebalance.csv", index=False)

        stats_grp: Dict[str, Any] = {"min_group_size": min_grp, "total_rebalances_dev_purged": int(len(df_fm))}
        for col in ["coef_score", "coef_good", "coef_bad", "coef_good_sus", "coef_good_oneoff",
                    "ic_amp_events", "ic_amp_resid_events", "ic_lex_events", "ic_lex_resid_events",
                    "mean_v2_z_good", "mean_v2_z_bad"]:
            x = df_fm[col].dropna().to_numpy(dtype=np.float64)
            nw = newey_west_t(x, lag=2) if len(x) >= 6 else {"mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan")}
            # Winsorized 2.5%/97.5% outlier sensitivity
            if len(x) >= 10:
                lo_w, hi_w = np.quantile(x, [0.025, 0.975])
                nw_w = newey_west_t(np.clip(x, lo_w, hi_w), lag=2)
            else:
                nw_w = {"mean": float("nan"), "t": float("nan")}
            stats_grp[col] = {
                "valid_periods": int(len(x)),
                "unidentified_na_periods": int(len(df_fm) - len(x)),
                "mean": nw["mean"], "nw_se": nw["se"], "nw_t": nw["t"], "nw_p": nw["p"],
                "winsor_mean": nw_w["mean"], "winsor_nw_t": nw_w["t"],
            }
        summary_all[f"min_group_{min_grp}"] = stats_grp

    # Load original T06 summary for direct Before-vs-After comparison
    t06_e0_path = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "experiments" / "e0_summary.json"
    if t06_e0_path.exists():
        summary_all["t06_buggy_baseline"] = json.loads(t06_e0_path.read_text(encoding="utf-8"))["incremental_fama_macbeth_rank_return"]

    (out_audit / "a3_fama_macbeth_remediation.json").write_text(json.dumps(summary_all, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_all


def run_f2_h1_earnings_quality(ev_clean: pd.DataFrame, out_ev: Path) -> Dict[str, Any]:
    """F2: H1 Earnings Growth Quality (B1 Structured vs B2 Lexicon vs B3 Walk-Forward TF-IDF + Placebos + Operating Pred)."""
    print("\n[3/5] F2: Running H1 Earnings Growth Quality (B1, B2, B3 Walk-Forward TF-IDF, P1-P3 Placebos, Future Operating)...", flush=True)
    # Use clean events with valid 20d return inside DEV (primary biweekly-to-monthly horizon) & 10d/60d
    df = ev_clean[ev_clean["within_dev_20"] & np.isfinite(ev_clean["car_style_20"])].copy()

    # 1. Taxonomy & Driver Regime Breakdown (Positive forecasts only: sustainable vs one-off vs cyclical vs mixed)
    pos = df[df["good"] == 1].copy()
    reg_rows = []
    for reg, g in pos.groupby("driver_regime"):
        rec: Dict[str, Any] = {
            "driver_regime": reg, "n_events": int(len(g)),
            "share_of_positive_pct": round(100.0 * len(g) / max(len(pos), 1), 2),
            "median_amp_004": float(g["amp_004"].median()),
            "median_amp_005": float(g["amp_005"].median()) if g["amp_005"].notna().any() else np.nan,
            "mean_v2_z": float(g["v2_z"].mean()),
        }
        for h in (5, 10, 20, 60):
            sub_h = g[g[f"within_dev_{h}"] & np.isfinite(g[f"car_style_{h}"])]
            st = summarize_event_window_all_estimands(sub_h, f"car_style_{h}", h, ALL_DEV_MONTHS)
            rec[f"car_style_{h}_ev_mean"] = st.get("event_weighted_mean", np.nan)
            rec[f"car_style_{h}_t_twoway"] = st.get("event_t_twoway", np.nan)
            rec[f"car_style_{h}_t_datehac"] = st.get("event_t_date_hac", np.nan)
        # Future operating metric predictability (6-month PIT ROE_TTM & EP_TTM change!)
        sub_op = g.dropna(subset=["future_roe_chg_6m"])
        if len(sub_op) >= 15:
            st_op = summarize_event_window_all_estimands(sub_op, "future_roe_chg_6m", 20, ALL_DEV_MONTHS)
            rec["future_roe_chg_6m_mean"] = st_op.get("event_weighted_mean", np.nan)
            rec["future_roe_chg_6m_t_twoway"] = st_op.get("event_t_twoway", np.nan)
            rec["n_with_future_roe"] = int(len(sub_op))
        reg_rows.append(rec)
    reg_df = pd.DataFrame(reg_rows).sort_values("n_events", ascending=False)
    reg_df.to_csv(out_ev / "f2_h1_positive_driver_regimes_dev.csv", index=False)

    # 2. Controlled Cross-Sectional Regression within Positive Forecasts (and All Forecasts):
    #    Control for predict_type, amp_004, v2_z, size, beta, vol, turn, industry -> test sustainable vs one-off!
    def _run_controlled_h1_test(sub_df: pd.DataFrame, target_col: str, horizon_h: int) -> Dict[str, Any]:
        s = sub_df[np.isfinite(sub_df[target_col]) & np.isfinite(sub_df["amp_004"]) & np.isfinite(sub_df["v2_z"]) & (sub_df["text_status"] != "MISSING_TEXT")].copy()
        if len(s) < 100:
            return {"n": int(len(s)), "insufficient": True}
        # Rank-normalize numeric controls cleanly
        amp_r = s["amp_004"].rank(pct=True).to_numpy() - 0.5
        is_sus = (s["driver_regime"] == "sustainable_operating").astype(float).to_numpy()
        is_one = (s["driver_regime"] == "one_off_nonrecurring").astype(float).to_numpy()
        q_lex = s["quality_lexicon_score"].to_numpy(dtype=np.float64)
        controls = np.column_stack([
            np.ones(len(s)),
            s["good"].to_numpy(),
            amp_r,
            s["v2_z"].to_numpy(),
            s["size_z"].to_numpy(),
            s["beta_z"].to_numpy(),
            s["vol_z"].to_numpy(),
            s["turn_z"].to_numpy(),
        ])
        y = s[target_col].to_numpy(dtype=np.float64)
        # Residualize target on B1 numeric + V2 + style controls first, then cluster-test lexicon score & (sus - oneoff)
        b_c, *_ = np.linalg.lstsq(controls, y, rcond=None)
        y_resid = y - controls @ b_c
        s["y_resid"] = y_resid
        sus_sub = s[s["driver_regime"] == "sustainable_operating"]
        one_sub = s[s["driver_regime"] == "one_off_nonrecurring"]
        st_sus = summarize_event_window_all_estimands(sus_sub, "y_resid", horizon_h, ALL_DEV_MONTHS)
        st_one = summarize_event_window_all_estimands(one_sub, "y_resid", horizon_h, ALL_DEV_MONTHS)
        diff_mean = st_sus.get("event_weighted_mean", np.nan) - st_one.get("event_weighted_mean", np.nan)
        diff_se = np.sqrt((st_sus.get("event_se_twoway", np.nan) ** 2) + (st_one.get("event_se_twoway", np.nan) ** 2))
        diff_t = diff_mean / max(diff_se, 1e-12)
        return {
            "n": int(len(s)),
            "n_sustainable": int(len(sus_sub)),
            "n_one_off": int(len(one_sub)),
            "resid_ic_lexicon_score": rank_ic(q_lex, y_resid),
            "sustainable_resid_mean": st_sus.get("event_weighted_mean", np.nan),
            "one_off_resid_mean": st_one.get("event_weighted_mean", np.nan),
            "sus_minus_oneoff_resid": float(diff_mean),
            "sus_minus_oneoff_se": float(diff_se),
            "sus_minus_oneoff_t": float(diff_t),
        }

    h1_controlled = {
        "car_style_10_all_events": _run_controlled_h1_test(df[df["within_dev_10"]], "car_style_10", 10),
        "car_style_20_all_events": _run_controlled_h1_test(df, "car_style_20", 20),
        "car_style_60_all_events": _run_controlled_h1_test(df[df["within_dev_60"]], "car_style_60", 60),
        "car_style_20_positive_only": _run_controlled_h1_test(pos, "car_style_20", 20),
        "future_roe_chg_6m_all": _run_controlled_h1_test(df.dropna(subset=["future_roe_chg_6m"]), "future_roe_chg_6m", 20),
        "future_roe_chg_6m_positive_only": _run_controlled_h1_test(pos.dropna(subset=["future_roe_chg_6m"]), "future_roe_chg_6m", 20),
    }

    # 3. B1 vs B2 vs B3 (Walk-Forward TF-IDF + Ridge) + P1 (Random Text) & P2 (Shifted 1y Same-Firm Text) Placebos!
    # Strict annual walk-forward on DEV 2016..2021 (train strictly on prior years with end_date_20 <= test_year_start!)
    wf_df = df[(df["text_status"] != "MISSING_TEXT") & np.isfinite(df["amp_004"]) & np.isfinite(df["v2_z"])].copy()
    wf_df["yr_int"] = wf_df["year"].astype(int)
    rng = np.random.default_rng(42)

    wf_preds = []
    for test_yr in range(2016, 2022):
        train_cut = f"{test_yr - 1}-12-31"
        tr = wf_df[wf_df["end_date_20"] <= train_cut].copy()
        te = wf_df[wf_df["yr_int"] == test_yr].copy()
        if len(tr) < 200 or len(te) < 50:
            continue

        # Target: style-adjusted 20d CAR residualized on V2_z (strictly fit on train!)
        X_tr_v2 = np.column_stack([np.ones(len(tr)), tr["v2_z"].to_numpy()])
        b_v2, *_ = np.linalg.lstsq(X_tr_v2, tr["car_style_20"].to_numpy(), rcond=None)
        y_tr_res = tr["car_style_20"].to_numpy() - X_tr_v2 @ b_v2
        y_te_res = te["car_style_20"].to_numpy() - np.column_stack([np.ones(len(te)), te["v2_z"].to_numpy()]) @ b_v2

        # B1: Structured numeric Ridge (good, bad, rank_amp) fit on train
        X_tr_b1 = np.column_stack([np.ones(len(tr)), tr["good"].to_numpy(), tr["bad"].to_numpy(), tr["amp_004"].rank(pct=True).to_numpy() - 0.5])
        X_te_b1 = np.column_stack([np.ones(len(te)), te["good"].to_numpy(), te["bad"].to_numpy(), te["amp_004"].rank(pct=True).to_numpy() - 0.5])
        b1_coef = np.linalg.solve(X_tr_b1.T @ X_tr_b1 + 10.0 * np.eye(4), X_tr_b1.T @ y_tr_res)
        pred_b1 = X_te_b1 @ b1_coef

        # B2: Fixed domain lexicon score (no training needed!)
        pred_b2 = te["quality_lexicon_score"].to_numpy()

        # B3: Walk-Forward TF-IDF + Ridge trained on y_tr_res - (X_tr_b1 @ b1_coef) (pure text residual beyond B1!)
        y_tr_after_b1 = y_tr_res - (X_tr_b1 @ b1_coef)
        tfidf = WalkForwardTfidfRidge(max_features=2000, min_df=5, ridge_alpha=150.0)
        tfidf.fit(tr["reason_text"].tolist(), y_tr_after_b1)
        pred_b3 = tfidf.predict(te["reason_text"].tolist())

        # Placebo P1: Randomly permute other-firm texts within test year
        shuf_texts = te["reason_text"].iloc[rng.permutation(len(te))].tolist()
        pred_p1 = tfidf.predict(shuf_texts)

        # Placebo P2: Same-firm text from prior year (if exists, else random)
        prior_text_map = tr.sort_values("notice").drop_duplicates("code", keep="last").set_index("code")["reason_text"].to_dict()
        p2_texts = [prior_text_map.get(c, shuf_texts[idx]) for idx, c in enumerate(te["code"].tolist())]
        pred_p2 = tfidf.predict(p2_texts)

        # Also test B3 predicting FUTURE 6-month ROE change (operating fundamental predictability!)
        tr_op = tr.dropna(subset=["future_roe_chg_6m"])
        te_op_y = te["future_roe_chg_6m"].to_numpy()
        tfidf_op = WalkForwardTfidfRidge(max_features=2000, min_df=5, ridge_alpha=150.0)
        tfidf_op.fit(tr_op["reason_text"].tolist(), tr_op["future_roe_chg_6m"].to_numpy())
        pred_b3_op = tfidf_op.predict(te["reason_text"].tolist())

        out_te = te[["document_id", "code", "notice", "year", "month", "i0", "car_style_20", "future_roe_chg_6m"]].copy()
        out_te["y_resid_v2"] = y_te_res
        out_te["y_resid_v2_b1"] = y_te_res - pred_b1
        out_te["pred_b1"] = pred_b1
        out_te["pred_b2_lex"] = pred_b2
        out_te["pred_b3_tfidf"] = pred_b3
        out_te["pred_p1_random_text"] = pred_p1
        out_te["pred_p2_lagged_firm_text"] = pred_p2
        out_te["pred_b3_operating"] = pred_b3_op
        wf_preds.append(out_te)

    wf_all = pd.concat(wf_preds, ignore_index=True)
    wf_all.to_csv(out_ev / "f2_h1_walkforward_b1_b2_b3_dev_2016_2021.csv", index=False)

    # Summarize Walk-Forward OOS IC across 2016-2021 by quarter/year (with NW t-stat across years/quarters)
    wf_all["yq"] = wf_all["notice"].str[:4] + "Q" + (((wf_all["notice"].str[5:7].astype(int) - 1) // 3) + 1).astype(str)
    model_rows = []
    for m_name, p_col, tgt_col in [
        ("B1_Structured_Numbers_vs_V2Resid", "pred_b1", "y_resid_v2"),
        ("B2_Domain_Lexicon_vs_B1V2Resid", "pred_b2_lex", "y_resid_v2_b1"),
        ("B3_WalkForward_TFIDF_vs_B1V2Resid", "pred_b3_tfidf", "y_resid_v2_b1"),
        ("P1_Placebo_RandomText_vs_B1V2Resid", "pred_p1_random_text", "y_resid_v2_b1"),
        ("P2_Placebo_PriorYrText_vs_B1V2Resid", "pred_p2_lagged_firm_text", "y_resid_v2_b1"),
        ("B2_Lexicon_Predict_FutureROE6m", "pred_b2_lex", "future_roe_chg_6m"),
        ("B3_TFIDF_Predict_FutureROE6m", "pred_b3_operating", "future_roe_chg_6m"),
    ]:
        pooled_ic = rank_ic(wf_all[p_col].to_numpy(), wf_all[tgt_col].to_numpy())
        q_ics = [
            rank_ic(g[p_col].to_numpy(), g[tgt_col].to_numpy())
            for _, g in wf_all.groupby("yq")
            if int(np.isfinite(g[tgt_col]).sum()) >= 25
        ]
        q_arr = np.array([x for x in q_ics if np.isfinite(x)], dtype=np.float64)
        nw_q = newey_west_t(q_arr, lag=2) if len(q_arr) >= 6 else {"mean": float("nan"), "t": float("nan"), "p": float("nan")}
        model_rows.append({
            "Model": m_name,
            "Pooled_RankIC_2016_2021": pooled_ic,
            "Quarterly_Mean_RankIC": nw_q["mean"],
            "Quarterly_NW_t": nw_q["t"],
            "Quarterly_NW_p": nw_q["p"],
            "Valid_Quarters": int(len(q_arr)),
            "N_Test_Events": int(np.isfinite(wf_all[tgt_col]).sum()),
        })
    df_m = pd.DataFrame(model_rows)
    df_m["Holm_p"] = holm_bonferroni_adjust(df_m["Quarterly_NW_p"].tolist())
    df_m.to_csv(out_ev / "f2_h1_model_comparison_b1_b2_b3_dev.csv", index=False)

    res = {"controlled_regime_tests": h1_controlled, "walkforward_models": model_rows}
    (out_ev / "f2_h1_summary_dev.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("  H1 Model Comparison (DEV 2016-2021 Walk-Forward):")
    print(df_m[["Model", "Pooled_RankIC_2016_2021", "Quarterly_Mean_RankIC", "Quarterly_NW_t", "Holm_p"]].round(4).to_string(index=False))
    return res


def run_f3_h5_controlled_exemption(panel, scores: np.ndarray, ev_clean: pd.DataFrame, cfg: V2ResearchConfig, out_ev: Path) -> Dict[str, Any]:
    """F3: H5 Forensic Analysis of V2 Event-Stock Score Penalty & Strictly Controlled Exemption Counterfactuals (DEV 2013-2021)."""
    print("\n[4/5] F3: Running H5 Event-Stock Score Penalty Forensics & Controlled Exemption Portfolio Experiments (DEV only)...", flush=True)
    # 1. Forensic regression: WHY do event stocks have lower V2 score (-0.30 / -0.35 sigma)?
    sig = np.asarray(panel.signal_dates).astype(str)
    cal = np.asarray(panel.cal_dates).astype(str)
    codes = np.asarray(panel.stock_codes).astype(str)
    dev_cfg = replace(cfg, test_years=tuple(range(2013, 2022)))
    rebal_dev = get_oos_rebalance_indices_v2(panel, dev_cfg)

    ev_sorted = ev_clean.sort_values(["published_at", "document_id"]).copy()
    ev_by_code = {c: g for c, g in ev_sorted.groupby("code")}

    # Pre-build rebalance-level event lookup for fast & exact hooks
    event_map_by_k: Dict[int, Dict[int, Dict[str, Any]]] = {}
    pen_rows, tail_rows = [], []

    for k in rebal_dev:
        k = int(k)
        vm = panel.valid_mask[k] & np.isfinite(scores[k])
        slots = np.where(vm)[0]
        sids = panel.member_idx[k, slots]
        d_sig = sig[k]
        lo = cal[max(0, int(panel.signal_cal_idx[k]) - 10)]  # last 10 trading days (matching E0)

        s = scores[k, slots].astype(np.float64)
        z = (s - s.mean()) / (s.std() + 1e-12)
        betas = estimate_pit_stock_betas(panel, k, slots, lookback_days=120)
        turn20 = np.nanmean(panel.X_seq[k, slots, :, 4], axis=1)
        vol60 = panel.X_stat[k, slots, 6].astype(np.float64)
        size = panel.X_stat[k, slots, 4].astype(np.float64)
        ind = panel.industry_id[k, slots].astype(int)

        ev_info_k: Dict[int, Dict[str, Any]] = {}
        is_any = np.zeros(len(slots))
        is_good = np.zeros(len(slots))
        is_bad = np.zeros(len(slots))
        is_sus_good = np.zeros(len(slots))

        for j, sid in enumerate(sids):
            c6 = codes[sid].split(".")[1]
            g = ev_by_code.get(c6)
            if g is None:
                continue
            g = g[(g["notice"] > lo) & (g["notice"] <= d_sig)]
            if len(g):
                last = g.iloc[-1]
                ev_info_k[int(sid)] = {
                    "good": float(last["good"]),
                    "bad": float(last["bad"]),
                    "sus_good": 1.0 if (last["good"] == 1.0 and last["driver_regime"] == "sustainable_operating") else 0.0,
                    "one_good": 1.0 if (last["good"] == 1.0 and last["driver_regime"] == "one_off_nonrecurring") else 0.0,
                }
                is_any[j] = 1.0
                is_good[j] = float(last["good"])
                is_bad[j] = float(last["bad"])
                is_sus_good[j] = ev_info_k[int(sid)]["sus_good"]
        event_map_by_k[k] = ev_info_k

        # Decompose raw V2_z penalty on event stocks vs residual V2_z after controlling for [industry, size, beta, vol60, turn20]
        uniq = np.unique(ind)
        D = (ind[:, None] == uniq[None, :]).astype(np.float64)
        S_ctrl = np.column_stack([
            D,
            np.nan_to_num(size),
            np.nan_to_num((betas - betas.mean()) / (betas.std() + 1e-8)),
            np.nan_to_num(vol60),
            np.nan_to_num(turn20),
        ])
        b_s, *_ = np.linalg.lstsq(S_ctrl, z, rcond=None)
        z_after_style = z - S_ctrl @ b_s

        if is_good.sum() >= 3 or is_bad.sum() >= 3:
            pen_rows.append({
                "date": d_sig, "month": d_sig[5:7],
                "n_good": int(is_good.sum()), "n_bad": int(is_bad.sum()),
                "raw_z_good": float(z[is_good == 1].mean()) if is_good.sum() >= 1 else np.nan,
                "after_style_z_good": float(z_after_style[is_good == 1].mean()) if is_good.sum() >= 1 else np.nan,
                "raw_z_bad": float(z[is_bad == 1].mean()) if is_bad.sum() >= 1 else np.nan,
                "after_style_z_bad": float(z_after_style[is_bad == 1].mean()) if is_bad.sum() >= 1 else np.nan,
                "turn20_good": float(turn20[is_good == 1].mean()) if is_good.sum() >= 1 else np.nan,
                "vol60_good": float(vol60[is_good == 1].mean()) if is_good.sum() >= 1 else np.nan,
                "size_good": float(size[is_good == 1].mean()) if is_good.sum() >= 1 else np.nan,
                "beta_good": float(betas[is_good == 1].mean()) if is_good.sum() >= 1 else np.nan,
                "beta_non_ev": float(betas[is_any == 0].mean()),
            })

        # Bottom-50% tail analysis: do positive-forecast stocks in the bottom 50% outperform other bottom-50% stocks?
        if panel.label_valid[k, slots].sum() > 100 and str(panel.label_end_dates[k]) <= DEV_END:
            y = panel.y_raw[k, slots].astype(np.float64)
            ok_y = np.isfinite(y)
            cut50 = float(np.percentile(z, 50.0))
            in_tail = (z <= cut50) & ok_y
            t_good = in_tail & (is_good == 1)
            t_sus = in_tail & (is_sus_good == 1)
            t_bad = in_tail & (is_bad == 1)
            t_other = in_tail & (is_any == 0)
            if t_good.sum() >= 1 and t_other.sum() >= 20:
                tail_rows.append({
                    "date": d_sig, "n_tail_good": int(t_good.sum()), "n_tail_sus": int(t_sus.sum()),
                    "ret_tail_good": float(y[t_good].mean()),
                    "ret_tail_sus": float(y[t_sus].mean()) if t_sus.sum() >= 1 else np.nan,
                    "ret_tail_bad": float(y[t_bad].mean()) if t_bad.sum() >= 1 else np.nan,
                    "ret_tail_other": float(y[t_other].mean()),
                    "diff_good_vs_other": float(y[t_good].mean() - y[t_other].mean()),
                    "diff_sus_vs_other": float(y[t_sus].mean() - y[t_other].mean()) if t_sus.sum() >= 1 else np.nan,
                })

    pen_df = pd.DataFrame(pen_rows)
    tail_df = pd.DataFrame(tail_rows)
    pen_df.to_csv(out_ev / "f3_h5_score_penalty_decomposition_dev.csv", index=False)
    tail_df.to_csv(out_ev / "f3_h5_tail50_performance_dev.csv", index=False)

    pen_summary = {
        "raw_v2_z_good_mean": float(pen_df["raw_z_good"].mean()),
        "raw_v2_z_good_nw_t": newey_west_t(pen_df["raw_z_good"].dropna().to_numpy(), lag=2)["t"],
        "after_style_ind_z_good_mean": float(pen_df["after_style_z_good"].mean()),
        "after_style_ind_z_good_nw_t": newey_west_t(pen_df["after_style_z_good"].dropna().to_numpy(), lag=2)["t"],
        "style_explained_share_good_pct": round(100.0 * (1.0 - pen_df["after_style_z_good"].mean() / min(pen_df["raw_z_good"].mean(), -1e-6)), 1),
        "raw_v2_z_bad_mean": float(pen_df["raw_z_bad"].mean()),
        "after_style_ind_z_bad_mean": float(pen_df["after_style_z_bad"].mean()),
        "style_explained_share_bad_pct": round(100.0 * (1.0 - pen_df["after_style_z_bad"].mean() / min(pen_df["raw_z_bad"].mean(), -1e-6)), 1),
        "good_event_avg_turn20_z": float(pen_df["turn20_good"].mean()),
        "good_event_avg_vol60_z": float(pen_df["vol60_good"].mean()),
        "good_event_avg_size_z": float(pen_df["size_good"].mean()),
        "good_event_avg_beta": float(pen_df["beta_good"].mean()),
        "non_event_avg_beta": float(pen_df["beta_non_ev"].mean()),
        "tail50_good_minus_other_biweekly": float(tail_df["diff_good_vs_other"].mean()) if len(tail_df) else np.nan,
        "tail50_good_minus_other_nw_t": newey_west_t(tail_df["diff_good_vs_other"].dropna().to_numpy(), lag=2)["t"] if len(tail_df) > 6 else np.nan,
        "tail50_sus_minus_other_biweekly": float(tail_df["diff_sus_vs_other"].mean()) if len(tail_df) else np.nan,
        "tail50_sus_minus_other_nw_t": newey_west_t(tail_df["diff_sus_vs_other"].dropna().to_numpy(), lag=2)["t"] if tail_df["diff_sus_vs_other"].notna().sum() > 6 else np.nan,
    }

    # 2. Controlled Portfolio Counterfactuals (H5-B0 .. H5-B5) STRICTLY on DEV (2013-2021)
    # Exempted stocks receive a neutral benchmark multiplier (1.0 * wb, i.e. NOT dropped to 0!)
    def _make_exemption_hook(mode: str, seed: int = 42):
        rng_h = np.random.default_rng(seed)

        def _hook(k, signal_date, p, slots, stock_ids, z, wb, mult, keep_mask, prev_w, state):
            ev_k = event_map_by_k.get(int(k), {})
            new_keep = keep_mask.copy()
            new_mult = mult.copy()
            dropped_idx = np.where(~keep_mask)[0]
            if len(dropped_idx) == 0 or not ev_k:
                return new_mult, new_keep

            if mode == "any_notice":
                exempt = [i for i in dropped_idx if int(stock_ids[i]) in ev_k]
            elif mode == "good_forecast":
                exempt = [i for i in dropped_idx if ev_k.get(int(stock_ids[i]), {}).get("good", 0.0) == 1.0]
            elif mode == "sustainable_good":
                exempt = [i for i in dropped_idx if ev_k.get(int(stock_ids[i]), {}).get("sus_good", 0.0) == 1.0]
            elif mode == "random_style_matched":
                # Match EXACT count and closest style vector (size, vol, turn, z) of dropped good_forecast stocks!
                good_dropped = [i for i in dropped_idx if ev_k.get(int(stock_ids[i]), {}).get("good", 0.0) == 1.0]
                non_ev_dropped = [i for i in dropped_idx if int(stock_ids[i]) not in ev_k]
                if not good_dropped or not non_ev_dropped:
                    exempt = []
                else:
                    feats = np.column_stack([
                        np.nan_to_num(p.X_stat[k, slots, 4]),  # size
                        np.nan_to_num(p.X_stat[k, slots, 6]),  # vol60
                        np.nan_to_num(np.nanmean(p.X_seq[k, slots, :, 4], axis=1)),  # turn20
                        z,
                    ])
                    avail = list(non_ev_dropped)
                    exempt = []
                    for gi in good_dropped:
                        if not avail:
                            break
                        dists = np.linalg.norm(feats[avail] - feats[gi], axis=1)
                        # Pick randomly among top-3 nearest style neighbors for clean randomization
                        top_m = np.argsort(dists)[: min(3, len(avail))]
                        pick_pos = int(rng_h.choice(top_m))
                        chosen = avail.pop(pick_pos)
                        exempt.append(chosen)
            else:
                exempt = []

            for i in exempt:
                new_keep[i] = True
                new_mult[i] = 1.0  # Neutral benchmark weight (exempted from zeroing, not overweighted!)
            return new_mult, new_keep

        return _hook

    # Run B0 first
    bt_b0 = run_v2_backtest("H5_B0", panel, make_t07_portfolio_weight_fn(scores, dev_cfg, tail_drop_pct=0.50), dev_cfg)
    d_dev = np.asarray(bt_b0.dates).astype(str)

    # First run H5-B4 to measure exact average holdings so H5-B1 uniform lower drop matches holdings count!
    bt_b4 = run_v2_backtest(
        "H5_B4", panel,
        make_t07_portfolio_weight_fn(scores, dev_cfg, tail_drop_pct=0.50, custom_hook=_make_exemption_hook("good_forecast")),
        dev_cfg,
    )
    avg_hold_b0 = bt_b0.diagnostics["Avg_Holdings"]
    avg_hold_b4 = bt_b4.diagnostics["Avg_Holdings"]
    extra_frac = max(0.01, (avg_hold_b4 - avg_hold_b0) / 500.0)
    matched_drop_pct = max(0.35, 0.50 - extra_frac)

    h5_specs = [
        ("H5_B0_OrigDrop50", make_t07_portfolio_weight_fn(scores, dev_cfg, tail_drop_pct=0.50)),
        ("H5_B1_UniformLowerDrop", make_t07_portfolio_weight_fn(scores, dev_cfg, tail_drop_pct=matched_drop_pct)),
        ("H5_B2_MatchedRandom_s42", make_t07_portfolio_weight_fn(scores, dev_cfg, tail_drop_pct=0.50, custom_hook=_make_exemption_hook("random_style_matched", 42))),
        ("H5_B2_MatchedRandom_s102", make_t07_portfolio_weight_fn(scores, dev_cfg, tail_drop_pct=0.50, custom_hook=_make_exemption_hook("random_style_matched", 102))),
        ("H5_B2_MatchedRandom_s202", make_t07_portfolio_weight_fn(scores, dev_cfg, tail_drop_pct=0.50, custom_hook=_make_exemption_hook("random_style_matched", 202))),
        ("H5_B3_AnyNoticeExempt", make_t07_portfolio_weight_fn(scores, dev_cfg, tail_drop_pct=0.50, custom_hook=_make_exemption_hook("any_notice"))),
        ("H5_B4_GoodForecastExempt", make_t07_portfolio_weight_fn(scores, dev_cfg, tail_drop_pct=0.50, custom_hook=_make_exemption_hook("good_forecast"))),
        ("H5_B5_SustainableGoodExempt", make_t07_portfolio_weight_fn(scores, dev_cfg, tail_drop_pct=0.50, custom_hook=_make_exemption_hook("sustainable_good"))),
    ]

    h5_bts: Dict[str, Any] = {}
    h5_rows = []
    for name, fn in h5_specs:
        bt = bt_b0 if name == "H5_B0_OrigDrop50" else (bt_b4 if name == "H5_B4_GoodForecastExempt" else run_v2_backtest(name, panel, fn, dev_cfg))
        h5_bts[name] = bt
        m = full_portfolio_metrics(d_dev, bt.nav, bt.bench_nav, DEV_START, DEV_END, bt.rebal_dates, bt.rebal_turnovers)
        p_vs_b0 = paired_strategy_comparison(d_dev, bt.nav, bt_b0.nav, bt_b0.bench_nav, DEV_START, DEV_END, n_boot=800)
        # Compute Active Share & Max Ind Dev
        acts, inds = [], []
        for k, wp_d in zip(rebal_dev, bt.rebal_weights):
            vm = panel.valid_mask[int(k)]
            slots = np.where(vm)[0]
            sids = panel.member_idx[int(k), slots]
            wb = compute_base_weights(panel, int(k), vm, method="raw_float_mv_cap2", float_mv_cap=0.02)[slots]
            wp = np.array([wp_d.get(int(s), 0.0) for s in sids])
            wp = wp / max(wp.sum(), 1e-12)
            acts.append(float(0.5 * np.abs(wp - wb).sum()))
            ind_a = panel.industry_id[int(k), slots].astype(int)
            inds.append(max((abs(float(wp[ind_a == g].sum() - wb[ind_a == g].sum())) for g in np.unique(ind_a) if g >= 0), default=0.0))

        h5_rows.append({
            "Variant": name,
            "DEV_Net_Excess": m["Ann_Excess_Geo"], "DEV_IR": m["IR"], "DEV_Alpha": m["CAPM_Alpha_Ann"],
            "DEV_Beta": m["Beta"], "DEV_TE": m["TE"], "DEV_RelDD": m["Rel_MaxDD"],
            "DEV_Turnover": m["Ann_OneWay_Turnover"], "Avg_Holdings": bt.diagnostics["Avg_Holdings"],
            "Active_Share": float(np.mean(acts)), "Avg_Max_Ind_Dev": float(np.mean(inds)),
            "Pair_NetDiff_vs_B0": p_vs_b0["arith_diff_ann"], "Pair_NW_t_vs_B0": p_vs_b0["arith_diff_nw_t"],
            "Pair_IR_Diff_vs_B0": p_vs_b0["ir_diff"], "Pair_NW_p_vs_B0": p_vs_b0["arith_diff_nw_p"],
        })

    # Crucial controlled comparisons: B4 vs B1 (uniform lower drop), B4 vs B2 (style-matched random), B4 vs B3 (any notice), B5 vs B4
    ctrl_pairs = {
        "B4_Good_minus_B1_UniformLowerDrop": paired_strategy_comparison(d_dev, h5_bts["H5_B4_GoodForecastExempt"].nav, h5_bts["H5_B1_UniformLowerDrop"].nav, bt_b0.bench_nav, DEV_START, DEV_END, n_boot=800),
        "B4_Good_minus_B2_MatchedRandom_s42": paired_strategy_comparison(d_dev, h5_bts["H5_B4_GoodForecastExempt"].nav, h5_bts["H5_B2_MatchedRandom_s42"].nav, bt_b0.bench_nav, DEV_START, DEV_END, n_boot=800),
        "B4_Good_minus_B3_AnyNotice": paired_strategy_comparison(d_dev, h5_bts["H5_B4_GoodForecastExempt"].nav, h5_bts["H5_B3_AnyNoticeExempt"].nav, bt_b0.bench_nav, DEV_START, DEV_END, n_boot=800),
        "B5_SusGood_minus_B4_Good": paired_strategy_comparison(d_dev, h5_bts["H5_B5_SustainableGoodExempt"].nav, h5_bts["H5_B4_GoodForecastExempt"].nav, bt_b0.bench_nav, DEV_START, DEV_END, n_boot=800),
    }

    df_h5 = pd.DataFrame(h5_rows)
    df_h5.to_csv(out_ev / "f3_h5_controlled_exemption_dev.csv", index=False)
    res_h5 = {
        "matched_uniform_drop_pct": matched_drop_pct,
        "score_penalty_decomposition": pen_summary,
        "controlled_paired_comparisons": ctrl_pairs,
    }
    (out_ev / "f3_h5_summary_dev.json").write_text(json.dumps(res_h5, ensure_ascii=False, indent=2), encoding="utf-8")

    # Log to experiment ledger
    append_experiment_ledger(t07_out_dir() / "experiment_ledger.csv", [
        {
            "research_id": "T07-R3-EVENTS-TEXT-DEV",
            "experiment_id": r["Variant"],
            "family": "F3_H5_Exemption",
            "status": "COMPLETED",
            "sample_split": "DEV_2013_2021_PURGED",
            "primary_metric_name": "DEV_IR",
            "primary_metric_value": round(r["DEV_IR"], 4),
            "delta_vs_baseline": round(r["Pair_IR_Diff_vs_B0"], 4),
            "stat_test_value": round(r["Pair_NW_t_vs_B0"], 3),
            "p_value": round(r["Pair_NW_p_vs_B0"], 4),
            "turnover_ann": round(r["DEV_Turnover"], 3),
            "beta": round(r["DEV_Beta"], 4),
            "notes": f"Holdings={r['Avg_Holdings']:.1f}; ActSh={r['Active_Share']:.3f}",
        }
        for r in h5_rows
    ])
    print("  H5 Controlled Exemption Results (DEV 2013-2021):")
    print(df_h5[["Variant", "DEV_Net_Excess", "DEV_IR", "DEV_Beta", "DEV_Turnover", "Avg_Holdings", "Pair_IR_Diff_vs_B0", "Pair_NW_t_vs_B0"]].round(4).to_string(index=False))
    return res_h5


def main() -> None:
    t0 = time.time()
    out_audit = t07_out_dir("audit_fixes")
    out_ev = t07_out_dir("event_study")
    norm_dir = t07_data_dir("normalized")

    em_004 = pd.read_parquet(norm_dir / "eastmoney_forecasts_004_2010_2025.parquet")
    em_005_p = norm_dir / "eastmoney_forecasts_005_2010_2025.parquet"
    em_005 = pd.read_parquet(em_005_p) if em_005_p.exists() else None

    panel = load_v2_panel(panel_13y_path())
    scores = np.load(scores_a1_13y_path())["oos_scores"]
    cfg = V2ResearchConfig(
        version_tag="T07-F",
        cache_path=panel_13y_path(),
        output_dir=out_ev,
        test_years=tuple(range(2013, 2022)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )

    # 1. Build repaired DEV event table (primary: close_only conservative, strict label_end <= 2021-12-31)
    print("[1/5] Building A1+A5 remediated DEV (2013-2021) CSI 500 forecast event tables...", flush=True)
    ev_close = build_clean_dev_events(panel, scores, em_004, em_005, pipeline_mode="close_only", date_only_rule="after_close", lag_days=0, enforce_label_end_dev=True)
    ev_preopen_wknd = build_clean_dev_events(panel, scores, em_004, em_005, pipeline_mode="pre_open_aware", date_only_rule="after_close", lag_days=0, enforce_label_end_dev=True)
    ev_date_preopen = build_clean_dev_events(panel, scores, em_004, em_005, pipeline_mode="pre_open_aware", date_only_rule="pre_open", lag_days=0, enforce_label_end_dev=True)
    ev_lag1 = build_clean_dev_events(panel, scores, em_004, em_005, pipeline_mode="close_only", date_only_rule="after_close", lag_days=1, enforce_label_end_dev=True)
    ev_close.to_csv(out_ev / "e0_remediated_events_dev_2013_2021.csv", index=False)

    print(f"  Remediated DEV CSI 500 events (strict dedup + A1 recovered): {len(ev_close)} (T06 was 7,017 raw / 6,659 dedup)")
    print(f"  Non-trading-day disclosures: {int(ev_close['is_non_trading_day'].sum())} ({ev_close['is_non_trading_day'].mean()*100:.1f}%)")
    print(f"  Can buy at t0 open: {int(ev_close['can_buy_at_t0'].sum())} ({ev_close['can_buy_at_t0'].mean()*100:.1f}%)")
    print(f"  Events purged by strict label_end <= 2021-12-31 at 60d: {int((~ev_close['within_dev_60']).sum())}")

    # 2. A2 + F1 Full Multi-Estimand Event Study across groups, benchmarks & timing variants
    print("\n[2/5] A2 & F1: Computing matched multi-estimand event study + buildable calendar-time portfolios...", flush=True)
    groups_spec = [
        ("good", lambda d: d["good"] == 1),
        ("bad", lambda d: d["bad"] == 1),
        ("amp004_top30", lambda d: d["amp_004"] >= d["amp_004"].quantile(0.70)),
        ("amp004_bot30", lambda d: d["amp_004"] <= d["amp_004"].quantile(0.30)),
        ("amp005_top30", lambda d: d["amp_005"].notna() & (d["amp_005"] >= d["amp_005"].quantile(0.70))),
        ("amp005_minus_004_top30", lambda d: d["amp_005_minus_004"].notna() & (d["amp_005_minus_004"] >= d["amp_005_minus_004"].quantile(0.70))),
        ("amp_ind_rel_top30", lambda d: d["amp_ind_rel"].notna() & (d["amp_ind_rel"] >= d["amp_ind_rel"].quantile(0.70))),
        ("amp_chg_hist_top30", lambda d: d["amp_chg_vs_hist"].notna() & (d["amp_chg_vs_hist"] >= d["amp_chg_vs_hist"].quantile(0.70))),
        ("good_can_buy_open", lambda d: (d["good"] == 1) & (d["can_buy_at_t0"])),
    ]

    es_rows = []
    for gname, gfn in groups_spec:
        sub = ev_close[gfn(ev_close)]
        # Pre10 & React
        for wcol, h_eff in [("pre10", 10), ("react", 1)]:
            st = summarize_event_window_all_estimands(sub, wcol, h_eff, ALL_DEV_MONTHS)
            es_rows.append({"Timing": "close_only_base", "Group": gname, "Benchmark": "ew_csi500", "Window": wcol, **st})
        for h in HORIZONS:
            for btag, bcol in [("raw", f"raw_{h}"), ("ew_csi500", f"car_{h}"), ("proxy_csi500", f"car_proxy_{h}"),
                               ("ind_adj", f"car_ind_{h}"), ("style_adj", f"car_style_{h}")]:
                if btag != "ew_csi500" and gname not in ("good", "bad", "amp004_top30", "amp005_top30"):
                    continue
                st = summarize_event_window_all_estimands(sub, bcol, h, ALL_DEV_MONTHS)
                es_rows.append({"Timing": "close_only_base", "Group": gname, "Benchmark": btag, "Window": f"car_{h}d", **st})

    # Timing sensitivity (A5): compare close_only vs pre_open_aware (fixes weekend +1d!) vs date_only_pre_open vs lag1
    timing_rows = []
    for tname, df_t in [
        ("close_only_conservative", ev_close),
        ("weekend_preopen_aware", ev_preopen_wknd),
        ("date_only_preopen_optimistic", ev_date_preopen),
        ("lag1_td_P3_sensitivity", ev_lag1),
    ]:
        for gname, mask in [("good", df_t["good"] == 1), ("bad", df_t["bad"] == 1), ("good_weekend_only", (df_t["good"] == 1) & df_t["is_non_trading_day"])]:
            sub = df_t[mask]
            for wcol, h_eff in [("react", 1), ("car_2", 2), ("car_5", 5), ("car_10", 10), ("car_20", 20), ("car_60", 60)]:
                st = summarize_event_window_all_estimands(sub, wcol, h_eff, ALL_DEV_MONTHS)
                timing_rows.append({"Timing_Rule": tname, "Group": gname, "Window": wcol, **st})

    # Buildable Calendar-Time Event Portfolios (A2 & F1)
    cal_port_rows = []
    for gname, mask in [("good", ev_close["good"] == 1), ("bad", ev_close["bad"] == 1),
                        ("amp004_top30", ev_close["amp_004"] >= ev_close["amp_004"].quantile(0.70)),
                        ("good_sustainable", (ev_close["good"] == 1) & (ev_close["driver_regime"] == "sustainable_operating")),
                        ("good_one_off", (ev_close["good"] == 1) & (ev_close["driver_regime"] == "one_off_nonrecurring"))]:
        sub = ev_close[mask]
        for h in (5, 10, 20, 60):
            cp = buildable_calendar_time_event_portfolio(
                sub, DEV_START, DEV_END, h,
                panel.cal_dates, panel.hfq_open, panel.hfq_close, panel.can_buy_open, panel.bench_h00905,
                one_way_cost=0.0015,
            )
            cal_port_rows.append({"Group": gname, "Horizon_td": h, **cp})

    es_df = pd.DataFrame(es_rows)
    es_df.to_csv(out_ev / "f1_e0_remediated_all_estimands_dev.csv", index=False)
    es_df.to_csv(out_audit / "a2_event_study_matched_estimands_dev.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(out_audit / "a5_timing_and_weekend_sensitivity_dev.csv", index=False)
    pd.DataFrame(cal_port_rows).to_csv(out_ev / "f1_e0_buildable_calendar_portfolios_dev.csv", index=False)

    print("\nA2 Matched Estimands Snapshot (good, ew_csi500, close_only_base):")
    snap = es_df[(es_df.Group == "good") & (es_df.Benchmark == "ew_csi500")][
        ["Window", "n_events", "event_weighted_mean", "event_t_twoway", "event_t_date_hac",
         "date_weighted_mean", "date_weighted_t_hac", "month_active_mean", "month_active_t_hac", "month_full_zero_t_hac"]
    ]
    print(snap.round(4).to_string(index=False))

    # 3. A3 Repaired Fama-MacBeth
    fm_res = run_a3_fama_macbeth_remediation(panel, scores, ev_close, out_audit, out_ev)
    print("\nA3 Fama-MacBeth (min_group=1 vs min_group=3):")
    for k_m in ("min_group_1", "min_group_3"):
        print(f"  {k_m}: good={fm_res[k_m]['coef_good']['mean']:.5f} (t={fm_res[k_m]['coef_good']['nw_t']:.2f}, n={fm_res[k_m]['coef_good']['valid_periods']}), "
              f"bad={fm_res[k_m]['coef_bad']['mean']:.5f} (t={fm_res[k_m]['coef_bad']['nw_t']:.2f}, n={fm_res[k_m]['coef_bad']['valid_periods']})")

    # 4. F2 H1 Earnings Growth Quality
    run_f2_h1_earnings_quality(ev_close, out_ev)

    # 5. F3 H5 Controlled Exemption
    run_f3_h5_controlled_exemption(panel, scores, ev_close, cfg, out_ev)

    print(f"\nT07 A2/A3/A5 + F1/F2/F3 finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
