"""TS-T08-B2/B3/B4 & TS-T08-C: Real PIT Financial Operators, Independent F0-F4 Labels,
Coverage/Exit-Bias Audit, Strong Numerical Baselines (N0-N6 across 5 model families) &
Traditional NLP Baselines (T0-T5) strictly on DEV (2013-2021).

ZERO 2022+ data or returns are touched for training, fitting, calibration, or evaluation!
Every single fold enforces `label_available_at <= train_cutoff` and `label_available_at <= '2021-12-31'`.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.evaluation.metrics import newey_west_t, rank_ic
from tscs_alpha.v3.event_extraction.schema import extract_numbers_only_text, strip_numbers_from_text
from tscs_alpha.v3.fundamentals.operators import (
    build_event_pit_fundamental_dataset,
    compute_pit_financial_operators,
    merge_eastmoney_pit_statements,
)
from tscs_alpha.v3.paths import (
    panel_13y_path,
    scores_a1_13y_path,
    t07_data_dir,
    t07_out_dir,
    t08_fundamentals_dir,
    t08_out_dir,
)
from tscs_alpha.v3.semantic_models.models import (
    CausalTFIDFRidge,
    ElasticNetModel,
    LightweightMLPModel,
    LinearRidgeModel,
    RegularizedGBDTModel,
)
from tscs_alpha.v3.text_features.earnings_quality import classify_change_reason_lexicon

DEV_START = "2013-01-01"
DEV_END = "2021-12-31"
TEST_YEARS = [2016, 2017, 2018, 2019, 2020, 2021]


def _quarterly_ic_stats(df_pred: pd.DataFrame, y_col: str, p_col: str, min_q_n: int = 15) -> Dict[str, Any]:
    m = df_pred[y_col].notna() & df_pred[p_col].notna()
    sub = df_pred.loc[m]
    if len(sub) < 30:
        return {"n": int(len(sub)), "n_q": 0, "pooled_ic": np.nan, "q_mean_ic": np.nan, "q_nw_t": np.nan, "q_nw_p": np.nan, "q_pos_rate": np.nan, "rmse": np.nan, "r2": np.nan}
    y = sub[y_col].to_numpy(dtype=np.float64)
    p = sub[p_col].to_numpy(dtype=np.float64)
    pooled = float(rank_ic(p, y))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - np.sum((y - p) ** 2) / max(sst, 1e-12))

    q_ics = []
    for qk, g in sub.groupby("quarter_key", sort=True):
        if len(g) >= min_q_n and g[y_col].nunique() >= 3 and g[p_col].nunique() >= 3:
            ic = float(rank_ic(g[p_col].to_numpy(), g[y_col].to_numpy()))
            if np.isfinite(ic):
                q_ics.append((qk, ic))
    arr = np.array([v for _, v in q_ics], dtype=np.float64)
    nw = newey_west_t(arr, lag=2) if len(arr) >= 6 else {"mean": float(np.mean(arr)) if len(arr) else np.nan, "se": np.nan, "t": np.nan, "p": np.nan}
    return {
        "n": int(len(sub)),
        "n_q": int(len(arr)),
        "pooled_ic": round(pooled, 5),
        "q_mean_ic": round(float(nw["mean"]), 5),
        "q_nw_se": round(float(nw["se"]), 5) if np.isfinite(nw["se"]) else np.nan,
        "q_nw_t": round(float(nw["t"]), 3) if np.isfinite(nw["t"]) else np.nan,
        "q_nw_p": round(float(nw["p"]), 5) if np.isfinite(nw["p"]) else np.nan,
        "q_pos_rate": round(float(np.mean(arr > 0)), 4) if len(arr) else np.nan,
        "rmse": round(rmse, 5),
        "r2": round(r2, 5),
    }


def _binary_cls_metrics(y_true: np.ndarray, p_score: np.ndarray) -> Dict[str, float]:
    m = np.isfinite(y_true) & np.isfinite(p_score)
    y = y_true[m].astype(np.float64)
    s = p_score[m].astype(np.float64)
    n = len(y)
    pos = float(y.sum())
    if n < 30 or pos < 10 or pos == n:
        return {"roc_auc": np.nan, "pr_auc": np.nan, "brier": np.nan, "brier_skill": np.nan}
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord)
    fp = np.cumsum(1.0 - y_ord)
    rec = tp / pos
    prec = tp / np.maximum(tp + fp, 1.0)
    fpr = fp / (n - pos)
    pr_auc = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
    roc_auc = float(np.trapezoid(np.concatenate([[0.0], rec]), np.concatenate([[0.0], fpr])))
    p_clip = np.clip(s, 0.001, 0.999)
    brier = float(np.mean((p_clip - y) ** 2))
    base = pos / n
    brier_ref = float(base * (1.0 - base))
    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier": round(brier, 5),
        "brier_skill": round(1.0 - brier / max(brier_ref, 1e-12), 4),
    }


def _enrich_events_with_causal_panel_and_text_features(ev: pd.DataFrame, panel, scores: np.ndarray) -> pd.DataFrame:
    """Add strictly causal V2 scores, market/style features, disclosure timing & T0/T1 text features."""
    df = ev.copy()
    cal = np.asarray(panel.cal_dates).astype(str)
    cal_to_idx = {d: i for i, d in enumerate(cal)}
    sig_cal = np.asarray(panel.signal_cal_idx, dtype=int)
    codes = np.asarray(panel.stock_codes).astype(str)
    code_to_sid = {c.split(".")[1]: i for i, c in enumerate(codes)}

    # Pre-index latest causal panel cross-section per step k
    step_info: Dict[int, Dict[int, Tuple[float, float, float, float, float, int]]] = {}
    for k in range(len(sig_cal)):
        vm = panel.valid_mask[k] & np.isfinite(scores[k])
        slots = np.where(vm)[0]
        if len(slots) < 50:
            continue
        sids = panel.member_idx[k, slots]
        sc = scores[k, slots].astype(np.float64)
        z = (sc - sc.mean()) / (sc.std() + 1e-12)
        rk = pd.Series(sc).rank(pct=True).to_numpy(dtype=np.float64)
        fmv = np.log1p(np.maximum(panel.raw_float_mv[k, slots].astype(np.float64), 0.0))
        # X_stat columns: let's safely pull vol/beta/turn proxies from X_stat if present (cols 0..7)
        xst = panel.X_stat[k, slots] if hasattr(panel, "X_stat") else np.zeros((len(slots), 8))
        ind = panel.industry_id[k, slots].astype(int)
        # Estimate trailing 60d stock vol & beta strictly before signal_cal_idx[k] if needed; use X_stat cols 4,5 safely
        c4 = xst[:, 4].astype(np.float64) if xst.shape[1] > 4 else np.zeros(len(slots))
        c5 = xst[:, 5].astype(np.float64) if xst.shape[1] > 5 else np.zeros(len(slots))
        step_info[k] = {
            int(sids[j]): (float(z[j]), float(rk[j]), float(fmv[j]), float(c4[j]), float(c5[j]), int(ind[j]))
            for j in range(len(slots))
        }

    # Check whether stock exited CSI 500 within 24w (for B4 constituent-exit recovery audit!)
    v2_z_l, v2_rk_l, log_mv_l, x4_l, x5_l, ind_l, exited_24w_l = [], [], [], [], [], [], []
    for row in df.itertuples(index=False):
        c6 = str(row.stock_code).zfill(6)
        sid = code_to_sid.get(c6)
        t0_d = str(getattr(row, "t0_date", getattr(row, "first_tradable_at", row.pub_date)))[:10]
        t0 = cal_to_idx.get(t0_d)
        if sid is None or t0 is None:
            v2_z_l.append(np.nan); v2_rk_l.append(np.nan); log_mv_l.append(np.nan)
            x4_l.append(np.nan); x5_l.append(np.nan); ind_l.append(-1); exited_24w_l.append(False)
            continue
        k_pos = int(np.searchsorted(sig_cal, t0, side="left")) - 1
        info = step_info.get(k_pos, {}).get(sid)
        if info is None and k_pos >= 1:
            info = step_info.get(k_pos - 1, {}).get(sid)
        if info is None:
            v2_z_l.append(np.nan); v2_rk_l.append(np.nan); log_mv_l.append(np.nan)
            x4_l.append(np.nan); x5_l.append(np.nan); ind_l.append(-1)
        else:
            v2_z_l.append(info[0]); v2_rk_l.append(info[1]); log_mv_l.append(info[2])
            x4_l.append(info[3]); x5_l.append(info[4]); ind_l.append(info[5])

        k24 = k_pos + 24
        if 0 <= k24 < len(sig_cal) and k24 in step_info:
            exited_24w_l.append(sid not in step_info[k24])
        else:
            exited_24w_l.append(False)

    df["v2_z_pit"] = v2_z_l
    df["v2_rank_pit"] = v2_rk_l
    df["log_float_mv_pit"] = log_mv_l
    df["style_x4_pit"] = x4_l
    df["style_x5_pit"] = x5_l
    df["industry_id_pit"] = ind_l
    df["exited_csi500_within_24w"] = exited_24w_l

    # Additional structured forecast features (strictly known at publication date!)
    dt_pub = pd.to_datetime(df["pub_date"], errors="coerce")
    dt_rp = pd.to_datetime(df["report_period"], errors="coerce")
    df["days_from_period_end"] = (dt_pub - dt_rp).dt.days.astype(float)
    df["pub_year"] = dt_pub.dt.year.astype(int)
    df["quarter_key"] = dt_pub.dt.year.astype(str) + "Q" + ((dt_pub.dt.month - 1) // 3 + 1).astype(str)

    # Report quarter one-hots
    rp_mm = df["report_period"].astype(str).str[5:10]
    df["rp_is_q1"] = (rp_mm == "03-31").astype(float)
    df["rp_is_h1"] = (rp_mm == "06-30").astype(float)
    df["rp_is_q3"] = (rp_mm == "09-30").astype(float)
    df["rp_is_fy"] = (rp_mm == "12-31").astype(float)

    # Forecast type one-hots
    ft = df["predict_type"].fillna("").astype(str)
    for t_name in ("预增", "略增", "扭亏", "续盈", "减亏", "预减", "略减", "首亏", "增亏", "续亏"):
        df[f"ft_{t_name}"] = (ft == t_name).astype(float)

    # Forecast range width if available in raw Eastmoney table
    if "forecast_range_width" not in df.columns:
        df["forecast_range_width"] = np.nan

    # Causal prior forecast frequency for same stock in trailing 365 days
    df = df.sort_values(["pub_date", "document_id"]).reset_index(drop=True)
    prior_cnt = []
    hist_dates: Dict[str, List[pd.Timestamp]] = {}
    for row in df.itertuples(index=False):
        c6 = str(row.stock_code)
        dt = pd.Timestamp(row.pub_date)
        prev = [d for d in hist_dates.get(c6, []) if (dt - d).days <= 365 and d < dt]
        prior_cnt.append(float(len(prev)))
        hist_dates.setdefault(c6, []).append(dt)
    df["prior_forecast_cnt_1y"] = prior_cnt

    # T0 text stats (length, digit density, percentage count, missing flag) + T1 finance lexicon features
    texts = df["reason_text"].fillna("").astype(str).tolist()
    df["t0_char_len"] = [float(len(t)) for t in texts]
    df["t0_log_len"] = np.log1p(df["t0_char_len"].to_numpy())
    df["t0_is_missing"] = [1.0 if len(t.strip()) < 10 else 0.0 for t in texts]
    df["t0_digit_density"] = [len(re.findall(r"\d", t)) / max(len(t), 1) for t in texts]
    df["t0_pct_cnt"] = [float(len(re.findall(r"\d+(?:\.\d+)?%", t))) for t in texts]

    lex_rows = [classify_change_reason_lexicon(t) for t in texts]
    lex_df = pd.DataFrame(lex_rows)
    df["t1_quality_score"] = lex_df["quality_lexicon_score"].to_numpy(dtype=np.float64)
    df["t1_sustainable_cnt"] = lex_df["n_sustainable_hits"].to_numpy(dtype=np.float64)
    df["t1_cyclical_cnt"] = lex_df["n_cyclical_hits"].to_numpy(dtype=np.float64)
    df["t1_oneoff_cnt"] = lex_df["n_one_off_hits"].to_numpy(dtype=np.float64)
    df["t1_neg_op_cnt"] = lex_df["has_neg_operating"].astype(float).to_numpy(dtype=np.float64)
    df["t1_is_sustainable"] = (lex_df["driver_regime"] == "sustainable_operating").astype(float).to_numpy()
    df["t1_is_oneoff"] = (lex_df["driver_regime"] == "one_off_nonrecurring").astype(float).to_numpy()

    return df


def _run_wf_numeric(
    df: pd.DataFrame,
    feat_cols: List[str],
    target_col: str,
    avail_col: str,
    model_factory: Callable[[], Any],
    is_binary: bool = False,
) -> pd.Series:
    """Strictly causal expanding-window walk-forward over 2016-2021 with `label_available_at <= train_cutoff`."""
    preds = pd.Series(np.nan, index=df.index, dtype=np.float64)
    avail_s = df[avail_col].fillna("9999-12-31").astype(str)
    y_all = df[target_col].to_numpy(dtype=np.float64)
    X_all = df[feat_cols].to_numpy(dtype=np.float64)

    for yr in TEST_YEARS:
        cut = f"{yr - 1}-12-31"
        # CRITICAL A1 GUARANTEE: label_available_at <= train_cutoff AND <= DEV_END!
        tr_m = (avail_s <= cut) & np.isfinite(y_all)
        te_m = (df["pub_year"] == yr) & (avail_s <= DEV_END) & np.isfinite(y_all)
        if int(tr_m.sum()) < 150 or int(te_m.sum()) < 20:
            continue
        m = model_factory()
        m.fit(X_all[tr_m], y_all[tr_m])
        preds.loc[te_m] = m.predict(X_all[te_m])
    return preds


def _run_wf_text(
    df: pd.DataFrame,
    texts: List[str],
    target_col: str,
    avail_col: str,
    mode: str = "char",
    alpha: float = 15.0,
) -> pd.Series:
    preds = pd.Series(np.nan, index=df.index, dtype=np.float64)
    avail_s = df[avail_col].fillna("9999-12-31").astype(str)
    y_all = df[target_col].to_numpy(dtype=np.float64)
    t_arr = np.array(texts, dtype=object)

    for yr in TEST_YEARS:
        cut = f"{yr - 1}-12-31"
        tr_m = (avail_s <= cut) & np.isfinite(y_all)
        te_m = (df["pub_year"] == yr) & (avail_s <= DEV_END) & np.isfinite(y_all)
        if int(tr_m.sum()) < 150 or int(te_m.sum()) < 20:
            continue
        m = CausalTFIDFRidge(mode=mode, max_features=4000, min_df=4, alpha=alpha)
        m.fit(t_arr[tr_m].tolist(), y_all[tr_m])
        preds.loc[te_m] = m.predict(t_arr[te_m].tolist())
    return preds


def main() -> None:
    t0 = time.time()
    norm_dir = t08_fundamentals_dir("normalized")
    res_dir = t08_fundamentals_dir("research")
    out_fund = t08_out_dir("fundamentals")
    out_base = t08_out_dir("baselines")

    print("[1/5] Merging 5 Eastmoney PIT tables & computing deterministic single-quarter operators...", flush=True)
    unified, cov_audit = merge_eastmoney_pit_statements(norm_dir)
    fin_ops = compute_pit_financial_operators(unified)
    fin_ops.to_parquet(res_dir / "pit_quarterly_operators_2009_2026.parquet", index=False)
    print(f"  Unified PIT financial panel: {len(fin_ops):,} stock-quarters across {fin_ops['stock_code'].nunique()} stocks "
          f"(valid first_available_date={cov_audit['unified_master']['valid_first_available_date_pct']}%, "
          f"restated={cov_audit['unified_master']['restated_rows_pct']}%)", flush=True)

    print("[2/5] Building DEV (2013-2021) forecast event dataset with strictly independent F0-F4 PIT labels...", flush=True)
    ev_path = t07_out_dir("event_study") / "e0_remediated_events_dev_2013_2021.csv"
    ev_dev = pd.read_csv(ev_path, dtype={"code": str})
    ev_dev["stock_code"] = ev_dev["code"].astype(str).str.zfill(6)

    # Pull forecast range width from Eastmoney 004 normalized table if available
    em004_p = t07_data_dir("normalized") / "eastmoney_forecasts_004_2010_2025.parquet"
    if em004_p.exists():
        em004 = pd.read_parquet(em004_p)
        if "PREDICT_AMT_UPPER" in em004.columns and "PREDICT_AMT_LOWER" in em004.columns:
            em004["forecast_range_width"] = np.abs(
                pd.to_numeric(em004["PREDICT_AMT_UPPER"], errors="coerce") - pd.to_numeric(em004["PREDICT_AMT_LOWER"], errors="coerce")
            ) / np.maximum(np.abs(pd.to_numeric(em004["PREDICT_AMT_LOWER"], errors="coerce")), 1e6)
            w_map = em004.drop_duplicates("document_id").set_index("document_id")["forecast_range_width"].to_dict()
            ev_dev["forecast_range_width"] = ev_dev["document_id"].map(w_map)

    ev_pit = build_event_pit_fundamental_dataset(ev_dev, fin_ops)
    panel = load_v2_panel(panel_13y_path())
    scores = np.load(scores_a1_13y_path())["oos_scores"]
    master_dev = _enrich_events_with_causal_panel_and_text_features(ev_pit, panel, scores)
    master_dev.to_parquet(res_dir / "dev_events_with_pit_f0_f4_2013_2021.parquet", index=False)
    print(f"  Master DEV forecast+PIT dataset saved: {len(master_dev):,} events, {master_dev.shape[1]} columns", flush=True)

    # 3. TS-T08-B4 Coverage, Restatement & Constituent-Exit Bias Audit
    print("[3/5] Generating TS-T08-B4 coverage, missingness & constituent-exit recovery audit...", flush=True)
    tasks_meta = [
        ("F0_Forecast_to_Actual", "f0_actual_cum_np_yoy", "label_available_at_f0", False),
        ("F0_Realization_Error", "f0_realization_error", "label_available_at_f0", False),
        ("F1_NextQ_DeductNP", "f1_deduct_np_yoy_scaled", "label_available_at_f1", False),
        ("F1_NextQ_OpProfit", "f1_op_profit_yoy_scaled", "label_available_at_f1", False),
        ("F1_NextQ_GrossMarginChg", "f1_gm_yoy_chg", "label_available_at_f1", False),
        ("F2_Future2Q_DeductNP", "f2_deduct_np_yoy_scaled", "label_available_at_f2", False),
        ("F2_Future2Q_OpProfit", "f2_op_profit_yoy_scaled", "label_available_at_f2", False),
        ("F3_Persist_Cont", "f3_persist_cont", "label_available_at_f3", False),
        ("F3_Persist_Binary", "f3_persist_binary", "label_available_at_f3", True),
        ("F4_Downside_Risk", "f4_downside_risk_binary", "label_available_at_f4", True),
    ]

    cov_task_rows = []
    for tname, ycol, acol, is_bin in tasks_meta:
        avail_s = master_dev[acol].fillna("9999-12-31").astype(str)
        has_lbl = master_dev[ycol].notna()
        in_dev_purged = has_lbl & (avail_s <= DEV_END)
        in_test_16_21 = in_dev_purged & (master_dev["pub_year"] >= 2016)
        exited = master_dev["exited_csi500_within_24w"]
        ex_cov = float(has_lbl[exited].mean()) if exited.any() else np.nan
        st_cov = float(has_lbl[~exited].mean()) if (~exited).any() else np.nan
        cov_task_rows.append({
            "Task": tname,
            "Total_DEV_Events": int(len(master_dev)),
            "Matched_Label_N": int(has_lbl.sum()),
            "Matched_Label_Pct": round(100.0 * float(has_lbl.mean()), 2),
            "Purged_DEV_Avail_Le_2021_N": int(in_dev_purged.sum()),
            "WF_Test_2016_2021_N": int(in_test_16_21.sum()),
            "Unique_Firms_WF": int(master_dev.loc[in_test_16_21, "stock_code"].nunique()),
            "Exited_CSI500_Coverage_Pct": round(100.0 * ex_cov, 2) if np.isfinite(ex_cov) else np.nan,
            "Stayed_CSI500_Coverage_Pct": round(100.0 * st_cov, 2) if np.isfinite(st_cov) else np.nan,
            "Positive_Rate_IfBinary": round(float(master_dev.loc[in_test_16_21, ycol].mean()), 4) if (is_bin and in_test_16_21.any()) else np.nan,
        })
    df_cov_tasks = pd.DataFrame(cov_task_rows)
    df_cov_tasks.to_csv(out_fund / "b4_task_coverage_and_exit_recovery.csv", index=False)

    # Yearly coverage
    yr_rows = []
    for yr, g in master_dev.groupby("pub_year"):
        yr_rows.append({
            "Year": int(yr),
            "Total_Events": int(len(g)),
            "Unique_Firms": int(g["stock_code"].nunique()),
            "Hist_PIT_Fin_Pct": round(100.0 * float(g["hist_fin_available_at"].notna().mean()), 2),
            "F0_Matched_Pct": round(100.0 * float(g["f0_actual_cum_np_yoy"].notna().mean()), 2),
            "F1_Matched_Pct": round(100.0 * float(g["f1_deduct_np_yoy_scaled"].notna().mean()), 2),
            "F2_Matched_Pct": round(100.0 * float(g["f2_deduct_np_yoy_scaled"].notna().mean()), 2),
            "F1_Avail_Le_2021_Pct": round(100.0 * float((g["f1_deduct_np_yoy_scaled"].notna() & (g["label_available_at_f1"].fillna("9999") <= DEV_END)).mean()), 2),
            "F2_Avail_Le_2021_Pct": round(100.0 * float((g["f2_deduct_np_yoy_scaled"].notna() & (g["label_available_at_f2"].fillna("9999") <= DEV_END)).mean()), 2),
            "F1_Restated_Pct": round(100.0 * float(g["f1_is_restated"].mean()), 2),
        })
    pd.DataFrame(yr_rows).to_csv(out_fund / "b4_coverage_by_year.csv", index=False)

    # Industry coverage
    ind_rows = []
    for ind_id, g in master_dev.groupby("industry_id_pit"):
        ind_rows.append({
            "Industry_ID": int(ind_id),
            "Total_Events": int(len(g)),
            "Financial_Firm_Pct": round(100.0 * float(g["is_financial_firm"].mean()), 2),
            "F1_Coverage_Pct": round(100.0 * float(g["f1_deduct_np_yoy_scaled"].notna().mean()), 2),
            "F2_Coverage_Pct": round(100.0 * float(g["f2_deduct_np_yoy_scaled"].notna().mean()), 2),
            "F1_GM_Coverage_Pct": round(100.0 * float(g["f1_gm_yoy_chg"].notna().mean()), 2),
        })
    pd.DataFrame(ind_rows).to_csv(out_fund / "b4_coverage_by_industry.csv", index=False)

    # Missingness mechanism check on F1
    has_f1 = master_dev["f1_deduct_np_yoy_scaled"].notna()
    miss_diag = {
        "n_with_f1": int(has_f1.sum()),
        "n_missing_f1": int((~has_f1).sum()),
        "mean_amp004_with_f1": round(float(master_dev.loc[has_f1, "amp_004"].median()), 3),
        "mean_amp004_missing_f1": round(float(master_dev.loc[~has_f1, "amp_004"].median()), 3) if (~has_f1).any() else np.nan,
        "good_share_with_f1": round(float(master_dev.loc[has_f1, "good"].mean()), 4),
        "good_share_missing_f1": round(float(master_dev.loc[~has_f1, "good"].mean()), 4) if (~has_f1).any() else np.nan,
        "exited_share_with_f1": round(float(master_dev.loc[has_f1, "exited_csi500_within_24w"].mean()), 4),
        "exited_share_missing_f1": round(float(master_dev.loc[~has_f1, "exited_csi500_within_24w"].mean()), 4) if (~has_f1).any() else np.nan,
    }
    (out_fund / "b4_coverage_audit.json").write_text(
        json.dumps({"table_coverage": cov_audit, "task_coverage": cov_task_rows, "missingness_f1": miss_diag}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 4. TS-T08-C1 & C2: Strong Numerical Baselines (N0..N6) & 5 Model Families
    print("[4/5] Running TS-T08-C1/C2 strong numerical baselines (N0..N6 across OLS/Ridge/ElasticNet/GBDT/MLP)...", flush=True)
    ft_cols = [f"ft_{t}" for t in ("预增", "略增", "扭亏", "续盈", "减亏", "预减", "略减", "首亏", "增亏", "续亏")]
    rp_cols = ["rp_is_q1", "rp_is_h1", "rp_is_q3", "rp_is_fy"]
    N0_COLS = ["hist_sq_core_np_yoy_scaled", "hist_ttm_roe_yoy_chg", "hist_sq_op_profit_yoy_scaled"]
    N1_COLS = ["good", "bad"] + ft_cols
    N2_COLS = ["amp_004"]
    N3_COLS = ["amp_004", "amp_005", "amp_005_minus_004", "amp_ind_rel", "amp_chg_vs_hist",
               "forecast_range_width", "days_from_period_end", "prior_forecast_cnt_1y", "good", "bad"] + ft_cols + rp_cols
    HIST_FIN_COLS = [
        "hist_ttm_roe", "hist_ttm_deduct_roe", "hist_ttm_roa", "hist_ttm_roe_yoy_chg",
        "hist_sq_core_np_yoy_scaled", "hist_sq_op_profit_yoy_scaled", "hist_sq_rev_yoy",
        "hist_sq_gross_margin", "hist_sq_gm_yoy_chg", "hist_sq_op_margin", "hist_sq_om_yoy_chg",
        "hist_accruals_ttm", "hist_ocf_to_assets_ttm", "hist_ocf_to_np_ttm",
        "hist_non_recurring_share_sq", "hist_ar_turn_yoy_chg", "hist_inv_turn_yoy_chg",
        "hist_roa_vol_8q",
    ]
    N4_COLS = N3_COLS + HIST_FIN_COLS
    N5_COLS = N4_COLS + ["log_float_mv_pit", "pre10", "size_z", "beta_z", "vol_z", "turn_z"]
    N6_COLS = N5_COLS + ["v2_z_pit", "v2_rank_pit"]
    T0_COLS = ["t0_char_len", "t0_log_len", "t0_is_missing", "t0_digit_density", "t0_pct_cnt"]
    T1_COLS = ["t1_quality_score", "t1_sustainable_cnt", "t1_cyclical_cnt", "t1_oneoff_cnt", "t1_neg_op_cnt", "t1_is_sustainable", "t1_is_oneoff"]

    core_tasks = [
        ("F0_Forecast_to_Actual", "f0_actual_cum_np_yoy", "label_available_at_f0", False),
        ("F0_Realization_Error", "f0_realization_error", "label_available_at_f0", False),
        ("F1_NextQ_DeductNP", "f1_deduct_np_yoy_scaled", "label_available_at_f1", False),
        ("F2_Future2Q_DeductNP", "f2_deduct_np_yoy_scaled", "label_available_at_f2", False),
        ("F3_Persist_Cont", "f3_persist_cont", "label_available_at_f3", False),
        ("F3_Persist_Binary", "f3_persist_binary", "label_available_at_f3", True),
        ("F4_Downside_Risk", "f4_downside_risk_binary", "label_available_at_f4", True),
    ]

    # Common-sample indicator: events having non-empty text AND amp_004 AND historical PIT financials
    common_mask = (
        master_dev["amp_004"].notna()
        & master_dev["hist_fin_available_at"].notna()
        & (master_dev["t0_char_len"] >= 10)
    )

    c1_rows = []
    for tname, ycol, acol, is_bin in core_tasks:
        for bname, cols in [
            ("N0_Hist_Persistence", N0_COLS),
            ("N1_ForecastType_Only", N1_COLS),
            ("N2_Amp004_Only", N2_COLS),
            ("N3_Struct_Forecast", N3_COLS),
            ("N4_Forecast_PIT_Fin", N4_COLS),
            ("N5_Forecast_PIT_Mkt", N5_COLS),
            ("N6_Full_Numeric_V2", N6_COLS),
        ]:
            pred = _run_wf_numeric(
                master_dev, cols, ycol, acol,
                lambda: RegularizedGBDTModel(n_estimators=55, max_depth=3, learning_rate=0.05, l2_reg=8.0, objective=("logloss" if is_bin else "mse"), seed=42)
                if bname in ("N4_Forecast_PIT_Fin", "N5_Forecast_PIT_Mkt", "N6_Full_Numeric_V2") and is_bin
                else LinearRidgeModel(alpha=30.0),
                is_binary=is_bin,
            )
            tmp = master_dev[["quarter_key", ycol]].copy()
            tmp["pred"] = pred
            st_max = _quarterly_ic_stats(tmp, ycol, "pred")
            st_com = _quarterly_ic_stats(tmp.loc[common_mask], ycol, "pred")
            cls_com = _binary_cls_metrics(tmp.loc[common_mask, ycol].to_numpy(), tmp.loc[common_mask, "pred"].to_numpy()) if is_bin else {}
            c1_rows.append({
                "Task": tname, "Baseline": bname, "N_Features": len(cols),
                "Common_N": st_com["n"], "Common_Quarters": st_com["n_q"],
                "Common_Pooled_IC": st_com["pooled_ic"], "Common_Q_Mean_IC": st_com["q_mean_ic"],
                "Common_Q_NW_t": st_com["q_nw_t"], "Common_Q_NW_p": st_com["q_nw_p"],
                "Common_RMSE": st_com["rmse"], "Common_R2": st_com["r2"],
                "MaxSample_N": st_max["n"], "MaxSample_Q_Mean_IC": st_max["q_mean_ic"],
                "ROC_AUC": cls_com.get("roc_auc", np.nan), "PR_AUC": cls_com.get("pr_auc", np.nan), "Brier": cls_com.get("brier", np.nan),
            })
    df_c1 = pd.DataFrame(c1_rows)
    df_c1.to_csv(out_base / "c1_numeric_baselines_f0_f4.csv", index=False)

    # C2: Model family comparison on N6 across F1, F2, F3_Binary, F4_Downside_Risk
    c2_rows = []
    for tname, ycol, acol, is_bin in [
        ("F1_NextQ_DeductNP", "f1_deduct_np_yoy_scaled", "label_available_at_f1", False),
        ("F2_Future2Q_DeductNP", "f2_deduct_np_yoy_scaled", "label_available_at_f2", False),
        ("F3_Persist_Binary", "f3_persist_binary", "label_available_at_f3", True),
        ("F4_Downside_Risk", "f4_downside_risk_binary", "label_available_at_f4", True),
    ]:
        factories = [
            ("OLS_Linear", lambda: LinearRidgeModel(alpha=1e-3)),
            ("Ridge_a30", lambda: LinearRidgeModel(alpha=30.0)),
            ("Ridge_a150", lambda: LinearRidgeModel(alpha=150.0)),
            ("ElasticNet", lambda: ElasticNetModel(alpha=0.03, l1_ratio=0.4)),
            ("GBDT_d3", lambda ib=is_bin: RegularizedGBDTModel(n_estimators=55, max_depth=3, learning_rate=0.05, l2_reg=8.0, objective=("logloss" if ib else "mse"), seed=42)),
            ("PyTorch_MLP", lambda ib=is_bin: LightweightMLPModel(hidden_dim=32, dropout=0.25, weight_decay=2e-2, epochs=45, objective=("logloss" if ib else "mse"), seed=42)),
        ]
        for mname, fac in factories:
            pred = _run_wf_numeric(master_dev, N6_COLS, ycol, acol, fac, is_binary=is_bin)
            tmp = master_dev[["quarter_key", ycol]].copy()
            tmp["pred"] = pred
            st = _quarterly_ic_stats(tmp.loc[common_mask], ycol, "pred")
            cls = _binary_cls_metrics(tmp.loc[common_mask, ycol].to_numpy(), tmp.loc[common_mask, "pred"].to_numpy()) if is_bin else {}
            c2_rows.append({
                "Task": tname, "Model_Family": mname, "Feature_Set": "N6_Full_Numeric_V2",
                "N": st["n"], "Quarters": st["n_q"], "Pooled_IC": st["pooled_ic"],
                "Q_Mean_IC": st["q_mean_ic"], "Q_NW_t": st["q_nw_t"], "RMSE": st["rmse"], "R2": st["r2"],
                "ROC_AUC": cls.get("roc_auc", np.nan), "PR_AUC": cls.get("pr_auc", np.nan), "Brier": cls.get("brier", np.nan),
            })
    df_c2 = pd.DataFrame(c2_rows)
    df_c2.to_csv(out_base / "c2_model_family_comparison_f1_f4.csv", index=False)

    # 5. TS-T08-C3: Traditional NLP Baselines (T0..T5 including T4 numbers-only & T5 de-numericized!)
    print("[5/5] Running TS-T08-C3 traditional NLP baselines (T0..T5 incl. T4 numbers-only & T5 de-numericized)...", flush=True)
    orig_texts = master_dev["reason_text"].fillna("").astype(str).tolist()
    num_only_texts = [extract_numbers_only_text(t) for t in orig_texts]
    denum_texts = [strip_numbers_from_text(t) for t in orig_texts]

    c3_rows = []
    for tname, ycol, acol, is_bin in core_tasks:
        nlp_preds: Dict[str, pd.Series] = {
            "T0_Length_Digit_Missing": _run_wf_numeric(master_dev, T0_COLS, ycol, acol, lambda: LinearRidgeModel(alpha=20.0)),
            "T1_Finance_Lexicon": _run_wf_numeric(master_dev, T1_COLS, ycol, acol, lambda: LinearRidgeModel(alpha=20.0)),
            "T2_Char_TFIDF_Ridge": _run_wf_text(master_dev, orig_texts, ycol, acol, mode="char", alpha=15.0),
            "T3_Bigram_TFIDF_Ridge": _run_wf_text(master_dev, orig_texts, ycol, acol, mode="word_bigram", alpha=15.0),
            "T4_NumbersOnly_TFIDF": _run_wf_text(master_dev, num_only_texts, ycol, acol, mode="char", alpha=15.0),
            "T5_DeNumeric_PureSem_TFIDF": _run_wf_text(master_dev, denum_texts, ycol, acol, mode="char", alpha=15.0),
        }
        for bname, pred in nlp_preds.items():
            tmp = master_dev[["quarter_key", ycol]].copy()
            tmp["pred"] = pred
            st_com = _quarterly_ic_stats(tmp.loc[common_mask], ycol, "pred")
            st_max = _quarterly_ic_stats(tmp, ycol, "pred")
            cls = _binary_cls_metrics(tmp.loc[common_mask, ycol].to_numpy(), tmp.loc[common_mask, "pred"].to_numpy()) if is_bin else {}
            c3_rows.append({
                "Task": tname, "NLP_Baseline": bname,
                "Common_N": st_com["n"], "Common_Quarters": st_com["n_q"],
                "Common_Pooled_IC": st_com["pooled_ic"], "Common_Q_Mean_IC": st_com["q_mean_ic"],
                "Common_Q_NW_t": st_com["q_nw_t"], "Common_Q_NW_p": st_com["q_nw_p"],
                "MaxSample_N": st_max["n"], "MaxSample_Q_Mean_IC": st_max["q_mean_ic"],
                "ROC_AUC": cls.get("roc_auc", np.nan), "PR_AUC": cls.get("pr_auc", np.nan),
            })
    df_c3 = pd.DataFrame(c3_rows)
    df_c3.to_csv(out_base / "c3_traditional_nlp_t0_t5_f0_f4.csv", index=False)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY (WF test 2016-2021, strict label_available_at <= train_cutoff <= 2021-12-31)",
        "master_events_n": int(len(master_dev)),
        "common_sample_n": int(common_mask.sum()),
        "b4_task_coverage": cov_task_rows,
        "c1_numeric_summary_f0_f1_f2": df_c1[df_c1["Task"].isin(["F0_Forecast_to_Actual", "F1_NextQ_DeductNP", "F2_Future2Q_DeductNP"])].to_dict(orient="records"),
        "c2_model_families": c2_rows,
        "c3_nlp_summary_f0_f1_f2": df_c3[df_c3["Task"].isin(["F0_Forecast_to_Actual", "F1_NextQ_DeductNP", "F2_Future2Q_DeductNP"])].to_dict(orient="records"),
    }
    (out_base / "t08_bc_baselines_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== B4 Task Coverage & Constituent-Exit Recovery ===")
    print(df_cov_tasks[["Task", "Matched_Label_Pct", "WF_Test_2016_2021_N", "Exited_CSI500_Coverage_Pct", "Stayed_CSI500_Coverage_Pct"]].to_string(index=False))
    print("\n=== C1 Numeric Baselines (F0 vs F1 vs F2, Common Sample) ===")
    print(df_c1[df_c1["Task"].isin(["F0_Forecast_to_Actual", "F1_NextQ_DeductNP", "F2_Future2Q_DeductNP"])][
        ["Task", "Baseline", "Common_N", "Common_Q_Mean_IC", "Common_Q_NW_t"]
    ].to_string(index=False))
    print("\n=== C2 Model Families on N6 ===")
    print(df_c2[["Task", "Model_Family", "Q_Mean_IC", "Q_NW_t", "ROC_AUC", "PR_AUC"]].to_string(index=False))
    print("\n=== C3 Traditional NLP T0-T5 (F0 vs F1 vs F2, Common Sample) ===")
    print(df_c3[df_c3["Task"].isin(["F0_Forecast_to_Actual", "F1_NextQ_DeductNP", "F2_Future2Q_DeductNP"])][
        ["Task", "NLP_Baseline", "Common_N", "Common_Q_Mean_IC", "Common_Q_NW_t"]
    ].to_string(index=False))
    print(f"\nTS-T08-B2/B3/B4 + C finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
