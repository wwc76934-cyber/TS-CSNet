"""TS-T08-A (A1-A5): Independent Remediation & Forensics of TS-T07 Study Validity Defects.

Covers:
  * A1: Exact audit & repair of TS-T07 6-month label time leakage (end_date_20 <= train_cut used
        for k+24 week future_implied_roe_z_chg_24w!). Records all 8 temporal metadata fields and
        strictly enforces label_available_at <= train_cutoff.
  * A2: Audit & repair of test-year global ranking (te["amp_004"].rank(pct=True)) using strictly
        causal expanding historical ECDF percentile fit on train only.
  * A3: Rename & audit ROE_implied = PB_MRQ / PE_TTM (zero-fill rate in X_stat, constituent-exit
        selection bias vs ALL 1,681 raw stock valuation parquets including stocks exiting CSI 500!).
  * A4: Independently reproduce & dissect reviewer's benchmark table:
        Lexicon vs TF-IDF vs amp_004-only vs Structured-Numeric vs Structured+OOF-TFIDF-Residual
        AND De-Numericized TF-IDF (P5) + mechanical Forecast-to-Actual TTM overlap forensics!
  * A5: Confidence-tier sensitivity across CONFIRMED_ORIGINAL / HIGH_CONFIDENCE / LATEST_ONLY /
        INCOMPLETE_CHAIN / AMBIGUOUS.

STRICT SAMPLE DISCIPLINE: Strictly DEV (2013-2021); NEVER touches 2022-2025 confirmation returns!
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v2 import load_v2_panel
from tscs_alpha.v3.evaluation.metrics import newey_west_t, rank_ic
from tscs_alpha.v3.event_extraction.schema import extract_numbers_only_text, strip_numbers_from_text
from tscs_alpha.v3.paths import panel_13y_path, scores_a1_13y_path, t07_data_dir, t07_out_dir, v2_extended_data_dir
from tscs_alpha.v3.text_features.earnings_quality import WalkForwardTfidfRidge

DEV_START = "2013-01-01"
DEV_END = "2021-12-31"


def causal_expanding_percentile(train_vals: np.ndarray, eval_vals: np.ndarray) -> np.ndarray:
    """Strictly causal historical ECDF percentile in [-0.5, 0.5] using ONLY training distribution."""
    tr = np.sort(train_vals[np.isfinite(train_vals)].astype(np.float64))
    if len(tr) < 5:
        return np.zeros(len(eval_vals), dtype=np.float64)
    out = np.zeros(len(eval_vals), dtype=np.float64)
    fin = np.isfinite(eval_vals)
    pos = np.searchsorted(tr, eval_vals[fin], side="right")
    out[fin] = (pos / float(len(tr))) - 0.5
    return out


def compute_unselected_raw_implied_roe(
    ev_df: pd.DataFrame,
    cal_dates: np.ndarray,
    val_dir: Path,
) -> pd.DataFrame:
    """A3: Compute raw (non-winsorized, non-zero-filled, NO future constituent-exit filter!)
    PB_MRQ / PE_TTM change over 120 trading days directly from stock valuation parquets."""
    cal_str = np.asarray(cal_dates).astype(str)
    cal_idx = {d: i for i, d in enumerate(cal_str)}
    need_secs = sorted(ev_df["security_id"].astype(str).unique().tolist())

    val_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sec in need_secs:
        p = val_dir / f"{sec}.parquet"
        if not p.exists():
            continue
        vdf = pd.read_parquet(p, columns=["date", "pe_ttm", "pb_mrq"])
        vdf["d"] = pd.to_datetime(vdf["date"]).dt.strftime("%Y-%m-%d")
        vdf = vdf.drop_duplicates("d").set_index("d").reindex(cal_str)
        pe = pd.to_numeric(vdf["pe_ttm"], errors="coerce").ffill(limit=20).to_numpy(dtype=np.float64)
        pb = pd.to_numeric(vdf["pb_mrq"], errors="coerce").ffill(limit=20).to_numpy(dtype=np.float64)
        valid = np.isfinite(pb) & (pb > 0.05) & np.isfinite(pe) & (np.abs(pe) > 1e-4)
        roe = np.where(valid, pb / np.where(valid, pe, 1.0), np.nan)
        val_cache[sec] = (roe, pe, pb)

    raw_t0, raw_t120, raw_chg, raw_valid_t0, raw_valid_t120 = [], [], [], [], []
    label_end_120 = []
    for _, r in ev_df.iterrows():
        sec = str(r["security_id"])
        i0 = int(r["i0"])
        i1 = i0 + 120
        le = str(cal_str[i1]) if i1 < len(cal_str) else ""
        label_end_120.append(le)
        tup = val_cache.get(sec)
        if tup is None or i0 <= 0 or i1 >= len(cal_str) or le > DEV_END:
            raw_t0.append(np.nan); raw_t120.append(np.nan); raw_chg.append(np.nan)
            raw_valid_t0.append(False); raw_valid_t120.append(False)
            continue
        roe_arr = tup[0]
        # strictly prior close before open i0 (t0 - 1) and future close at i0 + 120
        v0 = float(roe_arr[i0 - 1])
        v1 = float(roe_arr[i1])
        ok0 = np.isfinite(v0)
        ok1 = np.isfinite(v1)
        raw_t0.append(v0); raw_t120.append(v1)
        raw_valid_t0.append(ok0); raw_valid_t120.append(ok1)
        raw_chg.append((v1 - v0) if (ok0 and ok1) else np.nan)

    out = ev_df.copy()
    out["raw_implied_roe_t0"] = raw_t0
    out["raw_implied_roe_t120"] = raw_t120
    out["raw_implied_roe_chg_120td"] = raw_chg
    out["raw_implied_roe_valid_t0"] = raw_valid_t0
    out["raw_implied_roe_valid_t120"] = raw_valid_t120
    out["raw_label_end_120td"] = label_end_120
    return out


def build_temporal_metadata_table(ev_df: pd.DataFrame, panel) -> pd.DataFrame:
    """Attach all 8 required TS-T08-A1 temporal columns and A3 X_stat zero-fill diagnostics."""
    sig = np.asarray(panel.signal_dates).astype(str)
    df = ev_df.copy()
    # Exact maturity date of T07's k+24w standardized implied ROE feature!
    k_arr = df["k"].astype(int).to_numpy()
    k_fut = k_arr + 24
    lab_mat = [str(sig[kf]) if kf < len(sig) else "9999-12-31" for kf in k_fut]
    # Also inspect whether X_stat[:, :, 2] was exact 0.0 (zero-fill artifact from _cs_winsor_zscore!)
    zero_t0, zero_t24, exited_pool_24w = [], [], []
    col_arr = df["stock_col"].astype(int).to_numpy()
    for k, kf, col in zip(k_arr, k_fut, col_arr):
        vm0 = panel.valid_mask[k]
        slots0 = np.where(vm0)[0]
        hit0 = np.where(panel.member_idx[k, slots0] == col)[0]
        v0 = float(panel.X_stat[k, slots0[hit0[0]], 2]) if len(hit0) else np.nan
        zero_t0.append(bool(np.isfinite(v0) and abs(v0) < 1e-12))
        if kf < len(sig) and str(sig[kf]) <= DEV_END:
            vm1 = panel.valid_mask[kf]
            slots1 = np.where(vm1)[0]
            hit1 = np.where(panel.member_idx[kf, slots1] == col)[0]
            if len(hit1) == 0:
                exited_pool_24w.append(True)
                zero_t24.append(False)
            else:
                exited_pool_24w.append(False)
                v1 = float(panel.X_stat[kf, slots1[hit1[0]], 2])
                zero_t24.append(bool(np.isfinite(v1) and abs(v1) < 1e-12))
        else:
            exited_pool_24w.append(False)
            zero_t24.append(False)

    df["feature_available_at"] = df["notice"].astype(str)
    df["prediction_at"] = df["t0"].astype(str)
    df["label_start_at"] = [str(sig[k]) for k in k_arr]
    df["label_end_at_24w"] = lab_mat
    df["label_available_at_24w"] = lab_mat  # PB/PE valuation snapshot observable at signal_date[k+24]
    df["future_implied_roe_z_chg_24w"] = df["future_roe_chg_6m"]
    df["xstat_roe_exact_zero_t0"] = zero_t0
    df["xstat_roe_exact_zero_t24"] = zero_t24
    df["exited_csi500_by_k24"] = exited_pool_24w
    return df


def eval_quarterly_ic(df_eval: pd.DataFrame, pred_col: str, target_col: str) -> Dict[str, Any]:
    pooled = rank_ic(df_eval[pred_col].to_numpy(dtype=np.float64), df_eval[target_col].to_numpy(dtype=np.float64))
    q_list = []
    for yq, g in df_eval.groupby("yq", sort=True):
        m = np.isfinite(g[pred_col]) & np.isfinite(g[target_col])
        if int(m.sum()) >= 25:
            q_list.append((yq, rank_ic(g.loc[m, pred_col].to_numpy(), g.loc[m, target_col].to_numpy())))
    q_arr = np.array([v for _, v in q_list if np.isfinite(v)], dtype=np.float64)
    nw = newey_west_t(q_arr, lag=2) if len(q_arr) >= 6 else {"mean": float("nan"), "se": float("nan"), "t": float("nan"), "p": float("nan")}
    # Yearly breakdown
    yr_ics = {}
    for yr, g in df_eval.groupby("yr_int", sort=True):
        m = np.isfinite(g[pred_col]) & np.isfinite(g[target_col])
        if int(m.sum()) >= 40:
            yr_ics[str(yr)] = round(float(rank_ic(g.loc[m, pred_col].to_numpy(), g.loc[m, target_col].to_numpy())), 4)
    return {
        "n_events": int((np.isfinite(df_eval[pred_col]) & np.isfinite(df_eval[target_col])).sum()),
        "valid_quarters": int(len(q_arr)),
        "pooled_rank_ic": float(pooled),
        "quarterly_mean_ic": float(nw["mean"]),
        "quarterly_nw_se": float(nw["se"]),
        "quarterly_nw_t": float(nw["t"]),
        "quarterly_nw_p": float(nw["p"]),
        "by_year_ic": yr_ics,
        "q_series": {yq: float(v) for yq, v in q_list},
    }


def paired_quarterly_ic_diff(q_a: Dict[str, float], q_b: Dict[str, float]) -> Dict[str, float]:
    common = sorted(set(q_a.keys()) & set(q_b.keys()))
    diffs = np.array([q_a[q] - q_b[q] for q in common if np.isfinite(q_a[q]) and np.isfinite(q_b[q])], dtype=np.float64)
    if len(diffs) < 6:
        return {"n_quarters": float(len(diffs)), "mean_diff": float("nan"), "nw_t": float("nan"), "nw_p": float("nan")}
    nw = newey_west_t(diffs, lag=2)
    return {
        "n_quarters": float(len(diffs)),
        "mean_diff": float(nw["mean"]),
        "nw_se": float(nw["se"]),
        "nw_t": float(nw["t"]),
        "nw_p": float(nw["p"]),
        "pos_quarters": float(np.sum(diffs > 0)),
    }


def run_walkforward_suite(
    wf_df: pd.DataFrame,
    target_col: str,
    maturity_col: str,
    strict_maturity: bool,
    causal_rank: bool,
    label_tag: str,
) -> Tuple[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]]:
    """Run expanding annual walk-forward (2016-2021) comparing Lexicon, TF-IDF, amp_004, Numeric,
    Numeric+OOF_TFIDF_Residual, De-Numericized TF-IDF, and Numbers-Only TF-IDF."""
    out_preds = []
    leak_audit = []

    for test_yr in range(2016, 2022):
        train_cut = f"{test_yr - 1}-12-31"
        tr_buggy_mask = (wf_df["end_date_20"] <= train_cut) & np.isfinite(wf_df[target_col])
        tr_clean_mask = (wf_df[maturity_col] <= train_cut) & np.isfinite(wf_df[target_col])
        n_buggy = int(tr_buggy_mask.sum())
        n_clean = int(tr_clean_mask.sum())
        n_leaked = int((tr_buggy_mask & (~tr_clean_mask)).sum())
        leak_audit.append({
            "test_year": test_yr,
            "train_cutoff": train_cut,
            "t07_buggy_train_n": n_buggy,
            "t08_strict_train_n": n_clean,
            "leaked_future_labels_excluded": n_leaked,
            "leaked_share_pct": round(100.0 * n_leaked / max(n_buggy, 1), 2),
        })

        tr = wf_df[tr_clean_mask if strict_maturity else tr_buggy_mask].copy()
        te = wf_df[(wf_df["yr_int"] == test_yr) & np.isfinite(wf_df[target_col])].copy()
        if len(tr) < 100 or len(te) < 30:
            continue

        y_tr = tr[target_col].to_numpy(dtype=np.float64)

        # A2: Causal expanding ECDF vs buggy test-year global rank
        if causal_rank:
            amp_tr_r = causal_expanding_percentile(tr["amp_004"].to_numpy(), tr["amp_004"].to_numpy())
            amp_te_r = causal_expanding_percentile(tr["amp_004"].to_numpy(), te["amp_004"].to_numpy())
            a5_tr_r = causal_expanding_percentile(tr["amp_005"].to_numpy(), tr["amp_005"].to_numpy())
            a5_te_r = causal_expanding_percentile(tr["amp_005"].to_numpy(), te["amp_005"].to_numpy())
            ah_tr_r = causal_expanding_percentile(tr["amp_chg_vs_hist"].to_numpy(), tr["amp_chg_vs_hist"].to_numpy())
            ah_te_r = causal_expanding_percentile(tr["amp_chg_vs_hist"].to_numpy(), te["amp_chg_vs_hist"].to_numpy())
        else:
            amp_tr_r = tr["amp_004"].rank(pct=True).to_numpy() - 0.5
            amp_te_r = te["amp_004"].rank(pct=True).to_numpy() - 0.5
            a5_tr_r = tr["amp_005"].rank(pct=True).fillna(0.5).to_numpy() - 0.5
            a5_te_r = te["amp_005"].rank(pct=True).fillna(0.5).to_numpy() - 0.5
            ah_tr_r = tr["amp_chg_vs_hist"].rank(pct=True).fillna(0.5).to_numpy() - 0.5
            ah_te_r = te["amp_chg_vs_hist"].rank(pct=True).fillna(0.5).to_numpy() - 0.5

        def _make_num_X(df_sub, amp_r, a5_r, ah_r):
            return np.column_stack([
                np.ones(len(df_sub)),
                df_sub["good"].to_numpy(dtype=np.float64),
                df_sub["bad"].to_numpy(dtype=np.float64),
                amp_r,
                np.where(np.isfinite(df_sub["amp_005"]), a5_r, 0.0),
                np.isfinite(df_sub["amp_005"]).astype(float),
                np.where(np.isfinite(df_sub["amp_chg_vs_hist"]), ah_r, 0.0),
                np.nan_to_num(df_sub["v2_z"].to_numpy(dtype=np.float64)),
                np.nan_to_num(df_sub["size_z"].to_numpy(dtype=np.float64)),
                np.nan_to_num(df_sub["vol_z"].to_numpy(dtype=np.float64)),
                np.nan_to_num(df_sub["turn_z"].to_numpy(dtype=np.float64)),
            ])

        X_tr_num = _make_num_X(tr, amp_tr_r, a5_tr_r, ah_tr_r)
        X_te_num = _make_num_X(te, amp_te_r, a5_te_r, ah_te_r)

        # Standardize numeric columns strictly on train
        mu_x = X_tr_num[:, 1:].mean(axis=0)
        sd_x = X_tr_num[:, 1:].std(axis=0) + 1e-8
        X_tr_s = np.column_stack([np.ones(len(tr)), (X_tr_num[:, 1:] - mu_x) / sd_x])
        X_te_s = np.column_stack([np.ones(len(te)), (X_te_num[:, 1:] - mu_x) / sd_x])

        reg = 25.0 * np.eye(X_tr_s.shape[1])
        reg[0, 0] = 0.0
        b_num = np.linalg.solve(X_tr_s.T @ X_tr_s + reg, X_tr_s.T @ y_tr)
        pred_num = X_te_s @ b_num

        # Strictly TIME-ORDERED OOF residual inside training window (split train chronologically by year!)
        oof_num_tr = np.full(len(tr), np.nan, dtype=np.float64)
        tr_yrs = sorted(tr["yr_int"].unique().tolist())
        for ty in tr_yrs[1:]:
            cut_in = f"{ty - 1}-12-31"
            m_in_tr = (tr[maturity_col].to_numpy() <= cut_in) if strict_maturity else (tr["end_date_20"].to_numpy() <= cut_in)
            m_in_va = (tr["yr_int"].to_numpy() == ty)
            if int(m_in_tr.sum()) < 80 or int(m_in_va.sum()) < 10:
                continue
            b_in = np.linalg.solve(X_tr_s[m_in_tr].T @ X_tr_s[m_in_tr] + reg, X_tr_s[m_in_tr].T @ y_tr[m_in_tr])
            oof_num_tr[m_in_va] = X_tr_s[m_in_va] @ b_in

        # Fit residual TF-IDF ONLY on strictly out-of-fold numeric residuals!
        ok_oof = np.isfinite(oof_num_tr)
        resid_oof = y_tr[ok_oof] - oof_num_tr[ok_oof]

        # 1. Text-only TF-IDF (full text)
        m_tfidf = WalkForwardTfidfRidge(max_features=2000, min_df=5, ridge_alpha=150.0).fit(tr["reason_text"].tolist(), y_tr)
        pred_tfidf = m_tfidf.predict(te["reason_text"].tolist())

        # 2. De-numericized TF-IDF (P5 / T5: strips all numbers & percentages!)
        m_denum = WalkForwardTfidfRidge(max_features=2000, min_df=5, ridge_alpha=150.0).fit(tr["text_denumeric"].tolist(), y_tr)
        pred_denum = m_denum.predict(te["text_denumeric"].tolist())

        # 3. Numbers-only TF-IDF (T4 / P6: ONLY numbers extracted from text!)
        m_numtxt = WalkForwardTfidfRidge(max_features=1000, min_df=3, ridge_alpha=100.0).fit(tr["text_numbers_only"].tolist(), y_tr)
        pred_numtxt = m_numtxt.predict(te["text_numbers_only"].tolist())

        # 4. OOF Residual TF-IDF (full text & de-numericized text)
        if int(ok_oof.sum()) >= 120:
            m_res_tf = WalkForwardTfidfRidge(max_features=2000, min_df=5, ridge_alpha=200.0).fit(
                tr.loc[ok_oof, "reason_text"].tolist(), resid_oof
            )
            pred_res_tf = m_res_tf.predict(te["reason_text"].tolist())
            m_res_dn = WalkForwardTfidfRidge(max_features=2000, min_df=5, ridge_alpha=200.0).fit(
                tr.loc[ok_oof, "text_denumeric"].tolist(), resid_oof
            )
            pred_res_dn = m_res_dn.predict(te["text_denumeric"].tolist())
        else:
            pred_res_tf = np.zeros(len(te))
            pred_res_dn = np.zeros(len(te))

        df_o = te[["document_id", "security_id", "notice", "yr_int", "yq", target_col]].copy()
        df_o["pred_lexicon"] = te["quality_lexicon_score"].to_numpy(dtype=np.float64)
        df_o["pred_tfidf_only"] = pred_tfidf
        df_o["pred_tfidf_denumeric"] = pred_denum
        df_o["pred_tfidf_numbers_only"] = pred_numtxt
        df_o["pred_amp004_only"] = amp_te_r
        df_o["pred_numeric_full"] = pred_num
        df_o["pred_numeric_plus_oof_tfidf"] = pred_num + pred_res_tf
        df_o["pred_numeric_plus_oof_denum"] = pred_num + pred_res_dn
        df_o["pred_oof_tfidf_resid_only"] = pred_res_tf
        df_o["target_after_num"] = te[target_col].to_numpy(dtype=np.float64) - pred_num
        out_preds.append(df_o)

    all_p = pd.concat(out_preds, ignore_index=True)
    models = [
        ("Lexicon_B2", "pred_lexicon", target_col),
        ("TFIDF_FullText_Only", "pred_tfidf_only", target_col),
        ("TFIDF_DeNumeric_Only_P5", "pred_tfidf_denumeric", target_col),
        ("TFIDF_NumbersOnly_T4", "pred_tfidf_numbers_only", target_col),
        ("Amp004_Only", "pred_amp004_only", target_col),
        ("Structured_Numeric_Full", "pred_numeric_full", target_col),
        ("Numeric_Plus_OOF_TFIDF_Resid", "pred_numeric_plus_oof_tfidf", target_col),
        ("Numeric_Plus_OOF_DeNum_Resid", "pred_numeric_plus_oof_denum", target_col),
        ("OOF_TFIDF_Resid_vs_NumResid", "pred_oof_tfidf_resid_only", "target_after_num"),
    ]
    res_map: Dict[str, Any] = {}
    for name, pcol, tcol in models:
        res_map[name] = eval_quarterly_ic(all_p, pcol, tcol)
    res_map["paired_num_plus_tfidf_minus_num"] = paired_quarterly_ic_diff(
        res_map["Numeric_Plus_OOF_TFIDF_Resid"]["q_series"],
        res_map["Structured_Numeric_Full"]["q_series"],
    )
    res_map["paired_num_plus_denum_minus_num"] = paired_quarterly_ic_diff(
        res_map["Numeric_Plus_OOF_DeNum_Resid"]["q_series"],
        res_map["Structured_Numeric_Full"]["q_series"],
    )
    return all_p, res_map, leak_audit


def main() -> None:
    t0 = time.time()
    out_dir = PROJECT_ROOT / "outputs" / "v3_research" / "t08" / "remediation"
    out_dir.mkdir(parents=True, exist_ok=True)

    ev_path = t07_out_dir("event_study") / "e0_remediated_events_dev_2013_2021.csv"
    ev = pd.read_csv(ev_path)
    panel = load_v2_panel(panel_13y_path())

    print("[1/5] Building A1 temporal metadata & A3 unselected raw implied ROE (PB/PE) table...", flush=True)
    ev = build_temporal_metadata_table(ev, panel)
    ev = compute_unselected_raw_implied_roe(ev, panel.cal_dates, v2_extended_data_dir() / "valuations")

    # Apply same valid filter as T07 wf_df for apples-to-apples comparison
    wf = ev[(ev["text_status"] != "MISSING_TEXT") & np.isfinite(ev["amp_004"]) & np.isfinite(ev["v2_z"])].copy()
    wf["yr_int"] = wf["year"].astype(int)
    wf["yq"] = wf["notice"].str[:4] + "Q" + (((wf["notice"].str[5:7].astype(int) - 1) // 3) + 1).astype(str)
    wf["text_denumeric"] = [strip_numbers_from_text(t) for t in wf["reason_text"].tolist()]
    wf["text_numbers_only"] = [extract_numbers_only_text(t) for t in wf["reason_text"].tolist()]

    # A3 diagnostics: zero-fill & constituent-exit selection bias
    in_t07_elig = wf["notice"] <= "2021-06-30"  # events where k+24 still inside DEV
    a3_diag = {
        "total_dev_events_with_text_amp_v2": int(len(wf)),
        "events_with_t07_future_implied_roe_z_chg_24w": int(wf["future_implied_roe_z_chg_24w"].notna().sum()),
        "events_with_unselected_raw_implied_roe_chg_120td": int(wf["raw_implied_roe_chg_120td"].notna().sum()),
        "xstat_exact_zero_at_t0_count": int(wf["xstat_roe_exact_zero_t0"].sum()),
        "xstat_exact_zero_at_t0_pct": round(float(wf["xstat_roe_exact_zero_t0"].mean() * 100), 2),
        "xstat_exact_zero_at_t24_count": int(wf["xstat_roe_exact_zero_t24"].sum()),
        "xstat_exact_zero_at_t24_pct": round(float(wf["xstat_roe_exact_zero_t24"].mean() * 100), 2),
        "raw_invalid_valuation_at_t0_pct": round(float((~wf["raw_implied_roe_valid_t0"]).mean() * 100), 2),
        "exited_csi500_within_24w_count": int(wf.loc[in_t07_elig, "exited_csi500_by_k24"].sum()),
        "exited_csi500_within_24w_pct": round(float(wf.loc[in_t07_elig, "exited_csi500_by_k24"].mean() * 100), 2),
        "mean_amp004_stayed_in_csi500": float(wf.loc[in_t07_elig & (~wf["exited_csi500_by_k24"]), "amp_004"].median()),
        "mean_amp004_exited_csi500": float(wf.loc[in_t07_elig & wf["exited_csi500_by_k24"], "amp_004"].median()),
        "mean_raw_roe_chg_stayed": float(wf.loc[in_t07_elig & (~wf["exited_csi500_by_k24"]), "raw_implied_roe_chg_120td"].median()),
        "mean_raw_roe_chg_exited": float(wf.loc[in_t07_elig & wf["exited_csi500_by_k24"], "raw_implied_roe_chg_120td"].median()),
    }
    print("  A3 Diagnostics:", json.dumps(a3_diag, indent=2))

    # [2/5] Run 4 side-by-side regimes:
    #   R0: T07 Original (buggy maturity end_date_20 + buggy test-year global rank, on X_stat z-change)
    #   R1: A1+A2 Fixed (strict label_available_at_24w <= train_cut + causal expanding ECDF, on X_stat z-change)
    #   R2: A1+A2+A3 Fixed (strict raw_label_end_120td <= train_cut + causal rank, on UNSELECTED raw PB/PE change!)
    print("\n[2/5] Running A1/A2/A3/A4 walk-forward comparisons (2016-2021)...", flush=True)
    p_r0, m_r0, leak_tbl = run_walkforward_suite(wf, "future_implied_roe_z_chg_24w", "label_available_at_24w", strict_maturity=False, causal_rank=False, label_tag="R0_T07_Buggy")
    p_r1, m_r1, _ = run_walkforward_suite(wf, "future_implied_roe_z_chg_24w", "label_available_at_24w", strict_maturity=True, causal_rank=True, label_tag="R1_A1A2_Fixed_ZChg")
    p_r2, m_r2, _ = run_walkforward_suite(wf, "raw_implied_roe_chg_120td", "raw_label_end_120td", strict_maturity=True, causal_rank=True, label_tag="R2_A1A2A3_Fixed_RawUnselected")

    pd.DataFrame(leak_tbl).to_csv(out_dir / "a1_future_label_leakage_by_year.csv", index=False)
    print("\nA1 Future-Label Leakage Audit (2016-2021):")
    print(pd.DataFrame(leak_tbl).to_string(index=False))

    # Build master comparison table across R0, R1, R2
    comp_rows = []
    for reg_name, m_dict in [("R0_T07_Buggy", m_r0), ("R1_A1A2_Fixed_ImpliedROEZ", m_r1), ("R2_A1A2A3_Unselected_RawPBPE", m_r2)]:
        for mname in [
            "Lexicon_B2", "TFIDF_FullText_Only", "TFIDF_DeNumeric_Only_P5", "TFIDF_NumbersOnly_T4",
            "Amp004_Only", "Structured_Numeric_Full", "Numeric_Plus_OOF_TFIDF_Resid",
            "Numeric_Plus_OOF_DeNum_Resid", "OOF_TFIDF_Resid_vs_NumResid",
        ]:
            d = m_dict[mname]
            comp_rows.append({
                "Regime": reg_name, "Model": mname,
                "N_Events": d["n_events"], "Valid_Quarters": d["valid_quarters"],
                "Pooled_RankIC": round(d["pooled_rank_ic"], 5),
                "Quarterly_Mean_IC": round(d["quarterly_mean_ic"], 5),
                "Quarterly_NW_t": round(d["quarterly_nw_t"], 3),
                "Quarterly_NW_p": round(d["quarterly_nw_p"], 5),
            })
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(out_dir / "a4_remediation_before_after_comparison.csv", index=False)
    print("\nA4 Remediation Before-vs-After Comparison:")
    print(df_comp.to_string(index=False))

    # [3/5] A4 Mechanical Forecast-to-Actual TTM overlap forensics!
    # Show correlation of amp_004 with implied_roe_chg split by notice quarter (Q4 annual vs Q1/Q2/Q3)
    # and timing: PB/PE updates as soon as the ALREADY-FORECAST report is published (within 1-16 weeks << 24w!)
    print("\n[3/5] A4 Mechanical Forecast-to-Actual Overlap Forensics...", flush=True)
    wf["report_qtr"] = wf["report_period"].astype(str).str[5:10]
    mech_rows = []
    for rq, g in wf.groupby("report_qtr"):
        if len(g) < 100:
            continue
        mech_rows.append({
            "report_period_mmdd": rq,
            "n_events": int(len(g)),
            "ic_amp004_vs_implied_roe_z_24w": round(float(rank_ic(g["amp_004"].to_numpy(), g["future_implied_roe_z_chg_24w"].to_numpy())), 4),
            "ic_amp004_vs_raw_pbpe_120td": round(float(rank_ic(g["amp_004"].to_numpy(), g["raw_implied_roe_chg_120td"].to_numpy())), 4),
            "ic_lexicon_vs_implied_roe_z_24w": round(float(rank_ic(g["quality_lexicon_score"].to_numpy(), g["future_implied_roe_z_chg_24w"].to_numpy())), 4),
        })
    pd.DataFrame(mech_rows).to_csv(out_dir / "a4_mechanical_ttm_overlap_by_quarter.csv", index=False)

    # [4/5] A5 Version Confidence-Tier Sensitivity!
    print("\n[4/5] A5 Confidence-Tier Sensitivity Analysis...", flush=True)
    ch_path = t07_data_dir("event") / "forecast_version_chains_2010_2025.parquet"
    a5_rows = []
    if ch_path.exists():
        ch = pd.read_parquet(ch_path)
        fc_ch = ch[ch["document_family"] == "forecast"].copy()
        # Map each (security_id, report_period) to its highest confidence tier in Cninfo
        tier_map = {}
        for (sec, rp), g in fc_ch.groupby(["security_id", "report_period"]):
            confs = set(g["match_confidence"].astype(str))
            stts = set(g["revision_status"].astype(str))
            if "CONFIRMED_ROOT" in confs or "CONFIRMED_MATCH" in confs:
                tier = "CONFIRMED_ORIGINAL"
            elif "HIGH_CONFIDENCE_CANDIDATE" in confs:
                tier = "HIGH_CONFIDENCE"
            elif "FINAL_ONLY" in stts:
                tier = "LATEST_ONLY"
            elif "ORIGINAL_MISSING" in stts or "ORIGINAL_EMBEDDED_IN_PERIODIC" in confs:
                tier = "INCOMPLETE_CHAIN"
            else:
                tier = "AMBIGUOUS"
            tier_map[(str(sec), str(rp))] = tier
        p_r1_meta = p_r1.merge(wf[["document_id", "report_period"]], on="document_id", how="left")
        p_r1_meta["conf_tier"] = [
            tier_map.get((str(s), str(rp)), "UNVERIFIABLE")
            for s, rp in zip(p_r1_meta["security_id"], p_r1_meta["report_period"])
        ]
        for tier, g in p_r1_meta.groupby("conf_tier"):
            if len(g) < 30:
                continue
            a5_rows.append({
                "confidence_tier": tier,
                "n_events": int(len(g)),
                "share_pct": round(100.0 * len(g) / len(p_r1_meta), 2),
                "ic_amp004": round(float(rank_ic(g["pred_amp004_only"].to_numpy(), g["future_implied_roe_z_chg_24w"].to_numpy())), 4),
                "ic_numeric": round(float(rank_ic(g["pred_numeric_full"].to_numpy(), g["future_implied_roe_z_chg_24w"].to_numpy())), 4),
                "ic_tfidf_only": round(float(rank_ic(g["pred_tfidf_only"].to_numpy(), g["future_implied_roe_z_chg_24w"].to_numpy())), 4),
                "ic_num_plus_oof_tfidf": round(float(rank_ic(g["pred_numeric_plus_oof_tfidf"].to_numpy(), g["future_implied_roe_z_chg_24w"].to_numpy())), 4),
                "ic_oof_tfidf_on_num_resid": round(float(rank_ic(g["pred_oof_tfidf_resid_only"].to_numpy(), g["target_after_num"].to_numpy())), 4),
            })
        pd.DataFrame(a5_rows).to_csv(out_dir / "a5_confidence_tier_sensitivity.csv", index=False)
        print(pd.DataFrame(a5_rows).to_string(index=False))

    # [5/5] Save full JSON summary (stripping bulky q_series for clean reading)
    def _clean_m(md):
        out = {}
        for k, v in md.items():
            out[k] = {kk: vv for kk, vv in v.items() if kk != "q_series"} if isinstance(v, dict) else v
        return out

    full_summary = {
        "a1_leakage_by_year": leak_tbl,
        "a3_implied_roe_and_selection_bias": a3_diag,
        "a4_regimes": {
            "R0_T07_Buggy": _clean_m(m_r0),
            "R1_A1A2_Fixed_ImpliedROEZ": _clean_m(m_r1),
            "R2_A1A2A3_Unselected_RawPBPE": _clean_m(m_r2),
        },
        "a4_mechanical_overlap_by_report_quarter": mech_rows,
        "a5_confidence_tier_sensitivity": a5_rows,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "t08_a_remediation_summary.json").write_text(json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTS-T08-A finished in {time.time() - t0:.1f}s")
    print("Paired R1 (Num+OOF_TFIDF - Num):", full_summary["a4_regimes"]["R1_A1A2_Fixed_ImpliedROEZ"]["paired_num_plus_tfidf_minus_num"])
    print("Paired R1 (Num+OOF_DeNum - Num):", full_summary["a4_regimes"]["R1_A1A2_Fixed_ImpliedROEZ"]["paired_num_plus_denum_minus_num"])
    print("Paired R2 (Num+OOF_TFIDF - Num):", full_summary["a4_regimes"]["R2_A1A2A3_Unselected_RawPBPE"]["paired_num_plus_tfidf_minus_num"])


if __name__ == "__main__":
    main()
