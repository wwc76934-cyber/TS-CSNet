"""TS-T07 A4 + E5/E6 + F4 (H3 Risk Events):
  1. Rebuilds deterministic forecast version chains (original -> rev1 -> rev2 -> final) across
     both the 48-stock T06 sample AND the full 1,710-stock CSI 500 historical universe.
  2. Downloads & parses a stratified audit set of real Cninfo PDFs (~180 docs across yjyg originals,
     yjyg revisions, fxts, tbclts, bcgz) with PyMuPDF and computes full E6 quality metrics.
  3. Re-verifies A4 Eastmoney original-vs-revision retention using exact (security_id, report_period)
     chains + body reference extraction (replacing T06's buggy 200-day blind lookback).
  4. Persists PIT event/feature tables into data/text_t07/event/ & feature/ and tests PITTextEventStore.
  5. Runs F4 H3 Risk Event Research STRICTLY on DEV (2013-2021, label_end <= 2021-12-31).

Outputs:
  * outputs/v3_research/t07/audit_fixes/a4_version_chain_remediation.json
  * outputs/v3_research/t07/text_data/e5_version_chains_summary.csv
  * outputs/v3_research/t07/text_data/e6_pdf_quality_audit.csv & summary.json
  * outputs/v3_research/t07/event_study/f4_h3_risk_events_dev.csv & summary.json
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v2 import V2ResearchConfig, get_oos_rebalance_indices_v2, load_v2_panel, run_v2_backtest
from tscs_alpha.v2.portfolio import compute_base_weights
from tscs_alpha.v3.evaluation.event_study import summarize_event_window_all_estimands
from tscs_alpha.v3.evaluation.metrics import newey_west_t
from tscs_alpha.v3.evaluation.protocol import (
    append_experiment_ledger,
    full_portfolio_metrics,
    paired_strategy_comparison,
)
from tscs_alpha.v3.paths import (
    panel_13y_path,
    scores_a1_13y_path,
    t06_raw_text_dir,
    t07_data_dir,
    t07_out_dir,
)
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn
from tscs_alpha.v3.text_data.cninfo_v2 import CninfoV2Client, parse_pdf_with_quality
from tscs_alpha.v3.text_data.pit import available_signal_date, first_tradable_date, label_end_date
from tscs_alpha.v3.text_data.pit_store import PITTextEventStore
from tscs_alpha.v3.text_data.versioning import (
    build_version_chains,
    cross_check_eastmoney_against_cninfo_chains,
)
from tscs_alpha.v3.text_features.earnings_quality import classify_change_reason_lexicon

DEV_START = "2013-01-01"
DEV_END = "2021-12-31"
ALL_DEV_MONTHS = [f"{y}-{m:02d}" for y in range(2013, 2022) for m in range(1, 13)]
SEVERE_RISK_RE = re.compile(
    r"(退市风险|暂停上市|终止上市|风险警示|\*ST|ST|立案调查|行政处罚|监管措施|警示函|重大诉讼|重大仲裁|"
    r"违规担保|资金占用|债务违约|资产冻结|银行账户被冻结|商誉减值|大额减值|重大风险提示)"
)


def download_and_audit_pdfs(cn_docs: pd.DataFrame, out_text_dir: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """E6: Download & parse stratified real Cninfo PDFs (including revisions for A4 body reference extraction!)."""
    pdf_raw_dir = t07_data_dir("raw", "cninfo_v2", "pdf")
    pdf_txt_dir = t07_data_dir("normalized", "cninfo_pdf_text")
    # Reuse any already parsed T06 texts if present
    text_map: Dict[str, str] = {}
    t06_txt_root = t06_raw_text_dir() / "normalized" / "cninfo_text"
    if t06_txt_root.exists():
        for f in t06_txt_root.glob("*/*.txt"):
            text_map[f"cninfo:{f.stem}"] = f.read_text(encoding="utf-8")

    valid_pdf = cn_docs[cn_docs["source_url"].fillna("").str.lower().str.endswith(".pdf")].copy()
    valid_pdf["year"] = valid_pdf["published_at"].astype(str).str[:4]

    # Stratified sample across eras (2010-2014, 2015-2019, 2020-2025) & categories:
    # prioritize forecast revisions (for A4 body reference parsing!), forecast originals, fxts, tbclts, bcgz
    picks = []
    # 1. Up to 60 forecast revisions (preferring T06 48-stock sample first + full universe stratified)
    rev_pool = valid_pdf[(valid_pdf["source_category"] == "yjyg") & (valid_pdf["title"].str.contains("修正", na=False))]
    picks.append(rev_pool.sample(n=min(60, len(rev_pool)), random_state=20261225))
    # 2. 60 forecast originals stratified across years
    orig_pool = valid_pdf[(valid_pdf["source_category"] == "yjyg") & (~valid_pdf["title"].str.contains("修正|快报", na=False))]
    if len(orig_pool):
        op = orig_pool.sample(frac=1.0, random_state=42)
        op["_r"] = op.groupby("year").cumcount()
        picks.append(op.sort_values(["_r", "year"]).head(60))
    # 3. 35 fxts, 20 tbclts, 20 bcgz
    for ck, q in (("fxts", 35), ("tbclts", 20), ("bcgz", 20)):
        pool = valid_pdf[valid_pdf["source_category"] == ck]
        if len(pool):
            p2 = pool.sample(frac=1.0, random_state=102)
            p2["_r"] = p2.groupby("year").cumcount()
            picks.append(p2.sort_values(["_r", "year"]).head(q))

    sel = pd.concat(picks, ignore_index=True).drop_duplicates(subset=["document_id"]).reset_index(drop=True)
    print(f"  Selected {len(sel)} stratified PDFs for E6 quality audit & A4 body reference extraction...", flush=True)

    cli = CninfoV2Client(sleep=0.25, timeout=25.0, max_retry=4)
    q_rows = []
    for idx_r, r in sel.iterrows():
        did = str(r["document_id"])
        ann_id = did.split(":", 1)[1] if ":" in did else did
        c6 = str(r["stock_code"]).zfill(6)
        pdf_path = pdf_raw_dir / c6 / f"{ann_id}.pdf"
        txt_path = pdf_txt_dir / c6 / f"{ann_id}.txt"
        rec: Dict[str, Any] = {
            "document_id": did,
            "security_id": str(r["security_id"]),
            "stock_code": c6,
            "source_category": str(r["source_category"]),
            "title": str(r["title"]),
            "published_at": str(r["published_at"]),
            "year": str(r["year"]),
            "era": "2010_2014" if str(r["year"]) <= "2014" else ("2015_2019" if str(r["year"]) <= "2019" else "2020_2025"),
        }
        try:
            dl = cli.download_pdf(str(r["source_url"]), pdf_path)
            rec["bytes"] = dl["bytes"]
            rec["is_pdf"] = dl["is_pdf"]
            rec["pdf_sha256"] = dl["sha256"]
            if not dl["is_pdf"]:
                rec["parse_ok"] = False
                rec["error"] = "not_pdf_magic_bytes"
            else:
                parsed = parse_pdf_with_quality(pdf_path, expected_stock_code=c6)
                txt = parsed.pop("text")
                txt_path.parent.mkdir(parents=True, exist_ok=True)
                txt_path.write_text(txt, encoding="utf-8")
                text_map[did] = txt
                rec.update(parsed)
                rec["error"] = ""
        except Exception as e:
            rec["parse_ok"] = False
            rec["error"] = f"{type(e).__name__}: {str(e)[:150]}"
        q_rows.append(rec)
        if (idx_r + 1) % 40 == 0:
            print(f"    PDF audit progress: {idx_r + 1}/{len(sel)}", flush=True)

    q_df = pd.DataFrame(q_rows)
    q_df.to_csv(out_text_dir / "e6_pdf_quality_audit.csv", index=False)

    ok_mask = q_df["parse_ok"].fillna(False).astype(bool)
    yj_ok = q_df[ok_mask & (q_df["source_category"] == "yjyg")]
    summary = {
        "n_selected": int(len(q_df)),
        "n_downloaded_valid_pdf": int(q_df.get("is_pdf", pd.Series(dtype=bool)).fillna(False).sum()),
        "n_parse_ok": int(ok_mask.sum()),
        "parse_success_rate": round(float(ok_mask.mean()), 4) if len(q_df) else 0.0,
        "empty_text_rate": round(float(q_df.get("is_empty", pd.Series(dtype=bool)).fillna(True).mean()), 4) if len(q_df) else 0.0,
        "mean_garbled_rate": round(float(q_df.loc[ok_mask, "garbled_rate"].mean()), 6) if ok_mask.any() else None,
        "stock_code_first2_pages_rate": round(float(q_df.loc[ok_mask, "code_on_first_2_pages"].mean()), 4) if ok_mask.any() else None,
        "yjyg_reason_section_extracted_rate": round(float(yj_ok["has_reason_section"].mean()), 4) if len(yj_ok) else None,
        "yjyg_mentions_non_recurring_rate": round(float(yj_ok["mentions_non_recurring"].mean()), 4) if len(yj_ok) else None,
        "by_era": q_df.groupby("era").agg(
            n=("document_id", "size"),
            parse_ok_rate=("parse_ok", lambda s: round(float(s.fillna(False).mean()), 4)),
            median_chars=("chars", "median"),
            median_pages=("pages", "median"),
        ).to_dict(orient="index"),
        "by_category": q_df.groupby("source_category").agg(
            n=("document_id", "size"),
            parse_ok_rate=("parse_ok", lambda s: round(float(s.fillna(False).mean()), 4)),
            median_chars=("chars", "median"),
        ).to_dict(orient="index"),
    }
    (out_text_dir / "e6_pdf_quality_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return q_df, text_map


def run_f4_h3_risk_events(panel, scores: np.ndarray, cn_risk_docs: pd.DataFrame, cfg: V2ResearchConfig, out_ev: Path) -> Dict[str, Any]:
    """F4: H3 Risk Event Research STRICTLY on DEV (2013-2021, label_end <= 2021-12-31)."""
    print("\n[4/4] F4: Running H3 Risk Event Research strictly on DEV (2013-2021)...", flush=True)
    cal = np.asarray(panel.cal_dates).astype(str)
    cal_list = list(cal)
    cal_idx = {d: i for i, d in enumerate(cal)}
    codes = np.asarray(panel.stock_codes).astype(str)
    code6_to_col = {c.split(".")[1]: i for i, c in enumerate(codes)}
    sig = np.asarray(panel.signal_dates).astype(str)
    O = panel.hfq_open.astype(np.float64)

    # Filter strictly to DEV announcements with severe risk titles or tbclts / fxts category
    risk = cn_risk_docs.copy()
    risk["pub_date"] = risk["published_at"].astype(str).str[:10]
    risk = risk[(risk["pub_date"] >= DEV_START) & (risk["pub_date"] <= DEV_END)].copy()
    risk["is_severe_title"] = risk["title"].fillna("").str.contains(SEVERE_RISK_RE)
    risk["is_risk_event"] = (risk["source_category"].isin(["tbclts"])) | (
        risk["source_category"].isin(["fxts", "cqdq", "bcgz"]) & risk["is_severe_title"]
    )
    risk = risk[risk["is_risk_event"]].sort_values(["published_at", "document_id"]).drop_duplicates(subset=["document_id"])
    print(f"  Severe risk disclosures in DEV 2013-2021: {len(risk)} across {risk['security_id'].nunique()} stocks", flush=True)

    # 1. Event-level tail-loss / volatility / lock-risk test on high-V2 vs all CSI 500 stocks
    dev_cfg = replace(cfg, test_years=tuple(range(2013, 2022)))
    rebal_dev = get_oos_rebalance_indices_v2(panel, dev_cfg)
    risk_by_code = {c: g for c, g in risk.groupby("stock_code")}
    risk_map_by_k: Dict[int, set[int]] = {}

    panel_rows = []
    for k in rebal_dev:
        k = int(k)
        if str(panel.label_end_dates[k]) > DEV_END:
            continue
        vm = panel.valid_mask[k] & panel.label_valid[k] & np.isfinite(scores[k])
        slots = np.where(vm)[0]
        if len(slots) < 100:
            continue
        sids = panel.member_idx[k, slots]
        d_sig = sig[k]
        lo = cal[max(0, int(panel.signal_cal_idx[k]) - 20)]  # trailing 20 trading days
        e0 = int(panel.exec_cal_idx[k])
        e20 = min(e0 + 20, O.shape[0] - 1)
        end20 = str(cal[e20])
        if end20 > DEV_END:
            continue

        s = scores[k, slots].astype(np.float64)
        z = (s - s.mean()) / (s.std() + 1e-12)
        cut50 = float(np.percentile(z, 50.0))
        p0 = O[e0, sids].astype(np.float64)
        p20 = O[e20, sids].astype(np.float64)
        r20 = np.where((p0 > 0) & (p20 > 0), p20 / np.where(p0 > 0, p0, 1.0) - 1.0, np.nan)
        ew20 = float(np.nanmean(r20))
        ex20 = r20 - ew20

        # Future 20d realized volatility & unsellable days count
        flagged_sids = set()
        for j, sid in enumerate(sids):
            c6 = codes[sid].split(".")[1]
            g = risk_by_code.get(c6)
            has_risk = False
            if g is not None:
                sub_g = g[(g["pub_date"] > lo) & (g["pub_date"] <= d_sig)]
                if len(sub_g) > 0:
                    has_risk = True
                    flagged_sids.add(int(sid))
            if np.isfinite(ex20[j]):
                # Future 20d stock vol & lock days
                px_win = panel.hfq_close[e0 : e20 + 1, sid].astype(np.float64)
                dr = np.where((px_win[:-1] > 0) & (px_win[1:] > 0), px_win[1:] / np.where(px_win[:-1] > 0, px_win[:-1], 1.0) - 1.0, np.nan)
                fvol = float(np.nanstd(dr, ddof=1) * np.sqrt(242.0)) if np.isfinite(dr).sum() >= 5 else np.nan
                lock_frac = float(np.mean(~panel.can_sell_open[e0 : e20 + 1, sid]))
                panel_rows.append({
                    "date": d_sig, "month": d_sig[:7], "i0": e0, "code": c6,
                    "high_v2": bool(z[j] > cut50), "has_risk_20d": has_risk,
                    "ex20": float(ex20[j]), "tail_loss_15pct": float(ex20[j] <= -0.15),
                    "tail_loss_10pct": float(ex20[j] <= -0.10), "fwd_vol20": fvol, "lock_frac20": lock_frac,
                })
        risk_map_by_k[k] = flagged_sids

    pdf_r = pd.DataFrame(panel_rows)
    high = pdf_r[pdf_r["high_v2"]]
    h_risk = high[high["has_risk_20d"]]
    h_clean = high[~high["has_risk_20d"]]
    tail_stats = {
        "n_high_v2_stock_periods": int(len(high)),
        "n_high_v2_with_risk_20d": int(len(h_risk)),
        "risk_rate_in_high_v2_pct": round(100.0 * len(h_risk) / max(len(high), 1), 3),
        "mean_ex20_risk": float(h_risk["ex20"].mean()) if len(h_risk) else np.nan,
        "mean_ex20_clean": float(h_clean["ex20"].mean()) if len(h_clean) else np.nan,
        "tail_loss_15pct_prob_risk": float(h_risk["tail_loss_15pct"].mean()) if len(h_risk) else np.nan,
        "tail_loss_15pct_prob_clean": float(h_clean["tail_loss_15pct"].mean()) if len(h_clean) else np.nan,
        "tail_loss_15pct_diff_pp": float((h_risk["tail_loss_15pct"].mean() - h_clean["tail_loss_15pct"].mean()) * 100.0) if len(h_risk) else np.nan,
        "tail_loss_10pct_diff_pp": float((h_risk["tail_loss_10pct"].mean() - h_clean["tail_loss_10pct"].mean()) * 100.0) if len(h_risk) else np.nan,
        "fwd_vol20_risk": float(h_risk["fwd_vol20"].mean()) if len(h_risk) else np.nan,
        "fwd_vol20_clean": float(h_clean["fwd_vol20"].mean()) if len(h_clean) else np.nan,
        "unsellable_lock_rate_risk_pct": float(h_risk["lock_frac20"].mean() * 100.0) if len(h_risk) else np.nan,
        "unsellable_lock_rate_clean_pct": float(h_clean["lock_frac20"].mean() * 100.0) if len(h_clean) else np.nan,
    }
    if len(h_risk) >= 20:
        st_r = summarize_event_window_all_estimands(h_risk, "ex20", 20, ALL_DEV_MONTHS)
        tail_stats["risk_ex20_t_twoway"] = st_r.get("event_t_twoway", np.nan)
        tail_stats["risk_ex20_t_datehac"] = st_r.get("event_t_date_hac", np.nan)

    # 2. Portfolio treatments on DEV (2013-2021)
    def _make_risk_hook(mode: str):
        def _hook(k, signal_date, p, slots, stock_ids, z, wb, mult, keep_mask, prev_w, state):
            flagged = risk_map_by_k.get(int(k), set())
            if not flagged:
                return mult, keep_mask
            nm, nk = mult.copy(), keep_mask.copy()
            for i, s in enumerate(stock_ids):
                if int(s) not in flagged:
                    continue
                if mode == "downweight_50":
                    nm[i] *= 0.5
                elif mode == "no_new_entry":
                    if prev_w.get(int(s), 0.0) <= 1e-8:
                        nk[i] = False
                elif mode == "exclude":
                    nk[i] = False
            return nm, nk
        return _hook

    bt_base = run_v2_backtest("H3_NoFilter", panel, make_t07_portfolio_weight_fn(scores, dev_cfg), dev_cfg)
    d_dev = np.asarray(bt_base.dates).astype(str)
    port_rows = []
    for name, hook in [
        ("H3_NoFilter", None),
        ("H3_Downweight50", _make_risk_hook("downweight_50")),
        ("H3_NoNewEntry", _make_risk_hook("no_new_entry")),
        ("H3_Exclude", _make_risk_hook("exclude")),
    ]:
        bt = bt_base if hook is None else run_v2_backtest(name, panel, make_t07_portfolio_weight_fn(scores, dev_cfg, custom_hook=hook), dev_cfg)
        m = full_portfolio_metrics(d_dev, bt.nav, bt.bench_nav, DEV_START, DEV_END, bt.rebal_dates, bt.rebal_turnovers)
        p_cmp = paired_strategy_comparison(d_dev, bt.nav, bt_base.nav, bt_base.bench_nav, DEV_START, DEV_END, n_boot=800)
        port_rows.append({
            "Variant": name,
            "DEV_Net_Excess": m["Ann_Excess_Geo"], "DEV_IR": m["IR"], "DEV_RelDD": m["Rel_MaxDD"],
            "DEV_Active_CVaR5": m["Active_Daily_CVaR_5pct"], "DEV_Turnover": m["Ann_OneWay_Turnover"],
            "Pair_NetDiff_vs_Base": p_cmp["arith_diff_ann"], "Pair_IR_Diff": p_cmp["ir_diff"], "Pair_NW_t": p_cmp["arith_diff_nw_t"],
        })
    pd.DataFrame(port_rows).to_csv(out_ev / "f4_h3_risk_portfolio_dev.csv", index=False)
    res_h3 = {"tail_risk_analysis_dev": tail_stats, "portfolio_treatments_dev": port_rows}
    (out_ev / "f4_h3_summary_dev.json").write_text(json.dumps(res_h3, ensure_ascii=False, indent=2), encoding="utf-8")
    print("  H3 Tail Risk Stats (High-V2 stocks, DEV 2013-2021):", json.dumps(tail_stats, indent=2))
    print(pd.DataFrame(port_rows).round(4).to_string(index=False))
    return res_h3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-pdf-a4", action="store_true", help="Skip stages 1-3 if PDFs/chains/features already persisted")
    args = ap.parse_args()
    t0 = time.time()
    norm_dir = t07_data_dir("normalized")
    evt_dir = t07_data_dir("event")
    feat_dir = t07_data_dir("feature")
    out_audit = t07_out_dir("audit_fixes")
    out_text = t07_out_dir("text_data")
    out_ev = t07_out_dir("event_study")

    # Load Cninfo P0 normalized files (2010-2025 isolated from 2026)
    p0_frames_hist = []
    for ck in ("yjyg", "fxts", "bcgz", "cqdq", "tbclts"):
        p = norm_dir / f"cninfo_{ck}_2010_2025.parquet"
        if p.exists():
            p0_frames_hist.append(pd.read_parquet(p))
    if not p0_frames_hist:
        raise FileNotFoundError("Cninfo P0 normalized parquets not yet available!")
    cn_all_hist = pd.concat(p0_frames_hist, ignore_index=True)

    em_hist = pd.read_parquet(norm_dir / "eastmoney_forecasts_004_2010_2025.parquet")
    panel = load_v2_panel(panel_13y_path())
    cal_list = list(np.asarray(panel.cal_dates).astype(str))

    if not args.skip_pdf_a4:
        # 1. E6 PDF download & quality audit (gives us real revision PDF bodies for A4 too!)
        print("[1/4] E6: Downloading & parsing stratified real Cninfo PDFs with PyMuPDF...", flush=True)
        _, text_map = download_and_audit_pdfs(cn_all_hist, out_text)

        # 2. A4 Version Chain Reconstruction on BOTH T06 48-stock sample AND full 1,710-stock universe!
        print("\n[2/4] A4: Rebuilding deterministic forecast version chains & re-verifying Eastmoney original retention...", flush=True)

        # Full-universe Cninfo yjyg + bcgz forecast chains
        yj_full = cn_all_hist[cn_all_hist["source_category"].isin(["yjyg", "bcgz"])].copy()
        chains_full = build_version_chains(yj_full, text_map=text_map)
        chains_full["available_at"] = chains_full["published_at"].map(
            lambda ts: (available_signal_date(str(ts), cal_list) or "") + " 15:00:00"
        )
        chains_full["first_tradable_at"] = chains_full["published_at"].map(
            lambda ts: (first_tradable_date(str(ts), cal_list) or "") + " 09:30:00"
        )
        chains_full.to_parquet(evt_dir / "forecast_version_chains_2010_2025.parquet", index=False)

        # Cross-check Eastmoney against full-universe verified chains
        cc_full = cross_check_eastmoney_against_cninfo_chains(chains_full, em_hist)
        cc_full.to_csv(out_audit / "a4_full_universe_revision_crosscheck.csv", index=False)

        # Also cross-check on exact T06 48-stock sample for direct Before-vs-After comparison!
        t06_sample_csv = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "text_data" / "c3_sample_stocks.csv"
        sample48 = set(pd.read_csv(t06_sample_csv)["code"].astype(str)) if t06_sample_csv.exists() else set()
        cc_48 = cc_full[cc_full["security_id"].isin(sample48)] if sample48 else pd.DataFrame()

        def _summarize_cc(df_c: pd.DataFrame) -> Dict[str, Any]:
            if df_c.empty:
                return {"total_revision_filings": 0}
            conf_pairs = df_c[df_c["match_confidence"].isin(["CONFIRMED_MATCH", "HIGH_CONFIDENCE_CANDIDATE"])]
            return {
                "total_revision_filings": int(len(df_c)),
                "match_confidence_counts": df_c["match_confidence"].value_counts().to_dict(),
                "confirmed_or_high_conf_pairs": int(len(conf_pairs)),
                "among_confirmed_pairs_em_has_original_rate": round(float(conf_pairs["em_has_original_date"].dropna().mean()), 4) if len(conf_pairs) else None,
                "among_confirmed_pairs_em_has_revision_rate": round(float(conf_pairs["em_has_revision_date"].dropna().mean()), 4) if len(conf_pairs) else None,
                "among_confirmed_pairs_em_has_both_rate": round(float((conf_pairs["em_has_original_date"].fillna(False) & conf_pairs["em_has_revision_date"].fillna(False)).mean()), 4) if len(conf_pairs) else None,
                "among_confirmed_pairs_em_missing_original_rate": round(float(1.0 - conf_pairs["em_has_original_date"].dropna().mean()), 4) if len(conf_pairs) else None,
            }

        fc_chains_only = chains_full[chains_full["document_family"] == "forecast"]
        a4_report = {
            "audit_item": "T07-A4",
            "t06_buggy_baseline": {
                "method": "blind 200-day lookback without report_period matching (matched Q3 revisions to H1 originals!)",
                "pairs_reported": 26,
                "em_keeps_original_date_reported": 0.3077,
                "em_missing_original_reported": 0.6923,
            },
            "t07_sample48_reverified": _summarize_cc(cc_48),
            "t07_full_universe_reverified": _summarize_cc(cc_full),
            "full_forecast_chain_status_counts": fc_chains_only["revision_status"].value_counts().to_dict(),
            "full_forecast_match_confidence_counts": fc_chains_only["match_confidence"].value_counts().to_dict(),
            "report_period_parse_rate_among_forecasts": round(float(fc_chains_only["report_period"].notna().mean()), 4),
        }
        (out_audit / "a4_version_chain_remediation.json").write_text(json.dumps(a4_report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("  A4 Remediation Summary:")
        print(json.dumps(a4_report, ensure_ascii=False, indent=2))

        # 3. Persist Feature layer parquet for PITTextEventStore (strictly 2010-2025)
        print("\n[3/4] Persisting Feature layer parquet for PITTextEventStore...", flush=True)
        lex_list = [classify_change_reason_lexicon(t) for t in em_hist["change_reason"].tolist()]
        lex_df = pd.DataFrame(lex_list)
        feat_df = pd.concat([
            em_hist[["document_id", "security_id", "stock_code", "published_at", "notice_date", "report_period",
                     "predict_type", "amp_mid", "content_hash"]].reset_index(drop=True),
            lex_df[["text_status", "driver_regime", "quality_lexicon_score", "n_sustainable_hits", "n_one_off_hits", "matched_labels"]],
        ], axis=1)
        feat_df["event_id"] = "evt:" + feat_df["security_id"] + ":forecast:" + feat_df["report_period"]
        feat_df["available_at"] = feat_df["published_at"].map(
            lambda ts: (available_signal_date(str(ts), cal_list) or "") + " 15:00:00"
        )
        feat_df.to_parquet(feat_dir / "text_features_2010_2025.parquet", index=False)

        # Yearly Cninfo P0 coverage report (E5)
        cn_all_hist["year"] = cn_all_hist["published_at"].astype(str).str[:4]
        yr_cov = cn_all_hist.groupby(["year", "source_category"]).size().unstack(fill_value=0).reset_index()
        yr_cov.to_csv(out_text / "e5_cninfo_p0_yearly_coverage_2010_2025.csv", index=False)
    else:
        # Ensure yearly coverage csv exists
        if not (out_text / "e5_cninfo_p0_yearly_coverage_2010_2025.csv").exists():
            cn_all_hist["year"] = cn_all_hist["published_at"].astype(str).str[:4]
            yr_cov = cn_all_hist.groupby(["year", "source_category"]).size().unstack(fill_value=0).reset_index()
            yr_cov.to_csv(out_text / "e5_cninfo_p0_yearly_coverage_2010_2025.csv", index=False)

    # 3b. Live PITTextEventStore verification on persisted parquets (E7)
    store = PITTextEventStore.from_data_dir(t07_data_dir(), trading_days=cal_list)
    sample_sec = str(em_hist["security_id"].value_counts().index[0])
    q_docs = store.get_documents_asof("2018-06-30", security_ids=[sample_sec])
    q_evts = store.get_events_asof("2018-06-30", security_ids=[sample_sec])
    q_fc = store.get_latest_forecast_asof("2018-06-30", security_id=sample_sec)
    q_feat = store.get_text_features_asof("2018-06-30", security_ids=[sample_sec], lookback_calendar_days=180)
    # Verify NO post-asof leakage on real persisted store!
    leak_docs = int((q_docs["published_at"].astype(str).str[:10] > "2018-06-30").sum()) if len(q_docs) else 0
    leak_evts = int((q_evts["published_at"].astype(str).str[:10] > "2018-06-30").sum()) if len(q_evts) else 0
    fc_rec = q_fc.get("record") or {}
    leak_fc = 1 if (fc_rec and str(fc_rec.get("notice_date", ""))[:10] > "2018-06-30") else 0
    pit_live = {
        "sample_security_id": sample_sec,
        "asof": "2018-06-30",
        "docs_table_rows_total": int(len(store.documents)),
        "events_table_rows_total": int(len(store.events)),
        "forecasts_table_rows_total": int(len(store.forecasts)),
        "features_table_rows_total": int(len(store.features)),
        "query_docs_returned": int(len(q_docs)),
        "query_events_returned": int(len(q_evts)),
        "query_latest_forecast_status": q_fc.get("status"),
        "query_latest_forecast_notice_date": str(fc_rec.get("notice_date", ""))[:10],
        "query_features_returned": int(len(q_feat)),
        "post_asof_leakage_count": leak_docs + leak_evts + leak_fc,
        "passed": (leak_docs + leak_evts + leak_fc) == 0 and len(store.documents) > 0 and len(store.forecasts) > 0,
    }
    (out_text / "e7_pit_store_live_verification.json").write_text(json.dumps(pit_live, ensure_ascii=False, indent=2), encoding="utf-8")
    print("  E7 PITTextEventStore live verification:", json.dumps(pit_live, ensure_ascii=False))

    # 4. Run F4 H3 Risk Events (strictly DEV 2013-2021!)
    scores = np.load(scores_a1_13y_path())["oos_scores"]
    cfg = V2ResearchConfig(
        version_tag="T07-H3",
        cache_path=panel_13y_path(),
        output_dir=out_ev,
        test_years=tuple(range(2013, 2022)),
    )
    run_f4_h3_risk_events(panel, scores, cn_all_hist, cfg, out_ev)
    print(f"\nA4 + E6 + H3 finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
