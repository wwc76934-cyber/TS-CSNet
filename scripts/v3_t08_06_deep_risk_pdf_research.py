"""TS-T08-H: Deep Risk Announcement PDF Research, Lock-Up Forensics & B0_Prime Risk Treatments (DEV 2013-2021).

Strictly locked to DEV (2013-2021; pre-2013 used only as causal novelty warmup; ZERO 2022+ data!).
Implements:
  - H1: Fine-grained 10-category risk taxonomy + causal 180d novelty (FIRST / ESCALATION / REPEAT / ROUTINE)
        + real Cninfo PDF download & PyMuPDF parsing for ~240 priority DEV risk disclosures
        + deterministic RMB monetary amount extraction & causal amount/float_mv materiality ratio
  - H2: Multi-horizon (5/10/20/60td) tail-loss, consecutive limit-down, and post-announcement
        UNSELLABLE LOCK-UP forensics (separating unavoidable lock-up loss vs avoidable post-tradable loss),
        plus Precision / Recall / PR-AUC / ROC-AUC / Brier / Calibration for tail-loss prediction
  - H3: Controlled risk treatments directly on frozen B0_Prime (B0_Prime_C_DeepEff_HardBeta) on DEV (2013-2021),
        with realistic execution locks (can_sell_open / can_buy_open), paired NW + Block-Bootstrap vs B0_Prime,
        and cost stress (15 / 20 / 30 bp)
"""

from __future__ import annotations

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

from tscs_alpha.v2.backtest import run_v2_backtest
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.evaluation.event_study import two_way_clustered_mean_inference
from tscs_alpha.v3.evaluation.metrics import newey_west_t
from tscs_alpha.v3.evaluation.protocol import (
    full_portfolio_metrics,
    paired_strategy_comparison,
)
from tscs_alpha.v3.event_risk.risk_analyzer import (
    assign_risk_novelty_causal,
    classify_risk_announcement,
    compute_causal_risk_severity,
    extract_risk_pdf_signals,
)
from tscs_alpha.v3.paths import (
    panel_13y_path,
    scores_a1_13y_path,
    t07_data_dir,
    t08_data_dir,
    t08_out_dir,
)
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn
from tscs_alpha.v3.text_data.cninfo_v2 import CninfoV2Client, parse_pdf_with_quality
from tscs_alpha.v3.text_data.pit import first_tradable_date

DEV_START = "2013-01-01"
DEV_END = "2021-12-31"


def make_b0_prime_weight_fn(scores: np.ndarray, cfg: V2ResearchConfig, custom_hook=None):
    """Exact frozen B0_Prime (B0_Prime_C_DeepEff_HardBeta) matching T07 frozen spec bit-for-bit."""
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


def _pr_roc_brier(y_true: np.ndarray, score: np.ndarray) -> Dict[str, float]:
    """Pure-NumPy Precision-Recall AUC, ROC-AUC, Brier (calibrated via rank->prob), and Top-Decile Lift."""
    m = np.isfinite(y_true) & np.isfinite(score)
    y = y_true[m].astype(np.float64)
    s = score[m].astype(np.float64)
    n = len(y)
    pos = float(y.sum())
    if n < 20 or pos < 5 or pos == n:
        return {"n": int(n), "pos": int(pos), "base_rate": float(pos / max(n, 1)),
                "roc_auc": float("nan"), "pr_auc": float("nan"), "brier_base": float("nan"),
                "precision_top10": float("nan"), "recall_top10": float("nan"), "lift_top10": float("nan")}

    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord)
    fp = np.cumsum(1.0 - y_ord)
    rec = tp / pos
    prec = tp / np.maximum(tp + fp, 1.0)
    fpr = fp / (n - pos)

    # Stepwise PR-AUC & trapezoidal ROC-AUC
    pr_auc = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))
    roc_auc = float(np.trapezoid(np.concatenate([[0.0], rec]), np.concatenate([[0.0], fpr])))

    k10 = max(1, int(round(0.10 * n)))
    p10 = float(y_ord[:k10].mean())
    r10 = float(y_ord[:k10].sum() / pos)
    base = pos / n

    # Simple monotonic isotonic-free probability mapping via quantile-capped logistic for Brier diagnostic
    s_min, s_max = float(np.min(s)), float(np.max(s))
    s_norm = (s - s_min) / max(s_max - s_min, 1e-12)
    p_hat = np.clip(base * (0.4 + 1.2 * s_norm), 0.001, 0.999)
    brier = float(np.mean((p_hat - y) ** 2))
    brier_ref = float(base * (1.0 - base))

    return {
        "n": int(n),
        "pos": int(pos),
        "base_rate": round(base, 5),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier": round(brier, 5),
        "brier_skill": round(1.0 - brier / max(brier_ref, 1e-12), 4),
        "precision_top10": round(p10, 4),
        "recall_top10": round(r10, 4),
        "lift_top10": round(p10 / max(base, 1e-12), 3),
    }


def _load_and_classify_risk_notices(norm_dir: Path) -> pd.DataFrame:
    """Load all 4 Cninfo risk-related categories strictly up to 2021-12-31 (2010-2012 warmup + 2013-2021 DEV)."""
    frames = []
    for cat in ("fxts", "tbclts", "cqdq", "bcgz"):
        p = norm_dir / f"cninfo_{cat}_2010_2025.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        df = df[df["pub_date"].astype(str) <= DEV_END].copy()
        df["source_category"] = cat
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)
    # Deterministic dedup by document_id (same notice can appear across fxts/tbclts/bcgz)
    all_df = all_df.sort_values(["published_at", "document_id"]).drop_duplicates(subset=["document_id"], keep="first").reset_index(drop=True)

    cls_rows = [classify_risk_announcement(t, c) for t, c in zip(all_df["title"], all_df["source_category"])]
    cls_df = pd.DataFrame(cls_rows)
    for col in cls_df.columns:
        all_df[col] = cls_df[col].values

    # Keep all material risks + routine abnormal trading (drop non-material typo bcgz corrections)
    all_df = all_df[all_df["primary_category"] != "OTHER_NON_MATERIAL"].copy().reset_index(drop=True)
    all_df = assign_risk_novelty_causal(all_df, lookback_days=180)
    return all_df


def _map_events_to_panel_and_lockups(
    risk_df: pd.DataFrame,
    panel,
    scores: np.ndarray,
    pipeline_mode: str = "close_only",
) -> pd.DataFrame:
    """Strictly causal PIT alignment to CSI 500 members, V2 score, market cap, lock-ups & multi-horizon returns."""
    cal = np.asarray(panel.cal_dates).astype(str)
    cal_list = cal.tolist()
    date_to_idx = {d: i for i, d in enumerate(cal_list)}
    sig_dates = np.asarray(panel.signal_dates).astype(str)
    codes = np.asarray(panel.stock_codes).astype(str)
    code_to_sid = {c: i for i, c in enumerate(codes)}

    # Build quick lookup from trading day -> latest causal panel step k (signal_date <= trading_date)
    sig_cal_idx = np.asarray(panel.signal_cal_idx, dtype=int)

    # Pre-index membership & V2 standardized score per step k
    k_member_info: Dict[int, Dict[int, Tuple[float, float, float]]] = {}
    for k in range(len(sig_dates)):
        if sig_dates[k] < "2012-12-01" or sig_dates[k] > DEV_END:
            continue
        vm = panel.valid_mask[k] & np.isfinite(scores[k])
        slots = np.where(vm)[0]
        if len(slots) < 50:
            continue
        sids = panel.member_idx[k, slots]
        sc = scores[k, slots].astype(np.float64)
        z = (sc - sc.mean()) / (sc.std() + 1e-12)
        rk = pd.Series(sc).rank(pct=True).to_numpy(dtype=np.float64)
        fmv = panel.raw_float_mv[k, slots].astype(np.float64)
        k_member_info[k] = {int(sids[j]): (float(z[j]), float(rk[j]), float(fmv[j])) for j in range(len(slots))}

    # Filter strictly to DEV announcements (2013-01-01..2021-12-31) after causal novelty already computed on 2010..2021
    dev_df = risk_df[(risk_df["pub_date"] >= DEV_START) & (risk_df["pub_date"] <= DEV_END)].copy()

    rows = []
    n_cal = len(cal_list)
    for row in dev_df.itertuples(index=False):
        sec_id = str(row.security_id)
        sid = code_to_sid.get(sec_id)
        if sid is None:
            continue
        t0_str = first_tradable_date(
            str(row.published_at), cal_list, pipeline_mode=pipeline_mode, date_only_rule="after_close"
        )
        if not t0_str or t0_str > DEV_END:
            continue
        t0 = date_to_idx.get(t0_str)
        if t0 is None or t0 < 2 or t0 >= n_cal - 2:
            continue

        # Latest strictly causal weekly step k with signal_cal_idx[k] < t0
        k_pos = int(np.searchsorted(sig_cal_idx, t0, side="left")) - 1
        if k_pos < 0 or k_pos not in k_member_info:
            continue
        mem = k_member_info[k_pos].get(sid)
        if mem is None:
            continue  # Not a CSI 500 constituent at that PIT date!
        v2_z, v2_rank_pct, float_mv_rmb = mem

        # Pre-event close & execution open
        p_pre = float(panel.hfq_close[t0 - 1, sid])
        p_open0 = float(panel.hfq_open[t0, sid])
        if not (np.isfinite(p_pre) and p_pre > 0 and np.isfinite(p_open0) and p_open0 > 0):
            continue

        # Realistic lock-up tracking: find first trading day >= t0 where can_sell_open is True!
        can_sell_0 = bool(panel.can_sell_open[t0, sid])
        t_first_sell = t0
        locked_days = 0
        while t_first_sell < min(n_cal, t0 + 30) and not bool(panel.can_sell_open[t_first_sell, sid]):
            locked_days += 1
            t_first_sell += 1
        if t_first_sell >= n_cal or not np.isfinite(panel.hfq_open[t_first_sell, sid]) or panel.hfq_open[t_first_sell, sid] <= 0:
            t_first_sell = min(t0 + locked_days, n_cal - 1)

        p_first_sell = float(panel.hfq_open[t_first_sell, sid])
        b_pre = float(panel.bench_h00905[t0 - 1])
        b_0 = float(panel.bench_h00905[t0])
        b_sell = float(panel.bench_h00905[t_first_sell])

        # Unavoidable lock-up loss: from pre-announcement close to first actually sellable open (minus benchmark)
        overnight_gap = (p_open0 / p_pre - 1.0) - (b_0 / b_pre - 1.0) if (np.isfinite(b_pre) and b_pre > 0 and np.isfinite(b_0)) else np.nan
        lockup_loss_raw = (p_first_sell / p_pre - 1.0) if (np.isfinite(p_first_sell) and p_first_sell > 0) else np.nan
        lockup_loss_ex = lockup_loss_raw - (b_sell / b_pre - 1.0) if (np.isfinite(lockup_loss_raw) and np.isfinite(b_sell) and b_pre > 0) else np.nan

        # Consecutive limit-down check in [t0, t0+5]
        consec_ld = 0
        max_consec_ld = 0
        for dt in range(t0, min(n_cal, t0 + 6)):
            c_prev = float(panel.hfq_close[dt - 1, sid])
            c_cur = float(panel.hfq_close[dt, sid])
            if np.isfinite(c_prev) and c_prev > 0 and np.isfinite(c_cur) and (c_cur / c_prev - 1.0) <= -0.095:
                consec_ld += 1
                max_consec_ld = max(max_consec_ld, consec_ld)
            else:
                consec_ld = 0

        # Multi-horizon excess returns: (a) from t0 open (ideal), (b) from t_first_sell open (actually avoidable!)
        rec: Dict[str, Any] = {
            "document_id": str(row.document_id),
            "security_id": sec_id,
            "stock_code": str(row.stock_code),
            "sid": int(sid),
            "published_at": str(row.published_at),
            "pub_date": str(row.pub_date),
            "first_tradable_at": t0_str,
            "t0": int(t0),
            "t_first_sell": int(t_first_sell),
            "source_category": str(row.source_category),
            "primary_category": str(row.primary_category),
            "is_material_risk": bool(row.is_material_risk),
            "is_routine_trading": bool(row.is_routine_trading),
            "is_progress_notice": bool(row.is_progress_notice),
            "novelty_status": str(row.novelty_status),
            "prior_material_count_180d": int(row.prior_material_count_180d),
            "title_base_weight": float(row.title_base_weight),
            "severity_rank": int(row.severity_rank),
            "title": str(row.title),
            "source_url": str(row.source_url),
            "v2_z": v2_z,
            "v2_rank_pct": v2_rank_pct,
            "is_high_v2": bool(v2_rank_pct >= 0.50),
            "float_mv_rmb": float_mv_rmb,
            "can_sell_day0": can_sell_0,
            "locked_days": int(locked_days),
            "overnight_gap_ex": float(overnight_gap),
            "lockup_loss_raw": float(lockup_loss_raw),
            "lockup_loss_ex": float(lockup_loss_ex),
            "max_consec_limit_down": int(max_consec_ld),
        }

        for h in (5, 10, 20, 60):
            # Strict DEV purge: label end <= 2021-12-31
            t_end = t0 + h
            if t_end < n_cal and cal_list[t_end] <= DEV_END:
                p_end = float(panel.hfq_open[t_end, sid])
                b_end = float(panel.bench_h00905[t_end])
                if np.isfinite(p_end) and p_end > 0 and np.isfinite(b_end) and np.isfinite(b_0) and b_0 > 0:
                    rec[f"ex_{h}d"] = float((p_end / p_open0 - 1.0) - (b_end / b_0 - 1.0))
                else:
                    rec[f"ex_{h}d"] = np.nan
            else:
                rec[f"ex_{h}d"] = np.nan

            # Actually avoidable return starting from t_first_sell open!
            ts_end = t_first_sell + h
            if ts_end < n_cal and cal_list[ts_end] <= DEV_END:
                ps_end = float(panel.hfq_open[ts_end, sid])
                bs_end = float(panel.bench_h00905[ts_end])
                if np.isfinite(ps_end) and ps_end > 0 and np.isfinite(p_first_sell) and p_first_sell > 0 and np.isfinite(bs_end) and np.isfinite(b_sell) and b_sell > 0:
                    rec[f"avoidable_ex_{h}d"] = float((ps_end / p_first_sell - 1.0) - (bs_end / b_sell - 1.0))
                else:
                    rec[f"avoidable_ex_{h}d"] = np.nan
            else:
                rec[f"avoidable_ex_{h}d"] = np.nan

        rows.append(rec)

    return pd.DataFrame(rows)


def _download_and_parse_priority_pdfs(ev_df: pd.DataFrame, max_new_downloads: int = 220) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Download & parse real Cninfo PDFs for priority DEV severe risk events + routine contrast sample."""
    pdf_dir_t08 = t08_data_dir("raw", "risk_pdfs")
    pdf_dir_t07 = t07_data_dir("raw", "cninfo_v2", "pdf")

    # Select priority target set:
    # 1) ALL high-V2 material risk events (most critical for portfolio risk!)
    # 2) Highest-severity (delisting/investigation/default/impairment/controller) novel material risks across CSI 500
    # 3) 40 routine abnormal trading notices for boilerplate verification
    mat_hv2 = ev_df[ev_df["is_material_risk"] & ev_df["is_high_v2"]].sort_values(
        ["severity_rank", "published_at"], ascending=[False, True]
    )
    mat_top = ev_df[ev_df["is_material_risk"] & (~ev_df["is_high_v2"]) & (ev_df["severity_rank"] >= 3)].sort_values(
        ["severity_rank", "published_at"], ascending=[False, True]
    )
    routine_sample = ev_df[ev_df["is_routine_trading"]].iloc[::max(1, len(ev_df[ev_df["is_routine_trading"]]) // 40)].head(40)

    selected_ids: List[str] = []
    for sub, cap in [(mat_hv2, 160), (mat_top, 100), (routine_sample, 40)]:
        for did in sub["document_id"].tolist()[:cap]:
            if did not in selected_ids:
                selected_ids.append(did)

    client = CninfoV2Client(sleep=0.22, timeout=20.0, max_retry=3)
    parsed_map: Dict[str, Dict[str, Any]] = {}
    n_cached = 0
    n_downloaded = 0
    n_failed = 0
    n_parse_ok = 0

    sub_df = ev_df[ev_df["document_id"].isin(selected_ids)].copy()
    print(f"  [H1 PDF] Target priority DEV risk PDFs: {len(sub_df)} (high-V2 material={len(mat_hv2)}, max_new_dl={max_new_downloads})", flush=True)

    for idx_r, row in enumerate(sub_df.itertuples(index=False)):
        did = str(row.document_id)
        safe_did = did.split(":")[-1].replace("/", "_").replace("\\", "_")
        code6 = str(row.stock_code).zfill(6)
        url = str(row.source_url)
        p_old = pdf_dir_t07 / code6 / f"{safe_did}.pdf"
        p_new = pdf_dir_t08 / code6 / f"{safe_did}.pdf"
        pdf_path = p_old if (p_old.exists() and p_old.stat().st_size > 100) else p_new

        if pdf_path.exists() and pdf_path.stat().st_size > 100:
            n_cached += 1
        else:
            if n_downloaded >= max_new_downloads:
                continue
            try:
                meta = client.download_pdf(url, p_new)
                if not meta["is_pdf"]:
                    n_failed += 1
                    continue
                pdf_path = p_new
                n_downloaded += 1
                if n_downloaded % 40 == 0:
                    print(f"    [H1 PDF] downloaded={n_downloaded}/{max_new_downloads}, cached={n_cached}, parse_ok={n_parse_ok}, failed={n_failed}", flush=True)
            except Exception:
                n_failed += 1
                continue

        try:
            pq = parse_pdf_with_quality(pdf_path, expected_stock_code=code6)
            sig = extract_risk_pdf_signals(pq["text"], title=str(row.title))
            if pq["parse_ok"]:
                n_parse_ok += 1
            parsed_map[did] = {
                "has_pdf": True,
                "pdf_parse_ok": bool(pq["parse_ok"]),
                "pdf_pages": int(pq["pages"]),
                "pdf_chars": int(pq["chars"]),
                "pdf_garbled_rate": float(pq["garbled_rate"]),
                "n_severe_body_hits": int(sig["n_severe_body_hits"]),
                "is_clean_boilerplate": bool(sig["is_clean_boilerplate"]),
                "n_amounts": int(sig["n_amounts"]),
                "max_amount_rmb": float(sig["max_amount_rmb"]) if np.isfinite(sig["max_amount_rmb"]) else np.nan,
                "body_investigation": bool(sig["body_investigation"]),
                "body_freeze_default": bool(sig["body_freeze_default"]),
                "body_delist": bool(sig["body_delist"]),
                "body_impairment": bool(sig["body_impairment"]),
                "evidence_quote": str(sig["evidence_quote"])[:240],
            }
        except Exception:
            n_failed += 1

    # Merge parsed PDF fields back onto full ev_df
    ev = ev_df.copy()
    ev["has_pdf"] = ev["document_id"].map(lambda d: parsed_map.get(d, {}).get("has_pdf", False))
    ev["pdf_parse_ok"] = ev["document_id"].map(lambda d: parsed_map.get(d, {}).get("pdf_parse_ok", False))
    ev["n_severe_body_hits"] = ev["document_id"].map(lambda d: parsed_map.get(d, {}).get("n_severe_body_hits", 0))
    ev["is_clean_boilerplate"] = ev["document_id"].map(lambda d: parsed_map.get(d, {}).get("is_clean_boilerplate", False))
    ev["max_amount_rmb"] = ev["document_id"].map(lambda d: parsed_map.get(d, {}).get("max_amount_rmb", np.nan))
    ev["evidence_quote"] = ev["document_id"].map(lambda d: parsed_map.get(d, {}).get("evidence_quote", ""))

    # Strictly causal financial materiality: max_amount_rmb / PIT float_mv_rmb
    ev["amount_to_mv_ratio"] = np.where(
        ev["max_amount_rmb"].notna() & ev["float_mv_rmb"].notna() & (ev["float_mv_rmb"] > 0),
        ev["max_amount_rmb"] / ev["float_mv_rmb"],
        np.nan,
    )

    # Compute title+novelty severity (available on 100% of events) and PDF-enriched severity
    ev["severity_title_novelty"] = [
        compute_causal_risk_severity(
            r.title_base_weight, r.novelty_status, has_pdf=False
        )
        for r in ev.itertuples(index=False)
    ]
    ev["severity_pdf_enriched"] = [
        compute_causal_risk_severity(
            r.title_base_weight,
            r.novelty_status,
            n_severe_body_hits=int(r.n_severe_body_hits),
            is_clean_boilerplate=bool(r.is_clean_boilerplate),
            amount_to_mv_ratio=r.amount_to_mv_ratio if np.isfinite(r.amount_to_mv_ratio) else None,
            has_pdf=bool(r.has_pdf and r.pdf_parse_ok),
        )
        for r in ev.itertuples(index=False)
    ]

    pdf_stats = {
        "target_selected": len(sub_df),
        "reused_cached": n_cached,
        "newly_downloaded": n_downloaded,
        "download_or_parse_failed": n_failed,
        "total_parsed_pdfs": len(parsed_map),
        "parse_ok_count": n_parse_ok,
        "parse_ok_rate_pct": round(100.0 * n_parse_ok / max(len(parsed_map), 1), 2),
        "pdfs_with_rmb_amount": int(ev.loc[ev["has_pdf"], "max_amount_rmb"].notna().sum()),
        "pdfs_confirmed_boilerplate": int(ev.loc[ev["has_pdf"], "is_clean_boilerplate"].sum()),
        "material_pdfs_with_severe_body": int(ev.loc[ev["has_pdf"] & ev["is_material_risk"], "n_severe_body_hits"].gt(0).sum()),
        "routine_pdfs_confirmed_boilerplate_pct": round(
            100.0 * float(ev.loc[ev["has_pdf"] & ev["is_routine_trading"], "is_clean_boilerplate"].mean())
            if (ev["has_pdf"] & ev["is_routine_trading"]).any() else 0.0, 2
        ),
    }
    return ev, pdf_stats


def _summarize_group_tail_risk(sub: pd.DataFrame, group_name: str) -> Dict[str, Any]:
    """Compute matched multi-horizon tail loss, limit-down & lock-up forensics for a risk group."""
    n = len(sub)
    if n == 0:
        return {"Group": group_name, "N_Events": 0}
    row: Dict[str, Any] = {
        "Group": group_name,
        "N_Events": int(n),
        "HighV2_Share_Pct": round(100.0 * float(sub["is_high_v2"].mean()), 2),
        "Locked_Day0_Pct": round(100.0 * float((~sub["can_sell_day0"]).mean()), 2),
        "Mean_Locked_Days": round(float(sub["locked_days"].mean()), 3),
        "Consec_LimitDown_2d_Pct": round(100.0 * float((sub["max_consec_limit_down"] >= 2).mean()), 2),
        "Overnight_Gap_Ex_Pct": round(100.0 * float(sub["overnight_gap_ex"].mean()), 3),
        "Lockup_Loss_WhenLocked_Ex_Pct": round(
            100.0 * float(sub.loc[~sub["can_sell_day0"], "lockup_loss_ex"].mean()), 3
        ) if (~sub["can_sell_day0"]).any() else 0.0,
    }
    for h in (5, 10, 20, 60):
        s_all = sub[f"ex_{h}d"].dropna()
        s_av = sub[f"avoidable_ex_{h}d"].dropna()
        row[f"Ex_{h}d_Mean_Pct"] = round(100.0 * float(s_all.mean()), 3) if len(s_all) else np.nan
        row[f"Avoidable_Ex_{h}d_Pct"] = round(100.0 * float(s_av.mean()), 3) if len(s_av) else np.nan
        if h == 20:
            # Two-way clustered SE (date x firm)
            m20 = sub["ex_20d"].notna()
            if int(m20.sum()) >= 5:
                tw = two_way_clustered_mean_inference(
                    sub.loc[m20, "ex_20d"].to_numpy(dtype=np.float64),
                    sub.loc[m20, "first_tradable_at"].to_numpy(),
                    sub.loc[m20, "security_id"].to_numpy(),
                )
                row["Ex_20d_TwoWay_t"] = round(float(tw["t"]), 3)
            else:
                row["Ex_20d_TwoWay_t"] = np.nan
            row["Tail_Loss_10pct_Rate"] = round(100.0 * float((s_all <= -0.10).mean()), 2) if len(s_all) else np.nan
            row["Tail_Loss_15pct_Rate"] = round(100.0 * float((s_all <= -0.15).mean()), 2) if len(s_all) else np.nan
            row["Tail_Loss_20pct_Rate"] = round(100.0 * float((s_all <= -0.20).mean()), 2) if len(s_all) else np.nan
            q5 = float(np.quantile(s_all, 0.05)) if len(s_all) >= 10 else np.nan
            row["CVaR5_20d_Pct"] = round(100.0 * float(s_all[s_all <= q5].mean()), 3) if np.isfinite(q5) else np.nan
            # Separate tradable Day-0 vs unlocked-after-lockup avoidable 20d return
            s_t0 = sub.loc[sub["can_sell_day0"], "avoidable_ex_20d"].dropna()
            s_lk = sub.loc[~sub["can_sell_day0"], "avoidable_ex_20d"].dropna()
            row["Avoidable_Ex20_TradableDay0_Pct"] = round(100.0 * float(s_t0.mean()), 3) if len(s_t0) else np.nan
            row["Avoidable_Ex20_AfterUnlock_Pct"] = round(100.0 * float(s_lk.mean()), 3) if len(s_lk) else np.nan
    return row


def run_b0_prime_risk_treatments_dev(panel, scores: np.ndarray, ev: pd.DataFrame, out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run controlled risk portfolio treatments strictly on frozen B0_Prime over DEV (2013-2021)."""
    dev_cfg = V2ResearchConfig(
        version_tag="T08-H-DEV",
        cache_path=panel_13y_path(),
        output_dir=out_dir,
        test_years=tuple(range(2013, 2022)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )

    # Index risk events strictly by security_id & first_tradable_at <= signal_date (100% causal!)
    cal = np.asarray(panel.cal_dates).astype(str)
    cal_to_idx = {d: i for i, d in enumerate(cal)}
    codes = np.asarray(panel.stock_codes).astype(str)

    # Pre-group by sid -> list of (t_avail_idx, is_material, is_routine, novelty, sev_title, sev_pdf)
    ev_by_sid: Dict[int, List[Tuple[int, bool, bool, str, float, float]]] = {}
    for r in ev.itertuples(index=False):
        t_av = cal_to_idx.get(str(r.first_tradable_at))
        if t_av is None:
            continue
        ev_by_sid.setdefault(int(r.sid), []).append((
            int(t_av),
            bool(r.is_material_risk),
            bool(r.is_routine_trading),
            str(r.novelty_status),
            float(r.severity_title_novelty),
            float(r.severity_pdf_enriched),
        ))

    def _make_risk_hook(mode: str, lookback_td: int = 20):
        def _hook(k, signal_date, panel_obj, slots, stock_ids, z, wb, mult, keep_mask, prev_w, state):
            d_sig = int(panel_obj.signal_cal_idx[k])
            lo_td = d_sig - int(lookback_td)
            new_mult = mult.copy()
            new_keep = keep_mask.copy()
            for j, sid_raw in enumerate(stock_ids):
                sid = int(sid_raw)
                recs = ev_by_sid.get(sid)
                if not recs:
                    continue
                # Strictly causal: only events with first_tradable_at <= signal_date (known before rebalance!)
                recent = [x for x in recs if lo_td < x[0] <= d_sig]
                if not recent:
                    continue
                is_held = prev_w.get(sid, 0.0) > 1e-8

                if mode == "title_no_new_entry":
                    if any(x[1] for x in recent) and not is_held:
                        new_keep[j] = False
                elif mode == "title_downweight50":
                    if any(x[1] for x in recent):
                        new_mult[j] *= 0.50
                elif mode == "title_exclude":
                    if any(x[1] for x in recent):
                        new_keep[j] = False
                elif mode == "pdf_severity_tiered":
                    max_sev = max(x[5] for x in recent)
                    if max_sev >= 5.0:
                        new_keep[j] = False
                    elif max_sev >= 3.2:
                        if not is_held:
                            new_keep[j] = False
                        else:
                            new_mult[j] *= 0.50
                elif mode == "novel_or_esc_exclude":
                    if any(x[1] and x[3] in ("FIRST_DISCLOSURE", "ESCALATION") for x in recent):
                        new_keep[j] = False
                elif mode == "routine_placebo_exclude":
                    if any(x[2] for x in recent) and not any(x[1] for x in recent):
                        new_keep[j] = False
            return new_mult, new_keep
        return _hook

    specs = [
        ("H_R0_B0_Prime_Base", None),
        ("H_R1_TitleMaterial_NoNewEntry", _make_risk_hook("title_no_new_entry")),
        ("H_R2_TitleMaterial_Downweight50", _make_risk_hook("title_downweight50")),
        ("H_R3_TitleMaterial_Exclude", _make_risk_hook("title_exclude")),
        ("H_R4_PDF_Severity_Tiered", _make_risk_hook("pdf_severity_tiered")),
        ("H_R5_NovelOrEsc_Exclude", _make_risk_hook("novel_or_esc_exclude")),
        ("H_R6_RoutineOnly_Placebo", _make_risk_hook("routine_placebo_exclude")),
    ]

    bt_base = run_v2_backtest("H_R0_B0_Prime_Base", panel, make_b0_prime_weight_fn(scores, dev_cfg, None), dev_cfg)
    d_dev = bt_base.dates

    rows = []
    stress_rows = []
    for name, hook in specs:
        bt = bt_base if hook is None else run_v2_backtest(name, panel, make_b0_prime_weight_fn(scores, dev_cfg, hook), dev_cfg)
        m = full_portfolio_metrics(d_dev, bt.nav, bt.bench_nav, DEV_START, DEV_END, bt.rebal_dates, bt.rebal_turnovers)
        pair = paired_strategy_comparison(d_dev, bt.nav, bt_base.nav, bt_base.bench_nav, DEV_START, DEV_END, n_boot=800)

        # Daily active tail stats (CVaR5, worst 5d active loss, active skewness)
        s_ret = pd.Series(bt.nav).pct_change().dropna().to_numpy()
        b_ret = pd.Series(bt.bench_nav).pct_change().dropna().to_numpy()
        act = s_ret - b_ret
        q05 = float(np.quantile(act, 0.05))
        cvar5 = float(act[act <= q05].mean())
        act_skew = float(pd.Series(act).skew())

        rows.append({
            "Variant": name,
            "DEV_Net_Excess_Ann": round(m["Ann_Excess_Geo"], 5),
            "DEV_IR": round(m["IR"], 4),
            "DEV_Alpha_Ann": round(m["CAPM_Alpha_Ann"], 5),
            "DEV_Beta": round(m["Beta"], 4),
            "DEV_TE": round(m["TE"], 5),
            "DEV_Rel_MaxDD": round(m["Rel_MaxDD"], 5),
            "DEV_Active_CVaR5": round(cvar5, 6),
            "DEV_Active_Skew": round(act_skew, 4),
            "DEV_Turnover_1W": round(m["Ann_OneWay_Turnover"], 4),
            "Avg_Holdings": round(float(bt.diagnostics.get("Avg_Holdings", np.nan)), 2),
            "Pair_NetDiff_Ann": round(pair["arith_diff_ann"], 5),
            "Pair_IR_Diff": round(pair["ir_diff"], 4),
            "Pair_NW_t": round(pair["arith_diff_nw_t"], 3),
            "Pair_NW_p": round(pair["arith_diff_nw_p"], 4),
            "Pair_Boot_Lo": round(pair["arith_diff_boot_lo"], 5),
            "Pair_Boot_Hi": round(pair["arith_diff_boot_hi"], 5),
        })

        # Cost stress (15bp / 20bp / 30bp one-way incremental)
        base_to = float(m["Ann_OneWay_Turnover"])
        for extra_bps in (0, 5, 15):  # ~15bp default -> 15 / 20 / 30 bp total one-way stress
            stressed_net = float(m["Ann_Excess_Geo"]) - base_to * 2.0 * (extra_bps / 1e4)
            stress_rows.append({
                "Variant": name,
                "Cost_Scenario_1W_bp": 15 + extra_bps,
                "Stressed_Net_Excess": round(stressed_net, 5),
                "Stressed_IR_Approx": round(stressed_net / max(float(m["TE"]), 1e-9), 4),
            })

    return pd.DataFrame(rows), pd.DataFrame(stress_rows)


def main() -> None:
    t0 = time.time()
    out_dir = t08_out_dir("risk_research")
    norm_dir = t07_data_dir("normalized")

    print("[1/5] Loading & classifying all DEV Cninfo risk notices (fxts/tbclts/cqdq/bcgz, 2010-2021)...", flush=True)
    risk_all = _load_and_classify_risk_notices(norm_dir)
    print(f"  Classified risk notices (2010-2021 incl. warmup): {len(risk_all)} | material={int(risk_all['is_material_risk'].sum())} | routine={int(risk_all['is_routine_trading'].sum())}", flush=True)

    print("[2/5] Aligning strictly causally to historical CSI 500 panel, V2 scores & lock-up states (DEV 2013-2021)...", flush=True)
    panel = load_v2_panel(panel_13y_path())
    scores = np.load(scores_a1_13y_path())["oos_scores"]
    ev_close = _map_events_to_panel_and_lockups(risk_all, panel, scores, pipeline_mode="close_only")
    ev_preopen = _map_events_to_panel_and_lockups(risk_all, panel, scores, pipeline_mode="pre_open_aware")
    print(f"  DEV CSI 500 risk events (close_only): {len(ev_close)} | material={int(ev_close['is_material_risk'].sum())} | routine={int(ev_close['is_routine_trading'].sum())} | high-V2 material={int((ev_close['is_material_risk'] & ev_close['is_high_v2']).sum())}", flush=True)

    print("[3/5] Downloading & parsing priority real Cninfo PDFs with PyMuPDF + extracting RMB materiality...", flush=True)
    ev_full, pdf_stats = _download_and_parse_priority_pdfs(ev_close, max_new_downloads=220)
    print("  PDF Extraction Audit:", json.dumps(pdf_stats, ensure_ascii=False), flush=True)
    ev_full.to_parquet(out_dir / "h1_dev_risk_events_full.parquet", index=False)

    # Export parsed PDF sample for inspection
    ev_full[ev_full["has_pdf"]].drop(columns=[]).to_csv(out_dir / "h1_parsed_risk_pdfs_dev.csv", index=False)

    print("[4/5] Computing H2 multi-horizon tail-loss, lock-up & predictive calibration metrics...", flush=True)
    grp_rows = []
    # Overall contrasts
    grp_specs = [
        ("ALL_CSI500_RISK_NOTICES", ev_full),
        ("MATERIAL_SEVERE_ALL", ev_full[ev_full["is_material_risk"]]),
        ("MATERIAL_SEVERE_HIGH_V2", ev_full[ev_full["is_material_risk"] & ev_full["is_high_v2"]]),
        ("ROUTINE_ABNORMAL_TRADING", ev_full[ev_full["is_routine_trading"]]),
        ("NOVELTY_FIRST_DISCLOSURE", ev_full[ev_full["is_material_risk"] & (ev_full["novelty_status"] == "FIRST_DISCLOSURE")]),
        ("NOVELTY_ESCALATION", ev_full[ev_full["is_material_risk"] & (ev_full["novelty_status"] == "ESCALATION")]),
        ("NOVELTY_REPEAT_PROGRESS", ev_full[ev_full["is_material_risk"] & (ev_full["novelty_status"] == "REPEAT_PROGRESS")]),
        ("PDF_CONFIRMED_SEVERE_BODY", ev_full[ev_full["has_pdf"] & (ev_full["n_severe_body_hits"] > 0)]),
        ("PDF_CONFIRMED_BOILERPLATE", ev_full[ev_full["has_pdf"] & ev_full["is_clean_boilerplate"]]),
        ("PDF_HIGH_MATERIALITY_GE3PCT_MV", ev_full[ev_full["amount_to_mv_ratio"].ge(0.03)]),
        ("SEVERITY_HIGH_GE5", ev_full[ev_full["severity_pdf_enriched"] >= 5.0]),
        ("SEVERITY_MED_3_TO_5", ev_full[(ev_full["severity_pdf_enriched"] >= 3.0) & (ev_full["severity_pdf_enriched"] < 5.0)]),
        ("SEVERITY_LOW_LT3", ev_full[ev_full["severity_pdf_enriched"] < 3.0]),
    ]
    for gname, gsub in grp_specs:
        grp_rows.append(_summarize_group_tail_risk(gsub, gname))

    # Category breakdown
    for cat in sorted(ev_full["primary_category"].unique()):
        grp_rows.append(_summarize_group_tail_risk(ev_full[ev_full["primary_category"] == cat], f"CAT_{cat}"))

    df_tail = pd.DataFrame(grp_rows)
    df_tail.to_csv(out_dir / "h2_tail_risk_and_lockup_forensics_dev.csv", index=False)

    # Timing sensitivity comparison (close_only vs pre_open_aware for material risks)
    timing_sens = {
        "close_only_material": _summarize_group_tail_risk(ev_close[ev_close["is_material_risk"]], "close_only_material"),
        "pre_open_aware_material": _summarize_group_tail_risk(ev_preopen[ev_preopen["is_material_risk"]], "pre_open_aware_material"),
    }

    # Predictive quality metrics (Precision/Recall/PR-AUC/ROC-AUC/Brier) for tail loss <= -15% at 20d
    m_lbl = ev_full["ex_20d"].notna()
    y_tail15 = (ev_full.loc[m_lbl, "ex_20d"].to_numpy() <= -0.15).astype(float)
    y_avoid15 = (ev_full.loc[m_lbl, "avoidable_ex_20d"].to_numpy() <= -0.15).astype(float)
    pred_eval = {
        "title_binary_vs_ex20_le_m15": _pr_roc_brier(y_tail15, ev_full.loc[m_lbl, "is_material_risk"].astype(float).to_numpy()),
        "severity_title_novelty_vs_ex20_le_m15": _pr_roc_brier(y_tail15, ev_full.loc[m_lbl, "severity_title_novelty"].to_numpy()),
        "severity_pdf_enriched_vs_ex20_le_m15": _pr_roc_brier(y_tail15, ev_full.loc[m_lbl, "severity_pdf_enriched"].to_numpy()),
        "severity_pdf_enriched_vs_avoidable_le_m15": _pr_roc_brier(y_avoid15, ev_full.loc[m_lbl, "severity_pdf_enriched"].to_numpy()),
    }

    # Calibration table by severity bin
    cal_rows = []
    bins = [(-0.1, 1.5, "0_Low_Routine"), (1.5, 3.5, "1_Mid_Low"), (3.5, 5.0, "2_Mid_High"), (5.0, 10.1, "3_High_Severe")]
    for lo, hi, lbl in bins:
        sub = ev_full[(ev_full["severity_pdf_enriched"] > lo) & (ev_full["severity_pdf_enriched"] <= hi)]
        s20 = sub["ex_20d"].dropna()
        sav20 = sub["avoidable_ex_20d"].dropna()
        cal_rows.append({
            "Severity_Bin": lbl,
            "N_Events": int(len(sub)),
            "Locked_Day0_Pct": round(100.0 * float((~sub["can_sell_day0"]).mean()), 2) if len(sub) else np.nan,
            "Mean_Ex20_Pct": round(100.0 * float(s20.mean()), 3) if len(s20) else np.nan,
            "Mean_Avoidable_Ex20_Pct": round(100.0 * float(sav20.mean()), 3) if len(sav20) else np.nan,
            "Prob_Tail15_Pct": round(100.0 * float((s20 <= -0.15).mean()), 2) if len(s20) else np.nan,
            "Prob_Avoidable_Tail15_Pct": round(100.0 * float((sav20 <= -0.15).mean()), 2) if len(sav20) else np.nan,
        })
    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(out_dir / "h2_severity_calibration_dev.csv", index=False)

    print("[5/5] Running controlled risk portfolio treatments on frozen B0_Prime (DEV 2013-2021)...", flush=True)
    df_port, df_stress = run_b0_prime_risk_treatments_dev(panel, scores, ev_full, out_dir)
    df_port.to_csv(out_dir / "h3_b0_prime_risk_treatments_dev.csv", index=False)
    df_stress.to_csv(out_dir / "h3_b0_prime_risk_cost_stress_dev.csv", index=False)

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY (ZERO 2022+ data)",
        "total_dev_csi500_risk_events": int(len(ev_full)),
        "material_events": int(ev_full["is_material_risk"].sum()),
        "routine_events": int(ev_full["is_routine_trading"].sum()),
        "pdf_audit": pdf_stats,
        "predictive_evaluation": pred_eval,
        "timing_sensitivity": timing_sens,
        "calibration_bins": cal_rows,
        "portfolio_treatments": df_port.to_dict(orient="records"),
    }
    (out_dir / "t08_h_risk_research_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    print("\n=== TS-T08-H2 Tail-Risk & Lock-Up Snapshot (DEV 2013-2021) ===")
    cols_show = ["Group", "N_Events", "Locked_Day0_Pct", "Lockup_Loss_WhenLocked_Ex_Pct", "Ex_20d_Mean_Pct", "Avoidable_Ex_20d_Pct", "Tail_Loss_15pct_Rate"]
    print(df_tail.head(13)[cols_show].to_string(index=False))
    print("\n=== TS-T08-H3 Controlled Risk Treatments on Frozen B0_Prime (DEV 2013-2021) ===")
    print(df_port[["Variant", "DEV_Net_Excess_Ann", "DEV_IR", "DEV_Rel_MaxDD", "DEV_Active_CVaR5", "DEV_Turnover_1W", "Pair_IR_Diff", "Pair_NW_t", "Pair_NW_p"]].to_string(index=False))
    print(f"\nTS-T08-H completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
