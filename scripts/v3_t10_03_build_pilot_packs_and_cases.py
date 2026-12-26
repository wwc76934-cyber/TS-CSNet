"""TS-T10-C/E/F: Build Strictly PIT DEV Pilot A/B/C Datasets, Financial/Return Labels, Colab Bundle & Case Studies.

Inputs (from TS-T10-B `v3_t10_02_audit_text_sources_and_collect_dev.py`):
  - `data/text_t10/corpus/dev_ir_records_parsed.jsonl`
  - `data/text_t10/corpus/dev_mda_yoy_pairs_parsed.jsonl`
  - `data/text_t10/corpus/dev_operating_events_parsed.jsonl`
  - `data/text_t10/index/s1_cninfo_ir_relation_2013_2021.parquet`
  - `data/fundamentals_t08/research/pit_quarterly_operators_2009_2026.parquet`
  - `outputs/v2_research/b_extended/panel_extended_2009_2025.npz`
  - `outputs/v2_research/t04b_v2_upgrade/res_label_oos_scores_13y.npz`

Outputs:
  1. `data/text_t10/pilots/pilot_a_ir_master_dev.parquet` (full PIT B0 + true F1/F2 financial labels + DEV-capped returns)
  2. `data/text_t10/pilots/pilot_b_ir_hist_master_dev.parquet` (subset with strictly PIT prior same-firm IR context)
  3. `data/text_t10/pilots/pilot_c_mda_master_dev.parquet` (balanced SSE+SZSE YoY MD&A pairs with PIT B0 + F1/F2 + returns)
  4. `data/text_t10/colab_upload_dev/` + `t10_colab_pilot_bundle.tar.gz` (STRICTLY DEV-only, ZERO labels/returns, SHA-256 verified!)
  5. `outputs/v3_research/t10/pilots/t10_blind_human_review_50.csv` (50-doc blind human audit worksheet)
  6. `outputs/v3_research/t10/pilots/t10_case_study_candidates.json` (6 real, verified DEV case studies)
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.paths import (
    panel_13y_path,
    scores_a1_13y_path,
    t08_fundamentals_dir,
    t10_colab_upload_dev_dir,
    t10_data_dir,
    t10_out_dir,
)
from tscs_alpha.v3.text_sources.pilot_schemas import build_verified_t10_contamination_transform

DEV_END = "2021-12-31"
FORBIDDEN_COLAB_PREFIXES = ("post_ex_", "f1_", "f2_", "label_", "next_q_", "ret_", "drift_p")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_ir_qa_focused_excerpt(clean_text: str, max_chars: int = 2800) -> str:
    """Keep substantive Q&A / management commentary instead of wasting tokens on cover tables."""
    txt = str(clean_text or "").strip()
    if len(txt) <= max_chars:
        return txt
    # Find start of main Q&A / activity body
    anchors = [
        r"投资者关系活动主要内容介绍",
        r"主要内容介绍",
        r"交流主要内容",
        r"问答环节",
        r"一、\s*(?:公司|介绍|基本情况|问答)",
        r"(?:Q\s*1|问\s*1|问题\s*[1一])[:：\.、]",
    ]
    start_pos = 0
    for pat in anchors:
        m = re.search(pat, txt[:1500])
        if m:
            start_pos = max(0, m.start() - 40)
            break
    body = txt[start_pos:]
    if len(body) <= max_chars:
        return body
    # Keep first 72% + tail 28% so late Q&A turns & closing guidance are preserved!
    head_n = int(max_chars * 0.72)
    tail_n = max_chars - head_n - 20
    return body[:head_n].rstrip() + "\n...[中间节选]...\n" + body[-tail_n:].lstrip()


def _build_pit_financial_lookup(fund_path: Path) -> Dict[str, pd.DataFrame]:
    df = pd.read_parquet(fund_path)
    df["security_id"] = df["security_id"].astype(str)
    df["report_period"] = df["report_period"].astype(str).str[:10]
    df["first_available_date"] = df["first_available_date"].astype(str).str[:10]
    df = df[df["first_available_date"].str.len() == 10].copy()
    df = df.sort_values(["security_id", "report_period", "first_available_date"]).reset_index(drop=True)
    return {sec: grp.reset_index(drop=True) for sec, grp in df.groupby("security_id", sort=False)}


def _extract_pit_fin_features_and_labels(
    sec_id: str,
    pub_date: str,
    fin_by_sec: Dict[str, pd.DataFrame],
    mode: str = "IR",
    report_year: Optional[int] = None,
) -> Dict[str, Any]:
    """Strictly separate PIT historical financial features (B0) from true future independent-quarter labels (F1/F2)."""
    out: Dict[str, Any] = {
        "b0_known_rp": "",
        "b0_known_fad": "",
        "b0_is_financial": np.nan,
        "b0_sq_rev_yoy": np.nan,
        "b0_sq_deduct_np_yoy_scaled": np.nan,
        "b0_sq_op_profit_yoy_scaled": np.nan,
        "b0_sq_gross_margin": np.nan,
        "b0_sq_gm_yoy_chg": np.nan,
        "b0_ttm_roe": np.nan,
        "b0_ttm_deduct_roe": np.nan,
        "b0_accruals_ttm": np.nan,
        "b0_ocf_to_np_ttm": np.nan,
        "b0_non_recurring_share_sq": np.nan,
        "f1_report_period": "",
        "f1_label_available_at": "",
        "f1_sq_rev_yoy": np.nan,
        "f1_sq_deduct_np_yoy_scaled": np.nan,
        "f1_sq_gm_yoy_chg": np.nan,
        "f1_sq_roe_yoy_chg": np.nan,
        "f1_ocf_to_np_ttm": np.nan,
        "f1_downside_risk": np.nan,
        "f2_report_period": "",
        "f2_label_available_at": "",
        "f2_sq_rev_yoy": np.nan,
        "f2_sq_deduct_np_yoy_scaled": np.nan,
        "f2_sq_gm_yoy_chg": np.nan,
        "f2_downside_risk": np.nan,
    }
    grp = fin_by_sec.get(sec_id)
    if grp is None or len(grp) == 0:
        return out

    # 1. Strictly PIT Historical Features: first_available_date <= pub_date
    known = grp[grp["first_available_date"] <= pub_date]
    known_rp = ""
    if len(known) > 0:
        r0 = known.iloc[-1]
        known_rp = str(r0["report_period"])
        out["b0_known_rp"] = known_rp
        out["b0_known_fad"] = str(r0["first_available_date"])
        out["b0_is_financial"] = float(bool(r0["is_financial_firm"]))
        for c_src, c_dst in [
            ("sq_rev_yoy", "b0_sq_rev_yoy"),
            ("sq_deduct_np_yoy_scaled", "b0_sq_deduct_np_yoy_scaled"),
            ("sq_op_profit_yoy_scaled", "b0_sq_op_profit_yoy_scaled"),
            ("sq_gross_margin", "b0_sq_gross_margin"),
            ("sq_gm_yoy_chg", "b0_sq_gm_yoy_chg"),
            ("ttm_roe", "b0_ttm_roe"),
            ("ttm_deduct_roe", "b0_ttm_deduct_roe"),
            ("accruals_ttm", "b0_accruals_ttm"),
            ("ocf_to_np_ttm", "b0_ocf_to_np_ttm"),
            ("non_recurring_share_sq", "b0_non_recurring_share_sq"),
        ]:
            val = r0.get(c_src, np.nan)
            out[c_dst] = float(val) if pd.notna(val) else np.nan

    # 2. Strictly Future Independent Quarters (ZERO overlap with already-ended / already-disclosed quarters!)
    pub_ts = pd.Timestamp(pub_date)
    if mode == "MDA" and report_year is not None:
        # Annual report for `report_year` (disclosed Mar-Apr of report_year+1):
        # F1 = Q2 (report_year+1)-06-30 (first fully post-AR-disclosure quarter!), F2 = Q3 (report_year+1)-09-30
        min_f1_rp = f"{int(report_year) + 1}-06-30"
        fut = grp[(grp["report_period"] >= min_f1_rp) & (grp["first_available_date"] > pub_date)]
    else:
        # IR / Operating event on `pub_date`:
        # F1 = first quarter ending strictly after `pub_date` (avoiding already-completed quarters like FY-1 waiting for April AR!)
        min_f1_rp = pub_ts.strftime("%Y-%m-%d")
        fut = grp[
            (grp["report_period"] > max(known_rp, min_f1_rp))
            & (grp["first_available_date"] > pub_date)
        ]

    # Enforce DEV seal: NEVER read 2022+ financial disclosures into DEV labels!
    fut_dev = fut[fut["first_available_date"] <= DEV_END]
    if len(fut_dev) >= 1:
        r1 = fut_dev.iloc[0]
        out["f1_report_period"] = str(r1["report_period"])
        out["f1_label_available_at"] = str(r1["first_available_date"])
        for c_src, c_dst in [
            ("sq_rev_yoy", "f1_sq_rev_yoy"),
            ("sq_deduct_np_yoy_scaled", "f1_sq_deduct_np_yoy_scaled"),
            ("sq_gm_yoy_chg", "f1_sq_gm_yoy_chg"),
            ("sq_roe_yoy_chg", "f1_sq_roe_yoy_chg"),
            ("ocf_to_np_ttm", "f1_ocf_to_np_ttm"),
        ]:
            v = r1.get(c_src, np.nan)
            out[c_dst] = float(v) if pd.notna(v) else np.nan
        # Downside fundamental risk: severe deducted NP drop (< -25% scaled) or negative deducted NP
        dnp_yoy = out["f1_sq_deduct_np_yoy_scaled"]
        dnp_abs = float(r1["sq_deduct_np"]) if pd.notna(r1.get("sq_deduct_np")) else np.nan
        if np.isfinite(dnp_yoy) or np.isfinite(dnp_abs):
            out["f1_downside_risk"] = float(
                (np.isfinite(dnp_yoy) and dnp_yoy < -0.25) or (np.isfinite(dnp_abs) and dnp_abs < 0.0)
            )

    # F2: Strictly next subsequent independent quarter after F1 (100% post-event!)
    if len(fut_dev) >= 2:
        r2 = fut_dev.iloc[1]
        out["f2_report_period"] = str(r2["report_period"])
        out["f2_label_available_at"] = str(r2["first_available_date"])
        for c_src, c_dst in [
            ("sq_rev_yoy", "f2_sq_rev_yoy"),
            ("sq_deduct_np_yoy_scaled", "f2_sq_deduct_np_yoy_scaled"),
            ("sq_gm_yoy_chg", "f2_sq_gm_yoy_chg"),
        ]:
            v = r2.get(c_src, np.nan)
            out[c_dst] = float(v) if pd.notna(v) else np.nan
        dnp2 = out["f2_sq_deduct_np_yoy_scaled"]
        dnp2_abs = float(r2["sq_deduct_np"]) if pd.notna(r2.get("sq_deduct_np")) else np.nan
        if np.isfinite(dnp2) or np.isfinite(dnp2_abs):
            out["f2_downside_risk"] = float(
                (np.isfinite(dnp2) and dnp2 < -0.25) or (np.isfinite(dnp2_abs) and dnp2_abs < 0.0)
            )
    return out


def _attach_market_a1_and_returns(
    df: pd.DataFrame,
    panel,
    scores_a1: np.ndarray,
    ir_index_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach strictly PIT A1 scores, market/style controls, survey frequency & DEV-capped (<=2021-12-31) returns."""
    cal = np.asarray(panel.cal_dates).astype(str)
    n_cal = len(cal)
    sig_dates = np.asarray(panel.signal_dates).astype(str)
    codes = np.asarray(panel.stock_codes).astype(str)
    sec_to_sid = {c: i for i, c in enumerate(codes)}

    # Pre-index IR survey publication dates per security_id for fast PIT trailing count
    ir_dates_by_sec: Dict[str, np.ndarray] = {}
    if len(ir_index_df) > 0:
        for sec, grp in ir_index_df.groupby("security_id", sort=False):
            ir_dates_by_sec[str(sec)] = np.sort(pd.to_datetime(grp["pub_date"]).values.astype("datetime64[D]"))

    # Pre-index weekly signal cross-section per stock for fast PIT lookup
    rows_extra = []
    for r in df.itertuples(index=False):
        sec_id = str(r.security_id)
        pub_date = str(r.pub_date)[:10]
        survey_date = str(getattr(r, "survey_date", "") or "")[:10]
        sid = sec_to_sid.get(sec_id)

        rec_m: Dict[str, Any] = {
            "t0_exec_date": "",
            "can_buy_t0": False,
            "b0_a1_score": np.nan,
            "b0_a1_pct_rank": np.nan,
            "b0_log_float_mv": np.nan,
            "b0_log_amt_20d": np.nan,
            "b0_industry_id": -1,
            "b0_pre_ex_20d": np.nan,
            "b0_pre_ex_10d": np.nan,
            "b0_pre_vol_20d": np.nan,
            "b0_survey_to_pub_ex_ret": np.nan,
            "b0_ir_count_180d": 0,
            "b0_ir_count_365d": 0,
            "post_ex_5d": np.nan,
            "post_ex_20d": np.nan,
            "post_ex_60d": np.nan,
            "ret_5d_end_date": "",
            "ret_20d_end_date": "",
            "ret_60d_end_date": "",
            "drift_m10": np.nan,
            "drift_m5": np.nan,
            "drift_p1": np.nan,
            "drift_p5": np.nan,
            "drift_p10": np.nan,
            "drift_p20": np.nan,
            "drift_p40": np.nan,
        }

        # PIT trailing IR survey frequency (strictly pub_date_prior < pub_date!)
        arr_ir = ir_dates_by_sec.get(sec_id)
        if arr_ir is not None and len(pub_date) == 10:
            d_cur = np.datetime64(pub_date, "D")
            c180 = int(np.sum((arr_ir < d_cur) & (arr_ir >= d_cur - np.timedelta64(180, "D"))))
            c365 = int(np.sum((arr_ir < d_cur) & (arr_ir >= d_cur - np.timedelta64(365, "D"))))
            rec_m["b0_ir_count_180d"] = c180
            rec_m["b0_ir_count_365d"] = c365

        if sid is None or len(pub_date) != 10:
            rows_extra.append(rec_m)
            continue

        # 1. Latest signal_date <= pub_date for frozen TS-CSNet A1 score & size/liquidity/industry
        k_pos = int(np.searchsorted(sig_dates, pub_date, side="right")) - 1
        if 0 <= k_pos < len(sig_dates):
            vm = panel.valid_mask[k_pos]
            mids = panel.member_idx[k_pos]
            hits = np.where(vm & (mids == sid))[0]
            if len(hits) > 0:
                slot = int(hits[0])
                sc_all = scores_a1[k_pos, vm]
                sc_v = float(scores_a1[k_pos, slot])
                if np.isfinite(sc_v):
                    rec_m["b0_a1_score"] = sc_v
                    fin_sc = sc_all[np.isfinite(sc_all)]
                    if len(fin_sc) > 5:
                        rec_m["b0_a1_pct_rank"] = float((fin_sc <= sc_v).mean())
                fmv = float(panel.raw_float_mv[k_pos, slot])
                amt = float(panel.trailing_amt_20d[k_pos, slot])
                if np.isfinite(fmv) and fmv > 0:
                    rec_m["b0_log_float_mv"] = float(np.log(fmv))
                if np.isfinite(amt) and amt > 0:
                    rec_m["b0_log_amt_20d"] = float(np.log(amt))
                rec_m["b0_industry_id"] = int(panel.industry_id[k_pos, slot])

        # 2. First strictly post-disclosure executable trading day `t0`: cal[t0] > pub_date
        t0 = int(np.searchsorted(cal, pub_date, side="right"))
        if t0 >= n_cal or cal[t0] > DEV_END:
            rows_extra.append(rec_m)
            continue
        rec_m["t0_exec_date"] = str(cal[t0])
        rec_m["can_buy_t0"] = bool(panel.can_buy_open[t0, sid])

        p_t0 = float(panel.hfq_open[t0, sid])
        b_t0 = float(panel.bench_h00905[t0])

        # Trailing pre-disclosure excess returns & volatility (strictly <= t0-1 close!)
        if t0 >= 22:
            c_prev = float(panel.hfq_close[t0 - 1, sid])
            bc_prev = float(panel.bench_h00905[t0 - 1])
            for lb, cname in [(10, "b0_pre_ex_10d"), (20, "b0_pre_ex_20d")]:
                c_lb = float(panel.hfq_close[t0 - 1 - lb, sid])
                bc_lb = float(panel.bench_h00905[t0 - 1 - lb])
                if all(np.isfinite(x) and x > 0 for x in (c_prev, bc_prev, c_lb, bc_lb)):
                    rec_m[cname] = float((c_prev / c_lb - 1.0) - (bc_prev / bc_lb - 1.0))
            cs = panel.hfq_close[t0 - 21 : t0, sid].astype(np.float64)
            if np.all(np.isfinite(cs) & (cs > 0)):
                dr = np.diff(cs) / cs[:-1]
                rec_m["b0_pre_vol_20d"] = float(np.std(dr, ddof=1) * np.sqrt(252.0))

        # Survey-to-Public-Disclosure leakage return (`survey_date` close -> `t0` open)!
        if len(survey_date) == 10 and survey_date < pub_date:
            ts_idx = int(np.searchsorted(cal, survey_date, side="left"))
            ts_prev = max(0, ts_idx - 1)
            if ts_prev < t0:
                p_s = float(panel.hfq_close[ts_prev, sid])
                b_s = float(panel.bench_h00905[ts_prev])
                if all(np.isfinite(x) and x > 0 for x in (p_s, b_s, p_t0, b_t0)):
                    rec_m["b0_survey_to_pub_ex_ret"] = float((p_t0 / p_s - 1.0) - (b_t0 / b_s - 1.0))

        # Exploratory post-publish open-to-open excess returns (STRICTLY CAPPED <= 2021-12-31!)
        if np.isfinite(p_t0) and p_t0 > 0 and np.isfinite(b_t0) and b_t0 > 0:
            for h in (5, 20, 60):
                te = t0 + h
                if te < n_cal and cal[te] <= DEV_END:
                    pe = float(panel.hfq_open[te, sid])
                    be = float(panel.bench_h00905[te])
                    if np.isfinite(pe) and pe > 0 and np.isfinite(be) and be > 0:
                        rec_m[f"post_ex_{h}d"] = float((pe / p_t0 - 1.0) - (be / b_t0 - 1.0))
                        rec_m[f"ret_{h}d_end_date"] = str(cal[te])
            # Pricing-delay event-time drift relative to t0 open
            for off, cname in [(-10, "drift_m10"), (-5, "drift_m5"), (1, "drift_p1"), (5, "drift_p5"), (10, "drift_p10"), (20, "drift_p20"), (40, "drift_p40")]:
                tk = t0 + off
                if 0 <= tk < n_cal and cal[tk] <= DEV_END:
                    pk = float(panel.hfq_open[tk, sid])
                    bk = float(panel.bench_h00905[tk])
                    if np.isfinite(pk) and pk > 0 and np.isfinite(bk) and bk > 0:
                        if off < 0:
                            rec_m[cname] = float((p_t0 / pk - 1.0) - (b_t0 / bk - 1.0))
                        else:
                            rec_m[cname] = float((pk / p_t0 - 1.0) - (bk / b_t0 - 1.0))

        rows_extra.append(rec_m)

    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows_extra)], axis=1)


def _write_jsonl_strict_dev(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            pd_s = str(r.get("pub_date", ""))
            assert pd_s and pd_s <= DEV_END, f"GOVERNANCE VIOLATION: {pd_s} > {DEV_END}"
            for k in r.keys():
                for bad in FORBIDDEN_COLAB_PREFIXES:
                    assert not k.startswith(bad), f"LABEL LEAKAGE INTO COLAB UPLOAD: key={k}"
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    corp_dir = t10_data_dir("corpus")
    idx_dir = t10_data_dir("index")
    pil_data_dir = t10_data_dir("pilots")
    up_dir = t10_colab_upload_dev_dir()
    out_dir = t10_out_dir("pilots")

    print("[TS-T10-03 1/5] Loading parsed DEV corpora, PIT fundamentals & V2 panel/scores...", flush=True)
    panel = load_v2_panel(panel_13y_path())
    scores_a1 = np.load(scores_a1_13y_path())["oos_scores"]
    fin_by_sec = _build_pit_financial_lookup(t08_fundamentals_dir("research") / "pit_quarterly_operators_2009_2026.parquet")
    ir_idx_df = pd.read_parquet(idx_dir / "s1_cninfo_ir_relation_2013_2021.parquet")

    # Load parsed IR records
    ir_raw = []
    with (corp_dir / "dev_ir_records_parsed.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                o = json.loads(ln)
                if o.get("parse_status") == "PARSE_OK" and int(o.get("token_length", 0)) >= 120 and str(o.get("pub_date", "")) <= DEV_END:
                    ir_raw.append(o)
    ir_raw.sort(key=lambda x: (str(x["security_id"]), str(x["published_at"]), str(x["document_id"])))
    print(f"  Valid parsed DEV IR PDFs (>=120 tok): {len(ir_raw)} across {len(set(x['security_id'] for x in ir_raw))} firms", flush=True)

    # Load parsed MD&A YoY pairs
    mda_raw = []
    with (corp_dir / "dev_mda_yoy_pairs_parsed.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                o = json.loads(ln)
                if str(o.get("pub_date", "")) <= DEV_END and len(str(o.get("novel_excerpt", ""))) >= 100:
                    mda_raw.append(o)
    mda_raw.sort(key=lambda x: (str(x["pub_date"]), str(x["pair_id"])))
    print(f"  Valid parsed DEV MD&A YoY pairs: {len(mda_raw)} (SH={sum(1 for x in mda_raw if x['exchange']=='SH')}, SZ={sum(1 for x in mda_raw if x['exchange']=='SZ')})", flush=True)

    print("[TS-T10-03 2/5] Building Pilot A (IR single), Pilot B (IR PIT-history) & Pilot C (MD&A YoY) master tables...", flush=True)
    # Build Pilot A + strict PIT prior same-firm history for Pilot B
    ir_by_sec: Dict[str, List[Dict[str, Any]]] = {}
    for rec in ir_raw:
        ir_by_sec.setdefault(str(rec["security_id"]), []).append(rec)

    pilot_a_rows = []
    pilot_b_rows = []
    pilot_a_colab = []
    pilot_b_colab = []

    for rec in ir_raw:
        did = str(rec["document_id"])
        sec = str(rec["security_id"])
        pdate = str(rec["pub_date"])[:10]
        excerpt = _extract_ir_qa_focused_excerpt(str(rec.get("clean_text", "")), max_chars=2800)

        # Strictly PIT prior records from SAME firm (`prior.pub_date < cur.pub_date` & within 450 days!)
        priors = [
            p for p in ir_by_sec.get(sec, [])
            if str(p["pub_date"])[:10] < pdate
            and (pd.Timestamp(pdate) - pd.Timestamp(str(p["pub_date"])[:10])).days <= 450
        ]
        priors_recent = priors[-2:]  # up to 2 most recent strictly PIT prior IR disclosures
        prior_blocks = []
        prior_ids = []
        for pr in priors_recent:
            prior_ids.append(str(pr["document_id"]))
            pr_ex = _extract_ir_qa_focused_excerpt(str(pr.get("clean_text", "")), max_chars=650)
            prior_blocks.append(f"[历史披露日 {str(pr['pub_date'])[:10]} | {pr.get('title','')}]\n{pr_ex}")
        prior_ctx = "\n---\n".join(prior_blocks)

        fin_d = _extract_pit_fin_features_and_labels(sec, pdate, fin_by_sec, mode="IR")
        base_meta = {
            "document_id": did,
            "security_id": sec,
            "stock_code": str(rec["stock_code"]),
            "sec_name": str(rec.get("sec_name", "")),
            "exchange": str(rec["exchange"]),
            "pub_date": pdate,
            "published_at": str(rec["published_at"]),
            "pub_year": int(rec["pub_year"]),
            "title": str(rec["title"]),
            "survey_date": str(rec.get("survey_date", "")),
            "survey_to_pub_lag_days": rec.get("survey_to_pub_lag_days", np.nan),
            "reception_way": str(rec.get("reception_way", "unknown")),
            "n_quant_mentions": int(rec.get("n_quant_mentions", 0)),
            "has_qa_structure": bool(rec.get("has_qa_structure", False)),
            "n_qa_turns": int(rec.get("n_qa_turns", 0)),
            "token_length": int(rec.get("token_length", 0)),
            "fwd_sentence_share": float(rec.get("fwd_sentence_share", 0.0)),
            "rule_pos_hits": int(rec.get("rule_pos_hits", 0)),
            "rule_neg_hits": int(rec.get("rule_neg_hits", 0)),
            "rule_net_score": float(rec.get("rule_net_sentiment", 0.0)),
            "boilerplate_hits": int(rec.get("n_boilerplate_hits", 0)),
            "n_prior_pit_ir": len(priors_recent),
            "prior_doc_ids": ",".join(prior_ids),
            "text_hash": hashlib.sha256(excerpt.encode("utf-8")).hexdigest()[:16],
            "text_excerpt": excerpt,
            **fin_d,
        }
        pilot_a_rows.append(base_meta)
        pilot_a_colab.append({
            "document_id": did,
            "security_id": sec,
            "stock_code": str(rec["stock_code"]),
            "pub_date": pdate,
            "title": str(rec["title"]),
            "text_excerpt": excerpt,
        })
        if len(priors_recent) >= 1:
            pilot_b_rows.append({**base_meta, "prior_context_text": prior_ctx})
            pilot_b_colab.append({
                "document_id": did,
                "security_id": sec,
                "stock_code": str(rec["stock_code"]),
                "pub_date": pdate,
                "title": str(rec["title"]),
                "prior_context_text": prior_ctx,
                "text_excerpt": excerpt[:2200],
            })

    df_pa = _attach_market_a1_and_returns(pd.DataFrame(pilot_a_rows), panel, scores_a1, ir_idx_df)
    df_pb = _attach_market_a1_and_returns(pd.DataFrame(pilot_b_rows), panel, scores_a1, ir_idx_df)

    # Pilot C (MD&A YoY Directional Lazy Prices across 100% SSE + SZSE!)
    pilot_c_rows = []
    pilot_c_colab = []
    for rec in mda_raw:
        pid = str(rec["pair_id"])
        sec = str(rec["security_id"])
        pdate = str(rec["pub_date"])[:10]
        ry = int(rec["report_year"])
        fin_d = _extract_pit_fin_features_and_labels(sec, pdate, fin_by_sec, mode="MDA", report_year=ry)
        pilot_c_rows.append({
            "pair_id": pid,
            "document_id": str(rec["curr_document_id"]),
            "prev_document_id": str(rec["prev_document_id"]),
            "security_id": sec,
            "stock_code": str(rec["stock_code"]),
            "exchange": str(rec["exchange"]),
            "report_year": ry,
            "pub_date": pdate,
            "published_at": str(rec["published_at"]),
            "pub_year": int(rec["pub_year"]),
            "prev_mda_tokens": int(rec["prev_mda_tokens"]),
            "curr_mda_tokens": int(rec["curr_mda_tokens"]),
            "curr_outlook_tokens": int(rec["curr_outlook_tokens"]),
            "jaccard_sim": float(rec["jaccard_sim"]),
            "novel_sent_ratio": float(rec["novel_sent_ratio"]),
            "deleted_sent_ratio": float(rec["deleted_sent_ratio"]),
            "top5_customer_status": str(rec["top5_customer_status"]),
            "novel_excerpt": str(rec["novel_excerpt"])[:1800],
            "deleted_excerpt": str(rec["deleted_excerpt"])[:700],
            "curr_outlook_text": str(rec["curr_outlook_text"])[:1000],
            **fin_d,
        })
        pilot_c_colab.append({
            "pair_id": pid,
            "document_id": str(rec["curr_document_id"]),
            "security_id": sec,
            "stock_code": str(rec["stock_code"]),
            "exchange": str(rec["exchange"]),
            "report_year": ry,
            "pub_date": pdate,
            "jaccard_sim": float(rec["jaccard_sim"]),
            "novel_sent_ratio": float(rec["novel_sent_ratio"]),
            "novel_excerpt": str(rec["novel_excerpt"])[:1800],
            "deleted_excerpt": str(rec["deleted_excerpt"])[:700],
            "curr_outlook_text": str(rec["curr_outlook_text"])[:1000],
            "combined_diff_text": (str(rec["novel_excerpt"])[:1800] + "\n" + str(rec["curr_outlook_text"])[:1000]).strip(),
        })
    df_pc = _attach_market_a1_and_returns(pd.DataFrame(pilot_c_rows), panel, scores_a1, ir_idx_df)

    df_pa.to_parquet(pil_data_dir / "pilot_a_ir_master_dev.parquet", index=False)
    df_pb.to_parquet(pil_data_dir / "pilot_b_ir_hist_master_dev.parquet", index=False)
    df_pc.to_parquet(pil_data_dir / "pilot_c_mda_master_dev.parquet", index=False)

    print("[TS-T10-03 3/5] Building Multi-Model Head-to-Head Eval-60, Repeat-30 & Zero-No-Op Contamination-100...", flush=True)
    rng = np.random.default_rng(20261010)
    # 40 stratified IR (from Pilot A) + 20 balanced SH/SZ MD&A (from Pilot C)
    idx_ir40 = sorted(rng.choice(len(pilot_a_colab), size=min(40, len(pilot_a_colab)), replace=False).tolist())
    eval_ir40 = [pilot_a_colab[i] for i in idx_ir40]
    sh_c = [x for x in pilot_c_colab if x["exchange"] == "SH"]
    sz_c = [x for x in pilot_c_colab if x["exchange"] == "SZ"]
    eval_mda20 = sh_c[:10] + sz_c[:10]
    repeat_30 = eval_ir40[:30]

    # TS-T10-F Zero-No-Op Anti-Contamination Suite: pick 20 Pilot B records where ALL 5 transforms T1..T5 succeed!
    contam_items = []
    pb_lookup = {str(r["document_id"]): r for r in pilot_b_rows}
    n_base_found = 0
    for r in pilot_b_rows:
        if n_base_found >= 20:
            break
        did = str(r["document_id"])
        txt = str(r["text_excerpt"])[:2200]
        tit = str(r["title"])
        pri = str(r["prior_context_text"])[:1400]
        sec_name = str(r.get("sec_name", ""))
        code6 = str(r.get("stock_code", ""))
        pdate = str(r["pub_date"])[:10]

        t_results = {}
        all_ok = True
        for ttype in ("T1_ENTITY_CODE_ANON", "T2_TIME_SHIFT_ANON", "T3_POLARITY_COUNTERFACTUAL", "T4_EVASIVENESS_COUNTERFACTUAL", "T5_HISTORY_REMOVED"):
            nt, nx, np_txt, ok = build_verified_t10_contamination_transform(txt, tit, sec_name, code6, pdate, ttype, prior_text=pri)
            if not ok:
                all_ok = False
                break
            t_results[ttype] = (nt, nx, np_txt)
        if not all_ok:
            continue

        n_base_found += 1
        contam_items.append({
            "item_id": f"{did}__BASE",
            "base_document_id": did,
            "document_id": did,
            "transform_type": "BASE_ORIGINAL",
            "pub_date": pdate,
            "prompt_pub_date": pdate,
            "title": tit,
            "prior_context_text": pri,
            "text_excerpt": txt,
        })
        for ttype, (nt, nx, np_txt) in t_results.items():
            # For T2_TIME_SHIFT_ANON, also mask calendar year in prompt_pub_date!
            ppd = f"T年{pdate[5:7]}月{pdate[8:10]}日" if ttype == "T2_TIME_SHIFT_ANON" else pdate
            contam_items.append({
                "item_id": f"{did}__{ttype}",
                "base_document_id": did,
                "document_id": did,
                "transform_type": ttype,
                "pub_date": pdate,
                "prompt_pub_date": ppd,
                "title": nt,
                "prior_context_text": np_txt,
                "text_excerpt": nx,
            })

    print(f"  Verified ZERO-NO-OP Contamination Suite: {n_base_found} base docs x 6 variants = {len(contam_items)} items!", flush=True)

    # Write strict DEV-only Colab JSONLs + bundle code + SHA-256 manifest
    files_map = {
        "t10_pilot_a_ir.jsonl": pilot_a_colab,
        "t10_pilot_b_ir_hist.jsonl": pilot_b_colab,
        "t10_pilot_c_mda.jsonl": pilot_c_colab,
        "t10_eval_ir_40.jsonl": eval_ir40,
        "t10_eval_mda_20.jsonl": eval_mda20,
        "t10_repeat_ir_30.jsonl": repeat_30,
        "t10_f_contamination_suite.jsonl": contam_items,
    }
    sha_manifest: Dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY",
        "max_pub_date_enforced": DEV_END,
        "zero_future_labels_verified": True,
        "files": {},
    }
    for fn, recs in files_map.items():
        p_out = up_dir / fn
        _write_jsonl_strict_dev(p_out, recs)
        sha_manifest["files"][fn] = {"n_records": len(recs), "sha256": _sha256(p_out)}

    # Package clean upload tarball with code + data
    code_up = up_dir / "code"
    code_up.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "tscs_alpha" / "v3" / "text_sources" / "pilot_schemas.py", code_up / "pilot_schemas.py")
    shutil.copy2(ROOT / "colab" / "t10_gpu_runners" / "run_t10_vllm_pilot.py", code_up / "run_t10_vllm_pilot.py")
    shutil.copy2(ROOT / "colab" / "t10_gpu_runners" / "run_t10_embeddings.py", code_up / "run_t10_embeddings.py")
    (up_dir / "manifest_dev_sha256.json").write_text(json.dumps(sha_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    tar_path = up_dir / "t10_colab_pilot_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for fn in list(files_map.keys()) + ["manifest_dev_sha256.json"]:
            tf.add(up_dir / fn, arcname=f"data/{fn}")
        for cf in ("pilot_schemas.py", "run_t10_vllm_pilot.py", "run_t10_embeddings.py"):
            tf.add(code_up / cf, arcname=f"code/{cf}")
    print(f"  Colab DEV bundle ready: {tar_path} ({tar_path.stat().st_size/1024:.1f} KB)", flush=True)

    print("[TS-T10-03 4/5] Exporting 50-doc Blind Human Review Sheet & 6 Real End-to-End Case Studies...", flush=True)
    # 50-doc Blind Human Review Sheet (35 IR + 15 MD&A, strictly blind of future labels/returns!)
    hr_rows = []
    for r in eval_ir40[:35]:
        hr_rows.append({
            "review_id": f"HR_IR_{len(hr_rows)+1:02d}",
            "source_type": "IR_ACTIVITY_RECORD",
            "document_id": r["document_id"],
            "security_id": r["security_id"],
            "pub_date": r["pub_date"],
            "title": r["title"],
            "excerpt_preview": r["text_excerpt"][:900],
            "human_demand_order_trend": "",
            "human_commercialization_stage": "",
            "human_management_evasiveness": "",
            "human_forward_outlook_score_m2_to_p2": "",
            "human_notes": "",
        })
    for r in eval_mda20[:15]:
        hr_rows.append({
            "review_id": f"HR_MDA_{len(hr_rows)+1:02d}",
            "source_type": "ANNUAL_REPORT_MDA_YOY_DIFF",
            "document_id": r["pair_id"],
            "security_id": r["security_id"],
            "pub_date": r["pub_date"],
            "title": f"{r['report_year']}年报MD&A增量 (SH/SZ={r['exchange']})",
            "excerpt_preview": r["novel_excerpt"][:900],
            "human_demand_order_trend": "",
            "human_commercialization_stage": "",
            "human_management_evasiveness": "",
            "human_forward_outlook_score_m2_to_p2": "",
            "human_notes": "",
        })
    pd.DataFrame(hr_rows).to_csv(out_dir / "t10_blind_human_review_50.csv", index=False, encoding="utf-8-sig")

    # Select 6 real, diverse, verified DEV cases (spanning IR positive inflection, IR evasive/cautious,
    # IR multi-period evolution, SSE MD&A novel expansion, SZSE MD&A headwind, and false-positive trap!)
    cases = []
    pb_fin = df_pb[df_pb["f1_sq_rev_yoy"].notna() & df_pb["f1_sq_deduct_np_yoy_scaled"].notna() & (df_pb["n_qa_turns"] >= 3)].copy()
    if len(pb_fin) >= 4:
        # Case 1: Strong rule & genuine fundamental expansion (multi-period IR)
        c1 = pb_fin.sort_values(["rule_net_score", "f1_sq_rev_yoy"], ascending=[False, False]).iloc[0]
        # Case 2: High boilerplate / evasive or negative caveat trap (positive words but weak/negative next-Q!)
        c2_pool = pb_fin[(pb_fin["rule_pos_hits"] >= 3) & (pb_fin["f1_sq_deduct_np_yoy_scaled"] < -0.15)]
        c2 = c2_pool.iloc[0] if len(c2_pool) > 0 else pb_fin.sort_values("f1_sq_deduct_np_yoy_scaled").iloc[0]
        # Case 3: Commercialization / capacity ramping with multi-period PIT chain
        c3_pool = pb_fin[pb_fin["text_excerpt"].str.contains("量产|投产|验证|认证|产能", na=False) & (~pb_fin["document_id"].isin([c1["document_id"], c2["document_id"]]))]
        c3 = c3_pool.iloc[0] if len(c3_pool) > 0 else pb_fin.iloc[len(pb_fin) // 2]
        # Case 4: Bearish / cautious management guidance confirmed by subsequent financial contraction
        c4_pool = pb_fin[(pb_fin["rule_neg_hits"] >= 2) & (~pb_fin["document_id"].isin([c1["document_id"], c2["document_id"], c3["document_id"]]))]
        c4 = c4_pool.sort_values("f1_sq_deduct_np_yoy_scaled").iloc[0] if len(c4_pool) > 0 else pb_fin.sort_values("rule_net_score").iloc[0]
        for label, row in [
            ("CASE_1_IR_ORDER_AND_EXPANSION", c1),
            ("CASE_2_IR_PROMOTIONAL_OR_CAVEAT_TRAP", c2),
            ("CASE_3_IR_COMMERCIALIZATION_AND_HISTORY", c3),
            ("CASE_4_IR_HEADWIND_AND_PRESSURE", c4),
        ]:
            cases.append({"case_id": label, "source_type": "IR_PILOT_B", **{k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}})

    pc_fin = df_pc[df_pc["f1_sq_rev_yoy"].notna() & df_pc["f1_sq_deduct_np_yoy_scaled"].notna()].copy()
    if len(pc_fin) >= 2:
        sh_pc = pc_fin[pc_fin["exchange"] == "SH"]
        c5 = sh_pc.sort_values("novel_sent_ratio", ascending=False).iloc[0] if len(sh_pc) else pc_fin.iloc[0]
        c6 = pc_fin[pc_fin["pair_id"] != c5["pair_id"]].sort_values("f1_sq_deduct_np_yoy_scaled").iloc[0]
        for label, row in [
            ("CASE_5_SSE_MDA_LAZY_PRICES_SHIFT", c5),
            ("CASE_6_MDA_HEADWIND_DETERIORATION", c6),
        ]:
            cases.append({"case_id": label, "source_type": "MDA_PILOT_C", **{k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}})

    (out_dir / "t10_case_study_candidates.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print("[TS-T10-03 5/5] Summary of Pilot DEV Master Tables:", flush=True)
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "pilot_a_ir": {
            "n_total": int(len(df_pa)),
            "n_firms": int(df_pa["security_id"].nunique()),
            "n_with_b0_fin": int(df_pa["b0_sq_rev_yoy"].notna().sum()),
            "n_with_f1_fin": int(df_pa["f1_sq_deduct_np_yoy_scaled"].notna().sum()),
            "n_with_f2_fin": int(df_pa["f2_sq_deduct_np_yoy_scaled"].notna().sum()),
            "n_with_ret20d": int(df_pa["post_ex_20d"].notna().sum()),
            "n_with_a1_score": int(df_pa["b0_a1_score"].notna().sum()),
            "median_survey_to_pub_ex_ret_bps": round(10000.0 * float(df_pa["b0_survey_to_pub_ex_ret"].dropna().median()), 2) if df_pa["b0_survey_to_pub_ex_ret"].notna().any() else None,
            "mean_survey_to_pub_ex_ret_bps": round(10000.0 * float(df_pa["b0_survey_to_pub_ex_ret"].dropna().mean()), 2) if df_pa["b0_survey_to_pub_ex_ret"].notna().any() else None,
        },
        "pilot_b_ir_hist": {
            "n_total": int(len(df_pb)),
            "n_firms": int(df_pb["security_id"].nunique()),
            "n_with_f1_fin": int(df_pb["f1_sq_deduct_np_yoy_scaled"].notna().sum()),
            "n_with_ret20d": int(df_pb["post_ex_20d"].notna().sum()),
        },
        "pilot_c_mda": {
            "n_total": int(len(df_pc)),
            "sh_n": int((df_pc["exchange"] == "SH").sum()),
            "sz_n": int((df_pc["exchange"] == "SZ").sum()),
            "n_with_f1_fin": int(df_pc["f1_sq_deduct_np_yoy_scaled"].notna().sum()),
            "n_with_ret20d": int(df_pc["post_ex_20d"].notna().sum()),
        },
        "eval_ir_40": len(eval_ir40),
        "eval_mda_20": len(eval_mda20),
        "repeat_ir_30": len(repeat_30),
        "contamination_suite_total": len(contam_items),
        "contamination_base_docs": n_base_found,
        "colab_bundle_path": str(tar_path),
    }
    (out_dir / "t10_pilot_pack_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
