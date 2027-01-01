"""TS-T13-A: Full Independent Project Audit (A1 Data Lineage, A2 Model & 1-Fold Repro, A3 Portfolio/Risk, A4 Execution Realism).

STRICT GOVERNANCE:
  * ALL strategy/model/backtest evaluations are strictly restricted to DEV (`<= 2021-12-31`).
  * For `2022-2025` & `2026` files, ONLY structural metadata (row counts, date ranges, missingness,
    duplicate rates, SHA-256 fingerprints) is audited — ZERO 2022+ returns, IC, or strategy NAV!
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v3_t12_03_transmission_and_ablations import _make_p2_hook
from tscs_alpha.v2.backtest import get_oos_rebalance_indices_v2, run_v2_backtest
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v2.portfolio import compute_base_weights, make_soft_tilt_v2_weight_fn
from tscs_alpha.v2.trainer import (
    compute_residual_label_matrices,
    compute_rolling_splits_v2,
    run_neural_rolling_v2,
)
from tscs_alpha.v3.audit_engine import run_execution_audit_backtest
from tscs_alpha.v3.evaluation.protocol import full_portfolio_metrics, paired_strategy_comparison
from tscs_alpha.v3.paths import (
    panel_13y_path,
    panel_2026_path,
    scores_a1_13y_path,
    scores_a1_2026_path,
    t07_data_dir,
    t13_out_dir,
    v2_extended_data_dir,
)
from tscs_alpha.v3.portfolio.constraints import estimate_pit_stock_betas_v3
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn

WF_START = "2016-01-01"
WF_END = "2021-12-31"
WF_YEARS = tuple(range(2016, 2022))


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    if not path.exists():
        return "MISSING"
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_a1_data_lineage_audit(panel, out_dir: Path) -> Dict[str, Any]:
    print("[TS-T13-A1] Auditing Data Quality, Industry PIT, Delistings & CNINFO Metadata...", flush=True)
    raw_v2 = v2_extended_data_dir()
    cal = np.asarray(panel.cal_dates).astype(str)
    sig = np.asarray(panel.signal_dates).astype(str)
    cal_ts = pd.to_datetime(cal)
    n_weekends = int((cal_ts.day_of_week >= 5).sum())

    # Industry PIT audit on raw industry_map_pit.parquet
    ind_p = raw_v2 / "reference" / "industry_map_pit.parquet"
    ind_audit: Dict[str, Any] = {"path": str(ind_p), "exists": ind_p.exists()}
    if ind_p.exists():
        idf = pd.read_parquet(ind_p)
        s_dates = pd.to_datetime(idf["start_date"], errors="coerce")
        per_code = idf.groupby("code")["industry"].nunique()
        per_code_rows = idf.groupby("code").size()
        ind_audit.update({
            "rows": int(len(idf)),
            "unique_codes": int(idf["code"].nunique()),
            "unique_industries": int(idf["industry"].nunique()),
            "min_start_date": str(s_dates.min())[:10],
            "max_start_date": str(s_dates.max())[:10],
            "distinct_start_dates": int(s_dates.nunique()),
            "codes_with_multiple_industries": int((per_code > 1).sum()),
            "codes_with_multiple_rows": int((per_code_rows > 1).sum()),
            "top_start_dates": {str(k)[:10]: int(v) for k, v in s_dates.value_counts().head(8).items()},
            "is_genuinely_time_varying_pit": bool((per_code > 1).sum() > 20),
        })

    # Bars audit warnings
    warn_p = raw_v2 / "bars_audit_warnings.csv"
    bars_warnings = warn_p.read_text(encoding="utf-8").strip().splitlines() if warn_p.exists() else []

    # Dynamic CSI 500 membership & survivorship checks (strictly structural counts!)
    dev_k = [k for k, d in enumerate(sig) if "2013-01-01" <= d <= "2021-12-31"]
    conf_k = [k for k, d in enumerate(sig) if "2022-01-01" <= d <= "2025-12-31"]
    vm_counts_dev = panel.valid_mask[dev_k].sum(axis=1)
    el_counts_dev = panel.sig_eligible[dev_k].sum(axis=1)
    vm_counts_conf = panel.valid_mask[conf_k].sum(axis=1)
    el_counts_conf = panel.sig_eligible[conf_k].sum(axis=1)

    # Check delisted stocks in universe
    last_act = panel.last_active_cal_idx
    n_cal = len(cal)
    delisted_before_2025_end = int(np.sum((last_act >= 0) & (last_act < n_cal - 20)))
    delisted_in_dev = int(np.sum((last_act >= 0) & (cal[np.clip(last_act, 0, n_cal - 1)] <= "2021-12-31")))
    unknown_ind_rate_dev = float(np.mean(panel.industry_id[dev_k][panel.valid_mask[dev_k]] < 0))
    unknown_ind_rate_conf = float(np.mean(panel.industry_id[conf_k][panel.valid_mask[conf_k]] < 0))
    fmv_nan_dev = float(np.mean(~np.isfinite(panel.raw_float_mv[dev_k][panel.valid_mask[dev_k]])))
    fmv_nan_conf = float(np.mean(~np.isfinite(panel.raw_float_mv[conf_k][panel.valid_mask[conf_k]])))
    amt_nan_dev = float(np.mean(~np.isfinite(panel.trailing_amt_20d[dev_k][panel.valid_mask[dev_k]])))
    xseq_nan_dev = float(np.mean(~np.isfinite(panel.X_seq[dev_k])))
    xstat_nan_dev = float(np.mean(~np.isfinite(panel.X_stat[dev_k])))

    # Member turnover between consecutive semi-annual windows (proves dynamic historical membership!)
    uniq_sids_dev = set(int(s) for s in panel.member_idx[dev_k][panel.valid_mask[dev_k]] if s >= 0)
    uniq_sids_conf = set(int(s) for s in panel.member_idx[conf_k][panel.valid_mask[conf_k]] if s >= 0)
    only_dev_sids = len(uniq_sids_dev - uniq_sids_conf)
    only_conf_sids = len(uniq_sids_conf - uniq_sids_dev)

    # Check 2026 holdout panel metadata
    p26 = load_v2_panel(panel_2026_path())
    panel_26_meta = {
        "cal_range": [str(p26.cal_dates[0]), str(p26.cal_dates[-1])],
        "cal_days": int(len(p26.cal_dates)),
        "signal_range": [str(p26.signal_dates[0]), str(p26.signal_dates[-1])],
        "n_signals": int(len(p26.signal_dates)),
        "n_stocks": int(len(p26.stock_codes)),
        "sha256": _sha256_file(panel_2026_path()),
    }

    # Audit CNINFO normalized risk announcement parquets (METADATA ONLY!)
    norm_dir = t07_data_dir("normalized")
    cninfo_audit: Dict[str, Any] = {}
    for cat in ("fxts", "tbclts", "cqdq", "bcgz"):
        cat_info: Dict[str, Any] = {}
        for suffix in ("2010_2025", "2026"):
            fp = norm_dir / f"cninfo_{cat}_{suffix}.parquet"
            if not fp.exists():
                continue
            df = pd.read_parquet(fp)
            df["pub_year"] = df["pub_date"].astype(str).str[:4]
            df["pub_ym"] = df["pub_date"].astype(str).str[:7]
            dup_doc = int(df.duplicated(subset=["document_id"]).sum()) if "document_id" in df.columns else -1
            dt_prec = float((~df["published_at"].astype(str).str.endswith("00:00:00")).mean()) if "published_at" in df.columns and len(df) else 0.0
            yr_cnt = {str(k): int(v) for k, v in df["pub_year"].value_counts().sort_index().items()}
            # Check empty months inside 2022-2025 for systematic shard failure!
            empty_months_2225 = []
            if suffix == "2010_2025":
                all_ym = [f"{y}-{m:02d}" for y in range(2022, 2026) for m in range(1, 13)]
                have_ym = set(df["pub_ym"].unique())
                empty_months_2225 = [ym for ym in all_ym if ym not in have_ym]
            cat_info[suffix] = {
                "file": fp.name,
                "sha256": _sha256_file(fp),
                "rows": int(len(df)),
                "unique_document_id": int(df["document_id"].nunique()) if "document_id" in df.columns else 0,
                "duplicate_document_id": dup_doc,
                "unique_stocks": int(df["security_id"].nunique()) if "security_id" in df.columns else 0,
                "min_pub_date": str(df["pub_date"].min()) if len(df) else "",
                "max_pub_date": str(df["pub_date"].max()) if len(df) else "",
                "datetime_precision_pct": round(100.0 * dt_prec, 2),
                "yearly_counts": yr_cnt,
                "empty_months_2022_2025": empty_months_2225,
            }
        cninfo_audit[cat] = cat_info

    # Complete Data Lineage Manifest
    lineage_manifest = [
        {
            "asset_id": "D1_Market_Panel_13Y",
            "data_source": "BaoStock + CSI500 PIT Members + Shenwan L1 Industry Map",
            "dataset_version": "v2_panel_20261209_r1 (B-Extended-13y)",
            "path": str(panel_13y_path()),
            "coverage": f"{cal[0]}..{cal[-1]} ({len(cal)} trading days, {len(panel.stock_codes)} unique historical constituents)",
            "available_at": "signal_date close (15:00) for features; exec_date open (09:30) for execution",
            "snapshot": "2026-12-10 10:23:20",
            "transformations": "Weekend strip, open-only tradability, accurate STAR/ChiNext/ST limits, bounded 20d valuation ffill, CS winsorized z-score",
            "consumer": "TS-CSNet A1 Trainer, S0/S1/S2 Backtest Engines",
            "fingerprint_sha256": _sha256_file(panel_13y_path()),
            "known_limitations": [
                "Valuation-implied ROE = PB_MRQ / PE_TTM (not direct financial-statement ROE)",
                "CSI 500 benchmark base weight uses raw_float_mv_cap2 proxy (official daily CSI weights unavailable)",
                f"Industry map PIT check: {ind_audit.get('codes_with_multiple_industries', 'NA')} codes with >1 industry across {ind_audit.get('distinct_start_dates', 'NA')} distinct start_dates",
            ],
        },
        {
            "asset_id": "D2_A1_OOS_Scores_13Y",
            "data_source": "TS-CSNet M5 3-Seed Rolling Walk-Forward (Residual Label Ind+MV+Vol+Beta)",
            "dataset_version": "t04b_v2_upgrade (num_params=14977, seeds=42/102/202)",
            "path": str(scores_a1_13y_path()),
            "coverage": "2013-01-04..2025-12-26 (666 weekly cross-sections)",
            "available_at": "signal_date close (15:00)",
            "snapshot": "2026-12-10 (res_label_train_meta.json)",
            "transformations": "3-seed ensemble mean + cross-sectional z-score per signal_date",
            "consumer": "S0_Frozen_V2, S1_B0_Prime_T09_FixedProj, S2_P2_Title_Rules_HardExcl",
            "fingerprint_sha256": _sha256_file(scores_a1_13y_path()),
            "known_limitations": [
                "Historical per-year .pt checkpoints were not persisted on disk (only 2025end live .pt and OOS score cache); reproducibility verified directly via TS-T13-A2 live fold retraining",
            ],
        },
        {
            "asset_id": "D3_Market_Panel_2026_Observed",
            "data_source": "BaoStock + CSI500 2026 Members",
            "dataset_version": "holdout_2026",
            "path": str(panel_2026_path()),
            "coverage": f"{panel_26_meta['cal_range'][0]}..{panel_26_meta['cal_range'][1]} ({panel_26_meta['n_signals']} signals {panel_26_meta['signal_range'][0]}..{panel_26_meta['signal_range'][1]})",
            "available_at": "signal_date close",
            "snapshot": "2026-12-08",
            "transformations": "Same V2PanelData schema",
            "consumer": "TS-T13-F supplementary previously-observed 2026 review ONLY (excluded from confirmation)",
            "fingerprint_sha256": panel_26_meta["sha256"],
            "known_limitations": ["Incomplete 2026 year: ends 2026-12-08; previously observed during V2/T06 audits"],
        },
        {
            "asset_id": "D4_CNINFO_Risk_Notices_2010_2026",
            "data_source": "CNINFO Official Disclosure API (fxts, tbclts, cqdq, bcgz)",
            "dataset_version": "TS-T07 CninfoV2 Sharded Resumable Index",
            "path": str(norm_dir),
            "coverage": "2010-01-04..2025-12-31 (48,022 raw rows across 4 categories) + 2026 partial (2,716 rows)",
            "available_at": "Strict 3-clock PIT (`first_tradable_date(..., pipeline_mode='close_only', date_only_rule='after_close')`)",
            "snapshot": "TS-T07 normalized parquets",
            "transformations": "Deterministic dedup by document_id + frozen 10-category regex/source_category risk classifier",
            "consumer": "TS-T13-B Standalone P2 Producer (`S2_P2_Title_Rules_HardExcl`)",
            "fingerprint_sha256": hashlib.sha256(json.dumps({k: v.get("2010_2025", {}).get("sha256", "") for k, v in cninfo_audit.items()}, sort_keys=True).encode()).hexdigest(),
            "known_limitations": [
                "Includes date-only timestamps on older records (conservatively mapped via date_only_rule='after_close')",
                "Category `bcgz` includes routine typo corrections filtered out by `OTHER_NON_MATERIAL` rule",
            ],
        },
    ]

    a1_res = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "weekend_rows_in_calendar": n_weekends,
        "industry_pit_audit": ind_audit,
        "bars_audit_warnings": bars_warnings,
        "panel_13y_integrity": {
            "cal_range": [str(cal[0]), str(cal[-1])],
            "n_cal_days": int(n_cal),
            "n_unique_historical_stocks": int(len(panel.stock_codes)),
            "unique_sids_dev_2013_2021": int(len(uniq_sids_dev)),
            "unique_sids_conf_2022_2025": int(len(uniq_sids_conf)),
            "sids_exited_after_dev": int(only_dev_sids),
            "sids_entered_in_conf": int(only_conf_sids),
            "delisted_or_exited_before_2025_end": delisted_before_2025_end,
            "delisted_or_exited_in_dev": delisted_in_dev,
            "dev_valid_mask_min_med_max": [int(vm_counts_dev.min()), int(np.median(vm_counts_dev)), int(vm_counts_dev.max())],
            "dev_sig_eligible_min_med_max": [int(el_counts_dev.min()), int(np.median(el_counts_dev)), int(el_counts_dev.max())],
            "conf_valid_mask_min_med_max": [int(vm_counts_conf.min()), int(np.median(vm_counts_conf)), int(vm_counts_conf.max())],
            "conf_sig_eligible_min_med_max": [int(el_counts_conf.min()), int(np.median(el_counts_conf)), int(el_counts_conf.max())],
            "unknown_industry_rate_dev_pct": round(100.0 * unknown_ind_rate_dev, 4),
            "unknown_industry_rate_conf_pct": round(100.0 * unknown_ind_rate_conf, 4),
            "float_mv_nan_rate_dev_pct": round(100.0 * fmv_nan_dev, 4),
            "float_mv_nan_rate_conf_pct": round(100.0 * fmv_nan_conf, 4),
            "trailing_amt_nan_rate_dev_pct": round(100.0 * amt_nan_dev, 4),
            "x_seq_nan_rate_dev_pct": round(100.0 * xseq_nan_dev, 6),
            "x_stat_nan_rate_dev_pct": round(100.0 * xstat_nan_dev, 6),
        },
        "panel_2026_meta": panel_26_meta,
        "cninfo_metadata_audit": cninfo_audit,
        "lineage_manifest": lineage_manifest,
    }
    (out_dir / "t13_a1_data_lineage_manifest.json").write_text(json.dumps(a1_res, indent=2, ensure_ascii=False), encoding="utf-8")
    return a1_res


def run_a2_model_training_audit(panel, scores_a1: np.ndarray, out_dir: Path) -> Dict[str, Any]:
    print("[TS-T13-A2] Auditing Walk-Forward Purge Gaps & Independently Reproducing 2021 TS-CSNet Fold (3 seeds)...", flush=True)
    sig = np.asarray(panel.signal_dates).astype(str)
    end = np.asarray(panel.label_end_dates).astype(str)

    # 1. Verify strict `<` purge gap across ALL 13 years (2013..2025 schedule dates ONLY — zero 2022+ score evaluation!)
    purge_audit = []
    any_purge_violation = False
    for yr in range(2013, 2026):
        tr, va, te = compute_rolling_splits_v2(panel, yr, train_years_window=3, val_weeks=24, strict_lt=True)
        max_tr_end = max(end[tr].tolist())
        min_va_sig = min(sig[va].tolist())
        max_va_end = max(end[va].tolist())
        min_te_sig = min(sig[te].tolist())
        ok_tv = max_tr_end < min_va_sig
        ok_vt = max_va_end < min_te_sig
        if not (ok_tv and ok_vt):
            any_purge_violation = True
        purge_audit.append({
            "test_year": yr,
            "n_train_weeks": int(len(tr)),
            "n_val_weeks": int(len(va)),
            "n_test_weeks": int(len(te)),
            "max_train_label_end": max_tr_end,
            "min_val_signal_date": min_va_sig,
            "max_val_label_end": max_va_end,
            "min_test_signal_date": min_te_sig,
            "strict_purge_train_val_ok": ok_tv,
            "strict_purge_val_test_ok": ok_vt,
        })

    # 2. Verify residual label matrix causality: perturbing 2022+ y_raw must NOT change any <=2021 residual label!
    y_res_orig, y_rank_orig = compute_residual_label_matrices(panel, include_beta=True)
    dev_mask_k = sig <= "2021-12-31"
    orig_y_post = panel.y_raw[~dev_mask_k].copy()
    panel.y_raw[~dev_mask_k] = 99.0
    y_res_pert, y_rank_pert = compute_residual_label_matrices(panel, include_beta=True)
    panel.y_raw[~dev_mask_k] = orig_y_post
    res_lbl_future_inv = bool(
        np.allclose(
            np.nan_to_num(y_res_orig[dev_mask_k], nan=0.0),
            np.nan_to_num(y_res_pert[dev_mask_k], nan=0.0),
            atol=1e-7,
        )
    )

    # 3. LIVE INDEPENDENT REPRODUCTION of DEV Fold 2021 (M5_TSCSNet, 3 seeds 42/102/202, target=residual_ind_mv_vol_beta)
    t_rep0 = time.time()
    cfg_2021 = V2ResearchConfig(
        version_tag="T13-A2-REPRO-2021",
        cache_path=panel_13y_path(),
        output_dir=out_dir,
        test_years=(2021,),
        dev_years=(2021,),
        confirm_years=(2022, 2023, 2024, 2025),
        target_mode="residual_ind_mv_vol_beta",
    )
    res_2021 = run_neural_rolling_v2("M5_TSCSNet", panel, cfg_2021, verbose=True, max_workers=1)
    repro_sec = round(time.time() - t_rep0, 2)

    # Compare reproduced 2021 scores against cached `res_label_oos_scores_13y.npz`
    _, _, te_2021 = compute_rolling_splits_v2(panel, 2021, train_years_window=3, val_weeks=24, strict_lt=True)
    pearsons, spearmans, max_diffs, mean_diffs, ic_cached, ic_repro = [], [], [], [], [], []
    for k in te_2021:
        vm = panel.valid_mask[k] & np.isfinite(scores_a1[k]) & np.isfinite(res_2021.oos_scores[k])
        if int(vm.sum()) < 50:
            continue
        sc_c = scores_a1[k, vm].astype(np.float64)
        sc_r = res_2021.oos_scores[k, vm].astype(np.float64)
        pearsons.append(float(pearsonr(sc_c, sc_r).statistic))
        spearmans.append(float(spearmanr(sc_c, sc_r).statistic))
        max_diffs.append(float(np.max(np.abs(sc_c - sc_r))))
        mean_diffs.append(float(np.mean(np.abs(sc_c - sc_r))))
        lm = panel.label_valid[k] & vm
        if int(lm.sum()) >= 50:
            y = panel.y_raw[k, lm].astype(np.float64)
            ic_cached.append(float(spearmanr(scores_a1[k, lm], y).statistic))
            ic_repro.append(float(spearmanr(res_2021.oos_scores[k, lm], y).statistic))

    mean_p = float(np.mean(pearsons))
    mean_sp = float(np.mean(spearmans))
    max_abs_d = float(np.max(max_diffs))
    if mean_p > 0.999 and max_abs_d < 1e-3:
        repro_status = "MODEL_REPRODUCIBLE_EXACT"
    elif mean_p > 0.95:
        repro_status = "MODEL_REPRODUCIBLE"
    elif mean_p > 0.80:
        repro_status = "PARTIALLY_REPRODUCIBLE"
    else:
        repro_status = "SCORE_REPLAY_ONLY"

    # Check live checkpoint existence
    live_pt = ROOT / "outputs" / "live_tscsnet_2025end.pt"
    main_live_pt = Path(r"D:\QuantProjects\tscs-alpha\outputs\live_tscsnet_2025end.pt")
    pt_used = live_pt if live_pt.exists() else main_live_pt
    pt_info = {"exists": pt_used.exists(), "path": str(pt_used)}
    if pt_used.exists():
        import torch
        ckpt = torch.load(pt_used, map_location="cpu", weights_only=False)
        pt_info["type"] = str(type(ckpt).__name__)
        if isinstance(ckpt, dict):
            pt_info["keys"] = list(ckpt.keys())[:15]

    a2_res = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "any_purge_gap_violation_2013_2025": any_purge_violation,
        "residual_label_future_perturbation_invariant": res_lbl_future_inv,
        "purge_audit_table": purge_audit,
        "live_2021_fold_reproduction": {
            "model_name": "M5_TSCSNet",
            "target_mode": "residual_ind_mv_vol_beta",
            "seeds": [42, 102, 202],
            "num_params": int(res_2021.num_params),
            "elapsed_sec": repro_sec,
            "repro_val_res_ic": round(float(res_2021.yearly_val_ic[2021]), 5),
            "cached_meta_val_res_ic": 0.07007,
            "n_2021_weeks_compared": len(pearsons),
            "mean_cs_pearson_vs_cached": round(mean_p, 6),
            "mean_cs_spearman_vs_cached": round(mean_sp, 6),
            "mean_abs_score_diff": round(float(np.mean(mean_diffs)), 6),
            "max_abs_score_diff": round(max_abs_d, 6),
            "cached_2021_mean_raw_rank_ic": round(float(np.mean(ic_cached)), 5),
            "repro_2021_mean_raw_rank_ic": round(float(np.mean(ic_repro)), 5),
            "reproducibility_classification": repro_status,
        },
        "live_2025end_checkpoint": pt_info,
    }
    (out_dir / "t13_a2_model_training_audit.json").write_text(json.dumps(a2_res, indent=2, ensure_ascii=False), encoding="utf-8")
    return a2_res


def run_a3_a4_portfolio_and_execution_audit(panel, scores_a1: np.ndarray, out_dir: Path) -> Dict[str, Any]:
    print("[TS-T13-A3/A4] Auditing Constraints (S0/S1/S2) & Execution Realism (OpenPrevW vs ClosePrevW vs 100-Lot vs Delay)...", flush=True)
    cfg = V2ResearchConfig(
        version_tag="T13-AUDIT-DEV",
        cache_path=panel_13y_path(),
        output_dir=out_dir,
        test_years=WF_YEARS,
        dev_years=WF_YEARS,
        confirm_years=(2022, 2023, 2024, 2025),
    )
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)
    p2_hook = _make_p2_hook(panel)

    # Factory for S0 (Frozen V2.0), S1 (B0_Prime_T09_FixedProj), S2 (P2_Title_Rules_HardExcl)
    def _make_s0():
        return make_soft_tilt_v2_weight_fn(
            scores_a1, cfg, base_method="raw_float_mv_cap2", float_mv_cap=0.02,
            score_std_mode="within_industry", orth_strength=0.35, tilt_mode="exp",
            gamma=1.5, cap_mult=6.0, tail_drop_pct=0.50, ind_dev_cap=0.015,
            max_stock_weight=0.030, apply_max_cap=True,
        )

    def _make_s1(sink=None):
        return make_t07_portfolio_weight_fn(
            scores_a1, cfg, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20,
            beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp",
            exact_ind_projection=True, ind_dev_cap=0.015, max_stock_weight=0.030,
            transmission_sink=sink,
        )

    def _make_s2(sink=None, risk_sink=None):
        return make_t07_portfolio_weight_fn(
            scores_a1, cfg, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20,
            beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp",
            exact_ind_projection=True, ind_dev_cap=0.015, max_stock_weight=0.030,
            risk_policy_hook=p2_hook, risk_audit_sink=risk_sink, transmission_sink=sink,
        )

    # A3: Detailed Constraint & Beta Audit across L8..L12 + Daily Drifted Holdings on DEV 2016-2021
    a3_summary: Dict[str, Any] = {}
    viol_rows: List[Dict[str, Any]] = []
    for s_tag, mk_fn in [("S0_Frozen_V2", lambda: (_make_s0(), None, None)),
                         ("S1_B0_Prime_T09", lambda: (_make_s1(sink := []), sink, None)),
                         ("S2_P2_HardExcl", lambda: (_make_s2(sink := [], rsink := []), sink, rsink))]:
        wfn, tsink, rsink = mk_fn()
        bt_orig = run_v2_backtest(f"{s_tag}_orig", panel, wfn, cfg)

        # Re-run via audit engine Mode 0 to confirm bit-for-bit equality and grab targets + daily snapshots
        wfn2, tsink2, rsink2 = mk_fn()
        bt_m0, info_m0 = run_execution_audit_backtest(f"{s_tag}_m0", panel, wfn2, cfg, exec_mode="open_prev_w_open_exec")
        max_nav_diff_m0 = float(np.max(np.abs(bt_orig.nav - bt_m0.nav)))

        # Inspect constraint compliance at every rebalance
        tgt_stock_viols, exec_stock_viols, drift_stock_viols = 0, 0, 0
        tgt_ind_viols, exec_ind_viols = 0, 0
        beta_pren_viols, beta_postn_viols, beta_exec_viols = 0, 0, 0
        max_tgt_w, max_exec_w, max_drift_w = 0.0, 0.0, 0.0
        max_tgt_ind_dev, max_exec_ind_dev = 0.0, 0.0
        betas_pren, betas_postn, betas_exec = [], [], []
        risk_tgt_leak_n, risk_exec_locked_n = 0, 0

        for idx_r, k in enumerate(rebal_indices):
            if idx_r >= len(bt_m0.rebal_weights):
                break
            k = int(k)
            vm = panel.valid_mask[k] & np.isfinite(scores_a1[k])
            slots = np.where(vm)[0]
            sids = panel.member_idx[k, slots].astype(int)
            wb = compute_base_weights(panel, k, vm, method="raw_float_mv_cap2", float_mv_cap=0.02)[slots]
            ind_a = panel.industry_id[k, slots].astype(int)
            betas_k = estimate_pit_stock_betas_v3(panel, k, slots, method="ewma_shrunk")

            wt_d = info_m0["rebal_target_weights"][idx_r]
            we_d = bt_m0.rebal_weights[idx_r]
            wt_v = np.array([wt_d.get(int(s), 0.0) for s in sids])
            we_v = np.array([we_d.get(int(s), 0.0) for s in sids])

            mw_t = float(max(wt_d.values())) if wt_d else 0.0
            mw_e = float(max(we_d.values())) if we_d else 0.0
            max_tgt_w = max(max_tgt_w, mw_t)
            max_exec_w = max(max_exec_w, mw_e)
            if mw_t > 0.030001:
                tgt_stock_viols += 1
            if mw_e > 0.030001:
                exec_stock_viols += 1

            ind_t = max((abs(float(wt_v[ind_a == g].sum() - wb[ind_a == g].sum())) for g in np.unique(ind_a) if g >= 0), default=0.0)
            ind_e = max((abs(float(we_v[ind_a == g].sum() - wb[ind_a == g].sum())) for g in np.unique(ind_a) if g >= 0), default=0.0)
            max_tgt_ind_dev = max(max_tgt_ind_dev, ind_t)
            max_exec_ind_dev = max(max_exec_ind_dev, ind_e)
            if ind_t > 0.01501:
                tgt_ind_viols += 1
            if ind_e > 0.01501:
                exec_ind_viols += 1

            b_postn = float(betas_k @ wt_v) / max(float(wt_v.sum()), 1e-12)
            b_exec = float(betas_k @ we_v) / max(float(we_v.sum()), 1e-12)
            betas_postn.append(b_postn)
            betas_exec.append(b_exec)
            if b_postn < 0.9499 or b_postn > 1.0501:
                beta_postn_viols += 1
            if b_exec < 0.9499 or b_exec > 1.0501:
                beta_exec_viols += 1

            b_pren = np.nan
            if tsink2 is not None and idx_r < len(tsink2):
                w_ab = tsink2[idx_r]["w_after_beta"]
                b_pren = float(betas_k @ w_ab)
                betas_pren.append(b_pren)
                if b_pren < 0.9499 or b_pren > 1.0501:
                    beta_pren_viols += 1

            viol_rows.append({
                "strategy": s_tag, "rebal_date": bt_m0.rebal_dates[idx_r],
                "max_tgt_w": round(mw_t, 5), "max_exec_w": round(mw_e, 5),
                "max_tgt_ind_dev": round(ind_t, 5), "max_exec_ind_dev": round(ind_e, 5),
                "exante_beta_pre_ntr": round(b_pren, 4) if np.isfinite(b_pren) else np.nan,
                "exante_beta_post_ntr_target": round(b_postn, 4),
                "exante_beta_executed": round(b_exec, 4),
            })

        # Daily drifted single-stock cap check
        for _, snap_w, _ in info_m0["daily_holdings_snapshot"]:
            if snap_w:
                mw_d = float(max(snap_w.values()))
                max_drift_w = max(max_drift_w, mw_d)
                if mw_d > 0.030001:
                    drift_stock_viols += 1

        if rsink2 is not None:
            for rec in rsink2:
                if rec["w_target_final"] > 1e-10:
                    risk_tgt_leak_n += 1
            # Check how many triggered held stocks remained > 0 at exec due to can_sell_open == False
            for idx_r, k in enumerate(rebal_indices):
                if idx_r >= len(bt_m0.rebal_weights):
                    break
                k = int(k)
                we_d = bt_m0.rebal_weights[idx_r]
                for rec in rsink2:
                    if rec["k"] == k and we_d.get(int(rec["sid"]), 0.0) > 1e-10:
                        risk_exec_locked_n += 1

        n_reb = len(rebal_indices)
        a3_summary[s_tag] = {
            "exact_repro_diff_vs_run_v2_backtest": max_nav_diff_m0,
            "n_rebalances": n_reb,
            "single_stock_cap_3pct": {
                "target_violations": tgt_stock_viols, "max_target_w": round(max_tgt_w, 5),
                "exec_violations": exec_stock_viols, "max_exec_w": round(max_exec_w, 5),
                "daily_drifted_violations_sampled": drift_stock_viols, "max_daily_drifted_w": round(max_drift_w, 5),
            },
            "industry_cap_1_5pct": {
                "target_violations": tgt_ind_viols, "max_target_ind_dev": round(max_tgt_ind_dev, 5),
                "exec_violations": exec_ind_viols, "max_exec_ind_dev": round(max_exec_ind_dev, 5),
            },
            "beta_bounds_095_105": {
                "pre_ntr_violations": beta_pren_viols if betas_pren else None,
                "pre_ntr_mean_min_max": [round(float(np.mean(betas_pren)), 4), round(float(np.min(betas_pren)), 4), round(float(np.max(betas_pren)), 4)] if betas_pren else None,
                "post_ntr_target_violations": beta_postn_viols,
                "post_ntr_target_mean_min_max": [round(float(np.mean(betas_postn)), 4), round(float(np.min(betas_postn)), 4), round(float(np.max(betas_postn)), 4)],
                "executed_holdings_violations": beta_exec_viols,
                "executed_mean_min_max": [round(float(np.mean(betas_exec)), 4), round(float(np.min(betas_exec)), 4), round(float(np.max(betas_exec)), 4)],
                "ex_post_realized_beta": round(float(bt_m0.metrics["ExPost_Beta"]), 4),
            },
            "risk_exclusion_audit": {
                "n_triggered_stock_rebals": len(rsink2) if rsink2 is not None else 0,
                "target_weight_leakage_gt0": risk_tgt_leak_n,
                "executed_locked_unsellable_gt0": risk_exec_locked_n,
                "qp_conflicts_logged": len(info_m0["end_state"].get("risk_conflicts", [])),
            },
            "delisted_and_suspension_audit": {
                "delisted_locked_days": info_m0["delisted_locked_days"],
                "delisted_sids_touched": [str(panel.stock_codes[i]) for i in info_m0["delisted_sids_touched"]],
                "long_susp_holding_days_gt20d": info_m0["long_susp_holding_days_gt20d"],
                "max_capital_conservation_err": info_m0["max_conservation_err"],
            },
        }

    pd.DataFrame(viol_rows).to_csv(out_dir / "t13_a3_constraint_violations_dev.csv", index=False)

    # A4: Execution Realism Comparison (OpenPrevW vs ClosePrevW vs 100-Lot PreOrder vs CloseD Delay) on S0, S1, S2!
    exec_rows: List[Dict[str, Any]] = []
    mode_bts: Dict[Tuple[str, str], Any] = {}
    for mode_tag in ("open_prev_w_open_exec", "close_prev_w_open_exec", "close_preorder_100lot_open_exec", "close_prev_w_close_exec"):
        for s_tag, mk in [("S0_Frozen_V2", _make_s0), ("S1_B0_Prime_T09", _make_s1), ("S2_P2_HardExcl", _make_s2)]:
            bt_e, info_e = run_execution_audit_backtest(f"{s_tag}_{mode_tag}", panel, mk(), cfg, exec_mode=mode_tag)
            mode_bts[(mode_tag, s_tag)] = bt_e
            me = full_portfolio_metrics(bt_e.dates, bt_e.nav, bt_e.bench_nav, WF_START, WF_END, bt_e.rebal_dates, bt_e.rebal_turnovers)
            exec_rows.append({
                "exec_mode": mode_tag, "strategy": s_tag,
                "ann_excess_geo": round(me["Ann_Excess_Geo"], 6),
                "ir": round(me["IR"], 4), "te": round(me["TE"], 5),
                "rel_maxdd": round(me["Rel_MaxDD"], 5), "beta": round(me["Beta"], 4),
                "turnover_1w": round(me["Ann_OneWay_Turnover"], 4),
                "avg_cash_pct": info_e["avg_cash_ratio_pct"],
                "avg_unfilled_buy_pct": info_e["avg_unfilled_buy_pct"],
                "avg_locked_sell_pct": info_e["avg_locked_sell_pct"],
                "max_cons_err": info_e["max_conservation_err"],
            })

    # Compute exact paired delta (S2 - S1) under every execution realism mode + delta vs OpenPrevW baseline!
    exec_paired_summary: Dict[str, Any] = {}
    for mode_tag in ("open_prev_w_open_exec", "close_prev_w_open_exec", "close_preorder_100lot_open_exec", "close_prev_w_close_exec"):
        bt1 = mode_bts[(mode_tag, "S1_B0_Prime_T09")]
        bt2 = mode_bts[(mode_tag, "S2_P2_HardExcl")]
        pr = paired_strategy_comparison(bt1.dates, bt2.nav, bt1.nav, bt1.bench_nav, WF_START, WF_END, n_boot=400)
        # Also compare S1 under mode_tag vs S1 under frozen open_prev_w_open_exec
        bt1_base = mode_bts[("open_prev_w_open_exec", "S1_B0_Prime_T09")]
        bt2_base = mode_bts[("open_prev_w_open_exec", "S2_P2_HardExcl")]
        exec_paired_summary[mode_tag] = {
            "s1_delta_vs_frozen_open_prev_w_bps": round((bt1.metrics["Ann_Excess"] - bt1_base.metrics["Ann_Excess"]) * 1e4, 2),
            "s2_delta_vs_frozen_open_prev_w_bps": round((bt2.metrics["Ann_Excess"] - bt2_base.metrics["Ann_Excess"]) * 1e4, 2),
            "s2_minus_s1_delta_bps": round(pr["geo_excess_diff"] * 1e4, 2),
            "s2_minus_s1_ir_diff": round(pr["ir_diff"], 4),
            "s2_minus_s1_nw_t": round(pr["arith_diff_nw_t"], 3),
            "s2_minus_s1_nw_p": round(pr["arith_diff_nw_p"], 5),
        }

    # Check delisted 100% write-down haircut stress on S1 and S2
    bt_s1_hc, _ = run_execution_audit_backtest("S1_delist_hc100", panel, _make_s1(), cfg, exec_mode="open_prev_w_open_exec", delisted_haircut=1.0)
    bt_s2_hc, _ = run_execution_audit_backtest("S2_delist_hc100", panel, _make_s2(), cfg, exec_mode="open_prev_w_open_exec", delisted_haircut=1.0)
    delist_stress = {
        "s1_ann_excess_no_haircut": round(mode_bts[("open_prev_w_open_exec", "S1_B0_Prime_T09")].metrics["Ann_Excess"], 6),
        "s1_ann_excess_100pct_delist_haircut": round(bt_s1_hc.metrics["Ann_Excess"], 6),
        "s2_ann_excess_no_haircut": round(mode_bts[("open_prev_w_open_exec", "S2_P2_HardExcl")].metrics["Ann_Excess"], 6),
        "s2_ann_excess_100pct_delist_haircut": round(bt_s2_hc.metrics["Ann_Excess"], 6),
    }

    # Check 50x 2022+ price perturbation invariance on S1 & S2
    cal_str = np.asarray(panel.cal_dates).astype(str)
    m22 = cal_str > WF_END
    o0, c0, b0 = panel.hfq_open[m22].copy(), panel.hfq_close[m22].copy(), panel.bench_h00905[m22].copy()
    panel.hfq_open[m22] *= 50.0; panel.hfq_close[m22] *= 50.0; panel.bench_h00905[m22] *= 50.0
    bt_s1_p, _ = run_execution_audit_backtest("S1_pert2022", panel, _make_s1(), cfg, exec_mode="open_prev_w_open_exec")
    bt_s2_p, _ = run_execution_audit_backtest("S2_pert2022", panel, _make_s2(), cfg, exec_mode="open_prev_w_open_exec")
    panel.hfq_open[m22], panel.hfq_close[m22], panel.bench_h00905[m22] = o0, c0, b0
    pert_inv = bool(
        np.allclose(bt_s1_p.nav, mode_bts[("open_prev_w_open_exec", "S1_B0_Prime_T09")].nav, atol=1e-12)
        and np.allclose(bt_s2_p.nav, mode_bts[("open_prev_w_open_exec", "S2_P2_HardExcl")].nav, atol=1e-12)
    )

    pd.DataFrame(exec_rows).to_csv(out_dir / "t13_a4_execution_realism_modes.csv", index=False)
    a34_res = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "a3_constraints_summary": a3_summary,
        "a4_execution_modes": exec_rows,
        "a4_execution_paired_delta": exec_paired_summary,
        "a4_delisted_haircut_stress": delist_stress,
        "a4_invariant_to_50x_2022_price_perturbation": pert_inv,
    }
    (out_dir / "t13_a3_a4_portfolio_execution_audit.json").write_text(json.dumps(a34_res, indent=2, ensure_ascii=False), encoding="utf-8")
    return a34_res


def main() -> None:
    t0 = time.time()
    out_dir = t13_out_dir("audit")
    panel = load_v2_panel(panel_13y_path())
    scores_a1 = np.load(scores_a1_13y_path())["oos_scores"]

    a1 = run_a1_data_lineage_audit(panel, out_dir)
    a2_p = out_dir / "t13_a2_model_training_audit.json"
    if a2_p.exists():
        print("[TS-T13-A2] Reusing verified live 2021 fold reproduction from disk...", flush=True)
        a2 = json.loads(a2_p.read_text(encoding="utf-8"))
    else:
        a2 = run_a2_model_training_audit(panel, scores_a1, out_dir)
    a34 = run_a3_a4_portfolio_and_execution_audit(panel, scores_a1, out_dir)

    print("\n=== TS-T13-A AUDIT HEADLINES ===")
    print("A1 Industry PIT:", json.dumps(a1["industry_pit_audit"], ensure_ascii=False))
    print("A1 Panel 13y:", json.dumps(a1["panel_13y_integrity"], ensure_ascii=False))
    print("A2 2021 Live Repro:", json.dumps(a2["live_2021_fold_reproduction"], ensure_ascii=False))
    print("A3 S1 Constraints:", json.dumps(a34["a3_constraints_summary"]["S1_B0_Prime_T09"], ensure_ascii=False))
    print("A3 S2 Constraints:", json.dumps(a34["a3_constraints_summary"]["S2_P2_HardExcl"], ensure_ascii=False))
    print("A4 Execution Realism Paired Delta:", json.dumps(a34["a4_execution_paired_delta"], ensure_ascii=False))
    print("A4 Delisted Haircut Stress:", json.dumps(a34["a4_delisted_haircut_stress"], ensure_ascii=False))
    print("A4 2022 Perturbation Invariant:", a34["a4_invariant_to_50x_2022_price_perturbation"])
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
