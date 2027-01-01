"""TS-T13-C2/C3: Physical Sample Isolation Partitioner & Confirm Data Quality Auditor.

Physically splits monolithic historical caches (`panel_extended_2009_2025.npz`,
`res_label_oos_scores_13y.npz`, `cninfo_*_2010_2025.parquet`) into four physically isolated
partitions under `data/t13_isolated/`:
  1. `dev/`           : Physically truncated <= 2021-12-31 (ZERO 2022+ bytes! Cross-year
                        labels with `label_end_date > 2021-12-31` masked to NaN/False!).
  2. `confirm/`       : `2015-01-01 .. 2025-12-31` (exact Warm-Start + 180d Beta warmup +
                        2022-2025 CONFIRM, ZERO 2026+ bytes!) with structural metadata audit ONLY.
  3. `observed_2026/` : Isolated 2026 previously-observed snapshot (`2025-01-02 .. 2026-12-08`,
                        47 signal dates `2026-01-09 .. 2026-12-04`) + 2025-11..2026-12 CNINFO.
  4. `forward/`       : Clean `FORWARD_2027_PLUS` partition contract (`AWAITING_NEW_MARKET_DATA`).

STRICT GOVERNANCE:
  * During partitioning & C3 quality checks, ZERO 2022-2025 strategy returns, P2 post-event
    returns, IC, or portfolio NAV are ever computed or printed!
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.paths import (
    panel_13y_path,
    panel_2026_path,
    scores_a1_13y_path,
    scores_a1_2026_path,
    t07_data_dir,
    t13_data_dir,
    t13_out_dir,
)
from tscs_alpha.v3.risk_portfolio.p2_producer import (
    build_p2_risk_events_standalone,
    load_raw_cninfo_risk_indices,
)


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _slice_panel_and_scores_physically(
    panel_npz_path: Path,
    scores_npz_path: Path,
    min_cal_date: str,
    max_cal_date: str,
    out_panel_path: Path,
    out_scores_path: Path,
    mask_labels_beyond_max: bool = True,
) -> Dict[str, Any]:
    """Physically slice every daily and weekly tensor in V2PanelData + OOS scores to [min_cal_date, max_cal_date]."""
    z = np.load(panel_npz_path, allow_pickle=False)
    sc_full = np.load(scores_npz_path, allow_pickle=False)["oos_scores"]

    cal = np.asarray(z["cal_dates"]).astype(str)
    d_keep = np.where((cal >= min_cal_date) & (cal <= max_cal_date))[0]
    if len(d_keep) == 0:
        raise ValueError(f"Empty calendar slice for [{min_cal_date}, {max_cal_date}]")
    d0, d1 = int(d_keep[0]), int(d_keep[-1])
    new_cal = z["cal_dates"][d0 : d1 + 1]

    sig = np.asarray(z["signal_dates"]).astype(str)
    exe = np.asarray(z["exec_dates"]).astype(str)
    # Keep schedule weeks whose signal_date is within [min_cal_date, max_cal_date] and exec_date <= max_cal_date
    # (for strict physical isolation so exec_cal_idx never points beyond max_cal_date!)
    k_keep = np.where((sig >= min_cal_date) & (sig <= max_cal_date) & (exe >= min_cal_date) & (exe <= max_cal_date))[0]

    new_sig_cal = z["signal_cal_idx"][k_keep].astype(np.int32) - d0
    new_exe_cal = z["exec_cal_idx"][k_keep].astype(np.int32) - d0

    raw_lbl_end_cal = z["label_end_cal_idx"][k_keep].astype(np.int32)
    raw_lbl_end_dt = z["label_end_dates"][k_keep].copy()
    new_y_raw = z["y_raw"][k_keep].copy()
    new_y_norm = z["y_norm"][k_keep].copy()
    new_y_rank = z["y_rank"][k_keep].copy()
    new_lbl_valid = z["label_valid"][k_keep].copy()

    n_masked_cross_boundary_weeks = 0
    new_lbl_end_cal = np.full_like(raw_lbl_end_cal, -1)
    for i_k in range(len(k_keep)):
        ec = int(raw_lbl_end_cal[i_k])
        ed = str(raw_lbl_end_dt[i_k])
        if ec < 0 or ed == "" or (mask_labels_beyond_max and ed > max_cal_date) or ec > d1 or ec < d0:
            if ec >= 0 and ed > max_cal_date:
                n_masked_cross_boundary_weeks += 1
            new_lbl_end_cal[i_k] = -1
            raw_lbl_end_dt[i_k] = ""
            if mask_labels_beyond_max:
                new_y_raw[i_k, :] = np.nan
                new_y_norm[i_k, :] = 0.0
                new_y_rank[i_k, :] = 0.0
                new_lbl_valid[i_k, :] = False
        else:
            new_lbl_end_cal[i_k] = ec - d0

    # Shift last_active_cal_idx relative to d0 (clamping stocks whose last active day is after d1 to new len-1
    # so NO future delisting date beyond max_cal_date leaks into the partition!)
    raw_last_act = z["last_active_cal_idx"].astype(np.int32)
    new_n_days = len(new_cal)
    new_last_act = np.where(
        raw_last_act < d0,
        -1,
        np.where(raw_last_act > d1, new_n_days - 1, raw_last_act - d0),
    ).astype(np.int32)

    out_panel_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_panel_path,
        signal_dates=z["signal_dates"][k_keep],
        exec_dates=z["exec_dates"][k_keep],
        label_end_dates=raw_lbl_end_dt,
        signal_cal_idx=new_sig_cal,
        exec_cal_idx=new_exe_cal,
        label_end_cal_idx=new_lbl_end_cal,
        member_idx=z["member_idx"][k_keep],
        valid_mask=z["valid_mask"][k_keep],
        sig_eligible=z["sig_eligible"][k_keep],
        label_valid=new_lbl_valid,
        X_seq=z["X_seq"][k_keep],
        X_stat=z["X_stat"][k_keep],
        X_tab=z["X_tab"][k_keep],
        y_raw=new_y_raw,
        y_norm=new_y_norm,
        y_rank=new_y_rank,
        raw_float_mv=z["raw_float_mv"][k_keep],
        trailing_amt_20d=z["trailing_amt_20d"][k_keep],
        industry_id=z["industry_id"][k_keep],
        industry_names=z["industry_names"],
        cal_dates=new_cal,
        stock_codes=z["stock_codes"],
        hfq_open=z["hfq_open"][d0 : d1 + 1],
        hfq_close=z["hfq_close"][d0 : d1 + 1],
        can_buy_open=z["can_buy_open"][d0 : d1 + 1],
        can_sell_open=z["can_sell_open"][d0 : d1 + 1],
        last_active_cal_idx=new_last_act,
        bench_h00905=z["bench_h00905"][d0 : d1 + 1],
        bench_000905=z["bench_000905"][d0 : d1 + 1],
    )
    sc_sliced = sc_full[k_keep]
    np.savez_compressed(out_scores_path, oos_scores=sc_sliced)

    return {
        "panel_path": str(out_panel_path),
        "panel_sha256": _sha256_file(out_panel_path),
        "scores_path": str(out_scores_path),
        "scores_sha256": _sha256_file(out_scores_path),
        "cal_range": [str(new_cal[0]), str(new_cal[-1])],
        "n_cal_days": int(len(new_cal)),
        "signal_range": [str(z["signal_dates"][k_keep[0]]), str(z["signal_dates"][k_keep[-1]])],
        "exec_range": [str(z["exec_dates"][k_keep[0]]), str(z["exec_dates"][k_keep[-1]])],
        "n_schedule_weeks": int(len(k_keep)),
        "n_scores_finite_weeks": int(np.isfinite(sc_sliced).any(axis=1).sum()),
        "n_cross_boundary_labels_masked": int(n_masked_cross_boundary_weeks),
    }


def main() -> None:
    out_dir = t13_out_dir("data_prep")
    norm_dir = t07_data_dir("normalized")

    print("[TS-T13-C2/C3 1/4] Building Physically Isolated DEV Snapshot (<= 2021-12-31, ZERO 2022+ bytes)...", flush=True)
    dev_dir = t13_data_dir("dev")
    dev_panel_meta = _slice_panel_and_scores_physically(
        panel_13y_path(), scores_a1_13y_path(),
        min_cal_date="2009-01-01", max_cal_date="2021-12-31",
        out_panel_path=dev_dir / "panel_dev_2009_2021.npz",
        out_scores_path=dev_dir / "scores_a1_dev_2009_2021.npz",
        mask_labels_beyond_max=True,
    )
    raw_dev, raw_dev_meta = load_raw_cninfo_risk_indices(
        norm_dir, file_suffixes=("2010_2025",), min_pub_date="2010-01-01", max_pub_date="2021-12-31"
    )
    raw_dev_p = dev_dir / "cninfo_risk_raw_dev_2010_2021.parquet"
    raw_dev.to_parquet(raw_dev_p, index=False)
    dev_panel_meta["cninfo_raw_path"] = str(raw_dev_p)
    dev_panel_meta["cninfo_raw_sha256"] = _sha256_file(raw_dev_p)
    dev_panel_meta["cninfo_raw_rows"] = int(len(raw_dev))

    print("[TS-T13-C2/C3 2/4] Building Physically Isolated CONFIRM Snapshot (2015-2025, ZERO 2026+ bytes, NO returns computed)...", flush=True)
    conf_dir = t13_data_dir("confirm")
    conf_panel_meta = _slice_panel_and_scores_physically(
        panel_13y_path(), scores_a1_13y_path(),
        min_cal_date="2015-01-01", max_cal_date="2025-12-31",
        out_panel_path=conf_dir / "panel_confirm_2015_2025.npz",
        out_scores_path=conf_dir / "scores_a1_confirm_2015_2025.npz",
        mask_labels_beyond_max=True,
    )
    raw_conf, raw_conf_meta = load_raw_cninfo_risk_indices(
        norm_dir, file_suffixes=("2010_2025",), min_pub_date="2015-01-01", max_pub_date="2025-12-31"
    )
    raw_conf_p = conf_dir / "cninfo_risk_raw_confirm_2015_2025.parquet"
    raw_conf.to_parquet(raw_conf_p, index=False)
    conf_panel_meta["cninfo_raw_path"] = str(raw_conf_p)
    conf_panel_meta["cninfo_raw_sha256"] = _sha256_file(raw_conf_p)
    conf_panel_meta["cninfo_raw_rows"] = int(len(raw_conf))

    print("[TS-T13-C2/C3 3/4] Building OBSERVED_2026 & FORWARD_2027_PLUS Partitions...", flush=True)
    obs26_dir = t13_data_dir("observed_2026")
    obs26_panel_meta = _slice_panel_and_scores_physically(
        panel_2026_path(), scores_a1_2026_path(),
        min_cal_date="2025-01-01", max_cal_date="2026-12-31",
        out_panel_path=obs26_dir / "panel_observed_2026.npz",
        out_scores_path=obs26_dir / "scores_a1_observed_2026.npz",
        mask_labels_beyond_max=True,
    )
    raw_26, raw_26_meta = load_raw_cninfo_risk_indices(
        norm_dir, file_suffixes=("2010_2025", "2026"), min_pub_date="2025-11-01", max_pub_date="2026-12-31"
    )
    raw_26_p = obs26_dir / "cninfo_risk_raw_202511_2026.parquet"
    raw_26.to_parquet(raw_26_p, index=False)
    obs26_panel_meta["cninfo_raw_path"] = str(raw_26_p)
    obs26_panel_meta["cninfo_raw_sha256"] = _sha256_file(raw_26_p)
    obs26_panel_meta["cninfo_raw_rows"] = int(len(raw_26))

    fwd_dir = t13_data_dir("forward")
    fwd_contract = {
        "partition": "FORWARD_2027_PLUS",
        "status": "FORWARD_READY_AWAITING_NEW_MARKET_DATA",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "rule": "Strictly prospective data arriving AFTER final V3.0 freeze; zero backfilled history permitted.",
    }
    (fwd_dir / "forward_partition_manifest.json").write_text(json.dumps(fwd_contract, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[TS-T13-C2/C3 4/4] Running Strict Metadata-Only Confirm Data Quality Audit (ZERO 2022+ returns/IC/NAV)...", flush=True)
    # Audit universe coverage vs CNINFO org_id_map (1,710 stocks) and standalone P2 event metadata on 2022-2025!
    p_conf = load_v2_panel(conf_dir / "panel_confirm_2015_2025.npz")
    org_map_p = t07_data_dir("raw", "cninfo_v2") / "org_id_map.json"
    org_codes = set(json.loads(org_map_p.read_text(encoding="utf-8")).keys()) if org_map_p.exists() else set()
    panel_codes_6 = {str(c).split(".")[-1] for c in p_conf.stock_codes}
    conf_sig = np.asarray(p_conf.signal_dates).astype(str)
    k_2225 = [k for k, d in enumerate(conf_sig) if "2022-01-01" <= d <= "2025-12-31"]
    active_conf_sids = set(int(s) for s in p_conf.member_idx[k_2225][p_conf.valid_mask[k_2225]] if s >= 0)
    active_conf_codes_6 = {str(p_conf.stock_codes[s]).split(".")[-1] for s in active_conf_sids}
    missing_from_cninfo_org = sorted(active_conf_codes_6 - org_codes)

    # Check shard manifest completeness from manifest_cninfo_p0.json
    shard_m_p = t07_data_dir("raw", "cninfo_v2") / "manifest_cninfo_p0.json"
    shard_summary = {}
    if shard_m_p.exists():
        sm = json.loads(shard_m_p.read_text(encoding="utf-8"))
        for k_sh, v_sh in sm["shards"].items():
            c = v_sh["cat"]
            if c not in ("fxts", "tbclts", "cqdq", "bcgz"):
                continue
            st = shard_summary.setdefault(c, {"shards": 0, "complete": 0, "incomplete": 0, "mismatch": 0, "reported_total": 0, "unique_fetched": 0})
            st["shards"] += 1
            st["complete"] += int(bool(v_sh.get("complete")))
            st["incomplete"] += int(not bool(v_sh.get("complete")))
            rt, uq = int(v_sh.get("reported_total", 0)), int(v_sh.get("unique_fetched", 0))
            st["mismatch"] += int(rt != uq)
            st["reported_total"] += rt
            st["unique_fetched"] += uq

    # Build standalone P2 metadata counts for 2022-2025 (counts & categories ONLY — ZERO returns/NAV!)
    ev_conf_all, ev_conf_stats = build_p2_risk_events_standalone(
        raw_conf, p_conf.cal_dates, p_conf.stock_codes,
        min_pub_date="2021-11-15", max_pub_date="2025-12-31", max_first_tradable_date="2025-12-31",
        dedup_mode="severity_priority",
    )
    ev_2225 = ev_conf_all[ev_conf_all["pub_date"] >= "2022-01-01"].copy()
    ev_2225_mat = ev_2225[ev_2225["is_material_risk"]].copy()
    ev_2225_mat["pub_year"] = ev_2225_mat["pub_date"].str[:4]

    # Check A1 score availability across all 2022-2025 schedule weeks (strictly count finite scores, ZERO IC!)
    sc_conf = np.load(conf_dir / "scores_a1_confirm_2015_2025.npz")["oos_scores"]
    sc_finite_pct_2225 = float(np.mean(np.isfinite(sc_conf[k_2225][p_conf.valid_mask[k_2225]])))

    # Also check 2021-11-15..2021-12-31 cross-year warmup events entering Jan 2022!
    ev_warmup_21end = ev_conf_all[(ev_conf_all["pub_date"] >= "2021-11-15") & (ev_conf_all["pub_date"] <= "2021-12-31") & ev_conf_all["is_material_risk"]]

    c3_audit = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "governance_assertion": "METADATA_ONLY_ZERO_2022_2025_RETURNS_IC_OR_NAV_COMPUTED",
        "universe_mapping_2022_2025": {
            "n_confirm_schedule_weeks": int(len(k_2225)),
            "n_unique_active_csi500_stocks_2022_2025": int(len(active_conf_codes_6)),
            "cninfo_org_id_map_size": int(len(org_codes)),
            "active_2022_2025_stocks_missing_from_cninfo_org_map": missing_from_cninfo_org,
            "cninfo_universe_coverage_pct": round(100.0 * (1.0 - len(missing_from_cninfo_org) / max(len(active_conf_codes_6), 1)), 4),
            "a1_score_finite_coverage_2022_2025_pct": round(100.0 * sc_finite_pct_2225, 4),
        },
        "cninfo_raw_shard_completeness": shard_summary,
        "confirm_2022_2025_p2_event_metadata": {
            "producer_stats": ev_conf_stats,
            "n_2021_late_warmup_material_events": int(len(ev_warmup_21end)),
            "n_2022_2025_non_other_mapped_events": int(len(ev_2225)),
            "n_2022_2025_material_mapped_events": int(len(ev_2225_mat)),
            "n_2022_2025_material_unique_stocks": int(ev_2225_mat["security_id"].nunique()),
            "yearly_material_counts": {str(k): int(v) for k, v in ev_2225_mat["pub_year"].value_counts().sort_index().items()},
            "primary_category_counts": {str(k): int(v) for k, v in ev_2225_mat["primary_category"].value_counts().items()},
            "source_category_counts": {str(k): int(v) for k, v in ev_2225_mat["source_category"].value_counts().items()},
            "source_category_dependent_material_count": int((~ev_2225_mat["material_via_title_only"]).sum()),
        },
    }

    part_manifest = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "partitions": {
            "DEV": dev_panel_meta,
            "CONFIRM": conf_panel_meta,
            "OBSERVED_2026": obs26_panel_meta,
            "FORWARD": fwd_contract,
        },
        "whitelist_rules": {
            "dry_run_dev": ["DEV"],
            "execute_confirm": ["CONFIRM"],
            "supplementary_2026_post_confirm": ["OBSERVED_2026"],
            "forward_paper": ["FORWARD"],
        },
    }

    (t13_data_dir() / "partition_manifest.json").write_text(json.dumps(part_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "t13_c2_partition_manifest.json").write_text(json.dumps(part_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "t13_c3_confirm_data_quality_audit.json").write_text(json.dumps(c3_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== TS-T13-C2/C3 PARTITION & CONFIRM METADATA QUALITY SUMMARY ===")
    print("DEV physical cal range:", dev_panel_meta["cal_range"], "masked cross-year labels:", dev_panel_meta["n_cross_boundary_labels_masked"])
    print("CONFIRM physical cal range:", conf_panel_meta["cal_range"], "A1 finite %:", c3_audit["universe_mapping_2022_2025"]["a1_score_finite_coverage_2022_2025_pct"])
    print("CNINFO coverage of 2022-2025 active CSI500:", c3_audit["universe_mapping_2022_2025"]["cninfo_universe_coverage_pct"], "% missing:", missing_from_cninfo_org)
    print("CONFIRM 2022-2025 P2 material counts by year:", c3_audit["confirm_2022_2025_p2_event_metadata"]["yearly_material_counts"])
    print("CONFIRM 2022-2025 P2 primary categories:", c3_audit["confirm_2022_2025_p2_event_metadata"]["primary_category_counts"])


if __name__ == "__main__":
    main()
