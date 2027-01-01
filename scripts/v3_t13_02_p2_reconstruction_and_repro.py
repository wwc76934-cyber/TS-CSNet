"""TS-T13-B: Standalone P2 Reconstruction, Event-Study Filter Audit & L0-L10 DEV Reconciliation (2016-2021).

Independently rebuilds `P2_Title_Rules_HardExcl` directly from raw CNINFO indices
(`data/text_t07/normalized/cninfo_{fxts,tbclts,cqdq,bcgz}_2010_2025.parquet`, strictly <= 2021-12-31)
and compares across ALL 11 layers (L0..L10):
  1. `P2_Legacy_T09Parquet`        : Historical `t09_g_oof_risk_scores_2016_2021.parquet`
  2. `P2_Rebuilt_LegacyFilter`     : Rebuilt from raw CNINFO with T08's `k_pos` membership & `open[t0] > 0`
                                     filters (verifies 100% provenance of historical 4,256 / 704 / 1,136!)
  3. `P2_Standalone_PurePIT`       : Clean production standalone P2 with ZERO `open[t0]` suspension lookahead
                                     or `k_pos` event-study filtering (only pure PIT announcement + dynamic
                                     membership at rebalance date k!)
  4. Reconciles `1,136` vs `1,142` trigger count discrepancy explicitly!
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.backtest import get_oos_rebalance_indices_v2, run_v2_backtest
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import load_v2_panel
from tscs_alpha.v3.audit_engine import run_execution_audit_backtest
from tscs_alpha.v3.evaluation.protocol import full_portfolio_metrics, paired_strategy_comparison
from tscs_alpha.v3.paths import (
    panel_13y_path,
    scores_a1_13y_path,
    t07_data_dir,
    t09_out_dir,
    t13_out_dir,
)
from tscs_alpha.v3.risk_portfolio import build_event_risk_policy_hook, make_b0_prime_risk_weight_fn
from tscs_alpha.v3.risk_portfolio.p2_producer import (
    build_p2_risk_events_standalone,
    compute_p2_trigger_sets_by_rebal,
    load_raw_cninfo_risk_indices,
    make_standalone_p2_hook,
)

DEV_END = "2021-12-31"
WF_START = "2016-01-01"
WF_YEARS = tuple(range(2016, 2022))


def _apply_legacy_t08_event_filters(
    events_df: pd.DataFrame,
    panel,
    scores: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Replicate T08's exact event-study filter step to isolate every dropped announcement."""
    sig_cal_idx = np.asarray(panel.signal_cal_idx, dtype=int)
    sig_dates = np.asarray(panel.signal_dates).astype(str)
    n_cal = len(panel.cal_dates)

    k_members: Dict[int, set] = {}
    for k in range(len(sig_dates)):
        if sig_dates[k] < "2012-12-01" or sig_dates[k] > DEV_END:
            continue
        vm = panel.valid_mask[k] & np.isfinite(scores[k])
        slots = np.where(vm)[0]
        if len(slots) < 50:
            continue
        k_members[k] = set(int(s) for s in panel.member_idx[k, slots])

    keep_rows = []
    drop_t0_edge = 0
    drop_not_member_at_kpos = 0
    drop_open0_suspended_or_nan = 0
    dropped_suspended_examples: List[Dict[str, Any]] = []

    for r in events_df.itertuples(index=False):
        t0 = int(r.t_avail)
        sid = int(r.sid)
        if t0 < 2 or t0 >= n_cal - 2:
            drop_t0_edge += 1
            continue
        k_pos = int(np.searchsorted(sig_cal_idx, t0, side="left")) - 1
        if k_pos < 0 or k_pos not in k_members or sid not in k_members[k_pos]:
            drop_not_member_at_kpos += 1
            continue
        p_pre = float(panel.hfq_close[t0 - 1, sid])
        p_open0 = float(panel.hfq_open[t0, sid])
        if not (np.isfinite(p_pre) and p_pre > 0 and np.isfinite(p_open0) and p_open0 > 0):
            drop_open0_suspended_or_nan += 1
            if bool(r.is_material_risk) and str(r.pub_date) >= "2015-11-15" and len(dropped_suspended_examples) < 15:
                dropped_suspended_examples.append({
                    "document_id": str(r.document_id),
                    "security_id": str(r.security_id),
                    "pub_date": str(r.pub_date),
                    "first_tradable_at": str(r.first_tradable_at),
                    "primary_category": str(r.primary_category),
                    "title": str(r.title)[:80],
                })
            continue
        keep_rows.append(r._asdict())

    return pd.DataFrame(keep_rows), {
        "drop_t0_edge": drop_t0_edge,
        "drop_not_member_at_kpos": drop_not_member_at_kpos,
        "drop_open0_suspended_or_nan": drop_open0_suspended_or_nan,
        "dropped_suspended_material_examples": dropped_suspended_examples,
    }


def main() -> None:
    t0 = time.time()
    out_dir = t13_out_dir("p2_repro")
    panel = load_v2_panel(panel_13y_path())
    scores = np.load(scores_a1_13y_path())["oos_scores"]
    cal = np.asarray(panel.cal_dates).astype(str)
    cal_to_idx = {d: i for i, d in enumerate(cal)}

    cfg = V2ResearchConfig(
        version_tag="T13-B-P2-REPRO",
        cache_path=panel_13y_path(),
        output_dir=out_dir,
        test_years=WF_YEARS,
        dev_years=WF_YEARS,
        confirm_years=(2022, 2023, 2024, 2025),
    )
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)

    print("[TS-T13-B 1/4] Loading Legacy T09 Table & Raw CNINFO DEV Indices (<= 2021-12-31)...", flush=True)
    oof_t09 = pd.read_parquet(t09_out_dir("prediction") / "t09_g_oof_risk_scores_2016_2021.parquet")
    leg_wf = oof_t09[oof_t09["pub_date"].astype(str) >= "2015-11-15"].copy().reset_index(drop=True)
    leg_wf["t_avail"] = leg_wf["first_tradable_at"].astype(str).map(lambda d: cal_to_idx.get(d, -1))
    leg_wf = leg_wf[leg_wf["t_avail"] >= 0].copy().reset_index(drop=True)
    leg_mat = leg_wf[leg_wf["is_material_risk"]].copy().reset_index(drop=True)

    # Raw CNINFO load strictly <= 2021-12-31
    raw_df, raw_meta = load_raw_cninfo_risk_indices(
        t07_data_dir("normalized"),
        file_suffixes=("2010_2025",),
        min_pub_date="2013-01-01",
        max_pub_date=DEV_END,
    )

    # Build BOTH legacy-order dedup AND severity-priority dedup standalone events
    ev_pure_sev, stats_sev = build_p2_risk_events_standalone(
        raw_df, panel.cal_dates, panel.stock_codes,
        min_pub_date="2013-01-01", max_pub_date=DEV_END, max_first_tradable_date=DEV_END,
        dedup_mode="severity_priority",
    )
    ev_pure_legord, stats_legord = build_p2_risk_events_standalone(
        raw_df, panel.cal_dates, panel.stock_codes,
        min_pub_date="2013-01-01", max_pub_date=DEV_END, max_first_tradable_date=DEV_END,
        dedup_mode="legacy_cat_order",
    )

    print("[TS-T13-B 2/4] Auditing T08 Event-Study Filters (k_pos & open[t0]>0 suspension drops)...", flush=True)
    ev_rebuilt_legacy_filt, filt_audit = _apply_legacy_t08_event_filters(ev_pure_legord, panel, scores)
    rebuilt_leg_wf = ev_rebuilt_legacy_filt[ev_rebuilt_legacy_filt["pub_date"] >= "2015-11-15"].copy().reset_index(drop=True)
    rebuilt_leg_mat = rebuilt_leg_wf[rebuilt_leg_wf["is_material_risk"]].copy().reset_index(drop=True)

    # Exact doc-id set comparison between Legacy T09 table (4,256 / 704) and Rebuilt-with-LegacyFilter
    set_t09_all = set(oof_t09["document_id"].astype(str))
    set_reb_all = set(ev_rebuilt_legacy_filt["document_id"].astype(str))
    set_t09_mat704 = set(leg_mat["document_id"].astype(str))
    set_reb_mat704 = set(rebuilt_leg_mat["document_id"].astype(str))

    # Build Standalone Pure-PIT events for WF window (>= 2015-11-15)
    pure_wf_sev = ev_pure_sev[ev_pure_sev["pub_date"] >= "2015-11-15"].copy().reset_index(drop=True)
    pure_wf_legord = ev_pure_legord[ev_pure_legord["pub_date"] >= "2015-11-15"].copy().reset_index(drop=True)
    pure_mat_sev = pure_wf_sev[pure_wf_sev["is_material_risk"]].copy().reset_index(drop=True)

    # Check source_category dependency specifically on the 704 legacy window AND standalone window!
    n_src_cat_dep_704 = int((rebuilt_leg_mat["is_material_risk"] & (~rebuilt_leg_mat["material_via_title_only"])).sum())
    n_src_cat_dep_pure = int((pure_mat_sev["is_material_risk"] & (~pure_mat_sev["material_via_title_only"])).sum())

    # Build hooks & trigger sets
    hook_leg, evmap_leg = make_standalone_p2_hook(leg_wf, lookback_td=20)
    hook_reb_leg, evmap_reb_leg = make_standalone_p2_hook(rebuilt_leg_wf, lookback_td=20)
    hook_pure_sev, evmap_pure_sev = make_standalone_p2_hook(pure_wf_sev, lookback_td=20)
    hook_pure_legord, evmap_pure_legord = make_standalone_p2_hook(pure_wf_legord, lookback_td=20)

    trig_leg = compute_p2_trigger_sets_by_rebal(panel, scores, rebal_indices, evmap_leg, lookback_td=20)
    trig_reb_leg = compute_p2_trigger_sets_by_rebal(panel, scores, rebal_indices, evmap_reb_leg, lookback_td=20)
    trig_pure_sev = compute_p2_trigger_sets_by_rebal(panel, scores, rebal_indices, evmap_pure_sev, lookback_td=20)
    trig_pure_legord = compute_p2_trigger_sets_by_rebal(panel, scores, rebal_indices, evmap_pure_legord, lookback_td=20)

    # Reconcile 1,136 vs 1,142 trigger count discrepancy!
    # Check count when restricted to valid_mask & isfinite(scores) vs valid_mask only vs all panel members!
    n_trig_leg_vm_sc = sum(len(v) for v in trig_leg.values())
    n_trig_leg_vm_only = 0
    for k in rebal_indices:
        k = int(k)
        d_sig = int(panel.signal_cal_idx[k])
        lo_td = d_sig - 20
        sids = panel.member_idx[k, np.where(panel.valid_mask[k])[0]]
        for s in sids:
            recs = evmap_leg.get(int(s))
            if recs and any(lo_td < int(r["t_avail"]) <= d_sig for r in recs):
                n_trig_leg_vm_only += 1
    # Also check count when pub_date is NOT filtered by >= 2015-11-15 (full 2013-2021 table!)
    _, evmap_leg_full = make_standalone_p2_hook(
        oof_t09.assign(t_avail=oof_t09["first_tradable_at"].astype(str).map(lambda d: cal_to_idx.get(d, -1))).query("t_avail >= 0"),
        lookback_td=20,
    )
    n_trig_leg_full_no_datecut = sum(len(v) for v in compute_p2_trigger_sets_by_rebal(panel, scores, rebal_indices, evmap_leg_full, lookback_td=20).values())
    # Also check inclusive boundary lo_td <= t_avail <= d_sig vs strict lo_td < t_avail <= d_sig!
    n_trig_leg_inclusive_lo = 0
    for k in rebal_indices:
        k = int(k)
        d_sig = int(panel.signal_cal_idx[k])
        lo_td = d_sig - 20
        vm = panel.valid_mask[k] & np.isfinite(scores[k])
        sids = panel.member_idx[k, np.where(vm)[0]]
        for s in sids:
            recs = evmap_leg.get(int(s))
            if recs and any(lo_td <= int(r["t_avail"]) <= d_sig for r in recs):
                n_trig_leg_inclusive_lo += 1

    # Also check what triggers differ between Legacy (1,136) and Standalone Pure-PIT!
    n_trig_reb_leg = sum(len(v) for v in trig_reb_leg.values())
    n_trig_pure_sev = sum(len(v) for v in trig_pure_sev.values())
    n_trig_pure_legord = sum(len(v) for v in trig_pure_legord.values())

    only_in_pure = []
    only_in_leg = []
    for k in rebal_indices:
        k = int(k)
        sd = str(panel.signal_dates[k])
        for s in sorted(trig_pure_sev[k] - trig_leg[k]):
            only_in_pure.append((k, sd, int(s), str(panel.stock_codes[s])))
        for s in sorted(trig_leg[k] - trig_pure_sev[k]):
            only_in_leg.append((k, sd, int(s), str(panel.stock_codes[s])))

    print("[TS-T13-B 3/4] Running Full L5-L10 DEV Backtests (S1 vs Legacy P2 vs Rebuilt LegacyFilter vs Standalone PurePIT)...", flush=True)
    bt_s1, info_s1 = run_execution_audit_backtest("S1_B0_Prime_T09", panel, make_b0_prime_risk_weight_fn(scores, cfg), cfg, exec_mode="open_prev_w_open_exec")
    rs_leg: List[Dict[str, Any]] = []
    bt_p2_leg, info_leg = run_execution_audit_backtest(
        "P2_Legacy_T09Parquet", panel, make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=hook_leg, risk_audit_sink=rs_leg), cfg, exec_mode="open_prev_w_open_exec"
    )
    rs_reb: List[Dict[str, Any]] = []
    bt_p2_reb, info_reb = run_execution_audit_backtest(
        "P2_Rebuilt_LegacyFilter", panel, make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=hook_reb_leg, risk_audit_sink=rs_reb), cfg, exec_mode="open_prev_w_open_exec"
    )
    rs_pure_sev: List[Dict[str, Any]] = []
    bt_p2_pure_sev, info_pure_sev = run_execution_audit_backtest(
        "P2_Standalone_PurePIT_SevOrd", panel, make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=hook_pure_sev, risk_audit_sink=rs_pure_sev), cfg, exec_mode="open_prev_w_open_exec"
    )
    rs_pure_leg: List[Dict[str, Any]] = []
    bt_p2_pure_leg, info_pure_leg = run_execution_audit_backtest(
        "P2_Standalone_PurePIT_LegOrd", panel, make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=hook_pure_legord, risk_audit_sink=rs_pure_leg), cfg, exec_mode="open_prev_w_open_exec"
    )

    # Also test ClosePrevW strict execution on Standalone PurePIT P2 vs S1!
    bt_s1_cl, _ = run_execution_audit_backtest("S1_ClosePrevW", panel, make_b0_prime_risk_weight_fn(scores, cfg), cfg, exec_mode="close_prev_w_open_exec")
    bt_p2_pure_cl, _ = run_execution_audit_backtest("P2_Standalone_ClosePrevW", panel, make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=hook_pure_sev), cfg, exec_mode="close_prev_w_open_exec")

    def _summarize_bt(nm, bt, bt_ref):
        m = full_portfolio_metrics(bt.dates, bt.nav, bt.bench_nav, WF_START, DEV_END, bt.rebal_dates, bt.rebal_turnovers)
        pr = paired_strategy_comparison(bt.dates, bt.nav, bt_ref.nav, bt_ref.bench_nav, WF_START, DEV_END, n_boot=500)
        return {
            "variant": nm,
            "ann_excess_geo": round(m["Ann_Excess_Geo"], 6),
            "ir": round(m["IR"], 4),
            "te": round(m["TE"], 5),
            "rel_maxdd": round(m["Rel_MaxDD"], 5),
            "beta": round(m["Beta"], 4),
            "turnover_1w": round(m["Ann_OneWay_Turnover"], 4),
            "delta_vs_s1_bps": round(pr["geo_excess_diff"] * 1e4, 2),
            "delta_ir_vs_s1": round(pr["ir_diff"], 4),
            "nw_t_vs_s1": round(pr["arith_diff_nw_t"], 3),
            "nw_p_vs_s1": round(pr["arith_diff_nw_p"], 6),
            "max_nav_diff_vs_legacy_p2": round(float(np.max(np.abs(bt.nav - bt_p2_leg.nav))), 8),
            "max_daily_ret_diff_vs_legacy_p2_bps": round(float(np.max(np.abs(np.diff(bt.nav) / bt.nav[:-1] - np.diff(bt_p2_leg.nav) / bt_p2_leg.nav[:-1]))) * 1e4, 4),
        }

    # L5-L9 target/executed weight diffs between Legacy P2 and Rebuilt/Standalone
    def _weight_l1(list_a, list_b):
        diffs = []
        for wa, wb in zip(list_a, list_b):
            all_s = set(wa) | set(wb)
            diffs.append(sum(abs(wa.get(s, 0.0) - wb.get(s, 0.0)) for s in all_s))
        return round(float(np.mean(diffs)), 8), round(float(np.max(diffs)), 8)

    l5_reb_mean, l5_reb_max = _weight_l1(info_leg["rebal_target_weights"], info_reb["rebal_target_weights"])
    l7_reb_mean, l7_reb_max = _weight_l1(bt_p2_leg.rebal_weights, bt_p2_reb.rebal_weights)
    l5_pure_mean, l5_pure_max = _weight_l1(info_leg["rebal_target_weights"], info_pure_sev["rebal_target_weights"])
    l7_pure_mean, l7_pure_max = _weight_l1(bt_p2_leg.rebal_weights, bt_p2_pure_sev.rebal_weights)

    print("[TS-T13-B 4/4] Saving Layer-by-Layer L0-L10 Diff Report & Summary JSON...", flush=True)
    summary_rows = [
        _summarize_bt("S1_B0_Prime_T09", bt_s1, bt_s1),
        _summarize_bt("P2_Legacy_T09Parquet", bt_p2_leg, bt_s1),
        _summarize_bt("P2_Rebuilt_LegacyFilter", bt_p2_reb, bt_s1),
        _summarize_bt("P2_Standalone_PurePIT_LegOrd", bt_p2_pure_leg, bt_s1),
        _summarize_bt("P2_Standalone_PurePIT_SevOrd", bt_p2_pure_sev, bt_s1),
        _summarize_bt("P2_Standalone_PurePIT_ClosePrevW", bt_p2_pure_cl, bt_s1_cl),
    ]
    pd.DataFrame(summary_rows).to_csv(out_dir / "t13_b_p2_reproduction_comparison.csv", index=False)

    rep = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "raw_cninfo_dev_meta": raw_meta,
        "standalone_sev_stats": stats_sev,
        "standalone_legord_stats": stats_legord,
        "legacy_t08_filter_audit": filt_audit,
        "l0_l4_reconciliation": {
            "L0_raw_cninfo_2013_2021_concat": raw_meta["n_raw_concat"],
            "L0_cross_category_doc_ids": raw_meta["n_cross_category_doc_ids"],
            "L1_legacy_t09_total_events_2013_2021": int(len(oof_t09)),
            "L1_rebuilt_legacy_filter_total_events_2013_2021": int(len(ev_rebuilt_legacy_filt)),
            "L1_exact_doc_id_match_all_4256": (set_t09_all == set_reb_all),
            "L1_only_in_t09_all": len(set_t09_all - set_reb_all),
            "L1_only_in_rebuilt_all": len(set_reb_all - set_t09_all),
            "L2_legacy_wf_material_events_ge20151115": int(len(leg_mat)),
            "L2_rebuilt_legacy_filter_wf_material": int(len(rebuilt_leg_mat)),
            "L2_exact_doc_id_match_704": (set_t09_mat704 == set_reb_mat704),
            "L2_source_category_dependent_in_704": n_src_cat_dep_704,
            "L2_standalone_pure_pit_wf_material_all_panel_codes": int(len(pure_mat_sev)),
            "L2_source_category_dependent_in_pure_pit": n_src_cat_dep_pure,
            "L4_trigger_count_reconciliation": {
                "legacy_t09_vm_and_finite_score_strict_gt_lo": n_trig_leg_vm_sc,
                "legacy_t09_vm_only_strict_gt_lo": n_trig_leg_vm_only,
                "legacy_t09_no_20151115_cut_strict_gt_lo": n_trig_leg_full_no_datecut,
                "legacy_t09_inclusive_ge_lo": n_trig_leg_inclusive_lo,
                "legacy_risk_audit_sink_rows": len(rs_leg),
                "rebuilt_legacy_filter_triggers": n_trig_reb_leg,
                "standalone_pure_pit_legord_triggers": n_trig_pure_legord,
                "standalone_pure_pit_sevord_triggers": n_trig_pure_sev,
                "n_extra_triggers_in_pure_pit_vs_legacy": len(only_in_pure),
                "n_missing_triggers_in_pure_pit_vs_legacy": len(only_in_leg),
                "extra_triggers_sample": only_in_pure[:15],
                "missing_triggers_sample": only_in_leg[:15],
            },
        },
        "l5_l9_weight_diffs_vs_legacy_p2": {
            "rebuilt_legacy_filter_L5_target_mean_max_L1": [l5_reb_mean, l5_reb_max],
            "rebuilt_legacy_filter_L7_exec_mean_max_L1": [l7_reb_mean, l7_reb_max],
            "standalone_pure_pit_L5_target_mean_max_L1": [l5_pure_mean, l5_pure_max],
            "standalone_pure_pit_L7_exec_mean_max_L1": [l7_pure_mean, l7_pure_max],
            "risk_target_weight_leakage_pure_pit": sum(1 for r in rs_pure_sev if r["w_target_final"] > 1e-10),
        },
        "l10_performance_comparison": summary_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "t13_b_p2_layer_reconciliation.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== TS-T13-B P2 LAYER-BY-LAYER RECONCILIATION ===")
    print("L0-L4:", json.dumps(rep["l0_l4_reconciliation"], indent=2, ensure_ascii=False))
    print("L5-L9 diffs:", json.dumps(rep["l5_l9_weight_diffs_vs_legacy_p2"], indent=2, ensure_ascii=False))
    print("\n=== L10 PERFORMANCE COMPARISON (DEV 2016-2021) ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
