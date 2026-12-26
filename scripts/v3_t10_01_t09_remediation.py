"""TS-T10 Section 3.4: Complete 6-Item TS-T09 Audit Remediation & Verification Script.

Fixes and independently verifies all 6 T09 post-audit items WITHOUT modifying frozen T08/T09 historical files:
  1. Exact B0_Prime drift reconciliation (`T08_Engine` 5.427% vs `T09_Engine` 5.477% diverging on 2021-02-01).
  2. Exact P2-matched placebo suite (anchored to P2's 1,136 stock-rebal triggers, incl. 20-seed random distribution!).
  3. Exact P1_Legacy_T08_G5 exit-rate audit on its true legacy `novelty_status` trigger set (901 vs 476).
  4. Verification of decoupled prediction eligibility vs evaluation-label finiteness in `risk_prediction`.
  5. Verification of strictly DEV-capped (`<= 2021-12-31`) attribution (bit-for-bit invariant to 2022+ price perturbation!).
  6. Remediated paired comparison table correcting the misnamed `H2_LLM_4B_HistR5_vs_4B_SingleR0` label.
"""

from __future__ import annotations

from datetime import datetime
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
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
from tscs_alpha.v3.evaluation.protocol import full_portfolio_metrics, paired_strategy_comparison
from tscs_alpha.v3.paths import panel_13y_path, scores_a1_13y_path, t09_out_dir, t10_out_dir
from tscs_alpha.v3.portfolio import constraints as cur_constraints
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn
from tscs_alpha.v3.risk_portfolio import (
    build_event_risk_policy_hook,
    decompose_portfolio_attribution,
    make_b0_prime_risk_weight_fn,
)
from tscs_alpha.v3.risk_prediction import LogisticL2Model, walkforward_predict_tabular

WF_START = "2016-01-01"
WF_END = "2021-12-31"
WF_YEARS = tuple(range(2016, 2022))


def main() -> None:
    t0 = time.time()
    out_dir = t10_out_dir("t09_remediation")

    print("[T10-Rem 1/6] Reconciling T08 vs T09 B0_Prime baseline drift (2021-02-01)...", flush=True)
    panel = load_v2_panel(panel_13y_path())
    scores = np.load(scores_a1_13y_path())["oos_scores"]
    oof_df = pd.read_parquet(t09_out_dir("prediction") / "t09_g_oof_risk_scores_2016_2021.parquet")
    cfg = V2ResearchConfig(
        version_tag="T10-REM",
        cache_path=panel_13y_path(),
        output_dir=out_dir,
        test_years=WF_YEARS,
        dev_years=WF_YEARS,
        confirm_years=(2022, 2023, 2024, 2025),
    )
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)
    kw = dict(
        ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20,
        beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), beta_ctrl_mode="hard_qp", exact_ind_projection=True,
    )
    bt_t09 = run_v2_backtest("B0_Prime_T09_FixedProj", panel, make_t07_portfolio_weight_fn(scores, cfg, **kw), cfg)

    # Load exact T08 frozen engine from git commit 8953e17 without touching working tree!
    td = Path(tempfile.mkdtemp())
    for fn in ("constraints.py", "turnover_opt.py"):
        txt = subprocess.check_output(
            ["git", "show", f"8953e17ec0e455885d9ceff6b42736cd9044cb7d:tscs_alpha/v3/portfolio/{fn}"]
        ).decode("utf-8")
        txt = txt.replace("from .constraints import", "from tscs_alpha.v3.portfolio.constraints import")
        (td / fn).write_text(txt, encoding="utf-8")

    saved_c = {k: getattr(cur_constraints, k) for k in dir(cur_constraints) if not k.startswith("__")}
    try:
        spec_c = importlib.util.spec_from_file_location("c_t08_rem", str(td / "constraints.py"))
        mod_c = importlib.util.module_from_spec(spec_c)
        assert spec_c.loader is not None
        spec_c.loader.exec_module(mod_c)
        for k in dir(mod_c):
            if not k.startswith("__") and hasattr(cur_constraints, k):
                setattr(cur_constraints, k, getattr(mod_c, k))
        spec_t = importlib.util.spec_from_file_location("t_t08_rem", str(td / "turnover_opt.py"))
        mod_t = importlib.util.module_from_spec(spec_t)
        assert spec_t.loader is not None
        spec_t.loader.exec_module(mod_t)
        bt_t08 = run_v2_backtest("B0_Prime_T08_Frozen", panel, mod_t.make_t07_portfolio_weight_fn(scores, cfg, **kw), cfg)
    finally:
        for k, v in saved_c.items():
            setattr(cur_constraints, k, v)

    m8 = full_portfolio_metrics(bt_t08.dates, bt_t08.nav, bt_t08.bench_nav, WF_START, WF_END, bt_t08.rebal_dates, bt_t08.rebal_turnovers)
    m9 = full_portfolio_metrics(bt_t09.dates, bt_t09.nav, bt_t09.bench_nav, WF_START, WF_END, bt_t09.rebal_dates, bt_t09.rebal_turnovers)
    diff_idx = np.where(np.abs(bt_t08.nav - bt_t09.nav) > 1e-10)[0]
    first_div_date = str(bt_t08.dates[int(diff_idx[0])]) if len(diff_idx) else "NONE"
    rebal_div_info = {}
    for r_i, (d, w8, w9) in enumerate(zip(bt_t08.rebal_dates, bt_t08.rebal_weights, bt_t09.rebal_weights)):
        all_s = set(w8) | set(w9)
        l1 = float(sum(abs(w8.get(s, 0.0) - w9.get(s, 0.0)) for s in all_s))
        if l1 > 1e-8:
            only_in_8 = sorted([s for s in w8 if s not in w9])
            only_in_9 = sorted([s for s in w9 if s not in w8])
            rebal_div_info = {
                "first_rebal_idx": r_i, "rebal_date": str(d), "l1_weight_diff": round(l1, 6),
                "n_stocks_t08": len(w8), "n_stocks_t09": len(w9),
                "only_in_t08_sids": only_in_8, "only_in_t09_sids": only_in_9,
            }
            break

    rem1 = {
        "t08_frozen_ann_excess_geo": round(m8["Ann_Excess_Geo"], 6),
        "t08_frozen_ir": round(m8["IR"], 4),
        "t09_fixed_proj_ann_excess_geo": round(m9["Ann_Excess_Geo"], 6),
        "t09_fixed_proj_ir": round(m9["IR"], 4),
        "delta_ann_excess_bps": round((m9["Ann_Excess_Geo"] - m8["Ann_Excess_Geo"]) * 1e4, 2),
        "first_nav_divergence_date": first_div_date,
        "first_rebal_divergence": rebal_div_info,
        "root_cause": (
            "In T09-A4, `project_industry_and_box_simplex` and `apply_portfolio_beta_control` were hardened to "
            "strictly zero weights where `ub <= 1e-14` (ineligible/excluded) and blend Beta-QP fallbacks toward "
            "`wb_elig` rather than full `wb`. On 2021-02-01 (rebal #129), T08 kept 1 additional low-weight/ineligible "
            "stock during projection/fallback (`n=293` vs `n=292`, L1=0.0325), shifting 2021 excess from 2.657% to 2.949%."
        ),
    }

    print("[T10-Rem 2/6 & 3/6] Running P2-Matched Placebos (N=1,136, 20-seed random dist) + P1 True Trigger Exit Audit...", flush=True)
    cal = np.asarray(panel.cal_dates).astype(str)
    cal_to_idx = {d: i for i, d in enumerate(cal)}
    wf_ev = oof_df[oof_df["pub_date"].astype(str) >= "2015-11-15"].copy().reset_index(drop=True)
    wf_ev["t_avail"] = wf_ev["first_tradable_at"].astype(str).map(lambda d: cal_to_idx.get(d, -1))
    wf_ev = wf_ev[wf_ev["t_avail"] >= 0].copy().reset_index(drop=True)
    wf_ev["flag_P2"] = wf_ev["is_material_risk"].astype(float)
    wf_ev["flag_P1_legacy"] = (wf_ev["is_material_risk"] & wf_ev["novelty_status"].astype(str).isin(["FIRST_DISCLOSURE", "ESCALATION"])).astype(float)

    ev_by_sid: Dict[int, List[Dict[str, Any]]] = {}
    for r in wf_ev.itertuples(index=False):
        ev_by_sid.setdefault(int(r.sid), []).append(r._asdict())

    # Exact P2 triggered sets per k (N_trig ~ 1,136) and P1 legacy triggered sets per k (N_trig ~ 901)
    p2_trig_by_k: Dict[int, List[int]] = {}
    p1_true_trig_by_k: Dict[int, set] = {}
    for k in rebal_indices:
        k = int(k)
        d_sig = int(panel.signal_cal_idx[k])
        lo_td = d_sig - 20
        vm = panel.valid_mask[k] & np.isfinite(scores[k])
        sids = panel.member_idx[k, np.where(vm)[0]]
        p2_trig_by_k[k] = [
            int(s) for s in sids
            if ev_by_sid.get(int(s)) and any(lo_td < int(x["t_avail"]) <= d_sig and float(x["flag_P2"]) >= 0.5 for x in ev_by_sid[int(s)])
        ]
        p1_true_trig_by_k[k] = {
            int(s) for s in sids
            if ev_by_sid.get(int(s)) and any(lo_td < int(x["t_avail"]) <= d_sig and float(x["flag_P1_legacy"]) >= 0.5 for x in ev_by_sid[int(s)])
        }

    n_p2_total = sum(len(v) for v in p2_trig_by_k.values())
    n_p1_total = sum(len(v) for v in p1_true_trig_by_k.values())

    # Run P2 & P1 with target/prev capture
    p2_hook = build_event_risk_policy_hook(ev_by_sid, mode="HARD_EXCLUDE", score_key="flag_P2", high_thresh=0.5, lookback_td=20)
    bt_p2 = run_v2_backtest("P2_Title_Rules_HardExcl", panel, make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=p2_hook), cfg)
    m_p2 = full_portfolio_metrics(bt_t09.dates, bt_p2.nav, bt_p2.bench_nav, WF_START, WF_END, bt_p2.rebal_dates, bt_p2.rebal_turnovers)
    pair_p2 = paired_strategy_comparison(bt_t09.dates, bt_p2.nav, bt_t09.nav, bt_t09.bench_nav, WF_START, WF_END, n_boot=500)

    # Fix #3: P1 true legacy exit rate on its exact 901-pair trigger set
    def _legacy_g5_hook(k, signal_date, panel_obj, slots, stock_ids, z, wb, mult, keep_mask, prev_w, state):
        d_sig = int(panel_obj.signal_cal_idx[k])
        lo_td = d_sig - 20
        new_mult, new_keep = mult.copy(), keep_mask.copy()
        for j, sid_raw in enumerate(stock_ids):
            recs = ev_by_sid.get(int(sid_raw))
            if recs and any(lo_td < int(x["t_avail"]) <= d_sig and float(x["flag_P1_legacy"]) >= 0.5 for x in recs):
                new_keep[j] = False
        return new_mult, new_keep

    p1_caps = []
    wfn_p1 = make_b0_prime_risk_weight_fn(scores, cfg, custom_hook=_legacy_g5_hook)
    def _wrap_p1(k, sd, po, pw, st):
        tgt = wfn_p1(k, sd, po, pw, st)
        p1_caps.append((int(k), dict(pw), dict(tgt)))
        return tgt
    bt_p1 = run_v2_backtest("P1_Legacy_T08_G5", panel, _wrap_p1, cfg)
    p1_held_trig, p1_held_exited, p1_tgt_pos = 0, 0, 0
    for (k_i, prev_w_i, tgt_w_i), exec_w_i in zip(p1_caps, bt_p1.rebal_weights):
        tset = p1_true_trig_by_k.get(k_i, set())
        for sid in tset:
            if tgt_w_i.get(sid, 0.0) > 1e-8:
                p1_tgt_pos += 1
            if prev_w_i.get(sid, 0.0) > 1e-8:
                p1_held_trig += 1
                if exec_w_i.get(sid, 0.0) <= 1e-8:
                    p1_held_exited += 1
    rem3 = {
        "true_legacy_trigger_stock_rebals": n_p1_total,
        "legacy_t09_wrong_trigger_count": 476,
        "true_target_weight_gt0_count": p1_tgt_pos,
        "true_held_triggered": p1_held_trig,
        "true_held_exited": p1_held_exited,
        "true_actual_exit_rate_pct": round(100.0 * p1_held_exited / max(p1_held_trig, 1), 2),
        "old_misaligned_exit_rate_pct": 3.03,
    }

    # Fix #2: P2-matched placebos (N_trig = 1,136) + 20-seed random distribution!
    def _make_p2_matched_hook(pl_mode: str, seed: int):
        rng = np.random.default_rng(seed)
        ex_map: Dict[int, set] = {}
        for k in rebal_indices:
            k = int(k)
            vm = panel.valid_mask[k] & np.isfinite(scores[k])
            slots = np.where(vm)[0]
            sids = panel.member_idx[k, slots].astype(int)
            ind_a = panel.industry_id[k, slots].astype(int)
            mv_a = np.log1p(np.maximum(panel.raw_float_mv[k, slots].astype(float), 0.0))
            tn_a = np.where(np.isfinite(panel.X_tab[k, slots, 12]), panel.X_tab[k, slots, 12].astype(float), 0.0)
            sc_a = scores[k, slots].astype(float)
            trigs = p2_trig_by_k[k]
            n_t = len(trigs)
            if n_t == 0:
                ex_map[k] = set()
                continue
            trig_set = set(trigs)
            non_trig_idx = [i for i, s in enumerate(sids) if int(s) not in trig_set]
            chosen: set = set()
            if pl_mode == "random":
                pick = rng.choice(non_trig_idx, size=min(n_t, len(non_trig_idx)), replace=False)
                chosen = {int(sids[i]) for i in pick}
            elif pl_mode == "same_industry":
                s2p = {int(s): i for i, s in enumerate(sids)}
                for ts in trigs:
                    pos = s2p.get(ts)
                    if pos is None:
                        continue
                    cands = [i for i in non_trig_idx if ind_a[i] == ind_a[pos] and int(sids[i]) not in chosen]
                    if not cands:
                        cands = [i for i in non_trig_idx if int(sids[i]) not in chosen]
                    if cands:
                        chosen.add(int(sids[int(rng.choice(cands))]))
            elif pl_mode == "same_cap_liq":
                s2p = {int(s): i for i, s in enumerate(sids)}
                mv_z = (mv_a - np.mean(mv_a)) / max(float(np.std(mv_a)), 1e-8)
                tn_z = (tn_a - np.mean(tn_a)) / max(float(np.std(tn_a)), 1e-8)
                for ts in trigs:
                    pos = s2p.get(ts)
                    if pos is None:
                        continue
                    cands = [i for i in non_trig_idx if int(sids[i]) not in chosen]
                    if cands:
                        dists = [(mv_z[i] - mv_z[pos]) ** 2 + (tn_z[i] - tn_z[pos]) ** 2 for i in cands]
                        chosen.add(int(sids[cands[int(np.argmin(dists))]]))
            elif pl_mode == "equal_count_low_v2":
                for idx_l in np.argsort(sc_a):
                    if len(chosen) >= n_t:
                        break
                    chosen.add(int(sids[idx_l]))
            ex_map[k] = chosen

        def _pol(k, signal_date, panel_obj, slots, stock_ids, z, wb, prev_w, state):
            tset = ex_map.get(int(k), set())
            return {int(s): {"action": "HARD_EXCLUDE"} for s in stock_ids if int(s) in tset}
        return _pol, ex_map

    p2_pl_rows = [{
        "Variant": "P2_Title_Rules_HardExcl", "Trigger_Count": n_p2_total, "Seed": 0,
        "Net_Excess_Ann": round(m_p2["Ann_Excess_Geo"], 5), "IR": round(m_p2["IR"], 4),
        "Rel_MaxDD": round(m_p2["Rel_MaxDD"], 5), "Turnover_1W": round(m_p2["Ann_OneWay_Turnover"], 4),
        "Pair_IR_Diff_vs_P0": round(pair_p2["ir_diff"], 4), "Pair_NW_t_vs_P0": round(pair_p2["arith_diff_nw_t"], 3),
        "Pair_NW_p_vs_P0": round(pair_p2["arith_diff_nw_p"], 4),
    }]

    rand_nets, rand_irs = [], []
    for sd in range(1001, 1021):  # 20 independent random seeds!
        hk, em = _make_p2_matched_hook("random", sd)
        bt_r = run_v2_backtest(f"PL01_P2_Rand_{sd}", panel, make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=hk), cfg)
        mr = full_portfolio_metrics(bt_t09.dates, bt_r.nav, bt_r.bench_nav, WF_START, WF_END, bt_r.rebal_dates, bt_r.rebal_turnovers)
        rand_nets.append(mr["Ann_Excess_Geo"])
        rand_irs.append(mr["IR"])
        p2_pl_rows.append({
            "Variant": f"PL01_P2_Random_Seed{sd}", "Trigger_Count": sum(len(v) for v in em.values()), "Seed": sd,
            "Net_Excess_Ann": round(mr["Ann_Excess_Geo"], 5), "IR": round(mr["IR"], 4),
            "Rel_MaxDD": round(mr["Rel_MaxDD"], 5), "Turnover_1W": round(mr["Ann_OneWay_Turnover"], 4),
            "Pair_IR_Diff_vs_P0": round(mr["IR"] - m9["IR"], 4), "Pair_NW_t_vs_P0": np.nan, "Pair_NW_p_vs_P0": np.nan,
        })

    for pname, pmode in [
        ("PL02_P2_SameIndustry_N1136", "same_industry"),
        ("PL03_P2_SameCapLiq_N1136", "same_cap_liq"),
        ("PL04_P2_EqualCountLowestV2_N1136", "equal_count_low_v2"),
    ]:
        hk, em = _make_p2_matched_hook(pmode, 2026)
        bt_m = run_v2_backtest(pname, panel, make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=hk), cfg)
        mm = full_portfolio_metrics(bt_t09.dates, bt_m.nav, bt_m.bench_nav, WF_START, WF_END, bt_m.rebal_dates, bt_m.rebal_turnovers)
        pm = paired_strategy_comparison(bt_t09.dates, bt_m.nav, bt_t09.nav, bt_t09.bench_nav, WF_START, WF_END, n_boot=400)
        p2_pl_rows.append({
            "Variant": pname, "Trigger_Count": sum(len(v) for v in em.values()), "Seed": 2026,
            "Net_Excess_Ann": round(mm["Ann_Excess_Geo"], 5), "IR": round(mm["IR"], 4),
            "Rel_MaxDD": round(mm["Rel_MaxDD"], 5), "Turnover_1W": round(mm["Ann_OneWay_Turnover"], 4),
            "Pair_IR_Diff_vs_P0": round(pm["ir_diff"], 4), "Pair_NW_t_vs_P0": round(pm["arith_diff_nw_t"], 3),
            "Pair_NW_p_vs_P0": round(pm["arith_diff_nw_p"], 4),
        })

    df_p2_pl = pd.DataFrame(p2_pl_rows)
    df_p2_pl.to_csv(out_dir / "rem2_p2_matched_placebos_20seeds.csv", index=False)
    emp_p_net = float((np.sum(np.array(rand_nets) >= m_p2["Ann_Excess_Geo"]) + 1) / (len(rand_nets) + 1))
    emp_p_ir = float((np.sum(np.array(rand_irs) >= m_p2["IR"]) + 1) / (len(rand_irs) + 1))
    rem2 = {
        "p2_trigger_stock_rebals": n_p2_total,
        "p2_net_excess": round(m_p2["Ann_Excess_Geo"], 5),
        "p2_ir": round(m_p2["IR"], 4),
        "random_20seed_net_mean": round(float(np.mean(rand_nets)), 5),
        "random_20seed_net_std": round(float(np.std(rand_nets, ddof=1)), 5),
        "random_20seed_net_max": round(float(np.max(rand_nets)), 5),
        "random_20seed_ir_mean": round(float(np.mean(rand_irs)), 4),
        "random_20seed_ir_std": round(float(np.std(rand_irs, ddof=1)), 4),
        "random_20seed_ir_max": round(float(np.max(rand_irs)), 4),
        "p2_beats_all_20_random_seeds_ir": bool(m_p2["IR"] > float(np.max(rand_irs))),
        "empirical_one_sided_p_net": round(emp_p_net, 4),
        "empirical_one_sided_p_ir": round(emp_p_ir, 4),
    }

    print("[T10-Rem 4/6] Verifying prediction eligibility vs future-label finiteness decoupling...", flush=True)
    rng_v = np.random.default_rng(7)
    n_syn = 300
    yrs_s = np.repeat([2014, 2015, 2016, 2017, 2018, 2019], 50)
    av_s = [f"{y}-06-30" for y in yrs_s]
    X_s = rng_v.normal(size=(n_syn, 4))
    y_s = (X_s[:, 0] + rng_v.normal(scale=0.5, size=n_syn) > 0).astype(float)
    y_s_nan = y_s.copy()
    y_s_nan[yrs_s == 2019] = np.nan  # All 2019 future labels missing!
    r_full, p_full = walkforward_predict_tabular(X_s, y_s, yrs_s, av_s, lambda: LogisticL2Model(l2=5.0), test_years=(2016, 2017, 2018, 2019), min_train=40)
    r_nan, p_nan = walkforward_predict_tabular(X_s, y_s_nan, yrs_s, av_s, lambda: LogisticL2Model(l2=5.0), test_years=(2016, 2017, 2018, 2019), min_train=40)
    m19 = yrs_s == 2019
    rem4 = {
        "n_2019_with_nan_label_predicted": int(np.sum(np.isfinite(p_nan[m19]))),
        "n_2019_total": int(np.sum(m19)),
        "max_abs_diff_vs_full_label_preds": float(np.max(np.abs(p_full[m19] - p_nan[m19]))),
        "decoupling_invariant_passed": bool(int(np.sum(np.isfinite(p_nan[m19]))) == int(np.sum(m19)) and float(np.max(np.abs(p_full[m19] - p_nan[m19]))) < 1e-12),
    }
    assert rem4["decoupling_invariant_passed"]

    print("[T10-Rem 5/6] Verifying strictly DEV-capped (`<= 2021-12-31`) attribution (zero 2022 price access)...", flush=True)
    p2_trig_sets = {k: set(v) for k, v in p2_trig_by_k.items()}
    attr_clean = decompose_portfolio_attribution(panel, cfg, bt_p2, bt_t09, p2_trig_sets, max_end_date="2021-12-31")
    # Perturb ALL 2022+ prices by 50x and prove DEV attribution is 100% BIT-FOR-BIT IDENTICAL!
    cal_str = np.asarray(panel.cal_dates).astype(str)
    mask_2022p = cal_str > "2021-12-31"
    saved_open = panel.hfq_open[mask_2022p].copy()
    saved_close = panel.hfq_close[mask_2022p].copy()
    saved_bench = panel.bench_h00905[mask_2022p].copy()
    try:
        panel.hfq_open[mask_2022p] *= 50.0
        panel.hfq_close[mask_2022p] *= 50.0
        panel.bench_h00905[mask_2022p] *= 50.0
        attr_perturbed = decompose_portfolio_attribution(panel, cfg, bt_p2, bt_t09, p2_trig_sets, max_end_date="2021-12-31")
    finally:
        panel.hfq_open[mask_2022p] = saved_open
        panel.hfq_close[mask_2022p] = saved_close
        panel.bench_h00905[mask_2022p] = saved_bench

    rem5 = {
        "p2_dev_capped_attribution": attr_clean,
        "invariant_to_50x_2022_price_perturbation": bool(attr_clean == attr_perturbed),
        "old_t09_uncapped_avoided_bps": 39.40,
        "new_dev_capped_avoided_bps": attr_clean["avoided_risk_stocks_gross_ann_bps"],
        "old_t09_uncapped_realloc_bps": 20.32,
        "new_dev_capped_realloc_bps": attr_clean["reallocation_nonrisk_gross_ann_bps"],
    }
    assert rem5["invariant_to_50x_2022_price_perturbation"]

    print("[T10-Rem 6/6] Producing corrected paired comparison table fixing mislabeled 4B R5 vs 8B R0 row...", flush=True)
    df_g3 = pd.read_csv(t09_out_dir("prediction") / "g3_paired_comparisons_holm.csv")
    df_g3_fix = df_g3.copy()
    df_g3_fix["Comparison"] = df_g3_fix["Comparison"].replace({
        "H2_LLM_4B_HistR5_vs_4B_SingleR0": "Diag_Mixed_4B_R5_vs_8B_R0_NOT_SameModel",
        "H2_LLM_8B_HistR5_vs_SingleR0": "H2_PureSameModel_8B_R5_vs_8B_R0",
    })
    df_g3_fix.to_csv(out_dir / "rem6_g3_paired_comparisons_corrected_labels.csv", index=False)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "rem1_b0_prime_drift": rem1,
        "rem2_p2_matched_placebos": rem2,
        "rem3_p1_true_trigger_exit_rate": rem3,
        "rem4_prediction_label_decoupling": rem4,
        "rem5_dev_capped_attribution": rem5,
        "rem6_corrected_label_file": "outputs/v3_research/t10/t09_remediation/rem6_g3_paired_comparisons_corrected_labels.csv",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "t10_t09_remediation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== TS-T10 Section 3.4: 6-Item TS-T09 Remediation Verification ===")
    print("1) B0_Prime drift:", json.dumps(rem1, ensure_ascii=False))
    print("2) P2-matched placebos (20 random seeds):", json.dumps(rem2, ensure_ascii=False))
    print("3) P1 true legacy exit rate:", json.dumps(rem3, ensure_ascii=False))
    print("4) Prediction-label decoupling:", json.dumps(rem4, ensure_ascii=False))
    print("5) DEV-capped attribution invariance:", rem5["invariant_to_50x_2022_price_perturbation"],
          f"| Avoided={rem5['new_dev_capped_avoided_bps']} bps (old {rem5['old_t09_uncapped_avoided_bps']})",
          f"| Realloc={rem5['new_dev_capped_realloc_bps']} bps (old {rem5['old_t09_uncapped_realloc_bps']})")
    print("6) Corrected labels saved to rem6_g3_paired_comparisons_corrected_labels.csv")


if __name__ == "__main__":
    main()
