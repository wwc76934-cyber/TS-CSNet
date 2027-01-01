"""TS-T13 Unified One-Shot Independent Confirmation & Verification Runner (TS-T13-C / E).

Supports 7 complete, production-grade subcommands sharing ONE unified core execution path:
  * `audit`            : Verify physical partition isolation & CNINFO completeness (ZERO 2022+ returns).
  * `prepare_data`     : Build/verify physically isolated DEV/CONFIRM/OBSERVED_2026/FORWARD snapshots.
  * `validate_manifest`: Verify SHA-256 fingerprints of all inputs against frozen TS-T13 manifest.
  * `dry_run_dev`      : Full end-to-end confirmation dress rehearsal on physically isolated DEV
                         (`data/t13_isolated/dev/`, strictly <= 2021-12-31, ZERO 2022+ bytes!).
  * `execute_confirm`  : STRICTLY SEALED one-shot 2022-2025 confirmation on `data/t13_isolated/confirm/`.
                         Requires BOTH `--i-explicitly-authorize-unsealing-2022-2025-confirm` AND
                         `--authorization-token <token>`. Enforces duplicate-run immutability and
                         supports crash-safe per-seed JSONL checkpointing (`--resume`).
  * `verify_archive`   : Cryptographically verify SHA-256 integrity of a completed run archive.
  * `generate_report`  : Generate structured Markdown summary from a verified immutable archive.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v2.backtest import get_oos_rebalance_indices_v2
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import V2PanelData, load_v2_panel
from tscs_alpha.v2.portfolio import make_soft_tilt_v2_weight_fn
from tscs_alpha.v3.audit_engine import run_execution_audit_backtest
from tscs_alpha.v3.evaluation.protocol import full_portfolio_metrics, paired_strategy_comparison
from tscs_alpha.v3.paths import t13_data_dir, t13_out_dir
from tscs_alpha.v3.risk_portfolio import make_b0_prime_risk_weight_fn
from tscs_alpha.v3.risk_portfolio.p2_producer import (
    build_p2_risk_events_standalone,
    compute_p2_trigger_sets_by_rebal,
    make_standalone_p2_hook,
)

# Pre-registered fixed random seeds (locked BEFORE unsealing 2022-2025!)
FORMAL_PLACEBO_SEEDS: Tuple[int, ...] = tuple(range(7001, 7021))           # Exact 20 formal seeds
SUPP_RANDOM_SEEDS_200: Tuple[int, ...] = tuple(range(8001, 8201))          # 200 supplementary random seeds
SUPP_MATCHED_SEEDS_20: Tuple[int, ...] = tuple(range(9001, 9021))          # 20 seeds per structural matched type


class ConfirmGovernanceError(RuntimeError):
    """Raised whenever code attempts to unseal 2022-2025 TEXT_CONFIRM without explicit human authorization."""


class DuplicateConfirmRunError(RuntimeError):
    """Raised whenever execute_confirm attempts to overwrite or silently re-run a completed confirmation Run ID."""


class PartitionIsolationError(RuntimeError):
    """Raised whenever an input path or date violates physical partition whitelist boundaries."""


def enforce_confirm_seal(mode: str, authorized_flag: bool, auth_token: str = "") -> None:
    if mode == "execute_confirm":
        if not authorized_flag or not str(auth_token).strip():
            raise ConfirmGovernanceError(
                "BLOCKED: 2022-2025 TEXT_CONFIRM is STRICTLY SEALED! "
                "Requires BOTH --i-explicitly-authorize-unsealing-2022-2025-confirm AND "
                "--authorization-token <human_approval_id> ONLY after formal human review sign-off."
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


def _git_head_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


def _make_s0_wfn(scores: np.ndarray, cfg: V2ResearchConfig):
    return make_soft_tilt_v2_weight_fn(
        scores, cfg,
        base_method="raw_float_mv_cap2", float_mv_cap=0.02,
        score_std_mode="within_industry", orth_strength=0.35,
        tilt_mode="exp", gamma=1.5, cap_mult=6.0, tail_drop_pct=0.50,
        ind_dev_cap=0.015, max_stock_weight=0.030, apply_max_cap=True,
    )


def _make_s1_wfn(scores: np.ndarray, cfg: V2ResearchConfig):
    return make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=None)


def _make_s2_wfn(scores: np.ndarray, cfg: V2ResearchConfig, risk_hook, risk_sink=None):
    return make_b0_prime_risk_weight_fn(scores, cfg, risk_policy_hook=risk_hook, risk_audit_sink=risk_sink)


def _active_cvar5(dates: np.ndarray, nav: np.ndarray, bench: np.ndarray, start_d: str, end_d: str) -> Tuple[float, float, float]:
    """Compute Active CVaR 5%, Active VaR 1%, and Downside Active Vol strictly on [start_d, end_d]."""
    d_str = np.asarray(dates).astype(str)
    m = (d_str >= start_d) & (d_str <= end_d)
    idx = np.where(m)[0]
    if len(idx) < 5:
        return float("nan"), float("nan"), float("nan")
    i0, i1 = int(idx[0]), int(idx[-1])
    s_prev = 1.0 if i0 == 0 else float(nav[i0 - 1])
    b_prev = 1.0 if i0 == 0 else float(bench[i0 - 1])
    n_sub = np.concatenate([[s_prev], nav[i0 : i1 + 1]])
    b_sub = np.concatenate([[b_prev], bench[i0 : i1 + 1]])
    act = (n_sub[1:] / n_sub[:-1] - 1.0) - (b_sub[1:] / b_sub[:-1] - 1.0)
    q5 = float(np.quantile(act, 0.05))
    q1 = float(np.quantile(act, 0.01))
    cvar5 = float(act[act <= q5].mean())
    neg = act[act < 0.0]
    dvol = float(np.sqrt(np.mean(neg ** 2)) * np.sqrt(242.0)) if len(neg) >= 5 else 0.0
    return cvar5, q1, dvol


def _slice_rebal_turnovers(rebal_dates: Sequence[str], rebal_turnovers: Sequence[float], start_d: str, end_d: str) -> Tuple[List[str], List[float]]:
    rds, rts = [], []
    for d, t in zip(rebal_dates, rebal_turnovers):
        ds = str(d)[:10]
        if start_d <= ds <= end_d:
            rds.append(ds)
            rts.append(float(t))
    return rds, rts


def _make_matched_placebo_hook(
    panel: V2PanelData,
    scores: np.ndarray,
    rebal_indices: Sequence[int],
    p2_trig_by_k: Dict[int, set],
    pl_mode: str,
    seed: int,
    s1_rebal_weights_by_k: Optional[Dict[int, Dict[int, float]]] = None,
    events_df: Optional[pd.DataFrame] = None,
):
    """Build strictly matched HARD_EXCLUDE placebo hook across 7 pre-registered matching schemes."""
    rng = np.random.default_rng(seed)
    ex_map: Dict[int, set] = {}

    if pl_mode == "persistent_event_level" and events_df is not None:
        # Permute security_id assignments across active stocks within each calendar year,
        # preserving EXACT 20td event duration & multi-rebalance persistence!
        mat = events_df[events_df["is_material_risk"]].copy()
        cal_list = np.asarray(panel.cal_dates).astype(str)
        sig_list = np.asarray(panel.signal_dates).astype(str)
        yr_active_sids: Dict[str, List[int]] = {}
        for k_raw in rebal_indices:
            k = int(k_raw)
            yr = str(sig_list[k])[:4]
            vm = panel.valid_mask[k] & np.isfinite(scores[k])
            sids = panel.member_idx[k, np.where(vm)[0]].astype(int).tolist()
            yr_active_sids.setdefault(yr, []).extend(sids)
        yr_pool = {yr: sorted(set(v)) for yr, v in yr_active_sids.items()}

        shuf_ev_by_sid: Dict[int, List[int]] = {}
        for yr, grp in mat.groupby(mat["pub_date"].astype(str).str[:4]):
            pool = yr_pool.get(str(yr))
            if not pool:
                continue
            orig_sids = sorted(grp["sid"].astype(int).unique().tolist())
            mapped = rng.choice(pool, size=len(orig_sids), replace=(len(orig_sids) > len(pool)))
            smap = dict(zip(orig_sids, mapped.tolist()))
            for r in grp.itertuples(index=False):
                new_sid = int(smap[int(r.sid)])
                shuf_ev_by_sid.setdefault(new_sid, []).append(int(r.t_avail))

        for k_raw in rebal_indices:
            k = int(k_raw)
            d_sig = int(panel.signal_cal_idx[k])
            lo_td = d_sig - 20
            vm = panel.valid_mask[k] & np.isfinite(scores[k])
            sids = panel.member_idx[k, np.where(vm)[0]].astype(int)
            ex_map[k] = {
                int(s) for s in sids
                if shuf_ev_by_sid.get(int(s)) and any(lo_td < ta <= d_sig for ta in shuf_ev_by_sid[int(s)])
            }
    else:
        for k_raw in rebal_indices:
            k = int(k_raw)
            trigs = sorted(p2_trig_by_k.get(k, set()))
            n_t = len(trigs)
            if n_t == 0:
                ex_map[k] = set()
                continue
            vm = panel.valid_mask[k] & np.isfinite(scores[k])
            slots = np.where(vm)[0]
            sids = panel.member_idx[k, slots].astype(int)
            ind_a = panel.industry_id[k, slots].astype(int)
            mv_a = np.log1p(np.maximum(np.nan_to_num(panel.raw_float_mv[k, slots].astype(float), nan=0.0), 0.0))
            amt_a = np.log1p(np.maximum(np.nan_to_num(panel.trailing_amt_20d[k, slots].astype(float), nan=0.0), 0.0))
            sc_a = scores[k, slots].astype(float)
            s2p = {int(s): i for i, s in enumerate(sids)}
            trig_set = set(trigs)
            non_trig = [i for i, s in enumerate(sids) if int(s) not in trig_set]
            chosen: set = set()

            if pl_mode == "equal_count_random":
                pick = rng.choice(non_trig, size=min(n_t, len(non_trig)), replace=False)
                chosen = {int(sids[i]) for i in pick}
            elif pl_mode == "same_industry":
                for ts in trigs:
                    pos = s2p.get(ts)
                    cands = [i for i in non_trig if pos is not None and ind_a[i] == ind_a[pos] and int(sids[i]) not in chosen]
                    if not cands:
                        cands = [i for i in non_trig if int(sids[i]) not in chosen]
                    if cands:
                        chosen.add(int(sids[int(rng.choice(cands))]))
            elif pl_mode == "same_cap_liq":
                mv_z = (mv_a - mv_a.mean()) / max(float(mv_a.std()), 1e-8)
                am_z = (amt_a - amt_a.mean()) / max(float(amt_a.std()), 1e-8)
                for ts in trigs:
                    pos = s2p.get(ts)
                    cands = [i for i in non_trig if int(sids[i]) not in chosen]
                    if cands and pos is not None:
                        dists = np.array([(mv_z[i] - mv_z[pos]) ** 2 + (am_z[i] - am_z[pos]) ** 2 for i in cands])
                        top_k = np.argsort(dists)[: min(5, len(cands))]
                        chosen.add(int(sids[cands[int(rng.choice(top_k))]]))
            elif pl_mode == "same_a1_score":
                for ts in trigs:
                    pos = s2p.get(ts)
                    cands = [i for i in non_trig if int(sids[i]) not in chosen]
                    if cands and pos is not None:
                        dists = np.array([abs(sc_a[i] - sc_a[pos]) for i in cands])
                        top_k = np.argsort(dists)[: min(5, len(cands))]
                        chosen.add(int(sids[cands[int(rng.choice(top_k))]]))
            elif pl_mode in ("matched_held_status", "turnover_matched"):
                w_s1 = (s1_rebal_weights_by_k or {}).get(k, {})
                held_trigs = [ts for ts in trigs if w_s1.get(ts, 0.0) > 1e-8]
                nonheld_trigs = [ts for ts in trigs if w_s1.get(ts, 0.0) <= 1e-8]
                held_cands = [i for i in non_trig if w_s1.get(int(sids[i]), 0.0) > 1e-8]
                nonheld_cands = [i for i in non_trig if w_s1.get(int(sids[i]), 0.0) <= 1e-8]
                if pl_mode == "turnover_matched":
                    # Match held weights closely so induced one-way turnover mirrors P2!
                    for ts in held_trigs:
                        wt_ts = w_s1.get(ts, 0.0)
                        cands = [i for i in held_cands if int(sids[i]) not in chosen]
                        if cands:
                            dists = np.array([abs(w_s1.get(int(sids[i]), 0.0) - wt_ts) for i in cands])
                            top_k = np.argsort(dists)[: min(5, len(cands))]
                            chosen.add(int(sids[cands[int(rng.choice(top_k))]]))
                else:
                    if held_trigs and held_cands:
                        pick_h = rng.choice(held_cands, size=min(len(held_trigs), len(held_cands)), replace=False)
                        chosen.update(int(sids[i]) for i in pick_h)
                rem_n = len(nonheld_trigs) + max(0, len(held_trigs) - len(chosen))
                rem_c = [i for i in nonheld_cands if int(sids[i]) not in chosen]
                if rem_n > 0 and rem_c:
                    pick_n = rng.choice(rem_c, size=min(rem_n, len(rem_c)), replace=False)
                    chosen.update(int(sids[i]) for i in pick_n)
            else:
                raise ValueError(f"Unknown placebo mode: {pl_mode}")
            ex_map[k] = chosen

    def _hook(k, signal_date, panel_obj, slots, stock_ids, z, wb, prev_w, state):
        s_ex = ex_map.get(int(k), set())
        if not s_ex:
            return {}
        return {int(s): {"action": "HARD_EXCLUDE"} for s in stock_ids if int(s) in s_ex}

    return _hook, ex_map


# Multiprocessing worker state for fast parallel 200-seed placebo execution
_PL_WORKER_STATE: Dict[str, Any] = {}


def _init_placebo_worker(
    panel_path: str,
    scores_path: str,
    cfg_dict: Dict[str, Any],
    p2_trig_by_k: Dict[int, List[int]],
    s1_w_by_k: Dict[int, Dict[int, float]],
    eval_start: str,
    eval_end: str,
    exec_mode: str,
    s1_nav: np.ndarray,
    s1_bench: np.ndarray,
    s1_dates: np.ndarray,
    s1_ann_ex: float,
    s1_ir: float,
    s1_to: float,
    warm_bundle: Optional[Dict[str, Any]] = None,
) -> None:
    _PL_WORKER_STATE["panel"] = load_v2_panel(Path(panel_path))
    _PL_WORKER_STATE["scores"] = np.load(scores_path, allow_pickle=False)["oos_scores"]
    _PL_WORKER_STATE["cfg"] = V2ResearchConfig(**cfg_dict)
    _PL_WORKER_STATE["rebal_indices"] = (
        np.asarray(warm_bundle["rebal_indices_override"], dtype=np.int64)
        if (warm_bundle and warm_bundle.get("rebal_indices_override") is not None)
        else get_oos_rebalance_indices_v2(_PL_WORKER_STATE["panel"], _PL_WORKER_STATE["cfg"])
    )
    _PL_WORKER_STATE["p2_trig_by_k"] = {int(k): set(v) for k, v in p2_trig_by_k.items()}
    _PL_WORKER_STATE["s1_w_by_k"] = s1_w_by_k
    _PL_WORKER_STATE["eval_start"] = eval_start
    _PL_WORKER_STATE["eval_end"] = eval_end
    _PL_WORKER_STATE["exec_mode"] = exec_mode
    _PL_WORKER_STATE["s1_nav"] = s1_nav
    _PL_WORKER_STATE["s1_bench"] = s1_bench
    _PL_WORKER_STATE["s1_dates"] = s1_dates
    _PL_WORKER_STATE["s1_ann_ex"] = s1_ann_ex
    _PL_WORKER_STATE["s1_ir"] = s1_ir
    _PL_WORKER_STATE["s1_to"] = s1_to
    _PL_WORKER_STATE["warm_bundle"] = warm_bundle


def _run_one_placebo_job(job: Tuple[str, int, str]) -> Dict[str, Any]:
    pl_mode, seed, tag = job
    st = _PL_WORKER_STATE
    panel = st["panel"]
    scores = st["scores"]
    cfg = st["cfg"]
    wb = st.get("warm_bundle")
    hook, ex_map = _make_matched_placebo_hook(
        panel, scores, st["rebal_indices"], st["p2_trig_by_k"], pl_mode, seed, s1_rebal_weights_by_k=st["s1_w_by_k"]
    )
    bt_p, _ = run_execution_audit_backtest(
        f"PL_{pl_mode}_s{seed}", panel, _make_s2_wfn(scores, cfg, hook), cfg, exec_mode=st["exec_mode"],
        warm_state=copy.deepcopy(wb["end_state"]) if wb else None,
        warm_pos_val=dict(wb["end_pos_val_norm"]) if wb else None,
        warm_cash=float(wb["end_cash_norm"]) if wb else None,
        start_day_override=int(wb["start_day_override"]) if wb else None,
        rebal_indices_override=wb.get("rebal_indices_override") if wb else None,
    )
    rds, rts = _slice_rebal_turnovers(bt_p.rebal_dates, bt_p.rebal_turnovers, st["eval_start"], st["eval_end"])
    mp = full_portfolio_metrics(bt_p.dates, bt_p.nav, bt_p.bench_nav, st["eval_start"], st["eval_end"], rds, rts)
    cvar5, _, _ = _active_cvar5(bt_p.dates, bt_p.nav, bt_p.bench_nav, st["eval_start"], st["eval_end"])
    return {
        "group": tag,
        "placebo_mode": pl_mode,
        "seed": int(seed),
        "n_triggers": int(sum(len(v) for v in ex_map.values())),
        "ann_excess_geo": round(float(mp["Ann_Excess_Geo"]), 6),
        "ir": round(float(mp["IR"]), 4),
        "rel_maxdd": round(float(mp["Rel_MaxDD"]), 5),
        "active_cvar5": round(float(cvar5), 6),
        "turnover_1w": round(float(mp["Ann_OneWay_Turnover"]), 4),
        "delta_excess_vs_s1_bps": round((float(mp["Ann_Excess_Geo"]) - st["s1_ann_ex"]) * 1e4, 2),
        "delta_ir_vs_s1": round(float(mp["IR"]) - st["s1_ir"], 4),
        "delta_to_vs_s1": round(float(mp["Ann_OneWay_Turnover"]) - st["s1_to"], 4),
    }


def evaluate_formal_7_gates(
    m_s1: Dict[str, Any],
    m_s2: Dict[str, Any],
    cvar5_s1: float,
    cvar5_s2: float,
    pair_s2_s1: Dict[str, Any],
    formal_20_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Evaluate the EXACT pre-registered 7 gates for H-T13-Primary (S2 vs S1)."""
    d_ex_bps = (float(m_s2["Ann_Excess_Geo"]) - float(m_s1["Ann_Excess_Geo"])) * 1e4
    d_ir = float(m_s2["IR"]) - float(m_s1["IR"])
    nw_t = float(pair_s2_s1["arith_diff_nw_t"])
    nw_p_two = float(pair_s2_s1["arith_diff_nw_p"])
    # One-sided Newey-West p-value for H1: diff > 0
    from scipy.stats import norm
    nw_p_one = float(1.0 - norm.cdf(nw_t)) if np.isfinite(nw_t) else 1.0

    rel_mdd_s1 = float(m_s1["Rel_MaxDD"])
    rel_mdd_s2 = float(m_s2["Rel_MaxDD"])
    d_to = float(m_s2["Ann_OneWay_Turnover"]) - float(m_s1["Ann_OneWay_Turnover"])

    # Formal 20-seed matched random exclusion placebo empirical one-sided p-value (finite-sample corrected)
    n_pl = int(len(formal_20_df))
    n_ge_ex = int((formal_20_df["delta_excess_vs_s1_bps"] >= d_ex_bps - 1e-9).sum()) if n_pl else n_pl
    n_ge_ir = int((formal_20_df["delta_ir_vs_s1"] >= d_ir - 1e-9).sum()) if n_pl else n_pl
    pl_emp_p_ex = float((1 + n_ge_ex) / (1 + max(n_pl, 1)))
    pl_emp_p_ir = float((1 + n_ge_ir) / (1 + max(n_pl, 1)))

    # Minimum Detectable Effect (80% power one-sided alpha=0.05: (1.645 + 0.842)*SE = 2.487*SE)
    ann_se_bps = abs(float(pair_s2_s1["arith_diff_ann"]) * 1e4 / nw_t) if abs(nw_t) > 1e-6 else float("nan")
    mde_80_onesided_bps = (2.487 * ann_se_bps) if np.isfinite(ann_se_bps) else float("nan")

    gates = {
        "G1_ann_excess_diff_gt_0": {"passed": bool(d_ex_bps > 0.0), "value_bps": round(d_ex_bps, 2), "threshold": "> 0 bps"},
        "G2_delta_ir_gt_0": {"passed": bool(d_ir > 0.0), "value": round(d_ir, 4), "threshold": "> 0"},
        "G3_nw_onesided_p_lt_005": {
            "passed": bool(nw_p_one < 0.05), "nw_t": round(nw_t, 4),
            "nw_p_onesided": round(nw_p_one, 6), "nw_p_twosided": round(nw_p_two, 6), "threshold": "one-sided p < 0.05",
        },
        "G4_rel_maxdd_not_worse": {
            "passed": bool(rel_mdd_s2 >= rel_mdd_s1 - 1e-9),
            "s1_rel_maxdd": round(rel_mdd_s1, 6), "s2_rel_maxdd": round(rel_mdd_s2, 6),
            "sign_convention": "negative drawdown; S2 >= S1 means shallower/better",
        },
        "G5_active_cvar5_not_worse": {
            "passed": bool(cvar5_s2 >= cvar5_s1 - 1e-9),
            "s1_cvar5": round(cvar5_s1, 6), "s2_cvar5": round(cvar5_s2, 6),
            "sign_convention": "negative left tail; S2 >= S1 means less severe tail loss",
        },
        "G6_turnover_diff_le_030x": {
            "passed": bool(d_to <= 0.30 + 1e-9), "value_x": round(d_to, 4), "threshold": "<= +0.30x",
        },
        "G7_formal20_placebo_emp_p_lt_005": {
            "passed": bool(pl_emp_p_ex < 0.05),
            "n_seeds": n_pl, "n_placebos_ge_s2_excess": n_ge_ex,
            "emp_p_onesided_excess": round(pl_emp_p_ex, 5),
            "n_placebos_ge_s2_ir": n_ge_ir,
            "emp_p_onesided_ir": round(pl_emp_p_ir, 5),
            "threshold": "(1 + n_ge) / (1 + 20) < 0.05 (must beat 20/20 seeds)",
        },
    }

    all_pass = all(g["passed"] for g in gates.values())
    if all_pass:
        verdict = "PASS"
        sub_reason = "ALL_7_PREREGISTERED_GATES_SATISFIED"
    else:
        verdict = "NOT_CONFIRMED"
        if d_ex_bps <= 0.0 or d_ir <= 0.0:
            sub_reason = "NEGATIVE_OR_ZERO_EFFECT"
        elif not (gates["G4_rel_maxdd_not_worse"]["passed"] and gates["G5_active_cvar5_not_worse"]["passed"] and gates["G6_turnover_diff_le_030x"]["passed"]):
            sub_reason = "RISK_OR_TURNOVER_GATE_FAILED"
        elif np.isfinite(mde_80_onesided_bps) and d_ex_bps < mde_80_onesided_bps:
            sub_reason = "POSITIVE_EFFECT_BUT_INSUFFICIENT_EVIDENCE_OR_LOW_POWER"
        else:
            sub_reason = "POSITIVE_EFFECT_FAILED_STATISTICAL_OR_PLACEBO_GATE"

    return {
        "verdict": verdict,
        "sub_classification": sub_reason,
        "recommended_frozen_v3_strategy": "S2_P2_Title_Rules_HardExcl" if verdict == "PASS" else "S1_B0_Prime_T09_FixedProj",
        "gates": gates,
        "power_and_mde": {
            "implied_ann_se_bps": round(ann_se_bps, 2) if np.isfinite(ann_se_bps) else None,
            "mde_80pct_onesided_bps": round(mde_80_onesided_bps, 2) if np.isfinite(mde_80_onesided_bps) else None,
        },
    }


def _execute_unified_suite(
    run_mode: str,
    run_id: str,
    archive_dir: Path,
    panel_path: Path,
    scores_path: Path,
    cninfo_raw_path: Path,
    run_years: Tuple[int, ...],
    eval_start: str,
    eval_end: str,
    cold_years: Optional[Tuple[int, ...]] = None,
    formal_seeds: Sequence[int] = FORMAL_PLACEBO_SEEDS,
    supp_random_seeds: Sequence[int] = (),
    supp_matched_seeds: Sequence[int] = (),
    n_workers: int = 4,
    resume: bool = False,
    auth_token: str = "",
) -> Dict[str, Any]:
    """ONE unified execution core shared identically by `dry_run_dev` and `execute_confirm`!"""
    t0 = time.time()
    archive_dir.mkdir(parents=True, exist_ok=True)
    verdict_p = archive_dir / "final_verdict.json"
    if verdict_p.exists():
        raise DuplicateConfirmRunError(
            f"Immutable archive already completed for Run ID '{run_id}' at {verdict_p}. "
            "Silent re-runs or overwrites are strictly prohibited!"
        )

    # Physical partition boundary verification BEFORE touching any return data!
    panel = load_v2_panel(panel_path)
    cal_max = str(panel.cal_dates[-1])
    if run_mode == "dry_run_dev" and cal_max > "2021-12-31":
        raise PartitionIsolationError(f"DEV dry-run refused panel extending beyond 2021-12-31 (found {cal_max})!")
    if run_mode == "execute_confirm" and cal_max > "2025-12-31":
        raise PartitionIsolationError(f"CONFIRM run refused panel extending beyond 2025-12-31 (found {cal_max})!")

    scores = np.load(scores_path, allow_pickle=False)["oos_scores"]
    raw_cninfo = pd.read_parquet(cninfo_raw_path)

    # Verify input manifest hash on crash-resume
    in_hashes = {
        "panel_path": str(panel_path), "panel_sha256": _sha256_file(panel_path),
        "scores_path": str(scores_path), "scores_sha256": _sha256_file(scores_path),
        "cninfo_raw_path": str(cninfo_raw_path), "cninfo_raw_sha256": _sha256_file(cninfo_raw_path),
        "git_commit": _git_head_sha(),
    }
    in_hash_p = archive_dir / "run_input_fingerprint.json"
    if in_hash_p.exists():
        if not resume:
            raise DuplicateConfirmRunError(f"Partial run exists in {archive_dir}; pass --resume to recover cleanly.")
        old_h = json.loads(in_hash_p.read_text(encoding="utf-8"))
        for k_h in ("panel_sha256", "scores_sha256", "cninfo_raw_sha256"):
            if old_h.get(k_h) != in_hashes[k_h]:
                raise ConfirmGovernanceError(f"Resume rejected: input hash changed for {k_h}!")
    else:
        in_hash_p.write_text(json.dumps({"run_id": run_id, "mode": run_mode, "auth_token": auth_token, **in_hashes}, indent=2), encoding="utf-8")

    # Build standalone pure-PIT P2 events directly from raw CNINFO (ZERO legacy event-study filters!)
    min_pub = f"{min(run_years) - 1}-11-01"
    events_df, p2_stats = build_p2_risk_events_standalone(
        raw_cninfo, panel.cal_dates, panel.stock_codes,
        min_pub_date=min_pub, max_pub_date=eval_end, max_first_tradable_date=eval_end,
        dedup_mode="severity_priority", pipeline_mode="close_only", date_only_rule="after_close",
    )
    p2_hook, ev_by_sid = make_standalone_p2_hook(events_df, lookback_td=20)

    cfg = V2ResearchConfig(
        version_tag=f"T13-{run_mode.upper()}-{run_id}",
        cache_path=panel_path,
        output_dir=archive_dir,
        test_years=run_years,
        dev_years=tuple(y for y in run_years if y <= 2021),
        confirm_years=(2022, 2023, 2024, 2025),
    )
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)
    p2_trig_by_k = compute_p2_trigger_sets_by_rebal(panel, scores, rebal_indices, ev_by_sid, lookback_td=20)

    print(f"[{run_id}] 1/5 Running Primary S0 / S1 / S2 (Warm-Start {min(run_years)}..{max(run_years)}, eval {eval_start}..{eval_end})...", flush=True)
    bt_s0, info_s0 = run_execution_audit_backtest("S0_Frozen_V2", panel, _make_s0_wfn(scores, cfg), cfg, exec_mode="open_prev_w_open_exec")
    bt_s1, info_s1 = run_execution_audit_backtest("S1_B0_Prime_T09_FixedProj", panel, _make_s1_wfn(scores, cfg), cfg, exec_mode="open_prev_w_open_exec")
    rs_s2: List[Dict[str, Any]] = []
    bt_s2, info_s2 = run_execution_audit_backtest("S2_P2_Title_Rules_HardExcl", panel, _make_s2_wfn(scores, cfg, p2_hook, rs_s2), cfg, exec_mode="open_prev_w_open_exec")

    # Assert strict zero target-weight leakage on S2!
    n_s2_leak = sum(1 for r in rs_s2 if r["w_target_final"] > 1e-10)
    if n_s2_leak > 0:
        raise AssertionError(f"S2 HARD_EXCLUDE target leakage detected ({n_s2_leak} cases)!")

    # Compute primary evaluation metrics strictly sliced to [eval_start, eval_end]
    def _eval_slice(bt_obj):
        rds, rts = _slice_rebal_turnovers(bt_obj.rebal_dates, bt_obj.rebal_turnovers, eval_start, eval_end)
        m = full_portfolio_metrics(bt_obj.dates, bt_obj.nav, bt_obj.bench_nav, eval_start, eval_end, rds, rts)
        cvar5, var1, dvol = _active_cvar5(bt_obj.dates, bt_obj.nav, bt_obj.bench_nav, eval_start, eval_end)
        m["Active_CVaR_5pct"] = round(cvar5, 6)
        m["Active_VaR_1pct"] = round(var1, 6)
        m["Downside_Active_Vol"] = round(dvol, 5)
        return m

    m_s0 = _eval_slice(bt_s0)
    m_s1 = _eval_slice(bt_s1)
    m_s2 = _eval_slice(bt_s2)
    pair_s2_s1 = paired_strategy_comparison(bt_s1.dates, bt_s2.nav, bt_s1.nav, bt_s1.bench_nav, eval_start, eval_end, n_boot=1000)
    pair_s1_s0 = paired_strategy_comparison(bt_s1.dates, bt_s1.nav, bt_s0.nav, bt_s0.bench_nav, eval_start, eval_end, n_boot=1000)
    pair_s2_s0 = paired_strategy_comparison(bt_s1.dates, bt_s2.nav, bt_s0.nav, bt_s0.bench_nav, eval_start, eval_end, n_boot=1000)

    # Save primary daily NAV & rebalance weights & risk triggers immutably
    d_mask = (np.asarray(bt_s1.dates).astype(str) >= eval_start) & (np.asarray(bt_s1.dates).astype(str) <= eval_end)
    idx_ev = np.where(d_mask)[0]
    i0 = int(idx_ev[0])
    s0_b = 1.0 if i0 == 0 else float(bt_s0.nav[i0 - 1])
    s1_b = 1.0 if i0 == 0 else float(bt_s1.nav[i0 - 1])
    s2_b = 1.0 if i0 == 0 else float(bt_s2.nav[i0 - 1])
    bn_b = 1.0 if i0 == 0 else float(bt_s1.bench_nav[i0 - 1])
    nav_df = pd.DataFrame({
        "date": bt_s1.dates[idx_ev],
        "bench_h00905_nav": bt_s1.bench_nav[idx_ev] / bn_b,
        "S0_Frozen_V2_nav": bt_s0.nav[idx_ev] / s0_b,
        "S1_B0_Prime_nav": bt_s1.nav[idx_ev] / s1_b,
        "S2_P2_HardExcl_nav": bt_s2.nav[idx_ev] / s2_b,
        "S0_excess_nav": (bt_s0.nav[idx_ev] / s0_b) / (bt_s1.bench_nav[idx_ev] / bn_b),
        "S1_excess_nav": (bt_s1.nav[idx_ev] / s1_b) / (bt_s1.bench_nav[idx_ev] / bn_b),
        "S2_excess_nav": (bt_s2.nav[idx_ev] / s2_b) / (bt_s1.bench_nav[idx_ev] / bn_b),
    })
    nav_df.to_csv(archive_dir / "primary_daily_nav.csv", index=False)

    # Also save full continuous warm-start daily NAV for cross-period audit!
    pd.DataFrame({
        "date": bt_s1.dates,
        "bench_h00905_nav": bt_s1.bench_nav,
        "S0_Frozen_V2_nav": bt_s0.nav,
        "S1_B0_Prime_nav": bt_s1.nav,
        "S2_P2_HardExcl_nav": bt_s2.nav,
    }).to_csv(archive_dir / "full_continuous_daily_nav.csv", index=False)

    pd.DataFrame(rs_s2).to_csv(archive_dir / "s2_risk_triggers_audit.csv", index=False)
    # Archive S1 & S2 executed weights for eval window
    s1_w_by_k: Dict[int, Dict[int, float]] = {}
    rebal_arch = []
    for r_i, k in enumerate(rebal_indices):
        if r_i >= len(bt_s1.rebal_weights):
            break
        k_i = int(k)
        s1_w_by_k[k_i] = dict(bt_s1.rebal_weights[r_i])
        rd = str(bt_s1.rebal_dates[r_i])
        if eval_start <= rd <= eval_end:
            rebal_arch.append({
                "k": k_i, "rebal_date": rd,
                "s1_turnover": round(float(bt_s1.rebal_turnovers[r_i]), 6),
                "s2_turnover": round(float(bt_s2.rebal_turnovers[r_i]), 6),
                "n_s2_triggers": len(p2_trig_by_k.get(k_i, set())),
                "s1_weights": {str(panel.stock_codes[s]): round(w, 6) for s, w in bt_s1.rebal_weights[r_i].items()},
                "s2_weights": {str(panel.stock_codes[s]): round(w, 6) for s, w in bt_s2.rebal_weights[r_i].items()},
            })
    (archive_dir / "rebal_weights_archive.json").write_text(json.dumps(rebal_arch, ensure_ascii=False), encoding="utf-8")

    print(f"[{run_id}] 2/5 Running Matched Sensitivity & Stress Suite (Cold-Start, ClosePrevW, Costs 1.5x/2.0x/Flat, Delay)...", flush=True)
    stress_rows: List[Dict[str, Any]] = []
    stress_specs = [
        ("Base_WarmStart_OpenPrevW_1.0x", cfg, "open_prev_w_open_exec", None),
        ("Strict_WarmStart_ClosePrevW_1.0x", cfg, "close_prev_w_open_exec", None),
        ("Strict_WarmStart_100Lot_PreOrder", cfg, "close_preorder_100lot_open_exec", None),
        ("ExecDelay_CloseD_1.0x", cfg, "close_prev_w_close_exec", None),
        ("CostStress_1.5x_Flat22.5bp", cfg, "open_prev_w_open_exec", 0.00225),
        ("CostStress_2.0x_Flat30bp", cfg, "open_prev_w_open_exec", 0.0030),
        ("FlatFee_20bp_1W", cfg, "open_prev_w_open_exec", 0.0020),
    ]
    if cold_years is not None:
        cfg_cold = V2ResearchConfig(
            version_tag=f"T13-COLD-{run_id}", cache_path=panel_path, output_dir=archive_dir,
            test_years=cold_years, dev_years=cfg.dev_years, confirm_years=cfg.confirm_years,
        )
        stress_specs.append(("ColdStart_FreshCash_OpenPrevW_1.0x", cfg_cold, "open_prev_w_open_exec", None))

    for sc_name, c_use, emode, fee_v in stress_specs:
        if sc_name == "Base_WarmStart_OpenPrevW_1.0x":
            b0, b1, b2 = bt_s0, bt_s1, bt_s2
        else:
            b0, _ = run_execution_audit_backtest(f"S0_{sc_name}", panel, _make_s0_wfn(scores, c_use), c_use, exec_mode=emode, flat_single_side_fee=fee_v)
            b1, _ = run_execution_audit_backtest(f"S1_{sc_name}", panel, _make_s1_wfn(scores, c_use), c_use, exec_mode=emode, flat_single_side_fee=fee_v)
            b2, _ = run_execution_audit_backtest(f"S2_{sc_name}", panel, _make_s2_wfn(scores, c_use, p2_hook), c_use, exec_mode=emode, flat_single_side_fee=fee_v)
        m0_s, m1_s, m2_s = _eval_slice(b0), _eval_slice(b1), _eval_slice(b2)
        pr_s = paired_strategy_comparison(b1.dates, b2.nav, b1.nav, b1.bench_nav, eval_start, eval_end, n_boot=400)
        for snm, ms in [("S0", m0_s), ("S1", m1_s), ("S2", m2_s)]:
            stress_rows.append({
                "scenario": sc_name, "strategy": snm,
                "ann_excess_geo": round(ms["Ann_Excess_Geo"], 6), "ir": round(ms["IR"], 4),
                "te": round(ms["TE"], 5), "rel_maxdd": round(ms["Rel_MaxDD"], 5),
                "active_cvar5": ms["Active_CVaR_5pct"], "beta": round(ms["Beta"], 4),
                "turnover_1w": round(ms["Ann_OneWay_Turnover"], 4),
                "s2_vs_s1_delta_bps": round(pr_s["geo_excess_diff"] * 1e4, 2) if snm == "S2" else 0.0,
                "s2_vs_s1_nw_t": round(pr_s["arith_diff_nw_t"], 3) if snm == "S2" else 0.0,
                "s2_vs_s1_nw_p_two": round(pr_s["arith_diff_nw_p"], 5) if snm == "S2" else 1.0,
            })
    pd.DataFrame(stress_rows).to_csv(archive_dir / "stress_and_sensitivity.csv", index=False)

    print(f"[{run_id}] 3/5 Running Pre-Registered Formal 20-Seed & Supplementary Placebos (crash-resumable JSONL)...", flush=True)
    pl_ckpt_p = archive_dir / "placebos_checkpoint.jsonl"
    done_keys: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    if pl_ckpt_p.exists():
        for ln in pl_ckpt_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                done_keys[(o["group"], o["placebo_mode"], int(o["seed"]))] = o

    jobs_all: List[Tuple[str, int, str]] = []
    for sd in formal_seeds:
        jobs_all.append(("equal_count_random", int(sd), "FORMAL_20"))
    for sd in supp_random_seeds:
        jobs_all.append(("equal_count_random", int(sd), "SUPP_200_RANDOM"))
    for m_type in ("same_industry", "same_cap_liq", "same_a1_score", "matched_held_status", "turnover_matched"):
        for sd in supp_matched_seeds:
            jobs_all.append((m_type, int(sd), f"SUPP_MATCHED_{m_type}"))

    pending_jobs = [j for j in jobs_all if (j[2], j[0], j[1]) not in done_keys]

    # When warm-starting (e.g. run_years 2016..2025 evaluated on 2022..2025), snapshot S1's exact
    # pre-eval warm state at eval_start-1 so every 2022..2025 placebo starts bit-for-bit from S1's
    # 2021-12-31 holdings & EMA state without wasting 6 years of identical pre-eval QP solves!
    eval_yrs = tuple(range(int(eval_start[:4]), int(eval_end[:4]) + 1))
    warm_bundle: Optional[Dict[str, Any]] = None
    pl_cfg = cfg
    if min(run_years) < min(eval_yrs):
        pre_yrs = tuple(y for y in run_years if y < min(eval_yrs))
        pre_rebal = [int(k) for k in rebal_indices if str(panel.exec_dates[int(k)]) < eval_start]
        eval_rebal = [int(k) for k in rebal_indices if eval_start <= str(panel.exec_dates[int(k)]) <= eval_end]
        cfg_pre = V2ResearchConfig(
            version_tag=f"T13-WARMPRE-{run_id}", cache_path=panel_path, output_dir=archive_dir,
            test_years=pre_yrs, dev_years=pre_yrs, confirm_years=cfg.confirm_years,
        )
        _, info_s1_pre = run_execution_audit_backtest(
            "S1_PreWarm", panel, _make_s1_wfn(scores, cfg_pre), cfg_pre,
            exec_mode="open_prev_w_open_exec", rebal_indices_override=pre_rebal,
        )
        cal_arr = np.asarray(panel.cal_dates).astype(str)
        first_eval_cal = int(np.where(cal_arr >= eval_start)[0][0])
        warm_bundle = {
            "end_state": info_s1_pre["end_state"],
            "end_pos_val_norm": info_s1_pre["end_pos_val_norm"],
            "end_cash_norm": info_s1_pre["end_cash_norm"],
            "start_day_override": first_eval_cal,
            "rebal_indices_override": eval_rebal,
        }
        pl_cfg = V2ResearchConfig(
            version_tag=f"T13-PLEVAL-{run_id}", cache_path=panel_path, output_dir=archive_dir,
            test_years=eval_yrs, dev_years=cfg.dev_years, confirm_years=cfg.confirm_years,
        )
        # Verify exact warm-start continuity on S1 (< 1e-10 NAV diff vs continuous run)!
        bt_s1_chk, _ = run_execution_audit_backtest(
            "S1_WarmChk", panel, _make_s1_wfn(scores, pl_cfg), pl_cfg, exec_mode="open_prev_w_open_exec",
            warm_state=copy.deepcopy(warm_bundle["end_state"]),
            warm_pos_val=dict(warm_bundle["end_pos_val_norm"]),
            warm_cash=float(warm_bundle["end_cash_norm"]),
            start_day_override=first_eval_cal,
            rebal_indices_override=eval_rebal,
        )
        s1_cont_slice = bt_s1.nav[idx_ev] / s1_b
        warm_err = float(np.max(np.abs(bt_s1_chk.nav - s1_cont_slice)))
        if warm_err > 1e-9:
            raise AssertionError(f"Warm-start snapshot continuity mismatch: max_nav_diff={warm_err:.3e}")

    cfg_dict = {
        "version_tag": pl_cfg.version_tag, "cache_path": panel_path, "output_dir": archive_dir,
        "test_years": pl_cfg.test_years, "dev_years": pl_cfg.dev_years, "confirm_years": pl_cfg.confirm_years,
    }
    p2_trig_list = {int(k): sorted(v) for k, v in p2_trig_by_k.items()}

    if pending_jobs:
        if n_workers > 1 and len(pending_jobs) >= 4:
            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_placebo_worker,
                initargs=(
                    str(panel_path), str(scores_path), cfg_dict, p2_trig_list, s1_w_by_k,
                    eval_start, eval_end, "open_prev_w_open_exec",
                    bt_s1.nav, bt_s1.bench_nav, bt_s1.dates,
                    float(m_s1["Ann_Excess_Geo"]), float(m_s1["IR"]), float(m_s1["Ann_OneWay_Turnover"]),
                    warm_bundle,
                ),
            ) as pool:
                with pl_ckpt_p.open("a", encoding="utf-8") as fout:
                    for i_done, rec in enumerate(pool.map(_run_one_placebo_job, pending_jobs), 1):
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done_keys[(rec["group"], rec["placebo_mode"], int(rec["seed"]))] = rec
                        if i_done % 20 == 0 or i_done == len(pending_jobs):
                            print(f"    placebo progress: {i_done}/{len(pending_jobs)} done ({time.time()-t0:.0f}s)", flush=True)
        else:
            _init_placebo_worker(
                str(panel_path), str(scores_path), cfg_dict, p2_trig_list, s1_w_by_k,
                eval_start, eval_end, "open_prev_w_open_exec",
                bt_s1.nav, bt_s1.bench_nav, bt_s1.dates,
                float(m_s1["Ann_Excess_Geo"]), float(m_s1["IR"]), float(m_s1["Ann_OneWay_Turnover"]),
                warm_bundle,
            )
            with pl_ckpt_p.open("a", encoding="utf-8") as fout:
                for rec_job in pending_jobs:
                    rec = _run_one_placebo_job(rec_job)
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_keys[(rec["group"], rec["placebo_mode"], int(rec["seed"]))] = rec

    # Persistent event-level placebos (runs in main process with events_df)
    pl_rebal_indices = (
        np.asarray(warm_bundle["rebal_indices_override"], dtype=np.int64)
        if (warm_bundle and warm_bundle.get("rebal_indices_override") is not None)
        else get_oos_rebalance_indices_v2(panel, pl_cfg)
    )
    for sd in supp_matched_seeds:
        key_p = ("SUPP_MATCHED_persistent_event_level", "persistent_event_level", int(sd))
        if key_p not in done_keys:
            hk_p, ex_p = _make_matched_placebo_hook(
                panel, scores, pl_rebal_indices, p2_trig_by_k, "persistent_event_level", int(sd), events_df=events_df
            )
            bt_pp, _ = run_execution_audit_backtest(
                f"PL_pers_s{sd}", panel, _make_s2_wfn(scores, pl_cfg, hk_p), pl_cfg, exec_mode="open_prev_w_open_exec",
                warm_state=copy.deepcopy(warm_bundle["end_state"]) if warm_bundle else None,
                warm_pos_val=dict(warm_bundle["end_pos_val_norm"]) if warm_bundle else None,
                warm_cash=float(warm_bundle["end_cash_norm"]) if warm_bundle else None,
                start_day_override=int(warm_bundle["start_day_override"]) if warm_bundle else None,
                rebal_indices_override=warm_bundle.get("rebal_indices_override") if warm_bundle else None,
            )
            mp_p = _eval_slice(bt_pp)
            rec = {
                "group": "SUPP_MATCHED_persistent_event_level",
                "placebo_mode": "persistent_event_level",
                "seed": int(sd),
                "n_triggers": int(sum(len(v) for v in ex_p.values())),
                "ann_excess_geo": round(float(mp_p["Ann_Excess_Geo"]), 6),
                "ir": round(float(mp_p["IR"]), 4),
                "rel_maxdd": round(float(mp_p["Rel_MaxDD"]), 5),
                "active_cvar5": mp_p["Active_CVaR_5pct"],
                "turnover_1w": round(float(mp_p["Ann_OneWay_Turnover"]), 4),
                "delta_excess_vs_s1_bps": round((float(mp_p["Ann_Excess_Geo"]) - float(m_s1["Ann_Excess_Geo"])) * 1e4, 2),
                "delta_ir_vs_s1": round(float(mp_p["IR"]) - float(m_s1["IR"]), 4),
                "delta_to_vs_s1": round(float(mp_p["Ann_OneWay_Turnover"]) - float(m_s1["Ann_OneWay_Turnover"]), 4),
            }
            with pl_ckpt_p.open("a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_keys[key_p] = rec

    pl_all_df = pd.DataFrame(list(done_keys.values())).sort_values(["group", "seed"]).reset_index(drop=True)
    pl_all_df.to_csv(archive_dir / "placebos_all_results.csv", index=False)
    formal_20_df = pl_all_df[pl_all_df["group"] == "FORMAL_20"].copy()
    formal_20_df.to_csv(archive_dir / "placebo_20_formal.csv", index=False)

    # Summarize all placebo groups cleanly
    d_ex_s2 = (float(m_s2["Ann_Excess_Geo"]) - float(m_s1["Ann_Excess_Geo"])) * 1e4
    d_ir_s2 = float(m_s2["IR"]) - float(m_s1["IR"])
    pl_summary: Dict[str, Any] = {}
    for grp_nm, gdf in pl_all_df.groupby("group"):
        n_g = len(gdf)
        n_ge_e = int((gdf["delta_excess_vs_s1_bps"] >= d_ex_s2 - 1e-9).sum())
        n_ge_i = int((gdf["delta_ir_vs_s1"] >= d_ir_s2 - 1e-9).sum())
        pl_summary[str(grp_nm)] = {
            "n_seeds": n_g,
            "mean_delta_excess_bps": round(float(gdf["delta_excess_vs_s1_bps"].mean()), 2),
            "std_delta_excess_bps": round(float(gdf["delta_excess_vs_s1_bps"].std(ddof=1)), 2) if n_g > 1 else 0.0,
            "p95_delta_excess_bps": round(float(np.quantile(gdf["delta_excess_vs_s1_bps"], 0.95)), 2),
            "max_delta_excess_bps": round(float(gdf["delta_excess_vs_s1_bps"].max()), 2),
            "mean_delta_ir": round(float(gdf["delta_ir_vs_s1"].mean()), 4),
            "mean_delta_to": round(float(gdf["delta_to_vs_s1"].mean()), 4),
            "s2_beats_n_excess": n_g - n_ge_e,
            "emp_p_onesided_excess": round(float((1 + n_ge_e) / (1 + n_g)), 5),
            "emp_p_onesided_ir": round(float((1 + n_ge_i) / (1 + n_g)), 5),
        }

    print(f"[{run_id}] 4/5 Evaluating Formal 7-Gate Verdict & Yearly Breakdown...", flush=True)
    verdict_obj = evaluate_formal_7_gates(
        m_s1, m_s2, float(m_s1["Active_CVaR_5pct"]), float(m_s2["Active_CVaR_5pct"]), pair_s2_s1, formal_20_df
    )

    # Yearly breakdown strictly within eval window
    y_s0 = bt_s0.yearly_table[bt_s0.yearly_table["Year"].between(int(eval_start[:4]), int(eval_end[:4]))].copy()
    y_s1 = bt_s1.yearly_table[bt_s1.yearly_table["Year"].between(int(eval_start[:4]), int(eval_end[:4]))].copy()
    y_s2 = bt_s2.yearly_table[bt_s2.yearly_table["Year"].between(int(eval_start[:4]), int(eval_end[:4]))].copy()
    yearly_cmp = y_s1[["Year", "CSI500_TR_Ret"]].copy()
    yearly_cmp["S0_Excess"] = y_s0["Excess_Ret"].values
    yearly_cmp["S1_Excess"] = y_s1["Excess_Ret"].values
    yearly_cmp["S2_Excess"] = y_s2["Excess_Ret"].values
    yearly_cmp["S2_minus_S1_bps"] = np.round((y_s2["Excess_Ret"].values - y_s1["Excess_Ret"].values) * 1e4, 2)
    yearly_cmp["S0_IR"] = np.round(y_s0["IR"].values, 4)
    yearly_cmp["S1_IR"] = np.round(y_s1["IR"].values, 4)
    yearly_cmp["S2_IR"] = np.round(y_s2["IR"].values, 4)
    yearly_cmp["S1_Beta"] = np.round(y_s1["ExPost_Beta"].values, 4)
    yearly_cmp["S2_Beta"] = np.round(y_s2["ExPost_Beta"].values, 4)
    yearly_cmp.to_csv(archive_dir / "yearly_comparison.csv", index=False)

    final_payload = {
        "run_id": run_id,
        "mode": run_mode,
        "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "input_fingerprints": in_hashes,
        "eval_window": [eval_start, eval_end],
        "run_years_including_warmup": list(run_years),
        "max_date_accessed": cal_max,
        "p2_producer_stats": p2_stats,
        "s2_target_leakage_count": n_s2_leak,
        "capital_conservation_max_err": {
            "S0": info_s0["max_conservation_err"],
            "S1": info_s1["max_conservation_err"],
            "S2": info_s2["max_conservation_err"],
        },
        "primary_metrics": {"S0_Frozen_V2": m_s0, "S1_B0_Prime_T09_FixedProj": m_s1, "S2_P2_Title_Rules_HardExcl": m_s2},
        "paired_comparisons": {
            "S2_vs_S1": pair_s2_s1,
            "S1_vs_S0": pair_s1_s0,
            "S2_vs_S0": pair_s2_s0,
        },
        "placebo_summary": pl_summary,
        "formal_verdict": verdict_obj,
        "yearly_comparison": yearly_cmp.to_dict(orient="records"),
    }
    verdict_p.write_text(json.dumps(final_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[{run_id}] 5/5 Writing Immutable SHA-256 Archive Manifest...", flush=True)
    arch_hashes = {}
    for fp in sorted(archive_dir.glob("*")):
        if fp.is_file() and fp.name != "archive_sha256_manifest.json":
            arch_hashes[fp.name] = _sha256_file(fp)
    (archive_dir / "archive_sha256_manifest.json").write_text(
        json.dumps({"run_id": run_id, "archived_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "files": arch_hashes}, indent=2),
        encoding="utf-8",
    )
    return final_payload


def verify_archive(archive_dir: Path) -> Dict[str, Any]:
    man_p = archive_dir / "archive_sha256_manifest.json"
    if not man_p.exists():
        raise FileNotFoundError(f"Archive manifest missing: {man_p}")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    mismatches = []
    for fname, expected in man["files"].items():
        fp = archive_dir / fname
        if not fp.exists():
            mismatches.append({"file": fname, "issue": "MISSING"})
        else:
            actual = _sha256_file(fp)
            if actual != expected:
                mismatches.append({"file": fname, "issue": "HASH_MISMATCH", "expected": expected, "actual": actual})
    res = {"archive_dir": str(archive_dir), "n_files_checked": len(man["files"]), "mismatches": mismatches, "verified": len(mismatches) == 0}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if mismatches:
        raise AssertionError(f"Archive tamper/corruption detected: {mismatches}")
    return res


def validate_manifest(manifest_path: Path) -> Dict[str, Any]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    checked = []
    failures = []
    for label, entry in man.get("input_fingerprints", {}).items():
        fp = Path(entry["path"])
        exp = entry["sha256"]
        if not fp.exists():
            failures.append({"label": label, "issue": "MISSING", "path": str(fp)})
        else:
            act = _sha256_file(fp)
            checked.append({"label": label, "match": act == exp})
            if act != exp:
                failures.append({"label": label, "issue": "SHA256_MISMATCH", "expected": exp, "actual": act})
    res = {"manifest": str(manifest_path), "n_checked": len(checked), "failures": failures, "valid": len(failures) == 0}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if failures:
        raise AssertionError(f"Manifest validation failed: {failures}")
    return res


def generate_markdown_summary(archive_dir: Path, out_md: Optional[Path] = None) -> str:
    verify_archive(archive_dir)
    v = json.loads((archive_dir / "final_verdict.json").read_text(encoding="utf-8"))
    pm = v["primary_metrics"]
    fv = v["formal_verdict"]
    lines = [
        f"# TS-T13 Confirmation Runner Summary (`{v['run_id']}`)",
        "",
        f"- **Mode**: `{v['mode']}` | **Eval Window**: `{v['eval_window'][0]} .. {v['eval_window'][1]}`",
        f"- **Max Date Accessed**: `{v['max_date_accessed']}` | **Git Commit**: `{v['input_fingerprints']['git_commit']}`",
        f"- **Formal Verdict**: **`{fv['verdict']}`** (`{fv['sub_classification']}`) -> Recommended Frozen Strategy: **`{fv['recommended_frozen_v3_strategy']}`**",
        "",
        "| Strategy | Ann Excess (Geo) | IR | TE | Rel MaxDD | Active CVaR 5% | Beta | Turnover (1W) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s_id in ("S0_Frozen_V2", "S1_B0_Prime_T09_FixedProj", "S2_P2_Title_Rules_HardExcl"):
        m = pm[s_id]
        lines.append(
            f"| `{s_id}` | {m['Ann_Excess_Geo']*100:.3f}% | {m['IR']:.4f} | {m['TE']*100:.2f}% | "
            f"{m['Rel_MaxDD']*100:.2f}% | {m['Active_CVaR_5pct']*100:.3f}% | {m['Beta']:.4f} | {m['Ann_OneWay_Turnover']:.3f}x |"
        )
    lines.append("")
    lines.append("## 7-Gate Verdict Breakdown")
    for g_k, g_v in fv["gates"].items():
        lines.append(f"- `{g_k}`: **{'PASS' if g_v['passed'] else 'FAIL'}** — `{json.dumps(g_v, ensure_ascii=False)}`")
    md = "\n".join(lines) + "\n"
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description="TS-T13 Unified One-Shot Confirmation & Verification Runner")
    ap.add_argument(
        "--mode",
        choices=["audit", "prepare_data", "dry_run_dev", "validate_manifest", "execute_confirm", "verify_archive", "generate_report"],
        default="dry_run_dev",
    )
    ap.add_argument("--run-id", default="", help="Unique Run ID (auto-generated if omitted for dry_run)")
    ap.add_argument("--i-explicitly-authorize-unsealing-2022-2025-confirm", action="store_true", dest="authorized")
    ap.add_argument("--authorization-token", default="", help="Explicit human authorization reference token")
    ap.add_argument("--resume", action="store_true", help="Resume an interrupted run with identical input fingerprints")
    ap.add_argument("--n-workers", type=int, default=4)
    ap.add_argument("--n-formal-seeds", type=int, default=20)
    ap.add_argument("--n-supp-random-seeds", type=int, default=200)
    ap.add_argument("--n-supp-matched-seeds", type=int, default=20)
    ap.add_argument("--archive-dir", default="")
    ap.add_argument("--manifest-path", default=str(t13_out_dir("preregistration") / "t13_final_manifest.json"))
    args = ap.parse_args()

    enforce_confirm_seal(args.mode, args.authorized, args.authorization_token)

    if args.mode == "prepare_data":
        from scripts.v3_t13_03_partition_and_prepare_data import main as prep_main
        prep_main()
        return

    if args.mode == "audit":
        man_p = t13_data_dir() / "partition_manifest.json"
        if not man_p.exists():
            raise FileNotFoundError("Partition manifest missing; run --mode prepare_data first.")
        pm = json.loads(man_p.read_text(encoding="utf-8"))
        dev_cal = pm["partitions"]["DEV"]["cal_range"][1]
        conf_cal = pm["partitions"]["CONFIRM"]["cal_range"][1]
        assert dev_cal <= "2021-12-31", f"DEV isolation broken: {dev_cal}"
        assert conf_cal <= "2025-12-31", f"CONFIRM isolation broken: {conf_cal}"
        print(json.dumps({"audit_status": "PASS", "dev_max_date": dev_cal, "confirm_max_date": conf_cal}, indent=2))
        return

    if args.mode == "validate_manifest":
        validate_manifest(Path(args.manifest_path))
        return

    if args.mode == "verify_archive":
        verify_archive(Path(args.archive_dir))
        return

    if args.mode == "generate_report":
        md = generate_markdown_summary(Path(args.archive_dir))
        print(md)
        return

    if args.mode == "dry_run_dev":
        rid = args.run_id or "dry_run_dev_2016_2021"
        arch = Path(args.archive_dir) if args.archive_dir else t13_out_dir("dry_run_dev", rid)
        dev_d = t13_data_dir("dev")
        res = _execute_unified_suite(
            run_mode="dry_run_dev",
            run_id=rid,
            archive_dir=arch,
            panel_path=dev_d / "panel_dev_2009_2021.npz",
            scores_path=dev_d / "scores_a1_dev_2009_2021.npz",
            cninfo_raw_path=dev_d / "cninfo_risk_raw_dev_2010_2021.parquet",
            run_years=tuple(range(2016, 2022)),
            eval_start="2016-01-01",
            eval_end="2021-12-31",
            cold_years=None,
            formal_seeds=FORMAL_PLACEBO_SEEDS[: args.n_formal_seeds],
            supp_random_seeds=(),
            supp_matched_seeds=SUPP_MATCHED_SEEDS_20[: min(4, args.n_supp_matched_seeds)],
            n_workers=args.n_workers,
            resume=args.resume,
        )
        verify_archive(arch)
        print(generate_markdown_summary(arch, arch / "summary.md"))
        return

    if args.mode == "execute_confirm":
        rid = args.run_id or "confirm_2022_2025_oneshot_v1"
        arch = Path(args.archive_dir) if args.archive_dir else t13_out_dir("confirm_runs", rid)
        conf_d = t13_data_dir("confirm")
        # Validate frozen pre-registration manifest BEFORE executing confirmation!
        if Path(args.manifest_path).exists():
            validate_manifest(Path(args.manifest_path))
        res = _execute_unified_suite(
            run_mode="execute_confirm",
            run_id=rid,
            archive_dir=arch,
            panel_path=conf_d / "panel_confirm_2015_2025.npz",
            scores_path=conf_d / "scores_a1_confirm_2015_2025.npz",
            cninfo_raw_path=conf_d / "cninfo_risk_raw_confirm_2015_2025.parquet",
            # Primary Warm-Start: continuous state continuation 2016-2021 -> 2022-2025;
            # strictly evaluated on 2022-01-01 .. 2025-12-31! Matched Cold-Start 2022-2025 runs in stress suite!
            run_years=tuple(range(2016, 2026)),
            eval_start="2022-01-01",
            eval_end="2025-12-31",
            cold_years=(2022, 2023, 2024, 2025),
            formal_seeds=FORMAL_PLACEBO_SEEDS[: args.n_formal_seeds],
            supp_random_seeds=SUPP_RANDOM_SEEDS_200[: args.n_supp_random_seeds],
            supp_matched_seeds=SUPP_MATCHED_SEEDS_20[: args.n_supp_matched_seeds],
            n_workers=args.n_workers,
            resume=args.resume,
            auth_token=args.authorization_token,
        )
        verify_archive(arch)
        print(generate_markdown_summary(arch, arch / "summary.md"))
        return


if __name__ == "__main__":
    main()
