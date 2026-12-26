"""Portfolio Risk Integration (P0-P8), Event-Triggered Daily Risk Overlay & Attribution Engine (TS-T09-H).

Provides:
  1. `make_b0_prime_risk_weight_fn`: Frozen `B0_Prime` paired with explicit post-projection risk policy hooks
     (`HARD_EXCLUDE`, `FORCED_EXIT_WHEN_TRADABLE`, `NO_NEW_BUY`, `NO_WEIGHT_INCREASE`, `GRADUAL_EXIT`,
     `TIERED_DOWNWEIGHT`, `CONTINUOUS_PROB_PENALTY`) with optional time-decay and mitigation recovery!
  2. `run_v2_backtest_with_daily_risk_overlay`: Strict open-to-open backtest engine extending `run_v2_backtest`
     with an event-triggered DAILY risk overlay between scheduled biweekly rebalances:
       * Alpha weights remain 100% FROZEN on inter-rebalance days;
       * On any day `d` where a currently held stock has a newly tradable risk trigger (`first_tradable_at == cal[d]`)
         OR was previously queued for forced exit while locked (`can_sell_open == False` -> now `True`),
         executes ONLY the risk exit at `open[d]` under exact A-share T+1, limit-down/suspension locks,
         stamp duty, commission, and strict capital conservation (`abs(post_nav - expected_nav) < 1e-8`)!
  3. `decompose_portfolio_attribution`: Decomposes `Strategy - B0_Prime` into avoided risk-stock losses,
     reallocation impact, Beta/market timing, transaction cost delta, industry/size/liquidity shifts,
     and top-stock / top-year contribution concentration!
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tscs_alpha.v2.backtest import (
    V2BacktestResult,
    WeightFn,
    _buy_fee_rate,
    _max_drawdown,
    _sell_fee_rate,
    get_oos_rebalance_indices_v2,
)
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import V2PanelData
from tscs_alpha.v2.portfolio import compute_base_weights
from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn


def make_b0_prime_risk_weight_fn(
    scores: np.ndarray,
    cfg: V2ResearchConfig,
    custom_hook: Optional[Any] = None,
    risk_policy_hook: Optional[Any] = None,
    risk_audit_sink: Optional[List[Dict[str, Any]]] = None,
) -> WeightFn:
    """Frozen B0_Prime (`B0_Prime_C_DeepEff_HardBeta`) with optional explicit TS-T09 risk policy hook."""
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
        risk_policy_hook=risk_policy_hook,
        risk_audit_sink=risk_audit_sink,
    )


def build_event_risk_policy_hook(
    events_by_sid: Dict[int, List[Dict[str, Any]]],
    mode: str = "HARD_EXCLUDE",
    score_key: str = "risk_score",
    high_thresh: float = 0.50,
    med_thresh: float = 0.30,
    lookback_td: int = 20,
    decay_halflife_td: float = 0.0,
    enable_mitigation_recovery: bool = False,
    penalty_lambda: float = 3.0,
) -> Callable[..., Dict[int, Dict[str, Any]]]:
    """Build strictly causal `risk_policy_hook` for biweekly `B0_Prime` rebalance."""

    def _policy(k, signal_date, panel_obj, slots, stock_ids, z, wb, prev_w, state) -> Dict[int, Dict[str, Any]]:
        d_sig = int(panel_obj.signal_cal_idx[k])
        lo_td = d_sig - int(lookback_td)
        out: Dict[int, Dict[str, Any]] = {}

        for sid_raw in stock_ids:
            sid = int(sid_raw)
            recs = events_by_sid.get(sid)
            if not recs:
                continue
            recent = [r for r in recs if lo_td < int(r["t_avail"]) <= d_sig]
            if not recent:
                continue
            recent.sort(key=lambda r: int(r["t_avail"]))

            # Optional recovery rule: if the MOST RECENT notice is explicit mitigation or favorable resolution,
            # allow risk restriction to clear!
            if enable_mitigation_recovery:
                latest_dir = str(recent[-1].get("risk_direction", ""))
                latest_stage = str(recent[-1].get("lifecycle_stage", ""))
                if latest_stage == "MITIGATION" or latest_dir == "resolution_favorable":
                    continue

            # Effective decayed score across recent window
            eff_scores = []
            for r in recent:
                sc = float(r.get(score_key, 0.0))
                if not np.isfinite(sc):
                    continue
                if decay_halflife_td > 0.0:
                    age = max(0, d_sig - int(r["t_avail"]))
                    sc = sc * math.exp(-math.log(2.0) * age / float(decay_halflife_td))
                eff_scores.append(sc)
            if not eff_scores:
                continue
            max_sc = max(eff_scores)

            if mode in ("HARD_EXCLUDE", "FORCED_EXIT_WHEN_TRADABLE", "NO_NEW_BUY", "NO_WEIGHT_INCREASE", "GRADUAL_EXIT"):
                if max_sc >= high_thresh:
                    out[sid] = {"action": mode, "gradual_factor": 0.50}
            elif mode == "TIERED_DOWNWEIGHT":
                if max_sc >= high_thresh:
                    out[sid] = {"action": "HARD_EXCLUDE"}
                elif max_sc >= med_thresh:
                    is_held = prev_w.get(sid, 0.0) > 1e-8
                    out[sid] = {"action": "SOFT_PENALTY", "mult_scale": 0.50} if is_held else {"action": "NO_NEW_BUY"}
            elif mode == "CONTINUOUS_PROB_PENALTY":
                if max_sc > med_thresh:
                    scale = float(np.clip(math.exp(-float(penalty_lambda) * (max_sc - med_thresh)), 0.0, 1.0))
                    out[sid] = {"action": "SOFT_PENALTY", "mult_scale": scale}
            else:
                raise ValueError(f"Unsupported risk policy mode: {mode}")

        return out

    return _policy


def run_v2_backtest_with_daily_risk_overlay(
    name: str,
    panel: V2PanelData,
    weight_fn: WeightFn,
    cfg: V2ResearchConfig,
    daily_risk_triggers: Dict[int, List[int]],  # cal_idx -> list of sid triggered strictly BEFORE open[cal_idx]!
    reinvest_mode: str = "cash_until_rebal",   # "cash_until_rebal" or "pro_rata_held"
    flat_single_side_fee: Optional[float] = None,
) -> Tuple[V2BacktestResult, Dict[str, Any]]:
    """Run frozen biweekly strategy + strictly PIT event-triggered DAILY risk exit overlay (TS-T09-H2/H3).

    Daily overlay rules:
      * ONLY triggers for stocks ALREADY held in `pos_val` when a newly tradable risk event arrives at `d`
        (strictly disclosed before `open[d]`, i.e., `first_tradable_at == cal[d]`)!
      * If stock is locked (`can_sell_open[d, sid] == False`, suspended or limit-down at open), it is added
        to `pending_forced_exits` and automatically liquidated on the VERY FIRST subsequent trading day
        when `can_sell_open[d', sid] == True`!
      * All non-risk Alpha weights stay 100% frozen until the next scheduled biweekly rebalance.
      * Strictly verifies capital conservation (`abs(post_open_nav - expected_nav) <= 1e-8`) every day!
    """
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)
    rebal_map: Dict[int, int] = {int(panel.exec_cal_idx[k]): int(k) for k in rebal_indices}

    start_day = int(panel.exec_cal_idx[rebal_indices[0]])
    last_year = str(max(cfg.test_years))
    cal_str = np.asarray(panel.cal_dates, dtype="<U10")
    end_candidates = np.where(np.char.startswith(cal_str, f"{last_year}-"))[0]
    end_day = int(end_candidates[-1])

    days = np.arange(start_day, end_day + 1, dtype=np.int64)
    n_days = len(days)
    daily_nav = np.ones(n_days, dtype=np.float64)
    daily_cash_ratio = np.zeros(n_days, dtype=np.float64)

    bench_base_idx = max(0, start_day - 1)
    bench_series = panel.bench_h00905[days] / panel.bench_h00905[bench_base_idx]

    pos_val: Dict[int, float] = {}
    cash = 1.0
    fn_state: Dict[str, Any] = {}
    pending_forced_exits: set = set()

    rebal_dates: List[str] = []
    rebal_turnovers: List[float] = []
    rebal_weights: List[Dict[int, float]] = []
    holding_counts: List[int] = []

    overlay_stats = {
        "n_overlay_trigger_held": 0,
        "n_overlay_executed_day0": 0,
        "n_overlay_locked_day0": 0,
        "n_overlay_unlocked_later_exit": 0,
        "overlay_oneway_turnover_total": 0.0,
        "overlay_fees_total": 0.0,
        "overlay_exit_events": [],
    }

    hfq_open = panel.hfq_open
    hfq_close = panel.hfq_close
    can_buy = panel.can_buy_open
    can_sell = panel.can_sell_open

    for i_day, d in enumerate(days):
        date_str = str(panel.cal_dates[d])
        new_trigs = daily_risk_triggers.get(int(d), [])
        for sid in new_trigs:
            if sid in pos_val and pos_val[sid] > 1e-12:
                pending_forced_exits.add(int(sid))
                overlay_stats["n_overlay_trigger_held"] += 1

        if d in rebal_map:
            k_sched = rebal_map[d]
            sig_date_str = str(panel.signal_dates[k_sched])

            # 1. Mark close[d-1] -> open[d]
            if i_day > 0 and pos_val:
                for s_idx in list(pos_val.keys()):
                    prev_c = float(hfq_close[d - 1, s_idx])
                    cur_o = float(hfq_open[d, s_idx])
                    if np.isfinite(prev_c) and prev_c > 0 and np.isfinite(cur_o) and cur_o > 0:
                        pos_val[s_idx] *= (cur_o / prev_c)

            nav_open = cash + sum(pos_val.values())
            prev_w = {s: v / max(nav_open, 1e-12) for s, v in pos_val.items() if v > 1e-12}

            raw_target_w = weight_fn(k_sched, sig_date_str, panel, prev_w, fn_state)
            # Clear pending exits for stocks already set to 0 by biweekly target
            for s_pend in list(pending_forced_exits):
                raw_target_w.pop(s_pend, None)

            raw_sum = sum(max(0.0, float(v)) for v in raw_target_w.values())
            if raw_sum > 1.0 + 1e-9:
                norm_target_w = {int(s): max(0.0, float(v)) / raw_sum for s, v in raw_target_w.items() if v > 1e-12}
                desired_equity_frac = 1.0
            else:
                norm_target_w = {int(s): max(0.0, float(v)) for s, v in raw_target_w.items() if v > 1e-12}
                desired_equity_frac = raw_sum

            locked = {s_idx: val for s_idx, val in pos_val.items() if not bool(can_sell[d, s_idx])}
            locked_total = sum(locked.values())
            nonlocked_w = {s: w for s, w in norm_target_w.items() if s not in locked}
            nonlocked_w_sum = sum(nonlocked_w.values())
            desired_tot_equity = nav_open * desired_equity_frac
            allocatable = max(desired_tot_equity - locked_total, 0.0)
            target_nonlocked_budget = min(max(nav_open - locked_total, 0.0), allocatable)

            target_val: Dict[int, float] = dict(locked)
            if nonlocked_w_sum > 1e-12 and target_nonlocked_budget > 0:
                for s_idx, w in nonlocked_w.items():
                    tv = target_nonlocked_budget * (w / nonlocked_w_sum)
                    if tv > 1e-12:
                        target_val[s_idx] = tv

            buy_fee_r = _buy_fee_rate(cfg, flat_single_side_fee)
            sell_fee_r = _sell_fee_rate(date_str, cfg, flat_single_side_fee)

            total_sell = 0.0
            desired_buy: Dict[int, float] = {}
            new_pos: Dict[int, float] = {}
            for s_idx in set(pos_val.keys()) | set(target_val.keys()):
                cv = pos_val.get(s_idx, 0.0)
                tv = target_val.get(s_idx, 0.0)
                if s_idx in locked:
                    if cv > 1e-12:
                        new_pos[s_idx] = cv
                    continue
                if tv < cv:
                    total_sell += (cv - tv)
                    if tv > 1e-12:
                        new_pos[s_idx] = tv
                    elif s_idx in pending_forced_exits:
                        pending_forced_exits.discard(s_idx)
                elif tv > cv:
                    if bool(can_buy[d, s_idx]):
                        desired_buy[s_idx] = tv - cv
                    if cv > 1e-12:
                        new_pos[s_idx] = cv
                elif cv > 1e-12:
                    new_pos[s_idx] = cv

            sell_fee_paid = total_sell * sell_fee_r
            avail_cash = cash + total_sell - sell_fee_paid
            tot_des_buy = sum(desired_buy.values())
            if tot_des_buy > 0 and avail_cash > 0:
                max_buy = avail_cash / (1.0 + buy_fee_r)
                scale = min(1.0, max_buy / tot_des_buy)
                total_buy = 0.0
                for s_idx, b_amt in desired_buy.items():
                    eb = b_amt * scale
                    new_pos[s_idx] = new_pos.get(s_idx, 0.0) + eb
                    total_buy += eb
                buy_fee_paid = total_buy * buy_fee_r
                cash = max(0.0, avail_cash - total_buy - buy_fee_paid)
            else:
                total_buy = 0.0
                buy_fee_paid = 0.0
                cash = avail_cash

            post_open_nav = cash + sum(new_pos.values())
            if abs(post_open_nav - (nav_open - sell_fee_paid - buy_fee_paid)) > 1e-8:
                raise AssertionError(f"Daily overlay rebalance conservation error on {date_str}")

            pos_val = new_pos
            rebal_dates.append(date_str)
            rebal_turnovers.append(0.5 * (total_buy + total_sell) / max(nav_open, 1e-12))
            rebal_weights.append({s: v / max(post_open_nav, 1e-12) for s, v in pos_val.items() if v > 1e-12})
            holding_counts.append(len(pos_val))

            for s_idx in list(pos_val.keys()):
                cur_o, cur_c = float(hfq_open[d, s_idx]), float(hfq_close[d, s_idx])
                if np.isfinite(cur_o) and cur_o > 0 and np.isfinite(cur_c) and cur_c > 0:
                    pos_val[s_idx] *= (cur_c / cur_o)
            nav_close = cash + sum(pos_val.values())
            daily_nav[i_day] = nav_close
            daily_cash_ratio[i_day] = cash / max(nav_close, 1e-12)

        else:
            # Inter-rebalance day: check if any held stock is in `pending_forced_exits`!
            active_exits = [s for s in list(pending_forced_exits) if s in pos_val and pos_val[s] > 1e-12]
            if active_exits:
                # Mark close[d-1] -> open[d] for ALL positions before open trade
                for s_idx in list(pos_val.keys()):
                    prev_c, cur_o = float(hfq_close[d - 1, s_idx]), float(hfq_open[d, s_idx])
                    if np.isfinite(prev_c) and prev_c > 0 and np.isfinite(cur_o) and cur_o > 0:
                        pos_val[s_idx] *= (cur_o / prev_c)
                nav_open = cash + sum(pos_val.values())
                sell_fee_r = _sell_fee_rate(date_str, cfg, flat_single_side_fee)
                buy_fee_r = _buy_fee_rate(cfg, flat_single_side_fee)

                day_sell = 0.0
                for s_ex in active_exits:
                    if bool(can_sell[d, s_ex]):
                        amt_s = pos_val.pop(s_ex)
                        day_sell += amt_s
                        pending_forced_exits.discard(s_ex)
                        if s_ex in new_trigs:
                            overlay_stats["n_overlay_executed_day0"] += 1
                        else:
                            overlay_stats["n_overlay_unlocked_later_exit"] += 1
                        overlay_stats["overlay_exit_events"].append({
                            "date": date_str, "sid": int(s_ex), "weight_exited": round(amt_s / max(nav_open, 1e-12), 5),
                            "immediate_day0": bool(s_ex in new_trigs),
                        })
                    else:
                        if s_ex in new_trigs:
                            overlay_stats["n_overlay_locked_day0"] += 1

                sell_fee_p = day_sell * sell_fee_r
                cash += day_sell - sell_fee_p
                day_buy = 0.0
                buy_fee_p = 0.0
                if day_sell > 0 and reinvest_mode == "pro_rata_held":
                    # Reinvest net proceeds pro-rata into currently held, tradable non-risk stocks
                    reinv_cands = {s: v for s, v in pos_val.items() if (s not in pending_forced_exits) and bool(can_buy[d, s])}
                    rc_sum = sum(reinv_cands.values())
                    if rc_sum > 1e-12:
                        net_proceeds = day_sell - sell_fee_p
                        budget = min(cash, net_proceeds) / (1.0 + buy_fee_r)
                        for s_c, v_c in reinv_cands.items():
                            add_b = budget * (v_c / rc_sum)
                            pos_val[s_c] += add_b
                            day_buy += add_b
                        buy_fee_p = day_buy * buy_fee_r
                        cash = max(0.0, cash - day_buy - buy_fee_p)

                post_open_nav = cash + sum(pos_val.values())
                if abs(post_open_nav - (nav_open - sell_fee_p - buy_fee_p)) > 1e-8:
                    raise AssertionError(f"Daily overlay inter-rebal conservation error on {date_str}")

                if day_sell > 0 or day_buy > 0:
                    ow_to = 0.5 * (day_sell + day_buy) / max(nav_open, 1e-12)
                    overlay_stats["overlay_oneway_turnover_total"] += ow_to
                    overlay_stats["overlay_fees_total"] += (sell_fee_p + buy_fee_p) / max(nav_open, 1e-12)
                    # Record overlay turnover directly in rebal_turnovers so annual turnover includes it!
                    rebal_dates.append(date_str)
                    rebal_turnovers.append(ow_to)

                # Mark open[d] -> close[d]
                for s_idx in list(pos_val.keys()):
                    cur_o, cur_c = float(hfq_open[d, s_idx]), float(hfq_close[d, s_idx])
                    if np.isfinite(cur_o) and cur_o > 0 and np.isfinite(cur_c) and cur_c > 0:
                        pos_val[s_idx] *= (cur_c / cur_o)
            else:
                for s_idx in list(pos_val.keys()):
                    prev_c, cur_c = float(hfq_close[d - 1, s_idx]), float(hfq_close[d, s_idx])
                    if np.isfinite(prev_c) and prev_c > 0 and np.isfinite(cur_c) and cur_c > 0:
                        pos_val[s_idx] *= (cur_c / prev_c)

            nav_close = cash + sum(pos_val.values())
            daily_nav[i_day] = nav_close
            daily_cash_ratio[i_day] = cash / max(nav_close, 1e-12)

    dates_out = panel.cal_dates[days]
    excess_nav = daily_nav / bench_series
    nav_ext = np.concatenate([[1.0], daily_nav])
    bench_ext = np.concatenate([[1.0], bench_series])
    r_strat = nav_ext[1:] / nav_ext[:-1] - 1.0
    r_bench = bench_ext[1:] / bench_ext[:-1] - 1.0
    r_excess = r_strat - r_bench

    n_years = n_days / 242.0
    ann_geo_ret = float(daily_nav[-1] ** (1.0 / n_years) - 1.0)
    bench_ann_geo_ret = float(bench_series[-1] ** (1.0 / n_years) - 1.0)
    ann_geo_excess = float(excess_nav[-1] ** (1.0 / n_years) - 1.0)
    ann_arith_excess = float(np.mean(r_excess) * 242.0)
    ann_vol = float(np.std(r_strat, ddof=1) * np.sqrt(242.0))
    te = float(np.std(r_excess, ddof=1) * np.sqrt(242.0))
    ir = float(ann_arith_excess / (te + 1e-12))
    ex_post_beta = float(np.cov(r_strat, r_bench, ddof=1)[0, 1] / (float(np.var(r_bench, ddof=1)) + 1e-12))
    ann_turnover = float(sum(rebal_turnovers) / n_years)

    years = np.array([int(str(d)[:4]) for d in dates_out])
    yrows = []
    for y in sorted(set(years.tolist())):
        idx = np.where(years == y)[0]
        i0, i1 = idx[0], idx[-1]
        s_prev = 1.0 if i0 == 0 else daily_nav[i0 - 1]
        b_prev = 1.0 if i0 == 0 else bench_series[i0 - 1]
        y_ret = float(daily_nav[i1] / s_prev - 1.0)
        b_ret = float(bench_series[i1] / b_prev - 1.0)
        ex_curve = (daily_nav[idx] / s_prev) / (bench_series[idx] / b_prev)
        y_r_ex = r_excess[idx]
        yrows.append({
            "Year": y, "Strategy_Ret": y_ret, "CSI500_TR_Ret": b_ret, "Excess_Ret": float(ex_curve[-1] - 1.0),
            "Simple_Diff": y_ret - b_ret,
            "IR": float((y_r_ex.mean() * 242.0) / (y_r_ex.std(ddof=1) * np.sqrt(242.0) + 1e-12)),
            "Rel_MaxDD": _max_drawdown(ex_curve),
            "ExPost_Beta": float(np.cov(r_strat[idx], r_bench[idx], ddof=1)[0, 1] / (np.var(r_bench[idx], ddof=1) + 1e-12)) if len(idx) > 2 else float("nan"),
        })

    bt_res = V2BacktestResult(
        name=name,
        dates=dates_out,
        nav=daily_nav,
        bench_nav=bench_series,
        excess_nav=excess_nav,
        rebal_dates=rebal_dates,
        rebal_turnovers=rebal_turnovers,
        rebal_weights=rebal_weights,
        metrics={
            "Ann_Return": ann_geo_ret, "Bench_Ann_Return": bench_ann_geo_ret, "Ann_Excess": ann_geo_excess,
            "Ann_Arith_Excess": ann_arith_excess, "Simple_Ret_Diff": ann_geo_ret - bench_ann_geo_ret,
            "Ann_Vol": ann_vol, "Sharpe": ann_geo_ret / (ann_vol + 1e-12), "Tracking_Error": te,
            "IR": ir, "ExPost_Beta": ex_post_beta, "MaxDD": _max_drawdown(daily_nav),
            "Rel_MaxDD": _max_drawdown(excess_nav), "Ann_OneWay_Turnover": ann_turnover,
            "Final_NAV": float(daily_nav[-1]), "Final_Excess_NAV": float(excess_nav[-1]),
        },
        yearly_table=pd.DataFrame(yrows),
        diagnostics={
            "Avg_Holdings": float(np.mean(holding_counts)) if holding_counts else 0.0,
            "Avg_Cash_Ratio": float(np.mean(daily_cash_ratio)),
        },
    )
    overlay_stats["overlay_ann_oneway_turnover"] = round(overlay_stats["overlay_oneway_turnover_total"] / max(n_years, 1e-6), 4)
    overlay_stats["n_exit_events_logged"] = len(overlay_stats["overlay_exit_events"])
    return bt_res, overlay_stats


def decompose_portfolio_attribution(
    panel: V2PanelData,
    cfg: V2ResearchConfig,
    bt_strat: V2BacktestResult,
    bt_base: V2BacktestResult,
    triggered_by_k: Dict[int, set],
    max_end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Decompose `bt_strat - bt_base` into avoided risk-stock losses, reallocation, Beta, style & concentration.

    TS-T10 Remediation #5: Strictly caps attribution holding-period end index `e1` at `max_end_date`
    (defaulting to `str(bt_strat.dates[-1])`, e.g., `2021-12-31` for DEV WF) so DEV attribution NEVER
    reads sealed `2022–2025 TEXT_CONFIRM` prices!
    """
    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)
    n_years = max(len(bt_strat.dates) / 242.0, 1e-6)
    cal_str = np.asarray(panel.cal_dates).astype(str)
    cap_date = str(max_end_date) if max_end_date is not None else str(bt_strat.dates[-1])
    cap_candidates = np.where(cal_str <= cap_date)[0]
    max_cal_idx = int(cap_candidates[-1]) if len(cap_candidates) else (len(cal_str) - 1)

    avoided_risk_gross = 0.0
    reallocation_gross = 0.0
    stock_contrib: Dict[int, float] = {}
    year_contrib: Dict[int, float] = {}
    size_shifts: List[float] = []
    turn_shifts: List[float] = []
    ind_dev_strat: List[float] = []
    ind_dev_base: List[float] = []

    for idx_r, k in enumerate(rebal_indices):
        if idx_r >= len(bt_strat.rebal_weights) or idx_r >= len(bt_base.rebal_weights):
            break
        k = int(k)
        e0 = int(panel.exec_cal_idx[k])
        if e0 > max_cal_idx:
            continue
        raw_e1 = int(panel.exec_cal_idx[k + cfg.horizon_steps]) if (k + cfg.horizon_steps < len(panel.exec_cal_idx)) else -1
        if raw_e1 < 0 or raw_e1 > max_cal_idx:
            e1 = max_cal_idx
            use_close_end = True
        else:
            e1 = raw_e1
            use_close_end = False
        if e1 <= e0 and not use_close_end:
            continue
        yr = int(str(panel.cal_dates[e0])[:4])
        ws = bt_strat.rebal_weights[idx_r]
        wb_d = bt_base.rebal_weights[idx_r]
        trig_set = triggered_by_k.get(k, set())

        b0, b1 = float(panel.bench_h00905[e0]), float(panel.bench_h00905[e1])
        r_b = (b1 / b0 - 1.0) if (np.isfinite(b0) and b0 > 0 and np.isfinite(b1)) else 0.0

        for s in set(ws.keys()) | set(wb_d.keys()):
            dw = float(ws.get(s, 0.0)) - float(wb_d.get(s, 0.0))
            if abs(dw) < 1e-10:
                continue
            p0 = float(panel.hfq_open[e0, s])
            p1 = float(panel.hfq_close[e1, s]) if use_close_end else float(panel.hfq_open[e1, s])
            r_s = (p1 / p0 - 1.0) if (np.isfinite(p0) and p0 > 0 and np.isfinite(p1) and p1 > 0) else r_b
            c = dw * (r_s - r_b)
            if s in trig_set:
                avoided_risk_gross += c
            else:
                reallocation_gross += c
            stock_contrib[s] = stock_contrib.get(s, 0.0) + c
            year_contrib[yr] = year_contrib.get(yr, 0.0) + c

        # Style & industry shift diagnostics
        vm = panel.valid_mask[k]
        slots = np.where(vm)[0]
        sids = panel.member_idx[k, slots]
        w_s_vec = np.array([ws.get(int(s), 0.0) for s in sids])
        w_b_vec = np.array([wb_d.get(int(s), 0.0) for s in sids])
        sz = panel.X_stat[k, slots, 4].astype(np.float64)
        tn = panel.X_tab[k, slots, 12].astype(np.float64)
        sz = np.where(np.isfinite(sz), sz, 0.0)
        tn = np.where(np.isfinite(tn), tn, 0.0)
        size_shifts.append(float((w_s_vec - w_b_vec) @ sz))
        turn_shifts.append(float((w_s_vec - w_b_vec) @ tn))

        w_bench = compute_base_weights(panel, k, vm, method="raw_float_mv_cap2", float_mv_cap=0.02)[slots]
        ind_a = panel.industry_id[k, slots].astype(int)
        ind_dev_strat.append(max((abs(float(w_s_vec[ind_a == g].sum() - w_bench[ind_a == g].sum())) for g in np.unique(ind_a) if g >= 0), default=0.0))
        ind_dev_base.append(max((abs(float(w_b_vec[ind_a == g].sum() - w_bench[ind_a == g].sum())) for g in np.unique(ind_a) if g >= 0), default=0.0))

    # Beta timing contribution over daily series
    rs_s = pd.Series(bt_strat.nav).pct_change().dropna().to_numpy()
    rs_b = pd.Series(bt_base.nav).pct_change().dropna().to_numpy()
    rb = pd.Series(bt_base.bench_nav).pct_change().dropna().to_numpy()
    beta_diff = float(bt_strat.metrics["ExPost_Beta"] - bt_base.metrics["ExPost_Beta"])
    beta_timing_ann = float(beta_diff * float(np.mean(rb)) * 242.0)

    # Stock concentration of positive contribution
    sorted_abs = sorted(stock_contrib.values(), key=lambda x: abs(x), reverse=True)
    tot_abs = sum(abs(x) for x in sorted_abs)
    top5_share = sum(abs(x) for x in sorted_abs[:5]) / max(tot_abs, 1e-12)
    top1_share = (abs(sorted_abs[0]) / max(tot_abs, 1e-12)) if sorted_abs else 0.0

    # Estimated annual transaction cost delta (~15bp one-way -> 30bp round-trip)
    to_diff = float(bt_strat.metrics["Ann_OneWay_Turnover"] - bt_base.metrics["Ann_OneWay_Turnover"])
    est_cost_diff_ann = -to_diff * 0.0030

    return {
        "avoided_risk_stocks_gross_ann_bps": round((avoided_risk_gross / n_years) * 1e4, 2),
        "reallocation_nonrisk_gross_ann_bps": round((reallocation_gross / n_years) * 1e4, 2),
        "est_cost_delta_ann_bps": round(est_cost_diff_ann * 1e4, 2),
        "beta_diff": round(beta_diff, 5),
        "beta_timing_contrib_ann_bps": round(beta_timing_ann * 1e4, 2),
        "mean_size_z_shift": round(float(np.mean(size_shifts)), 5) if size_shifts else 0.0,
        "mean_turnover_z_shift": round(float(np.mean(turn_shifts)), 5) if turn_shifts else 0.0,
        "avg_max_ind_dev_strat": round(float(np.mean(ind_dev_strat)), 5) if ind_dev_strat else 0.0,
        "avg_max_ind_dev_base": round(float(np.mean(ind_dev_base)), 5) if ind_dev_base else 0.0,
        "n_stocks_touched_diff": len(stock_contrib),
        "top1_stock_abs_contrib_share_pct": round(100.0 * top1_share, 2),
        "top5_stock_abs_contrib_share_pct": round(100.0 * top5_share, 2),
        "yearly_gross_diff_bps": {str(k): round(v * 1e4, 2) for k, v in sorted(year_contrib.items())},
    }
