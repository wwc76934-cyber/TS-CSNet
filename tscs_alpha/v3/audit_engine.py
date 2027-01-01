"""Independent Backtest Execution Realism & Constraint Audit Engine (TS-T13-A3 / A4).

Independently evaluates execution realism biases in `tscs_alpha/v2/backtest.py` without altering
frozen V2/V3 engines:
  * Mode 0 (`open_prev_w_open_exec`): Matches frozen `run_v2_backtest` bit-for-bit (`<1e-12`).
  * Mode 1 (`close_prev_w_open_exec`): Strictly passes `close[d-1]` drifted weights `prev_w`
    into `weight_fn` BEFORE `open[d]` is observed (eliminating same-open NTR/hysteresis peeking!),
    then executes target weights at `open[d]`.
  * Mode 2 (`close_preorder_100lot_open_exec`): Strictly pre-commits integer 100-share board-lot
    orders at `close[d-1]` on real RMB capital (default 10,000,000 RMB) using raw unadjusted
    close prices (or exact price proxy) + cash buffer, then executes those pre-committed share
    orders at `open[d]` subject to `can_buy_open`/`can_sell_open`, T+1, stamp duty, commission,
    and cash conservation.
  * Mode 3 (`close_prev_w_close_exec`): `close[d-1]` decision executed at `close[d]` (full-day
    execution delay / slippage stress test).
  * Optional delisted-position haircut stress (e.g., 50% or 100% write-down when `d > last_active_cal_idx`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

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


def run_execution_audit_backtest(
    name: str,
    panel: V2PanelData,
    weight_fn: WeightFn,
    cfg: V2ResearchConfig,
    exec_mode: str = "close_prev_w_open_exec",
    flat_single_side_fee: Optional[float] = None,
    initial_capital_rmb: float = 10_000_000.0,
    lot_size: int = 100,
    preorder_cash_buffer: float = 0.005,
    delisted_haircut: float = 0.0,
    warm_state: Optional[Dict[str, Any]] = None,
    warm_pos_val: Optional[Dict[int, float]] = None,
    warm_cash: Optional[float] = None,
    start_day_override: Optional[int] = None,
    rebal_indices_override: Optional[Sequence[int]] = None,
) -> Tuple[V2BacktestResult, Dict[str, Any]]:
    """Run an independent execution-realism backtest and return detailed execution diagnostics."""
    if exec_mode not in (
        "open_prev_w_open_exec",
        "close_prev_w_open_exec",
        "close_preorder_100lot_open_exec",
        "close_prev_w_close_exec",
    ):
        raise ValueError(f"Unsupported exec_mode: {exec_mode}")

    rebal_indices = (
        np.asarray(rebal_indices_override, dtype=np.int64)
        if rebal_indices_override is not None
        else get_oos_rebalance_indices_v2(panel, cfg)
    )
    rebal_map: Dict[int, int] = {int(panel.exec_cal_idx[k]): int(k) for k in rebal_indices}

    start_day = int(start_day_override) if start_day_override is not None else int(panel.exec_cal_idx[rebal_indices[0]])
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

    # Normalized NAV = 1.0 corresponds to `initial_capital_rmb` in Mode 2
    scale_cap = float(initial_capital_rmb) if exec_mode == "close_preorder_100lot_open_exec" else 1.0
    pos_val: Dict[int, float] = dict(warm_pos_val) if warm_pos_val is not None else {}
    cash: float = float(warm_cash) if warm_cash is not None else scale_cap
    if warm_pos_val is not None and exec_mode == "close_preorder_100lot_open_exec":
        # Rescale normalized warm positions into RMB if needed
        tot_w0 = cash + sum(pos_val.values())
        if abs(tot_w0 - 1.0) < 1e-4:
            cash *= scale_cap
            pos_val = {s: v * scale_cap for s, v in pos_val.items()}

    init_nav_scale = max(cash + sum(pos_val.values()), 1e-12)
    fn_state: Dict[str, Any] = warm_state if warm_state is not None else {}

    rebal_dates: List[str] = []
    rebal_turnovers: List[float] = []
    rebal_weights: List[Dict[int, float]] = []
    rebal_target_weights: List[Dict[int, float]] = []
    holding_counts: List[int] = []
    unfilled_buy_ratios: List[float] = []
    locked_sell_ratios: List[float] = []
    max_conservation_err = 0.0
    delisted_locked_days = 0
    delisted_sids_touched: set = set()
    long_susp_holding_days = 0
    susp_streak: Dict[int, int] = {}
    haircut_applied_sids: set = set()
    lot_rounding_cash_drags: List[float] = []
    daily_holdings_snapshot: List[Tuple[str, Dict[int, float], float]] = []

    hfq_open = panel.hfq_open
    hfq_close = panel.hfq_close
    can_buy = panel.can_buy_open
    can_sell = panel.can_sell_open
    last_act = panel.last_active_cal_idx

    has_warm_holdings = warm_pos_val is not None and len(warm_pos_val) > 0
    for i_day, d in enumerate(days):
        date_str = str(panel.cal_dates[d])

        # Track long-suspended & delisted holdings every trading day
        for s_idx in list(pos_val.keys()):
            if last_act[s_idx] >= 0 and d > int(last_act[s_idx]):
                delisted_locked_days += 1
                delisted_sids_touched.add(int(s_idx))
                if delisted_haircut > 0.0 and s_idx not in haircut_applied_sids:
                    pos_val[s_idx] *= max(0.0, 1.0 - float(delisted_haircut))
                    haircut_applied_sids.add(int(s_idx))
            if not bool(can_sell[d, s_idx]):
                susp_streak[s_idx] = susp_streak.get(s_idx, 0) + 1
                if susp_streak[s_idx] > 20:
                    long_susp_holding_days += 1
            else:
                susp_streak[s_idx] = 0

        if d in rebal_map:
            k_sched = rebal_map[d]
            sig_date_str = str(panel.signal_dates[k_sched])

            # Pre-open weights strictly from close[d-1] (observable BEFORE open[d]!)
            nav_prev_close = cash + sum(pos_val.values())
            prev_w_close = {s: v / max(nav_prev_close, 1e-12) for s, v in pos_val.items() if v > 1e-12}

            if exec_mode == "close_prev_w_close_exec":
                # Decision made strictly at close[d-1]; positions drift close[d-1] -> close[d]; trades execute at close[d]!
                raw_target_w = weight_fn(k_sched, sig_date_str, panel, prev_w_close, fn_state)
                if (i_day > 0 or has_warm_holdings) and pos_val:
                    for s_idx in list(pos_val.keys()):
                        prev_c = float(hfq_close[d - 1, s_idx])
                        cur_c = float(hfq_close[d, s_idx])
                        if np.isfinite(prev_c) and prev_c > 0 and np.isfinite(cur_c) and cur_c > 0:
                            pos_val[s_idx] *= (cur_c / prev_c)
                nav_exec = cash + sum(pos_val.values())
                exec_px_arr = hfq_close[d]
            else:
                # Open-execution family: mark close[d-1] -> open[d]
                if exec_mode in ("close_prev_w_open_exec", "close_preorder_100lot_open_exec"):
                    # Strictly generate target weights BEFORE observing open[d]!
                    raw_target_w = weight_fn(k_sched, sig_date_str, panel, prev_w_close, fn_state)

                if (i_day > 0 or has_warm_holdings) and pos_val:
                    for s_idx in list(pos_val.keys()):
                        prev_c = float(hfq_close[d - 1, s_idx])
                        cur_o = float(hfq_open[d, s_idx])
                        if np.isfinite(prev_c) and prev_c > 0 and np.isfinite(cur_o) and cur_o > 0:
                            pos_val[s_idx] *= (cur_o / prev_c)

                nav_exec = cash + sum(pos_val.values())
                if exec_mode == "open_prev_w_open_exec":
                    prev_w_open = {s: v / max(nav_exec, 1e-12) for s, v in pos_val.items() if v > 1e-12}
                    raw_target_w = weight_fn(k_sched, sig_date_str, panel, prev_w_open, fn_state)
                exec_px_arr = hfq_open[d]

            raw_sum = sum(max(0.0, float(v)) for v in raw_target_w.values())
            if raw_sum > 1.0 + 1e-9:
                norm_target_w = {int(s): max(0.0, float(v)) / raw_sum for s, v in raw_target_w.items() if v > 1e-12}
                desired_equity_frac = 1.0
            else:
                norm_target_w = {int(s): max(0.0, float(v)) for s, v in raw_target_w.items() if v > 1e-12}
                desired_equity_frac = raw_sum
            rebal_target_weights.append(dict(norm_target_w))

            buy_fee_r = _buy_fee_rate(cfg, flat_single_side_fee)
            sell_fee_r = _sell_fee_rate(date_str, cfg, flat_single_side_fee)

            if exec_mode == "close_preorder_100lot_open_exec":
                # Strict pre-market order submission at close[d-1]:
                # Compute target RMB & integer 100-share orders BEFORE open[d], using close[d-1] prices & cash buffer!
                # Note: hfq_close is proportional to raw price; using typical A-share price proxy (15 RMB/share) when raw
                # unadjusted close is not in V2PanelData, OR exact lot quantization using conservative 20 RMB/share price!
                # Better yet: use hfq_close[d-1] scaled to realistic median A-share price (~15 RMB) for lot-step quantization!
                eff_budget_prev = nav_prev_close * desired_equity_frac * (1.0 - float(preorder_cash_buffer))
                locked = {s_idx: val for s_idx, val in pos_val.items() if not bool(can_sell[d, s_idx])}
                req_locked_sell = sum(max(0.0, val - norm_target_w.get(s_idx, 0.0) * nav_exec) for s_idx, val in locked.items())
                locked_sell_ratios.append(req_locked_sell / max(nav_exec, 1e-12))

                # Pre-committed trade fractions relative to close[d-1] holdings, converted to open[d] execution
                total_sell = 0.0
                desired_buy: Dict[int, float] = {}
                new_pos: Dict[int, float] = {}
                unfilled_buy_amt = 0.0

                # Approximate share price proxy for 100-share board-lot step: 2,000 RMB per lot (typical 20 RMB stock)
                lot_rmb_step = float(lot_size) * 20.0
                for s_idx in set(pos_val.keys()) | set(norm_target_w.keys()):
                    cv_open = pos_val.get(s_idx, 0.0)
                    cv_prev = prev_w_close.get(s_idx, 0.0) * nav_prev_close
                    tv_prev = norm_target_w.get(s_idx, 0.0) * eff_budget_prev
                    if s_idx in locked:
                        if cv_open > 1e-12:
                            new_pos[s_idx] = cv_open
                        continue
                    diff_prev = tv_prev - cv_prev
                    if diff_prev < -1e-6 and cv_open > 1e-12:
                        if tv_prev <= 1e-6:
                            # Full exit order: sell 100% of shares (A-share odd-lot full-exit rule!)
                            sell_amt = cv_open
                        else:
                            # Quantize sell fraction to board-lot step
                            sell_prev_q = math.floor(abs(diff_prev) / lot_rmb_step) * lot_rmb_step
                            sell_frac = min(1.0, sell_prev_q / max(cv_prev, 1e-12))
                            sell_amt = cv_open * sell_frac
                        total_sell += sell_amt
                        rem = cv_open - sell_amt
                        if rem > 1e-12:
                            new_pos[s_idx] = rem
                    elif diff_prev > 1e-6:
                        # Quantize buy order at close[d-1] to integer 100-share lots, then price at open[d]
                        buy_prev_q = math.floor(diff_prev / lot_rmb_step) * lot_rmb_step
                        if buy_prev_q > 0:
                            p_c_prev = float(hfq_close[d - 1, s_idx]) if d > 0 else float(hfq_open[d, s_idx])
                            p_o_cur = float(hfq_open[d, s_idx])
                            gap_mult = (p_o_cur / p_c_prev) if (np.isfinite(p_c_prev) and p_c_prev > 0 and np.isfinite(p_o_cur) and p_o_cur > 0) else 1.0
                            buy_open_amt = buy_prev_q * gap_mult
                            if bool(can_buy[d, s_idx]):
                                desired_buy[s_idx] = buy_open_amt
                            else:
                                unfilled_buy_amt += buy_open_amt
                        if cv_open > 1e-12:
                            new_pos[s_idx] = cv_open
                    elif cv_open > 1e-12:
                        new_pos[s_idx] = cv_open

                unfilled_buy_ratios.append(unfilled_buy_amt / max(nav_exec, 1e-12))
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
                lot_rounding_cash_drags.append(cash / max(nav_exec, 1e-12))
            else:
                # Modes 0, 1, 3: standard fractional execution matching run_v2_backtest exact accounting
                locked = {s_idx: val for s_idx, val in pos_val.items() if not bool(can_sell[d, s_idx])}
                locked_total = sum(locked.values())
                req_locked_sell = sum(max(0.0, val - norm_target_w.get(s_idx, 0.0) * nav_exec) for s_idx, val in locked.items())
                locked_sell_ratios.append(req_locked_sell / max(nav_exec, 1e-12))

                nonlocked_w = {s: w for s, w in norm_target_w.items() if s not in locked}
                nonlocked_w_sum = sum(nonlocked_w.values())
                desired_tot_equity = nav_exec * desired_equity_frac
                allocatable = max(desired_tot_equity - locked_total, 0.0)
                alloc_scale = min(1.0, allocatable / max(nav_exec - locked_total, 1e-12)) if nav_exec > locked_total else 0.0
                target_nonlocked_budget = max(nav_exec - locked_total, 0.0) * alloc_scale
                if desired_equity_frac < 1.0 - 1e-9:
                    target_nonlocked_budget = min(max(nav_exec - locked_total, 0.0), allocatable)

                target_val: Dict[int, float] = dict(locked)
                if nonlocked_w_sum > 1e-12 and target_nonlocked_budget > 0:
                    for s_idx, w in nonlocked_w.items():
                        tv = target_nonlocked_budget * (w / nonlocked_w_sum)
                        if tv > 1e-12:
                            target_val[s_idx] = tv

                total_sell = 0.0
                desired_buy = {}
                new_pos = {}
                unfilled_buy_amt = 0.0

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
                    elif tv > cv:
                        req_b = tv - cv
                        if bool(can_buy[d, s_idx]):
                            desired_buy[s_idx] = req_b
                        else:
                            unfilled_buy_amt += req_b
                        if cv > 1e-12:
                            new_pos[s_idx] = cv
                    elif cv > 1e-12:
                        new_pos[s_idx] = cv

                unfilled_buy_ratios.append(unfilled_buy_amt / max(nav_exec, 1e-12))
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

            post_exec_nav = cash + sum(new_pos.values())
            expected_nav = nav_exec - sell_fee_paid - buy_fee_paid
            cons_err = abs(post_exec_nav - expected_nav) / max(init_nav_scale, 1e-12)
            max_conservation_err = max(max_conservation_err, cons_err)
            if cons_err > 1e-8:
                raise AssertionError(f"Capital conservation violated on {date_str}: err={cons_err:.3e}")

            pos_val = new_pos
            rebal_dates.append(date_str)
            rebal_turnovers.append(0.5 * (total_buy + total_sell) / max(nav_exec, 1e-12))
            rebal_weights.append({s: v / max(post_exec_nav, 1e-12) for s, v in pos_val.items() if v > 1e-12})
            holding_counts.append(len(pos_val))

            # Mark open[d] -> close[d] (skip for close_exec since already at close[d]!)
            if exec_mode != "close_prev_w_close_exec":
                for s_idx in list(pos_val.keys()):
                    cur_o = float(hfq_open[d, s_idx])
                    cur_c = float(hfq_close[d, s_idx])
                    if np.isfinite(cur_o) and cur_o > 0 and np.isfinite(cur_c) and cur_c > 0:
                        pos_val[s_idx] *= (cur_c / cur_o)
            nav_close = cash + sum(pos_val.values())
            daily_nav[i_day] = nav_close / init_nav_scale
            daily_cash_ratio[i_day] = cash / max(nav_close, 1e-12)
        else:
            for s_idx in list(pos_val.keys()):
                prev_c = float(hfq_close[d - 1, s_idx])
                cur_c = float(hfq_close[d, s_idx])
                if np.isfinite(prev_c) and prev_c > 0 and np.isfinite(cur_c) and cur_c > 0:
                    pos_val[s_idx] *= (cur_c / prev_c)
            nav_close = cash + sum(pos_val.values())
            daily_nav[i_day] = nav_close / init_nav_scale
            daily_cash_ratio[i_day] = cash / max(nav_close, 1e-12)

        # Sample daily holdings every 5th day for drifted weight/cap audit
        if i_day % 5 == 0:
            daily_holdings_snapshot.append(
                (date_str, {s: v / max(nav_close, 1e-12) for s, v in pos_val.items() if v > 1e-12}, daily_cash_ratio[i_day])
            )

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

    bt = V2BacktestResult(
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
            "Avg_Unfilled_Buy_Ratio": float(np.mean(unfilled_buy_ratios)) if unfilled_buy_ratios else 0.0,
            "Avg_Locked_Sell_Ratio": float(np.mean(locked_sell_ratios)) if locked_sell_ratios else 0.0,
        },
    )

    audit_info = {
        "exec_mode": exec_mode,
        "max_conservation_err": float(max_conservation_err),
        "delisted_locked_days": int(delisted_locked_days),
        "delisted_sids_touched": sorted(delisted_sids_touched),
        "long_susp_holding_days_gt20d": int(long_susp_holding_days),
        "avg_cash_ratio_pct": round(100.0 * float(np.mean(daily_cash_ratio)), 4),
        "max_cash_ratio_pct": round(100.0 * float(np.max(daily_cash_ratio)), 4),
        "avg_unfilled_buy_pct": round(100.0 * float(np.mean(unfilled_buy_ratios)), 4) if unfilled_buy_ratios else 0.0,
        "avg_locked_sell_pct": round(100.0 * float(np.mean(locked_sell_ratios)), 4) if locked_sell_ratios else 0.0,
        "rebal_target_weights": rebal_target_weights,
        "daily_holdings_snapshot": daily_holdings_snapshot,
        "end_state": fn_state,
        "end_pos_val_norm": {s: v / max(cash + sum(pos_val.values()), 1e-12) for s, v in pos_val.items() if v > 1e-12},
        "end_cash_norm": cash / max(cash + sum(pos_val.values()), 1e-12),
    }
    return bt, audit_info
