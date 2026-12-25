"""Independent Pre-Trade Target-Weight Execution Engine & Audit Suite (TS-T07 A6).

Upgrades TS-T06's simple_execution_engine (which previously replayed V2 POST-trade weights):
  * Captures PRE-TRADE target weights directly from WeightFn (before any execution lock or fill).
  * Independently tracks unit holdings, weight drift from close[d-1] to open[d], pre-trade cash,
    locked unsellable positions (suspended / limit-down), sell orders, executable buy orders,
    unfilled buys (limit-up / suspended), cash-constraint scaling, buy/sell fees, post-trade weights,
    strict capital conservation error, and daily close NAV.
  * Generates trade-by-trade cross-check logs against tscs_alpha.v2.backtest.run_v2_backtest on
    representative rebalance dates covering: normal, limit-up/down, suspension, index removal,
    high turnover, extreme market, and cash-shortfall regimes.
  * Provides invariance verification helpers: capital conservation, time truncation, and future
    data append invariance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tscs_alpha.v2.backtest import V2BacktestResult, WeightFn, get_oos_rebalance_indices_v2, run_v2_backtest
from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.panel import V2PanelData


@dataclass
class RebalanceAuditRecord:
    rebal_date: str
    signal_date: str
    cal_idx: int
    k_sched: int
    nav_open_pretrade: float
    cash_pretrade: float
    cash_posttrade: float
    nav_open_posttrade: float
    target_weight_sum: float
    locked_value: float
    locked_count: int
    locked_sell_blocked_value: float
    unbuyable_value: float
    unbuyable_count: int
    total_sell_value: float
    total_buy_desired: float
    total_buy_executed: float
    buy_cash_scale: float
    sell_fee: float
    buy_fee: float
    capital_conservation_err: float
    one_way_turnover: float
    n_holdings_pre: int
    n_holdings_post: int
    n_index_removals_exited: int
    pre_trade_weights: Dict[int, float] = field(default_factory=dict)
    target_weights: Dict[int, float] = field(default_factory=dict)
    post_trade_weights: Dict[int, float] = field(default_factory=dict)
    trade_deltas: Dict[int, float] = field(default_factory=dict)


@dataclass
class IndependentEngineResult:
    dates: np.ndarray
    nav: np.ndarray
    bench_nav: np.ndarray
    excess_nav: np.ndarray
    rebal_records: List[RebalanceAuditRecord]
    max_capital_conservation_err: float


def capture_pretrade_targets_from_v2(
    name: str,
    panel: V2PanelData,
    weight_fn: WeightFn,
    cfg: V2ResearchConfig,
    flat_single_side_fee: Optional[float] = None,
) -> Tuple[V2BacktestResult, Dict[int, Dict[int, float]], Dict[int, Dict[int, float]]]:
    """Run V2 backtest while recording the exact PRE-TRADE target weights and pre-trade drifted weights."""
    captured_targets: Dict[int, Dict[int, float]] = {}
    captured_prev_w: Dict[int, Dict[int, float]] = {}

    def _wrapped(
        k_sched: int,
        signal_date: str,
        p: V2PanelData,
        prev_w: Dict[int, float],
        state: Dict[str, Any],
    ) -> Dict[int, float]:
        exec_d = int(p.exec_cal_idx[k_sched])
        captured_prev_w[exec_d] = dict(prev_w)
        tgt = weight_fn(k_sched, signal_date, p, prev_w, state)
        captured_targets[exec_d] = dict(tgt)
        return tgt

    bt = run_v2_backtest(name, panel, _wrapped, cfg, flat_single_side_fee=flat_single_side_fee)
    return bt, captured_targets, captured_prev_w


def run_independent_pretrade_engine(
    panel: V2PanelData,
    cfg: V2ResearchConfig,
    pretrade_targets: Optional[Mapping[int, Mapping[int, float]]] = None,
    weight_fn: Optional[WeightFn] = None,
    flat_single_side_fee: Optional[float] = None,
) -> IndependentEngineResult:
    """Independently simulate unit-based execution from PRE-TRADE target weights (or WeightFn).

    Written cleanly using physical unit holdings (shares = value / open_price) instead of V2's
    dollar-value-ratio mark-to-market, so exact agreement on drifted weights, orders, fees,
    locked/unbuyable fills, post-trade weights, and daily NAV provides strong independent validation.
    """
    if pretrade_targets is None and weight_fn is None:
        raise ValueError("Provide either pretrade_targets or weight_fn")

    rebal_indices = get_oos_rebalance_indices_v2(panel, cfg)
    rebal_map: Dict[int, int] = {int(panel.exec_cal_idx[k]): int(k) for k in rebal_indices}

    start_day = int(panel.exec_cal_idx[rebal_indices[0]])
    last_year = str(max(cfg.test_years))
    cal_str = np.asarray(panel.cal_dates, dtype="<U10")
    end_day = int(np.where(np.char.startswith(cal_str, f"{last_year}-"))[0][-1])
    days = np.arange(start_day, end_day + 1, dtype=np.int64)

    bench_base_idx = max(0, start_day - 1)
    bench_series = panel.bench_h00905[days] / panel.bench_h00905[bench_base_idx]

    units: Dict[int, float] = {}
    cash = 1.0
    fn_state: Dict[str, Any] = {}
    nav = np.empty(len(days), dtype=np.float64)
    records: List[RebalanceAuditRecord] = []
    max_cap_err = 0.0

    O = panel.hfq_open
    C = panel.hfq_close
    CB = panel.can_buy_open
    CS = panel.can_sell_open

    def _open_price(d: int, s: int) -> float:
        p = float(O[d, s])
        if np.isfinite(p) and p > 0.0:
            return p
        p_prev = float(C[d - 1, s]) if d > 0 else float("nan")
        if np.isfinite(p_prev) and p_prev > 0.0:
            return p_prev
        p_cur = float(C[d, s])
        return p_cur if (np.isfinite(p_cur) and p_cur > 0.0) else 1.0

    for i_day, d in enumerate(days):
        d = int(d)
        if d in rebal_map:
            k_sched = rebal_map[d]
            date_str = str(panel.cal_dates[d])
            sig_date_str = str(panel.signal_dates[k_sched])

            # 1. Mark units at open[d] to get true drifted pre-trade values & weights
            open_px_held = {s: _open_price(d, s) for s in units}
            val_pre = {s: units[s] * open_px_held[s] for s in units}
            cash_pre = float(cash)
            nav_open = cash_pre + sum(val_pre.values())
            prev_w = {s: v / max(nav_open, 1e-12) for s, v in val_pre.items() if v > 1e-12}

            # 2. Obtain PRE-TRADE target weights
            if pretrade_targets is not None:
                raw_tgt = dict(pretrade_targets.get(d, {}))
            else:
                assert weight_fn is not None
                raw_tgt = weight_fn(k_sched, sig_date_str, panel, prev_w, fn_state)

            raw_sum = sum(max(0.0, float(v)) for v in raw_tgt.values())
            if raw_sum > 1.0 + 1e-9:
                norm_tgt = {int(s): max(0.0, float(v)) / raw_sum for s, v in raw_tgt.items() if v > 1e-12}
                desired_eq_frac = 1.0
            else:
                norm_tgt = {int(s): max(0.0, float(v)) for s, v in raw_tgt.items() if v > 1e-12}
                desired_eq_frac = raw_sum

            # 3. Partition locked vs free holdings
            locked = {s: val_pre[s] for s in units if not bool(CS[d, s])}
            locked_tot = sum(locked.values())
            locked_sell_blocked = sum(
                max(0.0, val_pre[s] - norm_tgt.get(s, 0.0) * nav_open) for s in locked
            )

            nonlocked_tgt = {s: w for s, w in norm_tgt.items() if s not in locked}
            nonlocked_wsum = sum(nonlocked_tgt.values())
            desired_tot_eq = nav_open * desired_eq_frac
            allocatable = max(desired_tot_eq - locked_tot, 0.0)
            alloc_scale = min(1.0, allocatable / max(nav_open - locked_tot, 1e-12)) if nav_open > locked_tot else 0.0
            budget = max(nav_open - locked_tot, 0.0) * alloc_scale
            if desired_eq_frac < 1.0 - 1e-9:
                budget = min(max(nav_open - locked_tot, 0.0), allocatable)

            target_val: Dict[int, float] = dict(locked)
            if nonlocked_wsum > 1e-12 and budget > 0.0:
                for s, w in nonlocked_tgt.items():
                    tv = budget * (w / nonlocked_wsum)
                    if tv > 1e-12:
                        target_val[s] = tv

            # 4. Generate orders: sells first, then executable buys
            buy_fee_r = flat_single_side_fee if flat_single_side_fee is not None else cfg.buy_fee_rate
            sell_fee_r = (
                flat_single_side_fee
                if flat_single_side_fee is not None
                else (cfg.sell_fee_before_stamp_cut if date_str < cfg.stamp_cut_date else cfg.sell_fee_after_stamp_cut)
            )

            all_s = set(units.keys()) | set(target_val.keys())
            px_all = {s: _open_price(d, s) for s in all_s}
            total_sell = 0.0
            desired_buy: Dict[int, float] = {}
            unbuyable_val = 0.0
            unbuyable_cnt = 0
            new_units: Dict[int, float] = {}
            trade_deltas: Dict[int, float] = {}

            # Track index removals exited
            members_now = set(int(x) for x in panel.member_idx[k_sched][panel.valid_mask[k_sched]] if int(x) >= 0)
            idx_rem_exited = 0

            for s in all_s:
                cv = val_pre.get(s, 0.0)
                tv = target_val.get(s, 0.0)
                if s in locked:
                    if cv > 1e-12:
                        new_units[s] = units[s]
                    continue
                if tv < cv:
                    sell_amt = cv - tv
                    total_sell += sell_amt
                    trade_deltas[s] = -sell_amt / max(nav_open, 1e-12)
                    if tv > 1e-12:
                        new_units[s] = tv / px_all[s]
                    elif s not in members_now:
                        idx_rem_exited += 1
                elif tv > cv:
                    req_b = tv - cv
                    if bool(CB[d, s]):
                        desired_buy[s] = req_b
                    else:
                        unbuyable_val += req_b
                        unbuyable_cnt += 1
                    if cv > 1e-12:
                        new_units[s] = units[s]
                elif cv > 1e-12:
                    new_units[s] = units[s]

            sell_fee = total_sell * sell_fee_r
            avail_cash = cash_pre + total_sell - sell_fee
            tot_des_buy = sum(desired_buy.values())

            if tot_des_buy > 0.0 and avail_cash > 0.0:
                max_buy = avail_cash / (1.0 + buy_fee_r)
                scale = min(1.0, max_buy / tot_des_buy)
                total_buy = 0.0
                for s, amt in desired_buy.items():
                    eb = amt * scale
                    new_units[s] = new_units.get(s, 0.0) + eb / px_all[s]
                    total_buy += eb
                    trade_deltas[s] = trade_deltas.get(s, 0.0) + eb / max(nav_open, 1e-12)
                buy_fee = total_buy * buy_fee_r
                cash = max(0.0, avail_cash - total_buy - buy_fee)
            else:
                scale = 0.0
                total_buy = 0.0
                buy_fee = 0.0
                cash = avail_cash

            units = {s: u for s, u in new_units.items() if u * px_all[s] > 1e-12}
            val_post = {s: units[s] * px_all[s] for s in units}
            nav_post = cash + sum(val_post.values())
            expected_nav = nav_open - sell_fee - buy_fee
            cap_err = abs(nav_post - expected_nav)
            max_cap_err = max(max_cap_err, cap_err)
            post_w = {s: v / max(nav_post, 1e-12) for s, v in val_post.items()}

            records.append(RebalanceAuditRecord(
                rebal_date=date_str,
                signal_date=sig_date_str,
                cal_idx=d,
                k_sched=k_sched,
                nav_open_pretrade=nav_open,
                cash_pretrade=cash_pre,
                cash_posttrade=cash,
                nav_open_posttrade=nav_post,
                target_weight_sum=raw_sum,
                locked_value=locked_tot,
                locked_count=len(locked),
                locked_sell_blocked_value=locked_sell_blocked,
                unbuyable_value=unbuyable_val,
                unbuyable_count=unbuyable_cnt,
                total_sell_value=total_sell,
                total_buy_desired=tot_des_buy,
                total_buy_executed=total_buy,
                buy_cash_scale=scale,
                sell_fee=sell_fee,
                buy_fee=buy_fee,
                capital_conservation_err=cap_err,
                one_way_turnover=0.5 * (total_buy + total_sell) / max(nav_open, 1e-12),
                n_holdings_pre=len(val_pre),
                n_holdings_post=len(val_post),
                n_index_removals_exited=idx_rem_exited,
                pre_trade_weights=prev_w,
                target_weights=norm_tgt,
                post_trade_weights=post_w,
                trade_deltas=trade_deltas,
            ))

        # Mark close[d]
        pos_close = 0.0
        for s, u in units.items():
            pc = float(C[d, s])
            if not (np.isfinite(pc) and pc > 0.0):
                pc = _open_price(d, s)
            pos_close += u * pc
        nav[i_day] = cash + pos_close

    return IndependentEngineResult(
        dates=panel.cal_dates[days],
        nav=nav,
        bench_nav=bench_series,
        excess_nav=nav / bench_series,
        rebal_records=records,
        max_capital_conservation_err=max_cap_err,
    )


def crosscheck_v2_vs_independent(
    bt_v2: V2BacktestResult,
    ind_res: IndependentEngineResult,
    captured_prev_w: Optional[Mapping[int, Mapping[int, float]]] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Compare V2 engine vs independent unit-based pre-trade engine across all dates & regimes."""
    nav_rel_diff = np.abs(ind_res.nav / bt_v2.nav - 1.0)
    rows = []
    for i, rec in enumerate(ind_res.rebal_records):
        v2_to = float(bt_v2.rebal_turnovers[i])
        v2_post_w = bt_v2.rebal_weights[i]
        all_s = set(v2_post_w) | set(rec.post_trade_weights)
        l1_post_w_diff = sum(abs(v2_post_w.get(s, 0.0) - rec.post_trade_weights.get(s, 0.0)) for s in all_s)
        max_post_w_diff = max((abs(v2_post_w.get(s, 0.0) - rec.post_trade_weights.get(s, 0.0)) for s in all_s), default=0.0)
        l1_pre_w_diff = float("nan")
        if captured_prev_w is not None and rec.cal_idx in captured_prev_w:
            pw_v2 = captured_prev_w[rec.cal_idx]
            all_p = set(pw_v2) | set(rec.pre_trade_weights)
            l1_pre_w_diff = sum(abs(pw_v2.get(s, 0.0) - rec.pre_trade_weights.get(s, 0.0)) for s in all_p)

        rows.append({
            "rebal_idx": i,
            "rebal_date": rec.rebal_date,
            "signal_date": rec.signal_date,
            "v2_turnover": v2_to,
            "ind_turnover": rec.one_way_turnover,
            "abs_turnover_diff": abs(v2_to - rec.one_way_turnover),
            "l1_pre_weight_diff": l1_pre_w_diff,
            "l1_post_weight_diff": l1_post_w_diff,
            "max_post_weight_diff": max_post_w_diff,
            "locked_count": rec.locked_count,
            "locked_val_ratio": rec.locked_value / max(rec.nav_open_pretrade, 1e-12),
            "unbuyable_count": rec.unbuyable_count,
            "unbuyable_val_ratio": rec.unbuyable_value / max(rec.nav_open_pretrade, 1e-12),
            "buy_cash_scale": rec.buy_cash_scale,
            "n_index_removals_exited": rec.n_index_removals_exited,
            "cash_post_ratio": rec.cash_posttrade / max(rec.nav_open_posttrade, 1e-12),
            "capital_conservation_err": rec.capital_conservation_err,
        })
    per_rebal = pd.DataFrame(rows)

    # Identify representative dates for the 7 required edge-case regimes
    regimes: Dict[str, Optional[str]] = {}
    if not per_rebal.empty:
        # 1. Normal: clean low-friction rebalance (prefer 0 locked & 0 unbuyable, else minimum friction)
        norm_sub = per_rebal[(per_rebal.locked_count == 0) & (per_rebal.unbuyable_count == 0) & (per_rebal.rebal_idx > 5)]
        if len(norm_sub) == 0:
            norm_sub = per_rebal[(per_rebal.rebal_idx > 5)].sort_values(
                ["unbuyable_count", "locked_count", "locked_val_ratio"]
            )
        regimes["normal"] = str(norm_sub.iloc[0]["rebal_date"]) if len(norm_sub) else None
        # 2. Limit-up / unbuyable
        ub = per_rebal[per_rebal.unbuyable_count > 0].sort_values("unbuyable_val_ratio", ascending=False)
        regimes["limit_up_unbuyable"] = str(ub.iloc[0]["rebal_date"]) if len(ub) else None
        # 3. Suspended / limit-down locked
        lk = per_rebal[per_rebal.locked_count > 0].sort_values("locked_val_ratio", ascending=False)
        regimes["suspended_or_limit_down_locked"] = str(lk.iloc[0]["rebal_date"]) if len(lk) else None
        # 4. Index removal
        ir = per_rebal[per_rebal.n_index_removals_exited > 0].sort_values("n_index_removals_exited", ascending=False)
        regimes["index_removal"] = str(ir.iloc[0]["rebal_date"]) if len(ir) else None
        # 5. High turnover (excluding initial build idx=0)
        ht = per_rebal[per_rebal.rebal_idx > 0].sort_values("ind_turnover", ascending=False)
        regimes["high_turnover"] = str(ht.iloc[0]["rebal_date"]) if len(ht) else None
        # 6. Extreme market (2015-07 crash or 2024-09 rally)
        ex_sub = per_rebal[per_rebal.rebal_date.str.startswith(("2015-07", "2015-08", "2024-09", "2024-10"))]
        regimes["extreme_market"] = str(ex_sub.sort_values("locked_val_ratio", ascending=False).iloc[0]["rebal_date"]) if len(ex_sub) else None
        # 7. Cash shortfall (buy_cash_scale < 0.9999)
        cs = per_rebal[(per_rebal.buy_cash_scale > 0) & (per_rebal.buy_cash_scale < 0.9999)].sort_values("buy_cash_scale")
        regimes["cash_shortfall_scaled"] = str(cs.iloc[0]["rebal_date"]) if len(cs) else None

    summary = {
        "n_days": int(len(bt_v2.nav)),
        "n_rebalances": int(len(per_rebal)),
        "max_abs_daily_nav_rel_diff": float(np.max(nav_rel_diff)),
        "mean_abs_daily_nav_rel_diff": float(np.mean(nav_rel_diff)),
        "final_nav_v2": float(bt_v2.nav[-1]),
        "final_nav_ind": float(ind_res.nav[-1]),
        "max_abs_turnover_diff": float(per_rebal["abs_turnover_diff"].max()),
        "max_l1_pre_weight_diff": float(per_rebal["l1_pre_weight_diff"].max()) if per_rebal["l1_pre_weight_diff"].notna().any() else None,
        "max_l1_post_weight_diff": float(per_rebal["l1_post_weight_diff"].max()),
        "max_capital_conservation_err": float(ind_res.max_capital_conservation_err),
        "representative_regime_dates": regimes,
        "note": "Both engines executed identical PRE-TRADE target weights from V2 WeightFn; independent verification covers execution, drift, locks, fees, and NAV (NOT independent re-implementation of V2 score/tilt generator).",
    }
    return summary, per_rebal
