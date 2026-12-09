"""Clean Execution & Evaluation Engine for TS-CSNet V2.0 (TS-T02..TS-T05).

Fixes over legacy tscs_alpha/backtest.py:
  1. Target weights generated strictly at signal_date t using <=t information only
     (ZERO execution-day can_buy_open/can_sell_open lookahead redistribution).
  2. Unexpectedly unbuyable targets at open remain in cash (tracked via unfilled_buy_ratio).
  3. Locked unsellable holdings (suspended / limit-down at open) stay held without causing
     spurious idle cash drag on remaining tradable target holdings.
  4. Handles permanent delisting safely via last_active_cal_idx tracking.
  5. Separates geometric annualized excess return, arithmetic annualized excess return,
     simple return difference, IR (arithmetic excess / TE), and ex-post CAPM Beta.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from .config import V2ResearchConfig
from .panel import V2PanelData


WeightFn = Callable[
    [int, str, V2PanelData, Dict[int, float], Dict[str, Any]],
    Dict[int, float],
]


@dataclass
class V2BacktestResult:
    name: str
    dates: np.ndarray
    nav: np.ndarray
    bench_nav: np.ndarray
    excess_nav: np.ndarray
    rebal_dates: List[str]
    rebal_turnovers: List[float]
    rebal_weights: List[Dict[int, float]]
    metrics: Dict[str, float]
    yearly_table: pd.DataFrame
    diagnostics: Dict[str, float] = field(default_factory=dict)


def get_oos_rebalance_indices_v2(panel: V2PanelData, cfg: V2ResearchConfig) -> np.ndarray:
    years_set = {str(y) for y in cfg.test_years}
    oos_all = np.array(
        [k for k, d in enumerate(panel.signal_dates) if str(d)[:4] in years_set],
        dtype=np.int64,
    )
    return oos_all[:: cfg.rebalance_stride]


def evaluate_signal_ic_v2(
    panel: V2PanelData,
    oos_scores: np.ndarray,
    rebal_indices: np.ndarray,
    top_k: int = 50,
) -> Dict[str, float]:
    pearson_list: List[float] = []
    rank_list: List[float] = []
    ls_spreads: List[float] = []
    top_excess: List[float] = []

    for k in rebal_indices:
        m = panel.label_valid[k] & np.isfinite(oos_scores[k])
        if int(m.sum()) < 2 * top_k:
            continue
        s = oos_scores[k, m]
        y = panel.y_raw[k, m]
        if np.std(s) < 1e-10 or np.std(y) < 1e-10:
            continue

        p_ic = pearsonr(s, y).statistic
        r_ic = spearmanr(s, y).statistic
        if np.isfinite(p_ic):
            pearson_list.append(float(p_ic))
        if np.isfinite(r_ic):
            rank_list.append(float(r_ic))

        order = np.argsort(-s)
        top_ret = float(np.mean(y[order[:top_k]]))
        bot_ret = float(np.mean(y[order[-top_k:]]))
        all_ret = float(np.mean(y))
        ls_spreads.append(top_ret - bot_ret)
        top_excess.append(top_ret - all_ret)

    r_arr = np.array(rank_list, dtype=np.float64)
    p_arr = np.array(pearson_list, dtype=np.float64)
    ann_factor = np.sqrt(26.0)

    return {
        "IC_Pearson": float(p_arr.mean()) if len(p_arr) else float("nan"),
        "RankIC": float(r_arr.mean()) if len(r_arr) else float("nan"),
        "RankIC_Std": float(r_arr.std(ddof=1)) if len(r_arr) > 1 else float("nan"),
        "RankICIR_Ann": float((r_arr.mean() / (r_arr.std(ddof=1) + 1e-12)) * ann_factor) if len(r_arr) > 1 else float("nan"),
        "RankIC_WinRate": float((r_arr > 0).mean()) if len(r_arr) else float("nan"),
        "Top50_Biweekly_Excess": float(np.mean(top_excess)) if len(top_excess) else float("nan"),
        "TopMinusBot50_Biweekly": float(np.mean(ls_spreads)) if len(ls_spreads) else float("nan"),
        "Num_Periods": float(len(r_arr)),
    }


def make_equal_weight_fn() -> WeightFn:
    """Signal-date strictly equal weight over CSI 500 signal-eligible constituents."""

    def _fn(
        k_sched: int,
        signal_date: str,
        panel: V2PanelData,
        prev_weights: Dict[int, float],
        state: Dict[str, Any],
    ) -> Dict[int, float]:
        elig = panel.sig_eligible[k_sched]
        sids = panel.member_idx[k_sched, elig]
        if len(sids) == 0:
            elig = panel.valid_mask[k_sched]
            sids = panel.member_idx[k_sched, elig]
        if len(sids) == 0:
            return {}
        w = 1.0 / len(sids)
        return {int(sid): w for sid in sids if int(sid) >= 0}

    return _fn


def make_soft_tilt_weight_fn(
    oos_scores: np.ndarray,
    cfg: V2ResearchConfig,
    gamma: float = 1.0,
    mv_scale: float = 0.6,
    cap_mult: float = 2.5,
) -> WeightFn:
    """Strictly signal-date causal EMA + Soft-Tilt target weight generator (zero open lookahead)."""
    mv_col = cfg.static_features.index("log_float_mv")
    alpha_ema = float(cfg.signal_ema_alpha)

    def _fn(
        k_sched: int,
        signal_date: str,
        panel: V2PanelData,
        prev_weights: Dict[int, float],
        state: Dict[str, Any],
    ) -> Dict[int, float]:
        ema_scores: Dict[int, float] = state.setdefault("ema_scores", {})
        vm = panel.valid_mask[k_sched] & np.isfinite(oos_scores[k_sched])
        sids = panel.member_idx[k_sched, vm]
        if len(sids) == 0:
            return {}
        raw_s = oos_scores[k_sched, vm]
        z_mv = panel.X_stat[k_sched, vm, mv_col].astype(np.float64)
        elig_sub = panel.sig_eligible[k_sched, vm]

        eff_s = np.empty(len(sids), dtype=np.float64)
        for j, sid in enumerate(sids):
            sid_int = int(sid)
            v = float(raw_s[j])
            sm = alpha_ema * v + (1.0 - alpha_ema) * ema_scores[sid_int] if (sid_int in ema_scores and alpha_ema < 1.0) else v
            ema_scores[sid_int] = sm
            eff_s[j] = sm

        s_std = eff_s.std()
        z_s = (eff_s - eff_s.mean()) / (s_std + 1e-8) if s_std > 1e-8 else np.zeros_like(eff_s)

        w_base = np.exp(mv_scale * np.clip(z_mv, -3.0, 3.0)) if mv_scale > 0 else np.ones(len(sids))
        w_base = w_base / (w_base.sum() + 1e-12)
        mult = np.clip(1.0 + gamma * z_s, 0.0, cap_mult)
        w_tgt = w_base * mult

        # Strictly signal-date close eligibility (never peek tomorrow open tradability!)
        active_or_held = np.array([bool(elig_sub[j]) or (int(sids[j]) in prev_weights) for j in range(len(sids))])
        w_tgt = np.where(active_or_held, w_tgt, 0.0)
        w_sum = w_tgt.sum()
        if w_sum > 1e-12:
            w_tgt = w_tgt / w_sum
        else:
            return {}
        return {int(sids[j]): float(w_tgt[j]) for j in range(len(sids)) if w_tgt[j] > 1e-12}

    return _fn


def _sell_fee_rate(date_str: str, cfg: V2ResearchConfig, flat_fee: Optional[float]) -> float:
    if flat_fee is not None:
        return flat_fee
    return cfg.sell_fee_before_stamp_cut if date_str < cfg.stamp_cut_date else cfg.sell_fee_after_stamp_cut


def _buy_fee_rate(cfg: V2ResearchConfig, flat_fee: Optional[float]) -> float:
    return flat_fee if flat_fee is not None else cfg.buy_fee_rate


def _max_drawdown(nav: np.ndarray) -> float:
    peak = np.maximum.accumulate(nav)
    dd = nav / np.maximum(peak, 1e-12) - 1.0
    return float(dd.min())


def run_v2_backtest(
    name: str,
    panel: V2PanelData,
    weight_fn: WeightFn,
    cfg: V2ResearchConfig,
    flat_single_side_fee: Optional[float] = None,
) -> V2BacktestResult:
    """Execute signal-date target weights on strict open-to-open A-share rules."""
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

    rebal_dates: List[str] = []
    rebal_turnovers: List[float] = []
    rebal_weights: List[Dict[int, float]] = []
    holding_counts: List[int] = []
    unfilled_buy_ratios: List[float] = []
    locked_sell_ratios: List[float] = []
    delisted_events = 0

    hfq_open = panel.hfq_open
    hfq_close = panel.hfq_close
    can_buy = panel.can_buy_open
    can_sell = panel.can_sell_open
    last_act = panel.last_active_cal_idx

    for i_day, d in enumerate(days):
        if d in rebal_map:
            k_sched = rebal_map[d]
            date_str = str(panel.cal_dates[d])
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

            # 2. Target weights generated strictly from signal_date k_sched info
            raw_target_w = weight_fn(k_sched, sig_date_str, panel, prev_w, fn_state)
            raw_sum = sum(max(0.0, float(v)) for v in raw_target_w.values())
            if raw_sum > 1.0 + 1e-9:
                norm_target_w = {int(s): max(0.0, float(v)) / raw_sum for s, v in raw_target_w.items() if v > 1e-12}
                desired_equity_frac = 1.0
            else:
                norm_target_w = {int(s): max(0.0, float(v)) for s, v in raw_target_w.items() if v > 1e-12}
                desired_equity_frac = raw_sum

            # 3. Partition current holdings into locked (cannot sell at open d) vs tradable
            locked: Dict[int, float] = {}
            for s_idx, val in pos_val.items():
                if not bool(can_sell[d, s_idx]):
                    locked[s_idx] = val
                    if last_act[s_idx] >= 0 and d > int(last_act[s_idx]):
                        delisted_events += 1

            locked_total = sum(locked.values())
            # Track locked sell fraction requested by target reduction
            req_locked_sell = 0.0
            for s_idx, val in locked.items():
                des_v = norm_target_w.get(s_idx, 0.0) * nav_open
                if val > des_v:
                    req_locked_sell += (val - des_v)
            locked_sell_ratios.append(req_locked_sell / max(nav_open, 1e-12))

            # Allocate non-locked target equity cleanly without spurious cash drag from locked names
            nonlocked_w = {s: w for s, w in norm_target_w.items() if s not in locked}
            nonlocked_w_sum = sum(nonlocked_w.values())
            desired_tot_equity = nav_open * desired_equity_frac
            allocatable = max(desired_tot_equity - locked_total, 0.0)
            alloc_scale = min(1.0, allocatable / max(nav_open - locked_total, 1e-12)) if nav_open > locked_total else 0.0
            # Target budget for non-locked positions:
            target_nonlocked_budget = max(nav_open - locked_total, 0.0) * alloc_scale
            if desired_equity_frac < 1.0 - 1e-9:
                target_nonlocked_budget = min(max(nav_open - locked_total, 0.0), allocatable)

            target_val: Dict[int, float] = dict(locked)
            if nonlocked_w_sum > 1e-12 and target_nonlocked_budget > 0:
                for s_idx, w in nonlocked_w.items():
                    tv = target_nonlocked_budget * (w / nonlocked_w_sum)
                    if tv > 1e-12:
                        target_val[s_idx] = tv

            # 4. Execute sells first, then executable buys (unbuyable stays in cash!)
            buy_fee_r = _buy_fee_rate(cfg, flat_single_side_fee)
            sell_fee_r = _sell_fee_rate(date_str, cfg, flat_single_side_fee)

            total_sell = 0.0
            desired_buy: Dict[int, float] = {}
            new_pos: Dict[int, float] = {}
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

            unfilled_buy_ratios.append(unfilled_buy_amt / max(nav_open, 1e-12))

            sell_fee_paid = total_sell * sell_fee_r
            avail_cash = cash + total_sell - sell_fee_paid
            total_desired_buy = sum(desired_buy.values())

            if total_desired_buy > 0 and avail_cash > 0:
                max_buy = avail_cash / (1.0 + buy_fee_r)
                scale = min(1.0, max_buy / total_desired_buy)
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

            # Strict capital conservation assertion at rebalance open
            post_open_nav = cash + sum(new_pos.values())
            expected_nav = nav_open - sell_fee_paid - buy_fee_paid
            if abs(post_open_nav - expected_nav) > 1e-8:
                raise AssertionError(f"Capital conservation violated on {date_str}: {post_open_nav} vs {expected_nav}")

            pos_val = new_pos
            rebal_dates.append(date_str)
            rebal_turnovers.append(0.5 * (total_buy + total_sell) / max(nav_open, 1e-12))
            rebal_weights.append({s: v / max(post_open_nav, 1e-12) for s, v in pos_val.items() if v > 1e-12})
            holding_counts.append(len(pos_val))

            # 5. Mark open[d] -> close[d]
            for s_idx in list(pos_val.keys()):
                cur_o = float(hfq_open[d, s_idx])
                cur_c = float(hfq_close[d, s_idx])
                if np.isfinite(cur_o) and cur_o > 0 and np.isfinite(cur_c) and cur_c > 0:
                    pos_val[s_idx] *= (cur_c / cur_o)
            nav_close = cash + sum(pos_val.values())
            daily_nav[i_day] = nav_close
            daily_cash_ratio[i_day] = cash / max(nav_close, 1e-12)

        else:
            for s_idx in list(pos_val.keys()):
                prev_c = float(hfq_close[d - 1, s_idx])
                cur_c = float(hfq_close[d, s_idx])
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
    simple_ret_diff = ann_geo_ret - bench_ann_geo_ret
    ann_arith_excess = float(np.mean(r_excess) * 242.0)

    ann_vol = float(np.std(r_strat, ddof=1) * np.sqrt(242.0))
    sharpe = ann_geo_ret / (ann_vol + 1e-12)
    te = float(np.std(r_excess, ddof=1) * np.sqrt(242.0))
    ir = float(ann_arith_excess / (te + 1e-12))

    b_var = float(np.var(r_bench, ddof=1))
    ex_post_beta = float(np.cov(r_strat, r_bench, ddof=1)[0, 1] / (b_var + 1e-12))

    mdd = _max_drawdown(daily_nav)
    rel_mdd = _max_drawdown(excess_nav)
    ann_turnover = float(sum(rebal_turnovers) / n_years)

    years = np.array([int(str(d)[:4]) for d in dates_out])
    rows = []
    for y in sorted(set(years.tolist())):
        idx = np.where(years == y)[0]
        i0, i1 = idx[0], idx[-1]
        s_prev = 1.0 if i0 == 0 else daily_nav[i0 - 1]
        b_prev = 1.0 if i0 == 0 else bench_series[i0 - 1]
        y_ret = float(daily_nav[i1] / s_prev - 1.0)
        b_ret = float(bench_series[i1] / b_prev - 1.0)
        ex_curve = (daily_nav[idx] / s_prev) / (bench_series[idx] / b_prev)
        y_geo_ex = float(ex_curve[-1] - 1.0)
        y_r_ex = r_excess[idx]
        y_ir = float((y_r_ex.mean() * 242.0) / (y_r_ex.std(ddof=1) * np.sqrt(242.0) + 1e-12))
        y_rb = r_bench[idx]
        y_rs = r_strat[idx]
        y_beta = float(np.cov(y_rs, y_rb, ddof=1)[0, 1] / (np.var(y_rb, ddof=1) + 1e-12)) if len(idx) > 2 else float("nan")
        rows.append({
            "Year": y,
            "Strategy_Ret": y_ret,
            "CSI500_TR_Ret": b_ret,
            "Excess_Ret": y_geo_ex,
            "Simple_Diff": y_ret - b_ret,
            "IR": y_ir,
            "Rel_MaxDD": _max_drawdown(ex_curve),
            "ExPost_Beta": y_beta,
        })
    yearly_df = pd.DataFrame(rows)

    metrics = {
        "Ann_Return": ann_geo_ret,
        "Bench_Ann_Return": bench_ann_geo_ret,
        "Ann_Excess": ann_geo_excess,
        "Ann_Arith_Excess": ann_arith_excess,
        "Simple_Ret_Diff": simple_ret_diff,
        "Ann_Vol": ann_vol,
        "Sharpe": sharpe,
        "Tracking_Error": te,
        "IR": ir,
        "ExPost_Beta": ex_post_beta,
        "MaxDD": mdd,
        "Rel_MaxDD": rel_mdd,
        "Ann_OneWay_Turnover": ann_turnover,
        "Yearly_Excess_WinRate": float((yearly_df["Excess_Ret"] > 0).mean()),
        "Final_NAV": float(daily_nav[-1]),
        "Final_Excess_NAV": float(excess_nav[-1]),
    }
    diagnostics = {
        "Avg_Holdings": float(np.mean(holding_counts)) if holding_counts else 0.0,
        "Avg_Cash_Ratio": float(np.mean(daily_cash_ratio)),
        "Avg_Unfilled_Buy_Ratio": float(np.mean(unfilled_buy_ratios)) if unfilled_buy_ratios else 0.0,
        "Avg_Locked_Sell_Ratio": float(np.mean(locked_sell_ratios)) if locked_sell_ratios else 0.0,
        "Delisted_Locked_Events": float(delisted_events),
    }

    return V2BacktestResult(
        name=name,
        dates=dates_out,
        nav=daily_nav,
        bench_nav=bench_series,
        excess_nav=excess_nav,
        rebal_dates=rebal_dates,
        rebal_turnovers=rebal_turnovers,
        rebal_weights=rebal_weights,
        metrics=metrics,
        yearly_table=yearly_df,
        diagnostics=diagnostics,
    )
