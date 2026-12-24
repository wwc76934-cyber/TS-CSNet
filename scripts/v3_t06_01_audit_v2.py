"""TS-T06-A: independent audit of the frozen V2.0 final strategy.

Reads V2 panels / frozen scores READ-ONLY. Writes only to outputs/v3_research/t06/audit/.

Parts
  1. Recompute headline metrics from the saved V2 daily NAV CSV with independent code
     (category: RECOMPUTED_FROM_RESULT_FILES).
  2. Independent RankIC from raw hfq open prices (own label + own Spearman), yearly,
     plus signal decay at 1/2/5/10/20/60 trading days (category: INDEPENDENT_FROM_DATA).
  3. Re-run the V2 final weight rule on frozen scores through the V2 engine (13y + 2026),
     then replay the same targets through an independently written unit-based engine
     (category: RERUN_FROM_FROZEN_SCORES + INDEPENDENT_ENGINE).
  4. Diagnostics: per-period metrics incl. CAPM alpha, holdings-based style attribution,
     turnover decomposition, cost erosion, worst stock contributions, 2026 beta adjustment.

Usage:
  D:\\QuantProjects\\regime-factor\\.venv\\Scripts\\python.exe -B scripts\\v3_t06_01_audit_v2.py
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from tscs_alpha.v2 import V2ResearchConfig, get_oos_rebalance_indices_v2, load_v2_panel, run_v2_backtest
from tscs_alpha.v2.portfolio import compute_base_weights, estimate_pit_stock_betas, make_soft_tilt_v2_weight_fn
from tscs_alpha.v3.evaluation import block_bootstrap_mean_ci, newey_west_t, perf_slice, rank_ic, simple_execution_engine

V2_DIR = PROJECT_ROOT / "outputs" / "v2_research"
UPG = V2_DIR / "t04b_v2_upgrade"
PANEL_13Y = V2_DIR / "b_extended" / "panel_extended_2009_2025.npz"
PANEL_26 = V2_DIR / "holdout_2026" / "panel_holdout_2026.npz"
OUT = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "audit"

PERIODS = [
    ("FULL_2013_2025", "2013-01-01", "2025-12-31"),
    ("DEV_2013_2021", "2013-01-01", "2021-12-31"),
    ("CONFIRM_2022_2025", "2022-01-01", "2025-12-31"),
    ("RECENT_2023_2025", "2023-01-01", "2025-12-31"),
] + [(f"Y{y}", f"{y}-01-01", f"{y}-12-31") for y in range(2013, 2026)]


def v2_final_fn(scores, cfg, orth=0.35):
    return make_soft_tilt_v2_weight_fn(
        scores, cfg, base_method="raw_float_mv_cap2", score_std_mode="within_industry",
        orth_strength=orth, tilt_mode="exp", gamma=1.5, cap_mult=6.0, tail_drop_pct=0.50,
        ind_dev_cap=0.015, max_stock_weight=0.030, apply_max_cap=True,
    )


def p0_fn(scores, cfg):
    return make_soft_tilt_v2_weight_fn(scores, cfg, base_method="legacy_exp", score_std_mode="global")


def part1_recompute_from_csv() -> pd.DataFrame:
    nav = pd.read_csv(UPG / "v2_final_daily_nav_13y.csv")
    d = nav["date"].astype(str).values
    b = nav["B0_H00905_NAV"].values
    rows = []
    for col, name in [("V2_Final_Orth35_Excess_NAV", "V2_Final"), ("P0_Excess_NAV", "P0_OrigSoftTilt"),
                      ("V2_Prev_A0_P2_Excess_NAV", "A0_P2"), ("V2_Final_Orth0_Excess_NAV", "V2_Final_Orth0")]:
        s = nav[col].values * b  # strategy NAV = excess NAV * bench NAV
        for pname, a, e in PERIODS:
            rows.append({"Strategy": name, "Period": pname, **perf_slice(d, s, b, a, e)})
    return pd.DataFrame(rows)


def part2_independent_ic(panel, scores, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """RankIC using own open-to-open label built directly from hfq_open."""
    rebal = [k for k in range(len(panel.signal_dates)) if np.isfinite(scores[k]).sum() > 100]
    horizons = [1, 2, 5, 10, 20, 60]
    D = panel.hfq_open.shape[0]
    rows = []
    for k in rebal:
        vm = panel.valid_mask[k] & np.isfinite(scores[k])
        slots = np.where(vm)[0]
        sids = panel.member_idx[k, slots]
        s = scores[k, slots].astype(np.float64)
        e0 = int(panel.exec_cal_idx[k])
        rec = {"k": k, "signal_date": str(panel.signal_dates[k]), "n": len(slots)}
        p0 = panel.hfq_open[e0, sids].astype(np.float64)
        for h in horizons:
            if e0 + h >= D:
                rec[f"IC_{h}d"] = np.nan
                continue
            p1 = panel.hfq_open[e0 + h, sids].astype(np.float64)
            y = np.where((p0 > 0) & (p1 > 0), p1 / p0 - 1.0, np.nan)
            rec[f"IC_{h}d"] = rank_ic(s, y)
        # the V2 label (exec k -> exec k+2), rebuilt independently
        if k + 2 < len(panel.exec_cal_idx):
            p1 = panel.hfq_open[int(panel.exec_cal_idx[k + 2]), sids].astype(np.float64)
            y = np.where((p0 > 0) & (p1 > 0), p1 / p0 - 1.0, np.nan)
            rec["IC_label"] = rank_ic(s, y)
            yv = panel.y_raw[k, slots].astype(np.float64)
            rec["IC_v2_yraw"] = rank_ic(s, yv)
            # how many visible names have no valid label (suspended / delisted at either end)
            rec["label_missing_frac"] = float(np.mean(~np.isfinite(y)))
        rows.append(rec)
    df = pd.DataFrame(rows)
    df["year"] = df.signal_date.str[:4]
    stride = df.iloc[::2]  # biweekly evaluation dates as in V2 (stride 2 from first OOS week)
    yr = stride.groupby("year").agg(
        RankIC=("IC_label", "mean"), RankIC_std=("IC_label", "std"), n=("IC_label", "size"),
        IC_1d=("IC_1d", "mean"), IC_5d=("IC_5d", "mean"), IC_10d=("IC_10d", "mean"),
        IC_20d=("IC_20d", "mean"), IC_60d=("IC_60d", "mean"), missing=("label_missing_frac", "mean"),
    ).reset_index()
    yr["ICIR_ann"] = yr.RankIC / yr.RankIC_std * np.sqrt(26)
    yr.insert(0, "Signal", label)
    df.insert(0, "Signal", label)
    return df, yr


def rerun(panel, scores, cfg, fn_maker, name, fee=None):
    return run_v2_backtest(name, panel, fn_maker(scores, cfg), cfg, flat_single_side_fee=fee)


def independent_replay(panel, bt, cfg):
    rebal = get_oos_rebalance_indices_v2(panel, cfg)
    exec_idx = [int(panel.exec_cal_idx[k]) for k in rebal]
    targets = {e: w for e, w in zip(exec_idx, bt.rebal_weights)}
    cal = {str(x): i for i, x in enumerate(panel.cal_dates)}
    days = np.array([cal[str(x)] for x in bt.dates])
    cal_s = np.asarray(panel.cal_dates).astype(str)
    sell_fn = lambda d: cfg.sell_fee_before_stamp_cut if cal_s[d] < cfg.stamp_cut_date else cfg.sell_fee_after_stamp_cut
    # NOTE: V2 rebal_weights are POST-trade weights, so replaying them re-applies the realized
    # (unfilled-adjusted) book; small differences come from that and from fee ordering.
    res = simple_execution_engine(days, targets, panel.hfq_open, panel.hfq_close, panel.can_buy_open,
                                  panel.can_sell_open, cfg.buy_fee_rate, sell_fn)
    return res


def part4_attribution(panel, bt, cfg, label):
    """Holdings-based active-return decomposition per rebalance period (open-to-open, 2 weeks)."""
    rebal = get_oos_rebalance_indices_v2(panel, cfg)
    names = list(panel.industry_names)
    mv_col, mom_col, vol_col, ep_col, bp_col = 4, 5, 6, 0, 1
    turn_cv_col = 7
    rows, stock_rows, turn_rows = [], [], []
    prev_w, prev_y = None, None
    for j, (k, w_post) in enumerate(zip(rebal, bt.rebal_weights)):
        k = int(k)
        vm = panel.valid_mask[k] & panel.label_valid[k]
        slots = np.where(vm)[0]
        if len(slots) < 100:
            continue
        sids = panel.member_idx[k, slots]
        wb = compute_base_weights(panel, k, vm, method="raw_float_mv_cap2", float_mv_cap=0.02)[slots]
        wp = np.array([w_post.get(int(s), 0.0) for s in sids])
        if wp.sum() <= 0:
            continue
        wp = wp / wp.sum()
        a = wp - wb
        y = panel.y_raw[k, slots].astype(np.float64)
        y = np.clip(np.where(np.isfinite(y), y, 0.0), -0.6, 1.5)
        betas = estimate_pit_stock_betas(panel, k, slots, lookback_days=120)
        ind = panel.industry_id[k, slots].astype(int)
        X_style = np.column_stack([
            panel.X_stat[k, slots, mv_col], (betas - betas.mean()) / (betas.std() + 1e-8),
            panel.X_stat[k, slots, vol_col], panel.X_stat[k, slots, mom_col],
            panel.X_stat[k, slots, ep_col], panel.X_stat[k, slots, bp_col],
            panel.X_stat[k, slots, turn_cv_col],
            panel.X_tab[k, slots, 8 + 4],  # mean of seq log_turn over 20d (X_tab = 8 stat + 6 mean + 6 std + 6 last)
        ]).astype(np.float64)
        X_style = np.nan_to_num(X_style)
        style_names = ["size", "beta", "vol60", "mom60", "ep", "bp", "turn_cv", "turn20"]
        uniq = np.unique(ind)
        D = (ind[:, None] == uniq[None, :]).astype(np.float64)
        X = np.column_stack([D, X_style])
        # cap-weighted-ish regression weights (sqrt float mv), standard Barra practice
        fmv = panel.raw_float_mv[k, slots].astype(np.float64)
        rw = np.sqrt(np.where(np.isfinite(fmv) & (fmv > 0), fmv, np.nanmedian(fmv)))
        Wsq = np.sqrt(rw / rw.mean())
        f, *_ = np.linalg.lstsq(X * Wsq[:, None], y * Wsq, rcond=None)
        resid = y - X @ f
        e_active = a @ X
        contrib_ind = float(e_active[: len(uniq)] @ f[: len(uniq)])
        contrib_style = e_active[len(uniq):] * f[len(uniq):]
        rec = {"Signal": label, "k": k, "date": str(panel.exec_dates[k]), "gross_active": float(a @ y),
               "industry": contrib_ind, "specific": float(a @ resid),
               "n_hold": int((wp > 0).sum()), "active_share": float(0.5 * np.abs(a).sum()),
               "port_beta": float(wp @ betas), "bench_beta": float(wb @ betas),
               "top10_w": float(np.sort(wp)[-10:].sum())}
        for nm, c, ex in zip(style_names, contrib_style, e_active[len(uniq):]):
            rec[f"c_{nm}"] = float(c)
            rec[f"x_{nm}"] = float(ex)
        # transfer coefficient: corr(active weight, score) using the frozen score
        rows.append(rec)
        for s, ai, yi, wpi in zip(sids, a, y, wp):
            if wpi > 0 or abs(ai) > 0.002:
                stock_rows.append((label, str(panel.exec_dates[k])[:4], int(s), float(ai * yi), float(ai)))
        # turnover decomposition vs drifted previous book
        if prev_w is not None:
            drift = {s: w * (1 + prev_y.get(s, 0.0)) for s, w in prev_w.items()}
            tot = sum(drift.values())
            drift = {s: v / tot for s, v in drift.items()}
            new = {int(s): float(v) for s, v in zip(sids, wp) if v > 0}
            members = set(int(s) for s in sids)
            exit_member = sum(v for s, v in drift.items() if s not in new and s not in members)
            exit_signal = sum(v for s, v in drift.items() if s not in new and s in members)
            entry = sum(v for s, v in new.items() if s not in drift)
            resize = sum(abs(new[s] - drift[s]) for s in new if s in drift)
            turn_rows.append({"Signal": label, "date": rec["date"], "exit_index_removed": exit_member,
                              "exit_by_signal": exit_signal, "entry": entry, "resize_abs": resize,
                              "one_way_est": 0.5 * (exit_member + exit_signal + entry + resize)})
        prev_w = {int(s): float(v) for s, v in zip(sids, wp) if v > 0}
        prev_y = {int(s): float(v) for s, v in zip(sids, y)}
    return pd.DataFrame(rows), pd.DataFrame(stock_rows, columns=["Signal", "year", "sid", "contrib", "active_w"]), pd.DataFrame(turn_rows)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("[1] recompute from saved NAV CSV", flush=True)
    p1 = part1_recompute_from_csv()
    p1.to_csv(OUT / "a2_metrics_recomputed_from_nav_csv.csv", index=False)

    panel = load_v2_panel(PANEL_13Y)
    panel26 = load_v2_panel(PANEL_26)
    cfg = V2ResearchConfig(version_tag="T06-audit", cache_path=PANEL_13Y, output_dir=OUT,
                           test_years=tuple(range(2013, 2026)), dev_years=tuple(range(2013, 2022)),
                           confirm_years=(2022, 2023, 2024, 2025))
    cfg26 = replace(cfg, cache_path=PANEL_26, test_years=(2026,))
    a1 = np.load(UPG / "res_label_oos_scores_13y.npz")["oos_scores"]
    a1_26 = np.load(UPG / "res_label_oos_scores_2026.npz")["oos_scores"]
    a0 = np.load(V2_DIR / "t03_ablation" / "frozen_alpha_oos_scores.npz")["oos_scores"]
    a0_26 = np.load(UPG / "a0_oos_scores_2026.npz")["oos_scores"]

    print("[2] independent RankIC", flush=True)
    det1, yr1 = part2_independent_ic(panel, a1, "A1_residual_label")
    det0, yr0 = part2_independent_ic(panel, a0, "A0_raw_label")
    det26, yr26 = part2_independent_ic(panel26, a1_26, "A1_residual_label_2026")
    pd.concat([det1, det0, det26]).to_csv(OUT / "a2_rank_ic_by_date.csv", index=False)
    pd.concat([yr1, yr0, yr26]).to_csv(OUT / "a4_rank_ic_yearly_and_decay.csv", index=False)
    ic_summary = []
    for nm, det in [("A1", det1), ("A0", det0), ("A1_2026", det26)]:
        st = det.iloc[::2]
        st = st[st.signal_date < ("2026-11-24" if nm == "A1_2026" else "2026-01-01")]
        x = st.IC_label.dropna().values
        ic_summary.append({"Signal": nm, "Periods": len(x), "RankIC": x.mean(), "ICIR_ann": x.mean() / x.std(ddof=1) * np.sqrt(26),
                           "HAC_t": newey_west_t(x, lag=2)["t"],
                           "IC_v2_yraw_mean": st.IC_v2_yraw.dropna().mean(),
                           "max_abs_diff_vs_v2_label": float(np.nanmax(np.abs(st.IC_label - st.IC_v2_yraw)))})
    pd.DataFrame(ic_summary).to_csv(OUT / "a2_rank_ic_summary.csv", index=False)
    print(pd.DataFrame(ic_summary).to_string(), flush=True)

    print("[3] rerun V2 final + P0 through V2 engine; independent replay", flush=True)
    bts = {
        "V2_Final": rerun(panel, a1, cfg, v2_final_fn, "V2_Final"),
        "V2_Final_gross0bp": rerun(panel, a1, cfg, v2_final_fn, "V2_Final_gross", fee=0.0),
        "V2_Final_30bp": rerun(panel, a1, cfg, v2_final_fn, "V2_Final_30bp", fee=0.003),
        "P0": rerun(panel, a0, cfg, p0_fn, "P0"),
        "P0_gross0bp": rerun(panel, a0, cfg, p0_fn, "P0_gross", fee=0.0),
    }
    bts26 = {
        "V2_Final": rerun(panel26, a1_26, cfg26, v2_final_fn, "V2_Final_2026"),
        "P0": rerun(panel26, a0_26, cfg26, p0_fn, "P0_2026"),
    }
    rows = []
    for nm, bt in bts.items():
        d = np.asarray(bt.dates).astype(str)
        for pname, a, e in PERIODS:
            rows.append({"Strategy": nm, "Period": pname, **perf_slice(d, bt.nav, bt.bench_nav, a, e)})
        tv = pd.Series(bt.rebal_turnovers, index=pd.Index(bt.rebal_dates).str[:4])
        for y, v in tv.groupby(level=0).sum().items():
            rows.append({"Strategy": nm, "Period": f"TURNOVER_Y{y}", "Turnover_OneWay": v})
    for nm, bt in bts26.items():
        d = np.asarray(bt.dates).astype(str)
        rows.append({"Strategy": nm, "Period": "H26_UNTOUCHED_0101_1123", **perf_slice(d, bt.nav, bt.bench_nav, "2026-01-01", "2026-11-23")})
    rr = pd.DataFrame(rows)
    rr.to_csv(OUT / "a2_metrics_rerun_v2_engine.csv", index=False)

    rep = independent_replay(panel, bts["V2_Final"], cfg)
    d = np.asarray(bts["V2_Final"].dates).astype(str)
    ind_m = perf_slice(d, rep["nav"], bts["V2_Final"].bench_nav, "2013-01-01", "2025-12-31")
    v2_m = perf_slice(d, bts["V2_Final"].nav, bts["V2_Final"].bench_nav, "2013-01-01", "2025-12-31")
    eng = {"v2_engine": v2_m, "independent_engine": ind_m,
           "max_abs_daily_nav_rel_diff": float(np.max(np.abs(rep["nav"] / bts["V2_Final"].nav - 1))),
           "turnover_v2_engine_ann": float(np.sum(bts["V2_Final"].rebal_turnovers) / (len(d) / 242)),
           "turnover_independent_ann": float(np.sum(rep["turnover"]) / (len(d) / 242))}
    (OUT / "a2_engine_crosscheck.json").write_text(json.dumps(eng, indent=2), encoding="utf-8")
    pd.DataFrame({"date": d, "bench": bts["V2_Final"].bench_nav, "v2_final": bts["V2_Final"].nav,
                  "v2_final_gross": bts["V2_Final_gross0bp"].nav, "p0": bts["P0"].nav,
                  "independent_engine": rep["nav"]}).to_csv(OUT / "a2_daily_nav_rerun_13y.csv", index=False)
    b26 = bts26["V2_Final"]
    pd.DataFrame({"date": np.asarray(b26.dates).astype(str), "bench": b26.bench_nav, "v2_final": b26.nav,
                  "p0": bts26["P0"].nav}).to_csv(OUT / "a2_daily_nav_rerun_2026.csv", index=False)

    print("[4] attribution / turnover / stock contributions", flush=True)
    att, stk, trn = part4_attribution(panel, bts["V2_Final"], cfg, "V2_Final")
    att26, stk26, trn26 = part4_attribution(panel26, b26, cfg26, "V2_Final_2026")
    att = pd.concat([att, att26]); stk = pd.concat([stk, stk26]); trn = pd.concat([trn, trn26])
    att.to_csv(OUT / "a4_attribution_by_rebalance.csv", index=False)
    trn.to_csv(OUT / "a4_turnover_decomposition.csv", index=False)
    att["year"] = att.date.str[:4]
    cols = [c for c in att.columns if c.startswith("c_")] + ["gross_active", "industry", "specific"]
    yr_att = att.groupby(["Signal", "year"])[cols].sum().reset_index()
    xcols = [c for c in att.columns if c.startswith("x_")] + ["port_beta", "bench_beta", "active_share", "n_hold", "top10_w"]
    yr_att = yr_att.merge(att.groupby(["Signal", "year"])[xcols].mean().reset_index(), on=["Signal", "year"])
    yr_att.to_csv(OUT / "a4_attribution_yearly.csv", index=False)
    trn["year"] = trn.date.str[:4]
    trn.groupby(["Signal", "year"])[["exit_index_removed", "exit_by_signal", "entry", "resize_abs", "one_way_est"]].sum().reset_index().to_csv(OUT / "a4_turnover_yearly.csv", index=False)
    codes = np.asarray(panel.stock_codes).astype(str)
    codes26 = np.asarray(panel26.stock_codes).astype(str)
    stk["code"] = [codes26[s] if sig.endswith("2026") else codes[s] for s, sig in zip(stk.sid, stk.Signal)]
    worst = stk.groupby(["Signal", "year", "code"]).contrib.sum().reset_index()
    worst = worst.sort_values("contrib").groupby(["Signal", "year"]).head(8)
    worst.to_csv(OUT / "a4_worst_stock_contributions.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
