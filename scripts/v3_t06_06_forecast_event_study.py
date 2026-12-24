"""TS-T06-D (minimal technical validation, EXPLORATORY): 业绩预告 event study on CSI 500.

Question answered here (only the first of the three D2 questions):
  "Do structured earnings pre-announcement numbers carry information that the frozen V2
   TS-CSNet score does not already contain, at horizons that fit a biweekly strategy?"
No text model and no LLM is used.

Sample discipline:
  * Only notices dated 2013-01-01 .. 2021-12-31 are analysed (V2 DEV period).
    2022-2026 is kept text-untouched for future confirmatory tests of text hypotheses.
  * Source: Eastmoney RPT_PUBLIC_OP_NEWPREDICT, indicator 004 (归母净利润). Eastmoney keeps
    only the latest version per (stock, period, indicator) -> original forecasts that were
    later revised are missing (see c5_pit_checks). Timing: NOTICE_DATE is date-only ->
    first tradable = next trading day open (pit.first_tradable_date).
  * Universe: CSI 500 members of the latest weekly snapshot on/before the notice date.

Outputs: outputs/v3_research/t06/experiments/e0_*.csv|json
Usage:
  D:\\QuantProjects\\regime-factor\\.venv\\Scripts\\python.exe -B scripts\\v3_t06_06_forecast_event_study.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import requests

from tscs_alpha.v2 import load_v2_panel
from tscs_alpha.v3.evaluation import newey_west_t, rank_ic
from tscs_alpha.v3.text_data.pit import first_tradable_date

V2_DIR = PROJECT_ROOT / "outputs" / "v2_research"
RAW = PROJECT_ROOT / "data" / "text" / "raw" / "eastmoney"
OUT = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "experiments"
EM = "https://datacenter-web.eastmoney.com/api/data/v1/get"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TSCSNet-research/0.1"}
GOOD = {"预增", "略增", "扭亏", "续盈", "减亏"}
BAD = {"预减", "略减", "首亏", "增亏", "续亏"}
H = [1, 2, 5, 10, 20, 60]
START, END = "2013-01-01", "2021-12-31"


def fetch_full(report_dates) -> pd.DataFrame:
    cache = RAW / "newpredict_full_2012_2021.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    rows = []
    for rd in report_dates:
        page = 1
        while True:
            p = {"reportName": "RPT_PUBLIC_OP_NEWPREDICT", "columns": "ALL", "pageSize": 500, "pageNumber": page,
                 "sortColumns": "NOTICE_DATE", "sortTypes": "-1",
                 "filter": f"(REPORT_DATE='{rd}')(PREDICT_FINANCE_CODE=\"004\")"}
            js = None
            for a in range(5):
                try:
                    time.sleep(0.4 + 2 * a)
                    js = requests.get(EM, params=p, headers=UA, timeout=25).json()
                    break
                except Exception:
                    js = None
            res = (js or {}).get("result") or {}
            data = res.get("data") or []
            rows += data
            if page >= (res.get("pages") or 1):
                break
            page += 1
        print("report", rd, "rows so far", len(rows), flush=True)
    df = pd.DataFrame(rows)
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rds = [f"{y}-{md}" for y in range(2012, 2022) for md in ("03-31", "06-30", "09-30", "12-31")]
    fc = fetch_full(rds)
    fc["notice"] = fc.NOTICE_DATE.astype(str).str[:10]
    fc = fc[(fc.notice >= START) & (fc.notice <= END)].copy()
    fc["amp"] = (fc.ADD_AMP_LOWER.astype(float) + fc.ADD_AMP_UPPER.astype(float)) / 2.0
    fc["good"] = fc.PREDICT_TYPE.isin(GOOD).astype(float)
    fc["bad"] = fc.PREDICT_TYPE.isin(BAD).astype(float)
    fc["reason_len"] = fc.CHANGE_REASON_EXPLAIN.fillna("").str.len()

    panel = load_v2_panel(V2_DIR / "b_extended" / "panel_extended_2009_2025.npz")
    scores = np.load(V2_DIR / "t04b_v2_upgrade" / "res_label_oos_scores_13y.npz")["oos_scores"]
    cal = np.asarray(panel.cal_dates).astype(str)
    cal_list = list(cal)
    cal_idx = {d: i for i, d in enumerate(cal)}
    codes = np.asarray(panel.stock_codes).astype(str)
    code6_to_col = {c.split(".")[1]: i for i, c in enumerate(codes)}
    sig = np.asarray(panel.signal_dates).astype(str)
    O = panel.hfq_open.astype(np.float64)
    C = panel.hfq_close.astype(np.float64)

    # ---------- 1. event study ----------
    ev = []
    for _, r in fc.iterrows():
        col = code6_to_col.get(str(r.SECURITY_CODE))
        if col is None:
            continue
        k = int(np.searchsorted(sig, r.notice, side="right")) - 1
        if k < 0:
            continue
        members = panel.member_idx[k][panel.valid_mask[k]]
        if col not in set(members.tolist()):
            continue
        t0 = first_tradable_date(r.notice + " 00:00:00", cal_list)
        if t0 is None or t0 not in cal_idx:
            continue
        i0 = cal_idx[t0]
        rec = {"code": r.SECURITY_CODE, "notice": r.notice, "t0": t0, "type": r.PREDICT_TYPE, "good": r.good, "bad": r.bad,
               "amp": r.amp, "reason_len": r.reason_len, "k": k}
        mem = members[members >= 0]
        # pre-window: open(t0-10) -> close(notice day - 1) ; reaction: close(d-1) -> open(t0)
        idn = cal_idx.get(r.notice, i0 - 1)
        for nm, a, b, pa, pb in [("pre10", i0 - 11, idn - 1, O, C), ("react", idn - 1, i0, C, O)]:
            if a < 0:
                rec[nm] = np.nan
                continue
            s = pb[b, col] / pa[a, col] - 1.0
            m = pb[b, mem] / pa[a, mem] - 1.0
            rec[nm] = s - np.nanmean(m)
        for h in H:
            if i0 + h >= O.shape[0]:
                rec[f"car_{h}"] = np.nan
                continue
            s = O[i0 + h, col] / O[i0, col] - 1.0
            m = O[i0 + h, mem] / O[i0, mem] - 1.0
            rec[f"car_{h}"] = s - np.nanmean(m)
        ev.append(rec)
    ev = pd.DataFrame(ev)
    ev.to_csv(OUT / "e0_forecast_events_2013_2021.csv", index=False)
    summ = {"events": int(len(ev)), "stocks": int(ev.code.nunique()), "good": int(ev.good.sum()), "bad": int(ev.bad.sum()),
            "notice_month_share": ev.notice.str[5:7].value_counts(normalize=True).sort_index().round(3).to_dict()}
    rows = []
    ev["month"] = ev.notice.str[:7]
    for grp, m in [("good", ev.good == 1), ("bad", ev.bad == 1), ("amp_top30", ev.amp >= ev.amp.quantile(0.7)),
                   ("amp_bottom30", ev.amp <= ev.amp.quantile(0.3))]:
        sub = ev[m]
        rec = {"group": grp, "n": int(len(sub))}
        for c in ["pre10", "react"] + [f"car_{h}" for h in H]:
            # cluster by calendar month: average within month first, then NW over months
            mm = sub.groupby("month")[c].mean().dropna().values
            nw = newey_west_t(mm, lag=3)
            rec[f"{c}_mean"] = float(np.nanmean(sub[c]))
            rec[f"{c}_t_month_cluster"] = nw["t"]
        rows.append(rec)
    es = pd.DataFrame(rows)
    es.to_csv(OUT / "e0_event_study_summary.csv", index=False)

    # ---------- 2. incremental value vs V2 score at biweekly rebalance dates ----------
    oos = [k for k in range(len(sig)) if START <= sig[k] <= END and np.isfinite(scores[k]).sum() > 100][::2]
    fm = []
    ev_by_code = {c: g for c, g in ev.groupby("code")}
    for k in oos:
        vm = panel.label_valid[k] & np.isfinite(scores[k])
        slots = np.where(vm)[0]
        sids = panel.member_idx[k, slots]
        y = panel.y_raw[k, slots].astype(np.float64)
        s = scores[k, slots].astype(np.float64)
        z = (s - s.mean()) / (s.std() + 1e-12)
        d_sig = sig[k]
        lo = cal[max(0, int(panel.signal_cal_idx[k]) - 10)]  # notices visible by signal close, last 10 td
        good = np.zeros(len(slots)); bad = np.zeros(len(slots)); amp = np.full(len(slots), np.nan)
        for j, sid in enumerate(sids):
            g = ev_by_code.get(codes[sid].split(".")[1])
            if g is None:
                continue
            g = g[(g.notice > lo) & (g.notice <= d_sig)]
            if len(g):
                last = g.iloc[-1]
                good[j], bad[j], amp[j] = last.good, last.bad, last.amp
        has = (good + bad) > 0
        ind = panel.industry_id[k, slots].astype(int)
        D = (ind[:, None] == np.unique(ind)[None, :]).astype(float)
        yr = np.argsort(np.argsort(y)) / (len(y) - 1) - 0.5  # rank return
        X = np.column_stack([D, z, good, bad])
        b, *_ = np.linalg.lstsq(X, yr, rcond=None)
        Xb = np.column_stack([D, z])
        bb, *_ = np.linalg.lstsq(Xb, yr, rcond=None)
        resid = yr - Xb @ bb
        amp_r = np.where(has, amp, np.nan)
        fm.append({"k": k, "date": d_sig, "n_event": int(has.sum()), "coef_score": b[-3], "coef_good": b[-2], "coef_bad": b[-1],
                   "ic_score": rank_ic(z, y), "ic_amp_among_events": rank_ic(amp_r, y) if has.sum() >= 20 else np.nan,
                   "ic_amp_on_resid_events": rank_ic(amp_r, resid) if has.sum() >= 20 else np.nan,
                   "mean_score_z_good": float(z[good == 1].mean()) if good.sum() else np.nan,
                   "mean_score_z_bad": float(z[bad == 1].mean()) if bad.sum() else np.nan})
    fm = pd.DataFrame(fm)
    fm.to_csv(OUT / "e0_incremental_vs_v2_by_rebalance.csv", index=False)
    inc = {}
    for c in ["coef_score", "coef_good", "coef_bad", "ic_amp_among_events", "ic_amp_on_resid_events", "mean_score_z_good", "mean_score_z_bad"]:
        x = fm[c].dropna().values
        inc[c] = {"mean": float(x.mean()) if len(x) else None, "nw_t": newey_west_t(x, lag=2)["t"] if len(x) > 5 else None, "periods": int(len(x))}
    inc["avg_event_stocks_per_rebalance"] = float(fm.n_event.mean())
    inc["share_rebalances_with_20plus_events"] = float((fm.n_event >= 20).mean())
    out = {"sample": summ, "incremental_fama_macbeth_rank_return": inc,
           "notes": "EXPLORATORY; 2013-2021 only; Eastmoney keeps latest version only; t-stats cluster by month (event study) or NW over rebalances"}
    (OUT / "e0_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(es.round(4).to_string())
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
