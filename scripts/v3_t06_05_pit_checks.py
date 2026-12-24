"""TS-T06-C5: PIT checks using the real cninfo sample.

  1. Time-of-day of cninfo announcementTime: real clock or 00:00 placeholder?
  2. BaoStock peTTM implied-EPS change dates vs the cninfo publication date of the periodic
     report that caused them (stocks in the cninfo 'all' subset). A change BEFORE the
     publication date would mean the V2 valuation features leak future information.
  3. Eastmoney 业绩预告: when cninfo shows an original forecast AND a later revision
     (修正) for the same period, which notice date does Eastmoney keep?
  4. Duplicates / revisions / cancellations in the cninfo index.

Usage:
  D:\\QuantProjects\\regime-factor\\.venv\\Scripts\\python.exe -B scripts\\v3_t06_05_pit_checks.py
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

TEXT = PROJECT_ROOT / "data" / "text"
DATA = PROJECT_ROOT / "data" / "v2_extended"
OUT = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "text_data"
PERIODIC = re.compile(r"(年度报告|半年度报告|第一季度报告|第三季度报告|一季度报告|三季度报告|季度报告)")
EXCL = re.compile(r"(摘要|英文|已取消|更正|补充|修订|说明|问询|审核|意见|提示性|公告$)")


def load_index() -> pd.DataFrame:
    frames = [pd.read_json(p, lines=True, convert_dates=False, dtype={"stock_code": str})
              for p in (TEXT / "raw" / "cninfo" / "index").glob("*.jsonl") if p.stat().st_size > 0]
    return pd.concat(frames, ignore_index=True)


def main():
    idx = load_index()
    res = {}
    # 1. time-of-day
    hhmm = idx.published_at.str[11:16]
    res["n_index_rows"] = int(len(idx))
    res["n_unique_documents"] = int(idx.document_id.nunique())
    res["share_time_00_00"] = float((hhmm == "00:00").mean())
    res["time_of_day_top"] = hhmm.value_counts().head(8).to_dict()
    by_year = idx.assign(y=idx.published_at.str[:4], z=(hhmm == "00:00")).groupby("y").z.mean().round(3).to_dict()
    res["share_time_00_00_by_year"] = by_year
    # 4. duplicates / revisions
    idx["pub_day"] = idx.published_at.str[:10]
    u = idx.drop_duplicates(["document_id", "source_category"])
    ud = u.drop_duplicates("document_id")
    res["dup_same_title_same_day_distinct_ids"] = int(ud.duplicated(["security_id", "title", "pub_day"]).sum())
    res["dup_rate"] = float(ud.duplicated(["security_id", "title", "pub_day"]).mean())
    res["revised_flag_share"] = float(ud.revised_flag.mean())
    res["cancelled_flag_share"] = float(ud.cancelled_flag.mean())
    res["category_counts"] = u.source_category.value_counts().to_dict()
    res["pdf_link_share"] = float(ud.source_url.fillna("").str.lower().str.endswith(".pdf").mean())
    res["first_year_by_stock_median"] = float(ud.groupby("security_id").pub_day.min().str[:4].astype(int).median())
    allsub = u[u.source_category == "all"].copy()
    allsub["y"] = allsub.published_at.str[:4]
    res["all_subset_docs_per_stock_year"] = float(allsub.groupby(["security_id", "y"]).size().mean()) if len(allsub) else None

    # 2. BaoStock PE timing vs periodic report publication
    rep = allsub[allsub.title.str.contains(PERIODIC) & ~allsub.title.str.contains(EXCL)].copy()
    rep["pub_date"] = rep.published_at.str[:10]
    rows = []
    for sec, g in rep.groupby("security_id"):
        v = DATA / "valuations" / f"{sec}.parquet"
        b = DATA / "bars_raw" / f"{sec}.parquet"
        if not (v.exists() and b.exists()):
            continue
        df = pd.read_parquet(v, columns=["date", "pe_ttm"]).merge(pd.read_parquet(b)[["date", "close"]], on="date")
        df = df[df.pe_ttm.abs() > 1e-3].sort_values("date")
        df["eps"] = df.close.astype(float) / df.pe_ttm.astype(float)
        df["chg"] = df.eps.pct_change().abs()
        ch_dates = df.loc[df.chg > 0.005, "date"].astype(str).values
        days = df.date.astype(str).values
        for _, r in g.iterrows():
            pdte = r.pub_date
            # nearest EPS change within [-15, +15] trading days of publication
            i = np.searchsorted(days, pdte)
            lo, hi = max(0, i - 15), min(len(days) - 1, i + 15)
            window = set(days[lo:hi + 1])
            cands = [c for c in ch_dates if c in window]
            if not cands:
                rows.append({"security_id": sec, "title": r.title, "pub_date": pdte, "change_date": None, "lag_td": None})
                continue
            pos = [int(np.searchsorted(days, c)) - i for c in cands]
            j = int(np.argmin(np.abs(pos)))
            rows.append({"security_id": sec, "title": r.title, "pub_date": pdte, "change_date": cands[j], "lag_td": pos[j]})
    pe = pd.DataFrame(rows)
    pe.to_csv(OUT / "c5_baostock_pe_vs_report_dates.csv", index=False)
    if len(pe):
        lag = pe.lag_td.dropna()
        res["pe_check"] = {"reports": int(len(pe)), "matched": int(lag.size),
                           "lag_td_counts": lag.astype(int).value_counts().sort_index().to_dict(),
                           "share_change_before_publication": float((lag < 0).mean()) if lag.size else None,
                           "share_change_on_publication_day": float((lag == 0).mean()) if lag.size else None,
                           "share_change_next_day": float((lag == 1).mean()) if lag.size else None}

    # 3. Eastmoney forecast revision handling
    em_p = TEXT / "raw" / "eastmoney" / "newpredict_sample.parquet"
    if em_p.exists():
        em = pd.read_parquet(em_p)
        em["notice"] = em.NOTICE_DATE.astype(str).str[:10]
        em["period"] = em.REPORT_DATE.astype(str).str[:10]
        yj = u[u.source_category == "yjyg"].copy()
        yj["d"] = yj.published_at.str[:10]
        yj["is_rev"] = yj.title.str.contains("修正")
        out = []
        for sec, g in yj.groupby("security_id"):
            code6 = sec.split(".")[1]
            e = em[em.SECURITY_CODE.astype(str) == code6]
            for _, r in g[g.is_rev].iterrows():
                # original forecasts of the same stock in the 200 days before the revision
                prev = g[(~g.is_rev) & (g.d < r.d) & (g.d >= str(pd.Timestamp(r.d) - pd.Timedelta(days=200))[:10])]
                if prev.empty:
                    continue
                orig_d = prev.d.max()
                kept = sorted(set(e.notice))
                out.append({"security_id": sec, "revision_date": r.d, "original_date": orig_d,
                            "em_has_original_date": orig_d in kept, "em_has_revision_date": r.d in kept})
        rv = pd.DataFrame(out)
        rv.to_csv(OUT / "c5_eastmoney_revision_check.csv", index=False)
        if len(rv):
            res["eastmoney_revision_check"] = {"pairs": int(len(rv)),
                                               "em_keeps_original_date": float(rv.em_has_original_date.mean()),
                                               "em_keeps_revision_date": float(rv.em_has_revision_date.mean()),
                                               "em_keeps_both": float((rv.em_has_original_date & rv.em_has_revision_date).mean())}
        # forecast notices present in EM but not in cninfo (same stock, +-1 day)
        cn_dates = {(s, d) for s, d in zip(yj.security_id.str.split(".").str[1], yj.d)}
        em_s = em[em.SECURITY_CODE.astype(str).isin({s.split(".")[1] for s in yj.security_id})]
        em_s = em_s[em_s.notice >= "2010-01-01"]
        def near(c, d):
            t = pd.Timestamp(d)
            return any((c, str(t + pd.Timedelta(days=k))[:10]) in cn_dates for k in (-1, 0, 1))
        hit = [near(str(c), d) for c, d in zip(em_s.SECURITY_CODE, em_s.notice)]
        res["eastmoney_notice_found_in_cninfo_yjyg"] = float(np.mean(hit)) if hit else None
    (OUT / "c5_pit_checks.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
