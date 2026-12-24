"""TS-T06-C: probe structured / alternative text sources on the same stock sample.

  * Eastmoney datacenter 业绩预告 (RPT_PUBLIC_OP_NEWPREDICT) per stock: fields, history,
    revisions (several notices per report period), change-reason text.
  * Eastmoney 业绩快报 (RPT_FCI_PERFORMANCEE) per stock.
  * AKShare wrappers that might serve news / investor Q&A, checked for history depth.

No account, no paid endpoint. Output: outputs/v3_research/t06/text_data/ (summaries)
and data/text/raw/eastmoney/ (raw json, gitignored).

Usage:
  D:\\QuantProjects\\regime-factor\\.venv\\Scripts\\python.exe -B scripts\\v3_t06_03_probe_structured_sources.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import requests

OUT = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "text_data"
RAW = PROJECT_ROOT / "data" / "text" / "raw" / "eastmoney"
EM = "https://datacenter-web.eastmoney.com/api/data/v1/get"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TSCSNet-research/0.1"}


def em_report(report: str, code6: str, sort: str) -> list:
    rows, page = [], 1
    while True:
        params = {"reportName": report, "columns": "ALL", "pageSize": 500, "pageNumber": page,
                  "sortColumns": sort, "sortTypes": "-1", "filter": f'(SECURITY_CODE="{code6}")'}
        for attempt in range(4):
            try:
                time.sleep(0.5 + attempt * 2)
                js = requests.get(EM, params=params, headers=UA, timeout=20).json()
                break
            except Exception:
                js = None
        if not js or not js.get("result"):
            break
        rows += js["result"]["data"]
        if page >= js["result"].get("pages", 1):
            break
        page += 1
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(OUT / "c3_sample_stocks.csv")
    summ = []
    all_fc = []
    for _, r in sample.iterrows():
        code6 = r.code.split(".")[1]
        fc = em_report("RPT_PUBLIC_OP_NEWPREDICT", code6, "NOTICE_DATE")
        kb = em_report("RPT_FCI_PERFORMANCEE", code6, "UPDATE_DATE")
        (RAW / f"newpredict_{code6}.json").write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
        (RAW / f"perfexpress_{code6}.json").write_text(json.dumps(kb, ensure_ascii=False), encoding="utf-8")
        for x in fc:
            x["_code"] = r.code
        all_fc += fc
        summ.append({"code": r.code, "forecast_rows": len(fc), "express_rows": len(kb),
                     "fc_first_notice": min((x.get("NOTICE_DATE") or "9")[:10] for x in fc) if fc else None,
                     "fc_last_notice": max((x.get("NOTICE_DATE") or "0")[:10] for x in fc) if fc else None})
        print(r.code, len(fc), len(kb), flush=True)
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "c3_eastmoney_coverage_by_stock.csv", index=False)
    fc = pd.DataFrame(all_fc)
    fc.to_parquet(RAW / "newpredict_sample.parquet", index=False) if len(fc) else None
    if len(fc):
        cols = list(fc.columns)
        (OUT / "c3_eastmoney_forecast_columns.json").write_text(json.dumps(cols, ensure_ascii=False, indent=1), encoding="utf-8")
        fc["NOTICE_DATE"] = fc.NOTICE_DATE.astype(str).str[:19]
        fc["REPORT_DATE"] = fc.REPORT_DATE.astype(str).str[:10]
        # one row per (stock, period, indicator); several notices per period => revisions kept?
        key = ["_code", "REPORT_DATE"] + (["PREDICT_FINANCE_CODE"] if "PREDICT_FINANCE_CODE" in fc.columns else [])
        g = fc.groupby(key).NOTICE_DATE.nunique()
        rev = {"rows": len(fc), "stock_period_indicator_groups": int(len(g)),
               "groups_with_multiple_notice_dates": int((g > 1).sum()),
               "notice_time_has_clock": float((~fc.NOTICE_DATE.str.endswith("00:00:00")).mean()),
               "report_year_counts": fc.REPORT_DATE.str[:4].value_counts().sort_index().to_dict(),
               "predict_type_counts": fc.get("PREDICT_TYPE", pd.Series(dtype=str)).value_counts().head(15).to_dict(),
               "change_reason_nonempty": float(fc.get("CHANGE_REASON_EXPLAIN", pd.Series(dtype=str)).fillna("").str.len().gt(5).mean())}
        (OUT / "c3_eastmoney_forecast_quality.json").write_text(json.dumps(rev, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(rev, ensure_ascii=False, indent=1)[:2500])

    # AKShare wrappers: history depth checks (best effort; failures are recorded, not fatal)
    probes = {}
    try:
        import akshare as ak
        tests = {
            "stock_news_em": lambda: ak.stock_news_em(symbol="600004"),
            "stock_irm_cninfo": lambda: ak.stock_irm_cninfo(symbol="002594"),
            "stock_sns_sseinfo": lambda: ak.stock_sns_sseinfo(symbol="603786"),
            "stock_yjyg_em": lambda: ak.stock_yjyg_em(date="20151231"),
            "stock_info_global_cls": lambda: ak.stock_info_global_cls(symbol="全部"),
        }
        for nm, fn in tests.items():
            t = time.time()
            try:
                df = fn()
                dcols = [c for c in df.columns if any(k in str(c) for k in ("时间", "日期", "date", "Date"))]
                rng = None
                if dcols:
                    v = df[dcols[0]].astype(str)
                    rng = [v.min(), v.max()]
                probes[nm] = {"status": "OK", "rows": int(len(df)), "columns": [str(c) for c in df.columns][:20],
                              "date_col": dcols[:1], "date_range": rng, "sec": round(time.time() - t, 1)}
            except Exception as e:
                probes[nm] = {"status": "ERROR", "error": f"{type(e).__name__}: {str(e)[:200]}", "sec": round(time.time() - t, 1)}
    except Exception:
        probes["akshare_import"] = {"status": "ERROR", "error": traceback.format_exc()[-300:]}
    (OUT / "c3_akshare_text_probes.json").write_text(json.dumps(probes, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(probes, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()
