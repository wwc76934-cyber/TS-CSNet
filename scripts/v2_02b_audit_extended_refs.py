"""Step V2-02b: Audit HFQ Dividend Fidelity, Calibrate Official Weight Proxies & Build 13y + Holdout2026 Panels."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from tscs_alpha.v2 import V2ResearchConfig, build_v2_panel


def normalize_code(raw_code: str) -> str:
    d = "".join(ch for ch in str(raw_code) if ch.isdigit()).zfill(6)
    if d.startswith(("6", "9", "5")):
        return f"sh.{d}"
    return f"sz.{d}"


def audit_hfq_dividends(ext_dir: Path, out_path: Path) -> Dict[str, object]:
    div_p = ext_dir / "reference" / "sample_dividends.parquet"
    df = pd.read_parquet(div_p).copy()
    diffs: List[float] = []
    rel_diffs: List[float] = []
    samples: List[Dict[str, object]] = []

    for code, grp in df.groupby("code"):
        code_s = str(code)
        rp = ext_dir / "bars_raw" / f"{code_s}.parquet"
        hp = ext_dir / "bars_hfq" / f"{code_s}.parquet"
        if not rp.exists() or not hp.exists():
            continue
        rdf = pd.read_parquet(rp, columns=["date", "close", "preclose", "tradestatus"]).copy()
        hdf = pd.read_parquet(hp, columns=["date", "close"]).copy()
        rdf["d"] = pd.to_datetime(rdf["date"]).dt.strftime("%Y-%m-%d")
        hdf["d"] = pd.to_datetime(hdf["date"]).dt.strftime("%Y-%m-%d")
        merged = rdf.merge(hdf, on="d", suffixes=("_raw", "_hfq")).sort_values("d").reset_index(drop=True)
        d_idx = {d: i for i, d in enumerate(merged["d"])}

        for _, row in grp.iterrows():
            ex_d = str(row.get("dividOperateDate", "")).strip()[:10]
            if ex_d not in d_idx:
                continue
            i = d_idx[ex_d]
            if i == 0:
                continue
            rc_t = float(merged.loc[i, "close_raw"])
            rc_prev = float(merged.loc[i - 1, "close_raw"])
            hc_t = float(merged.loc[i, "close_hfq"])
            hc_prev = float(merged.loc[i - 1, "close_hfq"])
            if not all(np.isfinite(x) and x > 0 for x in (rc_t, rc_prev, hc_t, hc_prev)):
                continue

            cash_div = pd.to_numeric(row.get("dividCashPsBeforeTax"), errors="coerce")
            cash_div = 0.0 if pd.isna(cash_div) else float(cash_div)
            stk_div = pd.to_numeric(row.get("dividStocksPs"), errors="coerce")
            stk_div = 0.0 if pd.isna(stk_div) else float(stk_div)
            res_div = pd.to_numeric(row.get("dividReserveToStockPs"), errors="coerce")
            res_div = 0.0 if pd.isna(res_div) else float(res_div)

            hfq_ret = hc_t / hc_prev - 1.0
            theo_ret = (rc_t * (1.0 + stk_div + res_div) + cash_div) / rc_prev - 1.0
            raw_drop_ret = rc_t / rc_prev - 1.0
            diff = abs(hfq_ret - theo_ret)
            diffs.append(diff)
            rel_diffs.append(abs(raw_drop_ret - theo_ret))
            if len(samples) < 12:
                samples.append({
                    "code": code_s,
                    "ex_date": ex_d,
                    "cash_ps": cash_div,
                    "split_ps": stk_div + res_div,
                    "raw_price_ret": round(raw_drop_ret, 6),
                    "hfq_ret": round(hfq_ret, 6),
                    "theoretical_tr_ret": round(theo_ret, 6),
                    "abs_diff": round(diff, 6),
                })

    arr = np.array(diffs, dtype=np.float64)
    out = {
        "events_evaluated": int(len(arr)),
        "mean_abs_ret_diff": float(arr.mean()) if len(arr) else float("nan"),
        "median_abs_ret_diff": float(np.median(arr)) if len(arr) else float("nan"),
        "max_abs_ret_diff": float(arr.max()) if len(arr) else float("nan"),
        "pct_within_5bp": float((arr <= 5e-4).mean()) if len(arr) else float("nan"),
        "pct_within_20bp": float((arr <= 2e-3).mean()) if len(arr) else float("nan"),
        "mean_unadjusted_drop_gap": float(np.mean(rel_diffs)) if rel_diffs else float("nan"),
        "samples": samples,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def _cap_and_renorm(w: np.ndarray, cap: float = 0.02) -> np.ndarray:
    w = w / (w.sum() + 1e-12)
    for _ in range(20):
        over = w > cap
        if not np.any(over):
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        under = ~over
        w[under] = w[under] + excess * (w[under] / (w[under].sum() + 1e-12))
    return w / (w.sum() + 1e-12)


def calibrate_weight_proxies(ext_dir: Path, holdout_dir: Path, out_path: Path) -> Dict[str, object]:
    wt_p = ext_dir / "reference" / "csindex_latest_weights.parquet"
    wdf = pd.read_parquet(wt_p).copy()
    wdf["code"] = wdf["成分券代码"].astype(str).map(normalize_code)
    wdf["w_official"] = pd.to_numeric(wdf["权重"], errors="coerce") / 100.0
    w_date = str(pd.to_datetime(wdf["日期"].iloc[0]).strftime("%Y-%m-%d"))

    fmv_vals = []
    for c in wdf["code"]:
        vp = holdout_dir / "valuations" / f"{c}.parquet"
        val = np.nan
        if vp.exists():
            vdf = pd.read_parquet(vp, columns=["date", "float_mv"])
            vdf["d"] = pd.to_datetime(vdf["date"]).dt.strftime("%Y-%m-%d")
            sub = vdf[vdf["d"] <= w_date]["float_mv"].dropna()
            if not sub.empty:
                val = float(sub.iloc[-1])
        fmv_vals.append(val)

    fmv = np.array(fmv_vals, dtype=np.float64)
    med = np.nanmedian(fmv)
    fmv = np.where(np.isfinite(fmv) & (fmv > 0), fmv, med)
    w_off = wdf["w_official"].to_numpy(dtype=np.float64)
    w_off = w_off / w_off.sum()

    log_mv = np.log(fmv)
    z_log_mv = (log_mv - log_mv.mean()) / (log_mv.std() + 1e-12)

    proxies = {
        "EqualWeight": np.full(len(fmv), 1.0 / len(fmv)),
        "Proxy_Legacy": np.exp(0.6 * np.clip(z_log_mv, -3.0, 3.0)),
        "Proxy_SqrtFloatMV": np.sqrt(fmv),
        "Proxy_RawFloatMV": fmv.copy(),
        "Proxy_CappedFloatMV_2pct": _cap_and_renorm(fmv.copy(), cap=0.02),
    }

    metrics = {}
    for name, raw_w in proxies.items():
        w = raw_w / (raw_w.sum() + 1e-12)
        p_corr = float(pearsonr(w, w_off).statistic)
        s_corr = float(spearmanr(w, w_off).statistic)
        active_share = float(0.5 * np.abs(w - w_off).sum())
        rmse_bps = float(np.sqrt(np.mean((w - w_off) ** 2)) * 10000.0)
        max_abs_bps = float(np.max(np.abs(w - w_off)) * 10000.0)
        metrics[name] = {
            "pearson_corr": round(p_corr, 4),
            "spearman_corr": round(s_corr, 4),
            "active_share_vs_official": round(active_share, 4),
            "rmse_bps": round(rmse_bps, 2),
            "max_abs_diff_bps": round(max_abs_bps, 2),
        }

    out = {
        "official_snapshot_date": w_date,
        "pit_historical": False,
        "constituents": int(len(w_off)),
        "official_hhi": float(np.sum(w_off ** 2)),
        "official_max_w": float(np.max(w_off)),
        "proxy_comparison": metrics,
        "disclosure": "CSIndex official snapshot is non-PIT latest weight only; used solely to calibrate base-weight proxy functional form, NOT as historical weights.",
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    t0 = time.time()
    ext_dir = PROJECT_ROOT / "data" / "v2_extended"
    holdout_dir = PROJECT_ROOT / "data" / "v2_holdout_2026"
    audit_dir = PROJECT_ROOT / "outputs" / "v2_research" / "t02_data_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    print("[T02b] Auditing HFQ dividend fidelity...")
    hfq_res = audit_hfq_dividends(ext_dir, audit_dir / "hfq_dividend_audit.json")
    print("  HFQ events:", hfq_res["events_evaluated"], "mean_diff:", f"{hfq_res['mean_abs_ret_diff']:.6f}", "within_5bp:", f"{hfq_res['pct_within_5bp']:.2%}")

    print("[T02b] Calibrating official weight proxies on 2026-11-30 CSIndex snapshot...")
    wt_res = calibrate_weight_proxies(ext_dir, holdout_dir, audit_dir / "weight_proxy_calibration.json")
    for k, v in wt_res["proxy_comparison"].items():
        print(f"  {k:26s}: corr={v['pearson_corr']:.4f}, spearman={v['spearman_corr']:.4f}, AS={v['active_share_vs_official']:.4f}, RMSE={v['rmse_bps']:.2f}bp")

    print("[T02b] Building 13-year extended panel (2009-2025)...")
    cfg_ext = V2ResearchConfig(
        version_tag="B-Extended-13y",
        source_data_dir=ext_dir,
        industry_map_path=ext_dir / "reference" / "industry_map_pit.parquet",
        cache_path=PROJECT_ROOT / "outputs" / "v2_research" / "b_extended" / "panel_extended_2009_2025.npz",
        output_dir=PROJECT_ROOT / "outputs" / "v2_research" / "b_extended",
        max_signal_date="2025-12-31",
        test_years=tuple(range(2013, 2026)),
        dev_years=tuple(range(2013, 2022)),
        confirm_years=(2022, 2023, 2024, 2025),
    )
    p_ext = build_v2_panel(cfg_ext, force_rebuild=True)
    print(f"  Extended panel built: K={len(p_ext.signal_dates)} weeks, D={len(p_ext.cal_dates)} days, S={len(p_ext.stock_codes)} stocks")

    print("[T02b] Building isolated 2026 holdout panel (2025 warmup .. 2026-12-08)...")
    cfg_h26 = V2ResearchConfig(
        version_tag="Holdout-2026",
        source_data_dir=holdout_dir,
        industry_map_path=ext_dir / "reference" / "industry_map_pit.parquet",
        cache_path=PROJECT_ROOT / "outputs" / "v2_research" / "holdout_2026" / "panel_holdout_2026.npz",
        output_dir=PROJECT_ROOT / "outputs" / "v2_research" / "holdout_2026",
        max_signal_date="2026-12-08",
        test_years=(2026,),
    )
    p_h26 = build_v2_panel(cfg_h26, force_rebuild=True)
    print(f"  Holdout 2026 panel built: K={len(p_h26.signal_dates)} weeks, D={len(p_h26.cal_dates)} days, S={len(p_h26.stock_codes)} stocks")
    print(f"[DONE] Finished T02b in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
