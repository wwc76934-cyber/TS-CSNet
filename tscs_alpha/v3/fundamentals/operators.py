"""Deterministic PIT financial statement merger, single-quarter operators & F0-F4 label builder (TS-T08-B2/B3).

Key scientific safeguards:
  1. Preserves TRUE first announcement date (`first_available_date`) and `revision_date` (`UPDATE_DATE`).
     Flags restated filings (`is_restated = revision_date > first_available_date + 30d`).
  2. Converts cumulative YTD income/cashflow statements strictly into independent single quarters
     (`Q1 = YTD_Q1`, `Q2 = YTD_H1 - YTD_Q1`, `Q3 = YTD_Q3 - YTD_H1`, `Q4 = YTD_FY - YTD_Q3`).
  3. Separates financial firms (`银行/保险/证券`) where gross margin / inventory turnover are N/A.
  4. Handles negative / near-zero base denominators via asset-scaled YoY earnings changes
     (`Delta_Profit / AvgAssets`) alongside bounded standard percentage growth.
  5. STRICTLY separates:
       - Task F0: Forecast-to-Actual (`Q_t`, same period as forecast)
       - Task F1: Next Independent Quarter (`Q_{t+1}`, ZERO overlap with `Q_t`)
       - Task F2: Future Two Independent Quarters (`Q_{t+1} + Q_{t+2}`, ZERO overlap with `Q_t`)
       - Task F3: Earnings Persistence (`Q_{t+1}` & `Q_{t+2}` sustained improvement)
       - Task F4: Downside Fundamental Risk (`Q_{t+1}` or `Q_{t+2}` loss / deterioration / cashflow shock)
     Every task attaches its EXACT `label_available_at` = true formal `first_available_date` of the
     terminal report quarter required to compute that label!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


FINANCIAL_ORG_KEYWORDS = ("银行", "保险", "证券", "金融", "信托")

QUARTER_NEXT_MAP = {
    "03-31": (0, "06-30"),
    "06-30": (0, "09-30"),
    "09-30": (0, "12-31"),
    "12-31": (1, "03-31"),
}

QUARTER_PREV_MAP = {
    "03-31": (-1, "12-31"),
    "06-30": (0, "03-31"),
    "09-30": (0, "06-30"),
    "12-31": (0, "09-30"),
}


def shift_quarter(report_period: str, n_quarters: int) -> Optional[str]:
    """Shift a YYYY-MM-DD quarter-end string by `n_quarters` (+1 = next quarter, -4 = YoY prior)."""
    s = str(report_period)[:10]
    if len(s) != 10 or s[5:] not in QUARTER_NEXT_MAP:
        return None
    yr = int(s[:4])
    mmdd = s[5:]
    step_map = QUARTER_NEXT_MAP if n_quarters >= 0 else QUARTER_PREV_MAP
    for _ in range(abs(int(n_quarters))):
        dy, mmdd = step_map[mmdd]
        yr += dy
    return f"{yr:04d}-{mmdd}"


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype(np.float64)


def _min_date_str(*series_list: pd.Series) -> pd.Series:
    """Elementwise earliest valid YYYY-MM-DD string across multiple date series."""
    df_d = pd.concat([s.astype(str).str[:10].replace({"nan": None, "None": None, "": None, "NaT": None}) for s in series_list], axis=1)
    # Lexicographical min works cleanly for YYYY-MM-DD
    out = pd.Series(index=df_d.index, dtype=object)
    for col in range(df_d.shape[1]):
        c = df_d.iloc[:, col]
        valid = c.notna() & c.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
        fill = valid & (out.isna() | (c < out))
        out = out.where(~fill, c)
    return out


def _max_date_str(*series_list: pd.Series) -> pd.Series:
    df_d = pd.concat([s.astype(str).str[:10].replace({"nan": None, "None": None, "": None, "NaT": None}) for s in series_list], axis=1)
    out = pd.Series(index=df_d.index, dtype=object)
    for col in range(df_d.shape[1]):
        c = df_d.iloc[:, col]
        valid = c.notna() & c.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
        fill = valid & (out.isna() | (c > out))
        out = out.where(~fill, c)
    return out


def merge_eastmoney_pit_statements(norm_dir: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Merge all 5 Eastmoney normalized PIT tables into a unified quarterly statement panel."""
    tables: Dict[str, pd.DataFrame] = {}
    cov_audit: Dict[str, Any] = {}
    for tk in ("cpd", "mainfinadata", "gincome", "gbalance", "gcashflow"):
        p = norm_dir / f"em_{tk}_2009_2026.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["stock_code"] = df["stock_code"].astype(str).str.zfill(6)
            df["report_period"] = df["report_period"].astype(str).str[:10]
            # Keep only standard quarter ends
            df = df[df["report_period"].str[5:].isin(["03-31", "06-30", "09-30", "12-31"])].copy()
            df = df.sort_values(["stock_code", "report_period"]).drop_duplicates(["stock_code", "report_period"], keep="last")
            nd = df["NOTICE_DATE"].astype(str).str[:10] if "NOTICE_DATE" in df.columns else pd.Series("", index=df.index)
            ud = df["UPDATE_DATE"].astype(str).str[:10] if "UPDATE_DATE" in df.columns else pd.Series("", index=df.index)
            dt_n = pd.to_datetime(nd, errors="coerce")
            dt_u = pd.to_datetime(ud, errors="coerce")
            rest = (dt_n.notna() & dt_u.notna() & ((dt_u - dt_n).dt.days > 30))
            tables[tk] = df
            cov_audit[tk] = {
                "rows": int(len(df)),
                "stocks": int(df["stock_code"].nunique()),
                "min_period": str(df["report_period"].min()) if len(df) else "",
                "max_period": str(df["report_period"].max()) if len(df) else "",
                "valid_notice_date_pct": round(100.0 * float(nd.str.match(r"^\d{4}-\d{2}-\d{2}$").mean()), 2) if len(df) else 0.0,
                "restated_pct": round(100.0 * float(rest.mean()), 2) if len(df) else 0.0,
            }

    if not tables:
        raise FileNotFoundError(f"No Eastmoney normalized fundamental parquets found in {norm_dir}")

    # Build master key index (stock_code, report_period) across ALL available tables
    keys = pd.concat([d[["stock_code", "report_period"]] for d in tables.values()], ignore_index=True)
    master = keys.drop_duplicates(["stock_code", "report_period"]).sort_values(["stock_code", "report_period"]).reset_index(drop=True)

    # Prefix-merge each table cleanly
    for tk, df in tables.items():
        keep_cols = [c for c in df.columns if c not in ("stock_code", "report_period")]
        sub = df[["stock_code", "report_period"] + keep_cols].rename(columns={c: f"{tk}__{c}" for c in keep_cols})
        master = master.merge(sub, on=["stock_code", "report_period"], how="left")

    def _coalesce_num(candidates: List[str]) -> pd.Series:
        out = pd.Series(np.nan, index=master.index, dtype=np.float64)
        for col in candidates:
            if col in master.columns:
                vals = _to_num(master[col])
                out = out.where(out.notna(), vals)
        return out

    # True PIT announcement date: earliest valid NOTICE_DATE across all tables (with cpd EITIME fallback)
    notice_cols = [master[f"{tk}__NOTICE_DATE"] for tk in tables if f"{tk}__NOTICE_DATE" in master.columns]
    if "cpd__EITIME" in master.columns:
        notice_cols.append(master["cpd__EITIME"].astype(str).str[:10])
    rev_cols = [master[f"{tk}__UPDATE_DATE"] for tk in tables if f"{tk}__UPDATE_DATE" in master.columns]

    first_avail = _min_date_str(*notice_cols)
    rev_date = _max_date_str(*rev_cols) if rev_cols else pd.Series(None, index=master.index, dtype=object)

    # Guard against impossible notice_date < report_period (bad upstream row)
    bad_dt = first_avail.notna() & (first_avail < master["report_period"])
    first_avail = first_avail.where(~bad_dt, None)

    dt_first = pd.to_datetime(first_avail, errors="coerce")
    dt_rev = pd.to_datetime(rev_date, errors="coerce")
    is_restated = (dt_first.notna() & dt_rev.notna() & ((dt_rev - dt_first).dt.days > 30))

    # Financial firm identification
    org_type = master.get("mainfinadata__ORG_TYPE", pd.Series("", index=master.index)).fillna("").astype(str)
    is_fin = org_type.apply(lambda s: any(kw in s for kw in FINANCIAL_ORG_KEYWORDS))

    # Security ID
    sec_id = master["stock_code"].apply(lambda c: f"sh.{c}" if c.startswith(("6", "9")) else f"sz.{c}")

    # Unified cumulative statement fields (RMB Yuan!)
    unified = pd.DataFrame({
        "security_id": sec_id,
        "stock_code": master["stock_code"],
        "report_period": master["report_period"],
        "quarter_mmdd": master["report_period"].str[5:],
        "fiscal_year": master["report_period"].str[:4].astype(int),
        "first_available_date": first_avail,
        "revision_date": rev_date,
        "is_restated": is_restated.astype(bool),
        "org_type": org_type,
        "is_financial_firm": is_fin.astype(bool),
        # Cumulative YTD flow items (RMB)
        "cum_revenue": _coalesce_num(["gincome__TOTAL_OPERATE_INCOME", "gincome__OPERATE_INCOME", "mainfinadata__TOTALOPERATEREVE", "cpd__TOTAL_OPERATE_INCOME"]),
        "cum_operate_cost": _coalesce_num(["gincome__OPERATE_COST", "gincome__TOTAL_OPERATE_COST"]),
        "cum_operate_profit": _coalesce_num(["gincome__OPERATE_PROFIT", "mainfinadata__OPERATE_PROFIT_PK"]),
        "cum_total_profit": _coalesce_num(["gincome__TOTAL_PROFIT"]),
        "cum_parent_np": _coalesce_num(["gincome__PARENT_NETPROFIT", "mainfinadata__PARENTNETPROFIT", "cpd__PARENT_NETPROFIT"]),
        "cum_deduct_np": _coalesce_num(["gincome__DEDUCT_PARENT_NETPROFIT", "mainfinadata__KCFJCXSYJLR"]),
        "cum_ocf": _coalesce_num(["gcashflow__NETCASH_OPERATE", "mainfinadata__NETCASH_OPERATE_PK"]),
        "cum_rd_expense": _coalesce_num(["gincome__RESEARCH_EXPENSE", "mainfinadata__RDEXPEND"]),
        "cum_finance_expense": _coalesce_num(["gincome__FINANCE_EXPENSE"]),
        "cum_asset_impair": _coalesce_num(["gincome__ASSET_IMPAIRMENT_LOSS", "gincome__ASSET_IMPAIRMENT_INCOME"]),
        "cum_credit_impair": _coalesce_num(["gincome__CREDIT_IMPAIRMENT_LOSS", "gincome__CREDIT_IMPAIRMENT_INCOME"]),
        # Point-in-time balance sheet items (RMB)
        "total_assets": _coalesce_num(["gbalance__TOTAL_ASSETS", "mainfinadata__TOTAL_ASSETS_PK"]),
        "parent_equity": _coalesce_num(["gbalance__TOTAL_PARENT_EQUITY", "gbalance__TOTAL_EQUITY", "mainfinadata__TOTAL_EQUITY_PK"]),
        "accounts_rece": _coalesce_num(["gbalance__ACCOUNTS_RECE", "gbalance__NOTE_ACCOUNTS_RECE"]),
        "inventory": _coalesce_num(["gbalance__INVENTORY"]),
        # Reported ratios (useful cross-check & bank coverage)
        "reported_roe_wt": _coalesce_num(["mainfinadata__ROEJQ", "cpd__WEIGHTAVG_ROE"]),
        "reported_roe_deduct": _coalesce_num(["mainfinadata__ROEKCJQ"]),
        "reported_gross_margin": _coalesce_num(["mainfinadata__XSMLL", "cpd__XSMLL"]),
        "reported_net_margin": _coalesce_num(["mainfinadata__XSJLL"]),
        "reported_ar_turnover": _coalesce_num(["mainfinadata__YSZKZZL"]),
        "reported_inv_turnover": _coalesce_num(["mainfinadata__CHZZL"]),
    })

    # Fallback: if cum_deduct_np missing for banks/early years, keep NaN in cum_deduct_np_strict,
    # and create cum_core_np = coalesce(cum_deduct_np, cum_parent_np) so coverage is tracked transparently!
    unified["cum_core_np"] = unified["cum_deduct_np"].where(unified["cum_deduct_np"].notna(), unified["cum_parent_np"])
    unified["cum_gross_profit"] = np.where(
        (~unified["is_financial_firm"]) & unified["cum_revenue"].notna() & unified["cum_operate_cost"].notna(),
        unified["cum_revenue"] - unified["cum_operate_cost"],
        np.nan,
    )
    unified["cum_non_recurring"] = np.where(
        unified["cum_parent_np"].notna() & unified["cum_deduct_np"].notna(),
        unified["cum_parent_np"] - unified["cum_deduct_np"],
        np.nan,
    )

    cov_audit["unified_master"] = {
        "rows": int(len(unified)),
        "stocks": int(unified["stock_code"].nunique()),
        "financial_firm_rows": int(unified["is_financial_firm"].sum()),
        "valid_first_available_date_pct": round(100.0 * float(unified["first_available_date"].notna().mean()), 2),
        "restated_rows_pct": round(100.0 * float(unified["is_restated"].mean()), 2),
        "has_parent_np_pct": round(100.0 * float(unified["cum_parent_np"].notna().mean()), 2),
        "has_deduct_np_pct": round(100.0 * float(unified["cum_deduct_np"].notna().mean()), 2),
        "has_ocf_pct": round(100.0 * float(unified["cum_ocf"].notna().mean()), 2),
        "has_total_assets_pct": round(100.0 * float(unified["total_assets"].notna().mean()), 2),
    }
    return unified, cov_audit


def compute_pit_financial_operators(unified: pd.DataFrame) -> pd.DataFrame:
    """Compute exact single-quarter flows, TTM sums, average assets/equity & YoY operating operators."""
    df = unified.sort_values(["stock_code", "report_period"]).copy().reset_index(drop=True)

    # Index lookup by (stock_code, report_period) for exact calendar-quarter arithmetic (NEVER shift(1) blindly!)
    key_idx = pd.MultiIndex.from_arrays([df["stock_code"], df["report_period"]])
    df_idx = df.set_index(key_idx)

    prev_q = df["report_period"].map(lambda s: shift_quarter(s, -1))
    prev_4q = df["report_period"].map(lambda s: shift_quarter(s, -4))
    prev_yr_fy = (df["fiscal_year"] - 1).astype(str) + "-12-31"

    def _lookup(col: str, target_periods: pd.Series) -> np.ndarray:
        lk = pd.MultiIndex.from_arrays([df["stock_code"], target_periods])
        return df_idx[col].reindex(lk).to_numpy(dtype=np.float64)

    # 1. Exact cumulative -> single-quarter conversion
    flow_cols = [
        ("cum_revenue", "sq_revenue"),
        ("cum_gross_profit", "sq_gross_profit"),
        ("cum_operate_profit", "sq_operate_profit"),
        ("cum_parent_np", "sq_parent_np"),
        ("cum_deduct_np", "sq_deduct_np"),
        ("cum_core_np", "sq_core_np"),
        ("cum_ocf", "sq_ocf"),
        ("cum_non_recurring", "sq_non_recurring"),
    ]
    is_q1 = (df["quarter_mmdd"] == "03-31").to_numpy()
    for cum_c, sq_c in flow_cols:
        cur = df[cum_c].to_numpy(dtype=np.float64)
        prev = _lookup(cum_c, prev_q)
        df[sq_c] = np.where(is_q1, cur, cur - prev)

    # Re-index after adding single-quarter columns so TTM & YoY lookups are exact
    df_idx2 = df.set_index(key_idx)
    def _lookup2(col: str, target_periods: pd.Series) -> np.ndarray:
        lk = pd.MultiIndex.from_arrays([df["stock_code"], target_periods])
        return df_idx2[col].reindex(lk).to_numpy(dtype=np.float64)

    # 2. Exact TTM (cum_current + cum_prev_FY - cum_prev_same_quarter; for Q4, TTM = cum_FY!)
    is_q4 = (df["quarter_mmdd"] == "12-31").to_numpy()
    for cum_c, ttm_c in [
        ("cum_revenue", "ttm_revenue"),
        ("cum_operate_profit", "ttm_operate_profit"),
        ("cum_parent_np", "ttm_parent_np"),
        ("cum_deduct_np", "ttm_deduct_np"),
        ("cum_core_np", "ttm_core_np"),
        ("cum_ocf", "ttm_ocf"),
    ]:
        cur = df[cum_c].to_numpy(dtype=np.float64)
        fy_prev = _lookup2(cum_c, prev_yr_fy)
        yoy_prev = _lookup2(cum_c, prev_4q)
        df[ttm_c] = np.where(is_q4, cur, cur + fy_prev - yoy_prev)

    # 3. Average Assets & Average Equity (current + 4Q prior) / 2, guarded against <= 0
    ta_cur = df["total_assets"].to_numpy(dtype=np.float64)
    ta_yoy = _lookup2("total_assets", prev_4q)
    avg_assets = np.where(np.isfinite(ta_cur) & np.isfinite(ta_yoy), 0.5 * (ta_cur + ta_yoy), ta_cur)
    avg_assets = np.where(avg_assets > 1e6, avg_assets, np.nan)
    df["avg_assets"] = avg_assets

    eq_cur = df["parent_equity"].to_numpy(dtype=np.float64)
    eq_yoy = _lookup2("parent_equity", prev_4q)
    avg_eq = np.where(np.isfinite(eq_cur) & np.isfinite(eq_yoy), 0.5 * (eq_cur + eq_yoy), eq_cur)
    avg_eq = np.where(avg_eq > 1e6, avg_eq, np.nan)
    df["avg_equity"] = avg_eq

    # 4. Single-quarter operating ratios & YoY changes (ZERO negative-denominator blowups!)
    is_fin = df["is_financial_firm"].to_numpy(dtype=bool)
    sq_rev = df["sq_revenue"].to_numpy(dtype=np.float64)
    sq_rev_yoy_base = _lookup2("sq_revenue", prev_4q)
    df["sq_rev_yoy"] = np.where(
        np.isfinite(sq_rev) & np.isfinite(sq_rev_yoy_base) & (sq_rev_yoy_base > 1e6),
        np.clip((sq_rev - sq_rev_yoy_base) / sq_rev_yoy_base, -1.0, 3.0),
        np.nan,
    )

    # Cumulative parent net profit YoY (needed for Task F0 Forecast-to-Actual exact comparison!)
    cnp = df["cum_parent_np"].to_numpy(dtype=np.float64)
    cnp_prev = _lookup2("cum_parent_np", prev_4q)
    df["cum_parent_np_yoy"] = np.where(
        np.isfinite(cnp) & np.isfinite(cnp_prev) & (np.abs(cnp_prev) > 1e6),
        np.clip((cnp - cnp_prev) / np.abs(cnp_prev), -5.0, 10.0),
        np.nan,
    )
    cdnp = df["cum_deduct_np"].to_numpy(dtype=np.float64)
    cdnp_prev = _lookup2("cum_deduct_np", prev_4q)
    df["cum_deduct_np_yoy"] = np.where(
        np.isfinite(cdnp) & np.isfinite(cdnp_prev) & (np.abs(cdnp_prev) > 1e6),
        np.clip((cdnp - cdnp_prev) / np.abs(cdnp_prev), -5.0, 10.0),
        np.nan,
    )

    # Asset-scaled single-quarter YoY earnings changes (robust to loss-making & near-zero bases!)
    for sq_col, out_scaled, out_pct in [
        ("sq_core_np", "sq_core_np_yoy_scaled", "sq_core_np_yoy_pct"),
        ("sq_deduct_np", "sq_deduct_np_yoy_scaled", "sq_deduct_np_yoy_pct"),
        ("sq_operate_profit", "sq_op_profit_yoy_scaled", "sq_op_profit_yoy_pct"),
    ]:
        cur = df[sq_col].to_numpy(dtype=np.float64)
        prv = _lookup2(sq_col, prev_4q)
        df[out_scaled] = np.where(
            np.isfinite(cur) & np.isfinite(prv) & np.isfinite(avg_assets),
            np.clip((cur - prv) / avg_assets, -0.25, 0.25),
            np.nan,
        )
        df[out_pct] = np.where(
            np.isfinite(cur) & np.isfinite(prv) & (np.abs(prv) > 1e6),
            np.clip((cur - prv) / np.abs(prv), -3.0, 5.0),
            np.nan,
        )

    # Single-quarter Gross Margin & Operating Margin YoY change (non-financial only for GM)
    sq_gm = np.where((~is_fin) & np.isfinite(sq_rev) & (sq_rev > 1e6), df["sq_gross_profit"].to_numpy() / sq_rev, np.nan)
    sq_om = np.where(np.isfinite(sq_rev) & (sq_rev > 1e6), df["sq_operate_profit"].to_numpy() / sq_rev, np.nan)
    df["sq_gross_margin"] = np.clip(sq_gm, -1.0, 1.0)
    df["sq_op_margin"] = np.clip(sq_om, -2.0, 2.0)

    sq_roe = np.where(np.isfinite(avg_eq), df["sq_parent_np"].to_numpy() / avg_eq, np.nan)
    sq_roa = np.where(np.isfinite(avg_assets), df["sq_core_np"].to_numpy() / avg_assets, np.nan)
    df["sq_roe"] = np.clip(sq_roe, -0.50, 0.50)
    df["sq_roa"] = np.clip(sq_roa, -0.25, 0.25)

    # TTM ratios & quality
    df["ttm_roe"] = np.clip(np.where(np.isfinite(avg_eq), df["ttm_parent_np"].to_numpy() / avg_eq, np.nan), -1.0, 1.0)
    df["ttm_deduct_roe"] = np.clip(np.where(np.isfinite(avg_eq), df["ttm_core_np"].to_numpy() / avg_eq, np.nan), -1.0, 1.0)
    df["ttm_roa"] = np.clip(np.where(np.isfinite(avg_assets), df["ttm_core_np"].to_numpy() / avg_assets, np.nan), -0.50, 0.50)
    df["accruals_ttm"] = np.clip(
        np.where(np.isfinite(avg_assets), (df["ttm_parent_np"].to_numpy() - df["ttm_ocf"].to_numpy()) / avg_assets, np.nan),
        -0.50, 0.50,
    )
    df["ocf_to_assets_ttm"] = np.clip(np.where(np.isfinite(avg_assets), df["ttm_ocf"].to_numpy() / avg_assets, np.nan), -0.50, 0.50)
    df["ocf_to_np_ttm"] = np.clip(
        np.where(
            np.isfinite(df["ttm_ocf"].to_numpy()) & np.isfinite(df["ttm_parent_np"].to_numpy()) & np.isfinite(avg_assets),
            df["ttm_ocf"].to_numpy() / np.maximum(np.abs(df["ttm_parent_np"].to_numpy()), 0.01 * avg_assets),
            np.nan,
        ),
        -5.0, 5.0,
    )
    df["non_recurring_share_sq"] = np.clip(
        np.where(
            np.isfinite(df["sq_non_recurring"].to_numpy()) & np.isfinite(avg_assets),
            df["sq_non_recurring"].to_numpy() / avg_assets,
            np.nan,
        ),
        -0.25, 0.25,
    )

    # Re-index once more for YoY changes of margins, ROE, AR/Inventory turnover
    df_idx3 = df.set_index(key_idx)
    def _lookup3(col: str, target_periods: pd.Series) -> np.ndarray:
        lk = pd.MultiIndex.from_arrays([df["stock_code"], target_periods])
        return df_idx3[col].reindex(lk).to_numpy(dtype=np.float64)

    df["sq_gm_yoy_chg"] = np.clip(df["sq_gross_margin"].to_numpy() - _lookup3("sq_gross_margin", prev_4q), -0.50, 0.50)
    df["sq_om_yoy_chg"] = np.clip(df["sq_op_margin"].to_numpy() - _lookup3("sq_op_margin", prev_4q), -0.80, 0.80)
    df["sq_roe_yoy_chg"] = np.clip(df["sq_roe"].to_numpy() - _lookup3("sq_roe", prev_4q), -0.50, 0.50)
    df["sq_roa_yoy_chg"] = np.clip(df["sq_roa"].to_numpy() - _lookup3("sq_roa", prev_4q), -0.25, 0.25)
    df["ttm_roe_yoy_chg"] = np.clip(df["ttm_roe"].to_numpy() - _lookup3("ttm_roe", prev_4q), -0.60, 0.60)
    df["ar_turn_yoy_chg"] = np.where(
        ~is_fin,
        np.clip(df["reported_ar_turnover"].to_numpy() - _lookup3("reported_ar_turnover", prev_4q), -20.0, 20.0),
        np.nan,
    )
    df["inv_turn_yoy_chg"] = np.where(
        ~is_fin,
        np.clip(df["reported_inv_turnover"].to_numpy() - _lookup3("reported_inv_turnover", prev_4q), -20.0, 20.0),
        np.nan,
    )
    return df


def build_event_pit_fundamental_dataset(
    events_df: pd.DataFrame,
    fin_df: pd.DataFrame,
) -> pd.DataFrame:
    """Attach strictly causal historical PIT financials AND independent F0-F4 target labels to forecast events.

    `events_df` must contain: `stock_code` (or `code`), `report_period`, `notice` (pub_date YYYY-MM-DD).
    Every target task gets its exact `label_available_at_f{0,1,2,3,4}` = true formal `first_available_date`.
    """
    ev = events_df.copy()
    if "stock_code" not in ev.columns:
        ev["stock_code"] = ev["code"].astype(str).str.zfill(6)
    else:
        ev["stock_code"] = ev["stock_code"].astype(str).str.zfill(6)
    ev["report_period"] = ev["report_period"].astype(str).str[:10]
    ev["pub_date"] = ev["notice"].astype(str).str[:10] if "notice" in ev.columns else ev["pub_date"].astype(str).str[:10]

    # Fast lookup dict: (stock_code, report_period) -> row dict
    fin_clean = fin_df.dropna(subset=["first_available_date"]).copy()
    fin_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in fin_clean.to_dict(orient="records"):
        fin_lookup[(r["stock_code"], r["report_period"])] = r

    # Per-stock sorted list by (first_available_date, report_period) for strictly causal historical lookup
    fin_by_stock: Dict[str, Tuple[List[str], List[Dict[str, Any]]]] = {}
    for code, grp in fin_clean.sort_values(["first_available_date", "report_period"]).groupby("stock_code"):
        recs = grp.to_dict(orient="records")
        dates = [r["first_available_date"] for r in recs]
        fin_by_stock[str(code)] = (dates, recs)

    out_rows: List[Dict[str, Any]] = []
    import bisect

    for row in ev.itertuples(index=False):
        c6 = str(row.stock_code)
        rp = str(row.report_period)
        pub = str(row.pub_date)
        amp004 = float(getattr(row, "amp_004", np.nan)) if pd.notna(getattr(row, "amp_004", np.nan)) else np.nan

        rec: Dict[str, Any] = {}

        # 1. Strictly causal historical PIT financials: latest report with first_available_date < pub_date!
        hist = fin_by_stock.get(c6)
        hist_r: Optional[Dict[str, Any]] = None
        if hist is not None:
            dates_l, recs_l = hist
            pos = bisect.bisect_left(dates_l, pub) - 1  # strict '< pub'
            if pos >= 0:
                hist_r = recs_l[pos]
                # Compute trailing 4-quarter profit volatility strictly from prior available quarters!
                past_roas = [x["sq_roa"] for x in recs_l[max(0, pos - 7) : pos + 1] if np.isfinite(x.get("sq_roa", np.nan))]
                rec["hist_roa_vol_8q"] = float(np.std(past_roas)) if len(past_roas) >= 3 else np.nan
            else:
                rec["hist_roa_vol_8q"] = np.nan
        else:
            rec["hist_roa_vol_8q"] = np.nan

        if hist_r is not None:
            rec["hist_fin_report_period"] = hist_r["report_period"]
            rec["hist_fin_available_at"] = hist_r["first_available_date"]
            rec["hist_fin_is_restated"] = bool(hist_r["is_restated"])
            rec["is_financial_firm"] = bool(hist_r["is_financial_firm"])
            for col in (
                "ttm_roe", "ttm_deduct_roe", "ttm_roa", "ttm_roe_yoy_chg",
                "sq_core_np_yoy_scaled", "sq_op_profit_yoy_scaled", "sq_rev_yoy",
                "sq_gross_margin", "sq_gm_yoy_chg", "sq_op_margin", "sq_om_yoy_chg",
                "accruals_ttm", "ocf_to_assets_ttm", "ocf_to_np_ttm",
                "non_recurring_share_sq", "ar_turn_yoy_chg", "inv_turn_yoy_chg",
            ):
                rec[f"hist_{col}"] = hist_r.get(col, np.nan)
        else:
            rec["hist_fin_report_period"] = None
            rec["hist_fin_available_at"] = None
            rec["hist_fin_is_restated"] = False
            rec["is_financial_firm"] = False
            for col in (
                "ttm_roe", "ttm_deduct_roe", "ttm_roa", "ttm_roe_yoy_chg",
                "sq_core_np_yoy_scaled", "sq_op_profit_yoy_scaled", "sq_rev_yoy",
                "sq_gross_margin", "sq_gm_yoy_chg", "sq_op_margin", "sq_om_yoy_chg",
                "accruals_ttm", "ocf_to_assets_ttm", "ocf_to_np_ttm",
                "non_recurring_share_sq", "ar_turn_yoy_chg", "inv_turn_yoy_chg",
            ):
                rec[f"hist_{col}"] = np.nan

        # 2. Task F0: Forecast-to-Actual (exact forecasted report_period Q_t)
        r_f0 = fin_lookup.get((c6, rp))
        if r_f0 is not None and r_f0["first_available_date"] >= pub:
            rec["f0_report_period"] = rp
            rec["label_available_at_f0"] = r_f0["first_available_date"]
            rec["f0_is_restated"] = bool(r_f0["is_restated"])
            rec["f0_actual_cum_np_yoy"] = r_f0["cum_parent_np_yoy"]
            rec["f0_actual_sq_core_yoy_scaled"] = r_f0["sq_core_np_yoy_scaled"]
            rec["f0_realization_error"] = (
                float(np.clip(r_f0["cum_parent_np_yoy"] - amp004 / 100.0, -3.0, 3.0))
                if (np.isfinite(r_f0["cum_parent_np_yoy"]) and np.isfinite(amp004)) else np.nan
            )
        else:
            rec["f0_report_period"] = rp
            rec["label_available_at_f0"] = None
            rec["f0_is_restated"] = False
            rec["f0_actual_cum_np_yoy"] = np.nan
            rec["f0_actual_sq_core_yoy_scaled"] = np.nan
            rec["f0_realization_error"] = np.nan

        # 3. Task F1: Next Independent Quarter Q_{t+1} (STRICTLY zero overlap with Q_t!)
        q1 = shift_quarter(rp, 1)
        r_q1 = fin_lookup.get((c6, q1)) if q1 else None
        if r_q1 is not None and r_q1["first_available_date"] > pub:
            rec["f1_report_period"] = q1
            rec["label_available_at_f1"] = r_q1["first_available_date"]
            rec["f1_is_restated"] = bool(r_q1["is_restated"])
            rec["f1_deduct_np_yoy_scaled"] = r_q1["sq_core_np_yoy_scaled"]
            rec["f1_deduct_strict_yoy_scaled"] = r_q1["sq_deduct_np_yoy_scaled"]
            rec["f1_op_profit_yoy_scaled"] = r_q1["sq_op_profit_yoy_scaled"]
            rec["f1_rev_yoy"] = r_q1["sq_rev_yoy"]
            rec["f1_gm_yoy_chg"] = r_q1["sq_gm_yoy_chg"]
            rec["f1_sq_roe_yoy_chg"] = r_q1["sq_roe_yoy_chg"]
            rec["f1_ocf_to_assets"] = r_q1["ocf_to_assets_ttm"]
        else:
            rec["f1_report_period"] = q1
            rec["label_available_at_f1"] = None
            rec["f1_is_restated"] = False
            for c in ("f1_deduct_np_yoy_scaled", "f1_deduct_strict_yoy_scaled", "f1_op_profit_yoy_scaled",
                      "f1_rev_yoy", "f1_gm_yoy_chg", "f1_sq_roe_yoy_chg", "f1_ocf_to_assets"):
                rec[c] = np.nan

        # 4. Task F2 / F3 / F4: Future Two Independent Quarters (Q_{t+1} + Q_{t+2}, ZERO overlap with Q_t!)
        q2 = shift_quarter(rp, 2)
        r_q2 = fin_lookup.get((c6, q2)) if q2 else None
        q1_py = shift_quarter(q1, -4) if q1 else None
        q2_py = shift_quarter(q2, -4) if q2 else None
        r_q1_py = fin_lookup.get((c6, q1_py)) if q1_py else None
        r_q2_py = fin_lookup.get((c6, q2_py)) if q2_py else None

        if r_q1 is not None and r_q2 is not None and r_q2["first_available_date"] > pub:
            avail_f2 = max(r_q1["first_available_date"], r_q2["first_available_date"])
            rec["f2_report_period"] = q2
            rec["label_available_at_f2"] = avail_f2
            rec["f2_is_restated"] = bool(r_q1["is_restated"] or r_q2["is_restated"])

            # True 2-quarter independent sum YoY scaled by AvgAssets (ZERO Q_t overlap!)
            aa = r_q2["avg_assets"] if np.isfinite(r_q2.get("avg_assets", np.nan)) else r_q1.get("avg_assets", np.nan)
            if r_q1_py is not None and r_q2_py is not None and np.isfinite(aa) and aa > 1e6:
                cur2_np = r_q1["sq_core_np"] + r_q2["sq_core_np"]
                prv2_np = r_q1_py["sq_core_np"] + r_q2_py["sq_core_np"]
                rec["f2_deduct_np_yoy_scaled"] = float(np.clip((cur2_np - prv2_np) / aa, -0.40, 0.40)) if (np.isfinite(cur2_np) and np.isfinite(prv2_np)) else np.nan

                cur2_op = r_q1["sq_operate_profit"] + r_q2["sq_operate_profit"]
                prv2_op = r_q1_py["sq_operate_profit"] + r_q2_py["sq_operate_profit"]
                rec["f2_op_profit_yoy_scaled"] = float(np.clip((cur2_op - prv2_op) / aa, -0.40, 0.40)) if (np.isfinite(cur2_op) and np.isfinite(prv2_op)) else np.nan

                cur2_rv = r_q1["sq_revenue"] + r_q2["sq_revenue"]
                prv2_rv = r_q1_py["sq_revenue"] + r_q2_py["sq_revenue"]
                rec["f2_rev_yoy"] = float(np.clip((cur2_rv - prv2_rv) / prv2_rv, -1.0, 3.0)) if (np.isfinite(cur2_rv) and np.isfinite(prv2_rv) and prv2_rv > 1e6) else np.nan
            else:
                rec["f2_deduct_np_yoy_scaled"] = np.nan
                rec["f2_op_profit_yoy_scaled"] = np.nan
                rec["f2_rev_yoy"] = np.nan

            # F2 quality: average accruals & OCF/assets across Q1..Q2
            rec["f2_accruals_ttm"] = r_q2["accruals_ttm"]
            rec["f2_ocf_to_np"] = r_q2["ocf_to_np_ttm"]
            rec["f2_gm_yoy_chg"] = float(np.nanmean([r_q1["sq_gm_yoy_chg"], r_q2["sq_gm_yoy_chg"]])) if (np.isfinite(r_q1["sq_gm_yoy_chg"]) or np.isfinite(r_q2["sq_gm_yoy_chg"])) else np.nan

            # F3 Earnings Persistence: sustained improvement across BOTH Q_{t+1} AND Q_{t+2}
            g1 = r_q1["sq_core_np_yoy_scaled"]
            g2 = r_q2["sq_core_np_yoy_scaled"]
            if np.isfinite(g1) and np.isfinite(g2):
                rec["f3_persist_cont"] = float(0.5 * (g1 + g2))
                rec["f3_persist_binary"] = float(1.0 if (g1 > 0.0 and g2 > 0.0) else 0.0)
            else:
                rec["f3_persist_cont"] = np.nan
                rec["f3_persist_binary"] = np.nan
            rec["label_available_at_f3"] = avail_f2

            # F4 Downside Fundamental Risk: single-quarter loss OR >= 2% assets 2Q profit drop OR sharp negative OCF
            loss_flag = (np.isfinite(r_q1["sq_core_np"]) and r_q1["sq_core_np"] < 0) or (np.isfinite(r_q2["sq_core_np"]) and r_q2["sq_core_np"] < 0)
            drop_flag = np.isfinite(rec["f2_deduct_np_yoy_scaled"]) and (rec["f2_deduct_np_yoy_scaled"] <= -0.02)
            ocf_flag = np.isfinite(r_q2["ocf_to_assets_ttm"]) and (r_q2["ocf_to_assets_ttm"] <= -0.05)
            has_any_f4 = np.isfinite(r_q1["sq_core_np"]) or np.isfinite(r_q2["sq_core_np"])
            rec["f4_downside_risk_binary"] = float(1.0 if (loss_flag or drop_flag or ocf_flag) else 0.0) if has_any_f4 else np.nan
            rec["label_available_at_f4"] = avail_f2
        else:
            rec["f2_report_period"] = q2
            rec["label_available_at_f2"] = None
            rec["label_available_at_f3"] = None
            rec["label_available_at_f4"] = None
            rec["f2_is_restated"] = False
            for c in ("f2_deduct_np_yoy_scaled", "f2_op_profit_yoy_scaled", "f2_rev_yoy",
                      "f2_accruals_ttm", "f2_ocf_to_np", "f2_gm_yoy_chg",
                      "f3_persist_cont", "f3_persist_binary", "f4_downside_risk_binary"):
                rec[c] = np.nan

        out_rows.append(rec)

    add_df = pd.DataFrame(out_rows, index=ev.index)
    return pd.concat([ev, add_df], axis=1)
