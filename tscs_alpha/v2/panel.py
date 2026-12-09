"""Clean PIT CSI 500 Panel Builder & Loader for TS-CSNet V2.0 (TS-T02 Fixes).

Fixes over legacy tscs_alpha/dataset.py:
  1. Strips non-trading weekend rows from calendar (e.g., 2014-06-01).
  2. Strict open-only tradability (NO EOD rvol > 0 check inside can_buy_open/can_sell_open).
  3. Accurate historical A-share price limits (sh.688 from 2019-07-22, sz.300/301 from 2020-08-24,
     5% ST on Main Board vs 20% on ChiNext post-2020-08-24 and STAR).
  4. Causal bounded forward-fill (limit=20) for valuations on short suspensions.
  5. Records signal-date eligibility (sig_eligible), PIT Shenwan L1 industry IDs, raw float_mv,
     trailing 20d average amount, and last active trading calendar index per stock.
  6. Writes immutable JSON manifest sidecar with config hash and git commit for cache validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import V2ResearchConfig


SCHEMA_VERSION = "v2_panel_20261209_r1"


@dataclass
class V2PanelData:
    # Weekly schedule arrays (K,)
    signal_dates: np.ndarray        # (K,) str 'YYYY-MM-DD'
    exec_dates: np.ndarray          # (K,) str 'YYYY-MM-DD'
    label_end_dates: np.ndarray     # (K,) str 'YYYY-MM-DD'
    signal_cal_idx: np.ndarray      # (K,) int32
    exec_cal_idx: np.ndarray        # (K,) int32
    label_end_cal_idx: np.ndarray   # (K,) int32 (-1 if unavailable)

    # Cross-sectional constituent & mask tensors (K, M)
    member_idx: np.ndarray          # (K, M) int32 (-1 pad)
    valid_mask: np.ndarray          # (K, M) bool active constituent with historical price (model visibility)
    sig_eligible: np.ndarray        # (K, M) bool active, non-ST, trading at signal_date t
    label_valid: np.ndarray         # (K, M) bool valid_mask & finite open-to-open horizon label

    # Cross-sectional feature & label tensors
    X_seq: np.ndarray               # (K, M, T, 6) float32
    X_stat: np.ndarray              # (K, M, 8) float32
    X_tab: np.ndarray               # (K, M, 26) float32
    y_raw: np.ndarray               # (K, M) float32
    y_norm: np.ndarray              # (K, M) float32
    y_rank: np.ndarray              # (K, M) float32

    # Additional PIT metadata for TS-T03..T05 (strictly <= signal_date)
    raw_float_mv: np.ndarray        # (K, M) float64
    trailing_amt_20d: np.ndarray    # (K, M) float64
    industry_id: np.ndarray         # (K, M) int16 (-1 unknown)
    industry_names: np.ndarray      # (U_ind,) str

    # Daily market arrays (D, S)
    cal_dates: np.ndarray           # (D,) str 'YYYY-MM-DD'
    stock_codes: np.ndarray         # (S,) str
    hfq_open: np.ndarray            # (D, S) float32
    hfq_close: np.ndarray           # (D, S) float32 (causal ffill for suspended MTM)
    can_buy_open: np.ndarray        # (D, S) bool (strictly open-observable)
    can_sell_open: np.ndarray       # (D, S) bool (strictly open-observable)
    last_active_cal_idx: np.ndarray # (S,) int32
    bench_h00905: np.ndarray        # (D,) float64
    bench_000905: np.ndarray        # (D,) float64


def _cs_winsor_zscore(arr: np.ndarray, valid: np.ndarray, q_lo: float = 0.01, q_hi: float = 0.99) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    mask = valid & np.isfinite(arr)
    if int(mask.sum()) < 5:
        return out
    vals = arr[mask].astype(np.float64)
    lo, hi = np.quantile(vals, [q_lo, q_hi])
    vals = np.clip(vals, lo, hi)
    mean = vals.mean()
    std = vals.std()
    if std < 1e-8:
        return out
    out[mask] = ((vals - mean) / std).astype(np.float32)
    return out


def _cs_rank_zscore(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float32)
    mask = valid & np.isfinite(arr)
    if int(mask.sum()) < 5:
        return out
    vals = arr[mask].astype(np.float64)
    ranks = pd.Series(vals).rank(method="average").to_numpy(dtype=np.float64)
    ranks = (ranks - ranks.mean()) / (ranks.std() + 1e-8)
    out[mask] = ranks.astype(np.float32)
    return out


def compute_board_price_limits(
    code: str,
    date_ints: np.ndarray,
    is_st: np.ndarray,
    accurate_board_limits: bool = True,
) -> np.ndarray:
    """Compute exact historical A-share price limit ratio per stock and date."""
    limits = np.full(len(date_ints), 0.10, dtype=np.float64)
    if not accurate_board_limits:
        if code.startswith("sh.688"):
            limits[:] = 0.20
        elif code.startswith(("sz.300", "sz.301")):
            limits[date_ints >= 20200824] = 0.20
        limits[is_st == 1] = 0.05
        return limits

    if code.startswith("sh.688"):
        limits[date_ints >= 20190722] = 0.20
        # STAR board ST stocks still follow 20% daily limit
        return limits

    if code.startswith(("sz.300", "sz.301")):
        reg_mask = date_ints >= 20200824
        limits[reg_mask] = 0.20
        # ChiNext ST stocks had 5% pre-reform, 20% post-2020-08-24 reform
        limits[(~reg_mask) & (is_st == 1)] = 0.05
        return limits

    if code.startswith(("bj.", "nq.")):
        limits[:] = 0.30
        return limits

    # Main Board / SME: ST is 5%
    limits[is_st == 1] = 0.05
    return limits


def _load_pit_industry_lookup(industry_map_path: Path) -> Dict[str, List[Tuple[str, str]]]:
    if not industry_map_path.exists():
        return {}
    df = pd.read_parquet(industry_map_path).copy()
    df["start_str"] = pd.to_datetime(df["start_date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values(["code", "start_str"])
    lookup: Dict[str, List[Tuple[str, str]]] = {}
    for code, grp in df.groupby("code"):
        entries = []
        for s_dt, ind in zip(grp["start_str"], grp["industry"]):
            clean = str(ind).split("_")[-1] if "_" in str(ind) else str(ind)
            entries.append((str(s_dt), clean))
        lookup[str(code)] = entries
    return lookup


def _lookup_industry(lookup: Dict[str, List[Tuple[str, str]]], code: str, date_str: str) -> str:
    entries = lookup.get(code)
    if not entries:
        return "其他/未知"
    res = "其他/未知"
    for s_dt, ind in entries:
        if s_dt <= date_str:
            res = ind
        else:
            break
    return res


def _git_commit_short(project_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _manifest_path_for(cache_path: Path) -> Path:
    return cache_path.with_name(f"{cache_path.stem}_manifest.json")


def build_v2_panel(cfg: V2ResearchConfig, force_rebuild: bool = False) -> V2PanelData:
    """Build or load validated V2PanelData with sidecar manifest verification."""
    manifest_p = _manifest_path_for(cfg.cache_path)
    if cfg.cache_path.exists() and manifest_p.exists() and not force_rebuild:
        try:
            meta = json.loads(manifest_p.read_text(encoding="utf-8"))
            if (
                meta.get("schema_version") == SCHEMA_VERSION
                and meta.get("config_hash") == cfg.config_hash()
            ):
                return load_v2_panel(cfg.cache_path)
        except Exception:
            pass

    raw_root = Path(cfg.source_data_dir)
    if not raw_root.exists():
        raise FileNotFoundError(f"Source data directory not found: {raw_root}")

    # 1. Load calendar (strip weekend non-trading rows if enabled)
    cal_df = pd.read_parquet(raw_root / "calendar.parquet")
    cal_ts = pd.to_datetime(cal_df["date"]).sort_values().drop_duplicates().reset_index(drop=True)
    if cfg.strip_weekend_calendar:
        cal_ts = cal_ts[cal_ts.dt.day_of_week < 5].reset_index(drop=True)
    cal_dates = cal_ts.dt.strftime("%Y-%m-%d").to_numpy(dtype="<U10")
    cal_date_ints = cal_ts.dt.strftime("%Y%m%d").astype(np.int64).to_numpy()
    date_to_idx: Dict[str, int] = {d: i for i, d in enumerate(cal_dates)}
    n_days = len(cal_dates)

    sched_df = pd.read_parquet(raw_root / "schedule.parquet").sort_values("signal_date").reset_index(drop=True)
    sched_sig = pd.to_datetime(sched_df["signal_date"]).dt.strftime("%Y-%m-%d").to_numpy(dtype="<U10")
    sched_exe = pd.to_datetime(sched_df["execution_date"]).dt.strftime("%Y-%m-%d").to_numpy(dtype="<U10")

    members_dir = raw_root / "members"
    keep_sched = [
        i for i in range(len(sched_sig))
        if sched_sig[i] in date_to_idx
        and sched_exe[i] in date_to_idx
        and sched_sig[i] <= cfg.max_signal_date
        and (members_dir / f"{sched_sig[i]}.parquet").exists()
    ]
    if not keep_sched:
        raise ValueError(f"No valid schedule dates matching members & calendar <= {cfg.max_signal_date}")

    signal_dates = sched_sig[keep_sched]
    exec_dates = sched_exe[keep_sched]
    signal_cal_idx = np.array([date_to_idx[d] for d in signal_dates], dtype=np.int32)
    exec_cal_idx = np.array([date_to_idx[d] for d in exec_dates], dtype=np.int32)
    n_sched = len(signal_dates)

    h0_df = pd.read_parquet(raw_root / "H00905.parquet")
    h0_df["d"] = pd.to_datetime(h0_df["date"]).dt.strftime("%Y-%m-%d")
    bench_h00905 = h0_df.drop_duplicates("d").set_index("d")["close"].reindex(cal_dates).ffill().to_numpy(dtype=np.float64)

    i0_df = pd.read_parquet(raw_root / "000905.parquet")
    i0_df["d"] = pd.to_datetime(i0_df["date"]).dt.strftime("%Y-%m-%d")
    bench_000905 = i0_df.drop_duplicates("d").set_index("d")["close"].reindex(cal_dates).ffill().to_numpy(dtype=np.float64)

    # 2. Load PIT weekly constituent snapshots
    member_lists: List[List[str]] = []
    all_codes_set: set[str] = set()
    for d in signal_dates:
        codes = pd.read_parquet(members_dir / f"{d}.parquet", columns=["code"])["code"].astype(str).unique().tolist()
        member_lists.append(codes)
        all_codes_set.update(codes)

    raw_dir = raw_root / "bars_raw"
    hfq_dir = raw_root / "bars_hfq"
    val_dir = raw_root / "valuations"

    available_codes = sorted(
        c for c in all_codes_set
        if (raw_dir / f"{c}.parquet").exists()
        and (hfq_dir / f"{c}.parquet").exists()
        and (val_dir / f"{c}.parquet").exists()
    )
    missing_codes = sorted(all_codes_set - set(available_codes))
    code_to_idx: Dict[str, int] = {c: i for i, c in enumerate(available_codes)}
    n_stocks = len(available_codes)

    ind_path = cfg.industry_map_path
    if not ind_path.exists() and (raw_root / "reference" / "industry_map_pit.parquet").exists():
        ind_path = raw_root / "reference" / "industry_map_pit.parquet"
    ind_lookup = _load_pit_industry_lookup(ind_path)

    # 3. Allocate daily market & raw feature arrays
    hfq_open = np.full((n_days, n_stocks), np.nan, dtype=np.float32)
    hfq_close_mtm = np.full((n_days, n_stocks), np.nan, dtype=np.float32)
    can_buy_open = np.zeros((n_days, n_stocks), dtype=bool)
    can_sell_open = np.zeros((n_days, n_stocks), dtype=bool)
    sig_elig_daily = np.zeros((n_days, n_stocks), dtype=bool)
    last_active_cal_idx = np.full(n_stocks, -1, dtype=np.int32)

    daily_seq = np.full((n_days, n_stocks, len(cfg.seq_features)), np.nan, dtype=np.float32)
    daily_stat = np.full((n_days, n_stocks, len(cfg.static_features)), np.nan, dtype=np.float32)
    daily_fmv = np.full((n_days, n_stocks), np.nan, dtype=np.float64)
    daily_ma20_amt = np.full((n_days, n_stocks), np.nan, dtype=np.float64)

    cal_index = pd.Index(cal_dates, name="d")
    ff_lim = cfg.ffill_suspended_valuation_limit if cfg.ffill_suspended_valuation_limit > 0 else None

    for s_idx, code in enumerate(available_codes):
        rdf = pd.read_parquet(raw_dir / f"{code}.parquet")
        hdf = pd.read_parquet(hfq_dir / f"{code}.parquet")
        vdf = pd.read_parquet(val_dir / f"{code}.parquet")

        rdf["d"] = pd.to_datetime(rdf["date"]).dt.strftime("%Y-%m-%d")
        hdf["d"] = pd.to_datetime(hdf["date"]).dt.strftime("%Y-%m-%d")
        vdf["d"] = pd.to_datetime(vdf["date"]).dt.strftime("%Y-%m-%d")

        rdf = rdf.drop_duplicates("d").set_index("d").reindex(cal_index)
        hdf = hdf.drop_duplicates("d").set_index("d").reindex(cal_index)
        vdf = vdf.drop_duplicates("d").set_index("d").reindex(cal_index)

        ro = pd.to_numeric(rdf["open"], errors="coerce").to_numpy(dtype=np.float64)
        rc = pd.to_numeric(rdf["close"], errors="coerce").to_numpy(dtype=np.float64)
        rh = pd.to_numeric(rdf["high"], errors="coerce").to_numpy(dtype=np.float64)
        rl = pd.to_numeric(rdf["low"], errors="coerce").to_numpy(dtype=np.float64)
        rpre = pd.to_numeric(rdf["preclose"], errors="coerce").to_numpy(dtype=np.float64)
        rvol = pd.to_numeric(rdf["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        ramt = pd.to_numeric(rdf["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        rturn = pd.to_numeric(rdf["turn"], errors="coerce").to_numpy(dtype=np.float64)
        tstat = pd.to_numeric(rdf["tradestatus"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
        is_st = pd.to_numeric(rdf["is_st"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)

        ho = pd.to_numeric(hdf["open"], errors="coerce").to_numpy(dtype=np.float64)
        hc = pd.to_numeric(hdf["close"], errors="coerce").to_numpy(dtype=np.float64)

        pe_s = pd.to_numeric(vdf["pe_ttm"], errors="coerce")
        pb_s = pd.to_numeric(vdf["pb_mrq"], errors="coerce")
        fmv_s = pd.to_numeric(vdf["float_mv"], errors="coerce")
        if ff_lim is not None:
            pe_s = pe_s.ffill(limit=ff_lim)
            pb_s = pb_s.ffill(limit=ff_lim)
            fmv_s = fmv_s.ffill(limit=ff_lim)
        pe = pe_s.to_numpy(dtype=np.float64)
        pb = pb_s.to_numpy(dtype=np.float64)
        fmv = fmv_s.to_numpy(dtype=np.float64)
        daily_fmv[:, s_idx] = fmv

        hfq_open[:, s_idx] = ho.astype(np.float32)
        hc_ffill = pd.Series(hc).ffill().to_numpy(dtype=np.float32)
        hfq_close_mtm[:, s_idx] = hc_ffill

        lim = compute_board_price_limits(code, cal_date_ints, is_st, cfg.accurate_board_limits)
        valid_pre = np.isfinite(rpre) & (rpre > 0) & np.isfinite(ro) & (ro > 0)
        up_px = np.round(rpre * (1.0 + lim), 2)
        dn_px = np.round(rpre * (1.0 - lim), 2)
        is_up_open = valid_pre & (ro >= up_px - 1e-4)
        is_dn_open = valid_pre & (ro <= dn_px + 1e-4)

        if cfg.strict_open_tradability:
            # Strict open-only observability: NO full-day rvol > 0 lookahead!
            base_open = (tstat == 1) & np.isfinite(ro) & (ro > 0) & np.isfinite(ho) & (ho > 0)
        else:
            base_open = (tstat == 1) & (rvol > 0) & np.isfinite(ro) & (ro > 0) & np.isfinite(ho) & (ho > 0)
        can_buy_open[:, s_idx] = base_open & (is_st == 0) & (~is_up_open)
        can_sell_open[:, s_idx] = base_open & (~is_dn_open)

        # Signal-date close eligibility & last active trading day
        sig_elig_daily[:, s_idx] = (tstat == 1) & (is_st == 0) & np.isfinite(rc) & (rc > 0)
        act_days = np.where((tstat == 1) & (rvol > 0) & np.isfinite(rc) & (rc > 0))[0]
        if len(act_days) > 0:
            last_active_cal_idx[s_idx] = int(act_days[-1])

        # Strictly <= date t close historical sequence channels (6 channels)
        prev_hc = np.roll(hc_ffill.astype(np.float64), 1)
        prev_hc[0] = np.nan
        active_day = (tstat == 1) & (rvol > 0) & np.isfinite(hc) & (hc > 0) & np.isfinite(prev_hc) & (prev_hc > 0)

        ret_1d = np.full(n_days, np.nan, dtype=np.float64)
        ret_1d[active_day] = hc[active_day] / prev_hc[active_day] - 1.0

        gap_oc = np.full(n_days, np.nan, dtype=np.float64)
        gap_ok = active_day & np.isfinite(ho) & (ho > 0)
        gap_oc[gap_ok] = np.log(ho[gap_ok] / prev_hc[gap_ok])

        log_hl = np.full(n_days, np.nan, dtype=np.float64)
        hl_ok = active_day & np.isfinite(rh) & np.isfinite(rl) & (rh > 0) & (rl > 0) & (rh >= rl)
        log_hl[hl_ok] = np.log(rh[hl_ok] / rl[hl_ok])

        close_pos = np.full(n_days, np.nan, dtype=np.float64)
        cp_ok = hl_ok & np.isfinite(rc)
        close_pos[cp_ok] = (rc[cp_ok] - rl[cp_ok]) / (rh[cp_ok] - rl[cp_ok] + 1e-8) - 0.5

        log_turn = np.full(n_days, np.nan, dtype=np.float64)
        turn_ok = active_day & np.isfinite(rturn) & (rturn >= 0)
        log_turn[turn_ok] = np.log1p(rturn[turn_ok])

        amt_series = pd.Series(np.where(active_day, ramt, np.nan))
        ma20_amt = amt_series.rolling(window=20, min_periods=5).mean().to_numpy(dtype=np.float64)
        daily_ma20_amt[:, s_idx] = ma20_amt
        amt_ratio = np.full(n_days, np.nan, dtype=np.float64)
        amt_ok = active_day & np.isfinite(ma20_amt) & (ma20_amt > 0) & (ramt >= 0)
        amt_ratio[amt_ok] = np.log((ramt[amt_ok] + 1.0) / (ma20_amt[amt_ok] + 1.0))

        daily_seq[:, s_idx, 0] = ret_1d.astype(np.float32)
        daily_seq[:, s_idx, 1] = gap_oc.astype(np.float32)
        daily_seq[:, s_idx, 2] = log_hl.astype(np.float32)
        daily_seq[:, s_idx, 3] = close_pos.astype(np.float32)
        daily_seq[:, s_idx, 4] = log_turn.astype(np.float32)
        daily_seq[:, s_idx, 5] = amt_ratio.astype(np.float32)

        # Static PIT features (8 dims)
        with np.errstate(divide="ignore", invalid="ignore"):
            ep_ttm = np.where(np.isfinite(pe) & (np.abs(pe) > 1e-4), 1.0 / pe, np.nan)
            bp_mrq = np.where(np.isfinite(pb) & (np.abs(pb) > 1e-4), 1.0 / pb, np.nan)
            roe_ttm = np.where(
                np.isfinite(pb) & (pb > 0.05) & np.isfinite(pe) & (np.abs(pe) > 1e-4),
                pb / pe,
                np.nan,
            )
            log_fmv = np.where(np.isfinite(fmv) & (fmv > 0), np.log(fmv), np.nan)

        roe_series = pd.Series(roe_ttm)
        roe_chg_60d = (roe_series - roe_series.shift(60)).to_numpy(dtype=np.float64)

        hc_series = pd.Series(hc_ffill.astype(np.float64))
        mom_60d = (hc_series / hc_series.shift(60) - 1.0).to_numpy(dtype=np.float64)
        vol_60d = pd.Series(ret_1d).rolling(window=60, min_periods=20).std().to_numpy(dtype=np.float64)

        turn_clean = pd.Series(np.where(turn_ok, rturn, np.nan))
        turn_mean20 = turn_clean.rolling(window=20, min_periods=10).mean()
        turn_std20 = turn_clean.rolling(window=20, min_periods=10).std()
        turn_cv_20d = (turn_std20 / (turn_mean20 + 1e-6)).to_numpy(dtype=np.float64)

        daily_stat[:, s_idx, 0] = ep_ttm.astype(np.float32)
        daily_stat[:, s_idx, 1] = bp_mrq.astype(np.float32)
        daily_stat[:, s_idx, 2] = roe_ttm.astype(np.float32)
        daily_stat[:, s_idx, 3] = roe_chg_60d.astype(np.float32)
        daily_stat[:, s_idx, 4] = log_fmv.astype(np.float32)
        daily_stat[:, s_idx, 5] = mom_60d.astype(np.float32)
        daily_stat[:, s_idx, 6] = vol_60d.astype(np.float32)
        daily_stat[:, s_idx, 7] = turn_cv_20d.astype(np.float32)

    # 4. Assemble weekly cross-sectional tensors
    max_m = max(len([c for c in ml if c in code_to_idx]) for ml in member_lists)
    seq_len = cfg.seq_len
    n_seq_c = len(cfg.seq_features)
    n_stat_c = len(cfg.static_features)

    member_idx = np.full((n_sched, max_m), -1, dtype=np.int32)
    valid_mask = np.zeros((n_sched, max_m), dtype=bool)
    sig_eligible = np.zeros((n_sched, max_m), dtype=bool)
    label_valid = np.zeros((n_sched, max_m), dtype=bool)
    X_seq = np.zeros((n_sched, max_m, seq_len, n_seq_c), dtype=np.float32)
    X_stat = np.zeros((n_sched, max_m, n_stat_c), dtype=np.float32)
    X_tab = np.zeros((n_sched, max_m, n_stat_c + 3 * n_seq_c), dtype=np.float32)
    y_raw = np.full((n_sched, max_m), np.nan, dtype=np.float32)
    y_norm = np.zeros((n_sched, max_m), dtype=np.float32)
    y_rank = np.zeros((n_sched, max_m), dtype=np.float32)

    raw_float_mv = np.full((n_sched, max_m), np.nan, dtype=np.float64)
    trailing_amt_20d = np.full((n_sched, max_m), np.nan, dtype=np.float64)
    industry_id = np.full((n_sched, max_m), -1, dtype=np.int16)
    ind_to_id: Dict[str, int] = {}

    label_end_dates = np.full(n_sched, "", dtype="<U10")
    label_end_cal_idx = np.full(n_sched, -1, dtype=np.int32)

    for k in range(n_sched):
        t_idx = int(signal_cal_idx[k])
        e_start = int(exec_cal_idx[k])
        if k + cfg.horizon_steps < n_sched:
            e_end = int(exec_cal_idx[k + cfg.horizon_steps])
            label_end_cal_idx[k] = e_end
            label_end_dates[k] = exec_dates[k + cfg.horizon_steps]
        else:
            e_end = -1

        s_indices = [code_to_idx[c] for c in member_lists[k] if c in code_to_idx]
        m_cnt = len(s_indices)
        if m_cnt == 0 or t_idx < seq_len:
            continue

        s_arr = np.array(s_indices, dtype=np.int32)
        member_idx[k, :m_cnt] = s_arr

        has_price = np.isfinite(hfq_close_mtm[t_idx, s_arr])
        valid_mask[k, :m_cnt] = has_price
        sig_eligible[k, :m_cnt] = has_price & sig_elig_daily[t_idx, s_arr]
        raw_float_mv[k, :m_cnt] = daily_fmv[t_idx, s_arr]
        trailing_amt_20d[k, :m_cnt] = daily_ma20_amt[t_idx, s_arr]

        d_str = str(signal_dates[k])
        for j, sid in enumerate(s_arr):
            ind_name = _lookup_industry(ind_lookup, available_codes[int(sid)], d_str)
            if ind_name not in ind_to_id:
                ind_to_id[ind_name] = len(ind_to_id)
            industry_id[k, j] = ind_to_id[ind_name]

        raw_win = daily_seq[t_idx - seq_len + 1 : t_idx + 1, s_arr, :]
        for tau in range(seq_len):
            for c_i in range(n_seq_c):
                X_seq[k, :m_cnt, tau, c_i] = _cs_winsor_zscore(raw_win[tau, :, c_i], has_price)

        raw_st = daily_stat[t_idx, s_arr, :]
        for c_i in range(n_stat_c):
            X_stat[k, :m_cnt, c_i] = _cs_winsor_zscore(raw_st[:, c_i], has_price)

        seq_slice = X_seq[k, :m_cnt, :, :]
        raw_tab = np.concatenate(
            [X_stat[k, :m_cnt, :], seq_slice.mean(axis=1), seq_slice.std(axis=1), seq_slice[:, -1, :]],
            axis=1,
        )
        for j in range(raw_tab.shape[1]):
            X_tab[k, :m_cnt, j] = _cs_winsor_zscore(raw_tab[:, j], has_price)

        if e_end >= 0:
            p0 = hfq_open[e_start, s_arr].astype(np.float64)
            p1 = hfq_open[e_end, s_arr].astype(np.float64)
            ok = has_price & np.isfinite(p0) & (p0 > 0) & np.isfinite(p1) & (p1 > 0)
            ret_h = np.full(m_cnt, np.nan, dtype=np.float32)
            ret_h[ok] = (p1[ok] / p0[ok] - 1.0).astype(np.float32)
            y_raw[k, :m_cnt] = ret_h
            label_valid[k, :m_cnt] = ok
            y_norm[k, :m_cnt] = _cs_winsor_zscore(ret_h, ok)
            y_rank[k, :m_cnt] = _cs_rank_zscore(ret_h, ok)

    ind_names = np.array([k for k, _ in sorted(ind_to_id.items(), key=lambda kv: kv[1])], dtype="<U32")

    cfg.cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = cfg.cache_path.with_name(f"{cfg.cache_path.stem}.tmp.npz")
    np.savez(
        tmp_npz,
        signal_dates=signal_dates,
        exec_dates=exec_dates,
        label_end_dates=label_end_dates,
        signal_cal_idx=signal_cal_idx,
        exec_cal_idx=exec_cal_idx,
        label_end_cal_idx=label_end_cal_idx,
        member_idx=member_idx,
        valid_mask=valid_mask,
        sig_eligible=sig_eligible,
        label_valid=label_valid,
        X_seq=X_seq,
        X_stat=X_stat,
        X_tab=X_tab,
        y_raw=y_raw,
        y_norm=y_norm,
        y_rank=y_rank,
        raw_float_mv=raw_float_mv,
        trailing_amt_20d=trailing_amt_20d,
        industry_id=industry_id,
        industry_names=ind_names,
        cal_dates=cal_dates,
        stock_codes=np.array(available_codes, dtype="<U12"),
        hfq_open=hfq_open,
        hfq_close=hfq_close_mtm,
        can_buy_open=can_buy_open,
        can_sell_open=can_sell_open,
        last_active_cal_idx=last_active_cal_idx,
        bench_h00905=bench_h00905,
        bench_000905=bench_000905,
    )
    tmp_npz.replace(cfg.cache_path)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "config_hash": cfg.config_hash(),
        "version_tag": cfg.version_tag,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _git_commit_short(cfg.project_root),
        "source_data_dir": str(cfg.source_data_dir),
        "industry_map_path": str(ind_path),
        "calendar_range": [str(cal_dates[0]), str(cal_dates[-1])],
        "calendar_days": int(n_days),
        "schedule_weeks": int(n_sched),
        "signal_range": [str(signal_dates[0]), str(signal_dates[-1])],
        "unique_historical_constituents_in_members": int(len(all_codes_set)),
        "available_constituents": int(n_stocks),
        "missing_constituents": missing_codes,
        "test_years": list(cfg.test_years),
        "integrity_switches": {
            "strip_weekend_calendar": cfg.strip_weekend_calendar,
            "ffill_suspended_valuation_limit": cfg.ffill_suspended_valuation_limit,
            "strict_open_tradability": cfg.strict_open_tradability,
            "accurate_board_limits": cfg.accurate_board_limits,
            "separate_attention_mask": cfg.separate_attention_mask,
            "strict_purge_lt": cfg.strict_purge_lt,
            "no_open_lookahead_redistribution": cfg.no_open_lookahead_redistribution,
        },
        "known_limitations": [
            "PE_TTM/PB_MRQ/PS_TTM from BaoStock; vendor backfill audit relies on cross-checking consistency.",
            "ROE_TTM = PB_MRQ / PE_TTM is valuation-implied ROE, not direct financial-statement ROE.",
            "Benchmark base weight uses exp(mv_scale * z_log_mv) proxy where PIT official CSI 500 weights are unavailable.",
        ],
    }
    manifest_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return load_v2_panel(cfg.cache_path)


def load_v2_panel(cache_path: Path) -> V2PanelData:
    data = np.load(cache_path, allow_pickle=False)
    return V2PanelData(
        signal_dates=data["signal_dates"],
        exec_dates=data["exec_dates"],
        label_end_dates=data["label_end_dates"],
        signal_cal_idx=data["signal_cal_idx"],
        exec_cal_idx=data["exec_cal_idx"],
        label_end_cal_idx=data["label_end_cal_idx"],
        member_idx=data["member_idx"],
        valid_mask=data["valid_mask"],
        sig_eligible=data["sig_eligible"],
        label_valid=data["label_valid"],
        X_seq=data["X_seq"],
        X_stat=data["X_stat"],
        X_tab=data["X_tab"],
        y_raw=data["y_raw"],
        y_norm=data["y_norm"],
        y_rank=data["y_rank"],
        raw_float_mv=data["raw_float_mv"],
        trailing_amt_20d=data["trailing_amt_20d"],
        industry_id=data["industry_id"],
        industry_names=data["industry_names"],
        cal_dates=data["cal_dates"],
        stock_codes=data["stock_codes"],
        hfq_open=data["hfq_open"],
        hfq_close=data["hfq_close"],
        can_buy_open=data["can_buy_open"],
        can_sell_open=data["can_sell_open"],
        last_active_cal_idx=data["last_active_cal_idx"],
        bench_h00905=data["bench_h00905"],
        bench_000905=data["bench_000905"],
    )
