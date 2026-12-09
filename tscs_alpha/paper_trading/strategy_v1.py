"""Frozen V1.0 Strategy (TS-CSNet + causal EMA + Soft-Tilt) signal & target generator."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from tscs_alpha.config import ExperimentConfig
from tscs_alpha.dataset import _cs_winsor_zscore
from tscs_alpha.models import TSCSNet

from .market_data import LocalMarketStore, MarketDataMissingError
from .schemas import ANCHOR_SIGNAL_DATE, INITIAL_CAPITAL, REBALANCE_PERIOD_TRADING_DAYS, SIGNALS_COLUMNS


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _limit_pct_live(code: str, is_st: int) -> float:
    if is_st == 1:
        return 0.05
    if code.startswith("sh.688") or code.startswith("sz.300") or code.startswith("sz.301"):
        return 0.20
    return 0.10


def _score_with_per_stock_gate(model: TSCSNet, x_seq: torch.Tensor, x_stat: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        _, h_last = model.gru(x_seq)
        h_seq = model.seq_norm(h_last[-1])
        h_stat = model.stat_proj(x_stat)
        gate = torch.sigmoid(model.gate_layer(torch.cat([h_seq, h_stat], dim=-1)))
        h = gate * h_seq + (1.0 - gate) * h_stat
        h_in = model.attn_norm(h).unsqueeze(0)
        attn_out, _ = model.cs_attn(h_in, h_in, h_in, need_weights=False)
        h = h + attn_out.squeeze(0)
        h = h + model.ffn(model.ffn_norm(h))
        scores = model.head(model.head_norm(h)).squeeze(-1).numpy()
        g_stock = gate.mean(dim=-1).numpy()
    return scores, g_stock


def load_frozen_tscsnet_ensemble(weights_path: Path, cfg: ExperimentConfig) -> List[TSCSNet]:
    if not weights_path.exists():
        raise FileNotFoundError(f"Frozen model weights not found: {weights_path}")
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    seq_dim = len(cfg.seq_features)
    stat_dim = len(cfg.static_features)
    models: List[TSCSNet] = []
    for sd in ckpt["state_dicts"]:
        m = TSCSNet(
            seq_dim=seq_dim,
            static_dim=stat_dim,
            hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
        )
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    return models


def get_biweekly_signal_dates(
    cal_dates: List[str],
    anchor_date: str = ANCHOR_SIGNAL_DATE,
    period_days: int = REBALANCE_PERIOD_TRADING_DAYS,
) -> List[str]:
    if anchor_date not in cal_dates:
        return []
    anchor_idx = cal_dates.index(anchor_date)
    return [cal_dates[i] for i in range(anchor_idx, len(cal_dates), period_days)]


def is_biweekly_signal_date(
    signal_date: str,
    cal_dates: List[str],
    anchor_date: str = ANCHOR_SIGNAL_DATE,
    period_days: int = REBALANCE_PERIOD_TRADING_DAYS,
) -> bool:
    if anchor_date not in cal_dates or signal_date not in cal_dates:
        return False
    idx = cal_dates.index(signal_date)
    anchor_idx = cal_dates.index(anchor_date)
    return idx >= anchor_idx and ((idx - anchor_idx) % period_days == 0)


def compute_next_rebalance_date(
    current_date: str,
    cal_dates: List[str],
    anchor_date: str = ANCHOR_SIGNAL_DATE,
    period_days: int = REBALANCE_PERIOD_TRADING_DAYS,
) -> Optional[str]:
    if anchor_date not in cal_dates:
        return None
    anchor_idx = cal_dates.index(anchor_date)
    # Find index strictly after current_date on the 10-day grid
    next_grid_idx = anchor_idx
    if current_date in cal_dates:
        cur_idx = cal_dates.index(current_date)
        steps = max(0, (cur_idx - anchor_idx) // period_days + 1)
        next_grid_idx = anchor_idx + steps * period_days
    if next_grid_idx < len(cal_dates):
        return cal_dates[next_grid_idx]
    return None


def _compute_soft_tilt_target_shares(
    df: pd.DataFrame,
    valid_mask: np.ndarray,
    total_capital: float,
    buy_fee_rate: float,
    cash_reserve_ratio: float = 0.005,
) -> Tuple[np.ndarray, float]:
    """Exact Soft-Tilt + lot rounding + 3-round greedy residual cash sweep from 06_generate_paper_portfolio.py."""
    target_cash_reserve = total_capital * cash_reserve_ratio
    investable = max(0.0, (total_capital - target_cash_reserve) / (1.0 + buy_fee_rate))
    shares = np.zeros(len(df), dtype=np.int64)
    tgt_vals = np.zeros(len(df), dtype=np.float64)

    for i in range(len(df)):
        if df["target_weight"].iloc[i] <= 0 or not bool(df["buyable"].iloc[i]):
            continue
        code = str(df["code"].iloc[i])
        px = float(df["ref_price"].iloc[i])
        if not np.isfinite(px) or px <= 0:
            continue
        tv = investable * float(df["target_weight"].iloc[i])
        tgt_vals[i] = tv
        lots = int(tv // (100.0 * px))
        sh = lots * 100
        if code.startswith("sh.688") and 0 < sh < 200:
            sh = 200 if tv >= 150.0 * px else 0
        shares[i] = sh

    prices_arr = df["ref_price"].fillna(0.0).to_numpy(dtype=np.float64)
    spent = float(np.sum(shares * prices_arr))
    avail_extra = max(0.0, investable - spent)
    for _round in range(3):
        gaps = tgt_vals - shares * prices_arr
        order_idx = np.argsort(-gaps)
        added_any = False
        for i in order_idx:
            if not bool(df["buyable"].iloc[i]) or tgt_vals[i] <= 0 or gaps[i] <= 0:
                continue
            code = str(df["code"].iloc[i])
            px = prices_arr[i]
            if px <= 0:
                continue
            inc_shares = 200 if (code.startswith("sh.688") and shares[i] == 0) else 100
            inc_cost = inc_shares * px
            if inc_cost <= avail_extra:
                shares[i] += inc_shares
                avail_extra -= inc_cost
                added_any = True
        if not added_any:
            break

    est_mv = float(np.sum(shares * prices_arr))
    return shares, est_mv


def generate_v1_rebalance_signals(
    market: LocalMarketStore,
    models: List[TSCSNet],
    cfg: ExperimentConfig,
    signal_date: str,
    scheduled_exec_date: str,
    total_capital: float,
    prev_ema_scores: Optional[Dict[str, float]] = None,
    held_codes: Optional[Iterable[str]] = None,
    record_type: str = "FORWARD_PAPER",
    generated_at: Optional[str] = None,
    shared_industry_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Compute strict-cutoff V1.0 TS-CSNet signals, causal EMA, Soft-Tilt weights & target shares."""
    from .store import now_bj_str

    gen_ts = generated_at or now_bj_str()
    prev_ema = dict(prev_ema_scores or {})

    # Strict anti-leakage cutoff: only use calendar dates <= signal_date
    full_cal = market.get_trading_calendar()
    cal_dates = [d for d in full_cal if d <= signal_date]
    if not cal_dates or cal_dates[-1] != signal_date:
        raise MarketDataMissingError(f"Signal date {signal_date} not present in trading calendar")
    n_days = len(cal_dates)
    if n_days < cfg.seq_len:
        raise MarketDataMissingError(f"Insufficient calendar history ({n_days} < {cfg.seq_len}) up to {signal_date}")
    cal_index = pd.Index(cal_dates, name="date")

    mem_df = market.load_members(signal_date)
    code_name_map = dict(zip(mem_df["code"].astype(str), mem_df.get("code_name", pd.Series("", index=mem_df.index)).astype(str)))
    ind_map = market.load_industry_map(shared_industry_path)
    codes = sorted(mem_df["code"].astype(str).unique().tolist())

    missing_codes = [c for c in codes if not market.has_bar(c)]
    if missing_codes:
        raise MarketDataMissingError(f"Missing bars for {len(missing_codes)} CSI 500 constituents on {signal_date}: {missing_codes[:5]}")

    n_stocks = len(codes)
    seq_len = cfg.seq_len
    raw_seq = np.full((n_stocks, seq_len, 6), np.nan, dtype=np.float32)
    raw_stat = np.full((n_stocks, 8), np.nan, dtype=np.float32)
    meta_rows = []

    for i, code in enumerate(codes):
        # Strict cutoff max_date=signal_date prevents any future bar leakage
        bar_df = market.load_stock_bars(code, max_date=signal_date)
        df = bar_df.drop_duplicates("date").set_index("date").reindex(cal_index)

        rc = df["close"].to_numpy(dtype=np.float64)
        rh = df["high"].to_numpy(dtype=np.float64)
        rl = df["low"].to_numpy(dtype=np.float64)
        rpre = df["preclose"].to_numpy(dtype=np.float64)
        rvol = df["volume"].fillna(0.0).to_numpy(dtype=np.float64)
        ramt = df["amount"].fillna(0.0).to_numpy(dtype=np.float64)
        rturn = df["turn"].to_numpy(dtype=np.float64)
        tstat = df["tradestatus"].fillna(0).to_numpy(dtype=np.int8)
        is_st = df["isST"].fillna(0).to_numpy(dtype=np.int8)
        ho = df["hfq_open"].to_numpy(dtype=np.float64)
        hc = df["hfq_close"].to_numpy(dtype=np.float64)
        pe = df["peTTM"].to_numpy(dtype=np.float64)
        pb = df["pbMRQ"].to_numpy(dtype=np.float64)
        fmv = df["float_mv"].to_numpy(dtype=np.float64)

        hc_ff = pd.Series(hc).ffill().to_numpy(dtype=np.float64)
        prev_hc = np.roll(hc_ff, 1)
        prev_hc[0] = np.nan
        active = (tstat == 1) & (rvol > 0) & np.isfinite(hc) & (hc > 0) & np.isfinite(prev_hc) & (prev_hc > 0)

        ret_1d = np.where(active, hc / prev_hc - 1.0, np.nan)
        gap_oc = np.where(active & np.isfinite(ho) & (ho > 0), np.log(ho / prev_hc), np.nan)
        hl_ok = active & np.isfinite(rh) & np.isfinite(rl) & (rh > 0) & (rl > 0) & (rh >= rl)
        log_hl = np.where(hl_ok, np.log(rh / rl), np.nan)
        close_pos = np.where(hl_ok & np.isfinite(rc), (rc - rl) / (rh - rl + 1e-8) - 0.5, np.nan)
        turn_ok = active & np.isfinite(rturn) & (rturn >= 0)
        log_turn = np.where(turn_ok, np.log1p(rturn), np.nan)
        ma20_amt = pd.Series(np.where(active, ramt, np.nan)).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float64)
        amt_ratio = np.where(active & np.isfinite(ma20_amt) & (ma20_amt > 0) & (ramt >= 0), np.log((ramt + 1.0) / (ma20_amt + 1.0)), np.nan)

        win = slice(n_days - seq_len, n_days)
        raw_seq[i, :, 0] = ret_1d[win]
        raw_seq[i, :, 1] = gap_oc[win]
        raw_seq[i, :, 2] = log_hl[win]
        raw_seq[i, :, 3] = close_pos[win]
        raw_seq[i, :, 4] = log_turn[win]
        raw_seq[i, :, 5] = amt_ratio[win]

        with np.errstate(divide="ignore", invalid="ignore"):
            ep = np.where(np.isfinite(pe) & (np.abs(pe) > 1e-4), 1.0 / pe, np.nan)
            bp = np.where(np.isfinite(pb) & (np.abs(pb) > 1e-4), 1.0 / pb, np.nan)
            roe = np.where(np.isfinite(pb) & (pb > 0.05) & np.isfinite(pe) & (np.abs(pe) > 1e-4), pb / pe, np.nan)
            lfmv = np.where(np.isfinite(fmv) & (fmv > 0), np.log(fmv), np.nan)

        roe_chg = (pd.Series(roe) - pd.Series(roe).shift(60)).to_numpy(dtype=np.float64)
        mom60 = (pd.Series(hc_ff) / pd.Series(hc_ff).shift(60) - 1.0).to_numpy(dtype=np.float64)
        vol60 = pd.Series(ret_1d).rolling(60, min_periods=20).std().to_numpy(dtype=np.float64)
        turn_s = pd.Series(np.where(turn_ok, rturn, np.nan))
        turn_cv = (turn_s.rolling(20, min_periods=10).std() / (turn_s.rolling(20, min_periods=10).mean() + 1e-6)).to_numpy(dtype=np.float64)

        raw_stat[i, :] = [ep[-1], bp[-1], roe[-1], roe_chg[-1], lfmv[-1], mom60[-1], vol60[-1], turn_cv[-1]]

        last_c = float(rc[-1]) if np.isfinite(rc[-1]) else np.nan
        last_pre = float(rpre[-1]) if np.isfinite(rpre[-1]) else np.nan
        last_st = int(is_st[-1])
        lim = _limit_pct_live(code, last_st)
        is_up_close = np.isfinite(last_c) and np.isfinite(last_pre) and last_pre > 0 and (last_c >= round(last_pre * (1.0 + lim), 2) - 1e-4)
        buyable = (int(tstat[-1]) == 1) and (rvol[-1] > 0) and (last_st == 0) and np.isfinite(last_c) and (last_c > 0) and (not is_up_close)

        meta_rows.append({
            "code": code,
            "name": code_name_map.get(code, ""),
            "industry": ind_map.get(code, "其他"),
            "ref_price": last_c,
            "buyable": bool(buyable),
            "in_csi500": True,
        })

    valid_mask = np.array([np.isfinite(r["ref_price"]) and r["ref_price"] > 0 for r in meta_rows], dtype=bool)
    X_seq = np.zeros_like(raw_seq, dtype=np.float32)
    X_stat = np.zeros_like(raw_stat, dtype=np.float32)
    for tau in range(seq_len):
        for c_i in range(6):
            X_seq[:, tau, c_i] = _cs_winsor_zscore(raw_seq[:, tau, c_i], valid_mask)
    for c_i in range(8):
        X_stat[:, c_i] = _cs_winsor_zscore(raw_stat[:, c_i], valid_mask)

    torch.set_num_threads(2)
    xs_t = torch.from_numpy(X_seq[valid_mask])
    xst_t = torch.from_numpy(X_stat[valid_mask])
    seed_scores, seed_gates = [], []
    for m in models:
        sc, g = _score_with_per_stock_gate(m, xs_t, xst_t)
        sc = (sc - sc.mean()) / (sc.std() + 1e-8)
        seed_scores.append(sc)
        seed_gates.append(g)

    avg_raw_score = np.mean(np.stack(seed_scores, axis=0), axis=0)
    z_score = (avg_raw_score - avg_raw_score.mean()) / (avg_raw_score.std() + 1e-8)
    avg_gate = np.mean(np.stack(seed_gates, axis=0), axis=0)

    df = pd.DataFrame(meta_rows)
    df["raw_score"] = np.nan
    df["z_score"] = np.nan
    df["gate_temporal"] = np.nan
    df["z_log_mv"] = X_stat[:, 4]
    df.loc[valid_mask, "raw_score"] = avg_raw_score
    df.loc[valid_mask, "z_score"] = z_score
    df.loc[valid_mask, "gate_temporal"] = avg_gate

    # Causal EMA smoothing matching backtest.py (alpha=0.5)
    alpha_ema = float(cfg.signal_ema_alpha)
    new_ema: Dict[str, float] = dict(prev_ema)
    ema_col = np.full(len(df), np.nan, dtype=np.float64)
    for idx_row in range(len(df)):
        if not valid_mask[idx_row]:
            continue
        code = str(df.loc[idx_row, "code"])
        cur_s = float(df.loc[idx_row, "z_score"])
        if code in prev_ema and alpha_ema < 1.0:
            sm = alpha_ema * cur_s + (1.0 - alpha_ema) * float(prev_ema[code])
        else:
            sm = cur_s
        ema_col[idx_row] = sm
        new_ema[code] = sm

    df["ema_score"] = ema_col
    # Cross-sectional z-score of smoothed score used by Soft-Tilt
    eff_valid = ema_col[valid_mask]
    eff_std = eff_valid.std()
    z_eff = (eff_valid - eff_valid.mean()) / (eff_std + 1e-8) if eff_std > 1e-8 else np.zeros_like(eff_valid)
    eff_z_all = np.full(len(df), -9.0, dtype=np.float64)
    eff_z_all[valid_mask] = z_eff

    df["rank"] = df["ema_score"].rank(ascending=False, method="min")

    w_base = np.where(valid_mask, np.exp(0.6 * np.clip(df["z_log_mv"].to_numpy(), -3.0, 3.0)), 0.0)
    w_base = w_base / (w_base.sum() + 1e-12)
    mult = np.where(valid_mask, np.clip(1.0 + 1.0 * eff_z_all, 0.0, 2.5), 0.0)
    w_raw = np.where(df["buyable"].to_numpy(), w_base * mult, 0.0)
    w_tgt = w_raw / (w_raw.sum() + 1e-12)

    df["bench_weight"] = w_base
    df["target_weight"] = w_tgt

    target_shares, _ = _compute_soft_tilt_target_shares(
        df=df,
        valid_mask=valid_mask,
        total_capital=total_capital,
        buy_fee_rate=cfg.buy_fee_rate,
    )
    df["target_shares"] = target_shares

    # Include any dropped-out held stocks explicitly as in_csi500=False, target_shares=0
    csi_set = set(df["code"].astype(str).tolist())
    extra_rows = []
    for hc_code in sorted(set(held_codes or [])):
        if hc_code not in csi_set:
            ref_px = np.nan
            if market.has_bar(hc_code):
                bdf = market.load_stock_bars(hc_code, max_date=signal_date)
                sub = bdf[bdf["close"].notna() & (bdf["close"] > 0)]
                if not sub.empty:
                    ref_px = float(sub.iloc[-1]["close"])
            extra_rows.append({
                "code": hc_code,
                "name": "",
                "industry": ind_map.get(hc_code, "其他"),
                "ref_price": ref_px,
                "buyable": False,
                "in_csi500": False,
                "raw_score": np.nan,
                "z_score": np.nan,
                "ema_score": np.nan,
                "gate_temporal": np.nan,
                "rank": np.nan,
                "bench_weight": 0.0,
                "target_weight": 0.0,
                "target_shares": 0,
            })
    if extra_rows:
        df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)

    df["signal_date"] = signal_date
    df["data_cutoff_date"] = signal_date
    df["scheduled_exec_date"] = scheduled_exec_date
    df["generated_at"] = gen_ts
    df["record_type"] = record_type
    return df[SIGNALS_COLUMNS].reset_index(drop=True), new_ema


@dataclass
class FreezeResult:
    frozen_dir: Path
    signal_date: str
    held_count: int
    unallocated_count: int
    total_universe_count: int
    max_score_diff: float
    exact_shares_match: bool
    manifest: Dict[str, object]


def freeze_initial_plan_20261124(
    project_root: Path,
    frozen_dir: Path,
    force: bool = False,
) -> FreezeResult:
    """Verify & archive immutable 2026-11-24 initial portfolio plan + full 500-stock scores."""
    from .store import now_bj_str

    frozen_dir = Path(frozen_dir)
    manifest_p = frozen_dir / "frozen_manifest.json"
    plan_p = frozen_dir / "frozen_plan_full.csv"
    univ_p = frozen_dir / "frozen_universe_scores.csv"
    summary_p = frozen_dir / "frozen_summary.json"
    weights_bak_p = frozen_dir / "live_tscsnet_2025end.pt"

    if manifest_p.exists() and plan_p.exists() and univ_p.exists() and not force:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        return FreezeResult(
            frozen_dir=frozen_dir,
            signal_date=str(manifest["signal_date"]),
            held_count=int(manifest["held_count"]),
            unallocated_count=int(manifest["unallocated_count"]),
            total_universe_count=int(manifest["total_universe_count"]),
            max_score_diff=float(manifest["reproduced_max_score_diff"]),
            exact_shares_match=bool(manifest["reproduced_exact_shares_match"]),
            manifest=manifest,
        )

    outputs_dir = project_root / "outputs"
    orig_full_p = outputs_dir / "paper_portfolio_live_full.csv"
    orig_sum_p = outputs_dir / "paper_portfolio_summary.json"
    orig_excl_p = outputs_dir / "paper_portfolio_excluded15.csv"
    orig_ind_p = outputs_dir / "paper_portfolio_industry.csv"
    orig_wt_p = outputs_dir / "live_tscsnet_2025end.pt"

    for p in (orig_full_p, orig_sum_p, orig_wt_p):
        if not p.exists():
            raise FileNotFoundError(f"Required frozen baseline asset missing: {p}")

    orig_df = pd.read_csv(orig_full_p, dtype={"Code": str})
    orig_sum = json.loads(orig_sum_p.read_text(encoding="utf-8"))
    if str(orig_sum["Signal_Date"]) != ANCHOR_SIGNAL_DATE:
        raise ValueError(f"Expected Signal_Date={ANCHOR_SIGNAL_DATE}, got {orig_sum['Signal_Date']}")
    if len(orig_df) != 422:
        raise ValueError(f"Expected 422 planned positions, got {len(orig_df)}")

    # Recover full 500-stock scores offline from 2026-11 snapshot and verify against archived 422 rows
    cfg = ExperimentConfig()
    live_dir = project_root / "data" / "live_202611"
    paper_mkt_dir = project_root / "data" / "paper_market"
    # Prefer immutable 2026-11 PIT snapshot (live_202611) over later refreshed paper_market
    # so subsequent BaoStock ex-dividend factor revisions on 2026-11-24 (e.g. sh.600369) never break freeze verification.
    freeze_src_dir = live_dir if (live_dir / "index_000905.parquet").exists() else paper_mkt_dir
    market = LocalMarketStore(freeze_src_dir, live_bootstrap_dir=live_dir)
    models = load_frozen_tscsnet_ensemble(orig_wt_p, cfg)
    shared_ind = Path(r"D:\QuantProjects\dfl-csi-alpha\data\incremental\industry_map.parquet")

    recovered_df, _ = generate_v1_rebalance_signals(
        market=market,
        models=models,
        cfg=cfg,
        signal_date=ANCHOR_SIGNAL_DATE,
        scheduled_exec_date="2026-11-25",
        total_capital=float(orig_sum["Initial_Capital_RMB"]),
        prev_ema_scores=None,
        held_codes=None,
        record_type="FROZEN_ANCHOR",
        generated_at="2026-11-24 (original archive verified)",
        shared_industry_path=shared_ind,
    )

    merged = orig_df[["Code", "Shares", "TSCS_Score", "Ref_Price", "Target_Weight", "Bench_Weight"]].merge(
        recovered_df[["code", "target_shares", "z_score", "ref_price", "target_weight", "bench_weight"]],
        left_on="Code",
        right_on="code",
        how="left",
    )
    max_score_diff = float(np.max(np.abs(merged["TSCS_Score"] - merged["z_score"])))
    max_px_diff = float(np.max(np.abs(merged["Ref_Price"] - merged["ref_price"])))
    exact_shares_match = bool((merged["Shares"].astype(int) == merged["target_shares"].astype(int)).all())

    if not exact_shares_match or max_score_diff > 1e-4 or max_px_diff > 1e-4:
        raise AssertionError(
            f"2026-11-24 plan recovery mismatch: exact_shares={exact_shares_match}, "
            f"max_score_diff={max_score_diff:.6g}, max_px_diff={max_px_diff:.6g}"
        )

    # Archive immutable files atomically
    frozen_dir.mkdir(parents=True, exist_ok=True)
    orig_df.to_csv(plan_p, index=False, encoding="utf-8-sig")
    recovered_df.to_csv(univ_p, index=False, encoding="utf-8-sig")
    shutil.copy2(orig_sum_p, summary_p)
    if orig_excl_p.exists():
        shutil.copy2(orig_excl_p, frozen_dir / "paper_portfolio_excluded15.csv")
    if orig_ind_p.exists():
        shutil.copy2(orig_ind_p, frozen_dir / "paper_portfolio_industry.csv")
    shutil.copy2(orig_wt_p, weights_bak_p)

    manifest = {
        "frozen_at": now_bj_str(),
        "strategy_name": "中证500量价与基本面融合增强策略",
        "strategy_version": "V1.0",
        "model_version": "TS-CSNet_2025end_3seed",
        "signal_date": ANCHOR_SIGNAL_DATE,
        "scheduled_initial_exec_date": "2026-11-25",
        "initial_capital_rmb": float(orig_sum["Initial_Capital_RMB"]),
        "held_count": int(len(orig_df)),
        "unallocated_count": int(len(recovered_df) - len(orig_df)),
        "total_universe_count": int(len(recovered_df)),
        "invested_market_value_rmb": float(orig_sum["Invested_Market_Value_RMB"]),
        "est_buy_fee_rmb": float(orig_sum["Est_Buy_Commission_Slippage_RMB"]),
        "est_cash_reserve_rmb": float(orig_sum["Cash_Reserve_RMB"]),
        "csi500_close_20261124": float(orig_sum["CSI500_Index_Close"]),
        "reproduced_max_score_diff": max_score_diff,
        "reproduced_max_price_diff": max_px_diff,
        "reproduced_exact_shares_match": exact_shares_match,
        "config_snapshot": {
            "seq_len": cfg.seq_len,
            "seq_features": list(cfg.seq_features),
            "static_features": list(cfg.static_features),
            "hidden_dim": cfg.hidden_dim,
            "num_heads": cfg.num_heads,
            "dropout": cfg.dropout,
            "signal_ema_alpha": cfg.signal_ema_alpha,
            "buy_fee_rate": cfg.buy_fee_rate,
            "sell_fee_after_stamp_cut": cfg.sell_fee_after_stamp_cut,
            "rebalance_period_trading_days": REBALANCE_PERIOD_TRADING_DAYS,
            "gamma": 1.0,
            "mv_scale": 0.6,
            "cap_mult": 2.5,
        },
        "sha256": {
            "paper_portfolio_live_full.csv": _sha256_file(plan_p),
            "frozen_universe_scores.csv": _sha256_file(univ_p),
            "live_tscsnet_2025end.pt": _sha256_file(weights_bak_p),
        },
    }
    manifest_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return FreezeResult(
        frozen_dir=frozen_dir,
        signal_date=ANCHOR_SIGNAL_DATE,
        held_count=int(len(orig_df)),
        unallocated_count=int(len(recovered_df) - len(orig_df)),
        total_universe_count=int(len(recovered_df)),
        max_score_diff=max_score_diff,
        exact_shares_match=exact_shares_match,
        manifest=manifest,
    )
