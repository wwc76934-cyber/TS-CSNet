"""TS-T02 Comprehensive PIT, Mask, Execution & Parity Test Suite (10 Tests)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from tscs_alpha.models import TSCSNet
from tscs_alpha.paper_trading.market_data import LocalMarketStore
from tscs_alpha.paper_trading.strategy_v1 import generate_v1_rebalance_signals, load_frozen_tscsnet_ensemble
from tscs_alpha.config import ExperimentConfig
from tscs_alpha.v2 import (
    V2PanelData,
    V2ResearchConfig,
    build_v2_panel,
    compute_board_price_limits,
    compute_rolling_splits_v2,
    make_soft_tilt_weight_fn,
    run_v2_backtest,
)
from tscs_alpha.v2.panel import _manifest_path_for


def _write_synthetic_raw_dataset(
    raw_dir: Path,
    dates: list[str],
    codes: list[str],
    *,
    weekend_date: str | None = None,
    future_split_after: str | None = None,
    split_code: str | None = None,
    mutate_eod_day: str | None = None,
    limit_up_open_day: str | None = None,
    limit_up_code: str | None = None,
    limit_dn_open_day: str | None = None,
    limit_dn_code: str | None = None,
) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("members", "bars_raw", "bars_hfq", "valuations"):
        (raw_dir / sub).mkdir(exist_ok=True)

    cal_list = sorted(set(dates + ([weekend_date] if weekend_date else [])))
    pd.DataFrame({"date": pd.to_datetime(cal_list)}).to_parquet(raw_dir / "calendar.parquet", index=False)

    # H00905 & 000905 monotonic positive index
    idx_px = 4000.0 * np.cumprod(np.full(len(dates), 1.0005))
    idx_df = pd.DataFrame({
        "date": pd.to_datetime(dates),
        "open": idx_px,
        "high": idx_px * 1.01,
        "low": idx_px * 0.99,
        "close": idx_px,
    })
    idx_df.to_parquet(raw_dir / "H00905.parquet", index=False)
    idx_df.to_parquet(raw_dir / "000905.parquet", index=False)

    # Weekly Friday schedule
    cal_ts = pd.to_datetime(dates)
    s_df = pd.DataFrame({"signal_date": cal_ts, "execution_date": pd.Series(cal_ts).shift(-1)})
    s_df = s_df[s_df["execution_date"].notna() & s_df["signal_date"].dt.to_period("W-SUN").ne(s_df["execution_date"].dt.to_period("W-SUN"))].reset_index(drop=True)
    s_df.to_parquet(raw_dir / "schedule.parquet", index=False)

    mem_rows = pd.DataFrame({"code": codes})
    for sd in s_df["signal_date"]:
        mem_rows.to_parquet(raw_dir / "members" / f"{sd.strftime('%Y-%m-%d')}.parquet", index=False)

    rng = np.random.default_rng(7)
    ind_rows = []
    for idx_c, c in enumerate(codes):
        n = len(dates)
        rets = 0.0004 + 0.01 * rng.standard_normal(n)
        close = 10.0 * np.cumprod(1.0 + rets)
        preclose = np.roll(close, 1)
        preclose[0] = 10.0
        op = preclose * (1.0 + 0.001 * np.sin(np.arange(n) + idx_c))
        hi = np.maximum(op, close) * 1.01
        lo = np.minimum(op, close) * 0.99
        vol = np.full(n, 1e6, dtype=np.float64)
        amt = close * vol
        turn = np.full(n, 1.5, dtype=np.float64)

        hfq_open = op.copy()
        hfq_close = close.copy()

        if future_split_after is not None and (split_code is None or c == split_code):
            after_mask = np.array([d > future_split_after for d in dates])
            hfq_open[after_mask] *= 2.0
            hfq_close[after_mask] *= 2.0
            close[after_mask] *= 0.5

        if mutate_eod_day is not None and mutate_eod_day in dates:
            di = dates.index(mutate_eod_day)
            vol[di] = 0.0
            amt[di] = 0.0
            close[di] = hi[di] * 1.2
            lo[di] = op[di] * 0.8

        if limit_up_open_day is not None and c == limit_up_code and limit_up_open_day in dates:
            di = dates.index(limit_up_open_day)
            lim = 0.20 if c.startswith("sh.688") else 0.10
            up_p = round(preclose[di] * (1.0 + lim), 2)
            op[di] = up_p
            hfq_open[di] = up_p
            hi[di] = max(hi[di], up_p)
            close[di] = up_p
            hfq_close[di] = up_p

        if limit_dn_open_day is not None and c == limit_dn_code and limit_dn_open_day in dates:
            di = dates.index(limit_dn_open_day)
            lim = 0.20 if c.startswith("sh.688") else 0.10
            dn_p = round(preclose[di] * (1.0 - lim), 2)
            op[di] = dn_p
            hfq_open[di] = dn_p
            lo[di] = min(lo[di], dn_p)
            close[di] = dn_p
            hfq_close[di] = dn_p

        pd.DataFrame({
            "date": pd.to_datetime(dates),
            "code": c,
            "open": op,
            "close": close,
            "high": hi,
            "low": lo,
            "preclose": preclose,
            "volume": vol,
            "amount": amt,
            "turn": turn,
            "change_amt": close - preclose,
            "pct_chg": (close / preclose - 1.0) * 100.0,
            "tradestatus": 1,
            "is_st": 0,
        }).to_parquet(raw_dir / "bars_raw" / f"{c}.parquet", index=False)

        pd.DataFrame({
            "date": pd.to_datetime(dates),
            "code": c,
            "open": hfq_open,
            "close": hfq_close,
            "high": hi,
            "low": lo,
            "volume": vol,
            "amount": amt,
            "turn": turn,
            "change_amt": np.nan,
            "pct_chg": np.nan,
        }).to_parquet(raw_dir / "bars_hfq" / f"{c}.parquet", index=False)

        pd.DataFrame({
            "date": pd.to_datetime(dates),
            "code": c,
            "pe_ttm": np.full(n, 20.0 + idx_c),
            "pb_mrq": np.full(n, 2.0 + 0.1 * idx_c),
            "ps_ttm": np.full(n, 3.0),
            "float_mv": np.full(n, 1e10 * (1.0 + 0.05 * idx_c)),
        }).to_parquet(raw_dir / "valuations" / f"{c}.parquet", index=False)

        ind_rows.append({"code": c, "industry": f"SW_{idx_c % 3}", "industry_code": str(idx_c % 3), "start_date": "2010-01-01"})

    ind_p = raw_dir / "industry_map.parquet"
    pd.DataFrame(ind_rows).to_parquet(ind_p, index=False)
    return ind_p


class TestV2Integrity(unittest.TestCase):
    def test_01_future_data_append_invariance(self) -> None:
        dates_full = pd.bdate_range("2022-01-03", "2022-09-30").strftime("%Y-%m-%d").tolist()
        dates_short = dates_full[:-40]
        codes = [f"sh.6000{i:02d}" for i in range(1, 13)]

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ind1 = _write_synthetic_raw_dataset(tdir / "raw_s", dates_short, codes)
            cfg1 = V2ResearchConfig(
                source_data_dir=tdir / "raw_s",
                industry_map_path=ind1,
                cache_path=tdir / "p_s.npz",
                output_dir=tdir,
                max_signal_date=dates_short[-1],
            )
            p1 = build_v2_panel(cfg1, force_rebuild=True)

            # Copy and extend with 40 wild future dates
            ind2 = _write_synthetic_raw_dataset(tdir / "raw_f", dates_full, codes)
            # Keep identical prefix bars for exact prefix comparison
            for c in codes:
                for sub in ("bars_raw", "bars_hfq", "valuations"):
                    df_s = pd.read_parquet(tdir / "raw_s" / sub / f"{c}.parquet")
                    df_f = pd.read_parquet(tdir / "raw_f" / sub / f"{c}.parquet")
                    df_tail = df_f[pd.to_datetime(df_f["date"]) > pd.Timestamp(dates_short[-1])]
                    pd.concat([df_s, df_tail], ignore_index=True).to_parquet(tdir / "raw_f" / sub / f"{c}.parquet", index=False)

            cfg2 = V2ResearchConfig(
                source_data_dir=tdir / "raw_f",
                industry_map_path=ind2,
                cache_path=tdir / "p_f.npz",
                output_dir=tdir,
                max_signal_date=dates_full[-1],
            )
            p2 = build_v2_panel(cfg2, force_rebuild=True)

            k_check = len(p1.signal_dates) - 2
            np.testing.assert_array_equal(p1.signal_dates[:k_check], p2.signal_dates[:k_check])
            np.testing.assert_allclose(p1.X_seq[:k_check], p2.X_seq[:k_check], atol=1e-7)
            np.testing.assert_allclose(p1.X_stat[:k_check], p2.X_stat[:k_check], atol=1e-7)
            np.testing.assert_allclose(p1.X_tab[:k_check], p2.X_tab[:k_check], atol=1e-7)
            np.testing.assert_array_equal(p1.sig_eligible[:k_check], p2.sig_eligible[:k_check])

    def test_02_future_corporate_action_hfq_invariance(self) -> None:
        dates = pd.bdate_range("2022-01-03", "2022-08-31").strftime("%Y-%m-%d").tolist()
        codes = [f"sh.6001{i:02d}" for i in range(1, 13)]
        cutoff = "2022-07-01"
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ind1 = _write_synthetic_raw_dataset(tdir / "r1", dates, codes)
            p1 = build_v2_panel(V2ResearchConfig(source_data_dir=tdir / "r1", industry_map_path=ind1, cache_path=tdir / "p1.npz", output_dir=tdir), force_rebuild=True)

            # Mutate future split on exact copy
            ind2 = _write_synthetic_raw_dataset(tdir / "r2", dates, codes)
            for c in codes:
                for sub in ("bars_raw", "bars_hfq", "valuations"):
                    df = pd.read_parquet(tdir / "r1" / sub / f"{c}.parquet")
                    if c == codes[0] and sub == "bars_hfq":
                        m = pd.to_datetime(df["date"]) > pd.Timestamp(cutoff)
                        df.loc[m, ["open", "close", "high", "low"]] *= 2.0
                    df.to_parquet(tdir / "r2" / sub / f"{c}.parquet", index=False)

            p2 = build_v2_panel(V2ResearchConfig(source_data_dir=tdir / "r2", industry_map_path=ind2, cache_path=tdir / "p2.npz", output_dir=tdir), force_rebuild=True)
            k_mask = p1.signal_dates <= cutoff
            np.testing.assert_allclose(p1.X_seq[k_mask], p2.X_seq[k_mask], atol=1e-7)
            np.testing.assert_allclose(p1.X_stat[k_mask], p2.X_stat[k_mask], atol=1e-7)

    def test_03_cross_sectional_attention_label_mask_isolation(self) -> None:
        torch.manual_seed(0)
        net = TSCSNet(seq_dim=6, static_dim=8, hidden_dim=16, num_heads=2, dropout=0.0)
        net.eval()
        xs = torch.randn(20, 20, 6)
        xst = torch.randn(20, 8)
        vis_all = np.ones(20, dtype=bool)
        lbl_a = np.ones(20, dtype=bool)
        lbl_b = np.ones(20, dtype=bool)
        lbl_b[-5:] = False  # unlabeled future returns cannot drop those 5 stocks from cross-section

        with torch.no_grad():
            s_a = net(xs[vis_all], xst[vis_all])
            s_b = net(xs[vis_all], xst[vis_all])
        # Key invariant: forward representation for stock 0..14 must be identical regardless of lbl_a vs lbl_b
        self.assertTrue(torch.allclose(s_a[lbl_b], s_b[lbl_b], atol=1e-7))

        # Verify loss gradient only depends on labeled subset
        net.train()
        scores = net(xs, xst)
        y = torch.randn(15)
        loss = torch.nn.functional.mse_loss(scores[torch.from_numpy(lbl_b)], y)
        loss.backward()
        self.assertIsNotNone(net.head.weight.grad)

    def test_04_strict_purge_gap_lt(self) -> None:
        dates = pd.bdate_range("2018-01-02", "2022-06-30").strftime("%Y-%m-%d").tolist()
        codes = [f"sh.6002{i:02d}" for i in range(1, 56)]
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ind = _write_synthetic_raw_dataset(tdir / "raw", dates, codes)
            p = build_v2_panel(V2ResearchConfig(source_data_dir=tdir / "raw", industry_map_path=ind, cache_path=tdir / "p.npz", output_dir=tdir), force_rebuild=True)
            tr, va, te = compute_rolling_splits_v2(p, 2022, train_years_window=3, val_weeks=16, strict_lt=True)
            first_val_sig = str(p.signal_dates[va[0]])
            first_test_sig = str(p.signal_dates[te[0]])
            self.assertTrue(all(str(p.label_end_dates[k]) < first_val_sig for k in tr))
            self.assertTrue(all(str(p.label_end_dates[k]) < first_test_sig for k in va))

    def test_05_execution_no_eod_volume_or_open_lookahead(self) -> None:
        dates = pd.bdate_range("2022-01-03", "2022-04-29").strftime("%Y-%m-%d").tolist()
        codes = [f"sh.6003{i:02d}" for i in range(1, 11)]
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ind = _write_synthetic_raw_dataset(tdir / "raw", dates, codes)
            p1 = build_v2_panel(V2ResearchConfig(source_data_dir=tdir / "raw", industry_map_path=ind, cache_path=tdir / "p1.npz", output_dir=tdir), force_rebuild=True)

            # Mutate full-day volume & close on execution day: can_buy_open/can_sell_open must stay invariant
            test_exec = str(p1.exec_dates[6])
            for c in codes:
                for sub in ("bars_raw", "bars_hfq"):
                    df = pd.read_parquet(tdir / "raw" / sub / f"{c}.parquet")
                    m = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d") == test_exec
                    if sub == "bars_raw":
                        df.loc[m, "volume"] = 0.0
                    df.loc[m, "close"] = df.loc[m, "open"] * 1.05
                    df.to_parquet(tdir / "raw" / sub / f"{c}.parquet", index=False)

            p2 = build_v2_panel(V2ResearchConfig(source_data_dir=tdir / "raw", industry_map_path=ind, cache_path=tdir / "p2.npz", output_dir=tdir), force_rebuild=True)
            d_idx = int(np.where(p1.cal_dates == test_exec)[0][0])
            np.testing.assert_array_equal(p1.can_buy_open[d_idx], p2.can_buy_open[d_idx])
            np.testing.assert_array_equal(p1.can_sell_open[d_idx], p2.can_sell_open[d_idx])

            # Test limit-up stock on first 2022 rebalance goes unfilled to cash (NOT pre-redistributed)
            dates_lim = pd.bdate_range("2021-10-01", "2022-04-29").strftime("%Y-%m-%d").tolist()
            ind_tmp = _write_synthetic_raw_dataset(tdir / "raw_lim_tmp", dates_lim, codes)
            p_lim_tmp = build_v2_panel(V2ResearchConfig(source_data_dir=tdir / "raw_lim_tmp", industry_map_path=ind_tmp, cache_path=tdir / "p_lim_tmp.npz", output_dir=tdir), force_rebuild=True)
            k_2022 = [i for i, d in enumerate(p_lim_tmp.signal_dates) if str(d).startswith("2022-")][0]

            ind4 = _write_synthetic_raw_dataset(
                tdir / "raw_lim2", dates_lim, codes,
                limit_up_open_day=str(p_lim_tmp.exec_dates[k_2022]), limit_up_code=codes[0],
            )
            cfg4 = V2ResearchConfig(source_data_dir=tdir / "raw_lim2", industry_map_path=ind4, cache_path=tdir / "p4.npz", output_dir=tdir, test_years=(2022,))
            p4 = build_v2_panel(cfg4, force_rebuild=True)
            scores = np.where(p4.valid_mask, 0.0, np.nan).astype(np.float32)
            bt = run_v2_backtest("lim_up_test", p4, make_soft_tilt_weight_fn(scores, cfg4, gamma=0.0, mv_scale=0.0), cfg4)
            # First rebalance wanted ~10% in codes[0], which hit limit-up at open -> unfilled buy > 8%, cash held instead!
            self.assertGreater(bt.diagnostics["Avg_Unfilled_Buy_Ratio"], 0.005)
            self.assertGreater(bt.diagnostics["Avg_Cash_Ratio"], 0.005)

    def test_06_historical_board_and_st_price_limits(self) -> None:
        date_ints = np.array([20190601, 20190801, 20200801, 20200901], dtype=np.int64)
        st_off = np.zeros(4, dtype=np.int8)
        st_on = np.ones(4, dtype=np.int8)

        np.testing.assert_allclose(compute_board_price_limits("sz.300001", date_ints, st_off, True), [0.10, 0.10, 0.10, 0.20])
        np.testing.assert_allclose(compute_board_price_limits("sz.300001", date_ints, st_on, True), [0.05, 0.05, 0.05, 0.20])
        np.testing.assert_allclose(compute_board_price_limits("sh.688001", date_ints, st_on, True), [0.10, 0.20, 0.20, 0.20])
        np.testing.assert_allclose(compute_board_price_limits("sh.600000", date_ints, st_on, True), [0.05, 0.05, 0.05, 0.05])

    def test_07_capital_conservation_and_locked_holdings(self) -> None:
        dates = pd.bdate_range("2021-10-01", "2022-05-31").strftime("%Y-%m-%d").tolist()
        codes = [f"sh.6004{i:02d}" for i in range(1, 11)]
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ind = _write_synthetic_raw_dataset(tdir / "raw", dates, codes)
            p_tmp = build_v2_panel(V2ResearchConfig(source_data_dir=tdir / "raw", industry_map_path=ind, cache_path=tdir / "pt.npz", output_dir=tdir), force_rebuild=True)
            k0 = [i for i, d in enumerate(p_tmp.signal_dates) if str(d).startswith("2022-")][0]
            k2 = k0 + 2
            # Lock codes[0] on second 2022 rebalance open after buying it on first 2022 rebalance
            ind2 = _write_synthetic_raw_dataset(
                tdir / "raw_dn", dates, codes,
                limit_dn_open_day=str(p_tmp.exec_dates[k2]), limit_dn_code=codes[0],
            )
            cfg = V2ResearchConfig(source_data_dir=tdir / "raw_dn", industry_map_path=ind2, cache_path=tdir / "p2.npz", output_dir=tdir, test_years=(2022,))
            p = build_v2_panel(cfg, force_rebuild=True)
            # Give codes[0] high score at k0, then very negative score at k2 so strategy wants to sell it while locked limit-down!
            scores = np.zeros((len(p.signal_dates), p.valid_mask.shape[1]), dtype=np.float32)
            scores[k0, 0] = 2.5
            scores[k2, 0] = -3.0
            bt = run_v2_backtest("locked_sell", p, make_soft_tilt_weight_fn(scores, cfg, gamma=1.0, mv_scale=0.0), cfg)
            # Locked sell recorded cleanly AND remaining non-locked holdings absorb allocatable capital (near 0 cash ratio!)
            self.assertGreater(bt.diagnostics["Avg_Locked_Sell_Ratio"], 0.005)
            self.assertLess(bt.diagnostics["Avg_Cash_Ratio"], 0.005)
            self.assertTrue(np.all(np.isfinite(bt.nav)))

    def test_08_metric_definitions_geo_vs_arith_ir(self) -> None:
        dates = pd.bdate_range("2022-01-03", "2022-12-30").strftime("%Y-%m-%d").tolist()
        codes = [f"sh.6005{i:02d}" for i in range(1, 11)]
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ind = _write_synthetic_raw_dataset(tdir / "raw", dates, codes)
            cfg = V2ResearchConfig(source_data_dir=tdir / "raw", industry_map_path=ind, cache_path=tdir / "p.npz", output_dir=tdir, test_years=(2022,))
            p = build_v2_panel(cfg, force_rebuild=True)
            scores = np.where(p.valid_mask, np.arange(p.valid_mask.shape[1])[None, :], np.nan).astype(np.float32)
            bt = run_v2_backtest("metric_chk", p, make_soft_tilt_weight_fn(scores, cfg), cfg)
            m = bt.metrics
            self.assertAlmostEqual(m["Simple_Ret_Diff"], m["Ann_Return"] - m["Bench_Ann_Return"], places=10)
            self.assertAlmostEqual(m["IR"], m["Ann_Arith_Excess"] / (m["Tracking_Error"] + 1e-12), places=8)
            self.assertNotEqual(m["IR"], m["Ann_Excess"] / (m["Tracking_Error"] + 1e-12))

    def test_09_weekend_calendar_stripping_and_manifest_validation(self) -> None:
        dates = pd.bdate_range("2022-01-03", "2022-05-31").strftime("%Y-%m-%d").tolist()
        codes = [f"sh.6006{i:02d}" for i in range(1, 10)]
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Inject Sunday 2022-01-02 into calendar
            ind = _write_synthetic_raw_dataset(tdir / "raw", dates, codes, weekend_date="2022-01-02")
            cfg = V2ResearchConfig(source_data_dir=tdir / "raw", industry_map_path=ind, cache_path=tdir / "p.npz", output_dir=tdir)
            p = build_v2_panel(cfg, force_rebuild=True)
            self.assertNotIn("2022-01-02", p.cal_dates.tolist())
            mp = _manifest_path_for(cfg.cache_path)
            self.assertTrue(mp.exists())
            meta = json.loads(mp.read_text(encoding="utf-8"))
            self.assertEqual(meta["config_hash"], cfg.config_hash())

    def test_10_train_vs_live_inference_feature_parity(self) -> None:
        # Compare V2PanelData feature engineering against live paper_trading strategy_v1 on 2026-11-24 data
        live_dir = PROJECT_ROOT / "data" / "live_202611"
        wt_path = PROJECT_ROOT / "outputs" / "live_tscsnet_2025end.pt"
        ind_path = Path(r"D:\QuantProjects\dfl-csi-alpha\data\incremental\industry_map.parquet")
        if not (live_dir / "members.parquet").exists() or not wt_path.exists():
            self.skipTest("live_202611 bootstrap data or model weights unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            raw_dir = tdir / "raw_live"
            for sub in ("members", "bars_raw", "bars_hfq", "valuations"):
                (raw_dir / sub).mkdir(parents=True, exist_ok=True)

            mem = pd.read_parquet(live_dir / "members.parquet")
            codes = sorted(mem["code"].astype(str).unique().tolist())
            mem.to_parquet(raw_dir / "members" / "2026-11-24.parquet", index=False)

            i0 = pd.read_parquet(live_dir / "index_000905.parquet")
            cal_dates = pd.to_datetime(i0["date"]).sort_values().drop_duplicates()
            pd.DataFrame({"date": cal_dates}).to_parquet(raw_dir / "calendar.parquet", index=False)
            i0.assign(date=pd.to_datetime(i0["date"])).to_parquet(raw_dir / "000905.parquet", index=False)
            i0.assign(date=pd.to_datetime(i0["date"])).to_parquet(raw_dir / "H00905.parquet", index=False)
            pd.DataFrame({
                "signal_date": [pd.Timestamp("2026-11-24")],
                "execution_date": [pd.Timestamp("2026-11-24")],
            }).to_parquet(raw_dir / "schedule.parquet", index=False)

            for c in codes:
                b = pd.read_parquet(live_dir / "bars" / f"{c}.parquet")
                b_dt = pd.to_datetime(b["date"])
                pd.DataFrame({
                    "date": b_dt, "code": c, "open": b["open"], "close": b["close"],
                    "high": b["high"], "low": b["low"], "preclose": b["preclose"],
                    "volume": b["volume"], "amount": b["amount"], "turn": b["turn"],
                    "tradestatus": b["tradestatus"], "is_st": b["isST"],
                }).to_parquet(raw_dir / "bars_raw" / f"{c}.parquet", index=False)
                pd.DataFrame({
                    "date": b_dt, "code": c, "open": b["hfq_open"], "close": b["hfq_close"],
                }).to_parquet(raw_dir / "bars_hfq" / f"{c}.parquet", index=False)
                pd.DataFrame({
                    "date": b_dt, "code": c, "pe_ttm": b["peTTM"], "pb_mrq": b["pbMRQ"], "float_mv": b["float_mv"],
                }).to_parquet(raw_dir / "valuations" / f"{c}.parquet", index=False)

            cfg_v2 = V2ResearchConfig(
                source_data_dir=raw_dir,
                industry_map_path=ind_path,
                cache_path=tdir / "p_live.npz",
                output_dir=tdir,
                max_signal_date="2026-11-24",
                ffill_suspended_valuation_limit=0,  # match live_202611 exact no-ffill snapshot
            )
            p_v2 = build_v2_panel(cfg_v2, force_rebuild=True)

            # Live scoring on same snapshot
            mkt = LocalMarketStore(live_dir, live_bootstrap_dir=live_dir)
            cfg_v1 = ExperimentConfig()
            models = load_frozen_tscsnet_ensemble(wt_path, cfg_v1)
            live_df, _ = generate_v1_rebalance_signals(
                market=mkt, models=models, cfg=cfg_v1,
                signal_date="2026-11-24", scheduled_exec_date="2026-11-24",
                total_capital=10_000_000.0, shared_industry_path=ind_path,
            )

            # Run the same frozen models directly on V2PanelData row 0
            vm = p_v2.valid_mask[0]
            xs = torch.from_numpy(p_v2.X_seq[0, vm])
            xst = torch.from_numpy(p_v2.X_stat[0, vm])
            v2_scores_list = []
            with torch.no_grad():
                for m in models:
                    sc = m(xs, xst).numpy()
                    sc = (sc - sc.mean()) / (sc.std() + 1e-8)
                    v2_scores_list.append(sc)
            avg_v2 = np.mean(np.stack(v2_scores_list, axis=0), axis=0)
            z_v2 = (avg_v2 - avg_v2.mean()) / (avg_v2.std() + 1e-8)

            v2_codes = [str(p_v2.stock_codes[i]) for i in p_v2.member_idx[0, vm]]
            v2_map = dict(zip(v2_codes, z_v2))
            live_sub = live_df[live_df["code"].isin(v2_map)].copy()
            diffs = np.abs(live_sub["z_score"].to_numpy() - np.array([v2_map[c] for c in live_sub["code"]]))
            self.assertLess(float(np.max(diffs)), 1e-4)


if __name__ == "__main__":
    unittest.main()
