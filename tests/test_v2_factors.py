"""Unit tests for TS-T03 Factor Statistical Inference, Neutralization & Fama-MacBeth."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from tscs_alpha.v2 import V2PanelData
from tscs_alpha.v2.factors import (
    block_bootstrap_ci,
    evaluate_single_factor,
    newey_west_tstat,
    neutralize_cross_section,
    run_fama_macbeth,
)


def _dummy_panel(k_cnt: int = 30, n_stocks: int = 120) -> V2PanelData:
    dates = []
    for k in range(k_cnt):
        yr = 2015 if k < 20 else 2023
        mo = ((k % 12) + 1)
        day = 10 + (k % 15)
        dates.append(f"{yr}-{mo:02d}-{day:02d}")
    sig_dates = np.array(dates, dtype="<U10")
    vm = np.ones((k_cnt, n_stocks), dtype=bool)
    inds = np.tile(np.arange(4, dtype=np.int16), n_stocks // 4)
    ind_id = np.tile(inds[None, :], (k_cnt, 1))
    mem = np.tile(np.arange(n_stocks, dtype=np.int32)[None, :], (k_cnt, 1))
    zeros_k = np.zeros(k_cnt, dtype=np.int32)
    return V2PanelData(
        signal_dates=sig_dates,
        exec_dates=sig_dates,
        label_end_dates=sig_dates,
        signal_cal_idx=zeros_k,
        exec_cal_idx=zeros_k,
        label_end_cal_idx=zeros_k,
        member_idx=mem,
        valid_mask=vm,
        sig_eligible=vm,
        label_valid=vm,
        X_seq=np.zeros((k_cnt, n_stocks, 20, 6), dtype=np.float32),
        X_stat=np.zeros((k_cnt, n_stocks, 8), dtype=np.float32),
        X_tab=np.zeros((k_cnt, n_stocks, 26), dtype=np.float32),
        y_raw=np.zeros((k_cnt, n_stocks), dtype=np.float32),
        y_norm=np.zeros((k_cnt, n_stocks), dtype=np.float32),
        y_rank=np.zeros((k_cnt, n_stocks), dtype=np.float32),
        raw_float_mv=np.ones((k_cnt, n_stocks), dtype=np.float64),
        trailing_amt_20d=np.ones((k_cnt, n_stocks), dtype=np.float64),
        industry_id=ind_id,
        industry_names=np.array(["I0", "I1", "I2", "I3"], dtype="<U32"),
        cal_dates=sig_dates,
        stock_codes=np.array([f"sh.60{i:04d}" for i in range(n_stocks)], dtype="<U12"),
        hfq_open=np.ones((k_cnt, n_stocks), dtype=np.float32),
        hfq_close=np.ones((k_cnt, n_stocks), dtype=np.float32),
        can_buy_open=np.ones((k_cnt, n_stocks), dtype=bool),
        can_sell_open=np.ones((k_cnt, n_stocks), dtype=bool),
        last_active_cal_idx=np.full(n_stocks, k_cnt - 1, dtype=np.int32),
        bench_h00905=np.ones(k_cnt, dtype=np.float64),
        bench_000905=np.ones(k_cnt, dtype=np.float64),
    )


class TestV2Factors(unittest.TestCase):
    def test_newey_west_tstat_accounts_for_autocorrelation(self) -> None:
        rng = np.random.default_rng(123)
        eps = rng.normal(0.0, 1.0, size=200)
        ar = np.empty(200)
        ar[0] = eps[0]
        for i in range(1, 200):
            ar[i] = 0.7 * ar[i - 1] + eps[i]
        ar = ar + 0.3
        mu, se_nw, t_nw, p_nw = newey_west_tstat(ar, max_lag=4)
        se_naive = float(np.std(ar, ddof=1) / np.sqrt(len(ar)))
        self.assertGreater(se_nw, se_naive * 1.4)
        self.assertAlmostEqual(mu / se_nw, t_nw, places=8)
        self.assertGreater(p_nw, 0.0)
        self.assertLess(p_nw, 1.0)

    def test_block_bootstrap_ci_reproducible(self) -> None:
        rng = np.random.default_rng(9)
        s = rng.normal(0.05, 0.08, size=100)
        r1 = block_bootstrap_ci(s, block_len=4, n_boot=500, seed=42)
        r2 = block_bootstrap_ci(s, block_len=4, n_boot=500, seed=42)
        self.assertEqual(r1["mean_ci95_lo"], r2["mean_ci95_lo"])
        self.assertLessEqual(r1["mean_ci95_lo"], r1["mean"])
        self.assertLessEqual(r1["mean"], r1["mean_ci95_hi"])
        self.assertLessEqual(r1["ir_ci95_lo"], r1["ir_ann"])
        self.assertLessEqual(r1["ir_ann"], r1["ir_ci95_hi"])

    def test_neutralize_cross_section_orthogonality(self) -> None:
        rng = np.random.default_rng(7)
        n = 200
        valid = np.ones(n, dtype=bool)
        ind = np.arange(n) % 5
        size = rng.normal(0.0, 1.0, size=n)
        raw = 1.5 * size + (ind - 2.0) + rng.normal(0.0, 0.5, size=n)
        resid = neutralize_cross_section(raw, valid, industry_id=ind, size_vals=size)
        self.assertAlmostEqual(float(np.corrcoef(resid, size)[0, 1]), 0.0, places=6)
        for g in range(5):
            self.assertAlmostEqual(float(resid[ind == g].mean()), 0.0, places=6)

    def test_run_fama_macbeth_recovers_slope(self) -> None:
        rng = np.random.default_rng(11)
        panel = _dummy_panel(k_cnt=30, n_stocks=120)
        f1 = rng.normal(0.0, 1.0, size=(30, 120))
        f2 = rng.normal(0.0, 1.0, size=(30, 120))
        # Planted true biweekly return = +0.008 * f1 + 0.001 * ind + noise
        ind_eff = (panel.industry_id - 1.5) * 0.003
        y = 0.008 * f1 + ind_eff + rng.normal(0.0, 0.005, size=(30, 120))
        panel.y_raw = y.astype(np.float32)

        fm = run_fama_macbeth({"f1": f1, "f2": f2}, panel, np.arange(30), include_industry_dummies=True)
        row_f1 = fm[fm["Factor"] == "f1"].iloc[0]
        row_f2 = fm[fm["Factor"] == "f2"].iloc[0]
        # 0.008 return = +0.80% per 1-SD exposure
        self.assertAlmostEqual(float(row_f1["FM_Mean_Slope_Pct"]), 0.80, delta=0.10)
        self.assertGreater(float(row_f1["HAC_t"]), 10.0)
        self.assertLess(abs(float(row_f2["FM_Mean_Slope_Pct"])), 0.15)

    def test_evaluate_single_factor_dev_locked_direction(self) -> None:
        rng = np.random.default_rng(5)
        panel = _dummy_panel(k_cnt=30, n_stocks=100)
        f = rng.normal(0.0, 1.0, size=(30, 100))
        y = np.empty((30, 100), dtype=np.float32)
        # Positive IC on DEV (k=0..19 -> year 2015), strongly negative IC on CONFIRM (k=20..29 -> year 2023)
        y[:20] = (0.01 * f[:20] + rng.normal(0.0, 0.01, size=(20, 100))).astype(np.float32)
        y[20:] = (-0.02 * f[20:] + rng.normal(0.0, 0.01, size=(10, 100))).astype(np.float32)
        panel.y_raw = y

        sum_rows, _, _ = evaluate_single_factor(
            "test_f", f, panel, np.arange(30), dev_years=[2015], confirm_years=[2023]
        )
        df = {r["Split"]: r for r in sum_rows}
        # Direction MUST be locked +1 from DEV, so CONFIRM keeps its negative RankIC (no ex-post flipping!)
        self.assertEqual(df["DEV_2013_2021"]["Direction"], 1.0)
        self.assertGreater(df["DEV_2013_2021"]["RankIC"], 0.3)
        self.assertLess(df["CONFIRM_2022_2025"]["RankIC"], -0.3)


if __name__ == "__main__":
    unittest.main()
