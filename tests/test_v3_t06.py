"""Unit tests for TS-T06 V3 utilities (independent metrics, execution engine, PIT rules)."""

import unittest

import numpy as np

from tscs_alpha.v3.evaluation import newey_west_t, perf_slice, rank_ic, simple_execution_engine
from tscs_alpha.v3.text_data.cninfo import normalize, to_beijing
from tscs_alpha.v3.text_data.pit import available_signal_date, first_tradable_date, time_precision


class TestMetrics(unittest.TestCase):
    def test_perf_slice_identity_and_beta(self):
        rng = np.random.default_rng(0)
        rb = rng.normal(0.0005, 0.01, 500)
        rs = 0.8 * rb + 0.0002 + rng.normal(0, 0.002, 500)
        dates = np.array([f"2020-{1 + i // 40:02d}-{1 + i % 28:02d}" for i in range(500)])
        dates = np.sort(dates)
        b = np.cumprod(1 + rb)
        s = np.cumprod(1 + rs)
        m = perf_slice(dates, s, b, dates[0], dates[-1])
        self.assertAlmostEqual(m["Beta"], 0.8, delta=0.03)
        self.assertAlmostEqual(m["IR"], m["Ann_Arith_Excess"] / m["TE"], places=10)
        self.assertAlmostEqual(m["Total_Excess_Geo"], s[-1] / b[-1] - 1.0, places=10)
        same = perf_slice(dates, b, b, dates[0], dates[-1])
        self.assertAlmostEqual(same["Total_Excess_Geo"], 0.0, places=12)

    def test_newey_west_reduces_to_iid_without_lags(self):
        x = np.random.default_rng(1).normal(0.1, 1.0, 2000)
        r = newey_west_t(x, lag=0)
        self.assertAlmostEqual(r["t"], x.mean() / (x.std(ddof=0) / np.sqrt(len(x))), places=6)

    def test_rank_ic(self):
        s = np.arange(100.0)
        self.assertAlmostEqual(rank_ic(s, s ** 3), 1.0)
        self.assertAlmostEqual(rank_ic(s, -s), -1.0)
        y = s.copy()
        y[::7] = np.nan
        self.assertAlmostEqual(rank_ic(s, y), 1.0)


class TestEngine(unittest.TestCase):
    def test_buy_and_hold_matches_price_path_net_of_fee(self):
        D, S = 6, 2
        close = np.array([[10, 20], [11, 20], [12, 22], [12, 24], [13, 24], [14, 26]], dtype=float)
        opn = close.copy()
        ok = np.ones((D, S), dtype=bool)
        res = simple_execution_engine(np.arange(1, D), {1: {0: 0.5, 1: 0.5}}, opn, close, ok, ok, 0.001, lambda d: 0.0)
        # all cash is spent (buy amount scaled by 1/(1+fee)), so no cash is left
        expected_last = (0.5 / 1.001) * (14 / 11) + (0.5 / 1.001) * (26 / 20)
        self.assertAlmostEqual(res["nav"][-1], expected_last, places=9)

    def test_unbuyable_stays_cash_and_locked_is_kept(self):
        D, S = 4, 2
        px = np.full((D, S), 10.0)
        can_buy = np.ones((D, S), dtype=bool)
        can_buy[1, 1] = False
        ok = np.ones((D, S), dtype=bool)
        res = simple_execution_engine(np.arange(1, D), {1: {0: 0.5, 1: 0.5}}, px, px, can_buy, ok, 0.0, lambda d: 0.0)
        self.assertAlmostEqual(res["nav"][-1], 1.0)
        self.assertAlmostEqual(res["turnover"][0], 0.25)


class TestPIT(unittest.TestCase):
    days = ["2024-04-25", "2024-04-26", "2024-04-29", "2024-04-30", "2024-05-06"]

    def test_date_only_is_used_at_same_day_close_and_traded_next_open(self):
        self.assertEqual(time_precision("2024-04-26 00:00:00"), "date")
        self.assertEqual(available_signal_date("2024-04-26 00:00:00", self.days), "2024-04-26")
        self.assertEqual(first_tradable_date("2024-04-26 00:00:00", self.days), "2024-04-29")

    def test_after_close_timestamp_rolls_forward(self):
        self.assertEqual(available_signal_date("2024-04-26 18:30:00", self.days), "2024-04-29")
        self.assertEqual(first_tradable_date("2024-04-26 18:30:00", self.days), "2024-04-30")

    def test_weekend_and_holiday_roll_forward(self):
        self.assertEqual(available_signal_date("2024-05-01 00:00:00", self.days), "2024-05-06")
        self.assertEqual(available_signal_date("2024-04-30 00:00:00", self.days, lag_days=1), "2024-05-06")

    def test_normalize_never_invents_first_seen(self):
        raw = {"announcementId": "1", "announcementTitle": "<em>某</em>公司2024年半年度业绩预告修正公告",
               "announcementTime": 1714060800000, "adjunctUrl": "finalpage/x.PDF", "secName": "某公司"}
        r = normalize(raw, "600000", "sh", "yjyg", "2026-12-24 20:00:00")
        self.assertIsNone(r["first_seen_at"])
        self.assertTrue(r["revised_flag"])
        self.assertEqual(r["published_at"], to_beijing(1714060800000))
        self.assertEqual(r["published_at"], "2024-04-26 00:00:00")


if __name__ == "__main__":
    unittest.main()
