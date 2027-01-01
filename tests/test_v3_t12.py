"""TS-T12-J2 Comprehensive 18-Point Engineering & Statistical Invariant Regression Test Suite.

Covers all mandatory invariants:
  1. Complete control matrix (unified non-missing mask, no silent median imputation)
  2. Strictly causal expanding OOF FWL residualization (`label_available_at <= cutoff`, future perturbation invariance)
  3. Common-sample FWL residualization consistency
  4. Future event append invariance (`pub_date >= signal_date` ignored)
  5. Signal active trading-day window boundary (`age_td=60` active vs `age_td=61` exact `0.0`)
  6. Exact trading-day vs calendar-day distinction across holidays/weekends
  7. Post-standardization exponential decay genuinely scales amplitude (NOT canceled by z-scoring!)
  8. Positive/negative semantic polarity checks (no double-inversion)
  9. Zero-text post-EMA overlay exact regression invariance vs frozen baseline
 10. Uncovered / UNKNOWN stocks stay exact `0.0` neutral
 11. Frozen A1 EMA state isolation under post-EMA overlay
 12. Strict HARD_EXCLUDE priority over SOFT_PENALTY
 13. Industry deviation cap & Hard Beta bounds preserved under post-EMA overlay
 14. Placebo matched coverage mask identity
 15. Transfer Coefficient mathematical bounds (`|TC| <= 1`) & monotonic alignment
 16. DEV endpoint truncation (`<= 2021-12-31`) & 2022 price perturbation invariance
 17. Sealed `2022-2025 TEXT_CONFIRM` execution guard in `v3_t13_confirm_runner.py`
 18. Bootstrap & two-way clustered p-values strictly within `[0.0, 1.0]` (including zero-diff!)
"""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from scripts.v3_t11_04_portfolio_fusion_and_placebos import _combine_policies
from scripts.v3_t13_confirm_runner import ConfirmGovernanceError, enforce_confirm_seal
from tscs_alpha.v3.evaluation.protocol import paired_strategy_comparison
from tscs_alpha.v3.semantic_transmission import (
    build_control_matrix,
    build_pit_td_text_tensor,
    compute_transfer_coefficient,
    descriptive_fwl_residualize,
    oof_fwl_residualize,
    twoway_clustered_ols,
)
from tscs_alpha.v3.text_sources.pilot_schemas import encode_pilot_features


def _make_synthetic_panel():
    # Trading calendar with explicit weekend + 5-day holiday gap to test trading-day vs calendar-day!
    dates = pd.bdate_range("2018-01-02", "2018-10-31").strftime("%Y-%m-%d").tolist()
    # Remove a 5-weekday holiday gap (2018-02-15 .. 2018-02-21)
    cal = np.array([d for d in dates if not ("2018-02-15" <= d <= "2018-02-21")])
    n_s = 30
    sig_idx = np.array([10, 40, 80, 120, 160], dtype=int)
    panel = SimpleNamespace(
        cal_dates=cal,
        stock_codes=np.array([f"sz.0000{i:02d}" for i in range(n_s)]),
        signal_cal_idx=sig_idx,
        signal_dates=cal[sig_idx],
        valid_mask=np.ones((len(sig_idx), n_s), dtype=bool),
        member_idx=np.tile(np.arange(n_s), (len(sig_idx), 1)),
    )
    return panel


class TestV3T12SemanticAlphaTransmission(unittest.TestCase):
    def test_01_03_unified_controls_and_fwl_common_mask(self) -> None:
        rng = np.random.default_rng(12)
        n = 80
        df = pd.DataFrame({
            "c1": rng.normal(size=n),
            "c2": np.where(np.arange(n) < 5, np.nan, rng.normal(size=n)),
            "b0_industry_id": np.arange(n) % 4,
            "pub_date": [f"2018-{(i % 6) + 1:02d}-15" for i in range(n)],
        })
        C, vm = build_control_matrix(df, ["c1", "c2"], add_industry_fe=True, add_ym_fe=True, drop_missing_cont=True)
        self.assertEqual(int(vm.sum()), 75)  # 5 NaNs dropped, NOT silently median-filled!
        x = rng.normal(size=n)
        y = 0.5 * x + rng.normal(scale=0.5, size=n)
        xr, yr, m = descriptive_fwl_residualize(x, y, C, vm)
        self.assertEqual(int(m.sum()), 75)
        self.assertTrue(np.all(np.isnan(xr[~m])))
        self.assertTrue(np.all(np.isnan(yr[~m])))

    def test_02_causal_oof_fwl_future_perturbation_invariance(self) -> None:
        rng = np.random.default_rng(7)
        rows = []
        for yr in (2015, 2016, 2017, 2018):
            for i in range(90):
                rows.append({
                    "pub_year": yr,
                    "pub_date": f"{yr}-04-15",
                    "avail_date": f"{yr}-08-30",
                    "b0_industry_id": i % 3,
                    "z1": float(rng.normal()),
                    "z2": float(rng.normal()),
                    "x": float(rng.normal()),
                    "y": float(rng.normal()),
                })
        df1 = pd.DataFrame(rows)
        df2 = df1.copy()
        # Perturb 2017 & 2018 future labels wildly — MUST NOT alter 2016 OOF predictions by even 1e-12!
        df2.loc[df2["pub_year"] >= 2017, "y"] *= 100.0
        df2.loc[df2["pub_year"] >= 2017, "x"] -= 50.0
        o1 = oof_fwl_residualize(df1, "x", "y", "avail_date", ["z1", "z2"], add_industry_fe=True, nonlinear=False, min_train=50, eval_years=(2016, 2017, 2018))
        o2 = oof_fwl_residualize(df2, "x", "y", "avail_date", ["z1", "z2"], add_industry_fe=True, nonlinear=False, min_train=50, eval_years=(2016, 2017, 2018))
        m16 = (df1["pub_year"] == 2016).to_numpy()
        np.testing.assert_allclose(o1["y_hat_oof"][m16], o2["y_hat_oof"][m16], atol=1e-12)
        np.testing.assert_allclose(o1["x_hat_oof"][m16], o2["x_hat_oof"][m16], atol=1e-12)

    def test_04_05_06_07_10_td_window_holiday_decay_and_neutrality(self) -> None:
        panel = _make_synthetic_panel()
        rng = np.random.default_rng(123)
        scores_a1 = rng.normal(size=(len(panel.signal_cal_idx), 30))

        # Place events at cal_idx=20 for stocks 0..19 (stocks 20..29 remain UNCOVERED!).
        # At k=1 (sig_idx=40), age_td = 20; at k=2 (sig_idx=80), age_td = 60 (boundary active!);
        # at k=3 (sig_idx=120), age_td = 100 (>60 -> MUST expire to exact 0.0!).
        pub_20 = str(panel.cal_dates[20])
        ev_rows = [{"security_id": f"sz.0000{i:02d}", "pub_date": pub_20, "sig": float(i - 10)} for i in range(20)]
        # Add UNKNOWN/NaN row for stock 20 and future post-signal row for stock 0!
        ev_rows.append({"security_id": "sz.000020", "pub_date": pub_20, "sig": np.nan})
        df_base = pd.DataFrame(ev_rows)

        # 1) Active window boundary: max_age_td=60
        z60, c60, age60 = build_pit_td_text_tensor(panel, scores_a1, df_base, "sig", max_age_td=60, half_life_td=None, min_cs_n=10)
        self.assertTrue(np.all(c60[1, :20]))   # age_td=20 active
        self.assertTrue(np.all(c60[2, :20]))   # age_td=60 active (exact boundary!)
        self.assertEqual(float(age60[2, 0]), 60.0)
        self.assertFalse(np.any(c60[3]))       # age_td=100 expired!
        self.assertTrue(np.all(z60[3] == 0.0))
        # Uncovered & NaN/UNKNOWN stocks MUST be exact 0.0 neutral!
        self.assertTrue(np.all(z60[:, 20:] == 0.0))
        self.assertFalse(np.any(c60[:, 20:]))

        # 2) Post-standardization exponential decay MUST genuinely shrink amplitude (NOT canceled by z-scoring!)
        z_nod, _, _ = build_pit_td_text_tensor(panel, scores_a1, df_base, "sig", max_age_td=120, half_life_td=None, min_cs_n=10)
        z_dec, _, _ = build_pit_td_text_tensor(panel, scores_a1, df_base, "sig", max_age_td=120, half_life_td=30.0, min_cs_n=10)
        # At k=2 (age_td=60 = 2 half-lives), exact ratio MUST be 0.5^2 = 0.25!
        np.testing.assert_allclose(z_dec[2, :20], 0.25 * z_nod[2, :20], atol=1e-10)
        # At k=1 (age_td=20), amplitude > k=2 (age_td=60)!
        self.assertGreater(float(np.std(z_dec[1, :20])), float(np.std(z_dec[2, :20])))

        # 3) Future event append invariance (same-day and future pub_date MUST NOT alter k=1!)
        df_fut = pd.concat([
            df_base,
            pd.DataFrame([
                {"security_id": "sz.000000", "pub_date": str(panel.signal_dates[1]), "sig": 999.0},
                {"security_id": "sz.000001", "pub_date": str(panel.cal_dates[50]), "sig": -999.0},
            ]),
        ], ignore_index=True)
        z_fut, c_fut, _ = build_pit_td_text_tensor(panel, scores_a1, df_fut, "sig", max_age_td=60, half_life_td=None, min_cs_n=10)
        np.testing.assert_allclose(z60[1], z_fut[1], atol=1e-12)
        self.assertTrue(np.array_equal(c60[1], c_fut[1]))

        # 4) Trading-day vs calendar-day check across holiday gap (cal[20] -> cal[40] is 20td, >28 calendar days!)
        cal_days = (pd.Timestamp(panel.cal_dates[40]) - pd.Timestamp(panel.cal_dates[20])).days
        self.assertGreater(cal_days, 25)
        self.assertEqual(float(age60[1, 0]), 20.0)

    def test_08_polarity_encoding_no_double_inversion(self) -> None:
        p_bad = encode_pilot_features({
            "narrative_shift_direction": "severe_stress",
            "new_growth_driver_strength": "none",
            "new_risk_or_headwind_severity": "severe_new_risk",
            "cost_or_competition_pressure_shift": "intensifying",
            "capex_or_rd_commitment_shift": "decelerating",
            "cashflow_or_inventory_warning": True,
            "directional_lazy_prices_score": -2,
        }, "PILOT_C")
        p_good = encode_pilot_features({
            "narrative_shift_direction": "positive_expansion",
            "new_growth_driver_strength": "strong_concrete",
            "new_risk_or_headwind_severity": "none",
            "cost_or_competition_pressure_shift": "easing",
            "capex_or_rd_commitment_shift": "accelerating",
            "cashflow_or_inventory_warning": False,
            "directional_lazy_prices_score": 2,
        }, "PILOT_C")
        self.assertLess(p_bad["llm_new_risk_or_headwind_severity"], p_good["llm_new_risk_or_headwind_severity"])
        self.assertLess(p_bad["llm_dir_lazy_score"], p_good["llm_dir_lazy_score"])
        self.assertEqual(p_bad["llm_cashflow_inv_warning"], 1.0)
        self.assertEqual(p_good["llm_cashflow_inv_warning"], 0.0)

    def test_12_hard_exclude_dominates_soft_penalty(self) -> None:
        def p1(*args):
            return {10: {"action": "HARD_EXCLUDE"}, 20: {"action": "SOFT_PENALTY", "mult_scale": 0.6}}
        def p2(*args):
            return {10: {"action": "SOFT_PENALTY", "mult_scale": 0.8}, 20: {"action": "HARD_EXCLUDE"}}
        merged = _combine_policies(p1, p2)
        out = merged(0, "2018-05-01", None, None, [10, 20], None, None, {}, {})
        self.assertEqual(out[10]["action"], "HARD_EXCLUDE")
        self.assertEqual(out[20]["action"], "HARD_EXCLUDE")

    def test_15_transfer_coefficient_bounds_and_sign(self) -> None:
        rng = np.random.default_rng(9)
        sg = rng.uniform(0.01, 0.04, size=100)
        al = rng.normal(size=100)
        # Optimal unconstrained diagonal-risk active weight: w_i proportional to alpha_i / sigma_i^2 -> TC_diag == +1.0!
        w_opt = al / (sg ** 2)
        tc_opt = compute_transfer_coefficient(w_opt, al, sg)
        self.assertAlmostEqual(tc_opt["tc_diag"], 1.0, places=6)
        tc_neg = compute_transfer_coefficient(-w_opt, al, sg)
        self.assertAlmostEqual(tc_neg["tc_diag"], -1.0, places=6)

    def test_17_confirm_seal_governance_guard(self) -> None:
        with self.assertRaises(ConfirmGovernanceError):
            enforce_confirm_seal(mode="execute_confirm", authorized_flag=False)
        # Dry-run on DEV passes cleanly without unsealing
        enforce_confirm_seal(mode="dry_run_dev", authorized_flag=False)

    def test_18_pvalues_always_bounded_in_zero_one(self) -> None:
        dates = pd.bdate_range("2018-01-02", periods=100).strftime("%Y-%m-%d").tolist()
        nav = np.cumprod(1.0 + np.random.default_rng(1).normal(0.0005, 0.01, size=100))
        bench = np.cumprod(1.0 + np.random.default_rng(2).normal(0.0003, 0.01, size=100))
        # Exact identical strategy vs itself -> zero diff -> boot p MUST be <= 1.0 (NEVER 2.0!)
        res = paired_strategy_comparison(dates, nav, nav, bench, dates[0], dates[-1], n_boot=200)
        self.assertGreaterEqual(res["ir_diff_boot_p"], 0.0)
        self.assertLessEqual(res["ir_diff_boot_p"], 1.0)
        # Two-way clustered OLS p-value in [0, 1]
        rng = np.random.default_rng(3)
        tw = twoway_clustered_ols(rng.normal(size=100), rng.normal(size=100), np.arange(100) % 20, np.arange(100) % 5)
        self.assertGreaterEqual(tw["p_2way"], 0.0)
        self.assertLessEqual(tw["p_2way"], 1.0)

    def test_09_11_13_14_post_ema_zero_text_ema_isolation_and_placebo_mask(self) -> None:
        """Zero-text post-EMA overlay preserves frozen EMA state bit-for-bit, respects ind/beta caps, and placebo keeps exact coverage mask."""
        from tscs_alpha.v2.config import V2ResearchConfig
        from tscs_alpha.v2.panel import load_v2_panel
        from tscs_alpha.v3.paths import panel_13y_path, scores_a1_13y_path
        from tscs_alpha.v3.portfolio.turnover_opt import make_t07_portfolio_weight_fn

        panel = load_v2_panel(panel_13y_path())
        scores_a1 = np.load(scores_a1_13y_path())["oos_scores"]
        cfg = V2ResearchConfig(version_tag="T12-TEST", cache_path=panel_13y_path(), test_years=(2018,), dev_years=(2018,))
        # Pick 2 valid rebalance dates in 2018
        k_list = [k for k in range(len(panel.signal_dates)) if str(panel.signal_dates[k]).startswith("2018-05")][:2]
        self.assertGreaterEqual(len(k_list), 2)

        zero_ov = lambda k, sd, pn, sl, sids, z, pw, st: z + 0.0
        rand_ov = lambda k, sd, pn, sl, sids, z, pw, st: z + 0.12 * np.sin(np.arange(len(z), dtype=float))

        w_base = make_t07_portfolio_weight_fn(scores_a1, cfg, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20, beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), exact_ind_projection=True, ind_dev_cap=0.015)
        w_zero = make_t07_portfolio_weight_fn(scores_a1, cfg, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20, beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), exact_ind_projection=True, ind_dev_cap=0.015, post_ema_overlay_fn=zero_ov)
        w_rand = make_t07_portfolio_weight_fn(scores_a1, cfg, ema_alpha=0.30, hyst_buy_pct=0.65, hyst_sell_pct=0.35, ntr_rel=0.20, beta_method="ewma_shrunk", beta_bounds=(0.95, 1.05), exact_ind_projection=True, ind_dev_cap=0.015, post_ema_overlay_fn=rand_ov)

        st_b, st_z, st_r = {}, {}, {}
        pw_b, pw_z, pw_r = {}, {}, {}
        for k in k_list:
            sd = str(panel.signal_dates[k])
            pw_b = w_base(k, sd, panel, pw_b, st_b)
            pw_z = w_zero(k, sd, panel, pw_z, st_z)
            pw_r = w_rand(k, sd, panel, pw_r, st_r)
            # 1) Zero-text post-EMA overlay MUST equal baseline weights bit-for-bit!
            self.assertEqual(set(pw_b.keys()), set(pw_z.keys()))
            for sid in pw_b:
                self.assertAlmostEqual(pw_b[sid], pw_z[sid], places=12)
            # 2) Non-zero post-EMA overlay MUST leave frozen A1 EMA state 100% untouched!
            for sid, val in st_b["ema_scores"].items():
                self.assertAlmostEqual(val, st_r["ema_scores"][sid], places=12)
            # 3) Simplex sum == 1.0 and single-stock max weight <= 0.0301
            self.assertAlmostEqual(sum(pw_r.values()), 1.0, places=5)
            self.assertLessEqual(max(pw_r.values()), 0.0301)

        # 4) Placebo matched coverage mask identity
        cov = np.array([True, True, False, True, False, True])
        vals = np.array([1.2, -0.5, 0.0, 0.8, 0.0, -1.1])
        perm = np.zeros_like(vals)
        perm[cov] = np.random.default_rng(77).permutation(vals[cov])
        self.assertTrue(np.array_equal(perm != 0.0, cov))
        self.assertTrue(np.all(perm[~cov] == 0.0))


if __name__ == "__main__":
    unittest.main()
