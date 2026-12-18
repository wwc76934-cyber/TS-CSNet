"""Tests for TS-T04 portfolio construction, PIT risk estimation, and ADMM QP solver."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

from tscs_alpha.v2.config import V2ResearchConfig
from tscs_alpha.v2.portfolio import (
    _build_ind_matrix,
    compute_base_weights,
    estimate_pit_covariance,
    estimate_pit_stock_betas,
    estimate_pit_structured_covariance,
    make_qp_weight_fn,
    make_soft_tilt_v2_weight_fn,
    orthogonalize_scores_style,
    solve_alpha_risk_cost_qp,
    standardize_scores,
)
from tscs_alpha.v2.trainer import compute_residual_label_matrices


def _make_mock_panel(n_days: int = 160, n_stocks: int = 36, seed: int = 7) -> SimpleNamespace:
    rng = np.random.default_rng(seed)
    mkt_ret = rng.normal(0.0003, 0.012, size=n_days - 1)
    bench = np.cumprod(np.concatenate([[1000.0], 1.0 + mkt_ret]))
    true_betas = rng.uniform(0.65, 1.35, size=n_stocks)
    idio = rng.normal(0.0, 0.015, size=(n_days - 1, n_stocks))
    s_ret = mkt_ret[:, None] * true_betas[None, :] + idio
    hfq_close = np.vstack([
        np.full((1, n_stocks), 20.0),
        20.0 * np.cumprod(1.0 + s_ret, axis=0),
    ])

    k_len = 3
    sig_cal = np.array([120, 130, 140], dtype=np.int32)
    member_idx = np.tile(np.arange(n_stocks, dtype=np.int32), (k_len, 1))
    valid_mask = np.ones((k_len, n_stocks), dtype=bool)
    sig_eligible = np.ones((k_len, n_stocks), dtype=bool)
    sig_eligible[:, -2:] = False  # 2 ineligible stocks
    raw_float_mv = np.tile(rng.uniform(3e9, 4e10, size=n_stocks), (k_len, 1))
    industry_id = np.tile(np.arange(n_stocks) % 4, (k_len, 1)).astype(np.int16)
    X_stat = rng.normal(0.0, 1.0, size=(k_len, n_stocks, 8)).astype(np.float32)
    X_seq = rng.normal(0.0, 1.0, size=(k_len, n_stocks, 20, 6)).astype(np.float32)
    y_raw = rng.normal(0.0, 0.05, size=(k_len, n_stocks)).astype(np.float32)
    label_valid = np.ones((k_len, n_stocks), dtype=bool)

    return SimpleNamespace(
        signal_cal_idx=sig_cal,
        member_idx=member_idx,
        valid_mask=valid_mask,
        sig_eligible=sig_eligible,
        raw_float_mv=raw_float_mv,
        industry_id=industry_id,
        hfq_close=hfq_close,
        bench_h00905=bench,
        X_stat=X_stat,
        X_seq=X_seq,
        y_raw=y_raw,
        label_valid=label_valid,
    )


def _solve_l1_qp_slsqp(
    alpha: np.ndarray,
    wb: np.ndarray,
    sigma: np.ndarray,
    w_prev: np.ndarray,
    lam: float,
    kappa: float,
    lb: np.ndarray,
    ub: np.ndarray,
    ind_matrix: np.ndarray,
    ind_dev_cap: float,
    betas: np.ndarray,
    beta_bounds: tuple[float, float],
) -> tuple[np.ndarray, float]:
    """Reference SLSQP solver splitting L1 turnover into d_plus >= 0, d_minus >= 0."""
    n = len(wb)

    def obj(x: np.ndarray) -> float:
        w = x[:n]
        dp = x[n : 2 * n]
        dm = x[2 * n :]
        dw = w - wb
        return float(lam * (dw @ sigma @ dw) - alpha @ dw + kappa * np.sum(dp + dm))

    cons = [
        {"type": "eq", "fun": lambda x: np.sum(x[:n]) - 1.0},
        {"type": "eq", "fun": lambda x: (x[:n] - w_prev) - (x[n : 2 * n] - x[2 * n :])},
        {"type": "ineq", "fun": lambda x: np.sum(betas * x[:n]) - beta_bounds[0]},
        {"type": "ineq", "fun": lambda x: beta_bounds[1] - np.sum(betas * x[:n])},
        {"type": "ineq", "fun": lambda x: ind_dev_cap - (ind_matrix @ (x[:n] - wb))},
        {"type": "ineq", "fun": lambda x: ind_dev_cap + (ind_matrix @ (x[:n] - wb))},
    ]
    bounds = [(float(lb[i]), float(ub[i])) for i in range(n)] + [(0.0, 2.0)] * (2 * n)
    x0 = np.concatenate([wb, np.zeros(n), np.zeros(n)])
    res = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-10, "maxiter": 600})
    return res.x[:n], float(res.fun)


class TestV2Portfolio(unittest.TestCase):
    def test_admm_matches_slsqp_convex_qp(self) -> None:
        rng = np.random.default_rng(123)
        n = 28
        wb = rng.uniform(0.5, 1.5, size=n)
        wb /= wb.sum()
        alpha = rng.normal(0.0, 0.05, size=n)
        F = rng.normal(0.0, 0.08, size=(4, n))
        sigma = F.T @ F + np.diag(rng.uniform(0.04, 0.12, size=n))
        w_prev = wb + rng.normal(0.0, 0.004, size=n)
        w_prev = np.maximum(w_prev, 0.0)
        w_prev /= w_prev.sum()

        ind_ids = np.arange(n) % 4
        ind_mat = _build_ind_matrix(ind_ids)
        betas = rng.uniform(0.75, 1.15, size=n)
        lb = np.zeros(n)
        ub = np.full(n, 0.08)

        for kappa in (0.0, 0.03):
            admm = solve_alpha_risk_cost_qp(
                alpha=alpha,
                wb=wb,
                sigma=sigma,
                w_prev=w_prev,
                lam=3.0,
                kappa=kappa,
                lb=lb,
                ub=ub,
                ind_matrix=ind_mat,
                ind_dev_cap=0.025,
                betas=betas,
                beta_bounds=(0.94, 1.05),
                max_iter=1500,
                tol=1e-6,
            )
            w_ref, f_ref = _solve_l1_qp_slsqp(
                alpha=alpha,
                wb=wb,
                sigma=sigma,
                w_prev=w_prev,
                lam=3.0,
                kappa=kappa,
                lb=lb,
                ub=ub,
                ind_matrix=ind_mat,
                ind_dev_cap=0.025,
                betas=betas,
                beta_bounds=(0.94, 1.05),
            )
            self.assertEqual(admm.status, "OPTIMAL")
            self.assertLess(abs(admm.objective_value - f_ref), 1e-4)
            self.assertLess(np.max(np.abs(admm.weights - w_ref)), 5e-4)
            self.assertAlmostEqual(float(admm.weights.sum()), 1.0, places=4)
            self.assertLessEqual(admm.max_ind_dev, 0.025 + 2e-4)
            assert admm.ex_ante_beta is not None
            self.assertGreaterEqual(admm.ex_ante_beta, 0.94 - 2e-4)
            self.assertLessEqual(admm.ex_ante_beta, 1.05 + 2e-4)

    def test_admm_turnover_monotonicity(self) -> None:
        rng = np.random.default_rng(9)
        n = 24
        wb = np.full(n, 1.0 / n)
        alpha = rng.normal(0.0, 0.06, size=n)
        sigma = np.eye(n) * 0.12
        w_prev = rng.dirichlet(np.ones(n) * 3.0)

        turns = []
        for kap in (0.0, 0.03, 0.12):
            res = solve_alpha_risk_cost_qp(alpha=alpha, wb=wb, sigma=sigma, w_prev=w_prev, lam=2.0, kappa=kap)
            self.assertNotEqual(res.status, "INFEASIBLE_FALLBACK")
            turns.append(float(np.sum(np.abs(res.weights - w_prev))))
        self.assertGreater(turns[0], turns[1] + 1e-3)
        self.assertGreater(turns[1], turns[2] + 1e-3)

    def test_admm_infeasible_fallback_documented(self) -> None:
        n = 16
        wb = np.full(n, 1.0 / n)
        res = solve_alpha_risk_cost_qp(
            alpha=np.zeros(n),
            wb=wb,
            sigma=np.eye(n) * 0.1,
            w_prev=wb,
            betas=np.full(n, 1.0),
            beta_bounds=(1.5, 1.6),  # Impossible since all betas == 1.0
        )
        self.assertEqual(res.status, "INFEASIBLE_FALLBACK")
        self.assertAlmostEqual(float(res.weights.sum()), 1.0, places=6)

    def test_within_industry_standardization(self) -> None:
        scores = np.array([1.0, 2.0, 3.0, 100.0, 200.0, 300.0, 50.0, 60.0])
        mask = np.array([True, True, True, True, True, True, True, False])
        ind = np.array([0, 0, 0, 1, 1, 1, 2, 2])
        z_ind = standardize_scores(scores, mask, industry_id=ind, mode="within_industry", min_group_size=3)
        self.assertAlmostEqual(float(z_ind[0] - z_ind[3]), 0.0, places=5)
        self.assertAlmostEqual(float(z_ind[2] - z_ind[5]), 0.0, places=5)
        self.assertEqual(float(z_ind[7]), 0.0)

    def test_pit_beta_and_cov_no_future_leakage(self) -> None:
        panel_clean = _make_mock_panel()
        panel_corrupt = _make_mock_panel()
        sig_idx = int(panel_clean.signal_cal_idx[0])
        # Corrupt all data strictly AFTER signal_cal_idx
        panel_corrupt.hfq_close[sig_idx + 1 :, :] = 99999.0
        panel_corrupt.bench_h00905[sig_idx + 1 :] = 1e-6

        slots = np.arange(34)
        b_clean = estimate_pit_stock_betas(panel_clean, 0, slots, lookback_days=100)
        b_corrupt = estimate_pit_stock_betas(panel_corrupt, 0, slots, lookback_days=100)
        np.testing.assert_allclose(b_clean, b_corrupt, atol=1e-12)

        cov_clean = estimate_pit_covariance(panel_clean, 0, slots, lookback_days=100)
        cov_corrupt = estimate_pit_covariance(panel_corrupt, 0, slots, lookback_days=100)
        np.testing.assert_allclose(cov_clean, cov_corrupt, atol=1e-12)
        eigvals = np.linalg.eigvalsh(cov_clean)
        self.assertTrue(np.all(eigvals > 0.0))

    def test_base_weight_methods_and_weight_fns(self) -> None:
        panel = _make_mock_panel()
        mask = panel.valid_mask[0] & panel.sig_eligible[0]
        for method in ("equal", "legacy_exp", "raw_float_mv", "raw_float_mv_cap2"):
            wb = compute_base_weights(panel, 0, mask, method=method, float_mv_cap=0.05)
            self.assertAlmostEqual(float(wb.sum()), 1.0, places=6)
            self.assertEqual(float(wb[-1]), 0.0)
            if method == "raw_float_mv_cap2":
                self.assertLessEqual(float(wb.max()), 0.05 + 1e-7)

        rng = np.random.default_rng(1)
        scores = rng.normal(0.0, 1.0, size=(3, 36))
        cfg = V2ResearchConfig()

        fn_soft = make_soft_tilt_v2_weight_fn(
            scores,
            cfg,
            base_method="raw_float_mv_cap2",
            float_mv_cap=0.05,
            score_std_mode="within_industry",
            ind_dev_cap=0.025,
            beta_bounds=(0.92, 1.08),
            beta_lookback=80,
            max_stock_weight=0.08,
        )
        w_soft = fn_soft(0, "2020-01-10", panel, {}, {})
        self.assertAlmostEqual(sum(w_soft.values()), 1.0, places=5)

        diag_log = []
        fn_qp = make_qp_weight_fn(
            scores,
            cfg,
            base_method="raw_float_mv_cap2",
            float_mv_cap=0.05,
            ind_dev_cap=0.025,
            beta_bounds=(0.92, 1.08),
            beta_lookback=80,
            cov_lookback=80,
            active_stock_cap=0.04,
            max_stock_weight=0.08,
            diag_log=diag_log,
        )
        w_qp = fn_qp(0, "2020-01-10", panel, {}, {})
        self.assertAlmostEqual(sum(w_qp.values()), 1.0, places=5)
        self.assertEqual(len(diag_log), 1)
        self.assertLessEqual(diag_log[0]["max_ind_dev"], 0.025 + 5e-4)

    def test_residual_labels_orthogonality_and_no_future_leakage(self) -> None:
        panel_clean = _make_mock_panel(n_stocks=40, seed=11)
        panel_corrupt = _make_mock_panel(n_stocks=40, seed=11)
        sig_idx = int(panel_clean.signal_cal_idx[0])
        panel_corrupt.hfq_close[sig_idx + 1 :, :] = 99999.0
        panel_corrupt.bench_h00905[sig_idx + 1 :] = 1e-6

        y_res_c, y_rank_c = compute_residual_label_matrices(panel_clean, include_beta=True, beta_lookback=100)
        y_res_x, y_rank_x = compute_residual_label_matrices(panel_corrupt, include_beta=True, beta_lookback=100)
        np.testing.assert_allclose(y_res_c[0], y_res_x[0], atol=1e-6)
        np.testing.assert_allclose(y_rank_c[0], y_rank_x[0], atol=1e-6)

        # Residual at k=0 must be nearly orthogonal to log_float_mv, vol_60d, beta_120d and industry means
        res0 = y_res_c[0].astype(np.float64)
        for u in range(4):
            self.assertLess(abs(float(np.mean(res0[panel_clean.industry_id[0] == u]))), 1e-3)
        vol0 = panel_clean.X_stat[0, :, 6].astype(np.float64)
        self.assertLess(abs(float(np.corrcoef(res0, vol0)[0, 1])), 1e-2)

    def test_signal_style_orthogonalization_and_barra_cov_causal(self) -> None:
        panel_clean = _make_mock_panel(n_stocks=40, seed=19)
        panel_corrupt = _make_mock_panel(n_stocks=40, seed=19)
        sig_idx = int(panel_clean.signal_cal_idx[0])
        panel_corrupt.hfq_close[sig_idx + 1 :, :] = 88888.0
        panel_corrupt.bench_h00905[sig_idx + 1 :] = 1e-5

        slots = np.arange(40)
        betas = estimate_pit_stock_betas(panel_clean, 0, slots, lookback_days=100)
        vol = panel_clean.X_stat[0, slots, 6].astype(np.float64)
        # Construct deliberately Beta/Vol-biased raw score
        raw_s = -1.5 * betas - 1.2 * vol + np.random.default_rng(3).normal(0.0, 0.5, size=40)
        z_ind = standardize_scores(raw_s, np.ones(40, dtype=bool), industry_id=panel_clean.industry_id[0], mode="within_industry")
        z_orth = orthogonalize_scores_style(
            z_ind, panel_clean, 0, slots, beta_lookback=100, strength=1.0, preserve_industry_neutral=True
        )
        # Industry means stay zero and correlation with vol/beta drops near zero
        for u in range(4):
            self.assertLess(abs(float(np.mean(z_orth[panel_clean.industry_id[0] == u]))), 1e-5)
        self.assertLess(abs(float(np.corrcoef(z_orth, vol)[0, 1])), 0.15)
        self.assertLess(abs(float(np.corrcoef(z_orth, betas)[0, 1])), 0.15)

        # Barra structured covariance: symmetric PSD and strictly causal
        cov_b_clean = estimate_pit_structured_covariance(panel_clean, 0, slots, lookback_days=100)
        cov_b_corrupt = estimate_pit_structured_covariance(panel_corrupt, 0, slots, lookback_days=100)
        np.testing.assert_allclose(cov_b_clean, cov_b_corrupt, atol=1e-12)
        np.testing.assert_allclose(cov_b_clean, cov_b_clean.T, atol=1e-12)
        self.assertTrue(np.all(np.linalg.eigvalsh(cov_b_clean) > 0.0))


if __name__ == "__main__":
    unittest.main()
