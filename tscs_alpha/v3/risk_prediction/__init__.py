"""Strict Mature-Label Walk-Forward Risk Prediction Models (M0-M9) & Platt Calibration (TS-T09-G).

Guarantees:
  * ZERO future label leakage: every training fold enforces `label_available_at <= f"{yr-1}-12-31"`.
  * Pure NumPy/SciPy (zero sklearn/lightgbm dependency), deterministic given fixed seeds.
  * Fair probability calibration via strictly in-training-fold Platt / logistic scaling so Brier & ECE
    are apples-to-apples across M0 (structured), M1/M2 (rules), M3/M4 (TF-IDF), M5/M6 (embeddings),
    M7/M8 (LLM), and M9 (combined).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from tscs_alpha.v3.risk_events import strict_mature_train_mask
from tscs_alpha.v3.semantic_models.models import (
    CausalEmbeddingRegressor,
    CausalTFIDFRidge,
    ElasticNetModel,
    LinearRidgeModel,
    RegularizedGBDTModel,
    StandardScalerCausal,
)


class UnitSphereEmbeddingRidge:
    """Centered Ridge directly on L2-normalized embeddings WITHOUT per-dimension Z-scoring.

    Critical mathematical fix: per-dimension Z-scoring blows up near-zero-variance noise dimensions
    on unit-sphere embeddings (1024-dim) by 10-100x, destroying semantic geometry. Centering only
    preserves exact cosine/Euclidean geometry while shrinking isotropically via `alpha * I`.
    """

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = float(alpha)
        self.mu_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.w_: Optional[np.ndarray] = None

    def fit(self, E: np.ndarray, y: np.ndarray) -> "UnitSphereEmbeddingRidge":
        E = np.asarray(E, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu_ = np.mean(E, axis=0, keepdims=True)
        Ec = E - self.mu_
        self.intercept_ = float(np.mean(y))
        yc = y - self.intercept_
        d = Ec.shape[1]
        A = Ec.T @ Ec + max(self.alpha, 1e-6) * np.eye(d, dtype=np.float64)
        self.w_ = np.linalg.solve(A, Ec.T @ yc)
        return self

    def predict(self, E: np.ndarray) -> np.ndarray:
        assert self.mu_ is not None and self.w_ is not None
        Ec = np.asarray(E, dtype=np.float64) - self.mu_
        return self.intercept_ + Ec @ self.w_


class LogisticL2Model:
    """Deterministic L2-regularized Logistic Regression (L-BFGS-B) with causal scaling."""

    def __init__(self, l2: float = 10.0, class_weight_balanced: bool = False) -> None:
        self.l2 = float(l2)
        self.class_weight_balanced = bool(class_weight_balanced)
        self.scaler = StandardScalerCausal()
        self.w_: Optional[np.ndarray] = None
        self.b_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticL2Model":
        Xs = self.scaler.fit_transform(X)
        yb = (np.asarray(y, dtype=np.float64) > 0.5).astype(np.float64)
        n, d = Xs.shape
        pos = float(np.sum(yb))
        neg = float(n - pos)
        if self.class_weight_balanced and pos > 0 and neg > 0:
            sw = np.where(yb > 0.5, 0.5 * n / pos, 0.5 * n / neg)
        else:
            sw = np.ones(n, dtype=np.float64)

        p0 = float(np.clip(pos / max(n, 1), 1e-4, 1.0 - 1e-4))
        init = np.zeros(d + 1, dtype=np.float64)
        init[0] = float(np.log(p0 / (1.0 - p0)))
        lam = max(self.l2, 1e-6)

        def _obj_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            b = theta[0]
            w = theta[1:]
            z = np.clip(b + Xs @ w, -25.0, 25.0)
            # Numerically stable log(1 + exp(z)) - y*z
            loss_vec = np.logaddexp(0.0, z) - yb * z
            loss = float(np.mean(sw * loss_vec)) + 0.5 * (lam / max(n, 1)) * float(w @ w)
            p = 1.0 / (1.0 + np.exp(-z))
            err = sw * (p - yb) / max(n, 1)
            gb = float(np.sum(err))
            gw = Xs.T @ err + (lam / max(n, 1)) * w
            return loss, np.concatenate([[gb], gw])

        res = minimize(_obj_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 200})
        self.b_ = float(res.x[0])
        self.w_ = res.x[1:].astype(np.float64)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.w_ is not None
        Xs = self.scaler.transform(X)
        z = np.clip(self.b_ + Xs @ self.w_, -25.0, 25.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X)


class PlattCalibrator:
    """Strictly causal 1D logistic probability calibrator fitted ONLY on training OOF scores."""

    def __init__(self, l2: float = 1.0) -> None:
        self.l2 = float(l2)
        self.a_: float = 1.0
        self.b_: float = 0.0
        self.mu_: float = 0.0
        self.sd_: float = 1.0
        self.base_p_: float = 0.15

    def fit(self, raw_scores: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        s = np.asarray(raw_scores, dtype=np.float64)
        yb = (np.asarray(y, dtype=np.float64) > 0.5).astype(np.float64)
        m = np.isfinite(s) & np.isfinite(yb)
        s, yb = s[m], yb[m]
        if len(s) < 15 or np.sum(yb) < 2 or np.sum(1.0 - yb) < 2:
            self.base_p_ = float(np.clip(np.mean(yb), 0.01, 0.99)) if len(yb) else 0.15
            self.a_ = 0.0
            self.b_ = float(np.log(self.base_p_ / (1.0 - self.base_p_)))
            return self

        self.mu_ = float(np.mean(s))
        sd = float(np.std(s))
        self.sd_ = sd if sd > 1e-10 else 1.0
        sn = (s - self.mu_) / self.sd_
        self.base_p_ = float(np.clip(np.mean(yb), 1e-4, 1.0 - 1e-4))
        b0 = float(np.log(self.base_p_ / (1.0 - self.base_p_)))

        def _obj_grad(th: np.ndarray) -> Tuple[float, np.ndarray]:
            a, b = th[0], th[1]
            z = np.clip(a * sn + b, -20.0, 20.0)
            loss = float(np.mean(np.logaddexp(0.0, z) - yb * z)) + 0.5 * (self.l2 / len(sn)) * (a * a)
            p = 1.0 / (1.0 + np.exp(-z))
            err = (p - yb) / len(sn)
            ga = float(np.sum(err * sn)) + (self.l2 / len(sn)) * a
            gb = float(np.sum(err))
            return loss, np.array([ga, gb], dtype=np.float64)

        res = minimize(_obj_grad, np.array([0.5, b0]), jac=True, method="L-BFGS-B", bounds=[(-5.0, 5.0), (-8.0, 8.0)])
        self.a_, self.b_ = float(res.x[0]), float(res.x[1])
        return self

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        s = np.asarray(raw_scores, dtype=np.float64)
        sn = np.where(np.isfinite(s), (s - self.mu_) / self.sd_, 0.0)
        z = np.clip(self.a_ * sn + self.b_, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return np.where(np.isfinite(s), p, np.nan)


def walkforward_predict_tabular(
    X: np.ndarray,
    y: np.ndarray,
    pub_years: np.ndarray,
    label_available_at: Sequence[str],
    model_factory: Callable[[], Any],
    test_years: Sequence[int] = (2016, 2017, 2018, 2019, 2020, 2021),
    min_train: int = 40,
    calibrate_proba: bool = True,
    predict_eligible_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strict mature-label expanding walk-forward returning `(raw_oof_scores, calibrated_oof_probs)`.

    TS-T10 Remediation #4: Prediction generation eligibility (`te`) depends ONLY on `pub_years`
    and optional PIT feature mask `predict_eligible_mask`, NEVER on whether future `y` is finite!
    Label finiteness is checked ONLY in the mature training set (`tr`) and post-hoc evaluation.
    """
    n = len(y)
    raw_oof = np.full(n, np.nan, dtype=np.float64)
    prob_oof = np.full(n, np.nan, dtype=np.float64)
    yrs = np.asarray(pub_years, dtype=int)
    y_arr = np.asarray(y, dtype=np.float64)
    avail_arr = np.asarray([str(x) if x is not None else "" for x in label_available_at], dtype=object)
    elig_arr = np.ones(n, dtype=bool) if predict_eligible_mask is None else np.asarray(predict_eligible_mask, dtype=bool)

    for yr in test_years:
        cut = f"{yr - 1}-12-31"
        tr = strict_mature_train_mask(avail_arr, cut, y_arr) & elig_arr
        te = (yrs == yr) & elig_arr
        if int(tr.sum()) < min_train or int(te.sum()) < 1:
            continue
        uniq_tr = np.unique(y_arr[tr])
        if len(uniq_tr) < 2:
            continue

        mdl = model_factory()
        mdl.fit(X[tr], y_arr[tr])
        pred_te = mdl.predict(X[te])
        raw_oof[te] = pred_te

        if calibrate_proba:
            # Build strictly causal inner-OOF scores inside `tr` for Platt calibration!
            tr_idx = np.where(tr)[0]
            inner_s = np.full(len(tr_idx), np.nan, dtype=np.float64)
            tr_yrs = yrs[tr_idx]
            for in_yr in sorted(np.unique(tr_yrs)):
                in_cut = f"{in_yr - 1}-12-31"
                in_tr_m = strict_mature_train_mask(avail_arr[tr_idx], in_cut, y_arr[tr_idx])
                in_va_m = (tr_yrs == in_yr)
                if int(in_tr_m.sum()) >= max(25, min_train // 2) and int(in_va_m.sum()) >= 5 and len(np.unique(y_arr[tr_idx][in_tr_m])) >= 2:
                    im = model_factory()
                    im.fit(X[tr_idx][in_tr_m], y_arr[tr_idx][in_tr_m])
                    inner_s[in_va_m] = im.predict(X[tr_idx][in_va_m])
            if int(np.sum(np.isfinite(inner_s))) >= 30 and len(np.unique(y_arr[tr_idx][np.isfinite(inner_s)])) >= 2:
                cal = PlattCalibrator(l2=2.0).fit(inner_s, y_arr[tr_idx])
                prob_oof[te] = cal.transform(pred_te)
            else:
                # If model already outputs probabilities in (0, 1) keep them, else fit mild calibrator on train
                if isinstance(mdl, LogisticL2Model) or (isinstance(mdl, RegularizedGBDTModel) and mdl.objective == "logloss"):
                    prob_oof[te] = np.clip(pred_te, 0.001, 0.999)
                else:
                    cal = PlattCalibrator(l2=5.0).fit(mdl.predict(X[tr]), y_arr[tr])
                    prob_oof[te] = cal.transform(pred_te)
        else:
            prob_oof[te] = pred_te

    return raw_oof, prob_oof


def walkforward_predict_text_tfidf(
    texts: Sequence[str],
    y: np.ndarray,
    pub_years: np.ndarray,
    label_available_at: Sequence[str],
    test_years: Sequence[int] = (2016, 2017, 2018, 2019, 2020, 2021),
    alpha: float = 25.0,
    max_features: int = 3500,
    min_train: int = 40,
    predict_eligible_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strict mature-label expanding walk-forward for TF-IDF + Ridge with inner-OOF Platt calibration.

    TS-T10 Remediation #4: Prediction eligibility `te` is strictly decoupled from future label finiteness.
    """
    n = len(y)
    raw_oof = np.full(n, np.nan, dtype=np.float64)
    prob_oof = np.full(n, np.nan, dtype=np.float64)
    yrs = np.asarray(pub_years, dtype=int)
    y_arr = np.asarray(y, dtype=np.float64)
    avail_arr = np.asarray([str(x) if x is not None else "" for x in label_available_at], dtype=object)
    txt_arr = [str(t or "") for t in texts]
    elig_arr = np.ones(n, dtype=bool) if predict_eligible_mask is None else np.asarray(predict_eligible_mask, dtype=bool)

    for yr in test_years:
        cut = f"{yr - 1}-12-31"
        tr = strict_mature_train_mask(avail_arr, cut, y_arr) & elig_arr
        te = (yrs == yr) & elig_arr
        if int(tr.sum()) < min_train or int(te.sum()) < 1 or len(np.unique(y_arr[tr])) < 2:
            continue
        tr_idx = np.where(tr)[0]
        te_idx = np.where(te)[0]
        mdl = CausalTFIDFRidge(mode="char", max_features=max_features, min_df=3, alpha=alpha).fit(
            [txt_arr[i] for i in tr_idx], y_arr[tr_idx]
        )
        pred_te = mdl.predict([txt_arr[i] for i in te_idx])
        raw_oof[te_idx] = pred_te

        # Inner-OOF Platt calibration strictly within mature training fold
        inner_s = np.full(len(tr_idx), np.nan, dtype=np.float64)
        tr_yrs = yrs[tr_idx]
        for in_yr in sorted(np.unique(tr_yrs)):
            in_cut = f"{in_yr - 1}-12-31"
            in_tr = strict_mature_train_mask(avail_arr[tr_idx], in_cut, y_arr[tr_idx])
            in_va = (tr_yrs == in_yr)
            if int(in_tr.sum()) >= max(25, min_train // 2) and int(in_va.sum()) >= 5 and len(np.unique(y_arr[tr_idx][in_tr])) >= 2:
                im = CausalTFIDFRidge(mode="char", max_features=max_features, min_df=3, alpha=alpha).fit(
                    [txt_arr[tr_idx[j]] for j in np.where(in_tr)[0]], y_arr[tr_idx][in_tr]
                )
                inner_s[in_va] = im.predict([txt_arr[tr_idx[j]] for j in np.where(in_va)[0]])
        if int(np.sum(np.isfinite(inner_s))) >= 30 and len(np.unique(y_arr[tr_idx][np.isfinite(inner_s)])) >= 2:
            cal = PlattCalibrator(l2=2.0).fit(inner_s, y_arr[tr_idx])
        else:
            cal = PlattCalibrator(l2=5.0).fit(mdl.predict([txt_arr[i] for i in tr_idx]), y_arr[tr_idx])
        prob_oof[te_idx] = cal.transform(pred_te)

    return raw_oof, prob_oof
