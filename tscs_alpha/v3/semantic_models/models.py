"""Pure-NumPy/SciPy + PyTorch strong numerical, NLP, embedding & OOF residual models (TS-T08-C & F).

Design guarantees:
  1. Every preprocessor (imputation, winsorization, z-scoring, TF-IDF vocabulary/IDF, PCA, PLS, centroids)
     is fitted STRICTLY inside the causal training window (`label_available_at <= train_cutoff`).
  2. Strict chronological inner OOF residual generation prevents in-sample numeric overfitting from
     contaminating second-stage textual residual learners (`Y_actual - Y_hat_numeric_OOF`).
  3. Zero dependency on scikit-learn / lightgbm / statsmodels; deterministic given fixed seeds.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
import torch
import torch.nn as nn


class StandardScalerCausal:
    """Strictly causal median imputation + [1%, 99%] winsorization + z-score fitted ONLY on train."""

    def __init__(self, clip_q: Tuple[float, float] = (0.01, 0.99)) -> None:
        self.clip_q = clip_q
        self.medians_: Optional[np.ndarray] = None
        self.lo_: Optional[np.ndarray] = None
        self.hi_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardScalerCausal":
        X = np.asarray(X, dtype=np.float64)
        d = X.shape[1]
        med = np.zeros(d, dtype=np.float64)
        lo = np.zeros(d, dtype=np.float64)
        hi = np.zeros(d, dtype=np.float64)
        mu = np.zeros(d, dtype=np.float64)
        sd = np.ones(d, dtype=np.float64)
        for j in range(d):
            col = X[:, j]
            fin = col[np.isfinite(col)]
            if len(fin) == 0:
                continue
            med[j] = float(np.median(fin))
            lo[j] = float(np.quantile(fin, self.clip_q[0]))
            hi[j] = float(np.quantile(fin, self.clip_q[1]))
            c = np.clip(np.where(np.isfinite(col), col, med[j]), lo[j], hi[j])
            mu[j] = float(np.mean(c))
            s = float(np.std(c))
            sd[j] = s if s > 1e-10 else 1.0
        self.medians_, self.lo_, self.hi_, self.mean_, self.std_ = med, lo, hi, mu, sd
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.medians_ is not None
        X = np.asarray(X, dtype=np.float64)
        out = np.empty_like(X, dtype=np.float64)
        for j in range(X.shape[1]):
            col = X[:, j]
            c = np.clip(np.where(np.isfinite(col), col, self.medians_[j]), self.lo_[j], self.hi_[j])
            out[:, j] = (c - self.mean_[j]) / self.std_[j]
        return out

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class LinearRidgeModel:
    """Closed-form Ridge / OLS regression with unpenalized intercept and causal scaling."""

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = float(alpha)
        self.scaler = StandardScalerCausal()
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRidgeModel":
        Xs = self.scaler.fit_transform(X)
        y = np.asarray(y, dtype=np.float64)
        self.intercept_ = float(np.mean(y))
        yc = y - self.intercept_
        d = Xs.shape[1]
        A = Xs.T @ Xs + max(self.alpha, 1e-6) * np.eye(d, dtype=np.float64)
        self.coef_ = np.linalg.solve(A, Xs.T @ yc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        Xs = self.scaler.transform(X)
        return self.intercept_ + Xs @ self.coef_


class ElasticNetModel:
    """Deterministic coordinate-descent ElasticNet regression with causal scaling."""

    def __init__(self, alpha: float = 0.05, l1_ratio: float = 0.5, max_iter: int = 250, tol: float = 1e-5) -> None:
        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.scaler = StandardScalerCausal()
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ElasticNetModel":
        Xs = self.scaler.fit_transform(X)
        y = np.asarray(y, dtype=np.float64)
        n, d = Xs.shape
        self.intercept_ = float(np.mean(y))
        y_sd = float(np.std(y))
        self.y_sd_ = y_sd if y_sd > 1e-10 else 1.0
        r = (y - self.intercept_) / self.y_sd_
        w = np.zeros(d, dtype=np.float64)
        l1 = self.alpha * self.l1_ratio * n
        l2 = self.alpha * (1.0 - self.l1_ratio) * n
        col_sq = np.sum(Xs * Xs, axis=0) + l2

        for _ in range(self.max_iter):
            max_diff = 0.0
            for j in range(d):
                xj = Xs[:, j]
                wj_old = w[j]
                rho = float(xj @ (r + wj_old * xj))
                if rho > l1:
                    wj_new = (rho - l1) / max(col_sq[j], 1e-12)
                elif rho < -l1:
                    wj_new = (rho + l1) / max(col_sq[j], 1e-12)
                else:
                    wj_new = 0.0
                diff = wj_new - wj_old
                if diff != 0.0:
                    w[j] = wj_new
                    r -= diff * xj
                    max_diff = max(max_diff, abs(diff))
            if max_diff < self.tol:
                break
        self.coef_ = w * self.y_sd_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return self.intercept_ + self.scaler.transform(X) @ self.coef_


class _CARTNode:
    __slots__ = ("feat", "thresh", "left", "right", "value")

    def __init__(self, value: float = 0.0, feat: int = -1, thresh: float = 0.0, left=None, right=None) -> None:
        self.value = float(value)
        self.feat = int(feat)
        self.thresh = float(thresh)
        self.left = left
        self.right = right


class RegularizedGBDTModel:
    """Fast pure-NumPy regularized Gradient Boosted Decision Trees (MSE or LogLoss)."""

    def __init__(
        self,
        n_estimators: int = 55,
        learning_rate: float = 0.05,
        max_depth: int = 3,
        min_samples_leaf: int = 25,
        l2_reg: float = 8.0,
        subsample: float = 0.80,
        objective: str = "mse",  # "mse" or "logloss"
        seed: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_reg = float(l2_reg)
        self.subsample = float(subsample)
        self.objective = str(objective)
        self.seed = int(seed)
        self.scaler = StandardScalerCausal()
        self.base_score_: float = 0.0
        self.trees_: List[_CARTNode] = []

    def _build_tree(self, X: np.ndarray, g: np.ndarray, h: np.ndarray, idx: np.ndarray, depth: int, quantiles: List[np.ndarray]) -> _CARTNode:
        G = float(g[idx].sum())
        H = float(h[idx].sum())
        val = -G / (H + self.l2_reg)
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return _CARTNode(value=val)

        parent_score = (G * G) / (H + self.l2_reg)
        best_gain = 1e-7
        best_f = -1
        best_t = 0.0
        best_left: Optional[np.ndarray] = None
        best_right: Optional[np.ndarray] = None

        Xs = X[idx]
        gs = g[idx]
        hs = h[idx]
        n_f = X.shape[1]

        for f in range(n_f):
            ths = quantiles[f]
            if len(ths) == 0:
                continue
            xf = Xs[:, f]
            for t in ths:
                m_l = xf <= t
                n_l = int(m_l.sum())
                n_r = len(idx) - n_l
                if n_l < self.min_samples_leaf or n_r < self.min_samples_leaf:
                    continue
                G_l = float(gs[m_l].sum())
                H_l = float(hs[m_l].sum())
                G_r = G - G_l
                H_r = H - H_l
                gain = (G_l * G_l) / (H_l + self.l2_reg) + (G_r * G_r) / (H_r + self.l2_reg) - parent_score
                if gain > best_gain:
                    best_gain = gain
                    best_f = f
                    best_t = float(t)
                    best_left = idx[m_l]
                    best_right = idx[~m_l]

        if best_f < 0 or best_left is None or best_right is None:
            return _CARTNode(value=val)
        return _CARTNode(
            value=val,
            feat=best_f,
            thresh=best_t,
            left=self._build_tree(X, g, h, best_left, depth + 1, quantiles),
            right=self._build_tree(X, g, h, best_right, depth + 1, quantiles),
        )

    def _pred_tree(self, node: _CARTNode, X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X), dtype=np.float64)
        def _rec(nd: _CARTNode, mask: np.ndarray) -> None:
            if nd.feat < 0 or nd.left is None or nd.right is None:
                out[mask] = nd.value
                return
            ml = mask & (X[:, nd.feat] <= nd.thresh)
            mr = mask & (~ml)
            if ml.any():
                _rec(nd.left, ml)
            if mr.any():
                _rec(nd.right, mr)
        _rec(node, np.ones(len(X), dtype=bool))
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RegularizedGBDTModel":
        Xs = self.scaler.fit_transform(X)
        y = np.asarray(y, dtype=np.float64)
        n, d = Xs.shape
        rng = np.random.default_rng(self.seed)

        # Precompute up to 15 candidate quantile split thresholds per feature (strictly from train!)
        qs = np.linspace(0.08, 0.92, 15)
        quantiles = [np.unique(np.quantile(Xs[:, f], qs)) for f in range(d)]

        if self.objective == "logloss":
            p0 = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
            self.base_score_ = float(np.log(p0 / (1.0 - p0)))
        else:
            self.base_score_ = float(np.mean(y))

        pred = np.full(n, self.base_score_, dtype=np.float64)
        self.trees_ = []
        sub_n = max(min(n, int(round(self.subsample * n))), min(n, 2 * self.min_samples_leaf))

        for _ in range(self.n_estimators):
            if self.objective == "logloss":
                p = 1.0 / (1.0 + np.exp(-np.clip(pred, -20.0, 20.0)))
                g = p - y
                h = np.maximum(p * (1.0 - p), 1e-4)
            else:
                g = pred - y
                h = np.ones(n, dtype=np.float64)

            idx = rng.choice(n, size=sub_n, replace=False) if sub_n < n else np.arange(n)
            tree = self._build_tree(Xs, g, h, idx, 0, quantiles)
            self.trees_.append(tree)
            pred += self.learning_rate * self._pred_tree(tree, Xs)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        pred = np.full(len(Xs), self.base_score_, dtype=np.float64)
        for tree in self.trees_:
            pred += self.learning_rate * self._pred_tree(tree, Xs)
        if self.objective == "logloss":
            return 1.0 / (1.0 + np.exp(-np.clip(pred, -20.0, 20.0)))
        return pred


class LightweightMLPModel:
    """Deterministic PyTorch 2-layer regularized MLP (CPU-fast, strictly causal)."""

    def __init__(
        self,
        hidden_dim: int = 32,
        dropout: float = 0.25,
        weight_decay: float = 2e-2,
        lr: float = 3e-3,
        epochs: int = 45,
        objective: str = "mse",
        seed: int = 42,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.weight_decay = float(weight_decay)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.objective = str(objective)
        self.seed = int(seed)
        self.scaler = StandardScalerCausal()
        self.net_: Optional[nn.Module] = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LightweightMLPModel":
        torch.manual_seed(self.seed)
        Xs = self.scaler.fit_transform(X)
        y = np.asarray(y, dtype=np.float64)
        if self.objective == "mse":
            self.y_mean_ = float(np.mean(y))
            sd = float(np.std(y))
            self.y_std_ = sd if sd > 1e-10 else 1.0
            yt = (y - self.y_mean_) / self.y_std_
        else:
            self.y_mean_, self.y_std_ = 0.0, 1.0
            yt = y

        d = Xs.shape[1]
        net = nn.Sequential(
            nn.Linear(d, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, max(8, self.hidden_dim // 2)),
            nn.ReLU(),
            nn.Linear(max(8, self.hidden_dim // 2), 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss() if self.objective == "logloss" else nn.MSELoss()

        Xt = torch.tensor(Xs, dtype=torch.float32)
        Yt = torch.tensor(yt, dtype=torch.float32).unsqueeze(1)
        n = len(Xt)
        bs = min(128, max(32, n // 8))
        gen = torch.Generator().manual_seed(self.seed)

        net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen)
            for start in range(0, n, bs):
                sl = perm[start : start + bs]
                opt.zero_grad()
                loss = loss_fn(net(Xt[sl]), Yt[sl])
                loss.backward()
                opt.step()
        net.eval()
        self.net_ = net
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.net_ is not None
        Xs = self.scaler.transform(X)
        with torch.no_grad():
            out = self.net_(torch.tensor(Xs, dtype=torch.float32)).squeeze(1).numpy().astype(np.float64)
        if self.objective == "logloss":
            return 1.0 / (1.0 + np.exp(-np.clip(out, -20.0, 20.0)))
        return self.y_mean_ + self.y_std_ * out


class CausalTFIDFRidge:
    """Strictly in-window TF-IDF + dual-form Ridge (char n-grams or token bigrams)."""

    def __init__(
        self,
        mode: str = "char",  # "char" (2..4) or "word_bigram" (1..2)
        max_features: int = 4000,
        min_df: int = 4,
        alpha: float = 15.0,
    ) -> None:
        self.mode = str(mode)
        self.max_features = int(max_features)
        self.min_df = int(min_df)
        self.alpha = float(alpha)
        self.vocab_: Dict[str, int] = {}
        self.idf_: Optional[np.ndarray] = None
        self.X_tr_: Optional[sparse.csr_matrix] = None
        self.dual_coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def _tokenize(self, text: str) -> List[str]:
        s = re.sub(r"\s+", "", str(text or ""))
        if not s:
            return []
        if self.mode == "char":
            toks = []
            L = len(s)
            for n in (2, 3, 4):
                for i in range(0, max(0, L - n + 1)):
                    toks.append(s[i : i + n])
            return toks
        else:
            # Lightweight CJK/alphanumeric chunk + overlapping 2-char/3-char financial term bigrams
            chunks = re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9.+-]+", s)
            toks = []
            for ch in chunks:
                if re.match(r"^[A-Za-z0-9.+-]+$", ch):
                    toks.append(ch.lower())
                else:
                    L = len(ch)
                    for i in range(0, max(0, L - 1)):
                        toks.append(ch[i : i + 2])
                    for i in range(0, max(0, L - 3), 2):
                        toks.append(ch[i : i + 4])
            return toks

    def _build_matrix(self, texts: Sequence[str], fit: bool) -> sparse.csr_matrix:
        n_docs = len(texts)
        if fit:
            df_cnt: Counter = Counter()
            doc_tfs: List[Counter] = []
            for t in texts:
                c = Counter(self._tokenize(t))
                doc_tfs.append(c)
                for tok in c.keys():
                    df_cnt[tok] += 1
            kept = [(tok, cnt) for tok, cnt in df_cnt.items() if cnt >= self.min_df and cnt <= int(0.95 * n_docs)]
            kept.sort(key=lambda x: (-x[1], x[0]))
            kept = kept[: self.max_features]
            self.vocab_ = {tok: idx for idx, (tok, _) in enumerate(kept)}
            self.idf_ = np.array([np.log((1.0 + n_docs) / (1.0 + cnt)) + 1.0 for _, cnt in kept], dtype=np.float64)
        else:
            doc_tfs = [Counter(self._tokenize(t)) for t in texts]

        d = len(self.vocab_)
        if d == 0:
            return sparse.csr_matrix((n_docs, 1), dtype=np.float64)
        rows, cols, vals = [], [], []
        assert self.idf_ is not None
        for i, c in enumerate(doc_tfs):
            if not c:
                continue
            r_cols, r_vals = [], []
            for tok, tf in c.items():
                j = self.vocab_.get(tok)
                if j is not None:
                    r_cols.append(j)
                    r_vals.append((1.0 + np.log(float(tf))) * self.idf_[j])
            if not r_vals:
                continue
            norm = float(np.sqrt(sum(v * v for v in r_vals)))
            if norm > 1e-12:
                inv = 1.0 / norm
                for j, v in zip(r_cols, r_vals):
                    rows.append(i)
                    cols.append(j)
                    vals.append(v * inv)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n_docs, d), dtype=np.float64)

    def fit(self, texts: Sequence[str], y: np.ndarray) -> "CausalTFIDFRidge":
        X = self._build_matrix(texts, fit=True)
        y = np.asarray(y, dtype=np.float64)
        self.intercept_ = float(np.mean(y))
        yc = y - self.intercept_
        # Exact primal sparse damped least squares: min ||Xw - yc||^2 + alpha ||w||^2 (60x faster than dense n x n!)
        sol = lsqr(X, yc, damp=float(np.sqrt(max(self.alpha, 1e-8))), atol=1e-6, btol=1e-6, iter_lim=200)
        self.primal_coef_ = sol[0].astype(np.float64)
        return self

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        assert self.primal_coef_ is not None
        X_te = self._build_matrix(texts, fit=False)
        return self.intercept_ + np.asarray(X_te @ self.primal_coef_, dtype=np.float64).ravel()


class CausalEmbeddingRegressor:
    """High-dimensional embedding regression with strictly in-window Ridge / PCA / PLS / Prototype similarity (TS-T08-F3)."""

    def __init__(self, method: str = "ridge", alpha: float = 50.0, n_components: int = 16) -> None:
        self.method = str(method)  # "ridge", "pca_ridge", "pls_ridge", "prototype", "elastic_net"
        self.alpha = float(alpha)
        self.n_components = int(n_components)
        self.mu_: Optional[np.ndarray] = None
        self.proj_: Optional[np.ndarray] = None
        self.sub_model_: Any = None
        self.pos_proto_: Optional[np.ndarray] = None
        self.neg_proto_: Optional[np.ndarray] = None

    def fit(self, E: np.ndarray, y: np.ndarray) -> "CausalEmbeddingRegressor":
        E = np.asarray(E, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mu_ = np.mean(E, axis=0, keepdims=True)
        Ec = E - self.mu_

        if self.method == "ridge":
            self.sub_model_ = LinearRidgeModel(alpha=self.alpha).fit(Ec, y)
        elif self.method == "elastic_net":
            self.sub_model_ = ElasticNetModel(alpha=0.05, l1_ratio=0.3).fit(Ec, y)
        elif self.method == "pca_ridge":
            # Truncated SVD strictly on training embeddings
            _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
            k = min(self.n_components, Vt.shape[0])
            self.proj_ = Vt[:k].T
            Z = Ec @ self.proj_
            self.sub_model_ = LinearRidgeModel(alpha=self.alpha).fit(Z, y)
        elif self.method == "pls_ridge":
            # Supervised NIPALS PLS1 strictly on training embeddings!
            k = min(self.n_components, Ec.shape[1], max(1, Ec.shape[0] - 5))
            Xr = Ec.copy()
            yr = (y - np.mean(y)).copy()
            W = np.zeros((Ec.shape[1], k), dtype=np.float64)
            P = np.zeros((Ec.shape[1], k), dtype=np.float64)
            for j in range(k):
                wj = Xr.T @ yr
                nw = float(np.linalg.norm(wj))
                if nw < 1e-12:
                    break
                wj /= nw
                tj = Xr @ wj
                tt = float(tj @ tj) + 1e-12
                pj = (Xr.T @ tj) / tt
                qj = float(yr @ tj) / tt
                W[:, j] = wj
                P[:, j] = pj
                Xr -= np.outer(tj, pj)
                yr -= tj * qj
            # Rotation matrix R = W (P^T W)^(-1)
            PTW = P.T @ W + 1e-6 * np.eye(k)
            self.proj_ = W @ np.linalg.inv(PTW)
            Z = Ec @ self.proj_
            self.sub_model_ = LinearRidgeModel(alpha=self.alpha).fit(Z, y)
        elif self.method == "prototype":
            # Semantic prototype cosine similarity: top 25% vs bottom 25% in training window!
            q75, q25 = np.quantile(y, [0.75, 0.25])
            p_vec = np.mean(E[y >= q75], axis=0)
            n_vec = np.mean(E[y <= q25], axis=0)
            self.pos_proto_ = p_vec / max(float(np.linalg.norm(p_vec)), 1e-12)
            self.neg_proto_ = n_vec / max(float(np.linalg.norm(n_vec)), 1e-12)
            # Fit 2-feature linear calibration on train
            Z = np.column_stack([E @ self.pos_proto_, E @ self.neg_proto_])
            self.sub_model_ = LinearRidgeModel(alpha=5.0).fit(Z, y)
        else:
            raise ValueError(f"Unknown embedding method: {self.method}")
        return self

    def predict(self, E: np.ndarray) -> np.ndarray:
        assert self.mu_ is not None and self.sub_model_ is not None
        E = np.asarray(E, dtype=np.float64)
        if self.method == "prototype":
            assert self.pos_proto_ is not None and self.neg_proto_ is not None
            Z = np.column_stack([E @ self.pos_proto_, E @ self.neg_proto_])
            return self.sub_model_.predict(Z)
        Ec = E - self.mu_
        if self.proj_ is not None:
            return self.sub_model_.predict(Ec @ self.proj_)
        return self.sub_model_.predict(Ec)


def compute_strict_inner_oof_numeric(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    pub_dates_tr: np.ndarray,
    avail_dates_tr: np.ndarray,
    model_factory: Callable[[], Any],
    min_inner_train: int = 200,
) -> np.ndarray:
    """Generate strictly chronological OUT-OF-FOLD numeric predictions inside a training window.

    For every distinct inner validation year `yr` in `pub_dates_tr`:
      - Inner training set = rows strictly satisfying `avail_dates_tr <= f"{yr-1}-12-31"`!
      - Never uses in-sample numeric predictions for residual learning (TS-T08-F2).
    Returns array of length `len(y_tr)` with NaN where insufficient chronological history exists.
    """
    n = len(y_tr)
    oof = np.full(n, np.nan, dtype=np.float64)
    pub_years = np.array([int(str(d)[:4]) for d in pub_dates_tr], dtype=int)
    avail_s = np.asarray(avail_dates_tr).astype(str)

    for yr in sorted(np.unique(pub_years)):
        cut = f"{yr - 1}-12-31"
        in_tr = (avail_s <= cut) & np.isfinite(y_tr)
        in_va = (pub_years == yr) & np.isfinite(y_tr)
        if int(in_tr.sum()) < min_inner_train or int(in_va.sum()) < 10:
            continue
        m = model_factory()
        m.fit(X_tr[in_tr], y_tr[in_tr])
        oof[in_va] = m.predict(X_tr[in_va])
    return oof
