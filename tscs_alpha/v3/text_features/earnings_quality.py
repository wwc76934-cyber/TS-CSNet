"""H1 Earnings Growth Quality Taxonomy, Lexicon (B2), Walk-Forward TF-IDF Ridge (B3) & Embedding Ridge (B4) (TS-T07 F2).

Pure NumPy/SciPy implementation (zero scikit-learn dependency) with STRICT temporal isolation:
  * Lexicon (B2) is fixed a priori from domain accounting taxonomy (zero in-sample tuning!).
  * Walk-Forward TF-IDF + Ridge (B3) fits vocabulary, IDF, feature standardization, and Ridge
    hyperparameters STRICTLY inside each causal training window (label_end_date <= train_cutoff)!
  * Walk-Forward Embedding + PCA + Ridge (B4) fits PCA (<=64 dims) + Ridge STRICTLY inside each
    causal training window (never fitting PCA or scaling on the full time span!).
  * Explicitly separates missing text (`MISSING_TEXT`) from neutral text (`NEUTRAL_TEXT`).
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr

# 15-category multi-label Chinese financial semantic taxonomy per TS-T07 F2
TAXONOMY_PATTERNS: Dict[str, Tuple[str, re.Pattern]] = {
    # --- Sustainable Operating Drivers ---
    "main_revenue_growth": ("sustainable", re.compile(r"主营业务(?:收入|规模|稳步|持续|大幅)?(?:增长|扩大|提升|向好)|营业收入(?:同比)?(?:大幅|稳步|较快|持续)?(?:增长|增加|上升)|营收(?:增长|大增)")),
    "volume_growth": ("sustainable", re.compile(r"销量(?:同比)?(?:大幅|稳步|持续)?(?:增长|增加|提升|上升)|出货量|产销量|销售规模(?:扩大|增长)|市场份额(?:提升|扩大)")),
    "price_increase": ("sustainable", re.compile(r"(?:产品|销售|市场)价格(?:上涨|上升|提高|回升|走高)|售价(?:上涨|提高)|提价|涨价|量价齐升")),
    "capacity_expansion": ("sustainable", re.compile(r"产能(?:释放|提升|扩大|扩张|爬坡)|新产线|新产能|投产|募投项目(?:达产|投产)")),
    "order_growth": ("sustainable", re.compile(r"订单(?:充足|饱满|大幅增长|增长|增加|交付)|在手订单|新签订单|客户需求(?:旺盛|增长|回暖)")),
    "cost_reduction": ("sustainable", re.compile(r"降本增效|成本(?:下降|降低|控制|减少)|费用(?:下降|减少|控制|管控)|原材料价格(?:下降|回落)|精益管理|运营效率(?:提升|提高)")),
    "gross_margin_improvement": ("sustainable", re.compile(r"毛利率(?:提升|提高|改善|上升|增长)|盈利能力(?:增强|提升|改善)|产品结构(?:优化|升级)|高毛利")),
    # --- Cyclical / Macro Drivers ---
    "cyclical_industry": ("cyclical", re.compile(r"行业(?:景气度|周期|需求|整体)(?:回暖|复苏|上行|高景气|向好)|下游需求(?:复苏|回暖|旺盛)|宏观经济")),
    "fx_impact": ("cyclical", re.compile(r"汇兑(?:收益|损益|损失)|汇率(?:波动|变动|升值|贬值)|美元升值")),
    # --- One-Off / Non-Recurring Drivers ---
    "gov_subsidy": ("one_off", re.compile(r"政府补助|财政补贴|税收返还|补助资金")),
    "investment_income": ("one_off", re.compile(r"投资收益|公允价值变动|持有交易性金融资产|股权转让收益|出售(?:股权|股票)|理财收益")),
    "asset_disposal": ("one_off", re.compile(r"资产处置|处置(?:资产|子公司|房产|土地|股权)|搬迁补偿|拆迁补偿")),
    "impairment_or_reversal": ("one_off", re.compile(r"商誉减值|资产减值|信用减值|计提(?:减值|坏账|存货跌价)|减值转回|坏账转回")),
    "accounting_policy": ("one_off", re.compile(r"会计政策(?:变更|调整)|合并报表范围|并表|同一控制下|追溯调整|会计估计")),
    "one_off_general": ("one_off", re.compile(r"非经常性损益|一次性(?:收益|损益|收入)|债务重组|业绩补偿")),
}

# Negative operating stress indicators (used to distinguish positive vs negative operating text)
_RE_NEG_OPERATING = re.compile(
    r"营业收入(?:下降|下滑|减少)|销量(?:下降|下滑|减少)|价格(?:下跌|下降|承压)|毛利率(?:下降|下滑|承压)|"
    r"市场竞争加剧|需求(?:不足|疲软|下滑)|成本(?:上升|上涨|增加)|亏损|计提(?:大额|较大)?减值"
)


def classify_change_reason_lexicon(text: str) -> Dict[str, Any]:
    """Multi-label lexicon classification for one forecast change-reason text (B2).

    Strictly separates:
      * text_status == "MISSING_TEXT"      : empty / <5 chars -> scores are NaN, NOT 0!
      * text_status == "INSUFFICIENT_INFO" : has text but matches 0 financial driver patterns
      * text_status == "CLASSIFIED"        : >=1 taxonomy driver matched
    """
    raw = str(text or "").strip()
    if len(raw) < 5:
        out: Dict[str, Any] = {
            "text_status": "MISSING_TEXT",
            "driver_regime": "missing_text",
            "n_sustainable_hits": np.nan,
            "n_cyclical_hits": np.nan,
            "n_one_off_hits": np.nan,
            "has_neg_operating": np.nan,
            "quality_lexicon_score": np.nan,
            "matched_labels": "",
        }
        for k in TAXONOMY_PATTERNS:
            out[f"tag_{k}"] = np.nan
        return out

    matched: List[str] = []
    n_sus = n_cyc = n_one = 0
    out = {}
    for label, (group, pat) in TAXONOMY_PATTERNS.items():
        hit = 1 if pat.search(raw) else 0
        out[f"tag_{label}"] = float(hit)
        if hit:
            matched.append(label)
            if group == "sustainable":
                n_sus += 1
            elif group == "cyclical":
                n_cyc += 1
            else:
                n_one += 1

    neg_op = 1 if _RE_NEG_OPERATING.search(raw) else 0
    if not matched:
        text_status = "INSUFFICIENT_INFO"
        regime = "insufficient_info"
        # Neutral / uninformative text gets 0.0 (strictly distinct from NaN for MISSING_TEXT!)
        q_score = -0.5 if neg_op else 0.0
    else:
        text_status = "CLASSIFIED"
        if n_sus > 0 and n_one == 0:
            regime = "sustainable_operating"
        elif n_one > 0 and n_sus == 0:
            regime = "one_off_nonrecurring"
        elif n_sus > 0 and n_one > 0:
            regime = "mixed_operating_and_one_off"
        else:
            regime = "cyclical_only"
        # Clean bounded earnings-quality score in [-1, +1]:
        # sustainable operating drivers (+) minus one-off non-recurring drivers (-) minus negative operating stress
        q_score = float((n_sus - 1.2 * n_one - 0.8 * neg_op) / (n_sus + n_one + n_cyc + neg_op + 1.0))

    out.update({
        "text_status": text_status,
        "driver_regime": regime,
        "n_sustainable_hits": float(n_sus),
        "n_cyclical_hits": float(n_cyc),
        "n_one_off_hits": float(n_one),
        "has_neg_operating": float(neg_op),
        "quality_lexicon_score": q_score,
        "matched_labels": "|".join(matched),
    })
    return out


def _chinese_char_ngrams(text: str, ngram_range: Tuple[int, int] = (2, 3)) -> List[str]:
    """Deterministic Chinese/alphanumeric character n-gram tokenizer (no external jieba needed)."""
    cleaned = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", " ", str(text or "")).strip()
    if not cleaned:
        return []
    tokens: List[str] = []
    lo, hi = ngram_range
    for seg in cleaned.split():
        L = len(seg)
        for n in range(lo, hi + 1):
            if L >= n:
                for i in range(L - n + 1):
                    tokens.append(seg[i : i + n])
    return tokens


class WalkForwardTfidfRidge:
    """Pure-NumPy/SciPy TF-IDF + L2 Ridge model strictly fit on causal training windows (B3)."""

    def __init__(
        self,
        max_features: int = 2500,
        min_df: int = 5,
        ridge_alpha: float = 100.0,
        ngram_range: Tuple[int, int] = (2, 3),
    ) -> None:
        self.max_features = int(max_features)
        self.min_df = int(min_df)
        self.ridge_alpha = float(ridge_alpha)
        self.ngram_range = ngram_range
        self.vocab_: Dict[str, int] = {}
        self.idf_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def _vectorize(self, texts: Sequence[str], fit: bool) -> sparse.csr_matrix:
        tokenized = [_chinese_char_ngrams(t, self.ngram_range) for t in texts]
        n_docs = len(tokenized)
        if fit:
            df_cnt: Counter = Counter()
            for toks in tokenized:
                df_cnt.update(set(toks))
            kept = [
                (tok, cnt) for tok, cnt in df_cnt.items()
                if cnt >= self.min_df and cnt <= int(0.85 * max(n_docs, 1))
            ]
            kept.sort(key=lambda kv: (-kv[1], kv[0]))
            kept = kept[: self.max_features]
            self.vocab_ = {tok: i for i, (tok, _) in enumerate(kept)}
            self.idf_ = np.array(
                [math.log((1.0 + n_docs) / (1.0 + cnt)) + 1.0 for _, cnt in kept],
                dtype=np.float64,
            )

        n_feat = len(self.vocab_)
        if n_feat == 0 or n_docs == 0:
            return sparse.csr_matrix((n_docs, max(n_feat, 1)), dtype=np.float64)

        rows, cols, vals = [], [], []
        assert self.idf_ is not None
        for r_i, toks in enumerate(tokenized):
            if not toks:
                continue
            tf = Counter(t for t in toks if t in self.vocab_)
            if not tf:
                continue
            vec_c = []
            vec_v = []
            norm_sq = 0.0
            for tok, cnt in tf.items():
                ci = self.vocab_[tok]
                v = (1.0 + math.log(cnt)) * self.idf_[ci]
                vec_c.append(ci)
                vec_v.append(v)
                norm_sq += v * v
            inv_n = 1.0 / math.sqrt(max(norm_sq, 1e-12))
            for ci, v in zip(vec_c, vec_v):
                rows.append(r_i)
                cols.append(ci)
                vals.append(v * inv_n)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n_docs, n_feat), dtype=np.float64)

    def fit(self, texts: Sequence[str], y: np.ndarray) -> "WalkForwardTfidfRidge":
        y_arr = np.asarray(y, dtype=np.float64)
        valid = np.isfinite(y_arr)
        texts_v = [texts[i] for i in range(len(texts)) if valid[i]]
        y_v = y_arr[valid]
        self.intercept_ = float(np.mean(y_v)) if len(y_v) else 0.0
        if len(y_v) < 20:
            self.vocab_ = {}
            self.coef_ = np.zeros(1, dtype=np.float64)
            return self
        X = self._vectorize(texts_v, fit=True)
        if len(self.vocab_) == 0:
            self.coef_ = np.zeros(1, dtype=np.float64)
            return self
        yc = y_v - self.intercept_
        # Solve min ||X w - yc||^2 + alpha ||w||^2 via sparse damped LSQR (fast & exact!)
        sol = lsqr(X, yc, damp=math.sqrt(self.ridge_alpha), iter_lim=300)
        self.coef_ = sol[0].astype(np.float64)
        return self

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        if not self.vocab_ or self.coef_ is None:
            return np.full(len(texts), self.intercept_, dtype=np.float64)
        X = self._vectorize(texts, fit=False)
        return self.intercept_ + (X @ self.coef_)


class WalkForwardEmbeddingRidge:
    """Frozen Embedding + Causal In-Window PCA (<=64d) + L2 Ridge interface (B4, TS-T07 F2 & G3).

    Strictly prohibits fitting PCA or standardization on full-sample embeddings:
    every fit(E_train, y_train) computes mean, top-k SVD components, and Ridge weights
    using ONLY the causal training window!
    """

    def __init__(self, n_components: int = 32, ridge_alpha: float = 100.0) -> None:
        self.n_components = int(n_components)
        self.ridge_alpha = float(ridge_alpha)
        self.mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.z_std_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(self, E: np.ndarray, y: np.ndarray) -> "WalkForwardEmbeddingRidge":
        E = np.asarray(E, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        ok = np.isfinite(y_arr) & np.all(np.isfinite(E), axis=1)
        E, y_arr = E[ok], y_arr[ok]
        self.intercept_ = float(np.mean(y_arr)) if len(y_arr) else 0.0
        if len(y_arr) < 15 or E.shape[1] == 0:
            self.coef_ = None
            return self
        self.mean_ = E.mean(axis=0)
        Ec = E - self.mean_[None, :]
        # Causal SVD PCA inside training window only!
        _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
        k = min(self.n_components, Vt.shape[0], max(1, len(y_arr) // 3))
        self.components_ = Vt[:k]  # (k, d)
        Z = Ec @ self.components_.T  # (n, k)
        self.z_std_ = np.maximum(Z.std(axis=0), 1e-8)
        Zs = Z / self.z_std_[None, :]
        gram = Zs.T @ Zs + self.ridge_alpha * np.eye(k, dtype=np.float64)
        self.coef_ = np.linalg.solve(gram, Zs.T @ (y_arr - self.intercept_))
        return self

    def predict(self, E: np.ndarray) -> np.ndarray:
        E = np.asarray(E, dtype=np.float64)
        if self.coef_ is None or self.mean_ is None or self.components_ is None or self.z_std_ is None:
            return np.full(E.shape[0], self.intercept_, dtype=np.float64)
        Zs = ((E - self.mean_[None, :]) @ self.components_.T) / self.z_std_[None, :]
        return self.intercept_ + (Zs @ self.coef_)
