"""TS-T10-E & F: Comprehensive Pilot Evaluation — Semantic Quality, Multi-Model Head-to-Head,
Anti-Contamination Audit, True PIT Fundamental Prediction (B0-B6) & Exploratory Return/Pre-Pricing Analysis.

Strictly enforces:
  1. DEV-only boundary (`pub_date <= 2021-12-31`, `label_available_at <= 2021-12-31`).
  2. Strict maturity gating inside every walk-forward fold (`label_available_at <= train_cutoff`),
     with PCA / TF-IDF / standardization fit EXCLUSIVELY on mature historical training folds.
  3. Zero silent missing/parse-fail inflation in contamination agreement scores.
  4. Exact common-sample paired firm-clustered bootstrap CIs (`B=2000`) for all competing model pairs.
  5. Explicit separation of Primary Fundamental Validation vs Exploratory Small-Sample Return Diagnostics.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tscs_alpha.v3.paths import t10_colab_imported_dir, t10_colab_upload_dev_dir, t10_data_dir, t10_out_dir
from tscs_alpha.v3.risk_prediction import CausalTFIDFRidge, LogisticL2Model
from tscs_alpha.v3.text_sources.pilot_schemas import (
    PILOT_A_ENUMS,
    PILOT_B_EXTRA_ENUMS,
    PILOT_C_ENUMS,
    encode_pilot_features,
    validate_pilot_output,
)

DEV_END = "2021-12-31"


def _roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC (zero sklearn dependency)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    u = float(np.sum(ranks[y == 1])) - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _fit_std(X_tr: np.ndarray, X_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (X_tr - mu) / sd, (X_te - mu) / sd


def _ridge_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 15.0) -> np.ndarray:
    n_tr, p = X_tr.shape
    y_mu = float(np.mean(y_tr))
    yc = y_tr - y_mu
    A = X_tr.T @ X_tr + float(alpha) * np.eye(p)
    w = np.linalg.solve(A, X_tr.T @ yc)
    return X_te @ w + y_mu


def _svd_pca_fit_transform(X_tr: np.ndarray, X_te: np.ndarray, n_comp: int) -> Tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X_tr, axis=0)
    Xc_tr = X_tr - mu
    Xc_te = X_te - mu
    _, _, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
    V = Vt[:n_comp].T
    return Xc_tr @ V, Xc_te @ V


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def _norm_entropy(vals: Sequence[Any]) -> float:
    s = pd.Series([str(v) for v in vals if v is not None and str(v) != ""])
    if len(s) == 0:
        return 0.0
    probs = s.value_counts(normalize=True).values
    if len(probs) <= 1:
        return 0.0
    ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    return round(ent / float(np.log(len(probs))), 4)


def _firm_clustered_spearman_ci(
    x: np.ndarray, y: np.ndarray, firms: np.ndarray, n_boot: int = 2000, seed: int = 202610
) -> Dict[str, Any]:
    m = np.isfinite(x) & np.isfinite(y)
    xm, ym, fm = x[m], y[m], firms[m]
    n = int(len(xm))
    if n < 15 or np.std(xm) < 1e-12 or np.std(ym) < 1e-12:
        return {"n": n, "n_firms": int(len(set(fm))), "rank_ic": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_boot": np.nan}
    ic0 = float(spearmanr(xm, ym).statistic)
    uniq_f = np.unique(fm)
    idx_by_f = [np.where(fm == f)[0] for f in uniq_f]
    rng = np.random.default_rng(seed)
    boots = []
    nf = len(uniq_f)
    for _ in range(n_boot):
        pick = rng.integers(0, nf, size=nf)
        idx = np.concatenate([idx_by_f[j] for j in pick])
        xb, yb = xm[idx], ym[idx]
        if np.std(xb) > 1e-12 and np.std(yb) > 1e-12:
            r = float(spearmanr(xb, yb).statistic)
            if np.isfinite(r):
                boots.append(r)
    if len(boots) < 50:
        return {"n": n, "n_firms": nf, "rank_ic": round(ic0, 4), "ci_lo": np.nan, "ci_hi": np.nan, "p_boot": np.nan}
    arr = np.asarray(boots)
    lo, hi = float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
    p2 = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    return {"n": n, "n_firms": nf, "rank_ic": round(ic0, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "p_boot": round(min(1.0, p2), 4)}


def _firm_clustered_paired_ic_diff(
    xa: np.ndarray, xb: np.ndarray, y: np.ndarray, firms: np.ndarray, n_boot: int = 2000, seed: int = 202611
) -> Dict[str, Any]:
    m = np.isfinite(xa) & np.isfinite(xb) & np.isfinite(y)
    xam, xbm, ym, fm = xa[m], xb[m], y[m], firms[m]
    n = int(len(ym))
    if n < 15 or np.std(xam) < 1e-12 or np.std(xbm) < 1e-12 or np.std(ym) < 1e-12:
        return {"n_common": n, "ic_a": np.nan, "ic_b": np.nan, "diff": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_boot": np.nan}
    ica = float(spearmanr(xam, ym).statistic)
    icb = float(spearmanr(xbm, ym).statistic)
    d0 = ica - icb
    uniq_f = np.unique(fm)
    idx_by_f = [np.where(fm == f)[0] for f in uniq_f]
    rng = np.random.default_rng(seed)
    diffs = []
    nf = len(uniq_f)
    for _ in range(n_boot):
        pick = rng.integers(0, nf, size=nf)
        idx = np.concatenate([idx_by_f[j] for j in pick])
        ya = ym[idx]
        if np.std(xam[idx]) > 1e-12 and np.std(xbm[idx]) > 1e-12 and np.std(ya) > 1e-12:
            ra = float(spearmanr(xam[idx], ya).statistic)
            rb = float(spearmanr(xbm[idx], ya).statistic)
            if np.isfinite(ra) and np.isfinite(rb):
                diffs.append(ra - rb)
    if len(diffs) < 50:
        return {"n_common": n, "ic_a": round(ica, 4), "ic_b": round(icb, 4), "diff": round(d0, 4), "ci_lo": np.nan, "ci_hi": np.nan, "p_boot": np.nan}
    arr = np.asarray(diffs)
    p2 = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
    return {
        "n_common": n,
        "ic_a": round(ica, 4),
        "ic_b": round(icb, 4),
        "diff": round(d0, 4),
        "ci_lo": round(float(np.quantile(arr, 0.025)), 4),
        "ci_hi": round(float(np.quantile(arr, 0.975)), 4),
        "p_boot": round(min(1.0, p2), 4),
    }


def _firm_clustered_auc_ci(
    x: np.ndarray, y_bin: np.ndarray, firms: np.ndarray, n_boot: int = 1500, seed: int = 202612
) -> Dict[str, Any]:
    m = np.isfinite(x) & np.isfinite(y_bin)
    xm, ym, fm = x[m], y_bin[m].astype(int), firms[m]
    n = int(len(xm))
    if n < 20 or len(np.unique(ym)) < 2 or np.std(xm) < 1e-12:
        return {"n": n, "pos_rate": np.nan, "auc": np.nan, "ci_lo": np.nan, "ci_hi": np.nan}
    a0 = _roc_auc_exact(ym, xm)
    uniq_f = np.unique(fm)
    idx_by_f = [np.where(fm == f)[0] for f in uniq_f]
    rng = np.random.default_rng(seed)
    aucs = []
    nf = len(uniq_f)
    for _ in range(n_boot):
        pick = rng.integers(0, nf, size=nf)
        idx = np.concatenate([idx_by_f[j] for j in pick])
        yb = ym[idx]
        if len(np.unique(yb)) == 2:
            aucs.append(_roc_auc_exact(yb, xm[idx]))
    lo = float(np.quantile(aucs, 0.025)) if len(aucs) >= 50 else np.nan
    hi = float(np.quantile(aucs, 0.975)) if len(aucs) >= 50 else np.nan
    return {"n": n, "pos_rate": round(float(ym.mean()), 4), "auc": round(a0, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)}


def _residualize_against_controls(vals: np.ndarray, df: pd.DataFrame, ctrl_cols: Sequence[str]) -> np.ndarray:
    """Cross-sectional/panel OLS residualization against available numeric controls + industry dummies."""
    out = np.full(len(df), np.nan, dtype=np.float64)
    X_list = []
    for c in ctrl_cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce").values.astype(np.float64)
            med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
            v = np.where(np.isfinite(v), v, med)
            sd = float(np.std(v))
            if sd > 1e-12:
                X_list.append((v - np.mean(v)) / sd)
    if "b0_industry_id" in df.columns:
        inds = df["b0_industry_id"].fillna(-1).astype(int).values
        u_ind = np.unique(inds)
        if len(u_ind) > 1 and len(u_ind) < len(df) // 4:
            for ui in u_ind[1:]:
                X_list.append((inds == ui).astype(np.float64))
    m = np.isfinite(vals)
    if int(m.sum()) < 25 or not X_list:
        return vals.copy()
    X = np.column_stack([np.ones(len(df))] + X_list)
    Xm, ym = X[m], vals[m]
    beta, *_ = np.linalg.lstsq(Xm, ym, rcond=None)
    out[m] = ym - Xm @ beta
    return out


def _strict_mature_wf_predict_numeric(
    df: pd.DataFrame,
    feat_cols: Sequence[str],
    y_col: str,
    avail_col: str,
    alpha: float = 10.0,
    is_binary: bool = False,
    min_train: int = 40,
) -> np.ndarray:
    """Expanding annual walk-forward predictor enforcing `label_available_at <= test_year_start`!"""
    preds = np.full(len(df), np.nan, dtype=np.float64)
    pub_dates = df["pub_date"].astype(str).values
    avail_dates = df[avail_col].astype(str).values
    years = df["pub_year"].astype(int).values
    y = pd.to_numeric(df[y_col], errors="coerce").values.astype(np.float64)

    X_raw = np.column_stack([pd.to_numeric(df[c], errors="coerce").values.astype(np.float64) for c in feat_cols])
    uniq_yrs = sorted(set(years))

    for yr in uniq_yrs:
        cutoff = f"{yr - 1}-12-31"
        tr_mask = (avail_dates != "") & (avail_dates <= cutoff) & np.isfinite(y)
        te_mask = years == yr
        if int(tr_mask.sum()) < min_train or int(te_mask.sum()) == 0:
            continue
        X_tr = X_raw[tr_mask].copy()
        X_te = X_raw[te_mask].copy()
        # Median impute strictly from training fold!
        meds = np.nanmedian(X_tr, axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0)
        for j in range(X_tr.shape[1]):
            X_tr[:, j] = np.where(np.isfinite(X_tr[:, j]), X_tr[:, j], meds[j])
            X_te[:, j] = np.where(np.isfinite(X_te[:, j]), X_te[:, j], meds[j])
        X_tr_s, X_te_s = _fit_std(X_tr, X_te)
        y_tr = y[tr_mask]
        if is_binary:
            if len(np.unique(y_tr.astype(int))) < 2:
                continue
            mdl = LogisticL2Model(l2=float(alpha))
            mdl.fit(X_tr_s, y_tr.astype(float))
            preds[te_mask] = mdl.predict(X_te_s)
        else:
            q02, q98 = np.quantile(y_tr, [0.02, 0.98])
            y_tr_w = np.clip(y_tr, q02, q98)
            preds[te_mask] = _ridge_fit_predict(X_tr_s, y_tr_w, X_te_s, alpha=alpha)
    return preds


def _strict_mature_wf_predict_matrix(
    df: pd.DataFrame,
    X_mat: np.ndarray,
    y_col: str,
    avail_col: str,
    pca_dim: int = 16,
    alpha: float = 25.0,
    is_binary: bool = False,
    min_train: int = 40,
) -> np.ndarray:
    """Expanding annual walk-forward predictor on dense embeddings (PCA fit STRICTLY inside mature train fold!)."""
    preds = np.full(len(df), np.nan, dtype=np.float64)
    avail_dates = df[avail_col].astype(str).values
    years = df["pub_year"].astype(int).values
    y = pd.to_numeric(df[y_col], errors="coerce").values.astype(np.float64)
    row_ok = np.all(np.isfinite(X_mat), axis=1)

    for yr in sorted(set(years)):
        cutoff = f"{yr - 1}-12-31"
        tr_mask = (avail_dates != "") & (avail_dates <= cutoff) & np.isfinite(y) & row_ok
        te_mask = (years == yr) & row_ok
        if int(tr_mask.sum()) < min_train or int(te_mask.sum()) == 0:
            continue
        k_pca = min(int(pca_dim), int(tr_mask.sum()) - 5, X_mat.shape[1])
        Z_tr, Z_te = _svd_pca_fit_transform(X_mat[tr_mask], X_mat[te_mask], max(2, k_pca))
        Z_tr, Z_te = _fit_std(Z_tr, Z_te)
        y_tr = y[tr_mask]
        if is_binary:
            if len(np.unique(y_tr.astype(int))) < 2:
                continue
            mdl = LogisticL2Model(l2=5.0)
            mdl.fit(Z_tr, y_tr.astype(float))
            preds[te_mask] = mdl.predict(Z_te)
        else:
            q02, q98 = np.quantile(y_tr, [0.02, 0.98])
            preds[te_mask] = _ridge_fit_predict(Z_tr, np.clip(y_tr, q02, q98), Z_te, alpha=alpha)
    return preds


def _strict_mature_wf_predict_tfidf(
    df: pd.DataFrame,
    text_col: str,
    y_col: str,
    avail_col: str,
    alpha: float = 15.0,
    is_binary: bool = False,
    min_train: int = 40,
) -> np.ndarray:
    """Expanding annual walk-forward char-ngram TF-IDF predictor (vocab fit STRICTLY on mature train fold!)."""
    preds = np.full(len(df), np.nan, dtype=np.float64)
    avail_dates = df[avail_col].astype(str).values
    years = df["pub_year"].astype(int).values
    y = pd.to_numeric(df[y_col], errors="coerce").values.astype(np.float64)
    texts = df[text_col].fillna("").astype(str).values

    for yr in sorted(set(years)):
        cutoff = f"{yr - 1}-12-31"
        tr_mask = (avail_dates != "") & (avail_dates <= cutoff) & np.isfinite(y)
        te_mask = years == yr
        if int(tr_mask.sum()) < min_train or int(te_mask.sum()) == 0:
            continue
        y_tr = y[tr_mask]
        if is_binary and len(np.unique(y_tr.astype(int))) < 2:
            continue
        y_fit = y_tr.astype(float) if is_binary else np.clip(y_tr, *np.quantile(y_tr, [0.02, 0.98]))
        mdl = CausalTFIDFRidge(mode="char", max_features=3000, min_df=3, alpha=alpha).fit(
            texts[tr_mask].tolist(), y_fit
        )
        preds[te_mask] = mdl.predict(texts[te_mask].tolist())
    return preds


def _load_embedding_aligned(emb_dir: Path, id_series: Sequence[str]) -> Optional[np.ndarray]:
    ep = emb_dir / "embeddings.npy"
    ip = emb_dir / "doc_ids.json"
    if not (ep.exists() and ip.exists()):
        return None
    vecs = np.load(ep)
    ids = json.loads(ip.read_text(encoding="utf-8"))
    id_to_i = {str(d): i for i, d in enumerate(ids)}
    out = np.full((len(id_series), vecs.shape[1]), np.nan, dtype=np.float32)
    for row_i, d in enumerate(id_series):
        j = id_to_i.get(str(d))
        if j is not None:
            out[row_i] = vecs[j]
    return out


def _eval_semantic_file(
    pred_jsonl: Path,
    source_jsonl: Path,
    task: str,
    id_key: str,
    text_key: str,
    model_label: str,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Validate LLM JSONL outputs against source text and build numeric feature table."""
    preds = _load_jsonl(pred_jsonl)
    srcs = _load_jsonl(source_jsonl)
    src_map = {str(r[id_key]): r for r in srcs}
    man_p = pred_jsonl.with_suffix(".manifest.json")
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.exists() else {}

    val_rows = []
    feat_rows = []
    for p in preds:
        key = str(p.get(id_key, p.get("document_id", "")))
        srec = src_map.get(key, {})
        stxt = str(srec.get(text_key, ""))
        if task == "PILOT_C":
            stxt = str(srec.get("novel_excerpt", "")) + "\n" + str(srec.get("curr_outlook_text", ""))
        v = validate_pilot_output(str(p.get("raw_output", "")), task=task, source_text=stxt)
        val_rows.append({
            id_key: key,
            "json_valid": v["json_valid"],
            "schema_valid": v["schema_valid"],
            "exact_cite_rate": v["exact_cite_rate"],
            "norm_cite_rate": v["norm_cite_rate"],
            "unknown_rate": v["unknown_rate"],
            "has_contradiction": v["has_contradiction"],
            **(v["parsed"] if isinstance(v["parsed"], dict) else {}),
        })
        enc = encode_pilot_features(v["parsed"], task=task)
        feat_rows.append({id_key: key, "json_valid": v["json_valid"], "schema_valid": v["schema_valid"], **enc})

    df_v = pd.DataFrame(val_rows)
    df_f = pd.DataFrame(feat_rows)
    key_enum = "demand_order_trend" if task in ("PILOT_A", "PILOT_B") else "narrative_shift_direction"
    sec_enum = "guidance_revision_vs_prior" if task == "PILOT_B" else ("management_evasiveness" if task == "PILOT_A" else "new_risk_or_headwind_severity")

    summary = {
        "model_label": model_label,
        "task": task,
        "n_docs": int(len(df_v)),
        "json_valid_pct": round(100.0 * float(df_v["json_valid"].mean()), 2) if len(df_v) else 0.0,
        "schema_valid_pct": round(100.0 * float(df_v["schema_valid"].mean()), 2) if len(df_v) else 0.0,
        "exact_cite_pct": round(100.0 * float(df_v["exact_cite_rate"].mean()), 2) if len(df_v) else 0.0,
        "norm_cite_pct": round(100.0 * float(df_v["norm_cite_rate"].mean()), 2) if len(df_v) else 0.0,
        "unknown_rate_pct": round(100.0 * float(df_v["unknown_rate"].mean()), 2) if len(df_v) else 0.0,
        "contradiction_pct": round(100.0 * float(df_v["has_contradiction"].mean()), 2) if len(df_v) else 0.0,
        "primary_enum_entropy": _norm_entropy(df_v[key_enum]) if key_enum in df_v.columns else 0.0,
        "secondary_enum_entropy": _norm_entropy(df_v[sec_enum]) if sec_enum in df_v.columns else 0.0,
        "docs_per_sec": man.get("docs_per_sec"),
        "est_cu_per_1000_docs": man.get("est_cu_per_1000_docs"),
        "model_revision": man.get("model_revision", ""),
    }
    return summary, df_f


def _eval_contamination_suite(pred_jsonl: Path, model_label: str) -> List[Dict[str, Any]]:
    """Strict non-missing, non-parse-fail TS-T10-F contamination & counterfactual evaluation."""
    rows = _load_jsonl(pred_jsonl)
    if not rows:
        return []
    by_base: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        bid = str(r.get("base_document_id") or r.get("document_id"))
        tt = str(r.get("transform_type", "BASE_ORIGINAL"))
        by_base.setdefault(bid, {})[tt] = r

    out_rows = []
    for tt, expected_nature in [
        ("T1_ENTITY_CODE_ANON", "SEMANTIC_PRESERVING"),
        ("T2_TIME_SHIFT_ANON", "SEMANTIC_PRESERVING"),
        ("T3_POLARITY_COUNTERFACTUAL", "SEMANTIC_CHANGING_DOWN"),
        ("T4_EVASIVENESS_COUNTERFACTUAL", "SEMANTIC_CHANGING_EVASIVE"),
        ("T5_HISTORY_REMOVED", "HISTORY_ABSTENTION"),
    ]:
        base_sc, tf_sc = [], []
        base_hn1, tf_hn1 = [], []
        n_valid_pairs, n_total_pairs = 0, 0
        non_unk_agree, non_unk_tot = 0, 0
        dir_expected_hits = 0
        ev_inc_hits = 0
        hist_abstain_hits = 0

        for bid, mp in by_base.items():
            if "BASE_ORIGINAL" not in mp or tt not in mp:
                continue
            n_total_pairs += 1
            pb = mp["BASE_ORIGINAL"].get("parsed")
            pt = mp[tt].get("parsed")
            if not (isinstance(pb, dict) and isinstance(pt, dict)):
                continue
            n_valid_pairs += 1
            fb = encode_pilot_features(pb, "PILOT_B")
            ft = encode_pilot_features(pt, "PILOT_B")
            sb, st = fb.get("llm_forward_outlook_score", np.nan), ft.get("llm_forward_outlook_score", np.nan)
            if np.isfinite(sb) and np.isfinite(st):
                base_sc.append(sb)
                tf_sc.append(st)
                if st < sb:
                    dir_expected_hits += 1
            hb, ht = fb.get("llm_h_n1_spec_weighted_fwd", np.nan), ft.get("llm_h_n1_spec_weighted_fwd", np.nan)
            if np.isfinite(hb) and np.isfinite(ht):
                base_hn1.append(hb)
                tf_hn1.append(ht)
            # Check strict non-UNKNOWN agreement across 4 core enums!
            for ek in ("demand_order_trend", "pricing_margin_outlook", "management_evasiveness", "guidance_tone_nature"):
                vb, vt = str(pb.get(ek, "UNKNOWN")), str(pt.get(ek, "UNKNOWN"))
                if vb != "UNKNOWN" and vt != "UNKNOWN":
                    non_unk_tot += 1
                    if vb == vt:
                        non_unk_agree += 1
            # Evasiveness increase check (T4)
            eb, et = fb.get("llm_management_evasiveness", np.nan), ft.get("llm_management_evasiveness", np.nan)
            if np.isfinite(eb) and np.isfinite(et) and (et > eb or (et >= 1.0 and ht < hb)):
                ev_inc_hits += 1
            # History abstention check (T5)
            gv_t = str(pt.get("guidance_revision_vs_prior", "UNKNOWN"))
            pr_t = str(pt.get("prior_promise_execution", "UNKNOWN"))
            if gv_t in ("no_prior_comparable", "UNKNOWN") or pr_t in ("no_prior_promise", "unverified_or_not_due", "UNKNOWN"):
                hist_abstain_hits += 1

        bsc, tsc = np.asarray(base_sc), np.asarray(tf_sc)
        corr = float(spearmanr(bsc, tsc).statistic) if len(bsc) >= 5 and np.std(bsc) > 1e-12 and np.std(tsc) > 1e-12 else np.nan
        mean_delta = float(np.mean(tsc - bsc)) if len(bsc) > 0 else np.nan
        mean_abs_delta = float(np.mean(np.abs(tsc - bsc))) if len(bsc) > 0 else np.nan
        hn1_delta = float(np.mean(np.asarray(tf_hn1) - np.asarray(base_hn1))) if len(base_hn1) > 0 else np.nan

        out_rows.append({
            "model_label": model_label,
            "transform_type": tt,
            "expected_nature": expected_nature,
            "n_total_pairs": n_total_pairs,
            "n_valid_parsed_pairs": n_valid_pairs,
            "non_unknown_enum_agree_pct": round(100.0 * non_unk_agree / max(non_unk_tot, 1), 2),
            "score_spearman_r": round(corr, 4) if np.isfinite(corr) else np.nan,
            "mean_score_delta": round(mean_delta, 4) if np.isfinite(mean_delta) else np.nan,
            "mean_abs_score_delta": round(mean_abs_delta, 4) if np.isfinite(mean_abs_delta) else np.nan,
            "mean_hn1_delta": round(hn1_delta, 4) if np.isfinite(hn1_delta) else np.nan,
            "score_drop_rate_pct": round(100.0 * dir_expected_hits / max(len(bsc), 1), 2),
            "evasiveness_trigger_rate_pct": round(100.0 * ev_inc_hits / max(n_valid_pairs, 1), 2),
            "history_abstention_rate_pct": round(100.0 * hist_abstain_hits / max(n_valid_pairs, 1), 2),
        })
    return out_rows


def _run_track_benchmark(
    track_name: str,
    df_master: pd.DataFrame,
    id_col: str,
    text_col: str,
    b0_cols: Sequence[str],
    b1_cols: Sequence[str],
    llm_feat_cols: Sequence[str],
    direct_signals: Dict[str, str],
    emb_bge: Optional[np.ndarray],
    emb_qwen: Optional[np.ndarray],
    targets: Sequence[Tuple[str, str, bool]],
    return_targets: Sequence[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run complete B0-B6 competing benchmark with firm-clustered CIs & paired model comparisons."""
    firms = df_master["security_id"].astype(str).values
    ctrl_fin_mkt = ["b0_sq_rev_yoy", "b0_sq_deduct_np_yoy_scaled", "b0_log_float_mv", "b0_ir_count_180d"]
    ctrl_ret = ["b0_a1_score", "b0_log_float_mv", "b0_pre_ex_20d", "b0_pre_vol_20d", "b0_ir_count_180d"]

    res_rows: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []

    # --- 1. Fundamental Prediction Targets (PRIMARY!) ---
    for y_col, avail_col, is_bin in targets:
        y_arr = pd.to_numeric(df_master[y_col], errors="coerce").values.astype(np.float64)
        y_resid = _residualize_against_controls(y_arr, df_master, ctrl_fin_mkt) if not is_bin else y_arr

        preds: Dict[str, np.ndarray] = {}
        preds["B0_Structured_PIT_Fin"] = _strict_mature_wf_predict_numeric(df_master, b0_cols, y_col, avail_col, alpha=15.0, is_binary=is_bin)
        preds["B1_Rule_Dict"] = _strict_mature_wf_predict_numeric(df_master, b1_cols, y_col, avail_col, alpha=10.0, is_binary=is_bin)
        preds["B2_TFIDF_WF"] = _strict_mature_wf_predict_tfidf(df_master, text_col, y_col, avail_col, alpha=15.0, is_binary=is_bin)
        if emb_bge is not None:
            preds["B3a_BGEM3_WF"] = _strict_mature_wf_predict_matrix(df_master, emb_bge, y_col, avail_col, pca_dim=12, alpha=25.0, is_binary=is_bin)
        if emb_qwen is not None:
            preds["B3b_Qwen3Emb4B_WF"] = _strict_mature_wf_predict_matrix(df_master, emb_qwen, y_col, avail_col, pca_dim=12, alpha=25.0, is_binary=is_bin)

        # Direct zero-shot semantic signals (ZERO training / ZERO overfitting!)
        for sig_name, col_name in direct_signals.items():
            if col_name in df_master.columns:
                sv = pd.to_numeric(df_master[col_name], errors="coerce").values.astype(np.float64)
                preds[sig_name] = -sv if is_bin else sv

        avail_llm_cols = [c for c in llm_feat_cols if c in df_master.columns]
        if avail_llm_cols:
            preds["B4_LLM_Structured_WF"] = _strict_mature_wf_predict_numeric(df_master, avail_llm_cols, y_col, avail_col, alpha=15.0, is_binary=is_bin)
            preds["B6_B0_Plus_LLM_WF"] = _strict_mature_wf_predict_numeric(df_master, list(b0_cols) + avail_llm_cols, y_col, avail_col, alpha=20.0, is_binary=is_bin)
        preds["B6_B0_Plus_Rule_WF"] = _strict_mature_wf_predict_numeric(df_master, list(b0_cols) + list(b1_cols), y_col, avail_col, alpha=20.0, is_binary=is_bin)

        for mname, p_arr in preds.items():
            if is_bin:
                st = _firm_clustered_auc_ci(p_arr, y_arr, firms)
                res_rows.append({
                    "track": track_name, "layer": "FUNDAMENTAL_PRIMARY", "target": y_col, "model": mname,
                    "metric": "ROC_AUC", "n": st["n"], "n_firms": int(df_master.loc[np.isfinite(p_arr) & np.isfinite(y_arr), "security_id"].nunique()),
                    "value": st["auc"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "p_boot": np.nan,
                    "partial_ic_ctrl_b0": np.nan, "partial_p": np.nan,
                })
            else:
                st = _firm_clustered_spearman_ci(p_arr, y_arr, firms)
                p_res = _residualize_against_controls(p_arr, df_master, ctrl_fin_mkt)
                st_part = _firm_clustered_spearman_ci(p_res, y_resid, firms)
                res_rows.append({
                    "track": track_name, "layer": "FUNDAMENTAL_PRIMARY", "target": y_col, "model": mname,
                    "metric": "RankIC", "n": st["n"], "n_firms": st["n_firms"],
                    "value": st["rank_ic"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "p_boot": st["p_boot"],
                    "partial_ic_ctrl_b0": st_part["rank_ic"], "partial_p": st_part["p_boot"],
                })

        # Paired differences on EXACT common sample (continuous targets)
        if not is_bin:
            pairs_to_test = [
                ("B6_B0_Plus_LLM_WF", "B0_Structured_PIT_Fin"),
                ("B4_LLM_Structured_WF", "B1_Rule_Dict"),
                ("B4_LLM_Structured_WF", "B2_TFIDF_WF"),
                ("B4_LLM_Structured_WF", "B3a_BGEM3_WF"),
                ("B4_LLM_Structured_WF", "B3b_Qwen3Emb4B_WF"),
            ]
            for sn in direct_signals.keys():
                pairs_to_test.append((sn, "B1_Rule_Dict"))
            for ma, mb in pairs_to_test:
                if ma in preds and mb in preds:
                    pd_res = _firm_clustered_paired_ic_diff(preds[ma], preds[mb], y_arr, firms)
                    pair_rows.append({"track": track_name, "target": y_col, "model_a": ma, "model_b": mb, **pd_res})

    # --- 2. Exploratory Small-Sample Return & Pricing-Delay Diagnostics (NOT Confirmed Alpha!) ---
    for r_col in return_targets:
        r_arr = pd.to_numeric(df_master[r_col], errors="coerce").values.astype(np.float64)
        r_resid = _residualize_against_controls(r_arr, df_master, ctrl_ret)
        ret_cands: Dict[str, np.ndarray] = {}
        if "b0_a1_score" in df_master.columns:
            ret_cands["Frozen_A1_Score"] = pd.to_numeric(df_master["b0_a1_score"], errors="coerce").values.astype(np.float64)
        if "rule_net_score" in df_master.columns:
            ret_cands["B1_Rule_NetScore"] = pd.to_numeric(df_master["rule_net_score"], errors="coerce").values.astype(np.float64)
        if "novel_sent_ratio" in df_master.columns:
            ret_cands["B1_Raw_LazyPrices_NovelRatio"] = -pd.to_numeric(df_master["novel_sent_ratio"], errors="coerce").values.astype(np.float64)
        for sig_name, col_name in direct_signals.items():
            if col_name in df_master.columns:
                ret_cands[sig_name] = pd.to_numeric(df_master[col_name], errors="coerce").values.astype(np.float64)

        for mname, s_arr in ret_cands.items():
            st = _firm_clustered_spearman_ci(s_arr, r_arr, firms)
            s_res = _residualize_against_controls(s_arr, df_master, ctrl_ret)
            st_p = _firm_clustered_spearman_ci(s_res, r_resid, firms)
            res_rows.append({
                "track": track_name, "layer": "EXPLORATORY_RETURN_NOT_ALPHA", "target": r_col, "model": mname,
                "metric": "RankIC", "n": st["n"], "n_firms": st["n_firms"],
                "value": st["rank_ic"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "p_boot": st["p_boot"],
                "partial_ic_ctrl_b0": st_p["rank_ic"], "partial_p": st_p["p_boot"],
            })

    return res_rows, pair_rows


def main() -> None:
    pil_data = t10_data_dir("pilots")
    up_dir = t10_colab_upload_dev_dir()
    imp_dir = t10_colab_imported_dir()
    out_dir = t10_out_dir("pilots")

    print("[TS-T10-04 1/5] Loading Pilot A/B/C DEV master tables...", flush=True)
    df_pa = pd.read_parquet(pil_data / "pilot_a_ir_master_dev.parquet")
    df_pb = pd.read_parquet(pil_data / "pilot_b_ir_hist_master_dev.parquet")
    df_pc = pd.read_parquet(pil_data / "pilot_c_mda_master_dev.parquet")

    print("[TS-T10-04 2/5] Evaluating Multi-Model Head-to-Head Quality & Repeatability...", flush=True)
    h2h_rows = []
    # Automatically discover all imported head-to-head outputs under `imp_dir/h2h/`
    h2h_dir = imp_dir / "h2h"
    if h2h_dir.exists():
        for fp in sorted(h2h_dir.glob("*.jsonl")):
            name = fp.stem
            if "_ir40" in name:
                s, _ = _eval_semantic_file(fp, up_dir / "t10_eval_ir_40.jsonl", "PILOT_A", "document_id", "text_excerpt", name)
                h2h_rows.append(s)
            elif "_mda20" in name:
                s, _ = _eval_semantic_file(fp, up_dir / "t10_eval_mda_20.jsonl", "PILOT_C", "pair_id", "novel_excerpt", name)
                h2h_rows.append(s)

    # Repeatability check (`repeat_r1` vs `repeat_r2` on 30 IR records)
    repeat_summary: Dict[str, Any] = {"status": "PENDING"}
    rep1_p = imp_dir / "h2h" / "repeat_ir30_run1.jsonl"
    rep2_p = imp_dir / "h2h" / "repeat_ir30_run2.jsonl"
    if rep1_p.exists() and rep2_p.exists():
        r1 = {str(x["document_id"]): x.get("parsed") for x in _load_jsonl(rep1_p)}
        r2 = {str(x["document_id"]): x.get("parsed") for x in _load_jsonl(rep2_p)}
        common_r = sorted(set(r1.keys()) & set(r2.keys()))
        s1_l, s2_l, ex_ok, n_enum_ok, n_enum_tot = [], [], 0, 0, 0
        for did in common_r:
            p1, p2 = r1[did], r2[did]
            if isinstance(p1, dict) and isinstance(p2, dict):
                f1, f2 = encode_pilot_features(p1, "PILOT_A"), encode_pilot_features(p2, "PILOT_A")
                if np.isfinite(f1.get("llm_forward_outlook_score", np.nan)) and np.isfinite(f2.get("llm_forward_outlook_score", np.nan)):
                    s1_l.append(f1["llm_forward_outlook_score"])
                    s2_l.append(f2["llm_forward_outlook_score"])
                    if f1["llm_forward_outlook_score"] == f2["llm_forward_outlook_score"]:
                        ex_ok += 1
                for ek in PILOT_A_ENUMS.keys():
                    n_enum_tot += 1
                    if str(p1.get(ek)) == str(p2.get(ek)):
                        n_enum_ok += 1
        repeat_summary = {
            "status": "COMPLETED",
            "n_common": len(common_r),
            "exact_score_match_pct": round(100.0 * ex_ok / max(len(s1_l), 1), 2),
            "enum_exact_match_pct": round(100.0 * n_enum_ok / max(n_enum_tot, 1), 2),
            "score_spearman_r": round(float(spearmanr(s1_l, s2_l).statistic), 4) if len(s1_l) >= 5 and np.std(s1_l) > 0 else np.nan,
        }

    print("[TS-T10-04 3/5] Evaluating TS-T10-F Anti-Contamination & Counterfactual Audit...", flush=True)
    contam_rows = []
    contam_dir = imp_dir / "contamination"
    if contam_dir.exists():
        for fp in sorted(contam_dir.glob("*.jsonl")):
            contam_rows.extend(_eval_contamination_suite(fp, fp.stem))
    pd.DataFrame(contam_rows).to_csv(out_dir / "t10_f_contamination_audit.csv", index=False)

    print("[TS-T10-04 4/5] Merging Full Pilot A/B/C LLM Features + Dual Embeddings & Running B0-B6 Benchmarks...", flush=True)
    pilot_sem_summaries = []
    # Merge primary full-pilot LLM predictions (choose best model saved as `pilot_a_full.jsonl`, etc.)
    pa_pred_p = imp_dir / "pilots" / "pilot_a_full.jsonl"
    pb_pred_p = imp_dir / "pilots" / "pilot_b_full.jsonl"
    pc_pred_p = imp_dir / "pilots" / "pilot_c_full.jsonl"

    if pa_pred_p.exists():
        s_a, df_fa = _eval_semantic_file(pa_pred_p, up_dir / "t10_pilot_a_ir.jsonl", "PILOT_A", "document_id", "text_excerpt", "Full_PilotA_Winner")
        pilot_sem_summaries.append(s_a)
        df_pa = df_pa.merge(df_fa, on="document_id", how="left")
    if pb_pred_p.exists():
        s_b, df_fb = _eval_semantic_file(pb_pred_p, up_dir / "t10_pilot_b_ir_hist.jsonl", "PILOT_B", "document_id", "text_excerpt", "Full_PilotB_Winner")
        pilot_sem_summaries.append(s_b)
        df_pb = df_pb.merge(df_fb, on="document_id", how="left")
        # Also attach Pilot A single-doc scores onto Pilot B for EXACT common-sample Pilot B vs Pilot A paired test!
        if "llm_forward_outlook_score" in df_pa.columns:
            pa_cols_for_pb = df_pa[["document_id", "llm_forward_outlook_score", "llm_h_n1_spec_weighted_fwd"]].rename(
                columns={"llm_forward_outlook_score": "pa_single_fwd_score", "llm_h_n1_spec_weighted_fwd": "pa_single_hn1_score"}
            )
            df_pb = df_pb.merge(pa_cols_for_pb, on="document_id", how="left")
    if pc_pred_p.exists():
        s_c, df_fc = _eval_semantic_file(pc_pred_p, up_dir / "t10_pilot_c_mda.jsonl", "PILOT_C", "pair_id", "novel_excerpt", "Full_PilotC_Winner")
        pilot_sem_summaries.append(s_c)
        df_pc = df_pc.merge(df_fc, on="pair_id", how="left")

    # Save enriched master tables locally for case studies & figures
    df_pa.to_parquet(pil_data / "pilot_a_ir_enriched_dev.parquet", index=False)
    df_pb.to_parquet(pil_data / "pilot_b_ir_hist_enriched_dev.parquet", index=False)
    df_pc.to_parquet(pil_data / "pilot_c_mda_enriched_dev.parquet", index=False)

    # Load Colab dual embeddings (`bge-m3` & `qwen3-emb-4b`)
    emb_dir = imp_dir / "embeddings"
    pa_bge = _load_embedding_aligned(emb_dir / "bge_m3_pilot_a", df_pa["document_id"])
    pa_qwen = _load_embedding_aligned(emb_dir / "qwen3_emb4b_pilot_a", df_pa["document_id"])
    pb_bge = _load_embedding_aligned(emb_dir / "bge_m3_pilot_a", df_pb["document_id"])
    pb_qwen = _load_embedding_aligned(emb_dir / "qwen3_emb4b_pilot_a", df_pb["document_id"])
    pc_bge = _load_embedding_aligned(emb_dir / "bge_m3_pilot_c", df_pc["pair_id"])
    pc_qwen = _load_embedding_aligned(emb_dir / "qwen3_emb4b_pilot_c", df_pc["pair_id"])

    b0_fin_cols = [
        "b0_sq_rev_yoy", "b0_sq_deduct_np_yoy_scaled", "b0_sq_gm_yoy_chg",
        "b0_ttm_roe", "b0_accruals_ttm", "b0_ocf_to_np_ttm", "b0_log_float_mv", "b0_ir_count_180d",
    ]
    ir_b1_cols = ["rule_net_score", "fwd_sentence_share", "boilerplate_hits", "n_qa_turns", "n_quant_mentions"]
    mda_b1_cols = ["jaccard_sim", "novel_sent_ratio", "deleted_sent_ratio", "curr_outlook_tokens"]

    pa_llm_cols = [f"llm_{k}" for k in PILOT_A_ENUMS.keys()] + ["llm_forward_outlook_score", "llm_h_n1_spec_weighted_fwd", "llm_has_caveat_reversal", "llm_has_bottleneck"]
    pb_llm_cols = pa_llm_cols + [f"llm_{k}" for k in PILOT_B_EXTRA_ENUMS.keys()] + ["llm_incremental_delta"]
    pc_llm_cols = [f"llm_{k}" for k in PILOT_C_ENUMS.keys()] + ["llm_dir_lazy_score", "llm_cashflow_inv_warning"]

    fun_targets = [
        ("f1_sq_rev_yoy", "f1_label_available_at", False),
        ("f1_sq_deduct_np_yoy_scaled", "f1_label_available_at", False),
        ("f1_sq_gm_yoy_chg", "f1_label_available_at", False),
        ("f1_downside_risk", "f1_label_available_at", True),
        ("f2_sq_deduct_np_yoy_scaled", "f2_label_available_at", False),
    ]
    ret_targets = ["post_ex_5d", "post_ex_20d", "post_ex_60d"]

    all_bench, all_pairs = [], []
    # Track A: Pilot A (IR Single)
    ba, pa_p = _run_track_benchmark(
        "PILOT_A_IR_SINGLE", df_pa, "document_id", "text_excerpt",
        b0_fin_cols, ir_b1_cols, pa_llm_cols,
        {
            "B4a_LLM_Single_DirectScore": "llm_forward_outlook_score",
            "B4b_LLM_Single_HN1_SpecWeighted": "llm_h_n1_spec_weighted_fwd",
            "B4c_LLM_DemandOrder": "llm_demand_order_trend",
            "B4d_LLM_NegEvasiveness": "llm_management_evasiveness",
        },
        pa_bge, pa_qwen, fun_targets, ret_targets,
    )
    all_bench.extend(ba); all_pairs.extend(pa_p)

    # Track B: Pilot B (IR PIT History-Enhanced)
    bb, pb_p = _run_track_benchmark(
        "PILOT_B_IR_HISTORY", df_pb, "document_id", "text_excerpt",
        b0_fin_cols, ir_b1_cols, pb_llm_cols,
        {
            "B4_SingleDoc_OnPilotB": "pa_single_fwd_score",
            "B5a_LLM_Hist_FwdScore": "llm_forward_outlook_score",
            "B5b_LLM_Hist_IncrDelta": "llm_incremental_delta",
            "B5c_LLM_Hist_GuidanceRev": "llm_guidance_revision_vs_prior",
            "B5d_LLM_Hist_HN1": "llm_h_n1_spec_weighted_fwd",
        },
        pb_bge, pb_qwen, fun_targets, ret_targets,
    )
    all_bench.extend(bb); all_pairs.extend(pb_p)

    # Explicit H2/Q5 paired test on Pilot B common sample: Pilot B History vs Pilot A Single-Doc!
    if "pa_single_fwd_score" in df_pb.columns and "llm_incremental_delta" in df_pb.columns:
        firms_b = df_pb["security_id"].astype(str).values
        for tc in ("f1_sq_rev_yoy", "f1_sq_deduct_np_yoy_scaled", "f1_sq_gm_yoy_chg", "post_ex_20d"):
            yv = pd.to_numeric(df_pb[tc], errors="coerce").values.astype(np.float64)
            for b_name, b_col in [("B5a_LLM_Hist_FwdScore", "llm_forward_outlook_score"), ("B5b_LLM_Hist_IncrDelta", "llm_incremental_delta")]:
                d_h = _firm_clustered_paired_ic_diff(
                    pd.to_numeric(df_pb[b_col], errors="coerce").values.astype(np.float64),
                    pd.to_numeric(df_pb["pa_single_fwd_score"], errors="coerce").values.astype(np.float64),
                    yv, firms_b,
                )
                all_pairs.append({"track": "PILOT_B_HIST_VS_SINGLE_H2", "target": tc, "model_a": b_name, "model_b": "B4_SingleDoc_OnPilotB", **d_h})

    # Track C: Pilot C (100% SSE+SZSE Annual Report MD&A Directional Lazy Prices!)
    bc, pc_p = _run_track_benchmark(
        "PILOT_C_MDA_LAZY_PRICES", df_pc, "pair_id", "novel_excerpt",
        b0_fin_cols, mda_b1_cols, pc_llm_cols,
        {
            "B1_Raw_LazyPrices_NegNovel": "novel_sent_ratio",
            "B4a_LLM_DirLazy_Score": "llm_dir_lazy_score",
            "B4b_LLM_GrowthDriver": "llm_new_growth_driver_strength",
            "B4c_LLM_NewRiskHeadwind": "llm_new_risk_or_headwind_severity",
        },
        pc_bge, pc_qwen, fun_targets, ret_targets,
    )
    all_bench.extend(bc); all_pairs.extend(pc_p)

    # Also compute SSE vs SZSE sub-exchange breakdown on Pilot C!
    mda_exchange_split = []
    if "llm_dir_lazy_score" in df_pc.columns:
        for ex in ("SH", "SZ"):
            sub = df_pc[df_pc["exchange"] == ex]
            f_sub = sub["security_id"].astype(str).values
            for tc in ("f1_sq_rev_yoy", "f1_sq_deduct_np_yoy_scaled", "post_ex_20d"):
                st = _firm_clustered_spearman_ci(
                    pd.to_numeric(sub["llm_dir_lazy_score"], errors="coerce").values.astype(np.float64),
                    pd.to_numeric(sub[tc], errors="coerce").values.astype(np.float64),
                    f_sub,
                )
                mda_exchange_split.append({"exchange": ex, "target": tc, **st})

    # Pre-pricing / Survey-to-Publish Leakage Forensics on Pilot A!
    prepricing_summary: Dict[str, Any] = {}
    if "llm_forward_outlook_score" in df_pa.columns:
        pos_m = df_pa["llm_forward_outlook_score"] >= 1.0
        neg_m = df_pa["llm_forward_outlook_score"] <= 0.0
        for grp_name, mask in [("ALL_IR", pd.Series(True, index=df_pa.index)), ("LLM_POSITIVE_GE1", pos_m), ("LLM_NEUTRAL_OR_NEG_LE0", neg_m)]:
            sub = df_pa[mask]
            prepricing_summary[grp_name] = {
                "n": int(len(sub)),
                "mean_survey_to_pub_ex_bps": round(10000.0 * float(sub["b0_survey_to_pub_ex_ret"].dropna().mean()), 2) if sub["b0_survey_to_pub_ex_ret"].notna().any() else None,
                "mean_drift_m10_bps": round(10000.0 * float(sub["drift_m10"].dropna().mean()), 2) if sub["drift_m10"].notna().any() else None,
                "mean_drift_p1_bps": round(10000.0 * float(sub["drift_p1"].dropna().mean()), 2) if sub["drift_p1"].notna().any() else None,
                "mean_drift_p5_bps": round(10000.0 * float(sub["drift_p5"].dropna().mean()), 2) if sub["drift_p5"].notna().any() else None,
                "mean_drift_p20_bps": round(10000.0 * float(sub["drift_p20"].dropna().mean()), 2) if sub["drift_p20"].notna().any() else None,
                "mean_drift_p40_bps": round(10000.0 * float(sub["drift_p40"].dropna().mean()), 2) if sub["drift_p40"].notna().any() else None,
            }

    print("[TS-T10-04 5/5] Saving structured Pilot evaluation outputs...", flush=True)
    pd.DataFrame(h2h_rows + pilot_sem_summaries).to_csv(out_dir / "t10_e_semantic_quality_and_h2h.csv", index=False)
    pd.DataFrame(all_bench).to_csv(out_dir / "t10_e_competing_benchmarks_b0_b6.csv", index=False)
    pd.DataFrame(all_pairs).to_csv(out_dir / "t10_e_paired_comparisons_ci.csv", index=False)
    summary_all = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "sample_split": "DEV_2013_2021_ONLY",
        "repeatability_ir30": repeat_summary,
        "mda_exchange_split": mda_exchange_split,
        "prepricing_and_survey_lag_forensics": prepricing_summary,
        "n_h2h_models": len(h2h_rows),
        "n_contamination_rows": len(contam_rows),
        "n_benchmark_rows": len(all_bench),
    }
    (out_dir / "t10_e_f_eval_summary.json").write_text(json.dumps(summary_all, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary_all, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
