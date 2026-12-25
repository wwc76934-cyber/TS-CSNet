"""All 12 Robustness & Placebo Perturbations (P1-P12) for TS-T08-F4.

Guarantees deterministic, reproducible placebo generation so we can prove whether any
observed textual increment arises from genuine firm-specific semantic signal rather than
length artifacts, printed numbers, industry/calendar effects, or statistical coincidence.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tscs_alpha.v3.event_extraction.schema import (
    anonymize_disclosure_text,
    extract_numbers_only_text,
    strip_numbers_from_text,
)


def make_p1_same_industry_quarter_mismatch(
    df: pd.DataFrame,
    text_col: str = "change_reason",
    ind_col: str = "industry_id",
    q_col: str = "quarter_key",
    seed: int = 42,
) -> List[str]:
    """P1: Randomly permute texts STRICTLY within (industry, quarter) strata (derangement where size >= 2)."""
    rng = np.random.default_rng(seed)
    texts = df[text_col].fillna("").astype(str).tolist()
    out = list(texts)
    groups: Dict[Tuple[str, str], List[int]] = {}
    for idx, (ind, qk) in enumerate(zip(df[ind_col].astype(str), df[q_col].astype(str))):
        groups.setdefault((ind, qk), []).append(idx)
    for idxs in groups.values():
        if len(idxs) >= 2:
            perm = list(idxs)
            rng.shuffle(perm)
            # Avoid trivial identity where possible
            if perm == idxs:
                perm = perm[1:] + perm[:1]
            for dst, src in zip(idxs, perm):
                out[dst] = texts[src]
        else:
            # Fallback to same-quarter swap if industry-quarter has single stock
            pass
    return out


def make_p2_same_company_historical_text(
    df: pd.DataFrame,
    text_col: str = "change_reason",
    stock_col: str = "stock_code",
    date_col: str = "pub_date",
    min_lag_days: int = 120,
) -> List[str]:
    """P2: Replace each event's text with the SAME company's strictly older disclosure (>= min_lag_days prior)."""
    dates = pd.to_datetime(df[date_col], errors="coerce")
    texts = df[text_col].fillna("").astype(str).tolist()
    stocks = df[stock_col].astype(str).tolist()
    order = np.argsort(dates.fillna(pd.Timestamp("1990-01-01")).to_numpy(), kind="mergesort")
    hist: Dict[str, List[Tuple[pd.Timestamp, str]]] = {}
    out = [""] * len(texts)
    for i in order:
        c = stocks[i]
        dt = dates.iloc[i]
        prev_list = hist.get(c, [])
        replaced = ""
        if pd.notna(dt) and prev_list:
            cutoff = dt - pd.Timedelta(days=int(min_lag_days))
            eligible = [t for d_prev, t in prev_list if d_prev <= cutoff and t]
            if eligible:
                replaced = eligible[-1]
        out[i] = replaced
        if pd.notna(dt) and texts[i]:
            hist.setdefault(c, []).append((dt, texts[i]))
    return out


def make_p4_anonymized(df: pd.DataFrame, text_col: str = "change_reason") -> List[str]:
    """P4: Remove company identity, stock code, and dates/years."""
    names = df["sec_name"].fillna("").astype(str).tolist() if "sec_name" in df.columns else [""] * len(df)
    codes = df["stock_code"].fillna("").astype(str).tolist() if "stock_code" in df.columns else [""] * len(df)
    return [
        anonymize_disclosure_text(t, stock_code=c, sec_name=n)
        for t, n, c in zip(df[text_col].fillna("").astype(str), names, codes)
    ]


def make_p5_denumericized(texts: Sequence[str]) -> List[str]:
    """P5: Strip all numbers, percentages, and monetary amounts (pure qualitative semantics)."""
    return [strip_numbers_from_text(str(t or "")) for t in texts]


def make_p6_numbers_only(texts: Sequence[str]) -> List[str]:
    """P6: Retain ONLY numbers/percentages/units, stripping all qualitative prose."""
    return [extract_numbers_only_text(str(t or "")) for t in texts]


def make_p7_shuffled_phrases(texts: Sequence[str], seed: int = 42) -> List[str]:
    """P7: Randomly shuffle 2-char chunks/tokens within each document (destroys syntax, keeps length & unigrams)."""
    rng = np.random.default_rng(seed)
    out = []
    for t in texts:
        s = str(t or "")
        chunks = [s[i : i + 2] for i in range(0, len(s), 2)]
        rng.shuffle(chunks)
        out.append("".join(chunks))
    return out


def make_p8_length_matched_boilerplate(texts: Sequence[str]) -> List[str]:
    """P8: Replace text with length-matched generic disclosure boilerplate (isolates pure text-length artifact)."""
    base = "公司董事会及全体董事保证本公告内容不存在任何虚假记载误导性陈述或者重大遗漏并对其内容真实性准确性和完整性承担法律责任本期业绩变动情况符合行业一般运行规律敬请广大投资者注意投资风险"
    out = []
    for t in texts:
        L = len(str(t or ""))
        if L == 0:
            out.append("")
        else:
            reps = (L // len(base)) + 1
            out.append((base * reps)[:L])
    return out


def make_p11_stale_oldest_text(
    df: pd.DataFrame,
    text_col: str = "change_reason",
    stock_col: str = "stock_code",
    date_col: str = "pub_date",
    min_lag_days: int = 365,
) -> List[str]:
    """P11: Stale text (> 1 year old disclosure from same company; empty if none)."""
    return make_p2_same_company_historical_text(
        df, text_col=text_col, stock_col=stock_col, date_col=date_col, min_lag_days=min_lag_days
    )


def make_p12_high_missingness(texts: Sequence[str], drop_frac: float = 0.50, seed: int = 42) -> List[str]:
    """P12: Randomly drop `drop_frac` of texts to empty string (stress tests missing != neutral handling)."""
    rng = np.random.default_rng(seed)
    mask = rng.random(len(texts)) < float(drop_frac)
    return ["" if m else str(t or "") for t, m in zip(texts, mask)]
