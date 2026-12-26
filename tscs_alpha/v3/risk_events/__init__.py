"""Risk event calendar maturity, strict PIT boundaries, and reversible PDF text cleaning (TS-T09-A & C)."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def compute_exact_label_maturity(
    cal_dates: Sequence[str],
    t0_idx: int,
    t_first_sell_idx: int,
    horizon: int = 20,
    sample_end_date: str = "2021-12-31",
) -> Dict[str, Any]:
    """Compute exact trading-calendar label availability dates for raw and avoidable returns (TS-T09-A1).

    Rules:
      * Raw return horizon `h` starts at `open[t0]` and ends at `open[t0 + h]`, so the return
        is strictly realized and available ONLY on trading day `cal[t0 + h]`.
      * Avoidable return horizon `h` starts at `open[t_first_sell]` (the first trading day >= t0
        where `can_sell_open` is True!) and ends at `open[t_first_sell + h]`, so it is available
        ONLY on trading day `cal[t_first_sell + h]`.
      * If the endpoint exceeds `len(cal_dates) - 1` or exceeds `sample_end_date`, `label_available_at`
        is returned as empty string `""` (label truncated / ineligible for DEV!).
    """
    n_cal = len(cal_dates)
    t_raw_end = int(t0_idx) + int(horizon)
    t_av_end = int(t_first_sell_idx) + int(horizon)

    raw_avail = ""
    if 0 <= t_raw_end < n_cal and str(cal_dates[t_raw_end]) <= str(sample_end_date):
        raw_avail = str(cal_dates[t_raw_end])

    av_avail = ""
    if 0 <= t_av_end < n_cal and str(cal_dates[t_av_end]) <= str(sample_end_date):
        av_avail = str(cal_dates[t_av_end])

    return {
        "raw_end_idx": t_raw_end if raw_avail else -1,
        "label_available_at_raw": raw_avail,
        "avoid_end_idx": t_av_end if av_avail else -1,
        "label_available_at_avoid": av_avail,
    }


def strict_mature_train_mask(
    label_available_at: Sequence[str],
    training_cutoff: str,
    y_values: np.ndarray,
) -> np.ndarray:
    """Strictly enforce `label_available_at <= training_cutoff` and finite target (ZERO calendar leakage!)."""
    avail = np.asarray([str(x) if x is not None else "" for x in label_available_at], dtype=object)
    y = np.asarray(y_values, dtype=np.float64)
    cutoff = str(training_cutoff)
    mask = np.zeros(len(y), dtype=bool)
    for i in range(len(y)):
        av = avail[i]
        if av and av != "None" and av != "nan" and av <= cutoff and np.isfinite(y[i]):
            mask[i] = True
    return mask


# Common Cninfo PDF header / footer boilerplate patterns (stripped cleanly while keeping raw offset map!)
_HEADER_FOOTER_LINE_RE = re.compile(
    r"^\s*(?:"
    r"证券代码[:：]\s*\d{6}.*|"
    r"股票代码[:：]\s*\d{6}.*|"
    r"证券简称[:：]\s*\S+.*|"
    r"公告编号[:：]\s*[\w\-\[\]【】（）()]+.*|"
    r"-\s*\d+\s*-|"
    r"第\s*\d+\s*页(?:\s*共\s*\d+\s*页)?|"
    r"\d+\s*/\s*\d+"
    r")\s*$"
)
_CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def clean_announcement_text_with_offsets(raw_text: str) -> Dict[str, Any]:
    """Clean PDF text (remove page headers/footers & join mid-sentence wraps) with reversible offset map.

    For every character position `i` in `clean_text`, `clean_to_raw[i]` gives the exact character index
    in `raw_text`! Therefore any substring `clean_text[a:b]` maps deterministically back to
    `raw_text[clean_to_raw[a] : clean_to_raw[b - 1] + 1]`!
    """
    if not raw_text:
        return {
            "clean_text": "",
            "clean_to_raw": [],
            "raw_len": 0,
            "clean_len": 0,
            "removed_header_lines": 0,
            "joined_linebreaks": 0,
            "raw_text_hash": hashlib.sha256(b"").hexdigest(),
            "clean_text_hash": hashlib.sha256(b"").hexdigest(),
        }

    # Step 1: Identify lines with exact raw [start, end) spans
    lines_spans: List[Tuple[int, int, str]] = []
    pos = 0
    n_raw = len(raw_text)
    for m in re.finditer(r"[^\r\n]*\r?\n|[^\r\n]+$", raw_text):
        s, e = m.span()
        lines_spans.append((s, e, raw_text[s:e]))
        pos = e

    # Detect repeating exact page headers/footers (short lines appearing >= 3 times across pages)
    stripped_counts: Dict[str, int] = {}
    for _, _, ln in lines_spans:
        st = ln.strip()
        if 2 <= len(st) <= 60:
            stripped_counts[st] = stripped_counts.get(st, 0) + 1
    repeated_hf = {st for st, cnt in stripped_counts.items() if cnt >= 3}

    clean_chars: List[str] = []
    clean_to_raw: List[int] = []
    removed_hf = 0
    joined_lb = 0

    kept_lines: List[Tuple[int, int, str]] = []
    for idx_l, (s, e, ln) in enumerate(lines_spans):
        st = ln.strip()
        if not st:
            # Collapse multiple blank lines to a single paragraph newline later
            kept_lines.append((s, e, ""))
            continue
        # Only strip header/footer patterns if NOT the very first title/metadata lines (keep first 2 lines for code/ann_id context)
        if idx_l >= 2 and (st in repeated_hf or _HEADER_FOOTER_LINE_RE.match(st)):
            removed_hf += 1
            continue
        kept_lines.append((s, e, ln))

    prev_ended_paragraph = True
    for idx_k, (s, e, ln) in enumerate(kept_lines):
        if ln == "":
            if clean_chars and clean_chars[-1] != "\n":
                clean_chars.append("\n")
                clean_to_raw.append(s)
            prev_ended_paragraph = True
            continue

        # Trim leading/trailing horizontal spaces & trailing CR/LF while preserving exact raw indices
        inner_s = s
        inner_e = e
        while inner_e > inner_s and raw_text[inner_e - 1] in "\r\n \t\u3000":
            inner_e -= 1
        while inner_s < inner_e and raw_text[inner_s] in " \t\u3000":
            inner_s += 1
        if inner_s >= inner_e:
            continue

        # Decide whether to join seamlessly to previous line (mid-sentence PDF wrap!) or keep newline
        if clean_chars and clean_chars[-1] != "\n":
            prev_ch = clean_chars[-1]
            cur_first = raw_text[inner_s]
            # Sentence-ending punctuation or section bullet starts a new line; mid-sentence Chinese wrap joins!
            is_para_end = prev_ch in "。！？；：.!?;:"
            is_new_bullet = bool(re.match(r"^(?:[一二三四五六七八九十]+[、.]|\d+[、.）)]|[（(][一二三四五六七八九十\d]+[）)]|特别提示|风险提示)", raw_text[inner_s:min(inner_e, inner_s + 8)]))
            if (not prev_ended_paragraph) and (not is_para_end) and (not is_new_bullet):
                joined_lb += 1
                # Insert single space only if ASCII-to-ASCII join
                if (not _CHINESE_CHAR_RE.match(prev_ch)) and (not _CHINESE_CHAR_RE.match(cur_first)):
                    clean_chars.append(" ")
                    clean_to_raw.append(inner_s)
            else:
                clean_chars.append("\n")
                clean_to_raw.append(inner_s)

        # Collapse runs of internal whitespace/tabs to single space
        prev_ws = False
        for r_i in range(inner_s, inner_e):
            ch = raw_text[r_i]
            if ch in " \t\u3000\xa0":
                if not prev_ws:
                    clean_chars.append(" ")
                    clean_to_raw.append(r_i)
                    prev_ws = True
            else:
                clean_chars.append(ch)
                clean_to_raw.append(r_i)
                prev_ws = False
        prev_ended_paragraph = False

    clean_text = "".join(clean_chars)
    return {
        "clean_text": clean_text,
        "clean_to_raw": clean_to_raw,
        "raw_len": n_raw,
        "clean_len": len(clean_text),
        "removed_header_lines": removed_hf,
        "joined_linebreaks": joined_lb,
        "raw_text_hash": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
        "clean_text_hash": hashlib.sha256(clean_text.encode("utf-8")).hexdigest(),
    }


def map_clean_span_to_raw(
    clean_start: int,
    clean_end: int,
    clean_to_raw: Sequence[int],
) -> Tuple[int, int]:
    """Map character span `[clean_start, clean_end)` in cleaned text back to exact `[raw_start, raw_end)`."""
    if clean_start < 0 or clean_end <= clean_start or clean_end > len(clean_to_raw):
        return (-1, -1)
    r_start = int(clean_to_raw[clean_start])
    r_end = int(clean_to_raw[clean_end - 1]) + 1
    return (r_start, r_end)


def verify_quote_with_reversible_offsets(
    quote: str,
    clean_text: str,
    raw_text: str,
    clean_to_raw: Sequence[int],
) -> Dict[str, Any]:
    """Verify an LLM evidence quote against clean_text AND trace back to exact raw PDF offsets."""
    q = str(quote or "").strip()
    if not q or len(q) < 4:
        return {"matched": False, "match_type": "EMPTY_OR_SHORT", "clean_span": [-1, -1], "raw_span": [-1, -1]}

    # 1. Exact substring in clean_text
    idx = clean_text.find(q)
    if idx >= 0:
        rs, re_ = map_clean_span_to_raw(idx, idx + len(q), clean_to_raw)
        return {
            "matched": True,
            "match_type": "EXACT_CLEAN",
            "clean_span": [idx, idx + len(q)],
            "raw_span": [rs, re_],
            "raw_excerpt": raw_text[rs:re_] if rs >= 0 else "",
        }

    # 2. Normalized whitespace/punctuation match in clean_text (reversibly tracked via index map!)
    norm_chars: List[str] = []
    norm_to_clean: List[int] = []
    for ci, ch in enumerate(clean_text):
        if ch not in " \t\r\n\u3000\xa0":
            norm_chars.append(ch)
            norm_to_clean.append(ci)
    norm_text = "".join(norm_chars)
    q_norm = re.sub(r"\s+", "", q)
    nidx = norm_text.find(q_norm)
    if nidx >= 0 and len(q_norm) >= 4:
        cs = norm_to_clean[nidx]
        ce = norm_to_clean[nidx + len(q_norm) - 1] + 1
        rs, re_ = map_clean_span_to_raw(cs, ce, clean_to_raw)
        return {
            "matched": True,
            "match_type": "NORMALIZED_WHITESPACE",
            "clean_span": [cs, ce],
            "raw_span": [rs, re_],
            "raw_excerpt": raw_text[rs:re_] if rs >= 0 else "",
        }

    # 3. Exact fallback directly in raw_text
    ridx = raw_text.find(q)
    if ridx >= 0:
        return {
            "matched": True,
            "match_type": "EXACT_RAW",
            "clean_span": [-1, -1],
            "raw_span": [ridx, ridx + len(q)],
            "raw_excerpt": raw_text[ridx:ridx + len(q)],
        }

    return {"matched": False, "match_type": "NOT_FOUND", "clean_span": [-1, -1], "raw_span": [-1, -1]}
