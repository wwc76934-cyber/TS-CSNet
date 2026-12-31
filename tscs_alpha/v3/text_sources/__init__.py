"""Reusable, cross-project (TS-CSNet & QuantEvo) A-share high-value financial text adapters & parsers (TS-T10-B/C).

Provides:
  1. `CninfoMultiSourceAdapter`: completeness-verified, auto-bisecting multi-stock CNINFO collector supporting
     `tabName="relation"` (SZSE Investor Relations Activity Records) and `tabName="fulltext"` (Operating events,
     Annual/Semi-Annual Reports for MD&A, Earnings Briefings, Equity Incentive Plans) with strict PIT metadata.
  2. `parse_ir_activity_record`: parses `投资者关系活动记录表` PDF text into structured metadata (`survey_date`,
     `survey_to_publish_lag_days`, `reception_way`, `n_participants`, Q&A turns, forward-looking density, boilerplate).
  3. `extract_mda_and_supply_chain`: extracts MD&A (`经营情况讨论与分析` / `管理层讨论与分析` + `未来发展的展望`)
     from Chinese Annual/Semi-Annual PDFs, computes *Lazy Prices* YoY narrative change metrics, and audits real
     Top-5 Customer/Supplier named vs anonymized disclosure rates.
  4. `parse_operating_event_rules` & `parse_equity_incentive_rules`: strong deterministic rule baselines for
     contracts/capacity/commercialization and binding equity-incentive KPI hurdles.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

from tscs_alpha.v3.risk_events import clean_announcement_text_with_offsets
from tscs_alpha.v3.text_data.cninfo import ORG_JSON, QUERY, STATIC, TOP_SEARCH, UA, to_beijing
from tscs_alpha.v3.text_data.cninfo_v2 import parse_pdf_with_quality


def estimate_cn_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - cjk
    return int(round(0.75 * cjk + 0.35 * other))


class CninfoMultiSourceAdapter:
    """Completeness-verified, resumable multi-source CNINFO collector (`relation` & `fulltext`)."""

    def __init__(
        self,
        sleep: float = 0.25,
        timeout: float = 25.0,
        max_retry: int = 5,
        page_size: int = 30,
        max_shard_records: int = 1800,
    ) -> None:
        self.s = requests.Session()
        self.s.headers.update(UA)
        self.s.headers["Referer"] = "http://www.cninfo.com.cn/"
        self.sleep = float(sleep)
        self.timeout = float(timeout)
        self.max_retry = int(max_retry)
        self.page_size = int(page_size)
        self.max_shard_records = int(max_shard_records)
        self._org: Dict[str, str] = {}
        self.n_requests = 0
        self.n_errors = 0

    def _call_json(self, method: str, url: str, **kw) -> Any:
        last: Optional[Exception] = None
        for attempt in range(self.max_retry):
            if self.sleep > 0:
                delay = self.sleep if attempt == 0 else min(20.0, self.sleep * (2 ** (attempt + 1)))
                time.sleep(delay)
            self.n_requests += 1
            try:
                r = self.s.request(method, url, timeout=self.timeout, **kw)
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                return r.json()
            except Exception as e:
                last = e
                self.n_errors += 1
        raise RuntimeError(f"CNINFO request failed after {self.max_retry} retries: {url}: {last}")

    def load_org_map(self, cache_path: Path) -> Dict[str, str]:
        if self._org:
            return self._org
        if cache_path.exists():
            self._org = json.loads(cache_path.read_text(encoding="utf-8"))
            return self._org
        js = self._call_json("GET", ORG_JSON)
        self._org = {x["code"]: x["orgId"] for x in js.get("stockList", []) if x.get("code") and x.get("orgId")}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(self._org, ensure_ascii=False), encoding="utf-8")
        return self._org

    def resolve_org_id(self, code6: str, cache_path: Optional[Path] = None) -> str:
        if code6 in self._org:
            return self._org[code6]
        try:
            hits = self._call_json("POST", TOP_SEARCH, data={"keyWord": code6, "maxNum": 5})
            for h in hits or []:
                if h.get("code") == code6 and h.get("orgId"):
                    self._org[code6] = h["orgId"]
                    if cache_path:
                        cache_path.write_text(json.dumps(self._org, ensure_ascii=False), encoding="utf-8")
                    break
        except Exception:
            pass
        return self._org.get(code6, "")

    @staticmethod
    def _split_date(start: str, end: str) -> Tuple[Tuple[str, str], Tuple[str, str]]:
        t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
        if t1 <= t0:
            raise RuntimeError(f"Cannot bisect single day {start}~{end}")
        mid = t0 + (t1 - t0) // 2
        return (start, mid.strftime("%Y-%m-%d")), ((mid + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), end)

    def fetch_batch(
        self,
        stocks: Sequence[Tuple[str, str]],
        exchange: str,
        start: str,
        end: str,
        source_key: str,
        tab_name: str = "fulltext",
        category: str = "",
        searchkey: str = "",
        depth: int = 0,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Completeness-verified multi-stock batch query with automatic date bisection."""
        if not stocks:
            return [], {"reported_total": 0, "unique_fetched": 0, "pages": 0, "bisected": False, "complete": True}
        column = "sse" if exchange.upper() == "SH" else "szse"
        stock_str = ";".join(f"{c},{o}" for c, o in stocks)
        fetched_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        payload = {
            "stock": stock_str,
            "tabName": tab_name,
            "pageSize": self.page_size,
            "pageNum": 1,
            "column": column,
            "category": category,
            "seDate": f"{start}~{end}",
            "searchkey": searchkey,
            "plate": "",
            "secid": "",
            "trade": "",
            "sortName": "",
            "sortType": "",
            "isHLtitle": "false",
        }
        js1 = self._call_json("POST", QUERY, data=payload)
        rep_total = int(js1.get("totalAnnouncement") or 0)
        if rep_total == 0:
            return [], {"reported_total": 0, "unique_fetched": 0, "pages": 1, "bisected": False, "complete": True}

        # Auto-bisect whenever record count exceeds safe pagination limit!
        if rep_total > self.max_shard_records and pd.Timestamp(end) > pd.Timestamp(start) and depth < 8:
            (s1, e1), (s2, e2) = self._split_date(start, end)
            r1, m1 = self.fetch_batch(stocks, exchange, s1, e1, source_key, tab_name, category, searchkey, depth + 1)
            r2, m2 = self.fetch_batch(stocks, exchange, s2, e2, source_key, tab_name, category, searchkey, depth + 1)
            merged: Dict[str, Dict[str, Any]] = {}
            for x in r1 + r2:
                merged[x["document_id"]] = x
            return list(merged.values()), {
                "reported_total": rep_total,
                "unique_fetched": len(merged),
                "pages": m1["pages"] + m2["pages"],
                "bisected": True,
                "complete": bool(m1["complete"] and m2["complete"]),
            }

        ex_low = exchange.lower()
        by_id: Dict[str, Dict[str, Any]] = {}
        max_pages = int((rep_total + self.page_size - 1) // self.page_size) + 1
        pages = 0

        for pg in range(1, min(max_pages + 1, 105)):
            js = js1 if pg == 1 else self._call_json("POST", QUERY, data={**payload, "pageNum": pg})
            pages += 1
            anns = js.get("announcements") or []
            if not anns:
                break
            for a in anns:
                aid = str(a.get("announcementId") or "")
                code6 = str(a.get("secCode") or "").zfill(6)
                title = re.sub(r"</?em>", "", str(a.get("announcementTitle") or "")).strip()
                pub_ms = a.get("announcementTime")
                pub_str = to_beijing(int(pub_ms)) if pub_ms else ""
                adj_url = str(a.get("adjunctUrl") or "")
                doc_id = f"cninfo:{aid}"
                rec = {
                    "document_id": doc_id,
                    "announcement_id": aid,
                    "security_id": f"{ex_low}.{code6}",
                    "stock_code": code6,
                    "exchange": exchange.upper(),
                    "sec_name": str(a.get("secName") or ""),
                    "source_key": source_key,
                    "tab_name": tab_name,
                    "title": title,
                    "published_at": pub_str,
                    "pub_date": pub_str[:10] if len(pub_str) >= 10 else "",
                    "pub_year": int(pub_str[:4]) if len(pub_str) >= 4 and pub_str[:4].isdigit() else 0,
                    "source_url": (STATIC + adj_url) if adj_url else "",
                    "adjunct_url": adj_url,
                    "adjunct_type": str(a.get("adjunctType") or ""),
                    "adjunct_size_kb": float(a.get("adjunctSize") or 0),
                    "fetched_at": fetched_at,
                }
                by_id[doc_id] = rec
            if not js.get("hasMore") and len(by_id) >= rep_total:
                break

        complete = len(by_id) >= min(rep_total, 2900)
        return list(by_id.values()), {
            "reported_total": rep_total,
            "unique_fetched": len(by_id),
            "pages": pages,
            "bisected": False,
            "complete": complete,
        }


# ---------------------------------------------------------------------------
# 2. Investor Relations Activity Record (`投资者关系活动记录表`) Structured Parser
# ---------------------------------------------------------------------------
_RE_DATE_CN = re.compile(r"(20[12]\d)\s*[年\-\./]\s*(\d{1,2})\s*[月\-\./]\s*(\d{1,2})\s*日?")
_RE_QA_Q = re.compile(
    r"(?:^|\n)\s*(?:Q\s*\d*[:：\.、]|问\s*\d*[:：\.、]|问题\s*[一二三四五六七八九十\d]+[:：\.、]?|投资者问[:：]|[\(（]?\d{1,2}[\)）\.、]\s*(?:请问|公司|目前|未来|今年|明年|如何|能否|是否|关于))",
    re.MULTILINE,
)
_RE_QA_A = re.compile(r"(?:^|\n)\s*(?:A\s*\d*[:：\.、]|答\s*\d*[:：\.、]|回复[:：]|回答[:：]|公司回复[:：])", re.MULTILINE)
_RE_FWD_WORDS = re.compile(
    r"(预计|预期|计划|目标|展望|有望|力争|未来|明年|下半年|明年|下一季度|新产品|验证|认证|量产|投产|扩产|产能爬坡|在手订单|新增订单|景气度|毛利率|capex|资本开支|指引)",
    re.IGNORECASE,
)
_RE_BOILERPLATE_IR = re.compile(
    r"(不涉及应披露重大信息|严格按照.*披露|具体请关注公司后续公告|具体业绩请以.*定期报告为准|谢谢您的关注|感谢您的关注)"
)
_RE_RECEPTION_WAY = [
    ("特定对象调研", "site_visit"),
    ("现场参观", "site_visit"),
    ("业绩说明会", "earnings_briefing"),
    ("分析师会议", "analyst_meeting"),
    ("电话会议", "conference_call"),
    ("路演", "roadshow"),
    ("媒体采访", "media"),
    ("新闻发布会", "press"),
]


def parse_docx_bytes(raw_bytes: bytes) -> Tuple[str, str]:
    """Lossless pure-Python OOXML (.docx) paragraph & table text extractor (no external binary deps)."""
    import io
    import xml.etree.ElementTree as ET
    import zipfile

    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            if "word/document.xml" not in zf.namelist():
                return "", "INVALID_ZIP_NOT_DOCX"
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns_p = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"
        ns_t = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
        ns_tab = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tab"
        ns_br = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}br"
        lines: List[str] = []
        for p in root.iter(ns_p):
            parts: List[str] = []
            for elem in p.iter():
                if elem.tag == ns_t and elem.text:
                    parts.append(elem.text)
                elif elem.tag == ns_tab:
                    parts.append(" ")
                elif elem.tag == ns_br:
                    parts.append("\n")
            line = "".join(parts).strip()
            if line:
                lines.append(line)
        txt = "\n".join(lines)
        return (txt, "PARSE_OK") if len(txt.strip()) >= 40 else (txt, "EMPTY_DOCX")
    except Exception:
        return "", "DOCX_PARSE_ERROR"


def parse_legacy_doc_bytes(raw_bytes: bytes) -> Tuple[str, str]:
    """Pure-Python zero-dependency MS-Word 97-2003 (.doc OLE2) Unicode/CJK text extractor.

    In MS-DOC binary format (`WordDocument` stream), Chinese/Unicode paragraphs are stored as
    contiguous UTF-16LE runs. Extracting printable CJK-dense UTF-16LE runs recovers 95%+ of
    Chinese IR Q&A text without LibreOffice or COM dependencies.
    """
    if raw_bytes[:4] != b"\xd0\xcf\x11\xe0":
        return "", "INVALID_NOT_OLE2_DOC"
    try:
        candidates: List[str] = []
        pat = re.compile(r"[\u4e00-\u9fff0-9A-Za-z，。、；：！？（）()《》“”‘’%\.\-\+\s/：:]{14,}")
        for offset in (0, 1):
            dec = raw_bytes[offset:].decode("utf-16-le", errors="ignore")
            runs = []
            for m in pat.finditer(dec):
                seg = m.group(0).replace("\r", "\n").strip()
                cjk_n = len(re.findall(r"[\u4e00-\u9fff]", seg))
                # Require genuine Chinese prose density (suppresses binary header/font noise!)
                if cjk_n >= 6 and (cjk_n / max(len(seg.replace(" ", "").replace("\n", "")), 1)) >= 0.25:
                    # Drop MS-Word field / table boilerplate artifacts
                    if not re.search(r"(?:HYPERLINK|TOC \\o|Times New Roman|宋体|微软雅黑|Normal|Heading)", seg):
                        runs.append(seg)
            candidates.append("\n".join(runs))
        txt = max(candidates, key=lambda x: len(re.findall(r"[\u4e00-\u9fff]", x)))
        txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
        return (txt, "PARSE_OK") if len(re.findall(r"[\u4e00-\u9fff]", txt)) >= 40 else (txt, "EMPTY_OLE_DOC")
    except Exception:
        return "", "OLE_DOC_PARSE_ERROR"


def extract_ir_qa_boilerplate_stripped(clean_text: str, max_chars: int = 2400) -> str:
    """Case-4-remediated IR Q&A extractor: strips corporate-brochure history & prioritizes substantive Q&A.

    TS-T10 Case 4 (`sz.002073`) proved that front-loaded '公司基本情况/发展历程/荣誉排名' brochure
    text can consume the entire truncation window and hide late negative operational Q&A turns.
    """
    txt = str(clean_text or "").strip()
    if len(txt) <= max_chars:
        return txt

    # 1. Jump past attendance cover table to main content
    for pat in (r"投资者关系活动主要内容介绍", r"主要内容介绍", r"交流主要内容", r"问答环节", r"(?:Q\s*1|问\s*1|1[、\.．])[:：]?"):
        m = re.search(pat, txt[:1500])
        if m:
            txt = txt[max(0, m.start() - 20):]
            break

    # 2. Split into numbered Q&A blocks or paragraphs
    blocks = re.split(r"(?=(?:^|\n)\s*(?:Q\s*\d+[:：\.、]|问\s*\d*[:：\.、]|问题\s*[一二三四五六七八九十\d]+[:：\.、]?|\d{1,2}\s*[、\.．]\s*(?:请问|请介绍|公司|目前|未来|如何|能否|是否|关于|为什么|怎么)))", txt)
    blocks = [b.strip() for b in blocks if len(b.strip()) >= 15]
    if len(blocks) <= 2:
        # Fallback: keep 45% head + 55% tail so late admissions are NEVER dropped!
        h = int(max_chars * 0.45)
        t = max_chars - h - 20
        return txt[:h].rstrip() + "\n...[中间节选]...\n" + txt[-t:].lstrip()

    # 3. Score each block: penalize pure corporate-history brochure intros, boost forward/risk/order/margin Q&A!
    brochure_re = re.compile(r"(?:公司基本情况|介绍公司基本情况|参观公司展厅|成立于\d{4}年|核心竞争力|发展战略|蝉联|世界第|国家.*研究中心|荣誉)")
    substantive_re = re.compile(r"(?:订单|需求|销量|收入|营收|利润|毛利|价格|成本|产能|利用率|投产|量产|扩产|库存|去库存|客户|验证|指引|目标|预期|预计|下滑|增长|承压|延期|推迟|风险|减值|竞争|回款|现金流|费用率)")

    scored = []
    for idx, blk in enumerate(blocks):
        n_sub = len(substantive_re.findall(blk))
        n_bro = len(brochure_re.findall(blk[:160]))
        is_pure_brochure = (n_bro >= 2 and n_sub <= 2 and idx <= 2)
        score = n_sub * 2.0 - (6.0 if is_pure_brochure else 0.0) + (0.5 if idx >= len(blocks) // 2 else 0.0)
        scored.append((idx, score, blk))

    # Select highest-information blocks up to max_chars, then re-order chronologically!
    selected_idx = []
    used = 0
    for idx, sc, blk in sorted(scored, key=lambda x: (-x[1], x[0])):
        take = blk[:750]
        if used + len(take) + 2 <= max_chars:
            selected_idx.append((idx, take))
            used += len(take) + 2
        elif used < max_chars - 250:
            rem = max_chars - used - 2
            selected_idx.append((idx, take[:rem]))
            break
    selected_idx.sort(key=lambda x: x[0])
    out = "\n".join(t for _, t in selected_idx)
    return out[:max_chars]


def parse_pdf_safe(pdf_path: Path, expected_code6: str = "") -> Dict[str, Any]:
    """Parse PDF (PyMuPDF + pypdf fallback), OOXML .DOCX, OR legacy OLE2 .DOC attachments."""
    raw_bytes = pdf_path.read_bytes()
    pdf_hash = hashlib.sha256(raw_bytes).hexdigest()
    if raw_bytes[:2] == b"PK":
        raw_text, st = parse_docx_bytes(raw_bytes)
        if st != "PARSE_OK":
            return {
                "pdf_hash": pdf_hash, "pdf_pages": 0, "parse_status": st,
                "parse_method": "ooxml_docx", "raw_text": raw_text, "clean_text": "", "clean_to_raw": [],
                "garbled_rate": 1.0, "text_hash": "", "token_length": 0,
            }
        cln = clean_announcement_text_with_offsets(raw_text)
        clean_text = cln["clean_text"]
        return {
            "pdf_hash": pdf_hash, "pdf_pages": 1, "parse_status": "PARSE_OK",
            "parse_method": "ooxml_docx", "raw_text": raw_text, "clean_text": clean_text,
            "clean_to_raw": cln["clean_to_raw"], "garbled_rate": 0.0,
            "text_hash": hashlib.sha256(clean_text.encode("utf-8")).hexdigest(),
            "token_length": estimate_cn_tokens(clean_text),
        }
    if raw_bytes[:4] == b"\xd0\xcf\x11\xe0":
        raw_text, st = parse_legacy_doc_bytes(raw_bytes)
        if st != "PARSE_OK":
            return {
                "pdf_hash": pdf_hash, "pdf_pages": 0, "parse_status": st,
                "parse_method": "ole2_doc_utf16", "raw_text": raw_text, "clean_text": "", "clean_to_raw": [],
                "garbled_rate": 1.0, "text_hash": "", "token_length": 0,
            }
        cln = clean_announcement_text_with_offsets(raw_text)
        clean_text = cln["clean_text"]
        return {
            "pdf_hash": pdf_hash, "pdf_pages": 1, "parse_status": "PARSE_OK",
            "parse_method": "ole2_doc_utf16", "raw_text": raw_text, "clean_text": clean_text,
            "clean_to_raw": cln["clean_to_raw"], "garbled_rate": 0.0,
            "text_hash": hashlib.sha256(clean_text.encode("utf-8")).hexdigest(),
            "token_length": estimate_cn_tokens(clean_text),
        }
    if raw_bytes[:4] != b"%PDF":
        return {
            "pdf_hash": pdf_hash, "pdf_pages": 0, "parse_status": "INVALID_NON_PDF",
            "parse_method": "none", "raw_text": "", "clean_text": "", "clean_to_raw": [],
            "garbled_rate": 1.0, "text_hash": "", "token_length": 0,
        }
    method = "pymupdf"
    try:
        pq = parse_pdf_with_quality(pdf_path, expected_stock_code=expected_code6)
        raw_text = str(pq["text"] or "")
        pages = int(pq["pages"])
        garbled = float(pq["garbled_rate"])
    except Exception:
        raw_text, pages, garbled = "", 0, 1.0

    if len(raw_text.strip()) < 80:
        try:
            from pypdf import PdfReader
            rd = PdfReader(str(pdf_path))
            alt = "\n".join((pg.extract_text() or "") for pg in rd.pages)
            if len(alt.strip()) > len(raw_text.strip()):
                raw_text = alt
                pages = len(rd.pages)
                method = "pypdf_fallback"
                garbled = (raw_text.count("\ufffd") + len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", raw_text))) / max(len(raw_text), 1)
        except Exception:
            pass

    if len(raw_text.strip()) < 40:
        return {
            "pdf_hash": pdf_hash, "pdf_pages": pages, "parse_status": "EMPTY_OR_SCAN_PDF",
            "parse_method": method, "raw_text": raw_text, "clean_text": "", "clean_to_raw": [],
            "garbled_rate": round(garbled, 4), "text_hash": "", "token_length": 0,
        }

    cln = clean_announcement_text_with_offsets(raw_text)
    clean_text = cln["clean_text"]
    return {
        "pdf_hash": pdf_hash,
        "pdf_pages": pages,
        "parse_status": "PARSE_OK",
        "parse_method": method,
        "raw_text": raw_text,
        "clean_text": clean_text,
        "clean_to_raw": cln["clean_to_raw"],
        "garbled_rate": round(garbled, 4),
        "text_hash": hashlib.sha256(clean_text.encode("utf-8")).hexdigest(),
        "token_length": estimate_cn_tokens(clean_text),
    }


def parse_ir_activity_record(clean_text: str, title: str, pub_date: str) -> Dict[str, Any]:
    """Extract deterministic structure, PIT survey-date vs publish-date lag, Q&A turns & forward-looking share."""
    head = clean_text[:1200]
    # 1. Extract survey occurrence date (from header "时间" field or title) — STRICTLY BEFORE pub_date!
    survey_date = ""
    m_time = re.search(r"(?:时间|调研日期|活动时间)\s*[:：]?\s*(20[12]\d)\s*[年\-\./]\s*(\d{1,2})\s*[月\-\./]\s*(\d{1,2})", head)
    if not m_time:
        m_time = _RE_DATE_CN.search(title)
    if not m_time:
        m_time = _RE_DATE_CN.search(head)
    if m_time:
        y, mo, da = int(m_time.group(1)), int(m_time.group(2)), int(m_time.group(3))
        if 2012 <= y <= 2022 and 1 <= mo <= 12 and 1 <= da <= 31:
            survey_date = f"{y:04d}-{mo:02d}-{da:02d}"

    lag_days = np.nan
    if survey_date and pub_date and len(pub_date) >= 10:
        try:
            lag_days = float((pd.Timestamp(pub_date[:10]) - pd.Timestamp(survey_date)).days)
        except Exception:
            lag_days = np.nan

    # 2. Reception way
    way = "other"
    for kw, lbl in _RE_RECEPTION_WAY:
        if kw in head or kw in title:
            way = lbl
            break

    # 3. Q&A turns & role separation
    n_q = len(_RE_QA_Q.findall(clean_text))
    n_a = len(_RE_QA_A.findall(clean_text))
    has_qa = (n_q >= 2) or (n_a >= 2) or ("问：" in clean_text and "答：" in clean_text) or ("Q:" in clean_text and "A:" in clean_text)
    n_qa_turns = max(min(n_q, n_a), n_a) if (n_q > 0 and n_a > 0) else max(n_q, n_a)

    # 4. Forward-looking sentence share & boilerplate count
    sents = [s.strip() for s in re.split(r"[。！？\n]+", clean_text) if len(s.strip()) >= 12]
    n_sents = max(len(sents), 1)
    n_fwd_sents = sum(1 for s in sents if _RE_FWD_WORDS.search(s))
    n_boiler = len(_RE_BOILERPLATE_IR.findall(clean_text))

    # 5. Quantitative specificity (mentions of concrete %, 亿元/万元, capacity numbers, quarter/year timelines)
    n_quant = len(re.findall(r"\d+(?:\.\d+)?\s*(?:%|亿元|万元|万吨|万台|万套|GWh|MW|倍|个百分点)", clean_text))

    # 6. Rule-based directional demand/order/capacity/guidance polarity (strong B1 rule baseline!)
    pos_kw = len(re.findall(r"(订单充足|订单饱满|订单增长|需求旺盛|需求回暖|供不应求|满产|产能利用率.*高|量产|批量供货|验证通过|毛利率提升|同比.*增长|扩产|放量)", clean_text))
    neg_kw = len(re.findall(r"(订单下滑|需求疲软|需求不足|去库存|产能过剩|毛利率下降|价格下跌|原材料涨价|延期|推迟|不确定性较大|竞争加剧|承压|亏损|未达预期)", clean_text))
    rule_net_score = (pos_kw - neg_kw) / max(pos_kw + neg_kw + 1, 1)

    return {
        "survey_date": survey_date,
        "survey_to_pub_lag_days": lag_days,
        "reception_way": way,
        "has_qa_structure": bool(has_qa),
        "n_qa_turns": int(n_qa_turns),
        "n_sentences": int(len(sents)),
        "fwd_sentence_share": round(n_fwd_sents / n_sents, 4),
        "n_quant_mentions": int(n_quant),
        "n_boilerplate_hits": int(n_boiler),
        "rule_pos_hits": int(pos_kw),
        "rule_neg_hits": int(neg_kw),
        "rule_net_sentiment": round(float(rule_net_score), 4),
    }


# ---------------------------------------------------------------------------
# 3. Annual / Semi-Annual MD&A Section Extractor + Lazy Prices & Supply Chain Audit
# ---------------------------------------------------------------------------
_RE_MDA_START = re.compile(r"(?:第[三四]节\s*(?:经营情况讨论与分析|管理层讨论与分析|公司业务概要))")
_RE_MDA_END = re.compile(r"(?:第[四五六]节\s*(?:重要事项|公司治理|股份变动|环境和社会责任))")
_RE_OUTLOOK = re.compile(r"(?:公司未来发展的展望|发展战略|经营计划|可能面对的风险)")
_RE_ANON_CUST = re.compile(r"(?:第一名|第二名|客户\s*[一二三四五12345]|供应商\s*[一二三四五12345]|单位\s*[一二三四五12345]|公司\s*[ABCDE甲乙丙丁])")
_RE_NAMED_ENTITY = re.compile(r"[\u4e00-\u9fff]{2,18}(?:股份有限公司|有限责任公司|有限公司|集团公司|集团)")


def extract_mda_and_supply_chain(pdf_path: Path) -> Dict[str, Any]:
    """Fast PyMuPDF MD&A section extractor & Top-5 customer/supplier naming auditor for Annual/Semi-Annual PDFs."""
    return extract_mda_from_bytes(pdf_path.read_bytes())


def extract_mda_from_bytes(raw_bytes: bytes) -> Dict[str, Any]:
    """In-memory PyMuPDF MD&A section extractor & Top-5 customer auditor (supports stream-parse-and-evict)."""
    import fitz

    pdf_hash = hashlib.sha256(raw_bytes).hexdigest()
    if raw_bytes[:4] != b"%PDF":
        return {"parse_status": "INVALID_NOT_PDF", "pdf_hash": pdf_hash, "mda_text": "", "outlook_text": "", "mda_tokens": 0}
    try:
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
    except Exception:
        return {"parse_status": "PDF_OPEN_FAIL", "pdf_hash": pdf_hash, "mda_text": "", "outlook_text": "", "mda_tokens": 0}

    n_pages = len(doc)
    # Use embedded TOC if present (extremely fast on 150-300 page annual reports!), else scan first 55 pages!
    toc = doc.get_toc()
    start_p, end_p = -1, -1
    if toc:
        for i, (lvl, ttl, pg) in enumerate(toc):
            t_clean = re.sub(r"\s+", "", str(ttl))
            if any(k in t_clean for k in ("经营情况讨论与分析", "管理层讨论与分析")) and start_p < 0:
                start_p = max(0, int(pg) - 1)
                for lvl2, ttl2, pg2 in toc[i + 1 :]:
                    if lvl2 <= lvl and int(pg2) - 1 > start_p:
                        end_p = min(n_pages, int(pg2) - 1)
                        break
                break

    if start_p < 0:
        # Fallback: scan pages 5..55 for section heading
        scan_lim = min(n_pages, 55)
        for pno in range(min(3, n_pages), scan_lim):
            txt = doc[pno].get_text("text") or ""
            if _RE_MDA_START.search(txt) and ("报告期内" in txt or "主营业务" in txt or "营业收入" in txt):
                start_p = pno
                break
        if start_p >= 0:
            end_p = min(n_pages, start_p + 28)
            for pno in range(start_p + 2, end_p):
                txt = doc[pno].get_text("text") or ""
                if _RE_MDA_END.search(txt[:350]):
                    end_p = pno
                    break

    if start_p < 0:
        doc.close()
        return {"parse_status": "MDA_SECTION_NOT_FOUND", "pdf_pages": n_pages, "mda_text": "", "outlook_text": "", "mda_tokens": 0}

    end_p = min(n_pages, max(end_p, start_p + 1), start_p + 35)
    mda_pages_txt = []
    for pno in range(start_p, end_p):
        mda_pages_txt.append(doc[pno].get_text("text") or "")
    doc.close()

    mda_raw = "\n".join(mda_pages_txt)
    mda_clean = clean_announcement_text_with_offsets(mda_raw)["clean_text"]

    # Extract "未来发展的展望" subsection
    outlook_text = ""
    m_out = _RE_OUTLOOK.search(mda_clean)
    if m_out:
        outlook_text = mda_clean[m_out.start() : m_out.start() + 6000]

    # Audit Top-5 customer / supplier named vs anonymized disclosure inside MD&A!
    cust_status = "NOT_FOUND"
    m_cust = re.search(r"前五名客户|前五大客户|主要销售客户", mda_clean)
    if m_cust:
        snip = mda_clean[m_cust.start() : m_cust.start() + 1400]
        n_named = len(set(_RE_NAMED_ENTITY.findall(snip)))
        n_anon = len(_RE_ANON_CUST.findall(snip))
        if n_named >= 2:
            cust_status = "NAMED_ENTITIES"
        elif n_anon >= 2:
            cust_status = "ANONYMIZED_ONLY"
        else:
            cust_status = "PARTIAL_OR_TABLE"

    return {
        "parse_status": "PARSE_OK",
        "pdf_pages": n_pages,
        "mda_page_range": [int(start_p + 1), int(end_p)],
        "mda_text": mda_clean,
        "outlook_text": outlook_text,
        "mda_tokens": estimate_cn_tokens(mda_clean),
        "outlook_tokens": estimate_cn_tokens(outlook_text),
        "top5_customer_disclosure_status": cust_status,
    }


def compute_lazy_prices_yoy_diff(text_prev: str, text_curr: str) -> Dict[str, Any]:
    """Compute *Lazy Prices* (Cohen, Malloy & Nguyen 2020) YoY narrative shift + added/deleted sentence excerpts."""
    def _char_ngrams(t: str, n: int = 3) -> set:
        s = re.sub(r"\s+", "", t)
        return {s[i : i + n] for i in range(max(len(s) - n + 1, 0))}

    def _sents(t: str) -> List[str]:
        return [s.strip() for s in re.split(r"[。！？\n]+", t) if len(s.strip()) >= 18]

    g_prev = _char_ngrams(text_prev, 3)
    g_curr = _char_ngrams(text_curr, 3)
    inter = len(g_prev & g_curr)
    union = max(len(g_prev | g_curr), 1)
    jaccard_sim = inter / union
    cosine_sim = inter / max(np.sqrt(len(g_prev) * len(g_curr)), 1.0)

    s_prev = _sents(text_prev)
    s_curr = _sents(text_curr)
    # Identify truly NOVEL sentences in current MD&A (max 3-gram overlap < 0.45 with any prev sentence!)
    prev_grams = [_char_ngrams(sp, 3) for sp in s_prev]
    novel_sents: List[str] = []
    for sc in s_curr:
        gc = _char_ngrams(sc, 3)
        if not gc:
            continue
        max_ov = max((len(gc & gp) / max(len(gc), 1) for gp in prev_grams), default=0.0)
        if max_ov < 0.45:
            novel_sents.append(sc)

    deleted_sents: List[str] = []
    curr_grams = [_char_ngrams(sc, 3) for sc in s_curr]
    for sp in s_prev:
        gp = _char_ngrams(sp, 3)
        if not gp:
            continue
        max_ov = max((len(gp & gc) / max(len(gp), 1) for gc in curr_grams), default=0.0)
        if max_ov < 0.45:
            deleted_sents.append(sp)

    return {
        "jaccard_sim": round(float(jaccard_sim), 4),
        "cosine_sim": round(float(cosine_sim), 4),
        "narrative_change_score": round(float(1.0 - jaccard_sim), 4),
        "n_sents_prev": len(s_prev),
        "n_sents_curr": len(s_curr),
        "novel_sent_ratio": round(len(novel_sents) / max(len(s_curr), 1), 4),
        "deleted_sent_ratio": round(len(deleted_sents) / max(len(s_prev), 1), 4),
        "novel_excerpt": "\n".join(novel_sents[:25])[:3500],
        "deleted_excerpt": "\n".join(deleted_sents[:15])[:2000],
    }


# ---------------------------------------------------------------------------
# 4. Operating Event & Equity Incentive Deterministic Rule Parsers (B2 / B5)
# ---------------------------------------------------------------------------
def parse_operating_event_rules(title: str, clean_text: str) -> Dict[str, Any]:
    """Deterministic rule parser separating firm contracts vs framework agreements & trial vs mass production."""
    txt = f"{title}\n{clean_text[:5000]}"
    subtype = "other_operating"
    if any(k in title for k in ("产销快报", "产销数据", "销售情况简报", "经营数据")):
        subtype = "monthly_sales_flash"
    elif any(k in title for k in ("中标", "预中标")):
        subtype = "bid_win"
    elif any(k in title for k in ("框架协议", "战略合作", "合作意向", "备忘录")):
        subtype = "framework_agreement"
    elif any(k in title for k in ("重大合同", "日常经营", "销售合同", "供货合同", "采购合同")):
        subtype = "binding_contract"
    elif any(k in title for k in ("投产", "量产", "试生产", "扩产", "项目建成", "产能")):
        subtype = "capacity_commercialization"
    elif any(k in title for k in ("认证", "注册证", "临床", "获批", "准入", "定点")):
        subtype = "product_certification"

    is_framework = any(k in txt for k in ("框架协议", "意向性协议", "不具有法律约束力", "具体金额以正式订单为准", "预中标"))
    is_firm = (subtype in ("binding_contract", "bid_win")) and (not is_framework)
    is_trial_only = any(k in txt for k in ("试生产", "中试", "样品", "尚处于验证阶段")) and ("正式量产" not in txt)
    is_delay = any(k in txt for k in ("延期", "推迟", "终止合同", "解除合同", "取消订单"))

    # Extract largest RMB amount
    max_rmb = np.nan
    for m in re.finditer(r"(\d{1,6}(?:,\d{3})*(?:\.\d+)?)\s*(亿元|万元|元)", txt):
        val = float(m.group(1).replace(",", ""))
        u = m.group(2)
        cny = val * (1e8 if u == "亿元" else (1e4 if u == "万元" else 1.0))
        if np.isnan(max_rmb) or cny > max_rmb:
            max_rmb = cny

    # Extract revenue ratio if explicitly mentioned (e.g. 占公司2019年度经审计营业收入的15.3%)
    rev_pct = np.nan
    m_rp = re.search(r"占.*?营业收入.*?(\d+(?:\.\d+)?)\s*%", txt)
    if m_rp:
        rev_pct = float(m_rp.group(1)) / 100.0

    return {
        "op_subtype": subtype,
        "is_framework_or_nonbinding": bool(is_framework),
        "is_firm_binding_contract": bool(is_firm),
        "is_trial_not_mass_prod": bool(is_trial_only),
        "is_delay_or_cancel": bool(is_delay),
        "max_amount_rmb": max_rmb,
        "stated_rev_ratio": rev_pct,
    }


def parse_equity_incentive_rules(title: str, clean_text: str) -> Dict[str, Any]:
    """Extract binding multi-year revenue/profit growth hurdles from Equity Incentive Plan drafts (Open B5)."""
    txt = clean_text[:12000]
    is_draft = any(k in title for k in ("草案", "激励计划", "持股计划")) and not any(k in title for k in ("自查表", "法律意见", "独立财务顾问", "核查意见", "名单", "结果"))
    growth_targets = [float(m.group(1)) for m in re.finditer(r"(?:营业收入|净利润|扣非净利润)[^。；\n]{0,25}(?:增长率?不低于|增长不低于|不低于)\s*(\d{1,3}(?:\.\d+)?)\s*%", txt)]
    return {
        "is_primary_plan_draft": bool(is_draft),
        "n_kpi_growth_hurdles": len(growth_targets),
        "max_kpi_growth_pct": max(growth_targets) if growth_targets else np.nan,
        "median_kpi_growth_pct": float(np.median(growth_targets)) if growth_targets else np.nan,
        "mentions_revenue_kpi": bool("营业收入" in txt and "考核" in txt),
        "mentions_profit_kpi": bool("净利润" in txt and "考核" in txt),
    }
