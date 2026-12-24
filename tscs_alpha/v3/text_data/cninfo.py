"""cninfo (巨潮资讯) announcement list + PDF client with retry, rate limit and resume.

Public endpoints used (no account needed):
  POST http://www.cninfo.com.cn/new/hisAnnouncement/query      announcement index
  GET  http://www.cninfo.com.cn/new/data/szse_stock.json         code -> orgId map
  POST http://www.cninfo.com.cn/new/information/topSearch/query  orgId fallback
  GET  http://static.cninfo.com.cn/<adjunctUrl>                  original PDF

Be polite: default 0.8 s between requests, exponential backoff on errors.
Terms of use: cninfo content is public disclosure; we store it locally for research only
and never redistribute raw PDFs in git.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import requests

QUERY = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
ORG_JSON = "http://www.cninfo.com.cn/new/data/szse_stock.json"
TOP_SEARCH = "http://www.cninfo.com.cn/new/information/topSearch/query"
STATIC = "http://static.cninfo.com.cn/"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TSCSNet-research/0.1"}

# cninfo category codes (same codes for SH and SZ)
CATEGORIES: Dict[str, str] = {
    "yjyg": "category_yjygjxz_szsh",   # 业绩预告 (incl. 修正)
    "ndbg": "category_ndbg_szsh",      # 年报
    "bndbg": "category_bndbg_szsh",    # 半年报
    "yjdbg": "category_yjdbg_szsh",    # 一季报
    "sjdbg": "category_sjdbg_szsh",    # 三季报
    "rcjy": "category_rcjy_szsh",      # 日常经营 (合同/中标/订单)
    "fxts": "category_fxts_szsh",      # 风险提示
    "bcgz": "category_bcgz_szsh",      # 补充更正
    "cqdq": "category_cqdq_szsh",      # 澄清致歉
    "tbclts": "category_tbclts_szsh",  # 特别处理和退市
    "gqbd": "category_gqbd_szsh",      # 股权变动
    "zj": "category_zj_szsh",          # 中介报告
    "all": "",                         # no category filter
}

BJ = timezone(timedelta(hours=8))


class CninfoClient:
    def __init__(self, sleep: float = 0.8, timeout: float = 20.0, max_retry: int = 5):
        self.s = requests.Session()
        self.s.headers.update(UA)
        self.sleep = sleep
        self.timeout = timeout
        self.max_retry = max_retry
        self._org: Dict[str, str] = {}
        self.n_requests = 0
        self.n_errors = 0

    def _call(self, method: str, url: str, **kw) -> requests.Response:
        last: Optional[Exception] = None
        for attempt in range(self.max_retry):
            try:
                time.sleep(self.sleep if attempt == 0 else min(30.0, self.sleep * 2 ** (attempt + 1)))
                self.n_requests += 1
                r = self.s.request(method, url, timeout=self.timeout, **kw)
                if r.status_code == 200:
                    return r
                last = RuntimeError(f"HTTP {r.status_code}")
            except requests.RequestException as e:  # network / SSL / timeout
                last = e
            self.n_errors += 1
        raise RuntimeError(f"cninfo request failed after {self.max_retry} tries: {url}: {last}")

    def org_id(self, code6: str) -> str:
        if not self._org:
            js = self._call("GET", ORG_JSON).json()
            self._org = {x["code"]: x["orgId"] for x in js.get("stockList", [])}
        if code6 not in self._org:
            hits = self._call("POST", TOP_SEARCH, data={"keyWord": code6, "maxNum": 5}).json()
            for h in hits or []:
                if h.get("code") == code6:
                    self._org[code6] = h["orgId"]
        return self._org.get(code6, "")

    def announcements(self, code6: str, exchange: str, start: str, end: str, category: str = "") -> Iterator[dict]:
        """Yield raw announcement dicts for one stock and date range (inclusive)."""
        org = self.org_id(code6)
        if not org:
            raise KeyError(f"no orgId for {code6}")
        column = "sse" if exchange.upper() == "SH" else "szse"
        page = 1
        while True:
            data = {"stock": f"{code6},{org}", "tabName": "fulltext", "pageSize": 30, "pageNum": page,
                    "column": column, "category": category, "seDate": f"{start}~{end}",
                    "isHLtitle": "true", "searchkey": "", "plate": "", "sortName": "", "sortType": "",
                    "secid": ""}
            js = self._call("POST", QUERY, data=data).json()
            anns = js.get("announcements") or []
            for a in anns:
                yield a
            if not js.get("hasMore") or not anns or page > 200:
                break
            page += 1

    def download_pdf(self, adjunct_url: str, dest: Path) -> dict:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            b = dest.read_bytes()
        else:
            t = time.time()
            b = self._call("GET", STATIC + adjunct_url).content
            dest.write_bytes(b)
        return {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "is_pdf": b[:4] == b"%PDF"}


def to_beijing(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).astimezone(BJ).strftime("%Y-%m-%d %H:%M:%S")


def normalize(a: dict, code6: str, exchange: str, cat_key: str, fetched_at: str) -> dict:
    """Map a raw cninfo item into the V3 PIT document schema (no invented timestamps)."""
    title = (a.get("announcementTitle") or "").replace("<em>", "").replace("</em>", "")
    pub = to_beijing(int(a["announcementTime"])) if a.get("announcementTime") else ""
    rec = {
        "security_id": f"{exchange.lower()}.{code6}",
        "stock_code": code6,
        "sec_name_at_source": a.get("secName"),
        "document_id": f"cninfo:{a.get('announcementId')}",
        "event_id": None,
        "source": "cninfo",
        "source_category": cat_key,
        "source_url": STATIC + a["adjunctUrl"] if a.get("adjunctUrl") else None,
        "adjunct_type": a.get("adjunctType"),
        "adjunct_size_kb": a.get("adjunctSize"),
        "title": title,
        "report_period": None,
        "published_at": pub,
        "first_seen_at": None,
        "fetched_at": fetched_at,
        "revised_flag": any(k in title for k in ("更正", "修正", "修订", "补充")),
        "cancelled_flag": "已取消" in title,
        "document_version": 1,
        "content_hash": None,
        "text": None,
        "extraction_version": None,
        "model_version": None,
        "raw_org_id": a.get("orgId"),
    }
    rec["index_hash"] = hashlib.sha256(json.dumps({k: rec[k] for k in ("document_id", "title", "published_at", "source_url")},
                                                  ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    return rec


class ResumeLog:
    """Append-only set of finished task keys so interrupted runs continue where they stopped."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done = set(path.read_text(encoding="utf-8").split("\n")) if path.exists() else set()

    def __contains__(self, key: str) -> bool:
        return key in self.done

    def add(self, key: str) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(key + "\n")
        self.done.add(key)


def append_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
