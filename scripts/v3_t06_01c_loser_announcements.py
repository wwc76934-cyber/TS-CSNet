"""TS-T06-A4 (post-hoc, exploratory): cninfo announcements of the largest yearly losers.

Stocks come from outputs/v3_research/t06/audit/a4_worst_stock_contributions.csv (largest
negative active contribution per year, 2023-2026). Titles only; forecast direction is not
checked here. Used only to motivate hypothesis H5, never to define a factor.

Usage:
  D:\\QuantProjects\\regime-factor\\.venv\\Scripts\\python.exe -B scripts\\v3_t06_01c_loser_announcements.py
"""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from tscs_alpha.v3.text_data.cninfo import CATEGORIES, CninfoClient, normalize

PAIRS = [("300476", "2025-01-01", "2025-12-31"), ("300308", "2023-01-01", "2023-12-31"), ("300502", "2024-01-01", "2024-12-31"),
         ("300475", "2026-01-01", "2026-11-23"), ("603893", "2025-01-01", "2025-12-31"), ("002837", "2025-01-01", "2025-12-31")]
KW = ("预增", "预盈", "增长", "扭亏", "订单", "中标", "合同", "扩产", "投资建设", "募投")


def main():
    cli = CninfoClient(sleep=1.0)
    out = {}
    for code, a, b in PAIRS:
        ex = "SZ" if code[0] in "03" else "SH"
        res = {}
        for ck in ["yjyg", "rcjy"]:
            recs = [normalize(x, code, ex.lower(), ck, "") for x in cli.announcements(code, ex, a, b, CATEGORIES[ck])]
            res[ck] = [(r["published_at"][:10], r["title"][:60]) for r in recs if ck == "yjyg" or any(k in r["title"] for k in KW)]
        out[code] = res
        print(code, a, b, "yjyg:", res["yjyg"][:4], "| rcjy-kw:", res["rcjy"][:4])
    p = PROJECT_ROOT / "outputs" / "v3_research" / "t06" / "audit" / "a4_loser_announcements.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
