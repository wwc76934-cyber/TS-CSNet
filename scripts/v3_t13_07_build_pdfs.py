"""TS-T13-J: Publication-Grade Chinese Markdown -> HTML -> PDF Renderer via Headless Edge.

Zero extra pip dependencies: uses a clean, pure-Python GFM-to-HTML converter (headings, tables,
blockquotes, fenced code blocks, lists, inline bold/code/links, and embedded base64 PNG figures!)
plus Microsoft Edge headless `--print-to-pdf` with `@page` print CSS & PyMuPDF (`fitz`) verification.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
import re
import subprocess
import sys

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[1]
FINAL_DOCS = ROOT / "docs" / "v3" / "final"
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


CSS_STYLE = """
@page {
  size: A4;
  margin: 18mm 16mm 18mm 16mm;
  @bottom-center { content: "TS-CSNet V3.0 Quantitative Research Report  |  Page " counter(page) " / " counter(pages); font-size: 8.5pt; color: #666; }
}
body {
  font-family: "Microsoft YaHei", "PingFang SC", "SimHei", sans-serif;
  font-size: 9.8pt;
  line-height: 1.62;
  color: #1F2937;
  max-width: 100%;
  margin: 0;
  padding: 0;
}
h1 {
  font-size: 18.5pt;
  color: #1B365D;
  border-bottom: 2.5px solid #1B365D;
  padding-bottom: 6px;
  margin-top: 14px;
  margin-bottom: 12px;
  page-break-after: avoid;
}
h2 {
  font-size: 13.5pt;
  color: #1B365D;
  border-left: 4px solid #C0392B;
  padding-left: 8px;
  margin-top: 18px;
  margin-bottom: 8px;
  page-break-after: avoid;
}
h3 {
  font-size: 11.2pt;
  color: #2E6DA4;
  margin-top: 12px;
  margin-bottom: 5px;
  page-break-after: avoid;
}
p { margin: 5px 0 8px 0; text-align: justify; }
blockquote {
  margin: 8px 0;
  padding: 8px 12px;
  background: #F4F6F9;
  border-left: 3.5px solid #2E6DA4;
  color: #2C3E50;
  font-size: 9.2pt;
  page-break-inside: avoid;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 10px 0 12px 0;
  font-size: 8.3pt;
  page-break-inside: avoid;
}
th {
  background: #1B365D;
  color: #FFFFFF;
  font-weight: bold;
  padding: 5px 6px;
  border: 1px solid #1B365D;
  text-align: left;
}
td {
  padding: 4.5px 6px;
  border: 1px solid #D5DBDB;
  vertical-align: top;
}
tr:nth-child(even) td { background: #F8F9FA; }
code {
  font-family: "Consolas", "Courier New", monospace;
  font-size: 8.6pt;
  background: #F2F4F4;
  padding: 1px 4px;
  border-radius: 3px;
  color: #922B21;
}
pre {
  background: #F8F9FA;
  border: 1px solid #D5DBDB;
  border-radius: 4px;
  padding: 8px 10px;
  overflow-x: auto;
  font-size: 8.0pt;
  line-height: 1.45;
  page-break-inside: avoid;
}
pre code { background: none; padding: 0; color: #1F2937; }
ul, ol { margin: 4px 0 8px 20px; padding: 0; }
li { margin: 2.5px 0; }
figure {
  margin: 10px 0 12px 0;
  text-align: center;
  page-break-inside: avoid;
}
figure img {
  max-width: 98%;
  max-height: 165mm;
  height: auto;
  border: 1px solid #E5E7EB;
  border-radius: 3px;
}
figcaption {
  font-size: 8.3pt;
  color: #5D6D7E;
  margin-top: 4px;
}
hr { border: none; border-top: 1px solid #D5DBDB; margin: 14px 0; }
.cover-box {
  background: linear-gradient(135deg, #1B365D 0%, #2E6DA4 100%);
  color: white;
  padding: 24px 26px;
  border-radius: 6px;
  margin-bottom: 16px;
}
.cover-box h1 { color: white; border-bottom: 1.5px solid rgba(255,255,255,0.4); margin-top: 0; }
.cover-box p { color: #EAECEE; margin: 4px 0; }
"""


def _inline_md(s: str) -> str:
    s = html.escape(s)
    # Inline code
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    # Bold & Italic
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)
    # Links [txt](url) -> keep readable text
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"<span style='color:#2E6DA4'>\1</span>", s)
    return s


def md_to_html(md_path: Path, title: str, cover_subtitle: str = "") -> str:
    raw = md_path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    out = []
    in_code = False
    in_ul = False
    in_ol = False
    i = 0
    n = len(lines)

    def _close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < n:
        ln = lines[i]
        stripped = ln.strip()

        if stripped.startswith("```"):
            _close_lists()
            if not in_code:
                in_code = True
                out.append("<pre><code>")
            else:
                in_code = False
                out.append("</code></pre>")
            i += 1
            continue
        if in_code:
            out.append(html.escape(ln))
            i += 1
            continue

        # Image line ![caption](relpath)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if m_img:
            _close_lists()
            cap, rel = m_img.group(1), m_img.group(2)
            img_p = (md_path.parent / rel).resolve()
            if img_p.exists():
                b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
                out.append(f"<figure><img src='data:image/png;base64,{b64}'/><figcaption>{html.escape(cap)}</figcaption></figure>")
            i += 1
            continue

        # Table block
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            _close_lists()
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            out.append("<table><thead><tr>" + "".join(f"<th>{_inline_md(h)}</th>" for h in headers) + "</tr></thead><tbody>")
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                out.append("<tr>" + "".join(f"<td>{_inline_md(c)}</td>" for c in cells) + "</tr>")
                i += 1
            out.append("</tbody></table>")
            continue

        if stripped == "---" or stripped == "***":
            _close_lists()
            out.append("<hr/>")
            i += 1
            continue

        if stripped.startswith("# "):
            _close_lists()
            if cover_subtitle and not out:
                i += 1
                continue
            out.append(f"<h1>{_inline_md(stripped[2:])}</h1>")
            i += 1
            continue
        if stripped.startswith("## "):
            _close_lists()
            out.append(f"<h2>{_inline_md(stripped[3:])}</h2>")
            i += 1
            continue
        if stripped.startswith("### "):
            _close_lists()
            out.append(f"<h3>{_inline_md(stripped[4:])}</h3>")
            i += 1
            continue

        if stripped.startswith("> "):
            _close_lists()
            bq = [stripped[2:]]
            i += 1
            while i < n and lines[i].strip().startswith("> "):
                bq.append(lines[i].strip()[2:])
                i += 1
            out.append("<blockquote>" + "<br/>".join(_inline_md(x) for x in bq) + "</blockquote>")
            continue

        if re.match(r"^[-*]\s+", stripped):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{_inline_md(re.sub(r'^[-*]\s+', '', stripped))}</li>")
            i += 1
            continue

        if re.match(r"^\d+\.\s+", stripped):
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{_inline_md(re.sub(r'^\d+\.\s+', '', stripped))}</li>")
            i += 1
            continue

        if not stripped:
            _close_lists()
            i += 1
            continue

        _close_lists()
        out.append(f"<p>{_inline_md(stripped)}</p>")
        i += 1

    _close_lists()
    cover_html = ""
    if cover_subtitle:
        cover_html = f"<div class='cover-box'><h1>{html.escape(title)}</h1><p>{html.escape(cover_subtitle)}</p></div>"
    return (
        f"<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'/>"
        f"<title>{html.escape(title)}</title><style>{CSS_STYLE}</style></head>"
        f"<body>{cover_html}" + "\n".join(out) + "</body></html>"
    )


def render_pdf(md_path: Path, pdf_path: Path, title: str, subtitle: str = "") -> dict:
    browser = EDGE_EXE if EDGE_EXE.exists() else CHROME_EXE
    if not browser.exists():
        raise RuntimeError("Neither Edge nor Chrome found for headless PDF rendering.")
    tmp_html = pdf_path.with_suffix(".tmp.html")
    tmp_html.write_text(md_to_html(md_path, title, subtitle), encoding="utf-8")
    try:
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={str(pdf_path.resolve())}",
            tmp_html.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        if tmp_html.exists():
            tmp_html.unlink()

    doc = fitz.open(str(pdf_path))
    n_pages = len(doc)
    doc.close()
    return {"pdf": str(pdf_path), "pages": n_pages, "size_kb": round(pdf_path.stat().st_size / 1024.0, 1)}


def main() -> None:
    targets = [
        (
            FINAL_DOCS / "TS_CSNet_V3_Final_Research_Report.md",
            FINAL_DOCS / "TS_CSNet_V3_Final_Research_Report.pdf",
            "TS-CSNet V3.0 最终研究总报告",
            "中证 500 指数增强全链路独立审计、一次性确认实验、金融大模型实证与最终策略交付（TS-T06 至 TS-T13）",
        ),
        (
            FINAL_DOCS / "TS_CSNet_V3_Executive_Summary.md",
            FINAL_DOCS / "TS_CSNet_V3_Executive_Summary.pdf",
            "TS-CSNet V3.0 执行摘要（Executive Summary）",
            "量化策略迭代、2022–2025 一次性确认裁决、大模型实证结论与 V3.0 总体验收精简版",
        ),
    ]
    results = []
    for md_p, pdf_p, ttl, sub in targets:
        if not md_p.exists():
            raise FileNotFoundError(f"Markdown source not found: {md_p}")
        res = render_pdf(md_p, pdf_p, ttl, sub)
        results.append(res)
        print(f"  [PDF] Rendered {pdf_p.name}: {res['pages']} pages ({res['size_kb']} KB)", flush=True)


if __name__ == "__main__":
    main()
