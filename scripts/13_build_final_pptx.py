"""Build the Final Course Presentation Deck (.pptx) directly on top of TS-CSNet_中期汇报_v4.pptx.

Design discipline:
  - Strictly preserves Slides 1-24 layout, visual theme, typography, colors, charts & manual edits.
  - Applies ONLY surgical consistency updates on Slides 1-24 (中期->结项, dates, TOC, page count XX/31,
    Slide 8 bottom loop, Slide 12 outdated Beta promise -> V2.0 verdict, Slide 19 KPI font-size fix).
  - Replaces Part 4 (Slides 25-28) with 7 spacious, native-styled slides (Slides 25-31):
      25: Section 04 Divider (模拟交易分析与策略完整迭代)
      26: 模拟交易分析（一）：17日实盘净值、资金对账与12-09双周调仓
      27: 模拟交易分析（二）：中期三项结项复盘检验（重仓归因/78只未配股/执行偏差）
      28: 策略迭代（一）：从V0到V2.0五阶段演进、6项PIT审计与因子解构
      29: 策略迭代（二）：TS-T04 组合风控27组消融、Brinson归因与否定假设复盘
      30: 策略迭代（三）：13年长周期、5类市场状态与2026独立留出验证
      31: 结项总结：核心实证结论、诚实局限与V2.0实盘衔接

Output: docs/中证500量价与基本面融合增强策略_结项汇报PPT.pptx
"""

from __future__ import annotations

import copy
import re
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple
from lxml import etree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PPTX = Path(
    r"C:\Users\18137\.gemini\antigravity\brain\3cec51ec-f1ee-4889-8a19-fbed4398c912\.user_uploaded\media_1797584243826_0a24aa45.pptx"
)
OUT_PPTX = PROJECT_ROOT / "docs" / "中证500量价与基本面融合增强策略_结项汇报PPT.pptx"
FIG_DIR = PROJECT_ROOT / "figures" / "slides_final"

TOTAL_SLIDES = 31
EMU_PER_IN = 914400

NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
NS_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
NS_CT = "http://schemas.openxmlformats.org/package/2006/content-types"

NSMAP = {"a": NS_A, "r": NS_R, "p": NS_P}

# Exact v4.pptx Palette
C_CANVAS = "F7F5F0"
C_DARK = "14233A"
C_DARK_CARD = "223754"
C_DARK_RULE = "2E4466"
C_NAVY = "1B365D"
C_CRIMSON = "9B1B30"
C_STEEL = "6F8BAE"
C_GREEN = "1B6B4F"
C_INK = "1A2230"
C_BODY = "3A4453"
C_MUTED = "6B7684"
C_STONE = "CFC9BD"
C_BORDER = "E3DFD6"
C_WHITE = "FFFFFF"
C_SILVER = "B9C3D1"
C_ROSE = "E8B4BC"


def emu(inches: float) -> str:
    return str(int(round(inches * EMU_PER_IN)))


def _t(el: etree._Element) -> str:
    return "".join(x.text or "" for x in el.findall(".//a:t", NSMAP))


def _set_sp_single_text(sp: etree._Element, new_text: str) -> None:
    """Replace all text in the first paragraph/run of a shape while preserving run styling."""
    tx = sp.find(".//p:txBody", NSMAP)
    if tx is None:
        return
    paras = tx.findall("a:p", NSMAP)
    if not paras:
        return
    p0 = paras[0]
    runs = p0.findall("a:r", NSMAP)
    if runs:
        runs[0].find("a:t", NSMAP).text = new_text
        for r in runs[1:]:
            p0.remove(r)
    for p_extra in paras[1:]:
        tx.remove(p_extra)


def _set_sp_lines(sp: etree._Element, lines: List[str]) -> None:
    """Replace multi-paragraph text while cloning the styling of paragraph 0 / run 0."""
    tx = sp.find(".//p:txBody", NSMAP)
    if tx is None:
        return
    paras = tx.findall("a:p", NSMAP)
    if not paras:
        return
    template_p = copy.deepcopy(paras[0])
    # Ensure template_p has exactly 1 run
    runs = template_p.findall("a:r", NSMAP)
    for r in runs[1:]:
        template_p.remove(r)
    for p_old in paras:
        tx.remove(p_old)
    for line in lines:
        p_new = copy.deepcopy(template_p)
        r0 = p_new.find("a:r", NSMAP)
        if r0 is not None:
            r0.find("a:t", NSMAP).text = line
        tx.append(p_new)


# ---------------------------------------------------------------------------
# XML Primitives matching v4.pptx styling verbatim
# ---------------------------------------------------------------------------
def _make_rpr(
    sz_pt: float,
    color: str,
    bold: bool = False,
    font_latin: str = "微软雅黑",
    font_ea: str = "微软雅黑",
) -> etree._Element:
    rpr = etree.Element(f"{{{NS_A}}}rPr", sz=str(int(round(sz_pt * 100))), b="1" if bold else "0")
    sf = etree.SubElement(rpr, f"{{{NS_A}}}solidFill")
    etree.SubElement(sf, f"{{{NS_A}}}srgbClr", val=color)
    etree.SubElement(rpr, f"{{{NS_A}}}latin", typeface=font_latin)
    etree.SubElement(rpr, f"{{{NS_A}}}ea", typeface=font_ea)
    etree.SubElement(rpr, f"{{{NS_A}}}cs", typeface=font_ea)
    return rpr


def add_rect(
    spTree: etree._Element,
    sid: int,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: Optional[str] = C_WHITE,
    border: Optional[str] = None,
    border_pt: float = 0.75,
) -> etree._Element:
    sp = etree.SubElement(spTree, f"{{{NS_P}}}sp")
    nv = etree.SubElement(sp, f"{{{NS_P}}}nvSpPr")
    etree.SubElement(nv, f"{{{NS_P}}}cNvPr", id=str(sid), name=f"Rect {sid}")
    etree.SubElement(nv, f"{{{NS_P}}}cNvSpPr")
    etree.SubElement(nv, f"{{{NS_P}}}nvPr")
    spPr = etree.SubElement(sp, f"{{{NS_P}}}spPr")
    xf = etree.SubElement(spPr, f"{{{NS_A}}}xfrm")
    etree.SubElement(xf, f"{{{NS_A}}}off", x=emu(x), y=emu(y))
    etree.SubElement(xf, f"{{{NS_A}}}ext", cx=emu(w), cy=emu(h))
    pg = etree.SubElement(spPr, f"{{{NS_A}}}prstGeom", prst="rect")
    etree.SubElement(pg, f"{{{NS_A}}}avLst")
    if fill:
        sf = etree.SubElement(spPr, f"{{{NS_A}}}solidFill")
        etree.SubElement(sf, f"{{{NS_A}}}srgbClr", val=fill)
    else:
        etree.SubElement(spPr, f"{{{NS_A}}}noFill")
    ln = etree.SubElement(spPr, f"{{{NS_A}}}ln", w=str(int(round(border_pt * 12700))))
    if border:
        lsf = etree.SubElement(ln, f"{{{NS_A}}}solidFill")
        etree.SubElement(lsf, f"{{{NS_A}}}srgbClr", val=border)
    else:
        etree.SubElement(ln, f"{{{NS_A}}}noFill")
    tx = etree.SubElement(sp, f"{{{NS_P}}}txBody")
    etree.SubElement(tx, f"{{{NS_A}}}bodyPr", rtlCol="0", anchor="ctr")
    etree.SubElement(tx, f"{{{NS_A}}}lstStyle")
    etree.SubElement(tx, f"{{{NS_A}}}p")
    return sp


def add_textbox(
    spTree: etree._Element,
    sid: int,
    x: float,
    y: float,
    w: float,
    h: float,
    paragraphs: List[List[Tuple[str, float, str, bool, str]]],
    align: str = "l",
    anchor: str = "t",
    line_spc: int = 122000,
    space_after_pt: float = 0.0,
) -> etree._Element:
    """paragraphs: list of paragraphs; each paragraph is a list of runs (text, sz_pt, hex_color, bold, latin_font)."""
    sp = etree.SubElement(spTree, f"{{{NS_P}}}sp")
    nv = etree.SubElement(sp, f"{{{NS_P}}}nvSpPr")
    etree.SubElement(nv, f"{{{NS_P}}}cNvPr", id=str(sid), name=f"TextBox {sid}")
    etree.SubElement(nv, f"{{{NS_P}}}cNvSpPr", txBox="1")
    etree.SubElement(nv, f"{{{NS_P}}}nvPr")
    spPr = etree.SubElement(sp, f"{{{NS_P}}}spPr")
    xf = etree.SubElement(spPr, f"{{{NS_A}}}xfrm")
    etree.SubElement(xf, f"{{{NS_A}}}off", x=emu(x), y=emu(y))
    etree.SubElement(xf, f"{{{NS_A}}}ext", cx=emu(w), cy=emu(h))
    pg = etree.SubElement(spPr, f"{{{NS_A}}}prstGeom", prst="rect")
    etree.SubElement(pg, f"{{{NS_A}}}avLst")
    etree.SubElement(spPr, f"{{{NS_A}}}noFill")
    tx = etree.SubElement(sp, f"{{{NS_P}}}txBody")
    etree.SubElement(tx, f"{{{NS_A}}}bodyPr", wrap="square", lIns="0", tIns="0", rIns="0", bIns="0", anchor=anchor)
    etree.SubElement(tx, f"{{{NS_A}}}lstStyle")
    for runs in paragraphs:
        p = etree.SubElement(tx, f"{{{NS_A}}}p")
        pPr = etree.SubElement(p, f"{{{NS_A}}}pPr", algn=align)
        ls = etree.SubElement(pPr, f"{{{NS_A}}}lnSpc")
        etree.SubElement(ls, f"{{{NS_A}}}spcPct", val=str(line_spc))
        if space_after_pt > 0:
            sa = etree.SubElement(pPr, f"{{{NS_A}}}spcAft")
            etree.SubElement(sa, f"{{{NS_A}}}spcPts", val=str(int(round(space_after_pt * 100))))
        for txt, sz, col, bold, lfont in runs:
            r = etree.SubElement(p, f"{{{NS_A}}}r")
            r.append(_make_rpr(sz, col, bold, font_latin=lfont, font_ea="微软雅黑"))
            t = etree.SubElement(r, f"{{{NS_A}}}t")
            t.text = txt
    return sp


def add_picture(
    spTree: etree._Element,
    sid: int,
    rid: str,
    x: float,
    y: float,
    w: float,
    h: float,
) -> etree._Element:
    pic = etree.SubElement(spTree, f"{{{NS_P}}}pic")
    nv = etree.SubElement(pic, f"{{{NS_P}}}nvPicPr")
    etree.SubElement(nv, f"{{{NS_P}}}cNvPr", id=str(sid), name=f"Picture {sid}")
    cnv = etree.SubElement(nv, f"{{{NS_P}}}cNvPicPr")
    etree.SubElement(cnv, f"{{{NS_A}}}picLocks", noChangeAspect="1")
    etree.SubElement(nv, f"{{{NS_P}}}nvPr")
    bf = etree.SubElement(pic, f"{{{NS_P}}}blipFill")
    etree.SubElement(bf, f"{{{NS_A}}}blip", {f"{{{NS_R}}}embed": rid})
    st = etree.SubElement(bf, f"{{{NS_A}}}stretch")
    etree.SubElement(st, f"{{{NS_A}}}fillRect")
    spPr = etree.SubElement(pic, f"{{{NS_P}}}spPr")
    xf = etree.SubElement(spPr, f"{{{NS_A}}}xfrm")
    etree.SubElement(xf, f"{{{NS_A}}}off", x=emu(x), y=emu(y))
    etree.SubElement(xf, f"{{{NS_A}}}ext", cx=emu(w), cy=emu(h))
    pg = etree.SubElement(spPr, f"{{{NS_A}}}prstGeom", prst="rect")
    etree.SubElement(pg, f"{{{NS_A}}}avLst")
    return pic


def new_content_slide(
    crumb_sub: str,
    title: str,
    subtitle: str,
    page_num: int,
    active_chapter: int = 4,
) -> Tuple[etree._Element, etree._Element, int]:
    """Create a blank warm-alabaster content slide matching v4.pptx header/nav/footer to the pixel."""
    sld = etree.Element(f"{{{NS_P}}}sld", nsmap=NSMAP)
    cSld = etree.SubElement(sld, f"{{{NS_P}}}cSld")
    bg = etree.SubElement(cSld, f"{{{NS_P}}}bg")
    bgPr = etree.SubElement(bg, f"{{{NS_P}}}bgPr")
    sf = etree.SubElement(bgPr, f"{{{NS_A}}}solidFill")
    etree.SubElement(sf, f"{{{NS_A}}}srgbClr", val=C_CANVAS)
    etree.SubElement(bgPr, f"{{{NS_A}}}effectLst")
    spTree = etree.SubElement(cSld, f"{{{NS_P}}}spTree")
    nvGrp = etree.SubElement(spTree, f"{{{NS_P}}}nvGrpSpPr")
    etree.SubElement(nvGrp, f"{{{NS_P}}}cNvPr", id="1", name="")
    etree.SubElement(nvGrp, f"{{{NS_P}}}cNvGrpSpPr")
    etree.SubElement(nvGrp, f"{{{NS_P}}}nvPr")
    etree.SubElement(spTree, f"{{{NS_P}}}grpSpPr")

    sid = 2
    # Breadcrumb
    add_textbox(
        spTree,
        sid,
        0.60,
        0.36,
        7.30,
        0.25,
        [
            [
                ("04  ", 12.0, C_CRIMSON, True, "Bahnschrift"),
                ("模拟迭代", 11.0, C_CRIMSON, True, "微软雅黑"),
                (f"   /   {crumb_sub}", 11.0, C_MUTED, False, "微软雅黑"),
            ]
        ],
    )
    sid += 1

    # 4 Chapter Nav Pills (exact x positions from v4.pptx)
    nav_items = [
        (1, 8.37, "01 投资思路"),
        (2, 9.49, "02 策略流程"),
        (3, 10.61, "03 回测归因"),
        (4, 11.73, "04 模拟迭代"),
    ]
    for ch_idx, nx, label in nav_items:
        is_act = ch_idx == active_chapter
        add_rect(spTree, sid, nx, 0.34, 1.00, 0.04, fill=C_CRIMSON if is_act else C_STONE)
        sid += 1
        add_textbox(
            spTree,
            sid,
            nx,
            0.43,
            1.02,
            0.22,
            [[(label, 10.0, C_CRIMSON if is_act else C_MUTED, is_act, "微软雅黑")]],
            align="l",
        )
        sid += 1

    # Title & Subtitle
    add_textbox(
        spTree,
        sid,
        0.60,
        0.78,
        12.13,
        0.50,
        [[(title, 22.5, C_INK, True, "微软雅黑")]],
    )
    sid += 1
    add_textbox(
        spTree,
        sid,
        0.60,
        1.32,
        12.13,
        0.30,
        [[(subtitle, 12.0, C_MUTED, False, "微软雅黑")]],
    )
    sid += 1

    # Footer separator line, text & page number
    add_rect(spTree, sid, 0.60, 7.00, 12.13, 0.015, fill=C_BORDER)
    sid += 1
    add_textbox(
        spTree,
        sid,
        0.60,
        7.10,
        8.60,
        0.22,
        [[("北京大学量化投资课程  ·  中证500量价与基本面融合增强策略  ·  结项汇报", 10.0, C_MUTED, False, "微软雅黑")]],
    )
    sid += 1
    add_textbox(
        spTree,
        sid,
        11.23,
        7.08,
        1.50,
        0.25,
        [[(f"{page_num:02d} / {TOTAL_SLIDES}", 11.0, C_MUTED, False, "Bahnschrift")]],
        align="r",
    )
    sid += 1

    clrMap = etree.SubElement(sld, f"{{{NS_P}}}clrMapOvr")
    etree.SubElement(clrMap, f"{{{NS_A}}}masterClrMapping")
    return sld, spTree, sid


def add_kpi_card(
    spTree: etree._Element,
    sid: int,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    value: str,
    sub: str,
    accent: str = C_NAVY,
    val_pt: float = 19.0,
) -> int:
    add_rect(spTree, sid, x, y, w, h, fill=C_WHITE, border=C_BORDER, border_pt=0.75)
    sid += 1
    add_rect(spTree, sid, x, y, w, 0.05, fill=accent)
    sid += 1
    add_textbox(spTree, sid, x + 0.18, y + 0.14, w - 0.30, 0.22, [[(label, 10.5, C_MUTED, False, "微软雅黑")]])
    sid += 1
    add_textbox(spTree, sid, x + 0.18, y + 0.38, w - 0.30, 0.38, [[(value, val_pt, accent, True, "Bahnschrift")]])
    sid += 1
    add_textbox(spTree, sid, x + 0.18, y + 0.77, w - 0.30, 0.22, [[(sub, 9.8, C_MUTED, False, "微软雅黑")]])
    sid += 1
    return sid


def make_slide_rels(image_target: Optional[str] = None) -> bytes:
    root = etree.Element(f"{{{NS_REL}}}Relationships")
    if image_target:
        etree.SubElement(
            root,
            f"{{{NS_REL}}}Relationship",
            Id="rId1",
            Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image",
            Target=f"../media/{image_target}",
        )
        etree.SubElement(
            root,
            f"{{{NS_REL}}}Relationship",
            Id="rId2",
            Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout",
            Target="../slideLayouts/slideLayout7.xml",
        )
    else:
        etree.SubElement(
            root,
            f"{{{NS_REL}}}Relationship",
            Id="rId1",
            Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout",
            Target="../slideLayouts/slideLayout7.xml",
        )
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


# ---------------------------------------------------------------------------
# Surgical Consistency Patches for Slides 1..24
# ---------------------------------------------------------------------------
def patch_existing_slide(idx: int, xml_bytes: bytes) -> bytes:
    root = etree.fromstring(xml_bytes)

    # 1. Global consistency across Slides 1-24: footer, page number, chapter 4 nav pill
    for sp in root.findall(".//p:sp", NSMAP):
        sp_txt = _t(sp).strip()
        if sp_txt == "04 模拟交易":
            for t_el in sp.findall(".//a:t", NSMAP):
                if t_el.text and "模拟交易" in t_el.text:
                    t_el.text = t_el.text.replace("模拟交易", "模拟迭代")
        if re.fullmatch(r"\d{2}\s*/\s*28", sp_txt):
            for t_el in sp.findall(".//a:t", NSMAP):
                if t_el.text and "/ 28" in t_el.text:
                    t_el.text = t_el.text.replace("/ 28", f"/ {TOTAL_SLIDES}")
    for t_el in root.findall(".//a:t", NSMAP):
        if t_el.text is None:
            continue
        if "中期汇报" in t_el.text and idx >= 2:
            t_el.text = t_el.text.replace("中期汇报", "结项汇报")

    # 2. Slide-specific surgical updates
    if idx == 1:
        for sp in root.findall(".//p:sp", NSMAP):
            txt = _t(sp).strip()
            if "项目中期汇报" in txt:
                _set_sp_single_text(sp, "北京大学量化投资课程  ·  项目结项汇报")
            elif "投资思路、组合管理" in txt:
                _set_sp_single_text(sp, "投资思路、组合管理、回测归因、模拟交易分析与 V2.0 策略迭代")
            elif txt == "当前进展":
                _set_sp_single_text(sp, "结项成果")
            elif txt == "9 年回测 + 模拟建仓":
                _set_sp_single_text(sp, "13 年迭代 + 17 日实盘")
            elif "2026-11-24 生成 422 只持仓计划" in txt:
                _set_sp_single_text(sp, "模拟超额 +1.38% · V2.0 13 年 IR 1.06")
            elif txt == "2026 年 11 月":
                _set_sp_single_text(sp, "2026 年 12 月")

    elif idx == 2:
        for sp in root.findall(".//p:sp", NSMAP):
            txt = _t(sp).strip()
            if txt == "模拟交易与结项计划":
                _set_sp_single_text(sp, "模拟交易分析与策略迭代")
            elif "第 25–28 页" in txt:
                _set_sp_single_text(sp, "比重 20%  ·  第 25–31 页")
            elif "2026-11-24 生成的 1,000 万元建仓计划" in txt:
                _set_sp_lines(
                    sp,
                    [
                        "·  17 日模拟实盘（+8.48%，超额 +1.38%）与 12-09 调仓复盘",
                        "·  V0→V2.0 演进：13 年审计、残差标签正交与高凸性/Barra QP",
                        "·  13 年 IR 1.06、12/13 年胜、2026 留出与诚实研究边界",
                    ],
                )

    elif idx == 8:
        for sp in root.findall(".//p:sp", NSMAP):
            txt = _t(sp).strip()
            if "9 年样本外滚动回测" in txt and "模拟建仓" in txt:
                runs = sp.findall(".//a:r", NSMAP)
                if len(runs) >= 2:
                    runs[0].find("a:t", NSMAP).text = "实证闭环   "
                    runs[1].find("a:t", NSMAP).text = (
                        "9 年基线回测与归因   →   17 日模拟交易闭环（11-25 至 12-17）   →   V2.0 13 年长周期与组合风控迭代"
                    )
                    for r in runs[2:]:
                        r.getparent().remove(r)

    elif idx == 12:
        for sp in root.findall(".//p:sp", NSMAP):
            txt = _t(sp).strip()
            if "以及两处尚未解决的风控短板" in txt:
                _set_sp_single_text(sp, "四道合规与成本约束，以及 V1.0 的两处风控短板")
            elif "右侧为结项阶段要补的部分" in txt:
                _set_sp_single_text(sp, "左侧为 V1.0 已执行的合规约束，右侧两项短板已在第四部分 V2.0 迭代中完成系统实证")
            elif txt == "当前风控的不足":
                _set_sp_single_text(sp, "V1.0 风控的两处短板")
            elif "结项改进" in txt and "Beta ≥ 0.92" in txt:
                runs = sp.findall(".//a:r", NSMAP)
                if len(runs) >= 2:
                    runs[0].find("a:t", NSMAP).text = "V2.0 实证结论  "
                    runs[1].find("a:t", NSMAP).text = (
                        "残差标签正交 + 申万行业内高凸性倾斜显著奏效（13 年 IR 0.60→1.06，Beta 0.96）；无换手约束硬 Beta≥0.92 反恶化回撤，详见第四部分。"
                    )
                    for r in runs[2:]:
                        r.getparent().remove(r)

    elif idx == 19:
        # Fix top-right KPI "59.3%（+1.21%）" wrapping into subtitle below
        for sp in root.findall(".//p:sp", NSMAP):
            txt = _t(sp).strip()
            if "59.3%（+1.21%）" in txt:
                for rpr in sp.findall(".//a:rPr", NSMAP):
                    rpr.set("sz", "1800")

    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


# ---------------------------------------------------------------------------
# New Part 4 Slides (Slides 25-31)
# ---------------------------------------------------------------------------
def build_slide25_divider(src_s25_bytes: bytes) -> bytes:
    """Clone v4 Slide 25 dark navy divider and update text cleanly."""
    root = etree.fromstring(src_s25_bytes)
    for sp in root.findall(".//p:sp", NSMAP):
        if re.fullmatch(r"\d{2}\s*/\s*28", _t(sp).strip()):
            for t_el in sp.findall(".//a:t", NSMAP):
                if t_el.text and "/ 28" in t_el.text:
                    t_el.text = t_el.text.replace("/ 28", f"/ {TOTAL_SLIDES}")
    for sp in root.findall(".//p:sp", NSMAP):
        txt = _t(sp).strip()
        if "第四部分" in txt:
            _set_sp_single_text(sp, "第四部分  ·  内容比重 20%  ·  结项新增重点")
        elif "模拟交易与" in txt:
            _set_sp_lines(sp, ["模拟交易分析与", "策略完整迭代"])
        elif "用 2026-11-24 收盘数据" in txt:
            _set_sp_single_text(
                sp,
                "先基于 17 个交易日真实行情检验 V1.0 模拟交易闭环与中期三项复盘，再系统展示从 V0 到 V2.0 的五阶段迭代演进与 13 年严谨实证。",
            )
        elif txt == "口径清楚":
            _set_sp_single_text(sp, "模拟交易分析")
        elif txt == "计划 vs 成交":
            _set_sp_single_text(sp, "17 日 · +1.38% 超额")
        elif "区分 11-24 收盘后" in txt:
            _set_sp_single_text(sp, "11-25 开盘建仓至 12-17 净值 1.0848，完成 12-09 双周调仓与三项复盘检验")
        elif txt == "交易合规":
            _set_sp_single_text(sp, "策略系统迭代")
        elif txt == "主板 100 / 科创 200":
            _set_sp_single_text(sp, "V0 → V1.0 → V2.0")
        elif "股票仓位 99.40%" in txt:
            _set_sp_single_text(sp, "13 年 6 项 PIT 审计、残差标签双重正交、Barra 因子 QP 与高凸性消融")
        elif txt == "跟踪复盘":
            _set_sp_single_text(sp, "验证与诚实边界")
        elif txt == "结项三项检验":
            _set_sp_single_text(sp, "IR 1.06 · 超额 +5.0%")
        elif "重仓股收益贡献" in txt:
            _set_sp_single_text(sp, "12/13 年正超额、5 类市场状态全占优、2026 留出与诚实局限披露")
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def build_slide26_paper_overview() -> bytes:
    """Slide 26: 17-day V1.0 paper trading NAV, accounting reconciliation & 12-09 rebalance."""
    sld, spTree, sid = new_content_slide(
        crumb_sub="模拟交易分析（一）：17 日实盘表现与资金对账",
        title="V1.0 模拟盘 17 日收涨 +8.48%，跑赢 H00905 +1.38% 且全期超额为正",
        subtitle="跟踪区间 2026-11-25 至 2026-12-17（17 个交易日）；按冻结 11-24 事前计划与真实未复权行情逐日对账",
        page_num=26,
    )
    # 4 Top KPI cards
    sid = add_kpi_card(spTree, sid, 0.60, 1.76, 2.92, 1.05, "期末总资产 / 累计收益", "1,084.81 万 (+8.48%)", "初始 1,000 万 · 现金 4.21 万", C_NAVY, 17.5)
    sid = add_kpi_card(spTree, sid, 3.67, 1.76, 2.92, 1.05, "相对 H00905 累计超额", "+1.38%（全期为正）", "基准 +7.01% · 峰值 +2.37%", C_CRIMSON, 17.5)
    sid = add_kpi_card(spTree, sid, 6.74, 1.76, 2.92, 1.05, "持仓与风险状态", "423 只 · 仓位 99.6%", "RelDD −1.71% · 17日 Beta 0.92", C_STEEL, 17.5)
    sid = add_kpi_card(spTree, sid, 9.81, 1.76, 2.92, 1.05, "累计税费 / 现金分红", "1.47 万 / +0.54 万", "含 12-09 调仓 · 11 日到账分红", C_GREEN, 17.5)

    # Left hero panel
    add_rect(spTree, sid, 0.60, 2.98, 0.05, 0.22, fill=C_CRIMSON)
    sid += 1
    add_textbox(
        spTree,
        sid,
        0.74,
        2.95,
        7.25,
        0.28,
        [[("17 个交易日净值曲线与逐日累计超额（标示 12-09 双周调仓）", 12.5, C_INK, True, "微软雅黑")]],
    )
    sid += 1
    add_picture(spTree, sid, "rId1", 0.60, 3.28, 7.42, 3.58)
    sid += 1

    # Right top white card: accounting + honest disclosure
    add_rect(spTree, sid, 8.22, 2.98, 4.51, 1.88, fill=C_WHITE, border=C_BORDER)
    sid += 1
    add_rect(spTree, sid, 8.22, 2.98, 4.51, 0.05, fill=C_NAVY)
    sid += 1
    add_textbox(
        spTree,
        sid,
        8.42,
        3.12,
        4.12,
        0.26,
        [[("资金完整对账与诚实口径声明", 12.5, C_NAVY, True, "微软雅黑")]],
    )
    sid += 1
    add_textbox(
        spTree,
        sid,
        8.42,
        3.44,
        4.12,
        1.34,
        [
            [("·  账实精确闭合：", 10.2, C_INK, True, "微软雅黑"), ("股票市值 1,080.60 万 + 现金 4.21 万 = 1,084.81 万，无负现金、无杠杆、0 缺失行情。", 10.2, C_BODY, False, "微软雅黑")],
            [("·  诚实口径披露：", 10.2, C_CRIMSON, True, "微软雅黑"), ("全部 17 日均标记为 ", 10.2, C_BODY, False, "微软雅黑"), ("HISTORICAL_REPLAY", 9.8, C_CRIMSON, True, "Bahnschrift"), ("（基于 11-24 事前冻结计划与冻结模型在真实开/收盘价重放），不等同券商实盘撮合，且 17 日样本尚不足作统计显著检验。", 10.2, C_BODY, False, "微软雅黑")],
        ],
        line_spc=122000,
        space_after_pt=4.0,
    )
    sid += 1

    # Right bottom dark navy card: 12-09 rebalance + live signal IC
    add_rect(spTree, sid, 8.22, 4.98, 4.51, 1.88, fill=C_DARK)
    sid += 1
    add_textbox(
        spTree,
        sid,
        8.42,
        5.12,
        4.12,
        0.26,
        [[("12-09 首次双周调仓与实盘信号检验", 12.5, C_ROSE, True, "微软雅黑")]],
    )
    sid += 1
    add_textbox(
        spTree,
        sid,
        8.42,
        5.44,
        4.12,
        1.34,
        [
            [("·  调仓执行：", 10.2, C_WHITE, True, "微软雅黑"), ("12-08 收盘生成信号，12-09 开盘 ", 10.2, C_SILVER, False, "微软雅黑"), ("373/373 笔 100% 成交", 10.2, C_WHITE, True, "微软雅黑"), ("；买入 263 笔（205.5 万）、卖出 110 笔（191.2 万），兑现已实现盈利 ", 10.2, C_SILVER, False, "微软雅黑"), ("+27.48 万", 10.2, C_ROSE, True, "Bahnschrift"), ("，单边换手 18.4%，费用 4,923 元。", 10.2, C_SILVER, False, "微软雅黑")],
            [("·  信号预测力：", 10.2, C_WHITE, True, "微软雅黑"), ("11-24 信号 10 日 RankIC ", 10.2, C_SILVER, False, "微软雅黑"), ("+7.46%", 10.4, C_ROSE, True, "Bahnschrift"), ("（17 日 +8.53%）；12-08 信号 7 日 RankIC ", 10.2, C_SILVER, False, "微软雅黑"), ("+5.74%", 10.4, C_ROSE, True, "Bahnschrift"), ("，排序延续有效。", 10.2, C_SILVER, False, "微软雅黑")],
        ],
        line_spc=122000,
        space_after_pt=4.0,
    )
    return etree.tostring(sld, xml_declaration=True, encoding="UTF-8", standalone=True)


def build_slide27_paper_checks() -> bytes:
    """Slide 27: Answering Midterm Slide 28's exact 3 final checks (Top-15, Zero-78, Open Slippage)."""
    sld, spTree, sid = new_content_slide(
        crumb_sub="模拟交易分析（二）：中期三项结项复盘检验",
        title="模拟盘复盘：前 15 大重仓均涨 +18.4%，诚实检视 78 只未配股反弹",
        subtitle="逐一回应中期汇报预设的三项结项检验：重仓股盈利贡献、78 只未配股跟踪表现、计划与开盘执行偏差",
        page_num=27,
    )
    # Left hero chart
    add_picture(spTree, sid, "rId1", 0.60, 1.76, 7.30, 5.05)
    sid += 1

    # Right 3 stacked verification cards
    cards = [
        (
            1.76,
            1.68,
            C_CRIMSON,
            "检验一 · 重仓股归因（验证有效）",
            [
                [("前 15 大计划重仓均涨 ", 10.3, C_BODY, False, "微软雅黑"), ("+18.38%", 11.0, C_CRIMSON, True, "Bahnschrift"), ("（14/15 上涨），远超基准 +7.01%。", 10.3, C_BODY, False, "微软雅黑")],
                [("源杰科技（+42.4%，+6.47 万）、长飞光纤（+29.5%，+5.15 万）、光迅科技（+37.1%，+4.16 万）", 10.1, C_INK, True, "微软雅黑"), ("居前；电子与通信合计贡献 +41.1 万（48% 总盈利），验证 2025 重训修正科技低配。", 10.1, C_BODY, False, "微软雅黑")],
            ],
        ),
        (
            3.56,
            1.68,
            C_NAVY,
            "检验二 · 78 只未配股检验（诚实反思）",
            [
                [("11-24 未配 78 只（67 只模型清零 + 11 只整手未配）17 日算术均涨 ", 10.2, C_BODY, False, "微软雅黑"), ("+9.27%", 10.8, C_NAVY, True, "Bahnschrift"), ("，中位数 +5.79%（低于头部重仓）。", 10.2, C_BODY, False, "微软雅黑")],
                [("高均值主因燕东微（+50.2%）、华丰科技（+41.8%）等极少数高 Beta 股暴涨。", 10.1, C_BODY, False, "微软雅黑"), ("结论：", 10.1, C_INK, True, "微软雅黑"), ("本轮反弹超额主要来自头部超配，尾部排雷优势需在下跌/震荡市兑现。", 10.1, C_BODY, False, "微软雅黑")],
            ],
        ),
        (
            5.36,
            1.46,
            C_STEEL,
            "检验三 · 计划与开盘成交偏差审计",
            [
                [("11-25 开盘 422/422 笔零股数偏差全部成交；因当日整体低开均值 ", 10.2, C_BODY, False, "微软雅黑"), ("−1.00%", 10.6, C_STEEL, True, "Bahnschrift"), ("，实投 980.5 万较计划少 13.5 万，现金暂升至 1.89%。", 10.2, C_BODY, False, "微软雅黑")],
                [("12-09 双周调仓（新进 23 / 清仓 22）自动补足仓位至 ", 10.1, C_BODY, False, "微软雅黑"), ("99.61%", 10.6, C_INK, True, "Bahnschrift"), ("，现金降至 0.39%。", 10.1, C_BODY, False, "微软雅黑")],
            ],
        ),
    ]
    for cy, ch, acc, htxt, paras in cards:
        add_rect(spTree, sid, 8.10, cy, 4.63, ch, fill=C_WHITE, border=C_BORDER)
        sid += 1
        add_rect(spTree, sid, 8.10, cy, 0.07, ch, fill=acc)
        sid += 1
        add_textbox(spTree, sid, 8.32, cy + 0.12, 4.28, 0.28, [[(htxt, 12.0, acc, True, "微软雅黑")]])
        sid += 1
        add_textbox(spTree, sid, 8.32, cy + 0.44, 4.28, ch - 0.52, paras, line_spc=120000, space_after_pt=3.5)
        sid += 1

    return etree.tostring(sld, xml_declaration=True, encoding="UTF-8", standalone=True)


def build_slide28_iteration_roadmap() -> bytes:
    """Slide 28: Full V0 -> V2.0 5-stage evolution, TS-T02 6 PIT fixes & TS-T03 factor/ablation."""
    sld, spTree, sid = new_content_slide(
        crumb_sub="策略迭代（一）：从初版到 V2.0 的五阶段完整演进",
        title="从 V0 到 V2.0：先做数据审计与因子解构，再升级组合风控",
        subtitle="不盲目堆叠网络复杂度；每一阶段严格控制单一变量，所有改进均经长周期与消融验证",
        page_num=28,
    )

    # Top 5-stage horizontal evolution strip
    stages = [
        ("阶段 0", "V0 早期原型", "Top50 集中等权", "超额 +0.71% · DD −22.9%", C_STONE, C_INK),
        ("阶段 1", "V1.0 中期基线", "TS-CSNet + Soft-Tilt", "9y IR 0.19 · Beta 0.84", C_STEEL, C_NAVY),
        ("阶段 2", "TS-T02 审计修复", "6 项 PIT 修正 + 13y 扩展", "9y B-Clean IR 0.20 (验证)", C_NAVY, C_NAVY),
        ("阶段 3", "TS-T03 因子解构", "15 因子检验 + F0–F6 消融", "13y IR 0.60 · 冻结 F0", C_NAVY, C_NAVY),
        ("阶段 4", "V2.0 最终定型", "残差正交 + 高凸性倾斜", "13y IR 1.06 · 超额 +5.0%", C_CRIMSON, C_CRIMSON),
    ]
    sw = 2.25
    sgap = 0.22
    sx0 = 0.60
    for i, (tag, name, desc, metric, bar_c, txt_c) in enumerate(stages):
        sx = sx0 + i * (sw + sgap)
        is_last = i == 4
        add_rect(
            spTree,
            sid,
            sx,
            1.74,
            sw,
            1.20,
            fill=C_DARK if is_last else C_WHITE,
            border=None if is_last else C_BORDER,
        )
        sid += 1
        add_rect(spTree, sid, sx, 1.74, sw, 0.05, fill=bar_c)
        sid += 1
        add_textbox(
            spTree,
            sid,
            sx + 0.12,
            1.84,
            sw - 0.22,
            0.22,
            [[(f"{tag}  ·  {name}", 9.8, C_ROSE if is_last else txt_c, True, "微软雅黑")]],
        )
        sid += 1
        add_textbox(
            spTree,
            sid,
            sx + 0.12,
            2.12,
            sw - 0.22,
            0.32,
            [[(desc, 10.2, C_WHITE if is_last else C_INK, True, "微软雅黑")]],
        )
        sid += 1
        add_textbox(
            spTree,
            sid,
            sx + 0.12,
            2.54,
            sw - 0.22,
            0.30,
            [[(metric, 9.4, C_SILVER if is_last else C_MUTED, False, "微软雅黑")]],
        )
        sid += 1
        if i < 4:
            add_textbox(
                spTree,
                sid,
                sx + sw,
                2.16,
                sgap,
                0.35,
                [[("→", 13.5, C_MUTED, True, "Bahnschrift")]],
                align="c",
            )
            sid += 1

    # Bottom-left chart
    add_picture(spTree, sid, "rId1", 0.60, 3.12, 7.25, 3.72)
    sid += 1

    # Bottom-right 2 cards: TS-T02 & TS-T03
    add_rect(spTree, sid, 8.05, 3.12, 4.68, 1.80, fill=C_WHITE, border=C_BORDER)
    sid += 1
    add_rect(spTree, sid, 8.05, 3.12, 0.06, 1.80, fill=C_NAVY)
    sid += 1
    add_textbox(
        spTree,
        sid,
        8.26,
        3.22,
        4.34,
        0.26,
        [[("TS-T02：数据扩展至 13 年 + 6 项 PIT 严谨修复", 11.8, C_NAVY, True, "微软雅黑")]],
    )
    sid += 1
    add_textbox(
        spTree,
        sid,
        8.26,
        3.53,
        4.34,
        1.32,
        [
            [("·  数据扩至 ", 9.9, C_INK, True, "微软雅黑"), ("2009–2025", 10.0, C_NAVY, True, "Bahnschrift"), ("（4,130 交易日、1,681 历史股、H00905 100%、申万 PIT 98.99%），正式样本外 ", 9.9, C_BODY, False, "微软雅黑"), ("2013–2025 共 13 年", 9.9, C_INK, True, "微软雅黑"), ("。", 9.9, C_BODY, False, "微软雅黑")],
            [("·  修复 6 项隐患：", 9.9, C_INK, True, "微软雅黑"), ("分离截面注意力掩码与标签掩码、去开盘成交量前视、严格 < 隔离、历史板块涨跌停、锁仓重缩放。", 9.9, C_BODY, False, "微软雅黑")],
            [("·  共同 9 年 B-Clean（IR 0.202 vs 原 0.19）证实中期结论非 Bug 虚高。", 9.9, C_MUTED, False, "微软雅黑")],
        ],
        line_spc=118000,
        space_after_pt=2.5,
    )
    sid += 1

    add_rect(spTree, sid, 8.05, 5.04, 4.68, 1.80, fill=C_WHITE, border=C_BORDER)
    sid += 1
    add_rect(spTree, sid, 8.05, 5.04, 0.06, 1.80, fill=C_STEEL)
    sid += 1
    add_textbox(
        spTree,
        sid,
        8.26,
        5.14,
        4.34,
        0.26,
        [[("TS-T03：15 因子解构与第一刀（残差标签重训）", 11.8, C_NAVY, True, "微软雅黑")]],
    )
    sid += 1
    add_textbox(
        spTree,
        sid,
        8.26,
        5.45,
        4.34,
        1.32,
        [
            [("·  因子溯源：", 9.9, C_INK, True, "微软雅黑"), ("15 因子+行业解释得分方差 ", 9.9, C_BODY, False, "微软雅黑"), ("76.05%", 10.0, C_NAVY, True, "Bahnschrift"), ("，正交残差仍有 2.63% RankIC（t=7.53）；F6 删弱因子在 DEV 退步，冻结 14 维特征。", 9.9, C_BODY, False, "微软雅黑")],
            [("·  残差标签重训（1A）：", 9.9, C_CRIMSON, True, "微软雅黑"), ("将训练标签替换为剥离行业+市值+波动率+Beta 后的残差收益，13 年 ICIR ", 9.9, C_BODY, False, "微软雅黑"), ("2.99→3.28", 10.0, C_CRIMSON, True, "Bahnschrift"), ("，仅换标签即推升 P2 IR ", 9.9, C_BODY, False, "微软雅黑"), ("0.83→0.92", 10.0, C_CRIMSON, True, "Bahnschrift"), ("。", 9.9, C_BODY, False, "微软雅黑")],
        ],
        line_spc=118000,
        space_after_pt=2.5,
    )
    return etree.tostring(sld, xml_declaration=True, encoding="UTF-8", standalone=True)


def build_slide29_portfolio_ablation() -> bytes:
    """Slide 29: TS-T04 27 portfolio ablations, Brinson attribution & falsified hypotheses."""
    sld, spTree, sid = new_content_slide(
        crumb_sub="策略迭代（二）：双重正交、高凸性与 Barra 因子 QP 消融",
        title="双刀组合消融：残差标签+高凸性 IR 破 1.0，超越 Barra QP",
        subtitle="全部方案严格按预注册 DEV（2013–2021）选型：系统对比行业内标准化、风格正交、Barra 结构化因子 QP 与高凸性指数倾斜",
        page_num=29,
    )
    add_picture(spTree, sid, "rId1", 0.60, 1.76, 7.30, 5.05)
    sid += 1

    # Right top white card: Winning V2.0 Upgraded Champion
    add_rect(spTree, sid, 8.10, 1.76, 4.63, 2.52, fill=C_WHITE, border=C_BORDER)
    sid += 1
    add_rect(spTree, sid, 8.10, 1.76, 4.63, 0.05, fill=C_CRIMSON)
    sid += 1
    add_textbox(
        spTree,
        sid,
        8.30,
        1.90,
        4.26,
        0.28,
        [[("V2.0 最终定型：残差正交 + 高凸性指数倾斜", 12.2, C_CRIMSON, True, "微软雅黑")]],
    )
    sid += 1
    add_textbox(
        spTree,
        sid,
        8.30,
        2.23,
        4.26,
        1.96,
        [
            [("① 第一刀（双重正交）：", 10.1, C_INK, True, "微软雅黑"), ("残差标签训练（剥离行业/市值/波动/Beta）+ 行业内温和 35% Beta/Vol 信号正交，根治熊市低波过拟合。", 10.1, C_BODY, False, "微软雅黑")],
            [("② 第二刀（高凸性映射）：", 10.1, C_INK, True, "微软雅黑"), ("尾部 50% 清零 + 指数超配（封顶 6x，行业偏离≤1.5%），持股收敛至 246 只，Active Share 扩至 52%。", 10.1, C_BODY, False, "微软雅黑")],
            [("③ 质变效果：", 10.1, C_CRIMSON, True, "微软雅黑"), ("DEV IR ", 10.1, C_BODY, False, "微软雅黑"), ("1.05→1.64", 10.3, C_CRIMSON, True, "Bahnschrift"), ("，13 年 IR ", 10.1, C_BODY, False, "微软雅黑"), ("0.60→1.06", 10.3, C_CRIMSON, True, "Bahnschrift"), ("，净超额 ", 10.1, C_BODY, False, "微软雅黑"), ("+5.00%", 10.3, C_CRIMSON, True, "Bahnschrift"), ("，电子由 −33bp 拖累翻正为 +2.8bp。", 10.1, C_BODY, False, "微软雅黑")],
        ],
        line_spc=119000,
        space_after_pt=3.8,
    )
    sid += 1

    # Right bottom dark navy card: Barra QP & falsified hypotheses
    add_rect(spTree, sid, 8.10, 4.42, 4.63, 2.39, fill=C_DARK)
    sid += 1
    add_textbox(
        spTree,
        sid,
        8.30,
        4.56,
        4.26,
        0.28,
        [[("对照复盘：Barra 因子 QP 与两项否定假设", 12.0, C_ROSE, True, "微软雅黑")]],
    )
    sid += 1
    add_textbox(
        spTree,
        sid,
        8.30,
        4.90,
        4.26,
        1.82,
        [
            [("·  Barra 结构化 QP（Σ=BFBᵀ+D）：", 10.0, C_WHITE, True, "微软雅黑"), ("成功治愈样本协方差回撤失控（13 年 RelDD 压至 ", 10.0, C_SILVER, False, "微软雅黑"), ("−7.18%", 10.1, C_ROSE, True, "Bahnschrift"), ("，Beta 0.98），但集中度偏高（171 股）致 DEV IR 最优 ", 10.0, C_SILVER, False, "微软雅黑"), ("1.16 < 1.64", 10.1, C_ROSE, True, "Bahnschrift"), ("。", 10.0, C_SILVER, False, "微软雅黑")],
            [("·  否定硬 Beta 与 100% 强正交：", 10.0, C_WHITE, True, "微软雅黑"), ("无换手约束硬 Beta（P4）换手翻倍至 5.5–7.3x、回撤 −16.5%；100% 事后强正交误伤有效低波 Alpha（超额掉 1.1pp），故取温和 35%。", 10.0, C_SILVER, False, "微软雅黑")],
        ],
        line_spc=119000,
        space_after_pt=4.5,
    )
    return etree.tostring(sld, xml_declaration=True, encoding="UTF-8", standalone=True)


def build_slide30_validation() -> bytes:
    """Slide 30: TS-T05 13y validation, 5/5 regimes, 2026 untouched holdout & statistical robustness."""
    sld, spTree, sid = new_content_slide(
        crumb_sub="策略迭代（三）：13 年长周期、市场状态与 2026 留出验证",
        title="V2.0 全面验证：13 年 IR 1.06、12/13 年跑赢，5 类市场状态全占优",
        subtitle="TS-T05 全谱系检验：年化净超额 +5.00%、2025 亏损腰斩至 −4.99%、HAC t=3.86 与 0–50bp 成本压力测试",
        page_num=30,
    )
    sid = add_kpi_card(spTree, sid, 0.60, 1.74, 2.92, 1.04, "13 年净超额 / 信息比率 IR", "+5.00% / 1.06", "12/13 年跑赢 · DEV IR 1.64", C_CRIMSON, 18.0)
    sid = add_kpi_card(spTree, sid, 3.67, 1.74, 2.92, 1.04, "相对回撤 / 事后 Beta", "−10.48% / 0.96", "2025 亏损 −10.64% → −4.99%", C_NAVY, 18.0)
    sid = add_kpi_card(spTree, sid, 6.74, 1.74, 2.92, 1.04, "2026 未接触留出（01..11-23）", "+11.4% / IR 0.75", "残差模型 IC 8.1% · 稳定跑赢", C_GREEN, 17.5)
    sid = add_kpi_card(spTree, sid, 9.81, 1.74, 2.92, 1.04, "显著性与 20bp 压力测试", "HAC t = 3.86", "p=0.0001 · 20bp 超额 +4.26% IR 0.90", C_STEEL, 18.0)

    # Full-width 2-panel hero chart
    add_picture(spTree, sid, "rId1", 0.60, 2.94, 12.13, 3.62)
    sid += 1

    # Bottom concise takeaway strip
    add_rect(spTree, sid, 0.60, 6.62, 12.13, 0.30, fill=C_WHITE, border=C_BORDER)
    sid += 1
    add_textbox(
        spTree,
        sid,
        0.74,
        6.66,
        11.88,
        0.22,
        [
            [
                ("稳健性与换手权衡：", 9.8, C_CRIMSON, True, "微软雅黑"),
                ("N=60 次试错后 Deflated IR 胜率仍达 93.1%；上涨日捕捉率 94.6% > 下跌日 90.3%；年化换手 6.48x 在 20–30bp 仍领先旧版（30bp IR 0.60），极端 50bp 回落至 +0.29%。", 9.8, C_BODY, False, "微软雅黑"),
            ]
        ],
    )
    return etree.tostring(sld, xml_declaration=True, encoding="UTF-8", standalone=True)


def build_slide31_summary(src_s28_bytes: bytes) -> bytes:
    """Clone v4 Slide 28's 3-column summary + dark closing banner and fill with final conclusions."""
    root = etree.fromstring(src_s28_bytes)
    # Global text replacements
    for sp in root.findall(".//p:sp", NSMAP):
        sp_txt = _t(sp).strip()
        if re.fullmatch(r"\d{2}\s*/\s*28", sp_txt):
            runs = sp.findall(".//a:t", NSMAP)
            for t_el in runs:
                if t_el.text is None:
                    continue
                if t_el.text.strip() == "28":
                    t_el.text = t_el.text.replace("28", "31")
                elif "/ 28" in t_el.text:
                    t_el.text = t_el.text.replace("/ 28", f"/ {TOTAL_SLIDES}")
    for t_el in root.findall(".//a:t", NSMAP):
        if t_el.text is None:
            continue
        if "中期汇报" in t_el.text:
            t_el.text = t_el.text.replace("中期汇报", "结项汇报")
        if t_el.text.strip() == "04 模拟交易":
            t_el.text = "04 模拟迭代"
        if t_el.text.strip() == "模拟交易":
            t_el.text = "模拟迭代"
        if "模拟跟踪计划与研究总结" in t_el.text:
            t_el.text = t_el.text.replace("模拟跟踪计划与研究总结", "结项总结与研究边界")

    replacements = {
        "总结与下一步：守住实证边界，做好模拟跟踪和风控升级": "结项总结：数据与风控驱动策略跃升，守住量化实证边界",
        "已验证的结论、模拟跟踪安排、结项待验证的改进": "从 V0 原型到 V1.0 模拟闭环，再到 V2.0 13 年严谨迭代的完整收官",
        # Card 1
        "01  已验证的结论": "01  结项核心成果",
        "有回测数据支撑": "模拟闭环与 V2.0 迭代双验证",
        "融合模型稳定优于基线": "V1.0 模拟盘闭环运行 17 日",
        "9 年样本外 RankIC +7.63%（ICIR 2.37，胜率 70.5%）；扣费年化净超额 +1.66%，换手 2.69x。": "11-25 至 12-17 净值 1.0848（+8.48%），跑赢基准 +1.38%；12-09 调仓 373 笔全成。",
        "超额来源清楚": "V2.0 组合风控带来质变",
        "行业内选股 +2.36%/年，2017–2024 年连续为正；清零约 83 只尾部股贡献约 59% 毛超额。": "13 年 6 项审计后，残差正交+高凸性将超额提至 +5.00%、IR 0.60→1.06（12/13 年胜）。",
        "优势环境明确，成本承受力较好": "显著性与跨周期留出全面过关",
        "下跌市 +8.08%、震荡市 +2.01%；单边 30bp 成本下净超额仍为正。": "HAC t=3.86，5 类市场状态全占优，2026 留出 +11.4%，20bp 压力 IR 0.90。",
        # Card 2
        "02  模拟跟踪与结项复盘": "02  否定假设与诚实边界",
        "2026-11-25 开盘起记录": "不回避失败实验与数据限制",
        "重仓归因": "果断舍弃低效/过度复杂方案",
        "长飞光纤、源杰科技等前 15 大超配股的实际盈亏贡献。": "F6 删因子、硬 Beta≥0.92、100% 强正交及 Barra QP 均在 DEV 逊于简洁高凸性，坚守简约。",
        "清零检验": "明确换手成本与风格边界",
        "78 只清零股之后的实际涨跌，检验剔除是否有效。": "高凸性换手升至 6.48x（极端 50bp 显著衰减）；2025 单边科技急涨仍有 −4.99% 回撤。",
        "偏差审计": "如实披露数据与样本局限",
        "计划与开盘成交的滑点、现金占用，以及模拟期 Brinson 归因。": "缺官方历史指数权重、PIT 财报公告时间戳与 L2 盘口；17 日模拟为历史重放且样本尚短。",
        # Card 3
        "03  结项改进方向": "03  工程交付与后续衔接",
        "待验证的假设": "可复现、可扩展的规范工程",
        "问题": "代码、文档与 39 项测试完备",
        "2025 年单边上涨中跑输 10.16%，结项阶段升级组合风控。": "TS-T01A 至 T05 全流程脚本、分阶段研究报告与 39/39 单元测试已完整归档至 GitHub。",
        "申万行业内标准化倾斜": "V2.0 具备零摩擦实盘接入条件",
        "超配和清零在各一级行业内部完成，避免单一行业大幅低配。": "无需外部求解器，纯 CPU 毫秒级完成决策，复用 V1.0 数据流与申万 PIT 行业表即可运行。",
        "组合 Beta 下限 0.92": "双账户并行开展前向对照",
        "保留下跌市的防守能力，检验能否缩小急涨阶段的相对回撤。": "冻结保护 V1.0 模拟账户，下一阶段在独立目录并行启动 V2.0 影子模拟，持续积累实盘证据。",
        # Bottom banner
        "完整报告与 422 只建仓清单已归档": "完整结项报告、39 项测试与 GitHub 仓库已同步归档",
    }

    for sp in root.findall(".//p:sp", NSMAP):
        txt = _t(sp).strip()
        if txt in replacements:
            _set_sp_single_text(sp, replacements[txt])

    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def build_final_pptx() -> None:
    assert SRC_PPTX.exists(), f"Source PPTX not found: {SRC_PPTX}"
    new_charts = {
        "image24.png": FIG_DIR / "f01_paper_nav_excess.png",
        "image25.png": FIG_DIR / "f02_paper_attribution_checks.png",
        "image26.png": FIG_DIR / "f03_v2_iteration_progression.png",
        "image27.png": FIG_DIR / "f04_v2_portfolio_brinson.png",
        "image28.png": FIG_DIR / "f05_v2_13y_regimes_holdout.png",
    }
    for name, fp in new_charts.items():
        assert fp.exists(), f"Missing chart: {fp}"

    with zipfile.ZipFile(SRC_PPTX, "r") as zin:
        src_files = {info.filename: zin.read(info.filename) for info in zin.infolist() if not info.is_dir()}

    out_files = dict(src_files)

    # 1. Patch Slides 1..24 surgically
    for i in range(1, 25):
        key = f"ppt/slides/slide{i}.xml"
        out_files[key] = patch_existing_slide(i, src_files[key])

    # 2. Build Part 4 Slides 25..31
    out_files["ppt/slides/slide25.xml"] = build_slide25_divider(src_files["ppt/slides/slide25.xml"])
    out_files["ppt/slides/_rels/slide25.xml.rels"] = make_slide_rels(None)

    out_files["ppt/slides/slide26.xml"] = build_slide26_paper_overview()
    out_files["ppt/slides/_rels/slide26.xml.rels"] = make_slide_rels("image24.png")

    out_files["ppt/slides/slide27.xml"] = build_slide27_paper_checks()
    out_files["ppt/slides/_rels/slide27.xml.rels"] = make_slide_rels("image25.png")

    out_files["ppt/slides/slide28.xml"] = build_slide28_iteration_roadmap()
    out_files["ppt/slides/_rels/slide28.xml.rels"] = make_slide_rels("image26.png")

    out_files["ppt/slides/slide29.xml"] = build_slide29_portfolio_ablation()
    out_files["ppt/slides/_rels/slide29.xml.rels"] = make_slide_rels("image27.png")

    out_files["ppt/slides/slide30.xml"] = build_slide30_validation()
    out_files["ppt/slides/_rels/slide30.xml.rels"] = make_slide_rels("image28.png")

    out_files["ppt/slides/slide31.xml"] = build_slide31_summary(src_files["ppt/slides/slide28.xml"])
    out_files["ppt/slides/_rels/slide31.xml.rels"] = make_slide_rels(None)

    # 3. Embed 5 new PNG charts
    for img_name, fp in new_charts.items():
        out_files[f"ppt/media/{img_name}"] = fp.read_bytes()

    # 4. Update ppt/presentation.xml (append slide29..31 to sldIdLst)
    prs_root = etree.fromstring(src_files["ppt/presentation.xml"])
    sld_lst = prs_root.find(f"{{{NS_P}}}sldIdLst")
    extra_slides = [(284, "rId35", "slides/slide29.xml"), (285, "rId36", "slides/slide30.xml"), (286, "rId37", "slides/slide31.xml")]
    for sid_val, rid_val, _ in extra_slides:
        etree.SubElement(sld_lst, f"{{{NS_P}}}sldId", id=str(sid_val), **{f"{{{NS_R}}}id": rid_val})
    out_files["ppt/presentation.xml"] = etree.tostring(prs_root, xml_declaration=True, encoding="UTF-8", standalone=True)

    # 5. Update ppt/_rels/presentation.xml.rels
    rels_root = etree.fromstring(src_files["ppt/_rels/presentation.xml.rels"])
    for _, rid_val, target in extra_slides:
        etree.SubElement(
            rels_root,
            f"{{{NS_REL}}}Relationship",
            Id=rid_val,
            Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide",
            Target=target,
        )
    out_files["ppt/_rels/presentation.xml.rels"] = etree.tostring(rels_root, xml_declaration=True, encoding="UTF-8", standalone=True)

    # 6. Update [Content_Types].xml
    ct_root = etree.fromstring(src_files["[Content_Types].xml"])
    for s_num in (29, 30, 31):
        etree.SubElement(
            ct_root,
            f"{{{NS_CT}}}Override",
            PartName=f"/ppt/slides/slide{s_num}.xml",
            ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml",
        )
    out_files["[Content_Types].xml"] = etree.tostring(ct_root, xml_declaration=True, encoding="UTF-8", standalone=True)

    # 7. Update docProps/app.xml slide count if present
    if "docProps/app.xml" in out_files:
        app_txt = out_files["docProps/app.xml"].decode("utf-8")
        app_txt = re.sub(r"<Slides>\d+</Slides>", f"<Slides>{TOTAL_SLIDES}</Slides>", app_txt)
        out_files["docProps/app.xml"] = app_txt.encode("utf-8")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_PPTX, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for fname, data in out_files.items():
            zout.writestr(fname, data)

    print(f"Successfully built {OUT_PPTX} ({TOTAL_SLIDES} slides, {OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_final_pptx()
