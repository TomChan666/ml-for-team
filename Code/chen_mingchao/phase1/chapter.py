"""【AI 辅助生成｜Codex · GPT-6】06 由同一中文稿生成可编辑的宋体小四数据章节。"""

from datetime import datetime, timezone
from io import BytesIO
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor
from common import CODE, check


def font(obj, size=12, bold=False, color="1A2533"):
    obj.font.name = "宋体"
    obj.font.size = Pt(size)
    obj.font.bold = bold
    obj.font.color.rgb = RGBColor.from_string(color)
    obj._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")


def para(p, text, kind="body"):
    body = kind == "body"
    size = {
        "body": 12,
        "title": 18,
        "heading": 14,
        "author": 10.5,
        "note": 10.5,
        "cap": 11,
        "small": 9,
        "table": 10.5,
        "th": 10.5,
    }[kind]
    strong = kind in ("title", "heading", "th", "cap")
    p.alignment = (
        A.JUSTIFY
        if body
        else A.CENTER if kind in ("title", "author", "cap", "th", "table") else A.LEFT
    )
    fm = p.paragraph_format
    fm.line_spacing = 1.25
    fm.first_line_indent = Pt(24 if body else 0)
    fm.space_before = Pt(4 if strong and kind != "th" else 0)
    fm.space_after = Pt(0 if kind in ("table", "th") else 5)
    fm.keep_with_next = strong and kind != "th"
    fm.widow_control = True
    r = p.add_run(text)
    font(
        r,
        size,
        strong,
        "17374E" if strong else "45596B" if kind in ("note", "small", "author") else "111820",
    )
    return p


def make_table(d, rows):
    width = {6: [3.15, 2.4, 2.45, 2.45, 2.45, 2.6], 4: [7.2, 2.75, 2.8, 2.75], 2: [5, 10.5]}[
        len(rows[0])
    ]
    if len(rows[0]) == 6 and rows[0][0] == "披露时点":
        width = [2.8, 2.55, 2.55, 2.55, 2.55, 2.5]
    t = d.add_table(rows=0, cols=len(width))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for col, w in zip(t.columns, width):
        col.width = Cm(w)
    borders = OxmlElement("w:tblBorders")
    for tag in ("top", "bottom", "left", "right", "insideH", "insideV"):
        b = OxmlElement("w:" + tag)
        b.set(qn("w:val"), "single" if tag in ("top", "bottom") else "nil")
        b.set(qn("w:sz"), "10")
        b.set(qn("w:color"), "203948")
        borders.append(b)
    t._tbl.tblPr.append(borders)
    for i, vals in enumerate(rows):
        check(len(vals) == len(width), "表格列不齐")
        row = t.add_row()
        pr = row._tr.get_or_add_trPr()
        pr.append(OxmlElement("w:cantSplit"))
        if not i:
            pr.append(OxmlElement("w:tblHeader"))
        for j, (c, v) in enumerate(zip(row.cells, vals)):
            c.width = Cm(width[j])
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = para(c.paragraphs[0], v, "table" if i else "th")
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            if i:
                p.alignment = A.LEFT if j == 0 or len(vals) == 2 else A.RIGHT
            if not i:
                line = OxmlElement("w:tcBorders")
                bot = OxmlElement("w:bottom")
                for name, val in [("val", "single"), ("sz", "5"), ("color", "425A67")]:
                    bot.set(qn("w:" + name), val)
                line.append(bot)
                c._tc.get_or_add_tcPr().append(line)


def stable(parts):
    result = BytesIO()
    with ZipFile(result, "w") as z:
        for name, b in sorted(parts.items()):
            h = ZipInfo(name, (2026, 12, 14, 0, 0, 0))
            h.compress_type = ZIP_DEFLATED
            h.create_system = 0
            h.external_attr = 32
            z.writestr(h, b, compresslevel=9)
    return result.getvalue()


def produce():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21)
    sec.page_height = Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.65)
    sec.top_margin = Cm(2.3)
    sec.bottom_margin = Cm(2.2)
    sec.header_distance = sec.footer_distance = Cm(1.25)
    cp = doc.core_properties
    cp.author = "陈铭超 · AI 辅助生成"
    cp.last_modified_by = "AI 辅助生成"
    cp.title = "财报指标与首次风险警示研究 · 数据章节初稿"
    cp.comments = ""
    cp.created = cp.modified = datetime(2026, 12, 14, tzinfo=timezone.utc)
    font(doc.styles["Normal"])
    doc.styles["Normal"].paragraph_format.line_spacing = 1.25
    h = para(
        sec.header.paragraphs[0], "经济金融机器学习　／　财报指标与首次风险警示研究", "small"
    )
    h.alignment = A.RIGHT
    f = para(sec.footer.paragraphs[0], "陈铭超　·　AI 辅助核算　／　待组内验收　　　", "small")
    f.alignment = A.CENTER
    page = OxmlElement("w:fldSimple")
    page.set(qn("w:instr"), "PAGE")
    f._p.append(page)
    source = (CODE / "数据章节初稿.md").read_text("utf8")
    tables = []
    pars = []
    sections = 0
    for chunk in source.strip().split("\n\n"):
        if chunk.startswith("|"):
            rows = [
                list(map(str.strip, line.strip("|").split("|")))
                for line in chunk.splitlines()
                if not re.fullmatch(r"[-:| ]+", line)
            ]
            make_table(doc, rows)
            tables.append(rows)
            continue
        s = chunk.lstrip("# ").strip()
        if chunk.startswith("## "):
            kind = "heading"
            sections += 1
        elif chunk.startswith("# "):
            kind = "title"
        elif s.startswith("陈铭超"):
            kind = "author"
        elif s.startswith(("【AI", "注　", "资料来源")):
            kind = "note"
        elif re.match(r"表 \d", s):
            kind = "cap"
        else:
            kind = "body"
        p = para(doc.add_paragraph(), s, kind)
        if kind == "heading":
            tag = OxmlElement("w:outlineLvl")
            tag.set(qn("w:val"), "0")
            p._p.get_or_add_pPr().append(tag)
            p.paragraph_format.page_break_before = sections > 1
        pars.append((kind, s))
    raw = BytesIO()
    doc.save(raw)
    with ZipFile(raw) as z:
        data = stable({n: z.read(n) for n in z.namelist()})
    out = Document(BytesIO(data))
    check(
        len(tables) == len(out.tables) == sections == 4 and len(out.paragraphs) == len(pars),
        "章节数或段落差异",
    )
    for p, (k, s) in zip(out.paragraphs, pars):
        check(p.text == s, "文稿不一致")
        if k == "body":
            check(
                p.paragraph_format.line_spacing == 1.25
                and p.runs[0].font.name == "宋体"
                and p.runs[0].font.size == Pt(12)
                and p.runs[0]._r.rPr.rFonts.get(qn("w:eastAsia")) == "宋体",
                "正文格式变化",
            )
    for t, expected in zip(out.tables, tables):
        check([[c.text for c in r.cells] for r in t.rows] == expected, "表格内容差异")
    print("章节回读", len(pars), "段", len(tables), "表")
    return data


if __name__ == "__main__":
    produce()
