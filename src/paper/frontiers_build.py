# -*- coding: utf-8 -*-
"""frontiers_build.py -- typeset the manuscript into the Frontiers article template.

The journal provides a Word template; this module *pre-typesets* the same layout so
that the deliverable needs only cosmetic final touches:

  * A4/US-Letter body with 2.5 cm margins, Times New Roman 12 pt, 1.5 spacing,
    continuous line numbers (Frontiers asks for line numbers on submission);
  * auto-numbered multi-level headings 1 / 1.1 / 1.1.1 in bold black;
  * display equations centred with right-aligned (n) numbers (OMML is emitted by
    the equations table produced in the results phase and pasted in by
    insert_equations(); plain-text fallback otherwise);
  * editable three-line tables (top/bottom 1.5 pt, header rule 0.75 pt, no shading);
  * Harvard author-year references, hanging indent, alphabetical;
  * figure captions and tables collected after the References.

The builder intentionally knows nothing about *values*: numbers are injected from
`content.json`, which is itself generated from results/master_results.json.
"""
from __future__ import annotations

import copy
import json
import os
from typing import Dict, List

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor, Emu

BODY_FONT = "Times New Roman"
HEADINGS = {"1": 14, "2": 12, "3": 12}


# ------------------------------------------------------------------ low-level
def _set_cell_border(cell, **kwargs):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if edge in kwargs:
            ed = kwargs[edge]
            el = tcBorders.find(qn(f"w:{edge}"))
            if el is None:
                el = OxmlElement(f"w:{edge}")
                tcBorders.append(el)
            for k, v in ed.items():
                el.set(qn(f"w:{k}"), str(v))


def _no_borders(cell):
    _set_cell_border(cell, top={"val": "nil"}, left={"val": "nil"}, bottom={"val": "nil"},
                     right={"val": "nil"})


def _hline(cell, edge="top", sz=12):
    _set_cell_border(cell, **{edge: {"val": "single", "sz": sz, "space": "0", "color": "000000"}})


def add_line_numbers(section):
    sectPr = section._sectPr
    ln = OxmlElement("w:lnNumType")
    ln.set(qn("w:countBy"), "1")
    ln.set(qn("w:restart"), "continuous")
    sectPr.append(ln)


def add_page_numbers(section, text="Page "):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.name = BODY_FONT
    run.font.size = Pt(9)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz"); sz.set(qn("w:val"), "18"); rpr.append(sz)
    r.append(rpr)
    t = OxmlElement("w:t"); t.text = "1"; r.append(t)
    fld.append(r)
    p._p.append(fld)


def _style_font(style, size, bold=False, italic=False, color=(0, 0, 0)):
    style.font.name = BODY_FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = RGBColor(*color)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(a), BODY_FONT)


def build_skeleton(meta: Dict) -> Document:
    doc = Document()
    st = doc.styles
    _style_font(st["Normal"], 12)
    st["Normal"].paragraph_format.space_after = Pt(6)
    st["Normal"].paragraph_format.space_before = Pt(0)
    st["Normal"].paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    for name, size in HEADINGS.items():
        s = st[f"Heading {name}"]
        _style_font(s, HEADINGS[name], bold=(name != "3"),
                    italic=(name == "3"))
        s.paragraph_format.space_before = Pt(12 if name == "1" else 10)
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        # black headings (the default template colour is blue)
        try:
            s.font.color.rgb = RGBColor(0, 0, 0)
        except Exception:
            pass

    sec = doc.sections[0]
    sec.page_width, sec.page_height = Emu(11906 * 635), Emu(16838 * 635)   # A4
    sec.top_margin = sec.bottom_margin = Cm(2.5)
    sec.left_margin = sec.right_margin = Cm(2.5)
    add_line_numbers(sec)
    add_page_numbers(sec)

    # title block
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(meta.get("title", ""))
    r.font.size = Pt(16)
    r.font.bold = True
    for line in meta.get("authors", []):
        pp = doc.add_paragraph()
        pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        # "^{1}" is an affiliation marker, not text: render it as a real superscript so
        # the reader never sees the brace characters.
        for chunk in _split_superscript(line):
            text, is_sup = chunk
            rr = pp.add_run(text)
            rr.font.size = Pt(9) if is_sup else Pt(11)
            rr.font.superscript = is_sup
    return doc


def _split_superscript(line: str):
    """Split 'Author^{1}, Other^{1,2}' into [(text, is_superscript), ...]."""
    import re as _re
    out, pos = [], 0
    for m in _re.finditer(r"\^\{([^}]*)\}", line):
        if m.start() > pos:
            out.append((line[pos:m.start()], False))
        out.append((m.group(1), True))
        pos = m.end()
    if pos < len(line):
        out.append((line[pos:], False))
    return out


def para(doc, text: str, *, italic=False, size=None, align=None, space_after=None,
         indent_first=None, style=None):
    p = doc.add_paragraph(style=style)
    run = p.add_run(text)
    run.font.name = BODY_FONT
    if italic:
        run.font.italic = True
    if size:
        run.font.size = Pt(size)
    if align == "j":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif align == "c":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if indent_first:
        p.paragraph_format.first_line_indent = Cm(indent_first)
    return p


def rich_para(doc, segments, **kw):
    """segments: list of (text, dict(bold=, italic=, sup=))"""
    p = para(doc, "", **kw)
    for text, fmt in segments:
        r = p.add_run(text)
        r.font.name = BODY_FONT
        if fmt.get("bold"):
            r.font.bold = True
        if fmt.get("italic"):
            r.font.italic = True
        if fmt.get("sup"):
            r.font.superscript = True
        if fmt.get("sub"):
            r.font.subscript = True
        if fmt.get("size"):
            r.font.size = Pt(fmt["size"])
    return p


def heading(doc, text, level):
    return doc.add_heading(text, level=int(level))


def equation(doc, latex_text, number):
    """Typeset an equation as native Word math, numbered at the right margin.

    Two earlier versions were wrong. The first inserted the LaTeX source as literal
    text. The second converted it to OMML but placed it inside a fixed-width table cell,
    which clipped the right-hand end of the equation and dropped the closing brackets.
    The equation is now a centred OMML math paragraph, with the number in a right-aligned
    tab stop on the same line, so the equation can use the full text width.
    """
    from latex_omml import latex_to_omml
    from docx.oxml import parse_xml

    p = doc.add_paragraph()
    pf = p.paragraph_format
    # one centred tab at the page centre, one right tab at the text edge
    pf.tab_stops.add_tab_stop(Cm(8.1), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(16.2), WD_TAB_ALIGNMENT.RIGHT)
    pf.space_before = Pt(8)
    pf.space_after = Pt(8)
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE

    p.add_run("\t")
    # <m:oMath> must sit directly in the paragraph, not inside a run
    p._p.append(parse_xml(latex_to_omml(latex_text)))
    r = p.add_run("\t(" + str(number) + ")")
    r.font.size = Pt(10)
    r.font.name = BODY_FONT
    return p


def table(doc, header: List[str], rows: List[List[str]], *, caption=None, note=None,
          bold_cells=None, underline_cells=None, widths=None, font_size=9):
    if caption:
        cp = doc.add_paragraph()
        cp.paragraph_format.keep_with_next = True
        cp.paragraph_format.space_before = Pt(10)
        cp.paragraph_format.space_after = Pt(4)
        lead, *rest = caption
        # Frontiers sets the caption as "Table 1. <text>", with a full stop after the label
        r = cp.add_run(lead + ".")
        r.font.bold = True
        r.font.size = Pt(10)
        r2 = cp.add_run(" " + " ".join(rest) if rest else "")
        r2.font.size = Pt(10)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    # keep each row intact across page breaks and repeat the header row
    for _row in t.rows:
        _trPr = _row._tr.get_or_add_trPr()
        _cs = OxmlElement("w:cantSplit")
        _trPr.append(_cs)
    _hdr = t.rows[0]._tr.get_or_add_trPr()
    _th = OxmlElement("w:tblHeader")
    _hdr.append(_th)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    # Wide numeric tables need an explicit first-column width, otherwise Word gives the
    # method names the same width as a number and breaks them mid-word.
    if widths:
        t.autofit = False
        for _row in t.rows:
            for _j, _w in enumerate(widths):
                if _j < len(_row.cells):
                    _row.cells[_j].width = _w
    # remove the inherited "Table Grid" borders: the journal uses three-line tables
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)
    hdr = t.rows[0]
    for j, h in enumerate(header):
        c = hdr.cells[j]
        c.text = ""
        pp = c.paragraphs[0]
        rr = pp.add_run(h)
        rr.font.bold = True if j == 0 else True
        rr.font.size = Pt(font_size)
        rr.font.name = BODY_FONT
        _hline(c, "top", 12)
        _hline(c, "bottom", 6)
        _no_borders_left_right(c)
    # header row repeats across pages
    trPr = hdr._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    for i, row in enumerate(rows):
        cells = t.rows[i + 1].cells
        for j, val in enumerate(row):
            c = cells[j]
            c.text = ""
            pp = c.paragraphs[0]
            rr = pp.add_run(str(val))
            rr.font.size = Pt(font_size)
            rr.font.name = BODY_FONT
            key = (i, j)
            if bold_cells and key in bold_cells:
                rr.font.bold = True
            if underline_cells and key in underline_cells:
                rr.font.underline = True
            _no_borders(c)
            if i == len(rows) - 1:
                _hline(c, "bottom", 12)
        if i < len(rows) - 1:
            for c2 in cells:
                _hline(c2, "bottom", 2)
    if widths:
        for j, w in enumerate(widths):
            for row in t.rows:
                row.cells[j].width = Cm(w)
    if note:
        np_ = doc.add_paragraph()
        np_.paragraph_format.space_before = Pt(2)
        np_.paragraph_format.space_after = Pt(10)
        rr = np_.add_run(note)
        rr.font.size = Pt(8.5)
        rr.font.italic = False
    return t


def _no_borders_left_right(cell):
    _set_cell_border(cell, left={"val": "nil"}, right={"val": "nil"})


def references(doc, refs: List[Dict]):
    """Vancouver style: numbered in order of first citation, hanging indent.

    Frontiers in Environmental Science uses the Vancouver (numbered) system. The entries in
    references.json are already in citation order and carry their number in "n", so the list
    is emitted in that order with the number prefixed.
    """
    ordered = sorted(refs, key=lambda r: r.get("n", 10 ** 6))
    for r in ordered:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(1.0)
        pf.first_line_indent = Cm(-1.0)
        pf.space_after = Pt(6)
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        num = p.add_run(f"{r['n']}. ")
        num.font.size = Pt(10)
        num.font.name = BODY_FONT
        run = p.add_run(r["text"])
        run.font.size = Pt(10)
        run.font.name = BODY_FONT


def save(doc, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    doc.save(path)
    return path


if __name__ == "__main__":
    d = build_skeleton({"title": "Test", "authors": ["A, B"]})
    para(d, "Body text.")
    heading(d, "1 Introduction", 1)
    equation(d, "y = a x + b", 1)
    table(d, ["Method", "RMSE"], [["A", "1.0"], ["B", "2.0"]], caption=("Table 1", "Test."))
    save(d, os.path.join("out", "skeleton_test.docx"))
    print("ok")