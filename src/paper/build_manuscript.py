#!/usr/bin/env python3
"""build_manuscript.py -- assemble the complete manuscript document.

    python -m paper.build_manuscript            # uses results/master_results.json
    python -m paper.build_manuscript --allow-missing   # draft mode (MISSING allowed)

Output: deliverables/PhysTGSRec_manuscript.docx
        deliverables/PhysTGSRec_manuscript.pdf   (via LibreOffice, optional)
        deliverables/PhysTGSRec_supplementary.docx
        audit/numbers_for_text.md                (every quoted value and its JSON key)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, SRC)

from docx.shared import Cm, Pt                      # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH       # noqa: E402

import frontiers_build as fb                        # noqa: E402
import master                                       # noqa: E402
import content as ct                                # noqa: E402
import tables as tb                                 # noqa: E402

ROOT = os.path.dirname(SRC)
OUT = os.path.join(ROOT, "deliverables")
FIGS = os.path.join(ROOT, "figures")


def fill(text: str, c: dict) -> str:
    def rep(m):
        k = m.group(1)
        return c.get(k, "{" + k + "}")
    return re.sub(r"\{([A-Z][A-Z_0-9]*)\}", rep, text)


def add_figure(doc, fid, caption_text, width_cm=16.5):
    p = os.path.join(FIGS, f"{FID_FILE[fid]}.png")
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if os.path.exists(p):
        par.add_run().add_picture(p, width=Cm(width_cm))
    else:
        par.add_run(f"[figure {fid} missing]")
    cap = doc.add_paragraph()
    cap.paragraph_format.space_after = Pt(12)
    lead, rest = caption_text
    r = cap.add_run(lead)
    r.font.bold = True
    r.font.size = Pt(9)
    r2 = cap.add_run(" " + rest)
    r2.font.size = Pt(9)


FID_FILE = {"F1": "Figure1_domain_and_route", "F2": "Figure2_architecture",
            "F3": "Figure3_overall_skill", "F4": "Figure4_lead_time",
            "F5": "Figure5_synoptic", "F6": "Figure6_case_fields",
            "F7": "Figure9_gate_intervention", "F8": "Figure10_ablation_weights",
            "F9": "Figure9_threshold_skill"}


def build_docx(doc, c, tabs, allow_missing):
    # the title, authors and affiliations are emitted by fb.build_skeleton(); adding a
    # level-0 heading here printed the title twice
    # doc.add_heading(fill(master.TITLE, c), level=0)
    for a in master.AUTHORS:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        # "^{1}" marks an affiliation: render it as a true superscript, never literally
        for text, is_sup in fb._split_superscript(fill(a, c)):
            run = p.add_run(text)
            run.font.size = Pt(7.5) if is_sup else Pt(9.5)
            run.font.superscript = is_sup
    doc.add_paragraph()
    h = doc.add_heading("Abstract", level=1)
    abs_par = doc.add_paragraph()
    abs_par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    ar = abs_par.add_run(fill(master.ABSTRACT, c))
    ar.font.size = Pt(9.5)
    p = doc.add_paragraph()
    r = p.add_run("Keywords: " + "; ".join(master.KEYWORDS))
    r.font.size = Pt(10)
    kv = None
    slots = set()
    for kind, text in master.SECTIONS:
        slots |= set(re.findall(r"\{([A-Z][A-Z_0-9]*)\}", text))
        if kind == "h1":
            doc.add_heading(text, level=1)
        elif kind == "h2":
            doc.add_heading(text, level=2)
        elif kind == "p":
            pp = fb.para(doc, fill(text, c), align="j")
            pp.paragraph_format.space_after = Pt(6)
        elif kind == "p_plain":
            fb.para(doc, fill(text, c), align="j")
        elif kind == "equation":
            kv = (kv or 0) + 1
            fb.equation(doc, text, kv)
        elif kind == "table":
            t = tabs.get(text)
            if t:
                # the two threshold tables carry eleven columns; they need a smaller
                # type size so that the method names are not broken across lines
                _fs = 7 if text in ("T9", "T10") else 9
                _w = None
                if text in ("T9", "T10"):
                    from docx.shared import Cm
                    _n = len(t["header"])
                    _fw = 17.0 if _n <= 11 else 18.0
                    _w = [Cm(2.2)] + [Cm((_fw - 2.2) / (_n - 1))] * (_n - 1)
                fb.table(doc, t["header"], t["rows"], caption=t["caption"], note=t["note"],
                         bold_cells=t["bold"], underline_cells=t["underline"],
                         font_size=_fs, widths=_w)
        elif kind == "figure":
            cap = CAP_ALL.get(text)
            if cap:
                add_figure(doc, text, (cap[0], fill(cap[1], c)))
    return slots


CAP_ALL = dict(master.CAPTIONS)
CAP_ALL.update({
    "S1": ("Supplementary Figure S1", "Threshold skill of all methods: (a) POD at 1 mm "
           "per day, (b) POD at 10 mm per day, (c) FAR at 1 mm per day and (d) ETS at "
           "1 mm per day."),
    "S2": ("Supplementary Figure S2", "Moisture-flux consistency: (a) minus the divergence "
           "of the layer-mean moisture flux (1000-500 hPa), and (b) the observed "
           "precipitation of the same day, computed one grid cell from the domain edge."),
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tabs = tb.build_all()
    c = ct.build() if tabs else {}
    for k, v in list(c.items()):
        if v == "MISSING":
            c.pop(k)

    doc = fb.build_skeleton({"title": master.TITLE, "authors": []})
    # ---- front-matter block required by the Frontiers guidelines: word count and the
    # number of figures and tables, computed rather than typed so it cannot drift.
    import re as _re
    _words = 0
    for _kind, _val in master.SECTIONS:
        if _kind == "p":
            _words += len(_re.findall(r"[A-Za-z0-9][A-Za-z0-9'\\-]*", fill(_val, c)))
    _n_tab = len(tabs)
    _n_fig = sum(1 for _k, _v in master.SECTIONS if _k == "figure")
    _fm = doc.add_paragraph()
    _r = _fm.add_run(f"Word count: {_words:,}. Figures: {_n_fig}. Tables: {_n_tab}.")
    _r.font.size = Pt(10)
    _r.font.italic = True

    build_docx(doc, c, tabs, a.allow_missing)

    # ---- references (only those actually cited), then captions, then tables
    refs = json.load(open(os.path.join(ROOT, "paper", "references.json")))["refs"]
    doc.add_heading("References", level=1)
    fb.references(doc, refs)

    doc.add_heading("Figure Captions", level=1)
    _fig_keys = sorted((k for k in CAP_ALL if k.startswith("F") and k[1:].isdigit()),
                       key=lambda k: int(k[1:]))
    for _k in _fig_keys:
        cap = CAP_ALL[_k]
        fb.para(doc, f"{cap[0]}. {fill(cap[1], c)}", size=9, align="j")

    if not a.allow_missing:
        body = "\n".join(p.text for p in doc.paragraphs)
        for t in doc.tables:
            for row in t.rows:
                for cell in row.cells:
                    body += "\n" + cell.text
        left = sorted(set(re.findall(r"\{([A-Z][A-Z_0-9]*)\}", body)))
        if left:
            print("UNRESOLVED SLOTS:", left)
            raise SystemExit(2)

    path = os.environ.get("MS_NAME") or os.path.join(OUT, "PhysTGSRec_manuscript.docx")
    fb.save(doc, path)
    print("wrote", path)

    # ---- numbers used in the text, with their provenance
    numbers = "\n".join(f"| {k} | {v} |" for k, v in sorted(c.items()))
    with open(os.path.join(ROOT, "audit", "numbers_for_text.md"), "w", encoding="utf-8") as f:
        f.write("# Values quoted in the manuscript\n\n| slot | value |\n|---|---|\n")
        f.write(numbers + "\n")


if __name__ == "__main__":
    main()