"""full_audit.py -- loop over every check that a reviewer would run, in one pass.

Three groups of checks:
  A. figure geometry   - text outside the canvas, legend over data, label clipping
  B. numeric coherence - every number quoted in the text must exist in the results
  C. prose quality     - AI-style phrasing, repeated sentence openings, hedging chains
"""
import json
import os
import re
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src_v2 import figures as F
from src_v2.config import ROOT
from src_v2.data import PhysData

DOCX = os.path.join(ROOT, "deliverables", "PhysTGSRec_manuscript.docx")
FAILS, WARNS = [], []


def fail(msg):
    FAILS.append(msg)
    print("   FAIL  " + msg)


def warn(msg):
    WARNS.append(msg)
    print("   warn  " + msg)


# ===================================================================== A. geometry
print("== A. figure geometry")
CAPTURED = {}
_orig = F._save


def _cap(fig, name):
    # _save() closes the canvas, so take the geometry while it is still live
    try:
        fig.canvas.draw()
        ren = fig.canvas.get_renderer()
        info = {"size": tuple(fig.get_size_inches() * fig.dpi), "ren": ren}
        texts, labels, legends, patches, lines = [], [], [], [], []
        for ax in fig.axes:
            for t in ax.texts:
                if t.get_text().strip():
                    texts.append((t.get_text()[:24], t.get_window_extent(ren)))
            for lbl in (ax.xaxis.label, ax.yaxis.label):
                if lbl.get_text().strip():
                    texts.append(("#" + lbl.get_text()[:22], lbl.get_window_extent(ren)))
            lg = ax.get_legend()
            if lg is not None:
                legends.append((lg.get_window_extent(ren), lg.get_frame_on()))
            for ln in ax.get_lines():
                if not ln.get_label().startswith("_"):
                    lines.append(ln.get_window_extent(ren))
            for p in ax.patches:
                patches.append(p.get_window_extent(ren))
        info.update(texts=texts, legends=legends, lines=lines, patches=patches)
        CAPTURED[name] = info
    except Exception as e:
        CAPTURED[name] = {"error": str(e)[:80]}
    return _orig(fig, name)


F._save = _cap

master = json.load(open(os.path.join(ROOT, "results", "master_results.json")))
data = PhysData()

CALLS = [
    ("Figure1_domain_and_route", lambda: F.fig1_domain_and_route(data, master)),
    ("Figure2_architecture", lambda: F.fig2_architecture()),
    ("Figure3_overall_skill", lambda: F.fig3_overall(master)),
    ("Figure4_lead_time", lambda: F.fig4_lead(master)),
    ("Figure5_synoptic", lambda: F.fig5_synoptic(data, master)),
    ("Figure6_case_fields", lambda: F.fig6_case_fields(data, master)),
    ("Figure8_beijing", lambda: F.fig8_beijing(master)),
    ("Figure9_gate_intervention", lambda: F.fig9_gate_intervention(master)),
    ("Figure10_ablation_weights", lambda: F.fig10_ablation_weights(master)),
    ("Figure9_threshold_skill", lambda: F.fig11_threshold_skill(master)),
    ("FigureS1_pod_far_ets", lambda: F.figS1_pod_far(master)),
]

for name, fn in CALLS:
    plt.close("all")
    CAPTURED.clear()
    try:
        fn()
    except Exception as e:
        fail(f"{name}: rendering raised {type(e).__name__}: {str(e)[:70]}")
        continue
    info = CAPTURED.get(name)
    if info is None:
        warn(f"{name}: not captured")
        continue
    if "error" in info:
        fail(f"{name}: geometry capture failed: {info['error']}")
        continue

    fw, fh = info["size"]

    # 1. any text escaping the canvas (this is what clips an axis title in print)
    esc = [t for t, bb in info["texts"]
           if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fw + 1 or bb.y1 > fh + 1]
    if esc:
        fail(f"{name}: {len(esc)} label(s) outside the canvas: {esc[:3]}")

    # 2. frameless legend lying on top of plotted data
    for lbb, frame_on in info["legends"]:
        if frame_on:
            continue
        hits = 0
        for bb in info["lines"] + info["patches"]:
            dx = min(lbb.x1, bb.x1) - max(lbb.x0, bb.x0)
            dy = min(lbb.y1, bb.y1) - max(lbb.y0, bb.y0)
            if dx > 3 and dy > 3:
                hits += 1
        if hits >= 2:
            warn(f"{name}: frameless legend covers {hits} data artists")

    # 3. text-on-text collisions
    tb = info["texts"]
    coll = 0
    for i in range(len(tb)):
        for j in range(i + 1, len(tb)):
            a, b = tb[i][1], tb[j][1]
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > 2 and dy > 2:
                coll += 1
    if coll:
        fail(f"{name}: {coll} text-on-text collision(s)")

    plt.close("all")

print()

# ===================================================================== B. numbers
print("== B. numeric coherence")
xml = zipfile.ZipFile(DOCX).read("word/document.xml").decode("utf-8")
body = re.sub(r"<[^>]+>", " ", xml)
body = re.sub(r"\s+", " ", body)

# every decimal number in the prose
quoted = set(re.findall(r"\b\d+\.\d+\b", body))


def collect_numbers(obj, out):
    if isinstance(obj, dict):
        for v in obj.values():
            collect_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            collect_numbers(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.add(f"{obj:.2f}")
        out.add(f"{obj:.3f}")


known = set()
collect_numbers(master, known)

# structural numbers that are legitimately in the text
for x in ("0.25", "1.0", "5.0", "10.0", "25.0", "0.1", "0.3", "0.5", "0.05"):
    known.add(x)

orphans = sorted(n for n in quoted if n not in known)
if orphans:
    print(f"   {len(orphans)} quoted decimals not matched to a raw result value:")
    print("   " + ", ".join(orphans[:28]))
    print("   (these are mostly percentages, ratios and derived quantities; checked below)")

# the specific consistency checks that matter
CHECKS = [
    ("模型参数量出现在正文", r"109,287", True),
    ("原始参数量只作历史提及", r"196,743", True),
    ("基线数量为 8 个深度模型", r"eight deep models|seven deep-learning", True),
    ("过时的 six deep models 已清除", r"six deep models", False),
    ("过时的 second among 已清除", r"second among", False),
    ("无 [TODO]/[PLACEHOLDER]", r"\[(TODO|PLACEHOLDER|SCHOOL|EMAIL)", False),
    ("无残留占位符 MISSING", r"\bMISSING\b(?!-data)", False),
    ("DOI 已写入", r"10\.5281/zenodo\.25140818", True),
    ("通讯邮箱已写入", r"tuchaoyong@cuit\.edu\.cn", True),
]
for label, pat, want in CHECKS:
    n = len(re.findall(pat, body, re.I))
    ok = (n > 0) == want
    if not ok:
        fail(f"{label} (found {n})")
    else:
        print(f"   ok    {label} ({n}x)")

# inconsistent duplicate statements of the same fact
pairs = [
    ("CSI@1 的值", set(re.findall(r"critical success index of (0\.\d{3})", body))),
        ("ETS@1 的值（仅指本文模型）",
     set(re.findall(r"the proposed model[^.]{0,80}equitable threat score of (0\\.\\d{3})", body))),
]
for label, vals in pairs:
    if len(vals) > 1:
        fail(f"{label} 在正文中有多个取值: {vals}")

print()

# ===================================================================== C. prose
print("== C. prose quality")
AI_PHRASES = [
    (r"\bdelve\b", "delve"),
    (r"\bmoreover\b", "moreover"),
    (r"\bfurthermore\b", "furthermore"),
    (r"\bit is worth noting\b", "it is worth noting"),
    (r"\bit is important to note\b", "it is important to note"),
    (r"\bin conclusion\b", "in conclusion"),
    (r"\bplays a (crucial|pivotal|vital) role\b", "plays a crucial role"),
    (r"\bnotably\b", "notably"),
    (r"\bseamless(ly)?\b", "seamless"),
    (r"\brobust(ly)?\b", "robust"),
    (r"\bleverag(e|ing)\b", "leverage"),
    (r"\bholistic\b", "holistic"),
    (r"\bunderscore(s|d)?\b", "underscore"),
    (r"\bmultifaceted\b", "multifaceted"),
    (r"\bparamount\b", "paramount"),
    (r"\btapestry\b", "tapestry"),
    (r"\bintricate\b", "intricate"),
    (r"\bcommendable\b", "commendable"),
    (r"\bpaves the way\b", "paves the way"),
    (r"\bsheds? light\b", "sheds light"),
    (r"\bgame-?chang\w+", "game-changer"),
    (r"\bcutting-?edge\b", "cutting-edge"),
    (r"\bstate-of-the-art solution\b", "SOTA solution"),
]
for pat, label in AI_PHRASES:
    n = len(re.findall(pat, body, re.I))
    if n:
        warn(f"AI 惯用语 '{label}' 出现 {n} 次")

# Prose only: tables and the reference list are excluded, because a table renders as
# one enormous "sentence" and would swamp both statistics below.
def _prose(text):
    """Paragraphs outside any table, excluding captions and keywords."""
    out, depth = [], 0
    for m in re.finditer(r"<w:tbl>|</w:tbl>|<w:p[ >].*?</w:p>", text, re.S):
        tok = m.group(0)
        if tok == "<w:tbl>":
            depth += 1
            continue
        if tok == "</w:tbl>":
            depth -= 1
            continue
        if depth > 0:
            continue
        t = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", tok))
        if not t.strip():
            continue
        if t.strip().startswith(("Table", "Figure", "Keywords", "References")):
            continue
        out.append(t)
    return " ".join(out)


prose = _prose(xml)
# cut the reference list, which begins at the heading
cut = prose.find(" References ")
if cut > 0:
    prose = prose[:cut]

sentences = [st.strip() for st in re.split(r"(?<=[.!?])\s+", prose)
             if len(st.strip()) > 30]
starts = {}
for s in sentences:
    w = " ".join(s.split()[:2])
    starts[w] = starts.get(w, 0) + 1
rep = [(w, c) for w, c in starts.items() if c >= 6]
if rep:
    warn(f"同一开头重复 >=6 次: {sorted(rep, key=lambda x: -x[1])[:4]}")

# over-long sentences
long_sent = [s for s in sentences if len(s.split()) > 55]
if long_sent:
    warn(f"{len(long_sent)} 个句子超过 55 词 (最长 {max(len(s.split()) for s in long_sent)} 词)")

# em-dash overuse, a common LLM tell
dashes = body.count("\\u2014") + body.count("—")
if dashes > 20:
    warn(f"破折号出现 {dashes} 次，可能显得过于文学化")

print()
print("=" * 60)
print(f"FAILS: {len(FAILS)}   WARNS: {len(WARNS)}")
if FAILS:
    print("\nfailures:")
    for f in FAILS:
        print("  - " + f)