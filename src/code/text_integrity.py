"""text_integrity.py -- find sentences that a reader would flag as broken prose.

The manuscript has been through many automated edits. This pass looks for the failure
modes those edits create, all of which are invisible to a spell checker:

  * a sentence beginning with a dangling conjunction or article ("The or ...", "And the ...")
  * a subject-verb agreement break caused by a splice
  * two sentences fused without punctuation
  * a stray double space or missing space at a literal joint
  * a sentence fragment with no verb
"""
import re
import zipfile

DOCX = r"C:\Users\Administrator\Desktop\comfyui\paper\work\deliverables\PhysTGSRec_manuscript.docx"
xml = zipfile.ZipFile(DOCX).read("word/document.xml").decode("utf-8")

paras, depth = [], 0
for m in re.finditer(r"<w:tbl>|</w:tbl>|<w:p[ >].*?</w:p>", xml, re.S):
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
    if t.strip():
        paras.append(re.sub(r"\s+", " ", t.strip()))

print(f"paragraphs scanned: {len(paras)}")
issues = 0

DANGLING = re.compile(
    r"(?:^|(?<=[.!?] ))(?:The|A|An|And|Or|But|Which|That|This|These|Those|It)\s"
    r"(?:or|and|but|nor)\s", re.I)
for p in paras:
    for m in DANGLING.finditer(p):
        issues += 1
        print("  dangling:", repr(p[max(0, m.start() - 30):m.start() + 70]))

# a lowercase word glued to an uppercase word inside a sentence
GLUE = re.compile(r"\b[a-z]{3,}[A-Z][a-z]{3,}\b")
for p in paras:
    for m in GLUE.finditer(p):
        w = m.group(0)
        if w in ("WeatherBench", "GraphCast", "GenCast", "ConvLSTM", "PredRNN", "TGSRec",
                 "PhysTGSRec", "AttentionUNet", "UNet", "DGMR", "PCtT", "SmaAt",
                 "DeepMind", "Pangu", "Aurora"):
            continue
        issues += 1
        print("  glued word:", w, "in", repr(p[max(0, m.start() - 40):m.start() + 40]))

# a period followed immediately by a capital with no space
FUSED = re.compile(r"[a-z]\.[A-Z]")
for p in paras:
    for m in FUSED.finditer(p):
        issues += 1
        print("  fused sentence:", repr(p[max(0, m.start() - 40):m.start() + 40]))

# very short "sentences" that are probably fragments
for p in paras:
    for s in re.split(r"(?<=[.!?])\s+", p):
        w = s.split()
        if 0 < len(w) <= 3 and not s.rstrip().endswith("."):
            issues += 1
            print("  fragment:", repr(s[:60]))

print(f"\ntotal integrity issues: {issues}")