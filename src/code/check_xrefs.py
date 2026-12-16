"""check_xrefs.py -- inventory of what the text actually references versus what exists.

Round 3 found that the recent section and table renumbering left dangling pointers. This
script prints, from the built docx, the ground truth:

  * the order the table captions appear in the document
  * every "Section x.y" reference and whether that heading exists
  * every "Table n" and "Figure n" reference and whether that caption exists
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

body = " ".join(paras)

# headings that exist
HEADINGS = sorted(set(re.findall(r"\b([23]\.\d)\s+[A-Z]", body)))
TABLE_CAPS = re.findall(r"Table (\d+) [A-Z]", body)
FIG_CAPS = re.findall(r"Figure (\d+) [A-Z]", body)

print("=" * 70)
print("TABLE CAPTIONS, IN PRINTED ORDER")
print("  ", TABLE_CAPS)
print("  sorted:", sorted(set(TABLE_CAPS), key=int))
print()
print("FIGURE CAPTIONS, IN PRINTED ORDER")
print("  ", FIG_CAPS)
print()

# references
sec_refs = sorted(set(re.findall(r"Section ([23]\.\d)", body)))
tbl_refs = sorted(set(re.findall(r"Table (\d+)\b", body)))
fig_refs = sorted(set(re.findall(r"Figure (\d+)\b", body)))
print("SECTION REFERENCES:", sec_refs)
missing_sec = [s for s in sec_refs if s not in HEADINGS]
print("  dangling:", missing_sec or "none")
print()
print("TABLE REFERENCES:", tbl_refs)
print("  table numbers that exist:", sorted(set(TABLE_CAPS), key=int))
print()
print("FIGURE REFERENCES:", fig_refs)
print("  figure numbers that exist:", sorted(set(FIG_CAPS), key=int))
print()
print("=" * 70)
print("CONTEXT OF EACH SUSPECT REFERENCE")
for pat in ["Section 3.8", "Section 2.4", "Section 3.4", "Section 3.5",
            "Section 3.7", "Figure 7", "Figure 9", "Beijing", "seasonal"]:
    hits = [m.start() for m in re.finditer(re.escape(pat), body)]
    if not hits:
        print(f"\n[{pat}]  none")
        continue
    print(f"\n[{pat}]  {len(hits)} occurrence(s)")
    for h in hits[:3]:
        print("   ...", body[max(0, h - 70):h + 110].replace("\n", " "))