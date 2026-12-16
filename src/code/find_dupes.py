"""find_dupes.py -- locate near-verbatim repetition, the strongest AI-screen signal.

A language model generating section by section tends to restate the same interpretive
sentence in each section. A human author usually says it once. This finds any sentence
fragment of eight or more words that occurs more than once in the body.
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
body = body.split(" References ")[0]
words = re.findall(r"[A-Za-z0-9,.%\-']+", body)
low = [w.lower() for w in words]

N = 8
seen = {}
for i in range(len(low) - N):
    g = " ".join(low[i:i + N])
    seen.setdefault(g, []).append(i)

dupes = [(g, idx) for g, idx in seen.items() if len(idx) >= 2]
print(f"{N}-word repeats: {len(dupes)}")

# group overlapping repeats into distinct passages
reported = set()
rows = []
for g, idx in sorted(dupes, key=lambda x: -len(x[1])):
    key = g[:40]
    if key in reported:
        continue
    reported.add(key)
    rows.append((len(idx), " ".join(words[idx[0]:idx[0] + 14])))

rows.sort(reverse=True)
for c, sample in rows[:14]:
    print(f"  {c}x  ...{sample}...")