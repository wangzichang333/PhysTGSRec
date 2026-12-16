"""verify_counts.py -- check every non-metric number: parameters, counts, percentages of
cells, and the input sizes that the protocol quotes.

These are the numbers a reader can check without re-running anything, which is exactly why a
referee checks them first.
"""
import json
import os
import re
import sys

import numpy as np

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"
sys.path.insert(0, os.path.join(ROOT, "src"))

from src_v2.config import PROTOCOL
from src_v2.data import PhysData
from src_v2.models import PhysTGSRec, UNet, AttentionUNet, TGSRec

rows = []


def check(label, printed, computed, rel=0.01):
    ok = computed is not None and abs(printed - computed) <= rel * max(abs(computed), 1e-9)
    rows.append((label, printed, computed, "OK" if ok else "MISMATCH"))


def nparams(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------- parameters
variants = {"full": 196743, "wide_mid": 128839, "lean": 109287,
            "no_deep": 107463, "single_scale": 67431}
for v, printed in variants.items():
    try:
        check(f"PhysTGSRec({v}) params", printed, nparams(PhysTGSRec(variant=v)))
    except Exception as e:
        rows.append((f"PhysTGSRec({v})", printed, None, f"ERR {str(e)[:30]}"))

for name, cls, printed in (("UNet (d=32)", UNet, 244428),
                           ("AttentionUNet", AttentionUNet, 253838),
                           ("TGSRec", TGSRec, 22215)):
    try:
        check(f"{name} params", printed, nparams(cls()))
    except Exception as e:
        rows.append((name, printed, None, f"ERR {str(e)[:30]}"))

# ---------------------------------------------------------------- data statistics
d = PhysData()
land = d.land.astype(bool)
check("land cells", 1791, int(land.sum()))
check("grid size", 50, int(d.lat.size))
check("days in record", 1012, int(d.y_obs.shape[0]))

sp = PROTOCOL.split_init_dates()
check("train start dates", 639, len(sp["train"]))
check("validation start dates", 166, len(sp["val"]))
check("test start dates", 176, len(sp["test"]))
check("horizon (days)", 6, PROTOCOL.horizon)
check("history (days)", 16, PROTOCOL.history)

# cell statistics over the test block
init = np.array([d.idx(x) for x in sp["test"]])
OBS = np.stack([np.where(land, d.y_obs[j + 1:j + 1 + PROTOCOL.horizon], np.nan)
                for j in init])
flat = OBS[np.isfinite(OBS)]
check("test-block dry fraction (%)", 58.7, 100 * (flat == 0).mean(), 0.02)
check("test-block >1 mm fraction (%)", 21.9, 100 * (flat >= 1.0).mean(), 0.03)
check("test-block >5 mm fraction (%)", 8.7, 100 * (flat >= 5.0).mean(), 0.05)
check("test-block >25 mm fraction (%)", 1.1, 100 * (flat > 25.0).mean(), 0.10)
check("test-block mean (mm/day)", 3.00, float(flat.mean()), 0.05)
check("test-block sd (mm/day)", 8.65, float(flat.std(ddof=1)), 0.05)

# ---------------------------------------------------------------- wet fraction
m = json.load(open(os.path.join(ROOT, "results", "threshold_table.json")))["results"]["0.1"]
p = m.get("PhysTGSRec", {})
if "FREQ" in p:
    check("model wet fraction @0.1", 0.521, p["FREQ"], 0.02)
if "OBS_FREQ" in p:
    check("observed wet fraction @0.1", 0.219, p["OBS_FREQ"], 0.03)

# ---------------------------------------------------------------- report
print(f"{'quantity':34s}{'printed':>11s}{'computed':>12s}  verdict")
print("-" * 70)
bad = 0
for label, printed, computed, verdict in rows:
    c = "n/a" if computed is None else f"{computed:.4f}"
    print(f"{label:34s}{printed:>11.4g}{c:>12s}  {verdict}")
    if verdict != "OK":
        bad += 1
print("-" * 70)
print(f"checked {len(rows)}, mismatch {bad}")