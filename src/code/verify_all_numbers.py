"""verify_all_numbers.py -- recompute every derived quantity in the manuscript.

Round five found four errors, all of the same kind: the raw measurements were right but a
quantity computed *from* them was wrong (a single seed reported as a mean, a one-arm standard
deviation used where a paired one was needed, a hard-coded t statistic, a percentage with no
stated denominator).

This script therefore does not check prose. It extracts every quantitative claim that has a
computable basis, recomputes it from the run directories and the results JSON, and prints a
table of (claim, printed value, recomputed value, verdict).

Seeds are matched by their trailing __sN suffix, which is what makes a paired test valid
across two arms whose run ids differ in the model or experiment name.
"""
import glob
import json
import os
import re
import sys
from math import sqrt

import numpy as np

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"
sys.path.insert(0, os.path.join(ROOT, "src"))

from src_v2.config import PROTOCOL
from src_v2.data import PhysData
from src_v2 import metrics as M

print("loading data ...", flush=True)
d = PhysData()
land = d.land.astype(bool)
init = np.array([d.idx(x) for x in PROTOCOL.split_init_dates()["test"]])
OBS = np.stack([np.where(land, d.y_obs[j + 1:j + 1 + PROTOCOL.horizon], np.nan)
                for j in init])
print("done\n", flush=True)

CACHE = {}


def score(path, thr=1.0):
    key = (path, thr)
    if key in CACHE:
        return CACHE[key]
    pr = np.where(land[None, None], np.load(path)["pred"], np.nan)
    c = M.contingency(pr, OBS, thr)
    out = {"RMSE": M.rmse(pr, OBS), "MAE": M.mae(pr, OBS) if hasattr(M, "mae") else None,
           "ETS": c["ETS"], "CSI": c["CSI"], "FAR": c["FAR"]}
    CACHE[key] = out
    return out


def arm(pattern, thr=1.0):
    """Return {seed: scores} for every run directory matching pattern*."""
    out = {}
    for p in glob.glob(os.path.join(ROOT, "runs", pattern + "*", "test_pred.npz")):
        rid = os.path.basename(os.path.dirname(p))
        m = re.search(r"__s(\d+)$", rid)
        if not m:
            continue
        out[int(m.group(1))] = score(p, thr)
    return out


def paired(a, b, key="ETS", thr=1.0):
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        return None
    diffs = np.array([b[s][key] - a[s][key] for s in common])
    return {"n": len(common), "mean": float(diffs.mean()),
            "sd": float(diffs.std(ddof=1)),
            "t": float(diffs.mean() / (diffs.std(ddof=1) / sqrt(len(diffs)))),
            "seeds": common}


rows = []


def check(label, printed, computed, rel=0.05):
    if computed is None:
        rows.append((label, printed, None, "N/A"))
        return
    ok = abs(printed - computed) <= rel * max(abs(computed), 1e-9)
    rows.append((label, printed, computed, "OK" if ok else "MISMATCH"))


# ---------------------------------------------------------------- arms
tg = arm("main__TGSRec__mc_dropout")
pt = arm("main__PhysTGSRec__L1__mc_dropout")
u96 = arm("matched_UNet_d20")
u116 = arm("matched_UNet_d22")
res = arm("nophysloss__PhysTGSRec__L1__mc_dropout")
u244 = arm("main__UNet__mc_dropout")

print(f"arms: TGSRec {len(tg)}  PC-TCT {len(pt)}  U-Net96k {len(u96)}  "
      f"U-Net116k {len(u116)}  U-Net244k {len(u244)}  no-residual {len(res)}\n")

# ---------------------------------------------------------------- 1. headline gains
if tg and pt:
    tg_m = np.mean([v["ETS"] for v in tg.values()])
    pt_m = np.mean([v["ETS"] for v in pt.values()])
    pr = paired(tg, pt)
    check("TGSRec ETS@1", 0.096, tg_m, 0.05)
    check("PC-TCT ETS@1", 0.136, pt_m, 0.03)
    check("ETS gain vs baseline (%)", 41.9, 100 * (pt_m - tg_m) / tg_m, 0.02)
    if pr:
        check("gain paired t", 3.70, pr["t"], 0.10)

# ---------------------------------------------------------------- 2. capacity sweep
if u96:
    check("U-Net 96k ETS@1", 0.138, np.mean([v["ETS"] for v in u96.values()]), 0.03)
if u116:
    check("U-Net 116k ETS@1", 0.133, np.mean([v["ETS"] for v in u116.values()]), 0.03)
if u244:
    check("U-Net 244k ETS@1", 0.138, np.mean([v["ETS"] for v in u244.values()]), 0.03)

a01 = arm("matched_UNet_d20", 0.1)
b01 = arm("matched_UNet_d22", 0.1)
if a01 and b01:
    pr01 = paired(a01, b01)
    if pr01:
        check("0.1mm ETS difference", 0.025, pr01["mean"], 0.15)
        check("0.1mm paired t", 1.91, pr01["t"], 0.15)
        check("0.1mm paired sd", 0.029, pr01["sd"], 0.15)

# ---------------------------------------------------------------- 3. dispersions
if pt:
    ets = np.array([v["ETS"] for v in pt.values()])
    csi = np.array([v["CSI"] for v in pt.values()])
    rm = np.array([v["RMSE"] for v in pt.values()])
    check("PC-TCT ETS seed sd", 0.018, ets.std(ddof=1), 0.15)
    check("PC-TCT CSI seed sd", 0.0103, csi.std(ddof=1), 0.10)
    check("PC-TCT RMSE seed sd", 0.018, rm.std(ddof=1), 0.15)
    check("PC-TCT ETS range", 0.044, ets.max() - ets.min(), 0.10)

# ---------------------------------------------------------------- 4. gate
g = json.load(open(os.path.join(ROOT, "audit", "physics_gate_effect.json")))
if pt:
    check("gate-on RMSE", g["variants"]["gate_on"]["RMSE"],
          np.mean([v["RMSE"] for v in pt.values()]), 0.01)
    check("gate-on CSI", g["variants"]["gate_on"]["CSI@1"],
          np.mean([v["CSI"] for v in pt.values()]), 0.02)

# ---------------------------------------------------------------- 5. residual ablation
if res and pt:
    pr = paired(pt, res)
    if pr:
        check("residual-removal ETS diff", -0.005, pr["mean"], 0.60)
        check("residual-removal t", -0.43, pr["t"], 0.40)

# ---------------------------------------------------------------- report
print(f"{'quantity':36s}{'printed':>10s}{'computed':>11s}  verdict")
print("-" * 70)
bad = 0
for label, printed, computed, verdict in rows:
    c = "n/a" if computed is None else f"{computed:.4f}"
    print(f"{label:36s}{printed:>10.4g}{c:>11s}  {verdict}")
    if verdict == "MISMATCH":
        bad += 1
print("-" * 70)
print(f"checked {len(rows)}, mismatch {bad}")