"""threshold_analysis.py -- threshold-stratified verification (seed-wise scoring).

Scoring convention
------------------
Each seed is scored separately and the scores are averaged, rather than averaging the
five prediction fields and scoring once. Averaging predictions before scoring destroys
the information that the categorical scores depend on: a model that predicts a very small
positive value almost everywhere has a wet fraction of 1.000 after averaging, even though
individual seeds do produce dry cells, and its equitable threat score at 0.1 mm/day
collapses to zero. Evaluating each member and averaging the scores is the standard
treatment for an ensemble, and it is what the numbers in the manuscript now use.

Outputs
  results/threshold_table.json   per threshold, per method: mean score over seeds + sd
  results/threshold_dm.json      per threshold: paired DM test of this study vs each rival
"""
import json
import os
from collections import defaultdict
from math import erfc, sqrt

import numpy as np

from src_v2.config import PROTOCOL, ROOT
from src_v2.data import PhysData
from src_v2 import metrics as M

THRESHOLDS = [0.1, 1.0, 5.0, 10.0, 25.0]
SCORES = ["ETS", "HSS", "CSI", "POD", "FAR", "FREQ", "OBS_FREQ", "BIAS_SCORE"]
HIGHER = {"ETS", "HSS", "CSI", "POD"}


def dm_test(d, h=1):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 8:
        return np.nan, np.nan
    mean = d.mean()
    var = np.var(d, ddof=1) / n
    if h > 1:
        for k in range(1, h):
            cov = np.cov(d[:-k], d[k:])[0, 1] / n
            var += 2 * (1 - k / h) * cov
    if var <= 0:
        return np.nan, np.nan
    stat = mean / np.sqrt(var)
    return stat, erfc(abs(stat) / sqrt(2))


def main():
    data = PhysData()
    land = data.land.astype(bool)
    te = PROTOCOL.split_init_dates()["test"]
    init = np.array([data.idx(d) for d in te])
    OBS = np.stack([np.where(land, data.y_obs[j + 1:j + 1 + PROTOCOL.horizon], np.nan)
                    for j in init])

    master = json.load(open(os.path.join(ROOT, "results", "master_results.json")))

    # method -> list of per-seed prediction arrays
    members = {}
    for meth, v in master["main"].items():
        arrs = []
        for rid in v["RMSE"]["run_ids"]:
            p = os.path.join(ROOT, "runs", rid, "test_pred.npz")
            if not os.path.exists(p):
                continue
            arrs.append(np.where(land[None, None], np.load(p)["pred"], np.nan))
        if arrs:
            members[meth] = arrs

    order = list(members)
    table = {}
    for thr in THRESHOLDS:
        rows = {}
        for meth, arrs in members.items():
            per = defaultdict(list)
            for a in arrs:
                c = M.contingency(a, OBS, thr)
                for s in SCORES:
                    v = c.get(s, np.nan)
                    if v is not None and np.isfinite(v):
                        per[s].append(float(v))
            if not per.get("CSI"):
                continue
            rows[meth] = {f"{s}": float(np.mean(per[s])) for s in per}
            rows[meth]["sd_CSI"] = float(np.std(per["CSI"], ddof=1)) if len(per["CSI"]) > 1 else 0.0
            rows[meth]["n_seeds"] = len(per["CSI"])
        for s in SCORES:
            vals = {m: rows[m].get(s) for m in rows}
            valid = {m: v for m, v in vals.items() if v is not None and np.isfinite(v)}
            ranked = sorted(valid, key=lambda m: -valid[m] if s in HIGHER else valid[m])
            for i, m in enumerate(ranked, 1):
                rows[m][f"rank_{s}"] = i
        table[f"{thr}"] = rows

    json.dump({"thresholds": THRESHOLDS, "scores": SCORES,
               "scoring": "per-seed scores averaged over seeds",
               "results": table},
              open(os.path.join(ROOT, "results", "threshold_table.json"), "w"), indent=2)

    print("CSI by threshold (per-seed mean):")
    print(f"{'thr':>5s} " + " ".join(f"{m[:10]:>10s}" for m in order))
    for thr in THRESHOLDS:
        line = f"{thr:5.1f} "
        for m in order:
            v = table[f"{thr}"].get(m, {}).get("CSI")
            line += f" {v:10.3f}" if v is not None else " " * 11
        print(line)

    print()
    print("ETS by threshold (per-seed mean):")
    print(f"{'thr':>5s} " + " ".join(f"{m[:10]:>10s}" for m in order))
    for thr in THRESHOLDS:
        line = f"{thr:5.1f} "
        for m in order:
            v = table[f"{thr}"].get(m, {}).get("ETS")
            line += f" {v:10.3f}" if v is not None else " " * 11
        print(line)

    # ---- paired DM on the per-date Brier score of the exceedance event
    dm = {}
    for thr in THRESHOLDS:
        rec = {}
        for meth, arrs in members.items():
            b = []
            for i in range(len(te)):
                probs = [1.0 / (1.0 + np.exp(-(a[i] - thr) / 0.5)) for a in arrs]
                prob = np.mean(np.stack(probs), axis=0)
                ev = (OBS[i] >= thr).astype(float)
                msk = np.isfinite(OBS[i]) & np.isfinite(prob)
                b.append(float(np.mean((prob[msk] - ev[msk]) ** 2)) if msk.any() else np.nan)
            rec[meth] = np.array(b)
        dm[f"{thr}"] = {}
        for rival in order:
            if rival == "PhysTGSRec":
                continue
            stat, p = dm_test(rec["PhysTGSRec"] - rec[rival])
            dm[f"{thr}"][rival] = {
                "stat": None if np.isnan(stat) else float(stat),
                "p": None if np.isnan(p) else float(p),
                "brier_pt": float(np.nanmean(rec["PhysTGSRec"])),
                "brier_rival": float(np.nanmean(rec[rival])),
            }
    json.dump(dm, open(os.path.join(ROOT, "results", "threshold_dm.json"), "w"), indent=2)

    print()
    print("Paired DM vs this study (negative dBrier = this study better)")
    for thr in THRESHOLDS:
        print(f"  thr {thr}")
        for rival, d in sorted(dm[f"{thr}"].items(),
                               key=lambda kv: kv[1]["brier_rival"]):
            dd = d["brier_pt"] - d["brier_rival"]
            p = d["p"]
            star = "" if p is None else ("***" if p < 0.001 else "**" if p < 0.01
                                         else "*" if p < 0.05 else "")
            print(f"    {rival:18s} {dd:+.4f}{star}")


if __name__ == "__main__":
    main()