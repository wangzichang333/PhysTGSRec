"""run_ablations.py -- finish the ablation and weighting matrices.

Runs are skipped when test_pred.npz already exists, so this is resumable: restarting
it only recomputes what is missing. Two workers at a time keep the GPU inside its
memory limit (four concurrent workers produced a CUDA error earlier).
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"
SRC = os.path.join(ROOT, "src")
RUNS = os.path.join(ROOT, "runs")

env = dict(os.environ, PHYS_DEVICE="cuda", PYTHONPATH=SRC,
           OMP_NUM_THREADS="4", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
           PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")

SEEDS = (0, 1, 2, 3, 4)
jobs = []
for lv in (0, 2, 3, 4):
    for s in SEEDS:
        jobs.append(("abl", f"abl__PhysTGSRec__L{lv}__mc_dropout__s{s}",
                     ["--exp", "abl", "--model", "PhysTGSRec", "--seed", str(s),
                      "--scheme", "mc_dropout", "--level", str(lv)]))
for sch in ("fixed_0.1", "linear_warmup", "kendall", "physloss_only"):
    for s in SEEDS:
        jobs.append(("abw", f"abw__PhysTGSRec__L1__{sch}__s{s}",
                     ["--exp", "abw", "--model", "PhysTGSRec", "--seed", str(s),
                      "--scheme", sch, "--level", "1"]))

todo = [j for j in jobs if not os.path.exists(os.path.join(RUNS, j[1], "test_pred.npz"))]
print(f"{len(jobs)} jobs, {len(todo)} missing", flush=True)


def run(job):
    _, rid, args = job
    log = open(os.path.join(ROOT, "logs", f"{rid}.out"), "w")
    rc = subprocess.call([sys.executable, "-m", "src_v2.train"] + args, cwd=SRC,
                         env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f"done {rid} rc={rc}", flush=True)
    return rc


with ThreadPoolExecutor(max_workers=2) as ex:
    list(ex.map(run, todo))
print("ALL DONE", flush=True)