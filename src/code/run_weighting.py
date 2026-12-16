"""run_weighting.py -- the loss-weighting comparison, one seed set at a time.

Only s0-s2 of each scheme are needed: the schemes differ in the physics weight, and
a paired comparison across schemes on identical seeds is what Table 8 reports. Runs
whose test_pred.npz already exists are skipped.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"
SRC = os.path.join(ROOT, "src")
RUNS = os.path.join(ROOT, "runs")
env = dict(os.environ, PHYS_DEVICE="cuda", PYTHONPATH=SRC, OMP_NUM_THREADS="4",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
           PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")

SCHEMES = ["fixed_0.1", "linear_warmup", "kendall", "physloss_only"]
jobs = []
for sch in SCHEMES:
    for s in (0, 1, 2):
        rid = f"abw__PhysTGSRec__L1__{sch}__s{s}"
        jobs.append((rid, ["--exp", "abw", "--model", "PhysTGSRec", "--seed", str(s),
                           "--scheme", sch, "--level", "1"]))

todo = [j for j in jobs if not os.path.exists(os.path.join(RUNS, j[0], "test_pred.npz"))]
print(f"{len(jobs)} jobs, {len(todo)} missing", flush=True)


def run(job):
    rid, args = job
    log = open(os.path.join(ROOT, "logs", f"{rid}.out"), "w")
    rc = subprocess.call([sys.executable, "-m", "src_v2.train"] + args, cwd=SRC, env=env,
                         stdout=log, stderr=subprocess.STDOUT)
    print(f"done {rid} rc={rc}", flush=True)


with ThreadPoolExecutor(max_workers=1) as ex:
    list(ex.map(run, todo))
print("ALL DONE", flush=True)