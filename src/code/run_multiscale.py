"""run_multiscale.py -- retrain PC-TCT with the multi-scale path, all five seeds.

The multi-scale branch is part of the model definition (not an experiment flag), so
these runs are the new main PhysTGSRec entries. Old runs are kept under their own
names so the comparison against the previous architecture stays reproducible.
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

jobs = []
for s in range(5):
    rid = f"main__PhysTGSRec__L1__mc_dropout__s{s}"
    jobs.append((rid, ["--exp", "main", "--model", "PhysTGSRec", "--seed", str(s),
                       "--scheme", "mc_dropout", "--level", "1"]))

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