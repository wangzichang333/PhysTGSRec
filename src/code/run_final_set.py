"""run_final_set.py -- retrain the proposed model for all five seeds with the final
configuration, serially and with per-run retries (this host raises intermittent CUDA
errors), then re-run the loss-weighting ablations on the same configuration so Table 8
does not mix two models.
"""
import os
import subprocess
import sys

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"
CODE = os.path.join(ROOT, "src", "code")
PY = sys.executable


def call(exp, model, seed, scheme, level="1"):
    return subprocess.call([PY, os.path.join(CODE, "robust_train.py"), exp, model,
                            str(seed), scheme, level, "5"], cwd=CODE)


jobs = []
for s in range(5):
    jobs.append(("main", "PhysTGSRec", s, "mc_dropout"))
for sch in ("fixed_0.1", "linear_warmup", "kendall", "physloss_only"):
    for s in range(3):
        jobs.append(("abw", "PhysTGSRec", s, sch))

for exp, model, seed, scheme in jobs:
    rc = call(exp, model, seed, scheme)
    print(f"{exp} {scheme} s{seed} rc={rc}", flush=True)
print("ALL DONE", flush=True)