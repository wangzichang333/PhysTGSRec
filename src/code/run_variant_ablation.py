"""run_variant_ablation.py -- train one seed of every architecture variant.

Purpose: find the smallest model that keeps the skill. The published PC-TCT spends 65% of
its 196,743 parameters inside a multi-scale convolutional branch, which is hard to justify
in a paper about temporal graph learning. This script measures what each branch is worth.
"""
import os
import subprocess
import sys

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"
CODE = os.path.join(ROOT, "src", "code")
PY = sys.executable

VARIANTS = ["wide_mid", "no_deep", "lean", "single_scale"]
for v in VARIANTS:
    for seed in (0,):
        env = dict(os.environ, PC_VARIANT=v)
        rc = subprocess.call([PY, os.path.join(CODE, "robust_train.py"),
                              f"var_{v}", "PhysTGSRec", str(seed), "mc_dropout", "1", "5"],
                             cwd=CODE, env=env)
        print(f"variant {v} seed {seed} rc={rc}", flush=True)
print("ALL DONE", flush=True)