"""run_capacity_sweep.py -- parameter sweep for the second paper (capacity saturation).

Question for paper 2: on this task, at what parameter count does skill stop improving, and
is that saturation point the same across architecture families? If a convolutional, an
attention-gated and a graph model all plateau around the same capacity, the bottleneck is
the task and the target, not the architecture. That is a publishable independent finding.

Design: three families x four widths, two seeds each (the second paper's claim is about a
plateau, which is a coarse feature that two seeds can resolve; five seeds are only needed
where a single-point difference matters).

    UNet            d = 16, 20, 24, 32         62k,  97k, 138k, 244k
    AttentionUNet   d = 16, 20, 24, 32         65k, 101k, 145k, 254k
    PhysTGSRec      (widths handled by variant, see below)

Results are saved under runs/sweep_* and are NOT used by paper 1.
"""
import os
import subprocess
import sys

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"
CODE = os.path.join(ROOT, "src", "code")
PY = sys.executable

UNET_WIDTHS = ["16", "20", "24"]
ATTN_WIDTHS = ["16", "20", "24"]

for name, model, widths in (("UNet", "UNet", UNET_WIDTHS),
                            ("AttUNet", "AttentionUNet", ATTN_WIDTHS)):
    for w in widths:
        for seed in range(2):
            env = dict(os.environ, PHYS_D=w)
            rc = subprocess.call([PY, os.path.join(CODE, "robust_train.py"),
                                  f"sweep_{name}_d{w}", model, str(seed),
                                  "mc_dropout", "1", "3"], cwd=CODE, env=env)
            print(f"{name} d={w} seed {seed} rc={rc}", flush=True)

print("ALL DONE", flush=True)