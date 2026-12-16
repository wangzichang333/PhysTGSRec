"""complexity_ablation.py -- strip the model down to what actually earns its parameters.

Motivation: of the 196,743 parameters in the current PC-TCT, 65% sit in the multi-scale
convolutional branch and only 13% in the graph stack that gives the model its name. That
is not a defensible design for a paper about temporal graph learning, and it invites the
obvious objection that the contribution is really a convolutional network with a graph
decorating it.

This script defines a family of leaner variants, from the full model down to the graph
stack alone, and measures the skill and parameter cost of each. Every variant is a flag on
the same class, so the comparison is closed.

Note on why the branch is expensive: the graph stack works at d_graph = 32 channels, but
the multi-scale branch starts from d = 32 and immediately widens to 2d and 3d inside a
single input day. Widening a conv block from 2d to 3d costs 9x the parameters of keeping it
at d. The most likely economical design is therefore a branch that stays at width d.
"""
import os
import subprocess
import sys

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"
SRC = os.path.join(ROOT, "src")
RUNS = os.path.join(ROOT, "runs")
env = dict(os.environ, PHYS_DEVICE="cuda", PYTHONPATH=SRC, OMP_NUM_THREADS="4",
           PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")

VARIANTS = ["full", "wide_mid", "no_deep", "single_scale", "graph_only"]

print("== parameter counts", flush=True)
sys.path.insert(0, SRC)
os.chdir(SRC)
for v in VARIANTS:
    out = subprocess.run([sys.executable, "-c",
                          f"from src_v2.models import build, count_params;"
                          f"m=build('PhysTGSRec', n_vars=6, d=32, d_graph=32, d_time=16,"
                          f"dropout=0.1, variant='{v}');"
                          f"print('{v}', count_params(m))"],
                         cwd=SRC, env=env, capture_output=True, text=True)
    print(out.stdout.strip() or out.stderr.strip()[-300:], flush=True)