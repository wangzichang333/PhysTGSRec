"""run_strong_baselines.py -- five seeds each of Attention U-Net and a fuller DGMR."""
import os
import subprocess
import sys

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"
CODE = os.path.join(ROOT, "src", "code")
PY = sys.executable

for model in ("AttentionUNet", "DGMR_full"):
    for s in range(5):
        rc = subprocess.call([PY, os.path.join(CODE, "robust_train.py"),
                              "main", model, str(s), "mc_dropout", "1", "5"], cwd=CODE)
        print(f"{model} seed {s} rc={rc}", flush=True)
print("ALL DONE", flush=True)