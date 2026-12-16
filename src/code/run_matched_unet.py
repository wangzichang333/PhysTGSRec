"""run_matched_unet.py -- capacity-matched U-Net baselines.

The round-two review made a specific, correct objection: the paper claims parameter
efficiency, but no baseline was ever trained at the proposed model's capacity. A 244k
U-Net beating a 109k graph model says nothing about which architecture is more efficient;
it says the wider model had more parameters.

This experiment removes that objection by bracketing the proposed model's 109,287
parameters from both sides with the plain U-Net:

    U-Net d=20   96,612 parameters   (0.88x the proposed model)
    U-Net d=22  116,568 parameters   (1.07x the proposed model)

If the proposed model beats both, the claim "the same skill from fewer parameters" becomes
an interpolation argument rather than a single point. If the U-Nets win, that is the answer
and the paper must say so.

Five seeds each, identical protocol, identical optimiser and schedule.
"""
import os
import subprocess
import sys

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"
CODE = os.path.join(ROOT, "src", "code")
PY = sys.executable

VARIANTS = [("UNet_d20", "20"), ("UNet_d22", "22")]

for name, width in VARIANTS:
    for seed in range(5):
        env = dict(os.environ, PHYS_D=str(width))
        rc = subprocess.call([PY, os.path.join(CODE, "robust_train.py"),
                              f"matched_{name}", "UNet", str(seed), "mc_dropout",
                              "1", "4"], cwd=CODE, env=env)
        print(f"{name} seed {seed} rc={rc}", flush=True)
print("ALL DONE", flush=True)