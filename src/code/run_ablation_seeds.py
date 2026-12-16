"""run_ablation_seeds.py -- five seeds for the complexity-ablation variants.

The reviewer's objection is correct: Table 11 reports one seed per variant, while the
equitable threat score across those variants spans 0.059 to 0.149 - larger than the
five-seed spread of a single configuration (0.110 to 0.154 range). A single seed per rung
cannot support a claim about which block carries the skill.

This reruns the two rungs that matter for the argument (the published configuration and
the no-multi-scale ablation) with five seeds each, so the claim "removing the branch costs
more than any other single change" can be stated with an error bar.

Variants are selected through PC_VARIANT, which the model already supports.
"""
import os
import subprocess
import sys

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"
CODE = os.path.join(ROOT, "src", "code")
PY = sys.executable

# 'no_deep' keeps two scales at graph width (the published shape) but drops the 1/4 block
# 'single_scale' removes the multi-scale branch altogether
VARIANTS = [("no_deep", "ablate_noquarter"), ("single_scale", "ablate_nobranch")]

for variant, tag in VARIANTS:
    for seed in range(5):
        env = dict(os.environ, PC_VARIANT=variant)
        rc = subprocess.call([PY, os.path.join(CODE, "robust_train.py"),
                              tag, "PhysTGSRec", str(seed), "mc_dropout", "1", "4"],
                             cwd=CODE, env=env)
        print(f"{tag} seed {seed} rc={rc}", flush=True)
print("ALL DONE", flush=True)