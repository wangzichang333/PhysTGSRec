#!/usr/bin/env python3
"""driver.py -- resumable runner of the whole experimental matrix.

    python -m src_v2.driver --stage smoke
    python -m src_v2.driver --stage main        # seeds 0..4, method matrix
    python -m src_v2.driver --stage ablation    # physics levels + weighting schemes
    python -m src_v2.driver --stage analyse     # aggregate + figures

Every run is a separate process (so a crash cannot poison the next run), a run is
skipped when its test_pred.npz exists, and a global log is appended to
results/driver.log.  The statistical baselines are computed in-process because they
are deterministic.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from .config import PROTOCOL, ROOT

LOG = os.path.join(ROOT, "results", "driver.log")


def log(msg):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_one(args: list) -> int:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, "-m", "src_v2.train"] + args
    t0 = time.time()
    p = subprocess.run(cmd, cwd=os.path.join(ROOT, "src"), env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    tail = (p.stdout or "").strip().splitlines()[-3:]
    log(f"rc={p.returncode} {dt/60:.1f} min :: {' '.join(args)} :: {' | '.join(tail)}")
    if p.returncode != 0:
        err = (p.stderr or "")[-1500:]
        log("STDERR " + err.replace("\n", " ; "))
    return p.returncode


def done(exp, model, seed, **kw):
    exp_id = build_id(exp, model, **kw)
    return os.path.exists(os.path.join(ROOT, "runs", exp_id, "test_pred.npz"))


def build_id(exp, model, level=None, scheme=None, seed=None, smoke=False):
    s = f"{exp}__{model}"
    if model == "PhysTGSRec" and level is not None:
        s += f"__L{level}"
    if scheme:
        s += f"__{scheme}"
    if smoke:
        s += "__smoke"
    elif seed is not None:
        s += f"__s{seed}"
    return s


def stage_smoke():
    log("SMOKE: 1 seed x 2 epochs for PhysTGSRec L1 and TGSRec")
    run_one(["--exp", "smoke", "--model", "PhysTGSRec", "--seed", "0", "--level", "1",
             "--scheme", "mc_dropout", "--smoke"])
    run_one(["--exp", "smoke", "--model", "TGSRec", "--seed", "0", "--scheme", "",
             "--smoke"])


MAIN_MODELS = ["UNet", "ConvLSTM", "PredRNN", "DGMR_simplified", "TGSRec", "PhysTGSRec"]


def stage_main():
    log("STAGE main: statistical baselines")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run([sys.executable, "-m", "src_v2.baselines_stat"], cwd=os.path.join(ROOT, "src"),
                       env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log(f"stat baselines rc={p.returncode} {p.stdout.strip()[-300:]}")
    for model in MAIN_MODELS:
        for seed in PROTOCOL.seeds:
            level = 1 if model == "PhysTGSRec" else None
            scheme = "mc_dropout" if model == "PhysTGSRec" else None
            if done("main", model, seed, level=level, scheme=scheme):
                continue
            args = ["--exp", "main", "--model", model, "--seed", str(seed)]
            if level is not None:
                args += ["--level", str(level), "--scheme", scheme]
            run_one(args)


def stage_ablation():
    log("STAGE ablation: physics levels")
    for level in (0, 2, 3, 4):
        for seed in PROTOCOL.seeds:
            if done("abl", "PhysTGSRec", seed, level=level, scheme="mc_dropout"):
                continue
            run_one(["--exp", "abl", "--model", "PhysTGSRec", "--seed", str(seed),
                     "--level", str(level), "--scheme", "mc_dropout"])
    log("STAGE ablation: weighting strategies")
    schemes = [("fixed_0.1", {}), ("linear_warmup", {}), ("kendall", {}),
               ("pctct_only", {}), ("physloss_only", {})]
    for scheme, extra in schemes:
        for seed in PROTOCOL.seeds:
            if done("abw", "PhysTGSRec", seed, level=1, scheme=scheme):
                continue
            args = ["--exp", "abw", "--model", "PhysTGSRec", "--seed", str(seed),
                    "--level", "1", "--scheme", scheme]
            if scheme == "pctct_only":
                args += ["--no_physics"]
            run_one(args)


def stage_analyse():
    log("STAGE analyse: aggregate -> figures")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    for mod in ("src_v2.aggregate", "src_v2.figures"):
        p = subprocess.run([sys.executable, "-m", mod], cwd=os.path.join(ROOT, "src"),
                           env=env, capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        log(f"{mod} rc={p.returncode} :: {(p.stdout or '').strip()[-400:]} "
            f"{(p.stderr or '')[-600:]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main",
                    choices=["smoke", "main", "ablation", "analyse"])
    a = ap.parse_args()
    {"smoke": stage_smoke, "main": stage_main, "ablation": stage_ablation,
     "analyse": stage_analyse}[a.stage]()
    log(f"STAGE {a.stage} finished")