"""run_eval.py -- evaluation of every run in `runs/` against a common protocol.

Contract: runs/**/test_pred.npz contains pred[N_init, H, LAT, LON] on the frozen
test block (2021-09-01 .. 2022-02-28).  This module re-derives the verification
period identically for every method, applies one land mask and produces

    results/eval/<method>__<run_id>.json   per-run metrics (+ per-lead + per-season)
    results/per_date_errors.csv            per start-date errors (for the tests)

Nothing here touches the training code, so a table can never mix definitions.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from . import metrics as M
from .config import METHODS, PROTOCOL, ROOT


def obs_block(data, init_dates, H=PROTOCOL.horizon):
    idx = [data.idx(d) for d in init_dates]
    return np.stack([data.y_obs[i + 1: i + 1 + H] for i in idx]).astype("float32")


def evaluate_pred(pred: np.ndarray, obs: np.ndarray) -> Dict:
    out = {"main": M.all_metrics(pred, obs, PROTOCOL.thresholds)}
    # per lead
    out["lead"] = {}
    for k in range(PROTOCOL.horizon):
        out["lead"][str(k + 1)] = M.all_metrics(pred[:, k], obs[:, k], PROTOCOL.thresholds)
    return out


def per_date_error(pred, obs, metric="RMSE"):
    fn = M.rmse if metric == "RMSE" else M.mae
    e = [fn(pred[i], obs[i]) for i in range(pred.shape[0])]
    return np.array(e, dtype="float64")


def run_all(write: bool = True) -> Dict:
    from .data import PhysData
    data = PhysData()
    init = PROTOCOL.split_init_dates()["test"]
    obs = obs_block(data, init)
    rdir = os.path.join(ROOT, "results", "eval")
    os.makedirs(rdir, exist_ok=True)

    runs = sorted(glob.glob(os.path.join(ROOT, "runs", "**", "test_pred.npz"), recursive=True))
    index = []
    for p in runs:
        try:
            z = np.load(p, allow_pickle=False)
            pr = z["pred"]
            di = [pd.Timestamp(x).normalize() for x in z["init_dates"]]
        except Exception as e:  # noqa: BLE001
            index.append({"file": p, "error": str(e)})
            continue
        if pr.shape[1:] != obs.shape[1:]:
            index.append({"file": p, "error": f"shape {pr.shape} vs {obs.shape}"})
            continue
        want = [pd.Timestamp(d).normalize() for d in init]
        if len(di) and di[0] == want[0] and len(di) <= len(want):
            o = obs[: len(di)]
            common = want[: len(di)]
        else:
            common = [d for d in want if d in set(di)]
            if not common:
                index.append({"file": p, "error": "no common dates"})
                continue
            k = [want.index(d) for d in common]
            o = obs[k]
        res = evaluate_pred(pr, o)
        res["init_dates"] = [str(d.date()) for d in common]
        res["obs"] = {k: float(v) for k, v in
                      {"mean": np.nanmean(o), "max": float(np.nanmax(o))}.items()}
        meta_p = os.path.join(os.path.dirname(p), "meta.json")
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        method = meta.get("model") or os.path.basename(os.path.dirname(p))
        run_id = os.path.basename(os.path.dirname(p))
        res.update({"method": method, "run_id": run_id, "seed": meta.get("seed"),
                    "level": meta.get("level"), "scheme": meta.get("scheme"),
                    "selected_by": meta.get("selected_by", "none"),
                    "protocol_sha256": meta.get("protocol_sha256"),
                    "val_rmse": meta.get("val_rmse"), "n_params": meta.get("n_params"),
                    "n_dates": len(common)})
        res["per_date_rmse"], res["per_date_mae"] = \
            per_date_error(pr, o, "RMSE").tolist(), per_date_error(pr, o, "MAE").tolist()
        if write:
            with open(os.path.join(rdir, f"{run_id}.json"), "w") as f:
                json.dump(res, f)
        index.append({"run_id": run_id, "method": method, "n_dates": len(common),
                      "rmse": res["main"]["RMSE"], "mae": res["main"]["MAE"]})
    return {"index": index, "n_runs": len(runs)}


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2))