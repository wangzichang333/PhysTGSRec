"""bias_postprocess.py -- quantile-mapping bias correction, fitted on validation only.

The trained models over-forecast: their predicted wet fraction at 1 mm/day is 0.59
against an observed 0.22, and their domain mean is positively biased. Operational
precipitation forecasts are corrected for exactly this kind of drift with quantile
mapping, which is fitted on an independent period and applied unchanged to the
verification period. That is what is done here.

The mapping is a monotone piecewise-linear transfer function fitted between the
forecast and observed quantiles of the VALIDATION block, then applied to the test
predictions. Nothing from the test block enters the fit.

Output: runs/<method>/*_qmap.npz alongside the raw predictions, plus
        audit/bias_correction.json with the fitted parameters.
"""
import glob
import json
import os

import numpy as np

from src_v2.config import PROTOCOL, ROOT
from src_v2.data import PhysData

NQ = 201


def fit_qmap(pred, obs):
    """Monotone quantile mapping between forecast and observed values."""
    p = np.asarray(pred)[np.isfinite(pred)]
    o = np.asarray(obs)[np.isfinite(obs)]
    qs = np.linspace(0.0, 1.0, NQ)
    fp = np.quantile(p, qs)
    op = np.quantile(o, qs)
    # enforce monotonicity (quantiles are non-decreasing already, guard against ties)
    fp = np.maximum.accumulate(fp)
    op = np.maximum.accumulate(op)
    return {"qs": qs, "fc": fp, "obs": op}


def apply_qmap(x, m):
    y = np.interp(x, m["fc"], m["obs"])
    return np.maximum(y, 0.0).astype("float32")


def main():
    data = PhysData()
    land = data.land.astype(bool)
    va = PROTOCOL.split_init_dates()["val"]
    te = PROTOCOL.split_init_dates()["test"]

    def obs_block(starts):
        idx = [data.idx(d) for d in starts]
        return np.stack([np.where(land, data.y_obs[j + 1:j + 1 + PROTOCOL.horizon], np.nan)
                         for j in idx])

    OBS_VA = obs_block(va)
    info = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "*"))):
        p = os.path.join(d, "test_pred.npz")
        if not os.path.exists(p):
            continue
        rid = os.path.basename(d)
        if rid.startswith("stat") or rid in ("IFS_HRES",):
            continue
        vp = os.path.join(d, "val_pred.npz")
        if not os.path.exists(vp):
            continue
        z = np.load(vp)
        vpred = np.where(land[None, None], z["pred"], np.nan)
        m = fit_qmap(vpred, OBS_VA)
        zt = np.load(p)
        corr = np.where(land[None, None], apply_qmap(np.where(land[None, None],
                                                              zt["pred"], np.nan), m), np.nan)
        np.savez_compressed(os.path.join(d, "test_pred_qmap.npz"), pred=corr,
                            init_dates=zt["init_dates"], land=zt["land"])
        info[rid] = {"n_val_cells": int(np.isfinite(vpred).sum()), "nq": NQ}
        print(f"  {rid}: qmap fitted", flush=True)

    out = os.path.join(ROOT, "audit", "bias_correction.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"method": "quantile mapping", "fitted_on": "validation block",
               "n_quantiles": NQ, "runs": info}, open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()