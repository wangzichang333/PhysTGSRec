#!/usr/bin/env python3
"""ifs_eval.py -- put the IFS HRES forecasts on the same footing as the trained models.

The operational reference is not a learned run, so it is written as a prediction
archive in runs/IFS_HRES/test_pred.npz covering every test start date; the dates for
which the archive has no forecast are left as NaN and are reported by the aggregator
(the Manuscript then states the number of verified dates explicitly).
"""
import json
import os

import numpy as np
import pandas as pd
import xarray as xr

from .config import PROTOCOL, ROOT


def main():
    p = os.path.join(ROOT, "data_proc", "ifs_hres_lead1_6.nc")
    if not os.path.exists(p):
        print("no IFS archive yet")
        return
    ds = xr.open_dataset(p)["tp"]
    land = xr.open_dataset(os.path.join(ROOT, "data_proc", "land_mask.nc"))["land"].values
    init = PROTOCOL.split_init_dates()["test"]
    have = {str(t)[:10]: i for i, t in enumerate(ds.time.values)}
    pred = np.full((len(init), PROTOCOL.horizon) + land.shape, np.nan, "float32")
    n = 0
    for k, d in enumerate(init):
        key = str(pd.Timestamp(d).date())
        if key in have:
            pred[k] = ds.values[have[key]]
            n += 1
    pred = np.where(land[None, None], pred, np.nan)
    out = os.path.join(ROOT, "runs", "IFS_HRES")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "test_pred.npz"), pred=pred,
                        init_dates=np.array([str(pd.Timestamp(d).date()) for d in init]),
                        land=land)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump({"exp_id": "IFS_HRES", "model": "IFS_HRES", "seed": None, "level": None,
                   "scheme": None, "n_params": 0, "selected_by": "none",
                   "n_dates_with_forecast": n, "n_test_dates": len(init),
                   "protocol_sha256": PROTOCOL.sha256(),
                   "test_dates": [str(pd.Timestamp(init[0]).date()),
                                  str(pd.Timestamp(init[-1]).date())]}, f, indent=2)
    print(f"IFS_HRES: {n} of {len(init)} start dates have an operational forecast")


if __name__ == "__main__":
    main()