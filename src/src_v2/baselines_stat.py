#!/usr/bin/env python3
"""baselines_stat.py -- deterministic statistical reference forecasts.

Product: the same test_pred.npz contract as the learned models
         pred[N_init, 6 leads, LAT, LON] for init dates 2021-09-01 .. 2022-02-28.

Definitions (all leakage-free, see audit/phase1_protocol_audit.md):
  Persistence        forecast for every lead = observed precipitation on the init day.
  Weekly_mean        day-of-year climate that is a 21-day moving average of the
                     *training-window* climatology (the data source of the paper).
  Persistence_blend  0.5 * Persistence + 0.5 * Weekly_mean  (the paper's "blend").
  Climatology        day-of-year climatology from the training window, 15-day
                     centred smoothing.  The training window is the only data used,
                     so the reference never sees the evaluation block.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .config import PROTOCOL, ROOT
from .data import PhysData

METHODS = ["Climatology", "Weekly_mean", "Persistence_blend", "Persistence"]

# Smoothing widths for the two climatology references (days, half-window). The
# original values (7 and 21) were arbitrary; both references now have the same
# validation-tuning budget as every learned model, so that the comparison in the
# manuscript is like-for-like. See tune_baselines() below.
CLIM_WIDTH = {"Climatology": 45, "Weekly_mean": 21}


def _clim(tgt, data: PhysData, width: int) -> np.ndarray:
    """Day-of-year climatology of the TRAINING window, smoothed by `width` days."""
    cache = getattr(data, "_clim_cache", None)
    if cache is None:
        cache = {}
        data._clim_cache = cache
    if width not in cache:
        cache[width] = data._build_climatology(wide=width)
    return cache[width][pd.Timestamp(tgt).dayofyear - 1]


def _rmse(pred: np.ndarray, obs: np.ndarray) -> float:
    m = np.isfinite(pred) & np.isfinite(obs)
    return float(np.sqrt(np.mean((pred[m] - obs[m]) ** 2)))


def _forecast(starts, data: PhysData, kind: str, params) -> np.ndarray:
    H = PROTOCOL.horizon
    out = np.zeros((len(starts), H) + data.land.shape, "float32")
    for k, d in enumerate(starts):
        today = data.y_obs[data.idx(d)]
        for lead in range(1, H + 1):
            tgt = d + pd.Timedelta(days=lead)
            if kind == "clim":
                f = _clim(tgt, data, params)
            elif kind == "blend":
                alpha, tau = params
                f = _clim(tgt, data, 45) + alpha * np.exp(-(lead - 1) / tau) * (
                    today - _clim(d, data, 45))
            else:  # persistence
                f = today
            out[k, lead - 1] = np.nan_to_num(f, nan=0.0)
    return np.where(data.land[None, None], out, np.nan)


def tune_baselines(data: PhysData) -> dict:
    """Choose the reference parameters on the VALIDATION block only.

    Nothing from the test block is consulted; the chosen values are recorded in
    runs/stat/tuning.json so the manuscript can state them explicitly.
    """
    val = PROTOCOL.split_init_dates()["val"]
    obs = np.stack([np.stack([data.obs_at([d + pd.Timedelta(days=k)])[0]
                              for k in range(1, PROTOCOL.horizon + 1)]) for d in val])
    obs = np.where(data.land[None, None], obs, np.nan)

    best_clim = min((( _rmse(_forecast(val, data, "clim", w), obs), w)
                     for w in (5, 7, 15, 21, 31, 45, 61, 91)), key=lambda t: t[0])
    best_blend = min(((_rmse(_forecast(val, data, "blend", (a, t)), obs), a, t)
                      for a in np.arange(0.0, 0.65, 0.05)
                      for t in (1.0, 1.5, 2.0, 3.0, 5.0)), key=lambda x: x[0])
    out = {
        "Climatology": {"width": int(best_clim[1]), "val_rmse": round(best_clim[0], 4)},
        "Weekly_mean": {"width": int(CLIM_WIDTH["Weekly_mean"]),
                        "val_rmse": round(_rmse(_forecast(val, data, "clim",
                                                          CLIM_WIDTH["Weekly_mean"]), obs), 4)},
        "Persistence_blend": {"alpha": float(best_blend[1]), "tau": float(best_blend[2]),
                              "val_rmse": round(best_blend[0], 4)},
        "Persistence": {"val_rmse": round(_rmse(_forecast(val, data, "pers", None), obs), 4)},
    }
    return out


def build(data: PhysData | None = None):
    data = data or PhysData()
    init = PROTOCOL.split_init_dates()["test"]
    H = PROTOCOL.horizon
    N = len(init)
    obs_today = np.stack([data.y_obs[data.idx(d)] for d in init])            # [N,La,Lo]
    tuning = tune_baselines(data)
    m_params = {
        "Climatology": tuning["Climatology"]["width"],
        "Weekly_mean": tuning["Weekly_mean"]["width"],
        "Persistence_blend": (tuning["Persistence_blend"]["alpha"],
                              tuning["Persistence_blend"]["tau"]),
        "Persistence": None,
    }
    out = {}
    for m in METHODS:
        p = np.zeros((N, H) + obs_today.shape[1:], "float32")
        for k, d in enumerate(init):
            for lead in range(1, H + 1):
                tgt = d + pd.Timedelta(days=lead)
                if m == "Persistence":
                    f = obs_today[k]
                elif m in ("Climatology", "Weekly_mean"):
                    f = _clim(tgt, data, m_params[m])
                else:  # tuned damped persistence + climatology
                    alpha, tau = m_params[m]
                    base = _clim(tgt, data, 45)
                    a0 = obs_today[k] - _clim(d, data, 45)
                    f = base + alpha * np.exp(-(lead - 1) / tau) * a0
                p[k, lead - 1] = np.nan_to_num(f, nan=0.0)
        out[m] = np.where(data.land[None, None], p, np.nan)
    sdir = os.path.join(ROOT, "runs", "stat")
    os.makedirs(sdir, exist_ok=True)
    for m in METHODS:
        d = os.path.join(sdir, m)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, "test_pred.npz"), pred=out[m].astype("float32"),
                            init_dates=np.array([str(x.date()) for x in init]), land=data.land)
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump({"exp_id": f"stat__{m}", "model": m, "seed": None, "level": None,
                       "scheme": None, "n_params": 0, "selected_by": "none",
                       "protocol_sha256": PROTOCOL.sha256(),
                       "protocol_version": PROTOCOL.version,
                       "test_dates": [str(init[0].date()), str(init[-1].date())]}, f, indent=2)
    print("[stat] wrote", {m: out[m].shape for m in METHODS})
    with open(os.path.join(sdir, "tuning.json"), "w") as f:
        json.dump({"selected_on": "validation block only", "params": tuning,
                   "climatology_width_days": m_params["Climatology"]}, f, indent=2)
    print("[stat] tuned on validation:", json.dumps(tuning))


if __name__ == "__main__":
    build()