"""data.py -- dataset, standardisation, and leakage-free sample construction.

Rules enforced here (see PROTOCOL):
  * all normalisation statistics are computed on the TRAINING window only;
  * samples are addressed by (init_date, lead); the target of a sample is
    obs[init + lead] and this identity is unit-tested (tests/test_alignment.py);
  * the test block is never touched by __init__ statistics, only by __getitem__
    after the split has been frozen.
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xarray as xr

from .config import PROTOCOL

VARS = ["precip", "t2m", "u10", "v10", "q", "ps"]
N_VARS = len(VARS)


class PhysData:
    def __init__(self, data_dir: str | None = None, load_ifs: bool = False):
        self.dir = data_dir or PROTOCOL.data_dir
        cpc = xr.open_dataset(os.path.join(self.dir, "cpc_precip_daily.nc"))
        ncep = xr.open_dataset(os.path.join(self.dir, "ncep_predictors_daily.nc"))
        land = xr.open_dataset(os.path.join(self.dir, "land_mask.nc"))

        precip = cpc["precip"].values.astype("float32")          # [T,LAT,LON]
        self.time = pd.to_datetime(cpc["time"].values)
        self.lat = cpc["lat"].values.astype("float64")
        self.lon = cpc["lon"].values.astype("float64")
        self.land = land["land"].values.astype(bool)             # [LAT,LON]
        self.lat_idx = np.where(self.land.any(axis=1))[0]
        self.lon_idx = np.where(self.land.any(axis=0))[0]

        if "q" in ncep:
            q_ = ncep["q"].values.astype("float32")
        else:   # interim proxy documented in DATASET_FACTS.json
            qp = os.path.join(self.dir, "ncep_q_proxy.nc")
            q_ = (xr.open_dataset(qp)["q"].values.astype("float32")
                  if os.path.exists(qp) else np.zeros_like(precip))
        feats = [
            precip,
            ncep["t2m"].values.astype("float32"),
            ncep["u10"].values.astype("float32"),
            ncep["v10"].values.astype("float32"),
            q_,
            ncep["ps"].values.astype("float32"),
        ]
        self.raw = np.stack(feats, axis=-1)                       # [T,LAT,LON,V]
        self.nlat, self.nlon = self.raw.shape[1:3]
        self.y_obs = precip.copy()                                # mm/day, NaN over ocean

        self.land_3d = np.broadcast_to(self.land[None], (len(self.time), *self.land.shape))

        # ---- normalisation statistics: TRAINING WINDOW ONLY
        tr = (self.time >= pd.Timestamp(PROTOCOL.train_start)) & \
             (self.time <= pd.Timestamp(PROTOCOL.train_end))
        self.tr_time_mask = tr
        self.mu = np.zeros(N_VARS, dtype="float32")
        self.sd = np.ones(N_VARS, dtype="float32")
        for v in range(N_VARS):
            vals = self.raw[tr, ..., v][self.land_3d[tr]] if v == 0 else self.raw[tr, ..., v]
            vals = vals[np.isfinite(vals)]
            self.mu[v] = float(np.mean(vals))
            self.sd[v] = float(np.std(vals) + 1e-6)
        self.x = (self.raw - self.mu) / self.sd
        self.x[..., 0] = np.where(self.land_3d, self.x[..., 0], 0.0)   # ocean -> 0 (clim mean)

        # ---- climatology (day-of-year) from the TRAINING WINDOW ONLY, then smoothed
        self.clim = self._build_climatology(wide=7)
        self.clim_weekly = self._build_climatology(wide=21)

        self._time_index = {d: i for i, d in enumerate(pd.to_datetime(self.time).normalize())}

        # ---- optional IFS HRES lead-1..6 fields on the same grid
        self.ifs = None
        p = os.path.join(self.dir, "ifs_hres_lead1_6.nc")
        if load_ifs and os.path.exists(p):
            ds = xr.open_dataset(p)
            if "lead" in ds["tp"].dims:
                arr = ds["tp"].transpose("time", "lat", "lon", "lead").values.astype("float32")
                lead_n = ds.sizes["lead"]
            else:
                arr = ds["tp"].values.astype("float32")
                lead_n = arr.shape[-1]
            t = pd.to_datetime(ds["time"].values)
            if len(t) == len(self.time) and np.all(t == self.time):
                self.ifs = arr
            else:  # align by date
                idx = {d: i for i, d in enumerate(t)}
                out = np.full((len(self.time), self.nlat, self.nlon, lead_n), np.nan, "float32")
                for i, d in enumerate(self.time):
                    d = pd.Timestamp(d).normalize()
                    if d in idx:
                        out[i] = arr[idx[d]]
                self.ifs = out
            self.ifs = np.where(self.land_3d[..., None], self.ifs, np.nan)

    # ----------------------------------------------------------------- stats
    def _build_climatology(self, wide: int = 7) -> np.ndarray:
        doy = pd.to_datetime(self.time).dayofyear.values
        tr = self.tr_time_mask
        out = np.zeros((366, self.nlat, self.nlon), "float32")
        obs = np.where(self.land_3d, self.y_obs, np.nan)
        for k in range(366):
            diff = np.abs(((doy - k + 183) % 366) - 183)
            sel = tr & (diff <= wide)
            with np.errstate(all="ignore"):
                out[k] = np.nanmean(obs[sel], axis=0) if sel.any() else np.nan
        out = np.where(np.isfinite(out), out, 0.0)
        return np.maximum(out, 0.0).astype("float32")

    def clim_for_date(self, date, weekly=False) -> np.ndarray:
        k = pd.Timestamp(date).dayofyear - 1
        return (self.clim_weekly if weekly else self.clim)[k]

    # --------------------------------------------------------------- access
    def idx(self, date) -> int:
        key = pd.Timestamp(date).normalize()
        if key not in self._time_index:
            raise KeyError(f"date {key} not in dataset")
        return self._time_index[key]

    def window(self, init_date, history: int = PROTOCOL.history):
        i = self.idx(init_date)
        return self.x[i - history + 1: i + 1]        # [H, LAT, LON, V]

    def targets(self, init_date, horizon: int = PROTOCOL.horizon):
        i = self.idx(init_date)
        return np.where(self.land_3d[i + 1: i + 1 + horizon], self.y_obs[i + 1: i + 1 + horizon], np.nan)

    def ifs_targets(self, init_date):
        if self.ifs is None:
            return None
        i = self.idx(init_date)
        return self.ifs[i + 1: i + 1 + PROTOCOL.horizon].transpose(2, 0, 1)   # [lead,LAT,LON]

    def obs_at(self, dates):
        idx = [self.idx(d) for d in dates]
        return np.where(self.land_3d[idx], self.y_obs[idx], np.nan)

    def season_of(self, date) -> str:
        m = pd.Timestamp(date).month
        if m in (12, 1, 2):
            return "winter"
        if m in (3, 4, 5):
            return "spring"
        if m in (6, 7, 8):
            return "summer"
        return "autumn"

    # --------------------------------------------------------- descriptors
    def sample_inputs(self, init_date):
        """Everything a model may consume for a given init date (numpy, [.,LAT,LON,.])."""
        i = self.idx(init_date)
        return {
            "hist": self.window(init_date),                       # [H,LAT,LON,V] normalised
            "clim": self.clim[i],                                 # [LAT,LON]
        }


def split_report(data: PhysData) -> Dict:
    sp = PROTOCOL.split_init_dates()
    tgt = PROTOCOL.target_dates()
    rep = {}
    for k in ("train", "val", "test"):
        rep[k] = {
            "n_init": len(sp[k]),
            "init_first": str(pd.Timestamp(sp[k][0]).date()),
            "init_last": str(pd.Timestamp(sp[k][-1]).date()),
            "target_first": str(pd.Timestamp(tgt[k][0]).date()),
            "target_last": str(pd.Timestamp(tgt[k][-1]).date()),
            "seasons": sorted({data.season_of(d) for d in sp[k]}),
        }
    rep.update(PROTOCOL.check_no_overlap())
    rep["n_land_cells"] = int(data.land.sum())
    rep["n_all_cells"] = int(data.land.size)
    return rep