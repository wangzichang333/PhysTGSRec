#!/usr/bin/env python3
"""
fetch_data.py -- Download and preprocess the OFFICIAL reference dataset for PhysTGSRec.

Why this script exists
-----------------------
The original pipeline (code/download_real_data_5yr.py) was audited and found to be
structurally unable to produce the fields reported in the manuscript:

  * it pointed at `.../Datasets/cpc_us_precip/precip.{year}.nc`  (US-only domain, 0.25 deg,
    1960-2015) -- NOT the global CPC unified dataset, and it does not cover 2020-2022;
  * it opened a fresh OPeNDAP/xarray connection inside the per-day loop (630 * 6 requests);
  * it called `np.nan_to_num(..., nan=0.0)` which silently converts every missing value
    (including CPC's -9.96921e36 over oceans) into 0 mm/day, i.e. it FABRICATES dry days;
  * it splatted the NCEP 2.5 deg field into the top-left corner of the 0.5 deg grid whenever
    shapes happened to differ by luck, otherwise it applied a low-resolution `griddata`
    interpolation with no coordinate information;
  * it generated no latitude/longitude coordinates at all, so no audit of orientation was
    possible downstream.

This script replaces it with a frozen, reproducible, coordinate-explicit pipeline:

  1. NOAA CPC Unified Gauge-Based Analysis, global daily, 0.5 deg  (precip.YYYY.nc)
  2. NCEP/NCAR Reanalysis I surface: air.sig995 (T2m), pres.sfc, uwnd.sig995, vwnd.sig995
  3. NCEP/NCAR Reanalysis I pressure levels: shum (q), uwnd, vwnd (for layer-averaged
     moisture transport, replacing the original near-surface q*v proxy)

Missing values are preserved as NaN. Coordinates are kept as read from the source files.
Everything is cropped to the study domain [20, 45]N, [105, 130]E with 0.5 deg spacing.

Outputs (under --out_dir):
    cpc_precip_daily.nc         (time, lat, lon)  mm/day, NaN over ocean
    ncep_predictors_daily.nc    (time, lat, lon, var) T2m, u10, v10, q, ps  (regridded)
    ncep_layer_flux_daily.nc    (time, lat, lon)   layer-mean (1000-500 hPa) qv vector
    land_mask.nc                (lat, lon)         1 = CPC-valid land grid point
    MANIFEST.json               urls, sizes, sha256, timestamps, grid definitions
    fetch_log.json              every assertion and its measured value

Run:
    python fetch_data.py --out_dir ../data_raw --start 2019-06-01 --end 2022-02-28
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xarray as xr

LAT0, LAT1 = 20.0, 45.0     # study domain (inclusive)
LON0, LON1 = 105.0, 130.0   # study domain (inclusive)

CPC_URL = "https://downloads.psl.noaa.gov/Datasets/cpc_global_precip/precip.{year}.nc"
NCEP_SFC_URL = "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis/surface/{name}.{year}.nc"
NCEP_PLEV_URL = "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis/pressure/{name}.{year}.nc"

NCEP_SURFACE_VARS = {
    "air": "t2m",       # T2m, K (sigma 0.995 ~ 2 m equivalent)
    "uwnd": "u10",      # zonal wind at sigma 0.995, m/s
    "vwnd": "v10",      # meridional wind at sigma 0.995, m/s
    "pres": "ps",       # surface pressure, Pa
}
NCEP_PLEV_VARS = ["shum", "uwnd", "vwnd"]


# --------------------------------------------------------------------------- utils
def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


import pdl  # parallel, resumable downloader (same directory)


def download(url: str, dest: str, log: Dict, nconn: int = 8) -> Tuple[bool, str]:
    """Parallel, resumable download; verifies the byte count against the server."""
    if os.path.exists(dest) and pdl.head_size(url) == os.path.getsize(dest):
        log["cached"] = True
        return True, dest
    ok = pdl.download(url, dest, nconn=nconn, chunk_mb=2)
    log["cached"] = False
    return ok, dest


def year_of(ds: xr.Dataset) -> np.ndarray:
    return ds.time.values


# ------------------------------------------------------------------------ CPC
def open_cpc_year(year: int, raw_dir: str, manifest: Dict, checks: List[Dict]):
    url = CPC_URL.format(year=year)
    dest = os.path.join(raw_dir, "cpc", f"precip.{year}.nc")
    info = {"url": url}
    ok, path = download(url, dest, info)
    if not ok:
        prints = f"CPC download failed: {url}"
        print(prints, flush=True)
        return None
    info.update({"path": path, "bytes": os.path.getsize(path), "sha256": sha256(path)})
    manifest["cpc"][str(year)] = info
    ds = xr.open_dataset(path)
    # keep only the study window, robust to ascending/descending latitudes
    da = ds["precip"]
    lat = ds["lat"].values
    lon = ds["lon"].values
    checks.append({
        "name": f"cpc_{year}_lat_descending",
        "measured": bool(lat[0] > lat[-1]),
        "note": f"lat[0]={lat[0]:.2f} lat[-1]={lat[-1]:.2f}",
    })
    sl = da.sel(lat=slice(LAT1, LAT0) if lat[0] > lat[-1] else slice(LAT0, LAT1),
                lon=slice(LON0, LON1))
    sl = sl.astype("float32")
    # CPC flags: -9.96921e36 for missing (ocean). Enforce NaN, never 0.
    sl = sl.where(sl > -1e3)
    return sl.load()


def build_cpc(start: str, end: str, raw_dir: str, manifest: Dict, checks: List[Dict]):
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    parts = []
    for y in years:
        print(f"[CPC] {y}", flush=True)
        da = open_cpc_year(y, raw_dir, manifest, checks)
        if da is not None:
            parts.append(da)
    da = xr.concat(parts, dim="time").sortby("time")
    da = da.sel(time=slice(start, end))
    lat = da.lat.values
    if lat[0] > lat[-1]:
        da = da.sortby("lat")
    da.name = "precip"
    da.attrs = {"units": "mm/day", "long_name": "CPC unified gauge-based analysis of daily precipitation"}
    return da


# ----------------------------------------------------------------------- NCEP
def regrid_bilinear(field: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray,
                    dst_lat: np.ndarray, dst_lon: np.ndarray) -> np.ndarray:
    """Bilinear interpolation on a regular lat/lon grid (handles descending source lats)."""
    if src_lat[0] > src_lat[-1]:
        field = field[..., ::-1, :]
        src_lat = src_lat[::-1]
    if src_lon[0] > src_lon[-1]:
        field = field[..., ::-1]
        src_lon = src_lon[::-1]
    # periodic extension in longitude for wrap-around safety
    lon_ext = np.concatenate([src_lon[-1:] - 360.0, src_lon, src_lon[:1] + 360.0])
    field_ext = np.concatenate([field[..., -1:], field, field[..., :1]], axis=-1)

    def interp_1d(data, old, new, axis):
        idx = np.clip(np.searchsorted(old, new) - 1, 0, len(old) - 2)
        x0, x1 = old[idx], old[idx + 1]
        w = ((new - x0) / (x1 - x0)).reshape([-1 if a == axis else 1 for a in range(data.ndim)])
        a = np.take(data, idx, axis=axis)
        b = np.take(data, idx + 1, axis=axis)
        return a + (b - a) * w

    tmp = interp_1d(field_ext, lon_ext, dst_lon, axis=-1)
    out = interp_1d(tmp, src_lat, dst_lat, axis=-2)
    return out


def load_ncep_surface(varname: str, years: List[int], raw_dir: str, manifest: Dict,
                      checks: List[Dict]) -> xr.DataArray:
    parts = []
    suffix = ".sig995" if varname in ("air", "uwnd", "vwnd") else ".sfc"
    for y in years:
        url = NCEP_SFC_URL.format(name=f"{varname}{suffix}", year=y)
        dest = os.path.join(raw_dir, "ncep_sfc", f"{varname}{suffix}.{y}.nc")
        info = {"url": url}
        ok, path = download(url, dest, info)
        if not ok:
            print(f"[NCEP] FAILED {url}", flush=True)
            continue
        info.update({"path": path, "bytes": os.path.getsize(path), "sha256": sha256(path)})
        manifest["ncep_surface"][f"{varname}.{y}"] = info
        ds = xr.open_dataset(path)
        v = [k for k in ds.data_vars][0]
        da = ds[v]
        # full 24-h daily mean for 2021+, 4x daily likewise; keep native lat/lon
        parts.append(da.astype("float32").load())
        ds.close()
    da = xr.concat(parts, dim="time").sortby("time")
    # subsample the coarse NCEP grid to the study domain (+-2.5 deg margin for interpolation)
    sl = da.sel(lat=slice(LAT0 - 5, LAT1 + 5), lon=slice(LON0 - 5, LON1 + 5))
    return sl


def load_ncep_plevel(varname: str, years: List[int], raw_dir: str, manifest: Dict):
    parts = []
    for y in years:
        url = NCEP_PLEV_URL.format(name=varname, year=y)
        dest = os.path.join(raw_dir, "ncep_plev", f"{varname}.{y}.nc")
        info = {"url": url}
        ok, path = download(url, dest, info)
        if not ok:
            print(f"[NCEP-PLEV] FAILED {url}", flush=True)
            continue
        info.update({"path": path, "bytes": os.path.getsize(path), "sha256": sha256(path)})
        manifest["ncep_plevel"][f"{varname}.{y}"] = info
        ds = xr.open_dataset(path)
        v = [k for k in ds.data_vars][0]
        da = ds[v].sel(level=slice(1000, 500)).astype("float32").load()
        parts.append(da)
        ds.close()
    da = xr.concat(parts, dim="time").sortby("time")
    return da.sel(lat=slice(LAT0 - 5, LAT1 + 5), lon=slice(LON0 - 5, LON1 + 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--start", default="2019-06-01",
                    help="extra history for climatology / 16-day burn-in")
    ap.add_argument("--end", default="2022-02-28")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    raw_dir = os.path.join(os.path.dirname(os.path.abspath(args.out_dir)), "data_raw")
    manifest: Dict = {"created": datetime.utcnow().isoformat() + "Z",
                      "cpc": {}, "ncep_surface": {}, "ncep_plevel": {}, "grid": {}}
    checks: List[Dict] = []

    cpc = build_cpc(args.start, args.end, raw_dir, manifest, checks)
    dst_lat = cpc.lat.values
    dst_lon = cpc.lon.values
    manifest["grid"] = {"lat": [float(dst_lat[0]), float(dst_lat[-1]), int(len(dst_lat))],
                        "lon": [float(dst_lon[0]), float(dst_lon[-1]), int(len(dst_lon))],
                        "time": [str(cpc.time.values[0])[:10], str(cpc.time.values[-1])[:10],
                                 int(len(cpc.time))]}
    checks.append({"name": "cpc_grid", "measured": [float(dst_lat[0]), float(dst_lat[-1]),
                                                    int(len(dst_lat)), int(len(dst_lon))],
                   "expected": "20.0..45.0 x 105.0..130.0, 51 x 51 (0.5 deg)"})

    years = sorted({int(str(t)[:4]) for t in cpc.time.values})
    print(f"[NCEP] years = {years}", flush=True)

    fields = {}
    for nname, short in NCEP_SURFACE_VARS.items():
        print(f"[NCEP] {nname}", flush=True)
        da = load_ncep_surface(nname, years, raw_dir, manifest, checks)
        da = da.sel(time=slice(args.start, args.end))
        # align to CPC time axis exactly
        da = da.reindex(time=cpc.time, method="nearest", tolerance="1D")
        regridded = regrid_bilinear(da.values.astype("float64"),
                                    da.lat.values, da.lon.values, dst_lat, dst_lon)
        fields[short] = regridded.astype("float32")
        print(f"       {short}: shape={fields[short].shape} "
              f"min={np.nanmin(fields[short]):.2f} max={np.nanmax(fields[short]):.2f}", flush=True)

    print("[NCEP-PLEV] shum", flush=True)
    q_da = load_ncep_plevel("shum", years, raw_dir, manifest)
    q_da = q_da.reindex(time=cpc.time, method="nearest", tolerance="1D")
    # vertical average weighted by pressure-layer thickness (mass-weighted)
    lev = q_da.level.values.astype("float64")
    dp = np.gradient(lev) if lev[0] > lev[-1] else np.gradient(lev)
    dp = np.abs(dp)
    qw = (q_da.values.astype("float64") * dp.reshape(1, -1, 1, 1)).sum(axis=1) / dp.sum()
    q_layer = regrid_bilinear(qw, q_da.lat.values, q_da.lon.values, dst_lat, dst_lon).astype("float32")
    fields["q"] = q_layer

    # layer-mean moisture flux vector (for the physics-consistency diagnostic)
    u_da = load_ncep_plevel("uwnd", years, raw_dir)
    v_da = load_ncep_plevel("vwnd", years, raw_dir)
    u_da = u_da.reindex(time=cpc.time, method="nearest", tolerance="1D")
    v_da = v_da.reindex(time=cpc.time, method="nearest", tolerance="1D")
    qu_w = (q_da.values * u_da.values * dp.reshape(1, -1, 1, 1)).sum(axis=1) / dp.sum()
    qv_w = (q_da.values * v_da.values * dp.reshape(1, -1, 1, 1)).sum(axis=1) / dp.sum()
    qu = regrid_bilinear(qu_w, q_da.lat.values, q_da.lon.values, dst_lat, dst_lon).astype("float32")
    qv = regrid_bilinear(qv_w, q_da.lat.values, q_da.lon.values, dst_lat, dst_lon).astype("float32")
    manifest["plevels_used"] = [float(x) for x in lev]

    # land mask: a CPC grid point is "land" if it has at least 1% valid days
    valid_frac = np.isfinite(cpc.values).mean(axis=0)
    land = (valid_frac > 0.01).astype("int8")
    checks.append({"name": "ocean_cells_all_nan_fraction",
                   "measured": float(valid_frac[land == 0].max() if (land == 0).any() else 0.0),
                   "expected": "== 0.0 (no fabricated ocean precipitation)"})
    checks.append({"name": "land_cell_count", "measured": int(land.sum()),
                   "expected": "between 800 and 2601"})

    # ---- persist
    cpc.to_netcdf(os.path.join(args.out_dir, "cpc_precip_daily.nc"))
    xr.Dataset(
        {k: (("time", "lat", "lon"), v) for k, v in fields.items()},
        coords={"time": cpc.time, "lat": dst_lat, "lon": dst_lon},
    ).to_netcdf(os.path.join(args.out_dir, "ncep_predictors_daily.nc"))
    xr.Dataset(
        {"qu": (("time", "lat", "lon"), qu), "qv": (("time", "lat", "lon"), qv)},
        coords={"time": cpc.time, "lat": dst_lat, "lon": dst_lon},
    ).to_netcdf(os.path.join(args.out_dir, "ncep_layer_flux_daily.nc"))
    xr.Dataset({"land": (("lat", "lon"), land)},
               coords={"lat": dst_lat, "lon": dst_lon}).to_netcdf(
        os.path.join(args.out_dir, "land_mask.nc"))

    for f in ["cpc_precip_daily.nc", "ncep_predictors_daily.nc",
              "ncep_layer_flux_daily.nc", "land_mask.nc"]:
        p = os.path.join(args.out_dir, f)
        manifest.setdefault("outputs", {})[f] = {"sha256": sha256(p),
                                                 "bytes": os.path.getsize(p)}

    with open(os.path.join(args.out_dir, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(args.out_dir, "fetch_log.json"), "w") as f:
        json.dump(checks, f, indent=2)

    print("\n=== FETCH SUMMARY ===")
    print(f"time      : {cpc.time.values[0]} .. {cpc.time.values[-1]}  (n={cpc.time.size})")
    print(f"grid      : {len(dst_lat)}x{len(dst_lon)}  lat {dst_lat[0]}..{dst_lat[-1]}  "
          f"lon {dst_lon[0]}..{dst_lon[-1]}")
    print(f"land cells: {int(land.sum())} / {land.size}")
    p = cpc.values
    print(f"precip (land only): mean={np.nanmean(np.where(land, p, np.nan)):.3f} "
          f"std={np.nanstd(np.where(land, p, np.nan)):.3f} "
          f"max={np.nanmax(np.where(land, p, np.nan)):.2f}")
    print(f"T2m range : {np.nanmin(fields['t2m']) - 273.15:.1f} .. "
          f"{np.nanmax(fields['t2m']) - 273.15:.1f} degC")
    print(f"q range   : {np.nanmin(fields['q']):.5f} .. {np.nanmax(fields['q']):.5f} kg/kg")
    print(f"ps range  : {np.nanmin(fields['ps']):.0f} .. {np.nanmax(fields['ps']):.0f} Pa")
    print("wrote:", args.out_dir)


if __name__ == "__main__":
    main()