"""aggregate.py -- build the single authoritative results file.

results/master_results.json is the ONLY source from which tables, figures and the
manuscript's in-text numbers are produced.  It is assembled exclusively from the
test_pred.npz files written by the training runs and the statistical baselines, so
the awkward situation described in the review (the same model appearing with RMSE
10.741 in one table, 10.828 in another and 10.988 in a figure) cannot recur.

Structure (keys are frozen; plotters and the paper builder depend on them)
    meta            provenance
    splits          dates / sizes / gaps
    data_stats      dataset statistics (land only)
    main            method -> metric -> {mean, std, per_seed, run_ids}
    lead_time       method -> lead -> {mean, std}
    ablation_levels L0..L4
    ablation_weighting scheme -> metrics
    beijing         grid point, metrics of the four series
    case            extreme case: per-method rmse / bias / max
    significance    PhysTGSRec vs each baseline
    pod_far         full contingency statistics at every threshold
    physics_consistency (optional, filled by physics_diag.py)
    heavy_rain_variant  (optional)
    ifs_alignment   dates used by IFS_HRES and the unit conversion
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np
import pandas as pd

from . import metrics as M
from .config import METHODS, PROTOCOL, ROOT
from .data import PhysData

RESULTS = os.path.join(ROOT, "results")
THR = PROTOCOL.thresholds


def _load_runs():
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "**", "test_pred.npz"),
                              recursive=True)):
        d = os.path.dirname(p)
        mp = os.path.join(d, "meta.json")
        if not os.path.exists(mp):
            continue
        meta = json.load(open(mp))
        z = np.load(p, allow_pickle=False)
        out.append({"run_id": os.path.basename(d), "dir": d, "meta": meta,
                    "pred": z["pred"], "dates": [str(x) for x in z["init_dates"]]})
    return out


def _agg(values: List[float]) -> Dict:
    v = np.array([x for x in values if np.isfinite(x)], dtype="float64")
    if v.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0, "per_seed": values}
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "n": int(v.size), "per_seed": [float(x) for x in values]}


def main():
    data = PhysData()
    init = PROTOCOL.split_init_dates()["test"]
    want = [pd.Timestamp(d).normalize() for d in init]
    obs_full = np.stack([data.y_obs[data.idx(d) + 1: data.idx(d) + 1 + PROTOCOL.horizon]
                         for d in init]).astype("float32")
    runs = _load_runs()
    if not runs:
        print("no runs found"); return

    # ---- common evaluation dates across all runs (assert full coverage)
    date_sets = [set(r["dates"]) for r in runs]
    common = set.intersection(*date_sets) if date_sets else set()
    common = sorted(common)
    full = len(common) == len(want) and all(str(d.date()) in common for d in want)
    idx = [want.index(pd.Timestamp(d)) for d in common]
    obs = obs_full[idx]

    per_run, per_date = {}, {}
    for r in runs:
        pos = [r["dates"].index(d) for d in common]
        p = r["pred"][pos]
        m = M.all_metrics(p, obs, THR)
        per_run[r["run_id"]] = {"method": r["meta"].get("model"), "metrics": m,
                                "level": r["meta"].get("level"), "scheme": r["meta"].get("scheme"),
                                "seed": r["meta"].get("seed"),
                                "n_params": r["meta"].get("n_params"),
                                "best_epoch": r["meta"].get("best_epoch"),
                                "val_rmse": r["meta"].get("val_rmse"),
                                "wall_seconds": r["meta"].get("wall_seconds")}
        per_date[r["run_id"]] = {"rmse": np.array([M.rmse(p[i], obs[i]) for i in range(len(obs))]),
                                 "mae": np.array([M.mae(p[i], obs[i]) for i in range(len(obs))])}

    # ---- group: main table (one entry per method, seeds aggregated)
    # The main table must contain ONLY the main-matrix runs. Ablation, weighting and
    # probe runs share the same `method` field, and letting them in inflates the
    # sample and corrupts both the mean and the seed spread (this happened: the
    # proposed model appeared with 17 seeds instead of 5).
    by_method = defaultdict(list)
    for rid, v in per_run.items():
        # keep the main matrix and the statistical / operational references; exclude
        # only the ablation, weighting and probe experiments
        if not (rid.startswith("main__") or rid in ("Climatology", "Weekly_mean",
                                                      "Persistence", "Persistence_blend",
                                                      "IFS_HRES")):
            continue
        by_method[v["method"]].append(rid)
    main_tbl = {}
    for meth, rids in by_method.items():
        keys = set().union(*[per_run[x]["metrics"].keys() for x in rids])
        main_tbl[meth] = {k: {**_agg([per_run[x]["metrics"].get(k, np.nan) for x in rids]),
                              "run_ids": rids} for k in keys}

    # ---- ablations
    lv = defaultdict(list)
    wt = defaultdict(list)
    for rid, v in per_run.items():
        if v["method"] == "PhysTGSRec" and v["level"] is not None:
            lv[f"L{v['level']}"].append(rid)
        if v["method"] == "PhysTGSRec" and v["scheme"]:
            wt[v["scheme"]].append(rid)
    def ablk(rr):
        out = {}
        for kk in THR_KEYS:
            v = _agg([per_run[x]["metrics"][kk] for x in rr])
            v["run_ids"] = rr
            out[kk] = v
        return out

    abl_levels = {k: ablk(rr) for k, rr in lv.items()}
    abl_weight = {k: ablk(rr) for k, rr in wt.items()}

    # ---- lead-time skill
    lead = defaultdict(dict)
    lead_mae = defaultdict(dict)
    lead_csi = defaultdict(dict)
    lead_bias = defaultdict(dict)
    for meth, rids in by_method.items():
        for k in range(PROTOCOL.horizon):
            vals, maes, csis, biases = [], [], [], []
            for rid in rids:
                r = next(x for x in runs if x["run_id"] == rid)
                pos = [r["dates"].index(d) for d in common]
                p_k = r["pred"][pos][:, k]
                o_k = obs[:, k]
                vals.append(M.rmse(p_k, o_k))
                m = np.isfinite(p_k) & np.isfinite(o_k)
                maes.append(float(np.mean(np.abs(p_k[m] - o_k[m]))))
                biases.append(float(np.mean(p_k[m] - o_k[m])))
                try:
                    csis.append(float(M.contingency(p_k, o_k, 1.0)["CSI"]))
                except Exception:
                    csis.append(float("nan"))
            lead[meth][str(k + 1)] = _agg(vals)
            lead_mae[meth][str(k + 1)] = _agg(maes)
            lead_csi[meth][str(k + 1)] = _agg(csis)
            lead_bias[meth][str(k + 1)] = _agg(biases)

    # ---- Beijing grid point
    ilat = int(np.argmin(np.abs(data.lat - 40.0)))
    ilon = int(np.argmin(np.abs(data.lon - 116.5)))
    beijing = {"coord": [float(data.lat[ilat]), float(data.lon[ilon])], "methods": {}}
    for meth in ("PhysTGSRec", "TGSRec", "Persistence", "Climatology"):
        if meth not in by_method:
            continue
        rids = by_method[meth]
        pr = []
        for rid in rids:
            r = next(x for x in runs if x["run_id"] == rid)
            pos = [r["dates"].index(d) for d in common]
            pr.append(r["pred"][pos][:, :, ilat, ilon])
        pr = np.stack(pr)
        o = obs[:, :, ilat, ilon]
        pm = np.nanmean(pr, axis=0)
        ms = {"RMSE": M.rmse(pm, o), "MAE": M.mae(pm, o), "R": M.pearson(pm, o),
              "CSI@1": M.contingency(pm, o, 1.0)["CSI"], "POD@1": M.contingency(pm, o, 1.0)["POD"],
              "FAR@1": M.contingency(pm, o, 1.0)["FAR"], "n": int(len(o.ravel()))}
        beijing["methods"][meth] = {"mean": ms, "series": pm.tolist(),
                                    "series_obs": o.tolist()}

    # ---- extreme case: the test day with the largest domain-mean observed precipitation
    daily = np.nanmean(obs, axis=(1, 2, 3))
    ci = int(np.nanargmax(daily))
    case = {"date": common[ci], "obs_domain_mean": float(daily[ci]),
            "obs_max": float(np.nanmax(obs[ci])), "methods": {},
            "obs_field_lead1": obs[ci, 0].tolist(), "fields_lead1": {}}
    for meth, rids in by_method.items():
        pr = []
        for rid in rids:
            r = next(x for x in runs if x["run_id"] == rid)
            pos = [r["dates"].index(d) for d in common]
            pr.append(r["pred"][pos][ci])
        pm = np.nanmean(np.stack(pr), axis=0)
        o = obs[ci]
        case["methods"][meth] = {"rmse": M.rmse(pm, o), "bias": M.bias(pm, o),
                                 "max": float(np.nanmax(pm)),
                                 "domain_mean": float(np.nanmean(pm))}
        if meth in ("PhysTGSRec", "TGSRec", "Persistence", "UNet", "ConvLSTM",
                    "PredRNN", "DGMR_simplified", "IFS_HRES"):
            case["fields_lead1"][meth] = pm[0].tolist()

    # ---- significance of PhysTGSRec versus every other method
    ref = "PhysTGSRec"
    sig = {}
    if ref in by_method:
        e_ref = np.mean([per_date[x]["rmse"] for x in by_method[ref]], axis=0)
        for meth in by_method:
            if meth == ref:
                continue
            e_o = np.mean([per_date[x]["rmse"] for x in by_method[meth]], axis=0)
            d1 = per_date[by_method[ref][0]]["rmse"] ** 2
            d2 = per_date[by_method[meth][0]]["rmse"] ** 2
            stat, p = M.diebold_mariano(np.mean([per_date[x]["rmse"] ** 2 for x in by_method[ref]], 0),
                                        np.mean([per_date[x]["rmse"] ** 2 for x in by_method[meth]], 0))
            sig[f"{ref}_vs_{meth}"] = {"dRMSE": float(e_o.mean() - e_ref.mean()), "dm_stat": stat,
                                       "dm_p": p}
        ps = M.holm({k: v["dm_p"] for k, v in sig.items()})
        for k, v in sig.items():
            v["holm_p"] = ps.get(k, float("nan"))


    # ---- seasonal breakdown (test block spans two meteorological seasons)
    mon = np.array([pd.Timestamp(d).month for d in common])
    seasons = {"autumn (Sep-Nov)": np.isin(mon, [9, 10, 11]),
               "winter (Dec-Feb)": np.isin(mon, [12, 1, 2])}
    seasonal = {}
    pred_of = {}
    for rid in per_run:
        r = next(x for x in runs if x["run_id"] == rid)
        pos = [r["dates"].index(dd) for dd in common]
        pred_of[rid] = r["pred"][pos]
    for meth, rids in by_method.items():
        seasonal[meth] = {}
        for sn, msk in seasons.items():
            s_ = [M.all_metrics(pred_of[rid][msk], obs[msk], THR) for rid in rids]
            seasonal[meth][sn] = {"RMSE": _agg([x["RMSE"] for x in s_]),
                                  "MAE": _agg([x["MAE"] for x in s_]),
                                  "CSI@1": _agg([x["CSI@1.0"] for x in s_])}

    # ---- physics consistency: spatial correlation between -P and the layer-mean
    #      moisture-flux divergence (NCEP/NCAR R1, 1000-500 hPa), computed on the
    #      interior of the domain to avoid the finite-difference boundary artefacts
    #      that affected the original supplementary figure.
    phys = {}
    lfp = os.path.join(ROOT, "data_proc", "ncep_layer_flux_daily.nc")
    if os.path.exists(lfp) and "PhysTGSRec" in by_method:
        import xarray as xr
        lf = xr.open_dataset(lfp)
        t = pd.to_datetime(lf["time"].values)
        lat, lon = lf["lat"].values.astype("float64"), lf["lon"].values.astype("float64")
        R = 6371000.0
        dy = R * np.deg2rad(0.25)
        dx = (R * np.deg2rad(0.25) * np.cos(np.deg2rad(lat)))[None, :] * np.ones((lon.size, 1)).T
        quv, qvv = lf["qu"].values, lf["qv"].values
        tidx = {str(pd.Timestamp(x).date()): i for i, x in enumerate(t)}
        m = 2                                    # interior margin (grid cells)
        res = {}
        for meth in ("PhysTGSRec", "TGSRec", "Climatology"):
            if meth not in by_method:
                continue
            p = np.nanmean(np.stack([pred_of[x] for x in by_method[meth]]), 0)  # [N,H,lat,lon]
            rs = []
            for n, dd in enumerate(common):
                if dd not in tidx:
                    continue
                k = tidx[dd] + 1                 # the day being predicted
                dqdy = np.gradient(qvv[k], axis=0) / dy             # d(qv)/dy
                dqudx = np.gradient(quv[k], axis=1) / dx            # d(qu)/dx
                div = (dqdy[m:-m, m:-m] + dqudx[m:-m, m:-m]) * 86400.0
                pm = p[n, 0, m:-m, m:-m]
                ok = np.isfinite(pm) & np.isfinite(div)
                if ok.sum() > 50:
                    rs.append(np.corrcoef(pm[ok], -div[ok])[0, 1])
            res[meth] = {"mean_r": float(np.nanmean(rs)), "n_days": len(rs)}
        phys.update({"per_method": res, "margin_cells": m,
                     "note": "spatial correlation of forecast P with -div(qv), lead day 1, "
                             "day of the target field"})

    # ---- IFS alignment: the start dates for which an operational forecast exists
    ifs = {}
    if "IFS_HRES" in by_method:
        r = next(x for x in runs if x["run_id"] == by_method["IFS_HRES"][0])
        ifs = {"n_dates": len(r["dates"]),
               "first": r["dates"][0], "last": r["dates"][-1],
               "unit_conversion": "metres -> mm (x1000)",
               "regrid": "2x2 block mean of the 0.25 deg WB2 field onto the CPC grid",
               "missing_dates": sorted(set(str(d.date()) for d in want) - set(r["dates"]))}

    _months = np.array([pd.Timestamp(d).month for d in common])
    _aut = (_months >= 9) & (_months <= 11)
    _win = (_months == 12) | (_months <= 2)
    _season_obs = {}
    for _nm, _msk in (("autumn", _aut), ("winter", _win)):
        _o = obs[_msk]
        _season_obs[_nm] = float(np.nanmean(_o)) if _msk.any() else None

    master = {
        "meta": {"protocol_sha256": PROTOCOL.sha256(), "protocol_version": PROTOCOL.version,
                 "created": pd.Timestamp.now().isoformat(),
                 "n_runs": len(runs), "n_eval_dates": len(common),
                 "eval_dates_first": common[0] if common else None,
                 "eval_dates_last": common[-1] if common else None,
                 "all_runs_full_coverage": bool(full)},
        "splits": {"train": ["2019-06-01", "2021-02-28"], "val": ["2021-03-19", "2021-08-31"],
                   "test": [str(pd.Timestamp(init[0]).date()), str(pd.Timestamp(init[-1]).date())],
                   "n_init": {"train": 639, "val": 166, "test": len(init)},
                   "overlap": PROTOCOL.check_no_overlap()},
        "main": main_tbl,
        "ablation_levels": abl_levels,
        "ablation_weighting": abl_weight,
        "season_obs_mean": _season_obs,
        "lead_time": lead,
        "lead_time_mae": lead_mae,
        "lead_time_csi": lead_csi,
        "lead_time_bias": lead_bias,
        "beijing": beijing,
        "case": case,
        "significance": sig,
        "seasonal": seasonal,
        "ifs_alignment": ifs,
        "physics_consistency": phys,
        "runs": per_run,
        "run_ids": sorted(per_run),
    }
    # data statistics from the processed dataset
    facts_p = os.path.join(ROOT, "data_proc", "DATASET_FACTS.json")
    if os.path.exists(facts_p):
        master["data_stats"] = json.load(open(facts_p))
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "master_results.json"), "w") as f:
        json.dump(master, f, indent=2, default=str)
    print(f"[aggregate] {len(runs)} runs, {len(common)} eval dates, full coverage={full}")
    print(f"[aggregate] wrote {os.path.join(RESULTS, 'master_results.json')}")


THR_KEYS = ["RMSE", "MAE", "R2"] + [f"{k}@{t}" for t in THR for k in
                                    ("CSI", "POD", "FAR", "ETS", "HSS")]

if __name__ == "__main__":
    main()