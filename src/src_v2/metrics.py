"""metrics.py -- the single implementation of every verification metric.

All deterministic reference forecasts and every neural model are scored here, so
no table can ever mix two different definitions.  Definitions follow the
WMO/WWRP-JWG verification guidance:

  RMSE, MAE  computed over all (init date, lead, land grid point) triples.
  R2         1 - SSE/SST with SST taken about the mean of the SAME evaluation
             sample (so it is comparable across methods).
  CSI/POD/FAR/ETS/FREQ_BIAS
             threshold exceedance ("event" = observed OR forecast >= thr),
             contingency table pooled over all leads, dates and land points;
             ETS uses the standard random-hit adjustment with the forecast and
             observation marginal totals of the pooled table.
  HSS        Heidke skill score of the same pooled table.
"""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np


def _flat(pred: np.ndarray, obs: np.ndarray, lead_mask=None) -> Tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, dtype="float64")
    obs = np.asarray(obs, dtype="float64")
    if lead_mask is not None:
        pred = pred[lead_mask]
        obs = obs[lead_mask]
    m = np.isfinite(pred) & np.isfinite(obs)
    return pred[m], obs[m]


def rmse(pred, obs, lead_mask=None) -> float:
    p, o = _flat(pred, obs, lead_mask)
    return float(np.sqrt(np.mean((p - o) ** 2))) if p.size else float("nan")


def mae(pred, obs, lead_mask=None) -> float:
    p, o = _flat(pred, obs, lead_mask)
    return float(np.mean(np.abs(p - o))) if p.size else float("nan")


def bias(pred, obs, lead_mask=None) -> float:
    p, o = _flat(pred, obs, lead_mask)
    return float(np.mean(p - o)) if p.size else float("nan")


def r2(pred, obs, lead_mask=None) -> float:
    p, o = _flat(pred, obs, lead_mask)
    if p.size == 0:
        return float("nan")
    sst = np.sum((o - o.mean()) ** 2)
    return float(1.0 - np.sum((p - o) ** 2) / sst) if sst > 0 else float("nan")


def pearson(pred, obs, lead_mask=None) -> float:
    p, o = _flat(pred, obs, lead_mask)
    if p.size < 3:
        return float("nan")
    return float(np.corrcoef(p, o)[0, 1])


def contingency(pred, obs, thr: float, lead_mask=None) -> Dict[str, float]:
    p, o = _flat(pred, obs, lead_mask)
    pe, oe = p >= thr, o >= thr
    hits = float(np.sum(pe & oe))
    fa = float(np.sum(pe & ~oe))
    miss = float(np.sum(~pe & oe))
    cn = float(np.sum(~pe & ~oe))
    tot = hits + fa + miss + cn
    csi = hits / (hits + miss + fa) if (hits + miss + fa) else float("nan")
    pod = hits / (hits + miss) if (hits + miss) else float("nan")
    far = fa / (hits + fa) if (hits + fa) else float("nan")
    freq = (hits + fa) / tot if tot else float("nan")
    obs_freq = (hits + miss) / tot if tot else float("nan")
    rnd = (hits + miss) * (hits + fa) / tot if tot else float("nan")
    ets = ((hits - rnd) / (hits + miss + fa - rnd)) if tot and (hits + miss + fa - rnd) else float("nan")
    denom = ((hits + miss) * (miss + cn) + (hits + fa) * (fa + cn))
    hss = 2 * (hits * cn - miss * fa) / denom if denom else float("nan")
    return {"CSI": csi, "POD": pod, "FAR": far, "ETS": ets, "HSS": hss,
            "FREQ": freq, "OBS_FREQ": obs_freq,
            "hits": hits, "fa": fa, "miss": miss, "cn": cn}


def all_metrics(pred: np.ndarray, obs: np.ndarray, thresholds: Iterable[float]) -> Dict[str, float]:
    out = {"RMSE": rmse(pred, obs), "MAE": mae(pred, obs), "BIAS": bias(pred, obs),
           "R2": r2(pred, obs), "R": pearson(pred, obs)}
    for t in thresholds:
        c = contingency(pred, obs, t)
        for k in ("CSI", "POD", "FAR", "ETS", "HSS", "FREQ", "OBS_FREQ"):
            out[f"{k}@{t}"] = c[k]
    return out


# --------------------------------------------------------------- significance
def diebold_mariano(e1: np.ndarray, e2: np.ndarray, power: int = 2) -> Tuple[float, float]:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold (HLN) correction.

    e1, e2 : per-start-date loss sequences (e.g. daily MSE) of forecast 1 and 2.
    Returns (statistic, two-sided p-value).  Negative statistic => forecast 1 has
    the smaller loss.
    """
    from scipy import stats
    e1 = np.asarray(e1, float)
    e2 = np.asarray(e2, float)
    m = np.isfinite(e1) & np.isfinite(e2)
    e1, e2 = e1[m], e2[m]
    n = len(e1)
    d = e2 - e1                      # >0 means model 1 better
    dbar = d.mean()
    gamma0 = np.mean((d - dbar) ** 2)
    k = 1
    var = gamma0
    # Newey-West long-run variance with lag = 5
    for lag in range(1, 6):
        g = np.mean((d[lag:] - dbar) * (d[:-lag] - dbar))
        var += 2 * (1 - lag / 6.0) * g
    if var <= 0:
        return float("nan"), float("nan")
    stat = dbar / np.sqrt(var / n)
    stat = stat * np.sqrt((n + 1 - 2 + 1) / n)          # HLN correction
    p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    return float(stat), float(p)


def block_bootstrap_ci(pred1: np.ndarray, pred2: np.ndarray, obs: np.ndarray,
                       n_boot: int = 1000, block: int = 7, seed: int = 0,
                       metric: str = "RMSE") -> Tuple[float, float, float]:
    """Moving-block bootstrap CI for (metric2 - metric1), clustered by start date.

    pred1, pred2, obs : [n_dates, n_cells] arrays of lead-averaged fields.
    """
    rng = np.random.default_rng(seed)
    n = len(obs)
    fn = rmse if metric == "RMSE" else mae
    point = fn(pred2, obs) - fn(pred1, obs)
    boots = []
    n_blocks = int(np.ceil(n / block))
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        boots.append(fn(pred2[idx], obs[idx]) - fn(pred1[idx], obs[idx]))
    boots = np.asarray(boots)
    return float(point), float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    items = sorted([(k, v) for k, v in pvals.items() if np.isfinite(v)], key=lambda x: x[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        out[k] = adj
        prev = adj
    return out