"""probe_gate_effect.py -- quantify how the physics gate changes forecast accuracy.

The ablation matrix (20 PhysTGSRec retrainings) cannot resolve differences that are
smaller than the seed spread, and each run costs 30-200 minutes. This probe answers
the underlying question directly on the frozen test block:

  * the trained L1 model (gate ON), and
  * the same weights with the gate switched OFF,

are scored with the identical verification code. The comparison isolates the effect
of the physics gate from every other source of variance, and is reported alongside
the seed spread so that the manuscript can state whether the effect is resolvable.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from src_v2.config import PROTOCOL, ROOT
from src_v2.data import PhysData
from src_v2.models import build
from src_v2 import metrics as M

torch.manual_seed(0)
data = PhysData(load_ifs=True)
land = data.land.astype(bool)
kd = os.path.join(ROOT, "runs", "main__PhysTGSRec__L1__mc_dropout__s0")
sd = torch.load(os.path.join(kd, "best.ckpt"), map_location="cpu", weights_only=False)["model"]
kw = dict(n_vars=6, d=PROTOCOL.d, d_graph=PROTOCOL.d_graph, d_time=PROTOCOL.d_time,
          dropout=PROTOCOL.dropout)

m_on = build("PhysTGSRec", use_physics=True, use_temporal_graph=True, **kw)
m_off = build("PhysTGSRec", use_physics=False, use_temporal_graph=True, **kw)
m_on.load_state_dict(sd, strict=True)
m_off.load_state_dict({k: v for k, v in sd.items() if not k.startswith("phys.")}, strict=True)
m_on.eval(); m_off.eval()

test = PROTOCOL.split_init_dates()["test"]
H = PROTOCOL.history
init = np.array([data.idx(d) for d in test])
idx = np.stack([np.arange(k - H + 1, k + 1) for k in init])
X = torch.from_numpy(data.x[idx].astype("float32"))


def phys_feats(dates):
    out = []
    for d in dates:
        i = data.idx(d)
        qu = data.raw[i, ..., 4] * data.raw[i, ..., 2]
        qv = data.raw[i, ..., 4] * data.raw[i, ..., 3]
        out.append(np.stack([qu, qv, data.raw[i, ..., 4], data.raw[i, ..., 1]], -1))
    return torch.from_numpy(np.stack(out)).float()


PH = phys_feats(test)
OBS = np.stack([np.where(land, data.y_obs[j + 1:j + 1 + PROTOCOL.horizon], np.nan)
                for j in init])


def predict(model):
    outs = []
    with torch.no_grad():
        for s in range(0, len(test), 32):
            outs.append(model(X[s:s + 32], PH[s:s + 32]).numpy())
    return np.concatenate(outs, 0)


PRED = {}
res = {}
for name, mdl in (("gate_on", m_on), ("gate_off", m_off)):
    p = np.where(land[None, None], predict(mdl), np.nan)
    PRED[name] = p
    res[name] = {"RMSE": M.rmse(p, OBS), "MAE": float(np.nanmean(np.abs(p - OBS))),
                 "CSI@1": M.contingency(p, OBS, 1.0)["CSI"]}

adiff = np.abs(PRED["gate_on"] - PRED["gate_off"])
mean_abs_diff = float(np.nanmean(adiff))
rel_pct = 100.0 * mean_abs_diff / float(np.nanmean(np.abs(PRED["gate_on"])))

print(f"{'variant':10s} {'RMSE':>7s} {'MAE':>7s} {'CSI@1':>7s}")
for k, v in res.items():
    print(f"{k:10s} {v['RMSE']:7.3f} {v['MAE']:7.3f} {v['CSI@1']:7.3f}")

# seed spread of the trained model, for scale
sp = []
for p_ in sorted(glob.glob(os.path.join(ROOT, "runs", "main__PhysTGSRec__*", "test_pred.npz"))):
    z = np.load(p_)
    pr = np.where(land[None, None], z["pred"], np.nan)
    sp.append(M.rmse(pr, OBS))
print(f"\nseed RMSE spread of the trained model: {min(sp):.3f} to {max(sp):.3f} "
      f"(spread {max(sp) - min(sp):.3f})")
print(f"gate effect  dRMSE(off - on): {res['gate_off']['RMSE'] - res['gate_on']['RMSE']:+.3f}")

out = os.path.join(ROOT, "audit", "physics_gate_effect.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump({"variants": res, "seed_rmse": sp,
           "mean_abs_diff": mean_abs_diff, "relative_change_pct": rel_pct,
           "dRMSE_gate_off_minus_on": res["gate_off"]["RMSE"] - res["gate_on"]["RMSE"],
           "note": "same weights, gate toggled; identical verification code"},
          open(out, "w"), indent=2)
print("wrote", out)