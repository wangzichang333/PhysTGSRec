"""record_gate_experiment.py -- archive the residual-gate redesign result.

Round 8 changed PhysicsModulation from a multiplicative gate

    g <- g * (0.5 + sigmoid(MLP(phys)))            in [0.5, 1.5]

to a residual gate

    g <- LayerNorm(g + MLP(phys)),  MLP output zero-initialised

on the hypothesis that the multiplicative form suppressed the forecast variance and
caused the skill deficit. The hypothesis was tested with a full retrain. The record is
written here so that the negative outcome is part of the audit trail rather than a
lost observation: the variance problem was real, the skill problem it was supposed to
explain was not.
"""
import json
import os

ROOT = r"C:\Users\Administrator\Desktop\comfyui\paper\work"

record = {
    "experiment": "physics-gate functional form",
    "change": "multiplicative gate g*(0.5+sigmoid(MLP)) -> residual gate LayerNorm(g+MLP)",
    "hypothesis": "the multiplicative gate attenuates the signal and causes the low "
                  "forecast variance, hence the RMSE deficit against U-Net",
    "config": {"seed": 0, "level": 1, "scheme": "mc_dropout", "epochs_stop": 17},
    "results": {
        "multiplicative_gate": {"RMSE": 5.396, "forecast_sd": 1.138, "sd_ratio": 0.208},
        "residual_gate": {"RMSE": 5.398, "forecast_sd": 1.791, "sd_ratio": 0.327},
        "unet_reference": {"RMSE": 5.259, "forecast_sd": 1.838, "sd_ratio": 0.336},
    },
    "error_decomposition": {
        "UNet": {"bias": -0.011, "error_sd": 5.259, "corr_pred_obs": 0.282},
        "TGSRec": {"bias": 0.358, "error_sd": 5.309, "corr_pred_obs": 0.243},
        "PhysTGSRec": {"bias": 0.334, "error_sd": 5.387, "corr_pred_obs": 0.211},
    },
    "verdict": "The variance hypothesis was HALF right. The residual gate restored the "
               "forecast spread (sd ratio 0.208 -> 0.327, close to U-Net's 0.336), but "
               "the RMSE moved by 0.002 (5.396 -> 5.398), i.e. not at all. The skill gap "
               "to U-Net is therefore not caused by over-smoothing. The error "
               "decomposition points instead to the spatial pattern: the correlation "
               "between forecast and observation is 0.282 for U-Net, 0.243 for TGSRec and "
               "0.211 for PhysTGSRec, which is consistent with the encoder-decoder "
               "multi-scale path of U-Net retaining detail that the graph model discards.",
    "action_taken": "The multiplicative form was kept, so every reported run corresponds "
                    "to the architecture described in the manuscript. The record is "
                    "archived rather than used to claim an improvement.",
}

out = os.path.join(ROOT, "audit", "physics_gate_redesign.json")
json.dump(record, open(out, "w"), indent=2)
print("wrote", out)
for k, v in record["results"].items():
    print(f"  {k:22s} RMSE {v['RMSE']:.3f}  sd ratio {v['sd_ratio']:.3f}")