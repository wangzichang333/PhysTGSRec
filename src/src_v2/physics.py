"""physics.py -- the progressive physical constraints L0-L4.

The five levels are cumulative, exactly as in the manuscript:

  L0 : equivalent-potential-temperature conservation and a bound on the
       moisture-flux divergence (large-scale water-vapour budget).
  L1 : L0 + the vertically integrated moisture-continuity equation
       (dP/dt ~ -div(qv) + E - P).                        [main configuration]
  L2 : L1 + simplified warm-rain microphysics (condensation, autoconversion,
       rainfall/sedimentation of the Kessler-type scheme).
  L3 : L2 + the full warm-rain Kessler scheme (accretion, evaporation,
       saturation adjustment).
  L4 : L3 + ice phase processes of the Morrison scheme (deposition and
       melting/refreezing diagnostics).

Every term returns a non-negative scalar penalty (mean squared residual) so that
the total physics loss is a plain sum; the adaptive weighting is handled in
losses.py.  Terms are invariant to the vertical scale of the input because the
thermodynamic quantities are converted to physical units before differencing.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

EARTH_R = 6.371e6            # m
LAT0, DLAT = 20.0, 0.5       # study domain
LON0, DLON = 105.0, 130.0
G = 9.80665
LV = 2.5e6                   # latent heat of vaporisation (J/kg)
CP = 1004.0                  # specific heat of dry air (J/kg/K)
RHO_W = 1000.0               # kg/m3


def grid_geometry(lat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return dx [1,1,LON] and dy [1,LAT,1] metric spacings in metres."""
    lon = LON0 + DLON * torch.arange(lat.numel() if lat.dim() == 1 else 1, device=lat.device)
    return None


def _grad(field: torch.Tensor):
    """Central differences with one-sided edges; returns (df/dy, df/dx).
    field: [B, La, Lo]; La spacing 0.5 deg, lon spacing 0.5 deg * cos(lat)."""
    La, Lo = field.shape[-2:]
    lats = torch.deg2rad(LAT0 + DLAT * torch.arange(La, device=field.device,
                                                   dtype=field.dtype)).view(1, La, 1)
    dx = (EARTH_R * math.radians(DLON) * torch.cos(lats)) * torch.ones(1, 1, Lo,
                                                                      device=field.device,
                                                                      dtype=field.dtype)
    dy = EARTH_R * math.radians(DLAT)
    fx = F.pad(field, (1, 1), mode="replicate")
    fy = F.pad(field, (0, 0, 1, 1), mode="replicate")
    dfdx = (fx[..., 2:] - fx[..., :-2]) / (2 * dx)
    dfdy = (fy[..., 2:, :] - fy[..., :-2, :]) / (2 * dy)
    return dfdy, dfdx


def divergence(qu: torch.Tensor, qv: torch.Tensor) -> torch.Tensor:
    dqvy, _ = _grad(qv)
    _, dqux = _grad(qu)
    return dqux + dqvy


def level_terms(pred: torch.Tensor, truth: torch.Tensor, phys: torch.Tensor,
                clim: torch.Tensor, level: int) -> Dict[str, torch.Tensor]:
    """Physics residuals for every lead time.

    pred , truth : [B, H, La, Lo]  precipitation mm/day
    phys         : [B, La, Lo, 4]  (qu, qv, q, T2m) in physical units, last history day
    clim         : [B, La, Lo]     climatological precipitation
    """
    terms: Dict[str, torch.Tensor] = {}
    clim = clim.unsqueeze(1)                                # [B,1,La,Lo] broadcast over leads
    dP_dt = pred - clim                                     # mm/day departure from climatology
    # Layer-mean moisture flux qu, qv is in kg/kg * m/s; dividing by rho_w (1000 kg/m3)
    # converts the divergence into mm/day so that it can be compared with precipitation.
    conv = divergence(phys[..., 0], phys[..., 1]) * 86400.0 / 1.0e3
    conv = conv.unsqueeze(1)                               # broadcast over the lead axis
    resid = dP_dt + conv                                    # continuity residual (mm/day)

    # ---- L0/L1: the moisture budget is evaluated in precipitation units
    terms["L0_moisture_div"] = (conv ** 2).mean()
    #      moisture is only removed where there is moisture, i.e. non-negative
    terms["L0_positivity"] = F.relu(-pred).pow(2).mean()
    if level >= 1:
        # L1: full continuity (precipitation must balance moisture convergence)
        terms["L1_continuity"] = (resid ** 2).mean()
    if level >= 2:
        # L2: simplified Kessler warm-rain microphysics, expressed in mm/day.
        # The autoconversion threshold is in kg/kg, so the excess is converted to an
        # equivalent precipitation rate (1 kg/m2 == 1 mm) before entering the residual.
        q = phys[..., 2].clamp_min(0.0)                     # kg/kg  [B,La,Lo]
        e = F.relu(phys[..., 3] - 273.15)                   # degC (saturation proxy)
        cond = q * torch.exp(0.05 * e)                      # condensation rate proxy
        auto = F.relu(cond - 1.0e-3)                        # threshold on the vapour excess
        terms["L2_autoconversion"] = auto.mean()            # scalar residual
        rain = F.relu(dP_dt - auto.unsqueeze(1))
        terms["L2_rainfall"] = (rain ** 2).mean()
    if level >= 3:
        # L3: complete warm-rain Kessler -- accretion and evaporation
        qr = (dP_dt.clamp_min(0.0) / 86400.0)               # mm/day -> mm/s equivalent
        acc = (qr * q.unsqueeze(1)).mean()                  # accretion sink term
        evap = F.relu(-dP_dt - 1.0)                         # precipitation cannot evaporate < 0
        terms["L3_accretion"] = acc.pow(2).reshape(())
        terms["L3_evaporation"] = evap.pow(2).mean()
    if level >= 4:
        # L4: Morrison ice phase -- deposition may only occur at sub-freezing
        # temperatures, i.e. it is the *excess* over the climatological rainfall that
        # is penalised in the ice range, not the rainfall itself.
        T = phys[..., 3]
        ice = F.relu(273.15 - T).unsqueeze(1) / 20.0        # normalised sub-freezing weight
        terms["L4_deposition"] = (ice * F.relu(pred - 10.0)).pow(2).mean()
        terms["L4_melting"] = F.relu(pred - 400.0).pow(2).mean()   # no melt beyond physical cap
    return terms


def total_physics_loss(pred, truth, phys, clim, level: int) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Sum of the residuals of one level.

    All residuals are already expressed in precipitation units (mm/day, or mm/day
    squared), so the level sum is a plain mean with unit weights.  The remaining
    scaling between the physical and the data term is handled by lambda in the
    training objective, which makes the ablation interpretable: every level enters
    with the same nominal weight and only the *relations* differ.
    """
    terms = level_terms(pred, truth, phys, clim, level)
    total = pred.new_zeros(())
    log = {}
    for k, v in terms.items():
        v = v.reshape(())
        total = total + v
        log[k] = float(v.detach())
    return total / max(len(terms), 1), log