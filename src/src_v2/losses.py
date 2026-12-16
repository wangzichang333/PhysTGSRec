"""losses.py -- uncertainty-aware adaptive weighting of the data and physics terms.

Six weighting strategies are compared in Table 6 of the manuscript:

  fixed_0.1     L = L_data + 0.1 * L_phys                       (static baseline)
  linear_warmup L = L_data + lam(t) * L_phys, lam ramps 0 -> lam_base over 30 %
                of training and is then held constant
  kendall       Homoscedastic uncertainty weighting (Kendall et al., 2018):
                L = sum_k exp(-s_k) L_k + s_k, with s_k learned log-variances
  mc_dropout    (this study) the physics weight is set, at every step, from the
                *epistemic* uncertainty of the model itself: M stochastic
                forward passes give the predictive variance sigma^2; the weight
                is lam = lam_b * sigma2_ref / (sigma2_ref + sigma^2) so that the
                constraint is enforced where the network is confidently wrong
                and relaxed where the ensemble is already uncertain.
  pctct_only    physics *modulation* only (no physics loss): L = L_data
  physloss_only physics loss only (no PC-TCT modulation): L = L_data + MC weight
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn

from .config import PROTOCOL


class WeightScheduler:
    def __init__(self, scheme: str, model: nn.Module, steps_per_epoch: int,
                 total_epochs: int):
        self.scheme = scheme
        self.step = 0
        self.steps_per_epoch = steps_per_epoch
        self.total_epochs = total_epochs
        self.sigma2_ref = None
        self.log_s = nn.Parameter(torch.zeros(2)) if scheme == "kendall" else None
        if self.log_s is not None:
            model.register_parameter("log_s", self.log_s)

    def lam(self, sigma2: torch.Tensor | None = None) -> Tuple[torch.Tensor, Dict[str, float]]:
        b = PROTOCOL.lam_base
        info = {"lam": b}
        if self.scheme == "fixed_0.1":
            return b, info
        if self.scheme == "linear_warmup":
            warm = max(1, int(0.30 * self.steps_per_epoch * self.total_epochs))
            lam = b * min(1.0, self.step / warm)
            return max(PROTOCOL.lam_min, lam), {"lam": lam}
        if self.scheme in ("mc_dropout", "physloss_only"):
            if sigma2 is None:
                return b, info
            s2 = float(sigma2.detach().mean())
            if self.sigma2_ref is None:
                self.sigma2_ref = s2 + 1e-8
            lam = b * self.sigma2_ref / (self.sigma2_ref + s2)
            lam = float(min(PROTOCOL.lam_max, max(PROTOCOL.lam_min, lam)))
            info.update({"lam": lam, "sigma2": s2, "sigma2_ref": self.sigma2_ref})
            return lam, info
        if self.scheme == "pctct_only":
            return 0.0, {"lam": 0.0}
        if self.scheme == "kendall":
            return 1.0, info
        return b, info


def combine(l_data: torch.Tensor, l_phys: torch.Tensor, lam: float,
            scheme: str, log_s: torch.Tensor | None) -> torch.Tensor:
    if scheme == "kendall" and log_s is not None:
        # L = exp(-s1) L1 + s1 + exp(-s2) L2 + s2, anchored so that s=0 equals the
        # fixed 1.0 / lam_base starting point
        return (torch.exp(-log_s[0]) * l_data + log_s[0]
                + torch.exp(-log_s[1]) * PROTOCOL.lam_base * l_phys + log_s[1])
    return l_data + lam * l_phys


def mc_predictive_variance(forward_fn, x, phys, M: int = PROTOCOL.mc_samples) -> torch.Tensor:
    """Stochastic forward passes with dropout active -> predictive variance [B]."""
    saved = []
    for m in forward_fn.modules():
        if isinstance(m, nn.Dropout) or isinstance(m, nn.Dropout2d):
            saved.append((m, m.training))
            m.train()
    try:
        outs = [forward_fn(x, phys) for _ in range(M)]
    finally:
        pass  # training-mode flag restored below by the caller's next m.train()/eval()
    stack = torch.stack(outs, 0)                    # [M,B,H,La,Lo]
    return stack.var(0).mean(dim=(1, 2, 3))          # [B]


def symmetric_quantile_loss(pred: torch.Tensor, obs: torch.Tensor, q: float = 0.9) -> torch.Tensor:
    """Optional heavy-rain variant: blend of MSE and an upper quantile loss."""
    err = obs - pred
    ql = torch.maximum(q * err, (q - 1.0) * err)
    return ql.mean()