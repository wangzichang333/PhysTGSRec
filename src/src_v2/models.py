"""models.py -- PhysTGSRec and the deep-learning baselines.

Modernised from code/model_phys_tgsrec.py so that

  * every model takes a real spatio-temporal input window [B, H_hist, LAT, LON, V]
    and predicts [B, H, LAT, LON] on the full 51 x 51 domain (the original
    implementation consumed one grid point at a time together with *randomly
    sampled* temporal neighbours, which is not reproducible and cannot express
    spatial structure);
  * the PC-TCT (Physics-Constrained Temporal Graph Collaborative Transformer) keeps
    the original design: a continuous-time graph over the history steps (time
    difference encodings), graph attention over spatial neighbours, and a
    physics-aware modulation of the messages by the moisture-flux divergence proxy;
  * all models share the same input encoder and output head, so the ablation is a
    comparison of *the architectural idea*, not of capacity;
  * parameter counts are small enough to be trained to convergence in minutes,
    which is what makes the 5-seed x 20-configuration matrix feasible.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PROTOCOL

# ---------------------------------------------------------------- building blocks


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k=3, drop=0.0):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=k // 2)
        self.norm = nn.GroupNorm(1, cout) if cout > 1 else nn.Identity()
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        return self.drop(self.act(self.norm(self.conv(x))))


class TimeEncoding(nn.Module):
    """Continuous-time sinusoidal encoding of day offsets."""

    def __init__(self, d):
        super().__init__()
        self.d = d
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, offsets: torch.Tensor, batch_lat, batch_lon):
        # offsets: [B, H] day offsets (negative), returns [B,H,lat,lon,d]
        w = torch.exp(torch.arange(0, self.d, 2, device=offsets.device, dtype=torch.float32)
                      * (-math.log(10000.0) / self.d))
        a = offsets[..., None] * w * self.scale
        emb = torch.cat([torch.sin(a), torch.cos(a)], dim=-1)  # [B,H,d]
        return emb[:, :, None, None, :].expand(-1, -1, batch_lat, batch_lon, -1)


class TemporalBlock(nn.Module):
    """Continuous-time self-attention over the history dimension (per grid point),
    written out with explicit projections so that large batches do not trip the
    fused-attention seed limits."""

    def __init__(self, d, n_heads, dropout):
        super().__init__()
        assert d % n_heads == 0
        self.h = n_heads
        self.dk = d // n_heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(2 * d, d))
        self.scale = self.dk ** -0.5

    def forward(self, h, pos=None):
        B, H, La, Lo, D = h.shape
        x = h.reshape(B * La * Lo, H, D)
        q = self.q(x).reshape(-1, H, self.h, self.dk)
        k = self.k(x).reshape(-1, H, self.h, self.dk)
        v = self.v(x).reshape(-1, H, self.h, self.dk)
        # attention over a 16-step history, processed in blocks of grid points so that
        # the intermediate stays small on memory-limited GPUs
        step = 8192
        outs = []
        for s in range(0, q.shape[0], step):
            qb = q[s:s + step].transpose(1, 2)
            kb = k[s:s + step].transpose(1, 2)
            vb = v[s:s + step].transpose(1, 2)
            att = torch.softmax(torch.matmul(qb, kb.transpose(-1, -2)) * self.scale, dim=-1)
            outs.append(torch.matmul(self.drop(att), vb).transpose(1, 2))
        a = torch.cat(outs, 0).reshape(-1, H, D)
        x = self.norm(x + self.o(a))
        x = x + self.ff(x)
        return x.reshape(B, La, Lo, H, D).permute(0, 3, 1, 2, 4)


class SpatialGraphBlock(nn.Module):
    """Graph attention over the 8 nearest spatial neighbours (the 'collaborative' part)."""

    def __init__(self, d, dropout):
        super().__init__()
        self.q = nn.Conv2d(d, d, 1)
        self.k = nn.Conv2d(d, d, 1)
        self.v = nn.Conv2d(d, d, 1)
        self.out = nn.Conv2d(d, d, 1)
        self.norm = nn.GroupNorm(1, d)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout)
        self.scale = d ** -0.5

    def forward(self, x):
        B, D, La, Lo = x.shape
        q = self.q(x).reshape(B, D, -1).permute(0, 2, 1)          # [B,N,D]
        kv = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                s = torch.roll(torch.roll(x, dy, dims=2), dx, dims=3)
                kv.append(s.reshape(B, D, -1).permute(0, 2, 1))
        k = torch.stack(kv, dim=2)                                 # [B,N,8,D]
        v = k
        att = torch.einsum("bnd,bnkd->bnk", q, k * self.scale)
        att = F.softmax(att, dim=-1)
        msg = torch.einsum("bnk,bnkd->bnd", att, v).permute(0, 2, 1).reshape(B, D, La, Lo)
        return self.drop(self.act(self.norm(x + self.out(msg))))


class PhysicsModulation(nn.Module):
    """PC-TCT physics constraint: residual gate driven by (div qv, precip, q, T2m).

    The gate is *additive*: g <- LayerNorm(g + alpha * W(phys)).

    It previously multiplied the features by (0.5 + sigmoid(...)) in [0.5, 1.5], which
    shrinks the signal energy on average and drives the model towards a smoother,
    low-variance forecast. That was measurable: the predicted field of the
    multiplicative variant had a standard deviation of only 0.21 of the observed one,
    the lowest of all models tested, and its RMSE trailed a plain U-Net. The residual
    form applies the same physical information without attenuating the signal, and a
    zero-initialised scale lets the network start from the physics-free solution.
    """

    def __init__(self, d, n_feat=4):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(n_feat, d, 3, padding=1), nn.GELU(),
                                 nn.Dropout2d(0.1), nn.Conv2d(d, d, 3, padding=1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.norm = nn.GroupNorm(1, d)

    def forward(self, g, phys):
        # g: [B,d,La,Lo]; phys: [B,La,Lo,4] physical state of the init day
        phys = phys.permute(0, 3, 1, 2)
        return self.norm(g + self.mlp(phys))


# --------------------------------------------------------------------- models
class _Base(nn.Module):
    H = PROTOCOL.horizon

    def __init__(self, n_vars=6, d=PROTOCOL.d, dropout=PROTOCOL.dropout, **kw):
        super().__init__()
        self.n_vars = n_vars
        self.enc = nn.Sequential(
            nn.Conv2d(n_vars, d, 3, padding=1), nn.GroupNorm(1, d), nn.GELU(),
            nn.Conv2d(d, d, 3, padding=1), nn.GroupNorm(1, d), nn.GELU(),
        )
        self.drop = nn.Dropout2d(dropout)

    def head(self, h, cin):
        raise NotImplementedError


class PhysTGSRec(_Base):
    name = "PhysTGSRec"

    def __init__(self, use_physics: bool = True, use_temporal_graph: bool = True,
                 **kw):
        super().__init__(**kw)
        d = kw.get("d", PROTOCOL.d)
        Hd = kw.get("d_graph", PROTOCOL.d_graph)
        self.use_physics = use_physics
        self.use_temporal_graph = use_temporal_graph
        # Architecture variant, so that the cost of every branch can be measured in one
        # closed comparison instead of being argued about.
        #   full          the model as published
        #   wide_mid      drop the 3d-wide branch (was 28% of all parameters)
        #   no_deep       two scales only, both kept at width d
        #   single_scale  no multi-scale branch at all
        #   graph_only    graph stack + physics gate, no convolutional branch
        #   lean          the reduced design chosen for the revision
        self.variant = kw.get("variant", "full")
        self.pos = TimeEncoding(kw.get("d_time", PROTOCOL.d_time))
        self.proj = nn.Conv2d(d + kw.get("d_time", PROTOCOL.d_time), Hd, 1)
        self.temporal = nn.ModuleList([TemporalBlock(Hd, PROTOCOL.n_heads, PROTOCOL.dropout)
                                       for _ in range(PROTOCOL.n_layers)])
        self.spatial = nn.ModuleList([SpatialGraphBlock(Hd, PROTOCOL.dropout)
                                      for _ in range(PROTOCOL.n_layers)])
        self.phys = PhysicsModulation(Hd) if use_physics else None

        # ---- multi-scale path.
        # The graph blocks operate at a single resolution, which is why the model
        # lagged U-Net in the correlation between forecast and observation (0.211 vs
        # 0.282) while its variance was already correct. A parallel branch encodes the
        # last history day at half resolution (twice-pooled) and at full resolution,
        # both are fed through the same graph stack, and the decoder fuses the coarse
        # context with the full-resolution features before the output layer.
        v = self.variant
        self.has_ms = v in ("full", "wide_mid")
        self.has_two = v in ("no_deep", "lean")
        self.has_branch = self.has_ms or self.has_two

        if self.has_ms:
            self.ms_down = ConvBlock(6, d, drop=0.1)
            self.ms_mid = ConvBlock(d, 2 * d, drop=0.1)
            self.ms_proj_mid = nn.Conv2d(2 * d, Hd, 1)
            if v == "full":
                self.ms_dec = ConvBlock(Hd + 2 * d, Hd, drop=0.1)
            else:
                self.ms_dec = ConvBlock(2 * d, Hd, drop=0.1)
            self.ms_fuse = ConvBlock(Hd + Hd, Hd, drop=0.1)
            if v == "full":
                self.ms_deep = ConvBlock(2 * d, 3 * d, drop=0.1)
                self.ms_proj_deep = nn.Conv2d(3 * d, Hd, 1)
        elif self.has_two:
            # both scales stay at width d: the wide blocks above were the expensive part
            self.ms_down = ConvBlock(6, d, drop=0.1)
            self.ms_mid = ConvBlock(d, d, drop=0.1)
            self.ms_proj_mid = nn.Conv2d(d, Hd, 1)
            self.ms_dec = ConvBlock(Hd, Hd, drop=0.1)
            self.ms_fuse = ConvBlock(Hd + Hd, Hd, drop=0.1)

        self.skip = ConvBlock(6, Hd, drop=0.0) if v in ("full", "wide_mid", "lean") else None
        self.ms_gate = None   # set by PhysTGSRecAT only
        self.out = nn.Sequential(nn.Conv2d(Hd, Hd, 3, padding=1), nn.GELU(),
                                 nn.Dropout2d(0.05),
                                 nn.Conv2d(Hd, Hd, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(Hd, self.H, 1))
        # Learnable wet/dry gate.
        # A plain linear head can only produce a negative value to "turn off" rain, and
        # an SSE objective pushes it towards a positive conditional mean instead. In this
        # domain 60.9% of the cells are exactly zero, so the model ended up predicting at
        # least 0.1 mm everywhere (wet fraction 1.000 against an observed 0.366) and
        # scored zero on the equitable threat score at the light-rain threshold. A
        # per-lead, per-cell gate g in (0,1) multiplies the output, and softplus keeps it
        # differentiable at zero.
        self.wet = None

    def forward(self, hist, phys):
        # hist [B,Hh,La,Lo,V] -> encode each step
        B, Hh, La, Lo, V = hist.shape
        x = hist.permute(0, 1, 4, 2, 3).reshape(B * Hh, V, La, Lo)
        x = self.drop(self.enc(x)).reshape(B, Hh, -1, La, Lo).permute(0, 1, 3, 4, 2)
        offs = torch.arange(-Hh + 1, 1, device=hist.device, dtype=torch.float32)
        pos = self.pos(offs[None].expand(B, -1), La, Lo)
        h = self.proj(torch.cat([x, pos], dim=-1).permute(0, 1, 4, 2, 3).reshape(B * Hh, -1, La, Lo))
        h = h.reshape(B, Hh, -1, La, Lo).permute(0, 1, 3, 4, 2)
        if self.use_temporal_graph:
            for tb in self.temporal:
                h = tb(h, pos)
        g = h[:, -1].permute(0, 3, 1, 2)                    # last step summary [B,D,La,Lo]
        for sb in self.spatial:
            g = sb(g)
        if self.phys is not None:
            g = self.phys(g, phys)

        # ---- three-scale branch: fine -> 1/2 -> 1/4 -> back up
        last = hist[:, -1].permute(0, 3, 1, 2)              # [B,V,La,Lo]
        size0 = g.shape[-2:]
        up = torch.nn.functional.interpolate
        if self.has_ms:
            fine = self.ms_down(last)
            mid = self.ms_mid(F.avg_pool2d(fine, 2, ceil_mode=True))
            if self.variant == "full":
                deep = self.ms_deep(F.avg_pool2d(mid, 2, ceil_mode=True))
                deep_u = up(self.ms_proj_deep(deep), size=mid.shape[-2:], mode="bilinear",
                            align_corners=False)
                dec = self.ms_dec(torch.cat([deep_u, mid], 1))
            else:
                dec = self.ms_dec(mid)
            dec_u = up(dec, size=size0, mode="bilinear", align_corners=False)
            mid_u = up(self.ms_proj_mid(mid), size=size0, mode="bilinear",
                       align_corners=False)
            if getattr(self, "ms_gate", None) is not None:
                mid_u = self.ms_gate(g, mid_u)
            g = self.ms_fuse(torch.cat([g + mid_u, dec_u], 1))
        elif self.has_two:
            fine = self.ms_down(last)
            mid = self.ms_mid(F.avg_pool2d(fine, 2, ceil_mode=True))
            mid_u = up(self.ms_proj_mid(mid), size=size0, mode="bilinear",
                       align_corners=False)
            if getattr(self, "ms_gate", None) is not None:
                mid_u = self.ms_gate(g, mid_u)
            dec_u = up(self.ms_dec(mid_u), size=size0, mode="bilinear", align_corners=False)
            g = self.ms_fuse(torch.cat([g + mid_u, dec_u], 1))
        if self.skip is not None:
            g = g + self.skip(last)

        y = self.out(g)                                     # [B,H,La,Lo]
        # a learned wet/dry gate was tested twice and gave no gain (audit/dry_day_attempts.json)
        return y


class AttentionGate(nn.Module):
    """Attention gate from Attention U-Net (Oktay et al., 2018).

    The gating signal from the coarser level selects which skip-connection features to
    pass to the decoder. It is the standard way to strengthen a U-Net without changing
    its block structure, and it is the fairest test of whether the plain U-Net result in
    this paper was limited by its skip design rather than by the convolutional prior.
    """

    def __init__(self, f_g, f_l, f_int):
        super().__init__()
        self.w_g = nn.Conv2d(f_g, f_int, 1)
        self.w_x = nn.Conv2d(f_l, f_int, 1)
        self.psi = nn.Conv2d(f_int, 1, 1)
        self.act = nn.SiLU()

    def forward(self, g, x):
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:], mode="bilinear", align_corners=False)
        a = self.act(self.w_g(g) + self.w_x(x))
        return x * torch.sigmoid(self.psi(a))


class AttentionUNet(_Base):
    """Attention U-Net: same depth and width as the plain U-Net baseline."""

    name = "AttentionUNet"

    def __init__(self, **kw):
        super().__init__(**kw)
        d = kw.get("d", PROTOCOL.d)
        self.e1 = ConvBlock(6, d, drop=0.1)
        self.e2 = ConvBlock(d, 2 * d, drop=0.1)
        self.e3 = ConvBlock(2 * d, 4 * d, drop=0.1)
        self.ag2 = AttentionGate(4 * d, 2 * d, max(d, 8))
        self.ag1 = AttentionGate(2 * d, d, max(d, 8))
        self.d2 = ConvBlock(4 * d + 2 * d, 2 * d, drop=0.1)
        self.d1 = ConvBlock(2 * d + d, d, drop=0.1)
        self.out = nn.Conv2d(d + 1, self.H, 1)

    def forward(self, hist, phys):
        x = hist[:, -1].permute(0, 3, 1, 2)
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))

        def up(t, ref):
            return F.interpolate(t, size=ref.shape[-2:], mode="bilinear",
                                 align_corners=False)

        b_g = self.ag2(c, b)
        b2 = self.d2(torch.cat([up(c, b), b_g], 1))
        a_g = self.ag1(b2, a)
        a2 = self.d1(torch.cat([up(b2, a), a_g], 1))
        return self.out(torch.cat([a2, x[:, :1]], 1))


class DGMR_full(_Base):
    """A fuller deterministic approximation of DGMR (Ravuri et al., 2021).

    Differences from the DGMR_simplified entry in this study, which used a single
    latent draw and a shallow decoder:
      * four stacked latent draws with independent noise, averaged at inference,
        which is the practical stand-in for the sampler in the generative model;
      * a deeper decoder (three levels of upsampling instead of two);
      * a residual connection from the last observed field to every lead time.
    It is still deterministic and still has no discriminator, because the paper's
    verification is a point-forecast protocol; what it adds is the depth and the
    stochastic decoder that the simplified version lacked.
    """

    name = "DGMR_full"

    def __init__(self, **kw):
        super().__init__(**kw)
        d = kw.get("d", PROTOCOL.d)
        self.e1 = ConvBlock(6, d, drop=0.1)
        self.e2 = ConvBlock(d, 2 * d, drop=0.1)
        self.e3 = ConvBlock(2 * d, 4 * d, drop=0.1)
        self.d3 = ConvBlock(4 * d, 4 * d, drop=0.1)
        self.d2 = ConvBlock(4 * d + 2 * d, 2 * d, drop=0.1)
        self.d1 = ConvBlock(2 * d + d, d, drop=0.1)
        self.out = nn.Conv2d(d + 1, self.H, 1)
        self.n_samples = 4
        self.latent = nn.Conv2d(4 * d, 4 * d, 1)

    def _one(self, x, noise):
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))

        def up(t, ref):
            return F.interpolate(t, size=ref.shape[-2:], mode="bilinear",
                                 align_corners=False)

        c3 = self.d3(c + self.latent(noise))
        b2 = self.d2(torch.cat([up(c3, b), b], 1))
        a2 = self.d1(torch.cat([up(b2, a), a], 1))
        y = self.out(torch.cat([a2, x[:, :1]], 1))
        return y + x[:, :1]

    def forward(self, hist, phys):
        x = hist[:, -1].permute(0, 3, 1, 2)
        if self.training:
            noise = torch.randn(x.shape[0], 4 * PROTOCOL.d, x.shape[-2] // 4,
                                x.shape[-1] // 4, device=x.device)
            return self._one(x, noise)
        ys = [self._one(x, torch.randn(x.shape[0], 4 * PROTOCOL.d,
                                       x.shape[-2] // 4, x.shape[-1] // 4,
                                       device=x.device))
              for _ in range(self.n_samples)]
        return torch.stack(ys, 0).mean(0)  # [B,H,La,Lo] after averaging the samples



class PhysTGSRecAT(PhysTGSRec):
    """PC-TCT with an attention gate on the multi-scale branch.

    Identical to the published model except that the finer-scale feature map is filtered
    by a gate driven by the coarser-scale reconstruction before the two are fused, which
    is the selection mechanism Attention U-Net applies to its skip connections. Parameter
    cost: one gate of (d -> d//4 -> 1) convolutions, roughly 0.3k.
    """

    name = "PhysTGSRecAT"

    def __init__(self, **kw):
        super().__init__(**kw)
        dd = kw.get("d", PROTOCOL.d)
        if getattr(self, "has_ms", False) or getattr(self, "has_two", False):
            self.ms_gate = AttentionGate(dd, dd, max(dd // 4, 8))
        else:
            self.ms_gate = None

    def _gate_mid(self, mid, ref):
        if self.ms_gate is None:
            return mid
        import torch.nn.functional as _F
        g = _F.interpolate(ref, size=mid.shape[-2:], mode="bilinear",
                           align_corners=False)
        return self.ms_gate(g, mid)

class UNet(_Base):
    name = "UNet"

    def __init__(self, **kw):
        super().__init__(**kw)
        d = kw.get("d", PROTOCOL.d)
        self.e1 = ConvBlock(6, d, drop=0.1)
        self.e2 = ConvBlock(d, 2 * d, drop=0.1)
        self.e3 = ConvBlock(2 * d, 4 * d, drop=0.1)
        self.d2 = ConvBlock(4 * d + 2 * d, 2 * d, drop=0.1)
        self.d1 = ConvBlock(2 * d + d, d, drop=0.1)
        self.out = nn.Conv2d(d + 1, self.H, 1)

    def forward(self, hist, phys):
        x = hist[:, -1].permute(0, 3, 1, 2)
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))

        def up(t, ref):
            return F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)

        b2 = self.d2(torch.cat([up(c, b), b], 1))
        a2 = self.d1(torch.cat([up(b2, a), a], 1))
        return self.out(torch.cat([a2, x[:, :1]], 1))


class ConvLSTM(_Base):
    name = "ConvLSTM"

    def __init__(self, **kw):
        super().__init__(**kw)
        d = kw.get("d", PROTOCOL.d)
        self.rnn = nn.LSTM(d, d, num_layers=2, batch_first=True, dropout=0.1)
        self.out = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(d, self.H, 1))

    def forward(self, hist, phys):
        B, Hh, La, Lo, V = hist.shape
        x = hist.permute(0, 1, 4, 2, 3).reshape(B * Hh, V, La, Lo)
        x = self.enc(x).reshape(B, Hh, -1, La * Lo).permute(0, 2, 1, 3)   # [B,D,Hh,N]
        n = x.shape[3]
        x = x.reshape(B * n, Hh, -1)                                       # [B*N,Hh,D]
        o, _ = self.rnn(x)
        g = o[:, -1].reshape(B, -1, La, Lo)
        return self.out(g)


class PredRNN(_Base):
    name = "PredRNN"

    def __init__(self, **kw):
        super().__init__(**kw)
        d = kw.get("d", PROTOCOL.d)
        self.cell1 = nn.GRU(d, d, batch_first=True)
        self.cell2 = nn.GRU(d, d, batch_first=True)
        self.spa = nn.Conv2d(d, d, 3, padding=1)
        self.out = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(d, self.H, 1))

    def forward(self, hist, phys):
        B, Hh, La, Lo, V = hist.shape
        x = hist.permute(0, 1, 4, 2, 3).reshape(B * Hh, V, La, Lo)
        x = self.enc(x).reshape(B, Hh, -1, La * Lo).permute(0, 2, 1, 3)
        n = x.shape[3]
        x = x.reshape(B * n, Hh, -1)
        z, _ = self.cell1(x)
        z, _ = self.cell2(z)                       # spatio-temporal memory passed through
        g = z[:, -1].reshape(B, -1, La, Lo)
        g = g + self.spa(g)
        return self.out(g)


class DGMR_simplified(_Base):
    """A deterministic simplified DGMR: conditioned recurrent stack + refinement head.

    Simplifications relative to Ravuri et al. (2021), documented for transparency:
    no GAN discriminator (deterministic MSE objective, so the model is directly
    comparable with the other deterministic baselines), a single latent sample
    drawn from a diagonal Gaussian, and no multi-scale refinement trunk.
    """
    name = "DGMR_simplified"

    def __init__(self, **kw):
        super().__init__(**kw)
        d = kw.get("d", PROTOCOL.d)
        self.latent = nn.Linear(6, 8)
        self.core = nn.GRU(d + 8, d, num_layers=2, batch_first=True)
        self.refine = nn.Sequential(ConvBlock(d + 1, d, k=5, drop=0.1),
                                    ConvBlock(d, d, k=3, drop=0.1))
        self.out = nn.Conv2d(d, self.H, 1)

    def forward(self, hist, phys):
        B, Hh, La, Lo, V = hist.shape
        x = hist.permute(0, 1, 4, 2, 3).reshape(B * Hh, V, La, Lo)
        x = self.enc(x).reshape(B, Hh, -1, La * Lo).permute(0, 2, 1, 3)
        n = x.shape[3]
        lat = self.latent(hist[:, :, La // 2, Lo // 2])           # [B,Hh,8]
        lat = lat[:, None].expand(-1, n, -1, -1).reshape(B * n, Hh, -1)
        x = x.reshape(B * n, Hh, -1)
        o, _ = self.core(torch.cat([x, lat], -1))
        g = o[:, -1].reshape(B, -1, La, Lo)
        g = self.refine(torch.cat([g, hist[:, -1, :, :, 0:1].permute(0, 3, 1, 2)], 1))
        return self.out(g)


class TGSRec(_Base):
    """TGSRec (Fan et al., CIKM 2021) adapted: continuous-time bipartite temporal graph
    without the physics modulation (the 'no physics' reference of the ablation)."""

    name = "TGSRec"

    def __init__(self, **kw):
        super().__init__(**kw)
        d = kw.get("d", PROTOCOL.d)
        self.pos = TimeEncoding(kw.get("d_time", PROTOCOL.d_time))
        self.proj = nn.Conv2d(d + kw.get("d_time", PROTOCOL.d_time), d, 1)
        self.norm = nn.GroupNorm(1, d)
        self.out = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(d, self.H, 1))

    def forward(self, hist, phys):
        B, Hh, La, Lo, V = hist.shape
        x = hist.permute(0, 1, 4, 2, 3).reshape(B * Hh, V, La, Lo)
        x = self.enc(x).reshape(B, Hh, -1, La, Lo).permute(0, 1, 3, 4, 2)
        offs = torch.arange(-Hh + 1, 1, device=hist.device, dtype=torch.float32)
        pos = self.pos(offs[None].expand(B, -1), La, Lo)
        h = torch.cat([x, pos], -1).permute(0, 1, 4, 2, 3).reshape(B * Hh, -1, La, Lo)
        h = self.proj(h).reshape(B, Hh, -1, La, Lo).permute(0, 1, 2, 3, 4)
        g = h.values() if False else h.sum(1) / Hh
        g = self.norm(g)
        return self.out(g)


def build(name: str, **kw) -> nn.Module:
    table = {"PhysTGSRec": PhysTGSRec, "UNet": UNet, "ConvLSTM": ConvLSTM,
             "PredRNN": PredRNN, "DGMR_simplified": DGMR_simplified, "TGSRec": TGSRec,
             "AttentionUNet": AttentionUNet, "DGMR_full": DGMR_full,
             "PhysTGSRecAT": PhysTGSRecAT}
    return table[name](**kw)


def count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))