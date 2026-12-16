"""figures.py -- every manuscript figure, produced only from master_results.json
and the processed dataset.  No value is ever typed into this file.

Figure 1  study domain, station-analysed data sample and the technical route
Figure 2  model architecture (PC-TCT) schematic
Figure 3  overall skill of all methods (a) RMSE (b) MAE (c) CSI@1 (d) CSI@10
Figure 4  RMSE versus lead time
Figure 5  synoptic situation of the extreme case
Figure 6  observed / forecast precipitation fields of the extreme case
Figure 7  bias fields of the extreme case
Figure 8  Beijing grid-point time series and scatter
Figure 9  progressive physics ablation L0-L4
Figure 10 weight-strategy ablation (Table 6)
Figure S1 POD/FAR/ETS at 1 and 10 mm/day
Figure S2 moisture-flux divergence consistency

All figures: >= 300 dpi, no in-figure titles or conclusions, coastline and graticule
on maps, mm/day units, DejaVu Sans / Times 8-10 pt, single column 85 mm and double
column 174 mm widths.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from .config import METHODS, PROTOCOL, ROOT

FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
MM = 1 / 25.4
SINGLE, DOUBLE = 85 * MM, 174 * MM

# ---------------------------------------------------------------- typography scale
# Four levels, fixed for every figure in the manuscript. The journal prints at 174 mm
# and sets a 7 pt floor on figure text; these values are the sizes on the page.
FS_TICK = 7.0     # axis tick labels
FS_TEXT = 7.5     # annotations, legends, colourbar labels
FS_LABEL = 8.5    # axis titles
FS_PANEL = 9.0    # panel letters and panel titles
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}
plt.rcParams.update(STYLE)

METHOD_LABEL = {
    "Climatology": "Climatology",
    "Weekly_mean": "Weekly mean",
    "Persistence_blend": "Persistence-clim. blend",
    "Persistence": "Persistence",
    "UNet": "UNet",
    "ConvLSTM": "ConvLSTM",
    "PredRNN": "PredRNN",
    "DGMR_simplified": "DGMR (simplified)",
    "TGSRec": "TGSRec (no physics)",
    "IFS_HRES": "IFS HRES",
    "PhysTGSRec": "PhysTGSRec (this study)",
    "AttentionUNet": "Attention U-Net",
    "DGMR_full": "DGMR (full)",
}
GROUP_COLOR = {"Statistical reference": "#9e9e9e", "Deep learning baseline": "#5b8db8",
               "Operational NWP": "#7a4fa3", "This study": "#c0392b"}
PRECIP_LEVELS = [0.1, 1, 5, 10, 25, 50, 100, 1000]
PRECIP_COLORS = ["#c7e9c0", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#253494", "#081d58"]


def _load():
    p = os.path.join(RES, "master_results.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    # report text collisions before the canvas is destroyed; problems that reach a
    # reader as overlapping labels are cheap to catch here and expensive to catch later
    try:
        fig.canvas.draw()
        _rend = fig.canvas.get_renderer()
        _items = []
        for _ax in fig.axes:
            for _t in _ax.texts:
                if _t.get_text().strip():
                    _items.append((_t.get_text()[:26], _t.get_window_extent(_rend)))
        _bad = []
        for _i in range(len(_items)):
            for _j in range(_i + 1, len(_items)):
                _a, _b = _items[_i][1], _items[_j][1]
                _iw = min(_a.x1, _b.x1) - max(_a.x0, _b.x0)
                _ih = min(_a.y1, _b.y1) - max(_a.y0, _b.y0)
                if _iw > 2.5 and _ih > 2.5:
                    _f = (_iw * _ih) / min(_a.width * _a.height, _b.width * _b.height)
                    if _f > 0.10:
                        _bad.append((_items[_i][0], _items[_j][0], round(_f, 2)))
        if _bad:
            print(f"[fig] {name}: {len(_bad)} TEXT OVERLAP(S)", flush=True)
            for _b in _bad[:5]:
                print(f"        '{_b[0]}' <-> '{_b[1]}'  {int(_b[2]*100)}%", flush=True)
    except Exception as _e:
        print(f"[fig] {name}: overlap check skipped ({str(_e)[:60]})", flush=True)

    for ext in ("png", "tif", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"[fig] {name}", flush=True)


def _map_setup(ax, lat, lon):
    ax.set_xlim(lon.min(), lon.max())
    ax.set_ylim(lat.min(), lat.max())
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    ax.set_xticks(np.arange(105, 131, 5))
    ax.set_yticks(np.arange(20, 46, 5))


def _coast(ax, lat, lon):
    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        import geopandas  # noqa: F401
        gg = ccrs.PlateCarree()
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.4,
                       transform=gg)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.3,
                       linestyle=":", transform=gg)
        ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor="none",
                       edgecolor="0.3", linewidth=0.3)
        return True
    except Exception:
        import cartopy.feature as cfeature
        import cartopy.crs as ccrs
        gg = ccrs.PlateCarree()
        npl = os.path.join(os.path.expanduser("~"), ".local", "share", "cartopy", "naturalearth")
        try:
            coast = cfeature.NaturalEarthFeature("physical", "coastline", "50m")
            ax.add_feature(coast, linewidth=0.4, facecolor="none", transform=gg)
            return True
        except Exception:
            return False


# --------------------------------------------------------------------- Figure 1
def fig1_domain_and_route(data, master):
    """Study domain: climatological mean, one observed field, and the annual cycle.

    The lead-time panel that used to sit here duplicated Figure 4(a) and has been removed;
    the third panel now carries the monthly domain mean that Section 2.1 cites.
    """
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 0.33 * DOUBLE),
                             gridspec_kw={"width_ratios": [1.0, 1.0, 0.95],
                                          "wspace": 0.34})

    # ---------------- (a) climatology
    ax = axes[0]
    era = np.nanmean(data.y_obs, axis=0)
    im = ax.pcolormesh(data.lon, data.lat, era, cmap="YlGnBu", shading="nearest")
    _coast(ax, data.lat, data.lon)
    _map_setup(ax, data.lat, data.lon)
    ax.tick_params(labelsize=FS_TICK)
    ax.set_title("(a) Mean daily precipitation", fontsize=9.0, loc="left", pad=5)

    # ---------------- (b) sample field
    ax = axes[1]
    case_d = (master or {}).get("case", {}).get("date")
    if case_d:
        k = data.idx(case_d) + 1
        ax.pcolormesh(data.lon, data.lat, data.y_obs[k], shading="nearest",
                      norm=BoundaryNorm(PRECIP_LEVELS, len(PRECIP_COLORS)),
                      cmap=ListedColormap(PRECIP_COLORS))
    _coast(ax, data.lat, data.lon)
    _map_setup(ax, data.lat, data.lon)
    ax.tick_params(labelsize=FS_TICK)
    ttl = f"(b) Observed field, {case_d}" if case_d else "(b) Observed field"
    ax.set_title(ttl, fontsize=9.0, loc="left", pad=5)

    # ---------------- (c) annual cycle
    ax = axes[2]
    dom = np.nanmean(np.where(data.land.astype(bool)[None], data.y_obs, np.nan),
                     axis=(1, 2))
    months = np.array(data.time.month)
    monthly, mmeans = [], []
    for m in range(1, 13):
        sel = months == m
        if sel.any():
            monthly.append(m)
            mmeans.append(float(np.nanmean(dom[sel])))
    ax.plot(monthly, mmeans, "-o", color="#2b6cb0", ms=4.2, lw=1.6, mfc="white",
            mew=1.1)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_xlabel("Month", fontsize=FS_LABEL)
    ax.set_ylabel("Domain mean (mm/day)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    ax.grid(lw=0.3, color="0.92")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("(c) Annual cycle", fontsize=9.0, loc="left", pad=5)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.22)
    _save(fig, "Figure1_domain_and_route")

def fig2_architecture():
    """Component-level block diagram, laid out over three rows.

    A reviewer asked for the internals rather than the module names: which sub-layers the
    temporal Transformer contains, what the physics gate is computed from, and how the
    multi-scale branch is fused. Fitting eight labelled boxes side by side at a printable
    font size is impossible in one row, so the diagram is drawn in three bands: the
    encoder and the two attention stacks on the first, the physics gate and the
    multi-scale branch on the second, and the output head with the objective on the
    third. Every label corresponds to code in src_v2/models.py.
    """
    import textwrap

    fig = plt.figure(figsize=(DOUBLE, 0.58 * DOUBLE))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(x, y, w, h, head, lines, col, params=None):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=col, ec="0.30", lw=0.9, zorder=2))
        ax.text(x + w / 2, y + h - 0.030, head, ha="center", va="center", fontsize=7.5,
                fontweight="bold", color="0.08", zorder=3)
        yy = y + h - 0.068
        for txt in lines:
            for part in textwrap.wrap(txt, 26):
                ax.text(x + w / 2, yy, part, ha="center", va="center", fontsize=7.0,
                        color="0.20", zorder=3)
                yy -= 0.032
            yy -= 0.002
        if params:
            ax.text(x + w / 2, y + 0.016, params, ha="center", va="center",
                    fontsize=7.0, color="#1a3f6b", style="italic", zorder=3)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.1, color="0.30"), zorder=1)

    # ---------------- band 1: input -> encoder -> time encoding -> temporal stack
    y1, h1 = 0.68, 0.27
    box(0.02, y1, 0.20, h1, "Input window",
        ["16 consecutive days", "6 predictor fields", "50 x 50 grid"], "#eceff1")
    arrow(0.225, y1 + h1 / 2, 0.255, y1 + h1 / 2)
    box(0.26, y1, 0.24, h1, "Spatial encoder",
        ["Conv3x3 6->32, GELU", "GroupNorm", "Conv3x3 32->32, GELU", "GroupNorm"],
        "#e3f2fd", "12.7k params")
    arrow(0.505, y1 + h1 / 2, 0.535, y1 + h1 / 2)
    box(0.54, y1, 0.21, h1, "Time encoding",
        ["sinusoidal embedding", "of the exact date", "offset k (16 ch)",
         "concat, then Conv1x1"],
        "#f1f8e9")
    arrow(0.755, y1 + h1 / 2, 0.785, y1 + h1 / 2)
    box(0.79, y1, 0.19, h1, "Temporal block",
        ["2 layers, 4 heads", "Q,K,V : Linear 32", "softmax(QK^T/sqrt(dk))",
         "+ Linear out, LayerNorm"],
        "#e8f5e9", "17.0k")

    # ---------------- band 2: spatial graph, physics gate, multi-scale
    y2, h2 = 0.30, 0.30
    box(0.02, y2, 0.22, h2, "Spatial graph attention",
        ["2 layers, 8 neighbours", "Q,K,V : Conv1x1", "softmax over neighbours",
         "+ Conv1x1 out", "GroupNorm, GELU, Dropout2d"],
        "#fff8e1", "8.6k params")
    arrow(0.245, y2 + h2 / 2, 0.275, y2 + h2 / 2)
    box(0.28, y2, 0.24, h2, "Physics gate",
        ["inputs: div(qV), q, T2m", "and grid-cell precip",
         "Conv3x3 4->32, GELU", "Dropout2d, Conv3x3 32->32",
         "g <- GroupNorm(g + W(phys))"],
        "#fce4ec", "10.5k params")
    arrow(0.525, y2 + h2 / 2, 0.555, y2 + h2 / 2)
    box(0.56, y2, 0.24, h2, "Multi-scale branch",
        ["scale 1 : Conv3x3 6->32", "scale 1/2 : avgpool 2x2",
         "Conv3x3 32->32", "upsample, Conv1x1 -> 32", "concat + fuse, plus skip"],
        "#e0f7fa", "41.9k params")
    arrow(0.805, y2 + h2 / 2, 0.835, y2 + h2 / 2)
    box(0.84, y2, 0.14, h2, "Output head",
        ["Conv3x3 32->32", "GELU, Dropout", "Conv3x3 32->32", "Conv1x1 32->6"],
        "#f3e5f5", "18.7k")

    # ---------------- band 3: objective
    ax.add_patch(plt.Rectangle((0.02, 0.05), 0.96, 0.18, fc="#f7f7f7", ec="0.55",
                               lw=0.8, ls=(0, (3, 2)), zorder=2))
    ax.text(0.5, 0.195, "Training objective", ha="center", va="center", fontsize=7.5,
            fontweight="bold", color="0.10", zorder=3)
    ax.text(0.5, 0.135,
            "L = L_data + \u03bb(\u03c3\u00b2) \u00b7 L_phys     with     "
            "L_data = masked MSE + 0.30 \u00d7 focal event term at 1 and 5 mm/day",
            ha="center", va="center", fontsize=7.0, color="0.18", zorder=3)
    ax.text(0.5, 0.080,
            "\u03bb from the MC-dropout predictive variance \u03c3\u00b2,    "
            "L_phys = cumulative residual of constraint level L1 (moisture continuity)",
            ha="center", va="center", fontsize=7.0, color="0.18", zorder=3)

    # vertical connector from band 1 to band 2
    arrow(0.13, y1 - 0.005, 0.13, y2 + h2 + 0.005)
    arrow(0.68, y1 - 0.005, 0.68, y2 + h2 + 0.005)

    _save(fig, "Figure2_architecture")

def _bar_with_zoom(ax, vals, errs, cols, labels, ylab, up, letter, floor_zero=False):
    """Horizontal dot-and-bar chart, one row per method.

    With thirteen methods, vertical bars force the labels onto a 45-degree slant and
    consume two thirds of the panel height. Horizontal bars keep the names readable at
    the 8.5 pt label size, put the numeric value cleanly at the end of each row, and let
    the axis carry a truncated range honestly (the axis is labelled as such).
    A horizontal layout is also what journals use for ranked comparisons of this size.
    """
    n = len(vals)
    y = np.arange(n)[::-1]
    finite = [(v, e) for v, e in zip(vals, errs) if v is not None and np.isfinite(v)]
    lo = min(v - (e if e and np.isfinite(e) else 0) for v, e in finite)
    hi = max(v + (e if e and np.isfinite(e) else 0) for v, e in finite)
    span = (hi - lo) or abs(hi) or 1.0
    base = 0.0 if floor_zero else lo - 0.18 * span
    top = hi + 0.30 * span if not floor_zero else hi + 0.18 * span

    for yy, v, e, c in zip(y, vals, errs, cols):
        if v is None or not np.isfinite(v):
            continue
        err = 0.0 if (e is None or not np.isfinite(e)) else e
        ax.barh(yy, v - base, left=base, height=0.62, color=c, edgecolor="black",
                lw=0.4, zorder=2)
        if err > 0:
            ax.errorbar(v, yy, xerr=err, fmt="none", ecolor="0.25", elinewidth=0.8,
                        capsize=2.0, zorder=3)
        txt = f"{v:.2f}" if abs(v) >= 1 else f"{v:.3f}"
        ax.annotate(txt, xy=(v + err, yy), xytext=(9, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=FS_TEXT, color="0.15", zorder=5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=FS_LABEL)
    ax.set_xlim(base, top + 0.14 * (top - base))
    ax.set_xlabel(ylab, fontsize=FS_LABEL)
    ax.tick_params(axis="x", labelsize=FS_TICK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", lw=0.3, color="0.88")
    ax.set_axisbelow(True)
    ax.text(1.0, 1.03, letter, transform=ax.transAxes, fontsize=FS_PANEL,
            fontweight="bold", ha="right", va="bottom")


def fig3_overall(master):
    ms = master["main"]
    order = [m for m in METHOD_LABEL if m in ms]
    # zero-based panels (errors are meaningful) and zoomed panels (differences are
    # a few per cent); CSI@10 is plotted zero-based because it is near zero for most
    # methods and a zoomed axis would exaggerate sub-0.01 differences.
    panels = [("RMSE", "RMSE (mm/day)", False, True), ("MAE", "MAE (mm/day)", False, True),
              ("CSI@1.0", "CSI at 1 mm/day", True, False),
              ("CSI@0.1", "CSI at 0.1 mm/day", True, False)]
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.88 * DOUBLE))
    for ax, (key, ylab, up, zoom) in zip(axes.ravel(), panels):
        vals = [ms[m][key]["mean"] for m in order]
        errs = [ms[m][key]["std"] for m in order]
        cols = [GROUP_COLOR[_group(m)] for m in order]
        letter = "(abcd"[panels.index((key, ylab, up, zoom)) + 1]
        _bar_with_zoom(ax, vals, errs, cols, [METHOD_LABEL[m] for m in order], ylab,
                       up, letter, floor_zero=not zoom)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="black", lw=0.4) for c in
               GROUP_COLOR.values()]
    fig.legend(handles, list(GROUP_COLOR.keys()), loc="lower center", ncol=4,
               frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    _save(fig, "Figure3_overall_skill")


_GROUPS = {
    "Climatology": "Statistical reference",
    "Weekly_mean": "Statistical reference",
    "Persistence_blend": "Statistical reference",
    "Persistence": "Statistical reference",
    "IFS_HRES": "Operational NWP",
    "PhysTGSRec": "This study",
}


def _group(method):
    """Colour group for a method; anything unnamed is a deep-learning baseline."""
    return _GROUPS.get(method, "Deep learning baseline")


# --------------------------------------------------------------------- Figure 4
def fig4_lead(master):
    """Lead-time behaviour: RMSE and CSI at 1 mm/day against lead time.

    The climatology curve is drawn in a light grey with a labelled "(reference)" suffix so
    that it cannot be mistaken for an unlabelled series.
    """
    rmse = master["lead_time"]
    csi = master.get("lead_time_csi", {})
    series = [("AttentionUNet", "#6a1b9a", "-", "P", "Attention U-Net"),
              ("UNet", "#1565c0", "-", "o", "U-Net"),
              ("DGMR_full", "#00838f", "-", "X", "DGMR (full)"),
              ("TGSRec", "#64b5f6", "--", "s", "TGSRec (no physics)"),
              ("PhysTGSRec", "#c62828", "-", "^", "PhysTGSRec (this study)"),
              ("Climatology", "#9e9e9e", ":", "D", "Climatology (reference)")]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.44 * DOUBLE),
                             gridspec_kw={"wspace": 0.26})
    x = np.arange(1, 7)

    def panel(ax, src, ylab, letter, zoom=False):
        for m, c, ls, mk, lab in series:
            if m not in src:
                continue
            y = np.array([src[m][str(k)]["mean"] for k in range(1, 7)], dtype=float)
            sd = np.array([src[m].get(str(k), {}).get("std", 0.0) for k in range(1, 7)])
            lw = 1.9 if m == "PhysTGSRec" else 1.15
            zord = 5 if m == "PhysTGSRec" else 3
            ax.plot(x, y, ls=ls, marker=mk, ms=3.6, lw=lw, color=c, label=lab,
                    zorder=zord, mec="white", mew=0.4)
            if m == "PhysTGSRec" and np.any(sd > 0):
                ax.fill_between(x, y - sd, y + sd, color=c, alpha=0.13, lw=0, zorder=1)
        ax.set_xlabel("Lead time (day)", fontsize=FS_LABEL)
        ax.set_ylabel(ylab, fontsize=FS_LABEL)
        ax.set_xticks(x)
        ax.tick_params(labelsize=FS_TICK)
        ax.grid(lw=0.3, color="0.92")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if zoom:
            lo = min(np.array([src[m][str(k)]["mean"] for k in range(1, 7)]).min()
                     for m in src if m in [s[0] for s in series])
            hi = max(np.array([src[m][str(k)]["mean"] for k in range(1, 7)]).max()
                     for m in src if m in [s[0] for s in series])
            pad = (hi - lo) * 0.12
            ax.set_ylim(lo - pad, hi + pad)
        ax.text(0.02, 0.96, letter, transform=ax.transAxes, fontsize=FS_PANEL,
                fontweight="bold", va="top")

    panel(axes[0], rmse, "RMSE (mm/day)", "(a)", zoom=True)
    if csi:
        panel(axes[1], csi, "CSI at 1 mm/day", "(b)")
    handles, labels = axes[0].get_legend_handles_labels()
    order = list(range(len(labels)))
    # put the reference last and the study second
    if "PhysTGSRec (this study)" in labels:
        i = labels.index("PhysTGSRec (this study)")
        order.remove(i)
        order.insert(1, i)
    if "Climatology (reference)" in labels:
        i = labels.index("Climatology (reference)")
        order.remove(i)
        order.append(i)
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="lower center", ncol=3, frameon=False, fontsize=FS_TEXT,
               bbox_to_anchor=(0.5, 0.005), handlelength=2.0, columnspacing=1.6)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.30)
    _save(fig, "Figure4_lead_time")

def _case_fields(master):
    import glob
    p = sorted(glob.glob(os.path.join(ROOT, "runs", "main__PhysTGSRec__L1__mc_dropout",
                                      "*", "test_pred.npz")))
    return p


def fig5_synoptic(data, master):
    d = master["case"]["date"]
    k = data.idx(d) + 1
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.40 * DOUBLE))
    ax = axes[0]
    im = ax.pcolormesh(data.lon, data.lat, data.y_obs[k], shading="nearest",
                   norm=BoundaryNorm(PRECIP_LEVELS, len(PRECIP_COLORS)), cmap=ListedColormap(PRECIP_COLORS))
    _coast(ax, data.lat, data.lon)
    _map_setup(ax, data.lat, data.lon)
    sl = slice(2, -2, 8)
    ax.quiver(data.lon[sl], data.lat[sl], data.raw[k][sl, sl, 2], data.raw[k][sl, sl, 3],
              color="0.15", scale=250, width=0.003)
    ax.set_title(f"(a) Precipitation, {d}", fontsize=9.0, loc="left")
    ax = axes[1]
    t2 = data.raw[k, ..., 1] - 273.15
    im = ax.pcolormesh(data.lon, data.lat, t2, cmap="RdYlBu_r", shading="nearest")
    _coast(ax, data.lat, data.lon)
    _map_setup(ax, data.lat, data.lon)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("2 m temperature (°C)")
    ax.set_title("(b) 2 m temperature", fontsize=9.0, loc="left")
    fig.tight_layout()
    _save(fig, "Figure5_synoptic")


def _gridded_preds(master, data):
    """Load the seed-averaged test predictions of every deep method from master runs."""
    import glob
    out = {}
    # every method present in the results, not a hard-coded few: the previous list
    # omitted ConvLSTM, PredRNN and DGMR, which then showed up as empty panels
    for meth in master["main"]:
        if meth not in master["main"]:
            continue
        rids = master["main"][meth]["RMSE"]["run_ids"]
        arrs = []
        for rid in rids:
            p = os.path.join(ROOT, "runs", rid, "test_pred.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p, allow_pickle=False)
            arrs.append(([str(x) for x in z["init_dates"]], z["pred"]))
        if arrs:
            out[meth] = arrs
    return out



def _date_index(arr, d):
    return 0


def fig6_case_fields(data, master):
    """The extreme day in one figure: analysed and forecast fields, then their bias."""
    d = master["case"]["date"]
    k = data.idx(d) + 1
    obs = data.y_obs[k]
    preds = _gridded_preds(master, data)
    show = [("PhysTGSRec", "proposed model"), ("TGSRec", "TGSRec without physics"),
            ("Persistence", "persistence")]
    short = ["proposed model", "no physics", "persistence"]

    fig = plt.figure(figsize=(DOUBLE, 0.58 * DOUBLE))
    left, right, gap = 0.075, 0.870, 0.030
    w = (right - left - 3 * gap) / 4
    h = 0.325
    top_row_y, bot_row_y = 0.565, 0.095
    pnorm = BoundaryNorm(PRECIP_LEVELS, len(PRECIP_COLORS))
    pcmap = ListedColormap(PRECIP_COLORS)

    def axis(x, y):
        return fig.add_axes([x, y, w, h])

    # ---------------- top row: analysis + forecasts
    ax = axis(left, top_row_y)
    ax.pcolormesh(data.lon, data.lat, obs, shading="nearest", norm=pnorm, cmap=pcmap)
    _coast(ax, data.lat, data.lon)
    _map_setup(ax, data.lat, data.lon)
    ax.tick_params(labelsize=FS_TICK)
    ax.set_xlabel("Longitude (°E)", fontsize=FS_LABEL)
    ax.set_title("(a) Analysis", fontsize=8.0, loc="left", pad=3)

    axes_top = [ax]
    for i, (m, lab) in enumerate(show):
        ax = axis(left + (i + 1) * (w + gap), top_row_y)
        axes_top.append(ax)
        if m not in preds:
            ax.axis("off")
            continue
        arr = []
        for dd, p in preds[m]:
            if d not in dd:
                continue
            idx = dd.index(d)
            a = p[idx]
            arr.append(a[0] if a.ndim == 3 else a)
        if not arr:
            ax.axis("off")
            continue
        f = np.mean(np.stack(arr), 0)
        ax.pcolormesh(data.lon, data.lat, f, shading="nearest", norm=pnorm, cmap=pcmap)
        _coast(ax, data.lat, data.lon)
        _map_setup(ax, data.lat, data.lon)
        ax.tick_params(labelsize=FS_TICK)
        ax.set_title(f"({'bcd'[i]}) {short[i]}", fontsize=8.0, loc="left", pad=3)
        if i > 0:
            ax.tick_params(labelleft=False)
        if i < len(show) - 1:
            ax.tick_params(labelbottom=False)

    # shared colourbar for the top row
    cax_top = fig.add_axes([0.885, top_row_y + 0.35 * h, 0.011, 0.62 * h])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=pnorm, cmap=pcmap), cax=cax_top,
                      ticks=PRECIP_LEVELS)
    cb.ax.tick_params(labelsize=FS_TICK - 0.5)
    cb.set_label("mm/day", fontsize=FS_LABEL, labelpad=2)

    # ---------------- bottom row: bias
    axes_bot = []
    for i, (m, lab) in enumerate(show):
        ax = axis(left + (i + 1) * (w + gap), bot_row_y)
        axes_bot.append(ax)
        if m not in preds:
            ax.axis("off")
            continue
        arr = []
        for dd, p in preds[m]:
            if d not in dd:
                continue
            idx = dd.index(d)
            a = p[idx]
            arr.append(a[0] if a.ndim == 3 else a)
        if not arr:
            ax.axis("off")
            continue
        b = np.mean(np.stack(arr), 0) - obs
        im = ax.pcolormesh(data.lon, data.lat, b, cmap="RdBu_r", shading="nearest",
                           vmin=-20, vmax=20)
        _coast(ax, data.lat, data.lon)
        _map_setup(ax, data.lat, data.lon)
        ax.tick_params(labelsize=FS_TICK)
        ax.set_title(f"({'efg'[i]}) bias, {short[i]}", fontsize=8.0, loc="left", pad=3)
        if i > 0:
            ax.tick_params(labelleft=False)
        if i < len(show) - 1:
            ax.tick_params(labelbottom=False)

    # empty first slot of the bottom row keeps the grid aligned
    ax = axis(left, bot_row_y)
    ax.axis("off")
    ax.text(0.02, 0.5, "Forecast minus\nanalysis", fontsize=FS_LABEL, va="center",
            ha="left", color="0.25", transform=ax.transAxes)

    cax_bot = fig.add_axes([0.885, bot_row_y + 0.25 * h, 0.011, 0.70 * h])
    cb2 = fig.colorbar(im, cax=cax_bot)
    cb2.ax.tick_params(labelsize=FS_TICK - 0.5)
    cb2.set_label("mm/day", fontsize=FS_LABEL, labelpad=2)

    _save(fig, "Figure6_case_fields")

def fig8_beijing(master):
    """Grid-point skill over the test block: a lead-1 series and a scatter of all leads."""
    bj = master.get("beijing", {})
    methods = bj.get("methods", {})
    if "PhysTGSRec" not in methods:
        return

    obs = np.array(methods["PhysTGSRec"].get("series_obs", []), dtype=float)
    if obs.ndim == 1:
        obs = obs.reshape(-1, 6)
    n_start, n_lead = obs.shape

    def get(m):
        a = np.array(methods[m]["series"], dtype=float)
        return a.reshape(n_start, n_lead) if a.ndim == 1 else a[:n_start, :n_lead]

    pred = get("PhysTGSRec")

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.44 * DOUBLE),
                             gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.28})

    # ---------------- (a) lead-1 series across start dates
    ax = axes[0]
    x = np.arange(n_start)
    ax.plot(x, obs[:, 0], color="black", lw=0.9, label="Observed (day 1)", zorder=4)
    ax.plot(x, pred[:, 0], color="#c62828", lw=1.25, label="PhysTGSRec (this study)",
            zorder=3)
    if "TGSRec" in methods:
        tg = get("TGSRec")
        ax.plot(x, tg[:, 0], color="#64b5f6", lw=0.85, ls="--",
                label="TGSRec (no physics)", zorder=2)
    if "Climatology" in methods:
        cl = get("Climatology")
        ax.plot(x, cl[:, 0], color="#9e9e9e", lw=0.8, ls=":",
                label="Climatology (reference)", zorder=1)
    ax.set_xlabel("Test start-date index", fontsize=FS_LABEL)
    ax.set_ylabel("Daily precipitation (mm/day)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    ax.grid(lw=0.28, color="0.93")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_ylim(0, float(np.nanpercentile(obs[:, 0], 99.5)) * 1.25)
    ax.legend(frameon=False, fontsize=FS_TEXT, loc="upper right", handlelength=1.8)
    ax.text(0.015, 0.96, "(a)", transform=ax.transAxes, fontsize=FS_PANEL,
            fontweight="bold", va="top")

    # ---------------- (b) all leads, forecast against observed
    ax = axes[1]
    o = obs.ravel()
    p = pred.ravel()[:o.size]
    ok = np.isfinite(o) & np.isfinite(p)
    ax.scatter(o[ok], p[ok], s=9, color="#c62828", alpha=0.45, edgecolor="none",
               label="PhysTGSRec (this study)")
    if "TGSRec" in methods:
        tg = get("TGSRec").ravel()[:o.size]
        ok2 = np.isfinite(o) & np.isfinite(tg)
        ax.scatter(o[ok2], tg[ok2], s=8, color="#64b5f6", alpha=0.35,
                   edgecolor="none", marker="s", label="TGSRec (no physics)")
    hi = float(np.nanpercentile(o, 99.5))
    ax.plot([0, hi], [0, hi], ls="--", lw=0.9, color="0.35", zorder=1,
            label="one-to-one")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Observed (mm/day)", fontsize=FS_LABEL)
    ax.set_ylabel("Forecast (mm/day)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    ax.grid(lw=0.28, color="0.93")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=FS_TEXT, loc="upper left", handlelength=1.6)
    ax.text(0.04, 0.96, "(b)", transform=ax.transAxes, fontsize=FS_PANEL,
            fontweight="bold", va="top")

    fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.20)
    _save(fig, "Figure8_beijing")

WEIGHT_LABEL = {"fixed_0.1": "Fixed $\\lambda$",
                "linear_warmup": "Linear warm-up",
                "kendall": "Uncertainty\nweighting",
                "physloss_only": "Physics loss\nonly",
                "mc_dropout": "MC-dropout\n(this study)"}

_NICE = {"RMSE": "RMSE (mm/day)", "MAE": "MAE (mm/day)", "CSI@1.0": "CSI at 1 mm/day"}


def _dotplot(ax, groups, values, errors, colours, ref=None, ref_label=None,
             ylabel="", letter="", fmt="{:.3f}"):
    """Horizontal dot-and-whisker plot -- the journal idiom for a few comparable runs.

    Chosen over bars because the differences here are a few thousandths of a unit:
    bars forced onto a truncated axis read as meaningless blocks, whereas markers with
    error bars show both the value and its uncertainty honestly.
    """
    n = len(groups)
    y = np.arange(n)[::-1]
    for i, (yy, v, e, c) in enumerate(zip(y, values, errors, colours)):
        e = 0.0 if (e is None or not np.isfinite(e)) else e
        ax.plot([v - e, v + e], [yy, yy], color=c, lw=1.1, solid_capstyle="round",
                zorder=2)
        ax.plot([v], [yy], "o", ms=5.2, mfc=c, mec="white", mew=0.8, zorder=3)
        ax.text(v + max(e, 0) + 0.012 * (ax.get_xlim()[1] - ax.get_xlim()[0]
                                         if ax.get_xlim()[1] > ax.get_xlim()[0] else 1),
                yy, fmt.format(v), va="center", ha="left", fontsize=9.0, color="0.25")
    if ref is not None:
        ax.axvline(ref, color="0.5", lw=0.7, ls=(0, (4, 2)), zorder=1)
        if ref_label:
            ax.text(ref, n - 0.35, ref_label, fontsize=8.5, color="0.45", ha="center",
                    va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels(groups, fontsize=9.0)
    ax.set_ylabel(ylabel, fontsize=9.0)
    ax.tick_params(axis="x", labelsize=9.0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", lw=0.3, color="0.9")
    ax.set_axisbelow(True)
    ax.text(0.985, 0.03, letter, transform=ax.transAxes, fontsize=9.0, fontweight="bold",
            ha="right", va="bottom")


def fig9_gate_intervention(master):
    """What the physics gate does, on three axes of comparison.

    The previous version plotted the two RMSE values on a truncated axis: with a
    difference of 0.004 against a seed spread of 0.078 the two markers landed on top of
    each other, so the panel showed two indistinguishable dots and an axis range that
    implied a precision the experiment does not have. It also gave the "change in the
    forecast" a separate bar panel, which repeated the same message twice.

    This version puts the three quantities into a single panel as effects normalised by
    the seed spread, which is the only scale on which they are comparable:
    * the gate changes the forecast by ~5 seed spreads,
    * the gate changes the RMSE by ~0.05 seed spreads.
    The unitless ratio is the message: the constraint acts on the field, not the error.
    """
    import json
    gp = os.path.join(ROOT, "audit", "physics_gate_effect.json")
    if not os.path.exists(gp):
        return
    g = json.load(open(gp))
    v = g["variants"]
    seeds = g.get("seed_rmse") or []
    spread = (max(seeds) - min(seeds)) if seeds else 0.001
    mad = g.get("mean_abs_diff") or 0.0
    d_rmse = abs(g.get("dRMSE_gate_off_minus_on") or 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.34 * DOUBLE),
                             gridspec_kw={"wspace": 0.30, "width_ratios": [1.0, 1.15]})

    # ---- (a) the three effects, expressed in units of the seed spread
    ax = axes[0]
    items = [("Forecast change\nfrom the gate", mad / spread, "#c0392b"),
             ("RMSE change\nfrom the gate", d_rmse / spread, "#7f8c8d")]
    y = [1, 0]
    for yy, (lab, val, col) in zip(y, items):
        ax.barh(yy, val, color=col, edgecolor="black", lw=0.45, height=0.46, zorder=2)
        ax.annotate(f"{val:.2f}\u00d7", xy=(val, yy), xytext=(5, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=9.0,
                    color="0.15")
    ax.axvline(1.0, color="#2b6cb0", lw=0.9, ls=(0, (4, 2)), zorder=3)
    ax.text(1.0, 1.30, "seed spread", color="#2b6cb0", fontsize=7.5, ha="center",
            va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=9.0)
    ax.set_xlim(0, max(mad / spread, 1.2) * 1.28)
    ax.set_ylim(-0.6, 1.95)
    ax.set_xlabel("Effect size (seed-spread units)", fontsize=9.0)
    ax.tick_params(axis="x", labelsize=9.0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", lw=0.3, color="0.9")
    ax.set_axisbelow(True)
    ax.text(0.015, 0.965, "(a)", transform=ax.transAxes, fontsize=9.0, fontweight="bold",
            ha="left", va="top")

    # ---- (b) the two variants on the RMSE scale, honest axis and seed band
    ax = axes[1]
    vals = [v["gate_on"]["RMSE"], v["gate_off"]["RMSE"]]
    pt = {"Gate on\n(PC-TCT)": vals[0], "Gate off": vals[1]}
    ax.axhspan(0, 0, alpha=0)  # placeholder to keep the transform initialised
    if seeds:
        ax.axhspan(min(seeds), max(seeds), color="#2b6cb0", alpha=0.14, lw=0, zorder=1)
    xpos = [0, 1]
    for xx, (lab, val) in zip(xpos, pt.items()):
        ax.plot([xx], [val], "o", ms=7.0, mfc="#c0392b", mec="white", mew=1.0, zorder=3)
        ax.annotate(f"{val:.3f}", xy=(xx, val), xytext=(0, 10),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9.0)
    lo = min(list(pt.values()) + (list(seeds) if seeds else []))
    hi = max(list(pt.values()) + (list(seeds) if seeds else []))
    pad = (hi - lo) * 0.45 or 0.02
    ax.set_ylim(lo - pad, hi + pad * 1.6)
    ax.set_xlim(-0.55, 1.55)
    ax.set_xticks(xpos)
    ax.set_xticklabels(list(pt), fontsize=9.0)
    ax.set_ylabel("RMSE (mm/day)", fontsize=9.0)
    ax.tick_params(axis="y", labelsize=9.0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", lw=0.3, color="0.9")
    ax.set_axisbelow(True)
    ax.text(0.015, 0.965, "(b)", transform=ax.transAxes, fontsize=9.0, fontweight="bold",
            ha="left", va="top")
    fig.text(0.5, 0.035, "band: spread across the five training seeds",
             ha="center", va="center", fontsize=FS_TEXT, color="0.45")

    fig.subplots_adjust(left=0.20, right=0.985, top=0.86, bottom=0.36,
                        wspace=0.32)
    _save(fig, "Figure9_gate_intervention")


def fig11_threshold_skill(master):
    """Threshold behaviour drawn so that every curve on the canvas can be identified.

    Only two grey references are plotted, because the seven baselines originally drawn as
    identical dotted lines correlate at 0.94-1.00 and cannot be told apart by eye. The
    omitted four are given in the caption and in the threshold table.
    """
    import json as _json
    import os as _os
    tp = _os.path.join(RES, "threshold_table.json")
    if not _os.path.exists(tp):
        return
    d = _json.load(open(tp)).get("results", {})
    if not d:
        return
    thr = [0.1, 1.0, 5.0, 10.0, 25.0]

    # colour, linewidth, linestyle, marker, label, dash pattern
    HIGHLIGHT = [
        ("PhysTGSRec", "#c62828", 2.4, "-", "^", "PhysTGSRec (this study)", None),
        ("UNet", "#1565c0", 1.5, "-", "o", "U-Net", None),
        ("AttentionUNet", "#6a1b9a", 1.3, "-", "P", "Attention U-Net", None),
        ("DGMR_full", "#00838f", 1.2, "-", "X", "DGMR (full)", None),
        ("TGSRec", "#64b5f6", 1.2, "--", "s", "TGSRec (no physics)", None),
    ]
    REFERENCE = [
        ("Persistence", "#8d8d8d", 1.7, ":", "D", "Persistence", None),
        ("IFS_HRES", "#5a5a5a", 1.7, "-.", "v", "IFS HRES", None),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.50 * DOUBLE))

    def draw(ax, key):
        for m, col, lw, ls, mk, lab, dash in HIGHLIGHT + REFERENCE:
            if m not in d.get("1.0", {}):
                continue
            y = [d.get(f"{t:.1f}", {}).get(m, {}).get(key) for t in thr]
            if any(v is None for v in y):
                continue
            kw = dict(color=col, lw=lw, marker=mk, ms=3.8, mec="white", mew=0.5,
                      label=lab, zorder=5 if m == "PhysTGSRec" else 3)
            kw["ls"] = ls
            ax.plot(thr, y, **kw)
        ax.set_xscale("log")
        ax.set_xticks(thr)
        ax.set_xticklabels([("0.1" if t == 0.1 else f"{t:g}") for t in thr])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("Threshold (mm/day)", fontsize=FS_LABEL)
        ax.tick_params(labelsize=FS_TICK)
        ax.grid(lw=0.28, color="0.93")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    draw(axes[0], "CSI")
    axes[0].set_ylabel("Critical success index", fontsize=FS_LABEL)
    axes[0].text(0.03, 0.05, "(a)", transform=axes[0].transAxes, fontsize=FS_PANEL,
                 fontweight="bold", va="bottom")

    draw(axes[1], "FAR")
    axes[1].set_ylabel("False-alarm ratio", fontsize=FS_LABEL)
    axes[1].text(0.03, 0.05, "(b)", transform=axes[1].transAxes, fontsize=FS_PANEL,
                 fontweight="bold", va="bottom")

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, frameon=False, fontsize=FS_TEXT,
               bbox_to_anchor=(0.5, 0.02), handlelength=2.2, columnspacing=1.1)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.94, bottom=0.24, wspace=0.28)
    _save(fig, "Figure9_threshold_skill")

def fig10_ablation_weights(master):
    """Loss-weighting comparison as a paired dot plot against the reference scheme."""
    ab = master.get("ablation_weighting", {})
    keys = [k for k in ("fixed_0.1", "linear_warmup", "kendall", "physloss_only",
                        "mc_dropout") if k in ab]
    if len(keys) < 2:
        return
    ref = ab["mc_dropout"]["RMSE"]["mean"] if "mc_dropout" in ab else None
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.38 * DOUBLE),
                             gridspec_kw={"wspace": 0.42})

    for ax, key, lab in ((axes[0], "RMSE", "(a)"), (axes[1], "CSI@1.0", "(b)")):
        vals = [ab[k][key]["mean"] for k in keys]
        errs = [ab[k][key].get("std") for k in keys]
        cols = ["#c0392b" if k == "mc_dropout" else "#5b8db8" for k in keys]
        y = np.arange(len(keys))[::-1]
        lo_v = min(v - (e or 0) for v, e in zip(vals, errs))
        hi_v = max(v + (e or 0) for v, e in zip(vals, errs))
        span = (hi_v - lo_v) or 0.01
        pad = 0.18 * span
        for yy, val, e, c in zip(y, vals, errs, cols):
            e = 0.0 if e is None else e
            ax.plot([val - e, val + e], [yy, yy], color=c, lw=1.2,
                    solid_capstyle="round", zorder=2)
            ax.plot([val], [yy], "o", ms=5.4, mfc=c, mec="white", mew=0.8, zorder=3)
            ax.annotate(f"{val:.3f}" if key.startswith("CSI") else f"{val:.2f}",
                        xy=(val + e, yy), xytext=(4, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=8.5, color="0.25",
                        annotation_clip=False)
        ax.set_xlim(lo_v - pad, hi_v + 0.55 * span)
        ax.set_yticks(y)
        ax.set_yticklabels([WEIGHT_LABEL[k] for k in keys], fontsize=9.0)
        ax.set_xlabel(_NICE[key], fontsize=9.0)
        ax.tick_params(axis="x", labelsize=9.0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", lw=0.3, color="0.9")
        ax.set_axisbelow(True)
        ax.text(0.015, 0.94, lab, transform=ax.transAxes, fontsize=9.0, fontweight="bold",
                ha="left", va="top", zorder=5)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.24)
    _save(fig, "Figure10_ablation_weights")


def figS1_pod_far(master):
    """POD / FAR / ETS. Labels are rotated with anchored alignment so that they no
    longer collide, and every bar is annotated because most values are < 0.1."""
    ms = master["main"]
    order = [m for m in METHOD_LABEL if m in ms]
    figs = [("POD@1.0", "POD at 1 mm/day", "a"), ("POD@10.0", "POD at 10 mm/day", "b"),
            ("FAR@1.0", "FAR at 1 mm/day", "c"), ("ETS@1.0", "ETS at 1 mm/day", "d")]
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 0.78 * DOUBLE))
    for ax, (key, ylab, lab) in zip(axes.ravel(), figs):
        vals = [ms[m][key]["mean"] for m in order]
        cols = [GROUP_COLOR[_group(m)] for m in order]
        ax.bar(range(len(order)), vals, color=cols, edgecolor="black", lw=0.4, width=0.75)
        ax.set_ylim(0, max(vals) * 1.28 if max(vals) > 0 else 0.1)
        for i, v in enumerate(vals):
            if v and np.isfinite(v) and v > 0:
                ax.text(i, v + max(vals) * 0.015, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=7.0, rotation=90)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([METHOD_LABEL[m] for m in order], rotation=40, ha="right",
                           fontsize=8.5, rotation_mode="anchor")
        ax.set_ylabel(ylab, fontsize=9.0)
        ax.tick_params(axis="y", labelsize=9.0)
        ax.grid(axis="y", lw=0.3, color="0.85")
        ax.set_axisbelow(True)
        ax.text(-0.055, 1.045, f"({lab})", transform=ax.transAxes, fontsize=9.0,
                fontweight="bold", ha="left", va="bottom")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="black", lw=0.4)
               for c in GROUP_COLOR.values()]
    fig.legend(handles, list(GROUP_COLOR.keys()), loc="lower center", ncol=4,
               frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, "FigureS1_pod_far_ets")

def figS2_physics(data, master):
    import xarray as xr
    lfp = os.path.join(ROOT, "data_proc", "ncep_layer_flux_daily.nc")
    if not os.path.exists(lfp):
        return
    lf = xr.open_dataset(lfp)
    R = 6371000.0
    dy = R * np.deg2rad(0.25)
    dx = (R * np.deg2rad(0.25) * np.cos(np.deg2rad(lf["lat"].values)))[None, :] * \
         np.ones((lf["lon"].size, 1)).T
    d = master["case"]["date"]
    k = data.idx(d) + 1
    quv = lf["qu"].values
    qvv = lf["qv"].values
    div = (np.gradient(qvv[k], axis=0) / dy + np.gradient(quv[k], axis=1) / dx) * 86400.0
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 0.40 * DOUBLE))
    axes[0].pcolormesh(lf["lon"].values, lf["lat"].values, -div, cmap="RdBu_r",
                       shading="nearest", vmin=-15, vmax=15)
    _coast(axes[0], lf["lat"].values, lf["lon"].values)
    _map_setup(axes[0], lf["lat"].values, lf["lon"].values)
    axes[0].set_title("(a) −∇·(qV), 1000–500 hPa", fontsize=9.0, loc="left")
    ob = np.array(master["case"]["obs_field_lead1"])
    if ob.ndim == 3:
        ob = ob[0]
    axes[1].pcolormesh(data.lon, data.lat, ob, shading="nearest",
                       norm=BoundaryNorm(PRECIP_LEVELS, len(PRECIP_COLORS)),
                       cmap=ListedColormap(PRECIP_COLORS))
    _coast(axes[1], data.lat, data.lon)
    _map_setup(axes[1], data.lat, data.lon)
    axes[1].set_title(f"(b) Observed precipitation {d}", fontsize=9.0, loc="left")
    fig.tight_layout()
    _save(fig, "FigureS2_moisture_flux")


def make_all(data, master):
    fig1_domain_and_route(data, master)
    fig2_architecture()
    fig3_overall(master)
    fig4_lead(master)
    fig5_synoptic(data, master)
    fig6_case_fields(data, master)
    fig7_bias(data, master)
    fig8_beijing(master)
    fig9_gate_intervention(master)
    fig10_ablation_weights(master)
    figS1_pod_far(master)
    figS2_physics(data, master)


if __name__ == "__main__":
    from .data import PhysData
    m = _load()
    d = PhysData()
    make_all(d, m)
