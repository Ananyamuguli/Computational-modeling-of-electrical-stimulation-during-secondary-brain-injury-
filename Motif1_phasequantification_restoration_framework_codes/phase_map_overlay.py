import pickle as pkl
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as patches
import matplotlib as mpl
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import plotly
from cycler import cycler
import glob
import os
import re
import matplotlib.animation as animation
from scipy.signal import find_peaks
from dataclasses import dataclass, field
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Three phases: A Normal, B Subcritical, C Critical (+ U when undetermined).
PHASE_LABELS = {"A": "A: Normal", "B": "B: Subcritical", "C": "C: Critical",
                "U": "U: Undetermined"}
PHASE_COLORS = {"A": "#bfe8bf", "B": "#ffd08a", "C": "#f7b3b9", "U": "#d9d9d9"}
# marker per transition type (shape carries identity, not colour)
TRANS_MARKERS = {"A": "o", "B": "s", "C": "^", "U": "x"}
PHASE_ORDER = "ABCU"

# The classifier (motif1_phases.py) labels the critical phase "D"; it is shown
# here as "C". Any input "D" is renamed to "C" before plotting.
_RENAME = {"D": "C"}


def relabel_phases(phases):
    """Rename classifier labels to the three-phase scheme (D -> C)."""
    return [[_RENAME.get(str(ph), str(ph)) for ph in p] for p in phases]


def plot_phase_map(edges, phases, istim=None, dx=None, xlabel="", ylabel=None,
                   ax=None, letters=True, highlight=None, highlight_x=None,
                   highlight_label="Operating point", overlay=False):
    """
    edges  : list per trial of segment edges [x0, b1, ..., x_end]
    phases : list per trial of phase letters, len(phases[t]) == len(edges[t]) - 1
    istim  : baseline stimulus value per trial (y axis). Default: trial index.
    dx     : sweep grid step; boundaries get error bars of +/- dx/2.
    highlight   : I_stim value of the trial to outline (the trial closest to
                  it is used). If istim is None, give the trial number (1-based).
    highlight_x : optional stressor value of the operating point; adds a star
                  on the highlighted strip at that x.
    overlay     : True = draw on top of an existing heatmap: no colour fills,
                  only boundary lines, phase letters and transition markers.
                  Draw the heatmap first with imshow(..., origin="lower",
                  extent=heatmap_extent(x, istim), aspect="auto").
    """
    phases = relabel_phases(phases)
    n = len(edges)
    for t, (e, p) in enumerate(zip(edges, phases)):
        if len(e) != len(p) + 1:
            raise ValueError(f"trial {t}: {len(e)} edges but {len(p)} phases")
    y = np.arange(n, dtype=float) if istim is None else np.asarray(istim, float)
    order = np.argsort(y)
    y_sorted = y[order]
    # strip edges halfway between neighbouring trials
    mids = (y_sorted[:-1] + y_sorted[1:]) / 2
    step0 = (y_sorted[1] - y_sorted[0]) if n > 1 else 1.0
    step1 = (y_sorted[-1] - y_sorted[-2]) if n > 1 else 1.0
    ylo = np.r_[y_sorted[0] - step0 / 2, mids]
    yhi = np.r_[mids, y_sorted[-1] + step1 / 2]

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.45 * n + 2.2))
    present, trans_present = set(), set()
    for k, t in enumerate(order):
        e, p = edges[t], phases[t]
        for j, (lo, hi, ph) in enumerate(zip(e[:-1], e[1:], p)):
            present.add(ph)
            if overlay:
                if j > 0:
                    ax.plot([lo, lo], [ylo[k], yhi[k]], color="white", lw=2.5,
                            solid_capstyle="butt", zorder=3)
            else:
                ax.fill_between([lo, hi], ylo[k], yhi[k],
                                color=PHASE_COLORS[ph], lw=0)
                ax.plot([lo, lo], [ylo[k], yhi[k]], color="white", lw=1.5)
            if letters and (hi - lo) > 0.04 * (e[-1] - e[0]):
                box = dict(boxstyle="round,pad=0.15", fc=PHASE_COLORS[ph],
                           ec="none", alpha=0.9) if overlay else None
                ax.text((lo + hi) / 2, y_sorted[k], ph, ha="center",
                        va="center", fontsize=8, color="#333", bbox=box,
                        zorder=4)
        # transitions: marker shape = phase being entered
        for b, ph in zip(e[1:-1], p[1:]):
            ax.errorbar(b, y_sorted[k], xerr=None if dx is None else dx / 2,
                        fmt=TRANS_MARKERS[ph], ms=5, mfc="white", mec="#333",
                        ecolor="#333", elinewidth=1, capsize=2, zorder=4)
            trans_present.add(ph)
        if not overlay:
            ax.axhline(yhi[k], color="white", lw=1.5)

    xmin, xmax = min(e[0] for e in edges), max(e[-1] for e in edges)
    hl_handles = []
    if highlight is not None:
        target = (highlight - 1) if istim is None else highlight
        k = int(np.argmin(np.abs(y_sorted - target)))
        ax.add_patch(plt.Rectangle((xmin, ylo[k]), xmax - xmin, yhi[k] - ylo[k],
                                   fill=False, ec="black", lw=2.5, zorder=5,
                                   clip_on=False))
        if not overlay:   # in overlay mode the legend names it (a colorbar sits there)
          ax.annotate(highlight_label, xy=(xmax, y_sorted[k]),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9, fontweight="bold", annotation_clip=False)
        hl_handles.append(Patch(fill=False, ec="black", lw=2,
                                label=highlight_label))
        if highlight_x is not None:
            ax.plot(highlight_x, y_sorted[k], marker="*", ms=16, mfc="gold",
                    mec="black", zorder=6)
            hl_handles.append(Line2D([], [], ls="", marker="*", ms=12,
                                     mfc="gold", mec="black",
                                     label=f"{highlight_label} (x = {highlight_x:g})"))

    if not overlay:
        ax.set_xlim(xmin, xmax)
    if not overlay:
        ax.set_ylim(ylo[0], yhi[-1])
    ax.set_yticks(y_sorted)
    if istim is None:
        ax.set_yticklabels([str(int(t) + 1) for t in order])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel or ("Trial" if istim is None
                             else r"Baseline $I_{stim}$"))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    handles = [Patch(color=PHASE_COLORS[p], label=PHASE_LABELS[p])
               for p in PHASE_ORDER if p in present]
    if overlay:
        handles.insert(0, Line2D([], [], color="white", lw=2.5,
                                 label="Phase boundary"))
    handles += [Line2D([], [], ls="", marker=TRANS_MARKERS[p], mfc="white",
                       mec="#333", label=f"Transition into {p}")
                for p in PHASE_ORDER if p in trans_present]
    handles += hl_handles
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.12, 1),
              fontsize=8, frameon=False)
    return ax


def heatmap_extent(x, istim=None, n_trials=None):
    """imshow extent that puts pixel centres on the sweep values (x) and on the
    trial values (istim, or 0..n_trials-1). ONLY valid for evenly spaced x and
    istim; otherwise use plot_heatmap_with_phases (pcolormesh)."""
    x = np.asarray(x, float)
    dx = x[1] - x[0]
    if istim is None:
        y = np.arange(n_trials, dtype=float)
    else:
        y = np.asarray(istim, float)
    dy = (y[1] - y[0]) if y.size > 1 else 1.0
    return [x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2]



# ------------------------------------------------------------ outline overlay

def phase_grid(x, edges, phases):
    """Phase letter at every (trial, sweep point): array of shape (n_trials, len(x))."""
    x = np.asarray(x, float)
    phases = relabel_phases(phases)
    G = np.empty((len(edges), x.size), dtype="<U1")
    for t, (e, p) in enumerate(zip(edges, phases)):
        idx = np.searchsorted(np.asarray(e[1:-1], float), x, side="right")
        G[t] = np.asarray(p)[idx]
    return G


def overlay_phase_outlines(ax, x, edges, phases, istim=None, highlight=None,
                           highlight_x=None, label_regions=True,
                           line_color="black", halo_color="white", lw=1.6,
                           set_ticks=True):
    """
    Draw phase REGIONS on top of a heatmap as outlines that run across trials.

    The phase of every heatmap cell is looked up from (edges, phases); a line is
    drawn along every cell edge where the phase changes, so each region is one
    closed outline. Lines have a contrasting halo so they read on light and
    dark cells alike. One letter per connected region (not per strip).
    The cell width equals the sweep step, i.e. the boundary uncertainty
    (+/- step/2) is the width of one cell, so no separate error bars are drawn.
    set_ticks : False = leave the y ticks alone (set your own afterwards).
    Axis units: x is the stressor (e.g. mM), y is the trial index 0..n-1
    (or istim if given) -- not heatmap pixel indices.
    """
    x = np.asarray(x, float)
    n = len(edges)
    y = np.arange(n, dtype=float) if istim is None else np.asarray(istim, float)
    G = phase_grid(x, edges, phases)
    xe, ye = _cell_edges(x), _cell_edges(y)
    segs = []
    for t in range(n):                       # vertical edges (change along x)
        for i in range(x.size - 1):
            if G[t, i] != G[t, i + 1]:
                segs.append(([xe[i + 1]] * 2, [ye[t], ye[t + 1]]))
    for t in range(n - 1):                   # horizontal edges (between trials)
        for i in range(x.size):
            if G[t, i] != G[t + 1, i]:
                segs.append(([xe[i], xe[i + 1]], [ye[t + 1]] * 2))
    from matplotlib.collections import LineCollection
    lines = [list(zip(sx, sy)) for sx, sy in segs]
    # two passes (all halos, then all lines) so halos never cut through lines
    ax.add_collection(LineCollection(lines, colors=halo_color, linewidths=lw + 2.2,
                                     capstyle="projecting", zorder=5))
    ax.add_collection(LineCollection(lines, colors=line_color, linewidths=lw,
                                     capstyle="projecting", zorder=5.1))

    if label_regions:
        from scipy import ndimage
        for ph in np.unique(G):
            lab, k = ndimage.label(G == ph)
            for r in range(1, k + 1):
                rows, cols = np.nonzero(lab == r)
                if rows.size < 3:
                    continue
                c = np.argmin((rows - rows.mean()) ** 2
                              + ((cols - cols.mean()) / 4) ** 2)
                ax.text(x[cols[c]], y[rows[c]], ph, ha="center", va="center",
                        fontsize=11, fontweight="bold", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.2",
                                  fc=PHASE_COLORS.get(ph, "white"),
                                  ec=line_color, lw=0.8))

    if highlight is not None:
        target = (highlight - 1) if istim is None else highlight
        k = int(np.argmin(np.abs(y - target)))
        ax.add_patch(plt.Rectangle((xe[0], ye[k]), xe[-1] - xe[0],
                                   ye[k + 1] - ye[k], fill=False, ec="#d62728",
                                   lw=2.5, ls="--", zorder=7))
        if highlight_x is not None:
            ax.plot(highlight_x, y[k], marker="*", ms=16, mfc="gold",
                    mec="black", zorder=8)
    ax.set_xlim(xe[0], xe[-1])
    ax.set_ylim(ye[0], ye[-1])
    if istim is None and set_ticks:
        ax.set_yticks(y)
        ax.set_yticklabels([str(t + 1) for t in range(n)])
    return G


# --------------------------------------------- heatmap + outlines, one grid

def _cell_edges(v):
    """Cell edges halfway between neighbouring values; works for uneven spacing."""
    v = np.asarray(v, float)
    if v.size == 1:
        return np.array([v[0] - 0.5, v[0] + 0.5])
    mid = (v[:-1] + v[1:]) / 2
    return np.r_[v[0] - (mid[0] - v[0]), mid, v[-1] + (v[-1] - mid[-1])]


def plot_heatmap_with_phases(Z, x, edges, phases, istim=None, ax=None,
                             cmap="viridis", vmin=None, vmax=None,
                             clip_percentile=99, cbar_label="",
                             highlight=None, highlight_x=None,
                             label_regions=True, set_ticks=True):
    """
    Heatmap and phase outlines drawn on ONE shared grid, so they cannot drift.

    Z      : array (n_trials, len(x)); row t = trial t, in the same order as
             edges / phases (and istim). Column i = sweep value x[i].
    x      : sweep values (e.g. K+ in mM), one per column.
    istim  : y value per trial (uneven spacing is fine); default 0..n-1.

    Both layers use the same cell edges (halfway between neighbouring x and
    neighbouring istim values), via pcolormesh. imshow + extent cannot do this
    when istim is unevenly spaced: it gives every row the same height.
    """
    Z = np.asarray(Z, float)
    x = np.asarray(x, float)
    n = len(edges)
    if Z.shape != (n, x.size):
        raise ValueError(f"Z has shape {Z.shape}, expected (n_trials, len(x)) = "
                         f"({n}, {x.size}). Rows must be trials in the same order "
                         f"as edges/phases; transpose or slice Z to match.")
    y = np.arange(n, dtype=float) if istim is None else np.asarray(istim, float)
    if y.size != n:
        raise ValueError(f"istim has {y.size} values but there are {n} trials.")
    if np.any(np.diff(y) <= 0):
        raise ValueError("istim must be strictly increasing (sort trials, and "
                         "Z rows, edges, phases with them).")
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 8.5))
    if vmax is None and clip_percentile is not None:
        vmax = np.nanpercentile(Z, clip_percentile)
    mesh = ax.pcolormesh(_cell_edges(x), _cell_edges(y), Z, cmap=cmap,
                         vmin=vmin, vmax=vmax, shading="flat")
    extend = "max" if (vmax is not None and np.nanmax(Z) > vmax) else "neither"
    cb = ax.figure.colorbar(mesh, ax=ax, extend=extend, pad=0.02)
    cb.set_label(cbar_label, fontsize=12)
    overlay_phase_outlines(ax, x, edges, phases, istim=istim,
                           highlight=highlight, highlight_x=highlight_x,
                           label_regions=label_regions, set_ticks=set_ticks)
    return ax, mesh, cb