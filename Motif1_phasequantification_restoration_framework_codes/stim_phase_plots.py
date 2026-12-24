"""
Plots for the stimulation outcome (Motif 1 and Motif 2).

    plot_phase_map      phase (A / B / C) of every amplitude x frequency cell
    plot_change_map     change from the pre-stimulation state, per cell:
                          worse phase / worse within phase / unchanged /
                          better within phase / better phase
    plot_stim_grid      one row per stressor level: ACS phase, ACS change,
                        DBS phase, DBS change
    plot_change_fractions  stacked bars of the five change categories
                           per condition (from the summary table)

Expects phase_store[(level_key, stim)] = dict(
    phases=..., amps=..., freqs=..., pre=..., level=..., sync=..., change=...)
filled in the summary loop (see the bottom of this file).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from motif1_phase_analysis import PHASE_COLORS, PHASE_LABELS

RANK = {"C": 0, "B": 1, "A": 2}
PHASE_CMAP = ListedColormap([PHASE_COLORS["C"], PHASE_COLORS["B"], PHASE_COLORS["A"]])

# five change categories, worst to best
CHANGE_CODES = [-2, -1, 0, 1, 2]
CHANGE_LABELS = {
    -2: "Worse phase",
    -1: "Same phase, further from normal",
     0: "Unchanged",
     1: "Same phase, closer to normal",
     2: "Better phase",
}
CHANGE_COLORS = {-2: "#b2182b", -1: "#f4a582", 0: "#e0e0e0",
                  1: "#92c5de",  2: "#2166ac"}
CHANGE_CMAP = ListedColormap([CHANGE_COLORS[c] for c in CHANGE_CODES])
DEPOL_COLOR = "#5b2a86"     # cross marking depolarization block

# Font sizes (points) for every figure in this file. Change here, or pass
# fs=dict(...) to plot_stim_grid / plot_change_fractions to override some.
FS = dict(
    tick=15,      # axis tick labels
    label=17,     # axis labels
    title=17,     # panel titles
    cell=12,      # A/B/C letters inside cells
    legend=16,    # legend entries
    annot=15,     # pre-stim phase letter above bars
)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def change_codes(phases, pre_phase, change):
    """
    Combine the phase change and the within-phase change into one code:
    -2 worse phase, -1 worse within phase, 0 unchanged,
    +1 better within phase, +2 better phase.
    """
    rank = np.vectorize(RANK.get)(phases)
    step = np.sign(rank - RANK[pre_phase])         # -1, 0, +1 between phases
    codes = np.where(step != 0, 2 * step, change)  # within phase: use change map
    return codes.astype(int)


def _fs(fs=None):
    """Default font sizes, with any overrides from fs."""
    return {**FS, **(fs or {})}


def _grid_axes(ax, amps, freqs, fs=None):
    """Equal-width cells by index; real values as tick labels."""
    f = _fs(fs)
    ax.set_xticks(range(len(freqs)))
    ax.set_xticklabels([f"{v:g}" for v in freqs], rotation=60, fontsize=f["tick"])
    ax.set_yticks(range(len(amps)))
    ax.set_yticklabels([f"{a:g}" for a in amps], fontsize=f["tick"])
    ax.set_xlabel("Frequency (Hz)", fontsize=f["label"])
    ax.set_ylabel("Amplitude", fontsize=f["label"])


def _cells(ax, Z, cmap, n_colors):
    ny, nx = Z.shape
    ax.pcolormesh(np.arange(nx + 1) - 0.5, np.arange(ny + 1) - 0.5, Z,
                  cmap=cmap, vmin=-0.5, vmax=n_colors - 0.5,
                  edgecolors="white", linewidth=0.6)


# --------------------------------------------------------------------------
# single panels
# --------------------------------------------------------------------------
def plot_phase_map(ax, d, title="", letters=True, mark_sync=True, fs=None):
    """Phase of every cell, rows = amplitude (lowest at bottom)."""
    f = _fs(fs)
    phases = d["phases"]
    _cells(ax, np.vectorize(RANK.get)(phases), PHASE_CMAP, 3)
    ny, nx = phases.shape
    if letters:
        for i in range(ny):
            for j in range(nx):
                ax.text(j, i, phases[i, j], ha="center", va="center",
                        fontsize=f["cell"], color="dimgray")
    if mark_sync and d.get("sync") is not None:
        yy, xx = np.nonzero(d["sync"])
        ax.plot(xx, yy + 0.32, "k.", ms=6)
    depol = d.get("depol")
    if depol is not None and np.any(depol):
        yy, xx = np.nonzero(depol)
        ax.plot(xx, yy, marker="x", ls="", color=DEPOL_COLOR, ms=14, mew=2.2)
    _grid_axes(ax, d["amps"], d["freqs"], fs)
    extra = (f"   depol. block: {np.mean(depol):.0%}"
             if depol is not None else "")
    ax.set_title(f"{title}\npre-stim: {d['pre']}   restored (A): "
                 f"{np.mean(phases == 'A'):.0%}{extra}", fontsize=f["title"])


def plot_change_map(ax, d, title="", fs=None):
    """Change from the pre-stimulation state, five categories."""
    f = _fs(fs)
    codes = change_codes(d["phases"], d["pre"], d["change"])
    _cells(ax, codes + 2, CHANGE_CMAP, 5)          # shift -2..2 -> 0..4
    _grid_axes(ax, d["amps"], d["freqs"], fs)
    worse = np.mean(codes < 0)
    better = np.mean(codes > 0)
    ax.set_title(f"{title}\nworsened: {worse:.0%}   improved: {better:.0%}",
                 fontsize=f["title"])


# --------------------------------------------------------------------------
# full figure
# --------------------------------------------------------------------------
def plot_stim_grid(phase_store, levels, stims=("ACS", "DBS"),
                   stressor="glutamate", unit="mM", letters=True,
                   mark_sync=True, cell_size=0.6, row_height=6.0, fs=None,
                   max_rows=10, sync_label="PYR1–PYR2 still phase-locked"):
    """
    One row per stressor level. For each stimulation type: phase map,
    then change map. Column widths follow the number of frequencies.

    cell_size  : width of one grid cell in inches (makes the figure wider)
    row_height : height of one stressor-level row in inches
    fs         : font-size overrides, e.g. fs=dict(tick=14, title=15)
    """
    f = _fs(fs)

    # report and drop levels with no stored maps, so they leave no empty rows
    missing = [(g, s) for g in levels for s in stims if (g, s) not in phase_store]
    if missing:
        print(f"plot_stim_grid: no phase maps stored for {missing}.\n"
              f"  keys in phase_store: {sorted(phase_store.keys(), key=str)}")
    levels = [g for g in levels if any((g, s) in phase_store for s in stims)]
    if not levels:
        raise ValueError("None of the requested levels are in phase_store.")
    if len(levels) > max_rows:
        raise ValueError(
            f"{len(levels)} stressor levels requested, more than max_rows={max_rows}: "
            f"{levels}. Pass only the stimulated levels, or split them over "
            f"several figures (e.g. levels[:5], levels[5:]).")

    n_freq = {}
    for s in stims:
        for g in levels:
            if (g, s) in phase_store:
                n_freq[s] = len(phase_store[(g, s)]["freqs"])
                break
    widths = [n_freq.get(s, 10) for s in stims for _ in (0, 1)]

    fig, axes = plt.subplots(len(levels), 2 * len(stims),
                             figsize=(cell_size * sum(widths) + 6,
                                      row_height * len(levels) + 1.5),
                             squeeze=False, gridspec_kw=dict(width_ratios=widths))

    for r, g in enumerate(levels):
        for c, s in enumerate(stims):
            ax_p, ax_c = axes[r, 2 * c], axes[r, 2 * c + 1]
            d = phase_store.get((g, s))
            if d is None:
                ax_p.set_visible(False)
                ax_c.set_visible(False)
                continue
            name = f"{s}, {stressor} = {d['level']} {unit}"
            plot_phase_map(ax_p, d, title=name, letters=letters,
                           mark_sync=mark_sync, fs=fs)
            if d.get("change") is not None:
                plot_change_map(ax_c, d, title=f"{s}: change vs. pre-stim", fs=fs)
            else:
                ax_c.set_visible(False)

    handles = [Patch(color=PHASE_COLORS[p], label=PHASE_LABELS[p]) for p in "ABC"]
    if mark_sync:
        handles.append(Line2D([], [], color="k", marker=".", ls="", ms=10,
                              label=sync_label))
    if any(d.get("depol") is not None for d in phase_store.values()):
        handles.append(Line2D([], [], color=DEPOL_COLOR, marker="x", ls="",
                              ms=12, mew=2.2, label="Depolarization block"))
    handles += [Patch(color=CHANGE_COLORS[k], label=CHANGE_LABELS[k])
                for k in CHANGE_CODES]
    fig_h = fig.get_size_inches()[1]
    legend_space = min(0.25, 1.8 / fig_h)          # ~1.8 inch for the legend
    fig.legend(handles=handles, loc="lower center", ncol=5,
               fontsize=f["legend"], frameon=False)
    fig.tight_layout(rect=(0, legend_space, 1, 1), h_pad=2.0, w_pad=1.5)
    return fig


def plot_change_fractions(table, ax=None, bar_width_in=1.4, height=8.0, fs=None):
    """
    Stacked bars of the five change categories, one bar per condition.
    table : DataFrame from the summary loop (needs frac_worsened_phase,
            frac_worsened_within, frac_unchanged, frac_improved_within,
            frac_improved_phase).
    bar_width_in : figure width per bar, in inches
    height       : figure height in inches
    fs           : font-size overrides, e.g. fs=dict(tick=14)
    """
    f = _fs(fs)
    if ax is None:
        _, ax = plt.subplots(figsize=(max(10, bar_width_in * len(table) + 6), height))
    t = table.reset_index(drop=True)
    cols = {-2: "frac_worsened_phase", -1: "frac_worsened_within",
             0: "frac_unchanged", 1: "frac_improved_within",
             2: "frac_improved_phase"}
    labels = [f"{c.split('=')[-1].strip()}\n{s}"
              for c, s in zip(t["condition"], t["stim"])]
    bottom = np.zeros(len(t))
    for k in CHANGE_CODES:
        vals = t[cols[k]].to_numpy(dtype=float)
        ax.bar(range(len(t)), vals, bottom=bottom, color=CHANGE_COLORS[k],
               edgecolor="white", lw=0.5, label=CHANGE_LABELS[k])
        bottom += vals
    for i, pre in enumerate(t["pre_phase"]):
        ax.text(i, 1.02, pre, ha="center", fontsize=f["annot"], color="dimgray")
    ax.set_xticks(range(len(t)))
    ax.set_xticklabels(labels, fontsize=f["tick"])
    ax.tick_params(axis="y", labelsize=f["tick"])
    ax.set_ylabel("Fraction of stimulation grid", fontsize=f["label"])
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=f["legend"], loc="upper left", bbox_to_anchor=(1.01, 1),
              frameon=False)
    return ax


