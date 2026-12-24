"""
Robustness of the Motif 1 phase map to one classification parameter
(e.g. the homeostasis tolerance), across I_stim trials.

    trials = [dict(x=x, f1=f1_t, f2=f2_t, plv_angle=..., i_syn=..., gibbs1=...,
                   gibbs2=..., dena1=..., dena2=..., h1=..., h2=...)  # one per I_stim
              for each trial]
    rob = run_robustness(trials, istim, "tol", [0.1, 0.2, 0.3],
                         control_index=istim.index(2.0),
                         x_normal=NORMAL_RANGES["ATP"], x_baseline=25.0,
                         exclude=("f1", "f2", "PLV_angle"))
    plot_robustness_maps(rob, xlabel="ATP (uM)", default=0.2)
    plot_A_windows(rob, xlabel="ATP (uM)", default=0.2)
    print(robustness_summary(rob))
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from motif1_phase_analysis import classify_motif1, make_reference
from phase_map_overlay import PHASE_COLORS, PHASE_LABELS


def _segments(res):
    """Edges and phase letters of one classified trial (for the phase map)."""
    edges = [float(res.x[0])] + [b["x"] for b in res.boundaries] + [float(res.x[-1])]
    phases = [str(res.phase[0])] + [b["to"] for b in res.boundaries]
    return edges, phases


def run_robustness(trials, istim, param, values, control_index, **kw):
    """
    Classify every trial at every parameter value.

    trials        : list of dicts of classify_motif1 data arguments, one per trial
                    (x, f1, f2 and the measures), in the same order as istim.
    istim         : I_stim (or synaptic weight) per trial.
    param, values : the parameter to vary and its values.
    control_index : index of the control trial; its reference is rebuilt at
                    every parameter value, so the comparison is like-for-like.
    kw            : the remaining classify_motif1 settings (x_normal,
                    x_baseline, exclude, ...), held fixed.
    Returns dict: value -> list of PhaseResult (one per trial).
    """
    out = {}
    for v in values:
        settings = {**kw, param: v}
        ctrl = classify_motif1(**trials[control_index], **settings)
        ref = make_reference(ctrl, source=f"I_stim = {istim[control_index]:g}")
        rest = {k: s for k, s in settings.items() if k != "x_baseline"}
        out[v] = [ctrl if t == control_index else
                  classify_motif1(**trials[t], reference=ref, **rest)
                  for t in range(len(trials))]
    out["_istim"] = list(istim)
    out["_param"] = param
    return out


def _fmt(v):
    """Label for a parameter value: numbers with :g, tuples like (1.9, 3.0)
    as "1.9-3", anything else with str()."""
    if isinstance(v, (tuple, list)):
        return "-".join(_fmt(e) for e in v)
    try:
        return format(float(v), "g")
    except (TypeError, ValueError):
        return str(v)


def _is_default(v, default):
    """True if v equals default (numbers, tuples, or other values)."""
    if default is None:
        return False
    try:
        return bool(np.allclose(np.asarray(v, float), np.asarray(default, float)))
    except (TypeError, ValueError):
        return v == default


def _vals(rob):
    return [k for k in rob if not str(k).startswith("_")]


def a_windows(res):
    """(lo, hi) stressor intervals classified A, using cell edges halfway
    between sweep points."""
    x = res.x
    e = np.r_[x[0], (x[:-1] + x[1:]) / 2, x[-1]]
    wins, start = [], None
    for i, p in enumerate(res.phase):
        if p == "A" and start is None:
            start = e[i]
        if p != "A" and start is not None:
            wins.append((start, e[i])); start = None
    if start is not None:
        wins.append((start, e[-1]))
    return wins


def robustness_summary(rob):
    """Text table: A window(s) per trial per parameter value."""
    istim, vals = rob["_istim"], _vals(rob)
    lines = [f"{'I_stim':>8} | " + " | ".join(f"{rob['_param']} = {_fmt(v):<16}" for v in vals)]
    for t, I in enumerate(istim):
        cells = []
        for v in vals:
            w = a_windows(rob[v][t])
            cells.append(", ".join(f"{lo:.3g}-{hi:.3g}" for lo, hi in w) or "no A")
        lines.append(f"{I:>8g} | " + " | ".join(f"{c:<21}" for c in cells))
    return "\n".join(lines)


def plot_robustness_maps(rob, xlabel="", default=None, sharex=True):
    """Small multiples: one phase map per parameter value, side by side,
    same axes. The panel for the default value is titled in bold."""
    istim, vals = np.asarray(rob["_istim"], float), _vals(rob)
    order = np.argsort(istim)
    y = istim[order]
    mid = (y[:-1] + y[1:]) / 2
    ylo = np.r_[y[0] - (mid[0] - y[0] if y.size > 1 else .5), mid]
    yhi = np.r_[mid, y[-1] + (y[-1] - mid[-1] if y.size > 1 else .5)]
    fig, axes = plt.subplots(1, len(vals), figsize=(4.2 * len(vals), 0.42 * y.size + 2.4),
                             sharey=True, sharex=sharex, squeeze=False)
    present = set()
    for ax, v in zip(axes[0], vals):
        for k, t in enumerate(order):
            edges, phases = _segments(rob[v][t])
            for lo, hi, ph in zip(edges[:-1], edges[1:], phases):
                ax.fill_between([lo, hi], ylo[k], yhi[k], color=PHASE_COLORS[ph], lw=0)
                ax.plot([lo, lo], [ylo[k], yhi[k]], color="white", lw=1)
                present.add(ph)
            ax.axhline(yhi[k], color="white", lw=1)
        ax.set_ylim(ylo[0], yhi[-1])
        ax.set_yticks(y)
        ax.set_xlabel(xlabel)
        bold = _is_default(v, default)
        ax.set_title(f"{rob['_param']} = {_fmt(v)}" + ("  (default)" if bold else ""),
                     fontweight="bold" if bold else "normal")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel(r"$I_{stim}$")
    fig.legend(handles=[Patch(color=PHASE_COLORS[p], label=PHASE_LABELS[p])
                        for p in "ABCU" if p in present],
               loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def plot_A_windows(rob, xlabel="", default=None, cmap="Blues"):
    """
    One panel: the A interval of every trial at every parameter value, as
    horizontal bars (rows = I_stim, small vertical offset per value). Shows at
    a glance how far each A edge moves when the parameter changes.
    """
    istim, vals = np.asarray(rob["_istim"], float), _vals(rob)
    order = np.argsort(istim)
    n = len(vals)
    colors = plt.get_cmap(cmap)(np.linspace(0.45, 0.95, n))   # light -> dark = small -> large
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(istim) + 1.8))
    off = np.linspace(-0.28, 0.28, n) if n > 1 else [0.0]
    xs = rob[vals[0]][0].x
    for row, t in enumerate(order):
        for j, v in enumerate(vals):
            for lo, hi in a_windows(rob[v][t]):
                lw = 5 if _is_default(v, default) else 3
                ax.plot([lo, hi], [row + off[j]] * 2, color=colors[j], lw=lw,
                        solid_capstyle="butt")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{istim[t]:g}" for t in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$I_{stim}$")
    ax.grid(axis="x", color="0.9")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Line2D([], [], color=colors[j], lw=4,
                              label=f"{rob['_param']} = {_fmt(v)}" +
                              (" (default)" if _is_default(v, default) else ""))
                       for j, v in enumerate(vals)],
              title="Extent of phase A", loc="upper left", bbox_to_anchor=(1.01, 1),
              frameon=False)
    fig.tight_layout()
    return fig