"""
Deterministic phase classification for Motif 1 (PYR1 -> PYR2) stressor sweeps.

Every sweep point x_i gets a phase from fixed rules, so the boundaries are
reproducible from the data and the parameters below.

Definitions
-----------
f1_i, f2_i : firing rates of PYR1, PYR2 at sweep point i
R_i        : f1_i / f2_i                (defined if f2_i >= f_min)
ref        : sweep points inside the physiological normal range x_normal
             (see NORMAL_RANGES), plus the baseline point x_baseline if given
[R_lo, R_hi]: range of R over the reference points (where PYR2 fires)
R0         : R at the baseline point (kept for reporting; with a single
             reference point R_lo = R_hi = R0, the original rule)
[lo_k, hi_k]: envelope of measure k over the reference points
d_k,i      : distance of m_k,i outside [lo_k, hi_k] / scale_k
             scale_k = tol * range(m_k)  ("range"), tol * |centre_k| ("rel"),
             or tol ("abs")
H_i        : max_k d_k,i

With a single reference point (x_normal = None or (x0, x0)) every quantity
reduces exactly to the original Motif 1 definitions: R_lo = R_hi = R0 and
d_k,i = |m_k,i - m_k,base| / scale_k. The rules below are unchanged; only the
baseline is widened from one point to the physiological range.
J_k,i      : |m_k,i+1 - m_k,i| / range(m_k)   normalised jump on interval i

1. Ratio-based phases (rules applied in this order)
---------------------------------------------------
C  "silent"     : f1_i < f_min and f2_i < f_min              (Critical)
C  "failure"    : f2_i < f_min  or  R_i > R_fail   (default R_fail = 4)
B  "weakening"  : 3.0 < R_i <= R_fail                      (upper band edge)
                  (transmission weaker than normal but working). R_fail = 4
                  is as far above the 2:1 baseline, on a log scale, as 1:1
                  locking is below it. r_fail=None restores the original rule
                  (any ratio above the band critical).
C  "entrained"  : R_i <= 1 + eps_lock                      (1:1 coupling)
A               : 1.9 <= R_i <= 3.0  and  H_i <= 1         (Normal)
                  (ratio_band; set ratio_band=None to use
                  R_lo(1 - eps_ratio) <= R_i <= R_hi(1 + eps_ratio) instead)
B               : everything else                          (Subcritical)
U               : not caught by the C rules while the R band is undefined
                  (PYR2 silent at every reference point, no control reference)

Control reference (I_stim / synaptic-weight trials)
---------------------------------------------------
The normal behaviour inside x_normal depends on I_stim and the synaptic weight.
Classify the control trial (operating I_stim and weight) first, then
    ref = make_reference(ctrl_result, source="I_stim = 2")
and pass reference=ref for every other trial: its R band, measure envelopes
and scales are then taken from the control trial, so points inside x_normal of
another trial can be B or C.

A phase boundary lies between adjacent points with different phases:
x* = (x_i + x_{i+1}) / 2,  uncertainty (x_{i+1} - x_i) / 2.

2. Marker-based boundaries (independent of the firing ratio)
------------------------------------------------------------
Marker k has a boundary on interval i if
    J_k,i >= theta,   J_k,i > J_k,i-1,   J_k,i >= J_k,i+1
(a local maximum of the normalised jump, above the threshold theta).

3. Agreement
------------
A phase boundary on interval i is "supported" by marker k if marker k has a
boundary on an interval j with |i - j| <= 1. Marker boundaries with no phase
boundary within one interval are listed as unmatched.
"""

from dataclasses import dataclass, field
import warnings
import numpy as np

# Physiological normal ranges (stressor units as in the sweeps)
NORMAL_RANGES = {
    "glutamate": (0.0, 0.0),      # mM; any extrasynaptic glutamate is abnormal
    "Ko_rest":   (3.5, 4.25),     # mM (was 3.75-5.0; changed 2026-11-25)
    "ATP":       (10.0, 40.0),    # uM (was 7-40; changed 2026-11-25)
}

PHASE_LABELS = {
    "A": "A: Normal phase",
    "B": "B: Subcritical phase",
    "C": "C: Critical phase",
    "U": "U: Undetermined (no reference ratio)",
}
PHASE_COLORS = {"A": "#d9f5d9", "B": "#ffe0b3", "C": "#ffd9dc",
                "U": "#e6e6e6"}


@dataclass
class PhaseResult:
    x: np.ndarray                # sorted stressor values
    f1: np.ndarray               # sorted with x
    f2: np.ndarray
    phase: np.ndarray            # "A" / "B" / "C" (/ "U") per sweep point
    reason: np.ndarray           # which rule fired
    ratio: np.ndarray            # R_i (nan where PYR2 is silent)
    H: np.ndarray                # homeostasis deviation
    R0: float
    boundaries: list = field(default_factory=list)          # phase boundaries
    marker_boundaries: dict = field(default_factory=dict)   # name -> [x*, ...]
    unmatched: list = field(default_factory=list)           # (name, x*)
    measures: dict = field(default_factory=dict)            # sorted arrays
    H_each: dict = field(default_factory=dict)
    jumps: dict = field(default_factory=dict)               # name -> J_k,i
    params: dict = field(default_factory=dict)

    def table(self):
        """Boundaries as printable text."""
        p = self.params
        rb = p.get("R_band", (np.nan, np.nan))
        src = p.get("reference_source")
        lines = [f"Normal reference range {p.get('x_normal')}"
                 f"{'' if src is None else ' (normal from ' + src + ')'}: "
                 f"R in [{rb[0]:.3f}, {rb[1]:.3f}]",
                 "Phase boundaries (firing ratio + homeostasis):"]
        for b in self.boundaries:
            sup = ", ".join(b["supported_by"]) or "none"
            lines.append(f"  {b['from']} -> {b['to']} at x = {b['x']:.4g} "
                         f"+/- {b['uncertainty']:.2g}   "
                         f"({b['reason_from']} -> {b['reason_to']})   "
                         f"marker support: {sup}")
        lines.append("Marker boundaries with no phase boundary nearby:")
        if not self.unmatched:
            lines.append("  none")
        for name, xs in self.unmatched:
            lines.append(f"  {name} at x = {xs:.4g}")
        return "\n".join(lines)


def marker_boundaries(v, theta):
    """Interval indices i where the normalised jump J_i is a local maximum
    with J_i >= theta. Returns (indices, J)."""
    v = np.asarray(v, dtype=float)
    rng = np.nanmax(v) - np.nanmin(v)
    J = np.abs(np.diff(v)) / rng if rng > 0 else np.zeros(v.size - 1)
    J = np.nan_to_num(J)
    idx = []
    for i in range(J.size):
        left = J[i - 1] if i > 0 else -np.inf
        right = J[i + 1] if i < J.size - 1 else -np.inf
        if J[i] >= theta and J[i] > left and J[i] >= right:
            idx.append(i)
    return idx, J


@dataclass
class NormalReference:
    """Normal behaviour of Motif 1, taken from the control trial."""
    x_normal: tuple
    R_band: tuple                 # (R_lo, R_hi) over the reference range
    envelope: dict                # measure -> (lo, hi) over the reference range
    scale: dict                   # measure -> tolerance scale in the control trial
    R0: float = np.nan
    source: str = "control"


def make_reference(control_result, source="control"):
    """NormalReference from the classification of the control trial
    (operating I_stim and synaptic weight).

        ctrl = classify_motif1(x, ..., x_baseline=4.0,
                               x_normal=NORMAL_RANGES["Ko_rest"])
        ref  = make_reference(ctrl, source="I_stim = 2")
        res  = classify_motif1(x, ..., x_normal=NORMAL_RANGES["Ko_rest"],
                               reference=ref)                # other trials
    """
    p = control_result.params
    return NormalReference(x_normal=p["x_normal"], R_band=tuple(p["R_band"]),
                           envelope=dict(p["envelope"]), scale=dict(p["scale"]),
                           R0=control_result.R0, source=source)


def _reference_mask(x, x_baseline, x_normal):
    """Index of the baseline point (or None) and mask of the reference points."""
    ref = np.zeros(x.size, dtype=bool)
    if x_normal is not None:
        lo, hi = x_normal
        ref = (x >= lo - 1e-9) & (x <= hi + 1e-9)
    i0 = None
    if x_baseline is not None:
        i0 = int(np.argmin(np.abs(x - x_baseline)))
        ref[i0] = True
    if not ref.any():
        raise ValueError(f"No sweep point lies in the normal range {x_normal} "
                         f"and no x_baseline was given.")
    return i0, ref


def classify_phases(x, f1, f2, x_baseline=None, homeostasis=None, markers=None,
                    x_normal=None, f_min=0.5, eps_lock=0.05, eps_ratio=0.05,
                    theta=0.2, reference=None, R0=None, r_fail=4.0,
                    ratio_band=None):
    """
    x, f1, f2    : 1-D arrays. Stressor values and PYR1 / PYR2 firing rates.
    x_baseline   : control stressor value; the nearest point is always a
                   reference point. Optional when x_normal is given.
    x_normal     : (lo, hi) physiological normal range (see NORMAL_RANGES).
                   None = the single baseline point (original Motif 1).
    homeostasis  : dict name -> (values, tol, mode); mode "range", "rel", "abs".
    markers      : dict name -> values. Used for marker-based boundaries.
    f_min        : rate below which a cell counts as silent (spikes/s).
    eps_lock     : tolerance for 1:1 entrainment, R <= 1 + eps_lock.
    eps_ratio    : relative widening of the normal R band.
    theta        : threshold on the normalised jump for a marker boundary.
    reference    : NormalReference from the control trial (make_reference), or
                   the control trial's PhaseResult. Its x_normal, R band,
                   envelopes and scales replace this trial's, so every trial is
                   judged against the same normal behaviour.
    R0           : optional fixed ratio; sets the band to (R0, R0).
    ratio_band   : (lo, hi) fixed normal band of R, e.g. (1.9, 3.0). Overrides the
                   band from the reference points, R0 and eps_ratio.
    r_fail       : ratio above which transmission counts as failed (critical).
                   Default 4.0 (PYR2 passes on fewer than 1 in 4 PYR1 spikes);
                   ratios between the normal band and r_fail are subcritical
                   ("weakening"). "log_symmetric" = R_hi**2; None = original
                   rule (any ratio above the band is critical).
    """
    if isinstance(reference, PhaseResult):
        reference = make_reference(reference)
    x, f1, f2 = (np.asarray(a, dtype=float).ravel() for a in (x, f1, f2))
    lengths = {"x": x.size, "f1": f1.size, "f2": f2.size}
    for name, item in (homeostasis or {}).items():
        lengths[name] = np.asarray(item[0]).size
    for name, vals in (markers or {}).items():
        lengths[name] = np.asarray(vals).size
    bad = {k: v for k, v in lengths.items() if v != x.size}
    if bad:
        raise ValueError(
            f"All arrays must have one value per sweep point (x has {x.size}). "
            f"Wrong length: {bad}")
    order = np.argsort(x)
    x, f1, f2 = x[order], f1[order], f2[order]
    n = x.size
    if reference is not None:
        x_normal = reference.x_normal
    i0, ref = _reference_mask(x, x_baseline, x_normal)
    ratio = np.full(n, np.nan)
    ok = f2 >= f_min
    ratio[ok] = f1[ok] / f2[ok]

    # normal band of R
    if R0 is not None:
        R_lo = R_hi = float(R0)
    elif reference is not None:
        R_lo, R_hi = reference.R_band
    elif (ref & ok).any():
        R_lo, R_hi = float(np.nanmin(ratio[ref & ok])), float(np.nanmax(ratio[ref & ok]))
    else:
        R_lo = R_hi = np.nan
    band_ok = np.isfinite(R_lo) and np.isfinite(R_hi)
    if not band_ok and ratio_band is None:
        warnings.warn(
            "PYR2 is silent at every reference point, so the normal R band is "
            "undefined. Points not caught by the C rules are labelled U "
            "(undetermined). Pass reference=make_reference(control) or R0=...",
            stacklevel=2)
    if i0 is not None and np.isfinite(ratio[i0]):
        R0_val = float(ratio[i0])
    elif reference is not None and np.isfinite(reference.R0):
        R0_val = float(reference.R0)
    else:
        R0_val = float(np.sqrt(R_lo * R_hi)) if band_ok else np.nan
    if ratio_band is not None:
        band_lo, band_hi = map(float, ratio_band)
        if not band_ok:
            R_lo, R_hi = band_lo, band_hi
        band_ok = True
    else:
        band_lo, band_hi = R_lo * (1 - eps_ratio), R_hi * (1 + eps_ratio)
    if r_fail is None:
        R_fail = band_hi
    elif r_fail == "log_symmetric":
        R_fail = max(R_hi ** 2, band_hi) if band_ok else np.nan
    else:
        R_fail = max(float(r_fail), band_hi)

    # homeostasis deviation: distance outside the reference envelope
    H, H_each, meas, env, scales = np.zeros(n), {}, {}, {}, {}
    for name, (vals, tol, mode) in (homeostasis or {}).items():
        v = np.asarray(vals, dtype=float).ravel()[order]
        meas[name] = v
        if reference is not None:
            if name not in reference.envelope:
                raise ValueError(f"Measure '{name}' is missing from the reference.")
            lo, hi = reference.envelope[name]
            scale = reference.scale[name]
        else:
            vr = v[ref]
            lo, hi = ((float(np.nanmin(vr)), float(np.nanmax(vr)))
                      if np.isfinite(vr).any() else (np.nan, np.nan))
            if mode == "rel":
                scale = tol * abs((lo + hi) / 2)
            elif mode == "range":
                scale = tol * float(np.nanmax(v) - np.nanmin(v))
            else:
                scale = tol
        env[name], scales[name] = (lo, hi), float(scale)
        diff = np.maximum(np.maximum(lo - v, v - hi), 0.0)
        if not np.isfinite(scale) or scale == 0:
            # flat measure (zero range) or zero baseline: no change = 0,
            # any change = infinitely far; avoids 0/0 = nan blocking phase A
            H_each[name] = np.where(diff == 0, 0.0, np.inf)
        else:
            H_each[name] = diff / scale
        H_each[name] = np.where(np.isfinite(v) & np.isfinite(lo), H_each[name], 0.0)
        H = np.maximum(H, H_each[name])

    phase = np.empty(n, dtype="<U1")
    reason = np.empty(n, dtype="<U16")
    for i in range(n):
        at_R0 = ok[i] and band_ok and band_lo <= ratio[i] <= band_hi
        if f1[i] < f_min and f2[i] < f_min:
            phase[i], reason[i] = "C", "silent"
        elif f2[i] < f_min or (band_ok and ratio[i] > R_fail):
            phase[i], reason[i] = "C", "failure"
        elif ratio[i] <= 1 + eps_lock:
            phase[i], reason[i] = "C", "entrained"
        elif not band_ok:
            phase[i], reason[i] = "U", "no_R0"
        elif band_ok and ratio[i] > band_hi:
            phase[i], reason[i] = "B", "weakening"
        elif at_R0 and H[i] <= 1:
            phase[i], reason[i] = "A", "baseline-like"
        elif at_R0:
            phase[i], reason[i] = "B", "homeostasis"
        else:
            phase[i], reason[i] = "B", "ratio"

    # Marker-based boundaries
    mk_idx, jumps = {}, {}
    for name, vals in (markers or {}).items():
        v = np.asarray(vals, dtype=float).ravel()[order]
        meas.setdefault(name, v)
        mk_idx[name], jumps[name] = marker_boundaries(v, theta)

    mid = (x[:-1] + x[1:]) / 2
    pb = [i for i in range(n - 1) if phase[i] != phase[i + 1]]
    boundaries = []
    for i in pb:
        sup = [k for k, idx in mk_idx.items() if any(abs(i - j) <= 1 for j in idx)]
        boundaries.append({
            "x": float(mid[i]), "uncertainty": float((x[i + 1] - x[i]) / 2),
            "from": str(phase[i]), "to": str(phase[i + 1]),
            "reason_from": str(reason[i]), "reason_to": str(reason[i + 1]),
            "supported_by": sup,
            "marker_jumps": {k: float(J[i]) for k, J in jumps.items()},
        })
    unmatched = [(k, float(mid[j])) for k, idx in mk_idx.items() for j in idx
                 if not any(abs(i - j) <= 1 for i in pb)]

    return PhaseResult(
        x, f1, f2, phase, reason, ratio, H, R0_val, boundaries,
        marker_boundaries={k: [float(mid[j]) for j in idx]
                           for k, idx in mk_idx.items()},
        unmatched=unmatched, measures=meas, H_each=H_each, jumps=jumps,
        params=dict(x_baseline=None if i0 is None else float(x[i0]),
                    x_normal=x_normal, n_reference_points=int(ref.sum()),
                    R_band=(float(R_lo), float(R_hi)), envelope=env, scale=scales,
                    ratio_band=(float(band_lo), float(band_hi)),
                    R_fail=float(R_fail) if band_ok else np.nan, r_fail=r_fail,
                    reference_source=None if reference is None else reference.source,
                    f_min=f_min, eps_lock=eps_lock, eps_ratio=eps_ratio,
                    theta=theta))



def classify_motif1(x, f1, f2, x_baseline=None, plv_angle=None, i_syn=None, gibbs1=None, gibbs2=None,dek1=None, dek2=None,
                    dena1=None, dena2=None, h1=None, h2=None, tol=0.10,
                    theta=0.2, f_min=0.5, eps_lock=0.05,
                    eps_ratio=0.05, x_normal=None, reference=None, R0=None,
                    exclude=None, r_fail=4.0,
                    ratio_band=(1.9, 3.0)):
    """
    Motif 1 classification using every measure.

    Every measure enters the homeostasis deviation H (tolerance = tol x its
    sweep range). Every measure except the firing rates is also used for
    marker-based boundary detection, so that evidence is independent of the
    firing ratio. dena1/2 and h1/2 are optional (not in every sweep).

    exclude : measure names left out of the homeostasis deviation H (they are
              still markers and still plotted). Default: ("f1", "f2") when a
              control reference is used, because PYR1's rate is set by I_stim
              (the control variable), not by the stressor; PYR2 is covered by
              the ratio rules. Default without a reference: nothing excluded
              (the original Motif 1). Pass exclude=() to include everything.
    """
    if exclude is None:
        exclude = ("f1", "f2") if reference is not None else ()
    mk = {}
    if plv_angle is not None:
        mk["PLV_angle"] = plv_angle
    if i_syn is not None:
        mk["I_syn"] = i_syn
    for name, v in (("dENa1", dena1), ("dENa2", dena2), ("h1", h1), ("h2", h2),("Gibbs1", gibbs1), ("Gibbs2", gibbs2),("dEK1", dek1), ("dEK2", dek2)):
        if v is not None:
            mk[name] = v
    homeo = {k: (v, tol, "range") for k, v in dict(f1=f1, f2=f2, **mk).items()
             if k not in exclude}
    return classify_phases(x, f1, f2, x_baseline, homeostasis=homeo, markers=mk,
                           x_normal=x_normal, f_min=f_min, eps_lock=eps_lock,
                           eps_ratio=eps_ratio, theta=theta,
                           reference=reference, R0=R0, r_fail=r_fail,
                           ratio_band=ratio_band)


# ----------------------------------------------------------------- plotting

def _shade(ax, res, letters=True):
    edges = [res.x[0]] + [b["x"] for b in res.boundaries] + [res.x[-1]]
    seq = [res.phase[0]] + [b["to"] for b in res.boundaries]
    seq = ["C" if p == "D" else p for p in seq]   # older results used D = critical
    for lo, hi, p in zip(edges[:-1], edges[1:], seq):
        ax.axvspan(lo, hi, color=PHASE_COLORS[p], lw=0, zorder=0)
        if letters:
            ax.text((lo + hi) / 2, 0.02, p, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", color="gray", fontsize=12)
    for b in res.boundaries:
        ax.axvline(b["x"], color="gray", lw=0.8, ls="--", zorder=1)
    return sorted(set(seq))


def plot_phases(res, ax=None, xlabel=""):
    """Single panel: firing rates with the classified phases shaded."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))
    present = _shade(ax, res)
    ax.plot(res.x, res.f1, "-o", ms=4, color="blue", label="PYR1")
    ax.plot(res.x, res.f2, "-o", ms=4, color="green", label="PYR2")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Firing rate (No. of spikes/s)")
    h, _ = ax.get_legend_handles_labels()
    h += [Patch(color=PHASE_COLORS[p], label=PHASE_LABELS[p]) for p in present]
    ax.legend(handles=h, fontsize=8)
    return ax


MOTIF1_PANELS = [
    ("log_ratio", "Log of firing rate ratio (PYR1/PYR2)",
     [("log_ratio", "log firing rate ratio", "orange")]),
    ("PLV angle", "Degrees", [("PLV_angle", "PLV angle", "red")]),
    ("I_syn", r"$I_{syn_{Glu}}$ ($\mu A/cm^2$)",
     [("I_syn", r"$I_{syn_{Glu}}$", "brown")]),
    ("Gibbs", "Gibbs energy (J/mol) for ATPases",
     [("Gibbs1", "Gibbs ATPase PYR1", "lightpink"),
      ("Gibbs2", "Gibbs ATPase PYR2", "magenta")]),
    ("h", r"Average Na$^+$ inactivation gate value",
     [("h1", r"$\langle h\rangle$ PYR1", "magenta"),
      ("h2", r"$\langle h\rangle$ PYR2", "coral")]),
    ("dENa", r"$\langle\Delta E_{Na^+}\rangle$ (mV)",
     [("dENa1", r"$\langle\Delta E_{Na^+}\rangle$ PYR1", "cyan"),
      ("dENa2", r"$\langle\Delta E_{Na^+}\rangle$ PYR2", "purple")]),
    ("dEK", r"$\langle\Delta E_{K^+}\rangle$ (mV)",
     [("dEK1", r"$\langle\Delta E_{K^+}\rangle$ PYR1", "cyan"),
      ("dEK2", r"$\langle\Delta E_{K^+}\rangle$ PYR2", "purple")]),
    
]


def plot_motif1_panels(res, xlabel="", ncols=2, panels=None, suptitle=None):
    """
    Grid of subplots in the layout of the input figures: every panel shows the
    PYR1 / PYR2 firing rates (left axis) with the classified phases shaded, and
    one measure, or pair of measures, on the right axis.

    Dashed grey lines : phase boundaries (ratio + homeostasis rules).
    Triangles (top)   : marker-based boundaries of the measure in that panel.
    Returns the figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    meas = dict(res.measures)
    with np.errstate(divide="ignore", invalid="ignore"):
        meas["log_ratio"] = np.log10(res.ratio)       # nan where PYR2 silent
    panels = [p for p in (panels or MOTIF1_PANELS)
              if any(name in meas for name, _, _ in p[2])]
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.6 * ncols, 4.4 * nrows),
                             squeeze=False)
    present = []
    for ax, (_, ylabel, series) in zip(axes.ravel(), panels):
        present = _shade(ax, res)
        ax.plot(res.x, res.f1, "-o", ms=3.5, color="blue", label="PYR1", zorder=3)
        ax.plot(res.x, res.f2, "-o", ms=3.5, color="green", label="PYR2", zorder=3)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Firing rate (No. of spikes/s)")
        ax2 = ax.twinx()
        print(series)
        for name, label, color in series:
            if name not in meas:
                continue
            ax2.plot(res.x, meas[name], "-o", ms=3.5, color=color, label=label,
                     zorder=4)
            for xb in res.marker_boundaries.get(name, []):
                print(xb)
                ax.plot(xb, 0.985, marker="v", color=color, ms=8, mec="k",
                        mew=0.6, transform=ax.get_xaxis_transform(),
                        clip_on=False, zorder=6)
        ax2.set_ylabel(ylabel)
        h1, _ = ax.get_legend_handles_labels()
        h2, _ = ax2.get_legend_handles_labels()
        ax2.legend(handles=h1 + h2, fontsize=8, loc="center right",
                   framealpha=0.85)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)

    handles = [Patch(color=PHASE_COLORS[p], label=PHASE_LABELS[p])
               for p in present]
    handles += [Line2D([], [], color="gray", ls="--", lw=0.8,
                       label="Phase boundary"),
                Line2D([], [], color="w", marker="v", mfc="lightgray", mec="k",
                       ms=8, label="Marker-based boundary (this panel's measure)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9,
               frameon=True)
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97 if suptitle else 1))
    return fig






def plot_motif1_panels_H(res, xlabel="", ncols=2, panels=None, suptitle=None):

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    meas = dict(res.H_each)
    with np.errstate(divide="ignore", invalid="ignore"):
        meas["log_ratio"] = np.log10(res.ratio) - np.log10(res.R0)     # nan where PYR2 silent
    panels = [p for p in (panels or MOTIF1_PANELS)
              if any(name in meas for name, _, _ in p[2])]
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.6 * ncols, 4.4 * nrows),
                             squeeze=False)
    present = []
    for ax, (_, ylabel, series) in zip(axes.ravel(), panels):
        present = _shade(ax, res)
        ax.plot(res.x, meas['f1'], "-o", ms=3.5, color="blue", label="PYR1", zorder=3)
        ax.plot(res.x, meas['f2'], "-o", ms=3.5, color="green", label="PYR2", zorder=3)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Firing rate (No. of spikes/s)")
        ax2 = ax.twinx()
        for name, label, color in series:
            if name not in meas:
                continue
            ax2.plot(res.x, meas[name], "-o", ms=3.5, color=color, label=label,
                     zorder=4)
            for xb in res.marker_boundaries.get(name, []):
                ax.plot(xb, 0.985, marker="v", color=color, ms=8, mec="k",
                        mew=0.6, transform=ax.get_xaxis_transform(),
                        clip_on=False, zorder=6)
        ax2.set_ylabel(ylabel)
        h1, _ = ax.get_legend_handles_labels()
        h2, _ = ax2.get_legend_handles_labels()
        ax2.legend(handles=h1 + h2, fontsize=8, loc="center right",
                   framealpha=0.85)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)

    handles = [Patch(color=PHASE_COLORS[p], label=PHASE_LABELS[p])
               for p in present]
    handles += [Line2D([], [], color="gray", ls="--", lw=0.8,
                       label="Phase boundary"),
                Line2D([], [], color="w", marker="v", mfc="lightgray", mec="k",
                       ms=8, label="Marker-based boundary (this panel's measure)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9,
               frameon=True)
    if suptitle:
        fig.suptitle(suptitle, fontsize=15)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97 if suptitle else 1))
    return fig



# ------------------------------------------------------------- robustness

def robustness(param, values, **kw):
    """
    Boundary locations as one parameter varies (the model is deterministic, so
    parameter sensitivity, not noise, is the uncertainty to report).

    param  : name of a classify_motif1 argument (tol, eps_ratio, eps_lock,
             f_min, x_normal, ...), or "reference" with a list of
             NormalReference objects (e.g. built from neighbouring I_stim trials).
    values : the values to try.
    kw     : every other classify_motif1 argument, as in a normal call.

    Returns a list of (value, [(from, to, x*), ...]).
        rob = robustness("tol", [0.05, 0.10, 0.20], x=x, f1=f1, f2=f2, ...)
        print(robustness_table(rob))
    """
    out = []
    for v in values:
        res = classify_motif1(**{**kw, param: v})
        out.append((v, [(b["from"], b["to"], b["x"]) for b in res.boundaries]))
    return out


def robustness_table(rob, label=None):
    """Text table: one row per parameter value, one column per boundary."""
    def name(v):
        return getattr(v, "source", v) if label is None else label(v)
    lines = []
    for v, bs in rob:
        cells = "   ".join(f"{a}->{b} {x:.4g}" for a, b, x in bs) or "(no boundaries)"
        lines.append(f"{str(name(v)):>14} | {cells}")
    return "\n".join(lines)