"""
Restoration metrics for Motif 1 under stimulation (ACS / DBS),
using the SAME phase rules as motif1_phase_analysis.py.

Idea
----
1. The unstimulated stressor sweep is classified as before. Its control
   trial gives the "normal reference": the normal envelope of every measure,
   plus the tolerance scales.
2. Every point of a stimulation heatmap (e.g. amplitude x frequency) is
   classified with the same rules, judged against that same reference.
3. Summary metrics are then simple counts:
     restored fraction = share of the grid in phase A (Normal)
     improved fraction = share of the grid in a better phase than before stimulation
     worsened fraction = share of the grid in a worse phase than before stimulation

Your heatmap data is assumed to be 2-D arrays of shape (n_amp, n_freq),
one per measure. Rename to match your own variables.
"""

import numpy as np
from motif1_phase_analysis import classify_motif1, make_reference, NORMAL_RANGES

# Ranking used to compare phases: higher is better
RANK = {"C": 0, "B": 1, "A": 2}


# --------------------------------------------------------------------------
# Step 1. Classify ONE point with the Motif 1 rules
# --------------------------------------------------------------------------
def phase_of_point(f1, f2, measures, ref,
                   f_min=0.5, eps_lock=0.05, ratio_band=(1.9, 3.0), r_fail=4.0):
    """
    Return "A", "B" or "C" for a single run, using the same rules
    (and the same order) as classify_phases().

    f1, f2   : firing rates of PYR1 and PYR2
    measures : dict, measure name -> value at this point
               (same names as in the reference: PLV_angle, I_syn, Gibbs1, ...)
    ref      : NormalReference from make_reference(control result)
    """
    # --- Critical rules ---
    if f1 < f_min and f2 < f_min:
        return "C"                      # both neurons silent
    if f2 < f_min:
        return "C"                      # transmission failure (PYR2 silent)

    R = f1 / f2                         # firing ratio PYR1/PYR2
    if R > max(r_fail, ratio_band[1]):
        return "C"                      # transmission failure (ratio too high)
    if R <= 1 + eps_lock:
        return "C"                      # 1:1 entrainment

    # --- Weakening (ratio above the normal band, below failure) ---
    if R > ratio_band[1]:
        return "B"

    # --- Homeostasis deviation H: how far the measures are outside normal ---
    H = 0.0
    for name, (lo, hi) in ref.envelope.items():
        value = measures[name]
        if not np.isfinite(value) or not np.isfinite(lo):
            continue                    # missing values are ignored, as in the original
        distance = max(lo - value, value - hi, 0.0)
        scale = ref.scale[name]
        if not np.isfinite(scale) or scale == 0:
            d = 0.0 if distance == 0 else np.inf
        else:
            d = distance / scale
        H = max(H, d)

    # --- Normal or subcritical ---
    if R >= ratio_band[0] and H <= 1:
        return "A"
    return "B"


# --------------------------------------------------------------------------
# Step 2. Classify a whole stimulation heatmap
# --------------------------------------------------------------------------
def phase_map(f1_map, f2_map, measure_maps, ref, **rules):
    """
    f1_map, f2_map : 2-D arrays of firing rates over the stimulation grid
    measure_maps   : dict, measure name -> 2-D array (same shape)
    Returns a 2-D array of "A" / "B" / "C".
    """
    missing = [k for k in ref.envelope if k not in measure_maps]
    if missing:
        raise ValueError(f"These measures are in the reference but not in "
                         f"measure_maps: {missing}")

    phases = np.empty(f1_map.shape, dtype="<U1")
    for i in range(f1_map.shape[0]):
        for j in range(f1_map.shape[1]):
            point = {name: m[i, j] for name, m in measure_maps.items()}
            phases[i, j] = phase_of_point(f1_map[i, j], f2_map[i, j],
                                          point, ref, **rules)
    return phases


# --------------------------------------------------------------------------
# Step 3. Summary numbers for one heatmap
# --------------------------------------------------------------------------
def summarize(phases, pre_phase, weights=None):
    """
    phases    : 2-D array from phase_map()
    pre_phase : phase of the same stressor condition WITHOUT stimulation
    weights   : optional 2-D array of cell areas (for a non-uniform grid)
    """
    if weights is None:
        weights = np.ones(phases.shape)
    total = weights.sum()

    def share(mask):
        return float((weights * mask).sum() / total)

    rank_map = np.vectorize(RANK.get)(phases)
    return {
        "pre_phase": pre_phase,
        "frac_A": share(phases == "A"),     # restored
        "frac_B": share(phases == "B"),
        "frac_C": share(phases == "C"),
        "frac_improved": share(rank_map > RANK[pre_phase]),
        "frac_worsened": share(rank_map < RANK[pre_phase]),
    }


