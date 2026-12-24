"""
Summary metrics for the stimulation results (Motif 1 and Motif 2).

Built for the heatmaps you have DURING stimulation, one value per
(amplitude, frequency) trial:
    firing rate, PLV angle, PLV magnitude, mean synaptic current,
    mean Na+ and K+ Nernst drift, mean Na+ inactivation (h)

For every (stressor condition, stimulation type) it computes, per measure:
    D_pre        deviation from normal WITHOUT stimulation
    D_stim       deviation from normal during stimulation (best + grid median)
    R            restoration index (D_pre - D_stim) / D_pre (best + median)
    frac_normal  share of the grid where the measure is back in its normal range
and in addition:
    firing-rate reduction (absolute and relative)
    PYR1/PYR2 ratio (Motif 1) or PYR/INH ratio (Motif 2) vs its normal band
    synchrony from PLV magnitude (pre, during, change, desynchronized share;
        desynchronized = PLV more than 0.05 below its normal band)
    phase fractions A / B / C, improved, worsened   (motif1_restoration.py)
      - "worsened" includes worsening WITHIN a phase: median restoration index
        across measures <= -margin, OR either Na+ inactivation gate (h) moved
        at least `margin` further from normal (h veto)
    depolarization block: share of the grid where a neuron is silent AND its
        mean Na+ inactivation gate h is below the normal band (outside tolerance)

"Normal" = the range of each measure over the physiological normal range of
the stressor in the control trial (no stimulation), exactly as in the phase
analysis. Deviation is measured in tolerance units (tol x sweep range), the
same scale the phase classifier uses, so D <= 1 means "within tolerance".
Firing rates and ratios use relative deviation (fraction of the normal value).

Heatmaps: 2-D arrays, rows = amplitude, columns = frequency.
"""

import numpy as np
import pandas as pd


# Measure names. Use the same keys in the sweep dict, the pre dict and the
# heatmap dict. Rename here if your variables are called differently.
MOTIF1_MEASURES = ["f1", "f2", "PLV_angle", "PLV_mag", "I_syn",
                   "dENa1", "dENa2", "dEK1", "dEK2", "h1", "h2"]
MOTIF1_RATES = ["f1", "f2"]

# Motif 2 names follow the Motif 2 phase script (I_GABA, dENa_PYR, h_INH, ...)
MOTIF2_MEASURES = ["f_pyr", "f_inh", "PLV_angle", "PLV_mag", "I_GABA",
                   "dENa_PYR", "dENa_INH", "dEK_PYR", "dEK_INH",
                   "h_PYR", "h_INH"]
MOTIF2_RATES = ["f_pyr", "f_inh"]


# ==========================================================================
# 1. Normal ranges from the control sweep (no stimulation)
# ==========================================================================
def normal_bands(x, sweep, x_normal, tol=0.10, rate_keys=()):
    """
    x        : stressor values of the control sweep
    sweep    : dict, measure name -> 1-D array over the sweep
    x_normal : (lo, hi) physiological normal range, e.g. (3.75, 5.0) for Ko_rest
    tol      : tolerance, as in classify_motif1 (default 0.10)
    rate_keys: measures judged by relative deviation (firing rates, ratios)

    Returns dict, name -> (lo, hi, scale)
        lo, hi : min and max over the normal range
        scale  : tol * (sweep range)   for ordinary measures (same as phase code)
                 |centre of band|      for rates (deviation = fraction of normal)
    """
    x = np.asarray(x, dtype=float)
    inside = (x >= x_normal[0] - 1e-9) & (x <= x_normal[1] + 1e-9)
    if not inside.any():
        raise ValueError(f"No sweep point inside the normal range {x_normal}")

    bands = {}
    for name, values in sweep.items():
        v = np.asarray(values, dtype=float)
        lo, hi = float(np.nanmin(v[inside])), float(np.nanmax(v[inside]))
        if name in rate_keys:
            scale = abs((lo + hi) / 2)
        else:
            scale = tol * float(np.nanmax(v) - np.nanmin(v))
        bands[name] = (lo, hi, scale)
    return bands


# ==========================================================================
# 2. Small helpers
# ==========================================================================
def deviation(value, band):
    """
    Distance outside the normal band, divided by the band's scale.
    0 inside the band. Works on a number or a whole heatmap.
    """
    lo, hi, scale = band
    value = np.asarray(value, dtype=float)
    dist = np.maximum(np.maximum(lo - value, value - hi), 0.0)
    if not np.isfinite(scale) or scale == 0:
        return np.where(dist == 0, 0.0, np.inf)   # flat measure: any change = far
    return dist / scale


def restoration_index(D_pre, D_map):
    """1 = fully back to normal, 0 = no change, < 0 = worse.
    nan when the measure was already normal before stimulation."""
    D_map = np.asarray(D_map, dtype=float)
    if not np.isfinite(D_pre) or D_pre == 0:
        return np.full(D_map.shape, np.nan)
    return (D_pre - D_map) / D_pre


def grid_stats(M, amps, freqs, best="max"):
    """Best value on the grid, where it occurs (amp, freq), and the median."""
    M = np.asarray(M, dtype=float)
    finite = np.isfinite(M)
    if not finite.any():
        return np.nan, np.nan, np.nan, np.nan
    M_search = np.where(finite, M, -np.inf if best == "max" else np.inf)
    k = np.argmax(M_search) if best == "max" else np.argmin(M_search)
    i, j = np.unravel_index(k, M.shape)
    return float(M[i, j]), float(amps[i]), float(freqs[j]), float(np.median(M[finite]))


def put(row, name, M, amps, freqs, best="max"):
    """Store best / where / median of heatmap M in the table row."""
    b, a, f, med = grid_stats(M, amps, freqs, best)
    row[f"{name}_best"] = b
    row[f"{name}_best_amp"] = a
    row[f"{name}_best_freq"] = f
    row[f"{name}_median"] = med


# ==========================================================================
# 3. Metric blocks
# ==========================================================================
def measure_block(row, name, pre, M, band, amps, freqs):
    """Deviation, restoration index and back-to-normal share for one measure."""
    D_pre = float(deviation(pre, band))
    D_map = deviation(M, band)
    row[f"{name}_pre"] = float(pre)
    row[f"{name}_D_pre"] = D_pre
    put(row, f"{name}_D_stim", D_map, amps, freqs, best="min")
    put(row, f"{name}_R", restoration_index(D_pre, D_map), amps, freqs, best="max")
    row[f"{name}_frac_normal"] = float(np.mean(D_map <= 1))   # within tolerance


def rate_drop_block(row, name, pre, M, amps, freqs):
    """Stimulation-induced firing-rate reduction (positive = rate went down)."""
    M = np.asarray(M, dtype=float)
    drop = pre - M
    rel = drop / pre if pre > 0 else np.full(M.shape, np.nan)
    put(row, f"{name}_drop", drop, amps, freqs, best="max")
    put(row, f"{name}_rel_drop", rel, amps, freqs, best="max")


def ratio_block(row, name, pre_num, pre_den, num_map, den_map, band,
                amps, freqs, f_min=0.5):
    """Firing ratio (PYR1/PYR2 or PYR/INH) against its normal band."""
    num_map, den_map = np.asarray(num_map, float), np.asarray(den_map, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_map = np.where(den_map >= f_min, num_map / den_map, np.nan)
    ratio_pre = pre_num / pre_den if pre_den >= f_min else np.nan
    measure_block(row, name, ratio_pre, ratio_map, band, amps, freqs)
    row[f"{name}_frac_in_band"] = float(np.mean((ratio_map >= band[0]) &
                                                (ratio_map <= band[1])))
    return ratio_map


def synchrony_block(row, plv_pre, plv_map, amps, freqs, plv_band=None,
                    plv_max=0.3, plv_tol=0.05):
    """
    Synchrony from PLV magnitude (0 = no phase locking, 1 = fully locked).
    desynchronized = PLV more than plv_tol below the normal band:
                         PLV < lo - plv_tol     (plv_tol = 0.05 by default)
                     where lo = lowest PLV over the physiological normal range
                     of the control sweep (PLV_mag band from normal_bands()).
                     plv_tol is 5% of the PLV scale (0-1), the same 5% tolerance
                     as elsewhere but on PLV's own bounded scale, so the cut-off
                     means the same for every stressor.
                     (PLV < plv_max if there is no normal band.)
    Notes: earlier versions used PLV <= hi (top of the band), which counted
    almost every setting as desynchronized (hi ~0.9997-0.9999); a tolerance of
    tol x (PLV range over the sweep) was also tried, but it collapses to
    ~0.002-0.003 where PLV barely varies across the sweep (glutamate, Ko_rest).
    """
    plv_map = np.asarray(plv_map, dtype=float)
    if plv_band is not None:
        lo = plv_band[0]
        limit = lo - plv_tol
    else:
        limit = plv_max
    desync = plv_map < limit
    row["PLV_mag_pre"] = float(plv_pre)
    put(row, "PLV_mag_stim", plv_map, amps, freqs, best="min")
    put(row, "PLV_mag_change", plv_map - plv_pre, amps, freqs, best="min")
    row["PLV_desync_limit"] = float(limit)
    row["frac_desync"] = float(np.mean(desync))
    return desync


# ==========================================================================
# 3b. Change before -> during stimulation, including change WITHIN a phase
# ==========================================================================
RANK = {"C": 0, "B": 1, "A": 2}

CHANGE_MEASURES_M1 = ["f1", "f2", "PLV_angle", "PLV_mag", "I_syn",
                      "dENa1", "dENa2", "dEK1", "dEK2", "h1", "h2"]
CHANGE_MEASURES_M2 = list(MOTIF2_MEASURES)

# Measures with a veto inside a phase: if any of these gets worse by the
# margin, the cell counts as worsened even when the median says otherwise.
VETO_MEASURES_M1 = ["h1", "h2"]
VETO_MEASURES_M2 = ["h_PYR", "h_INH"]

# (label, rate key, h key) for the depolarization-block check
DEPOL_PAIRS_M1 = [("PYR1", "f1", "h1"), ("PYR2", "f2", "h2")]
DEPOL_PAIRS_M2 = [("PYR", "f_pyr", "h_PYR"), ("INH", "f_inh", "h_INH")]


def depol_block_block(row, maps, pre, bands, pairs, f_min=None, h_tol=None,
                      h_abs=None):
    """Depolarization-block columns: share of the grid per neuron and for any
    neuron, and whether the cell was already blocked before stimulation."""
    blk = depol_block_map(maps, bands, pairs, f_min, h_tol, h_abs)
    pre_maps = {k: np.array([[v]]) for k, v in pre.items()}
    blk_pre = depol_block_map(pre_maps, bands, pairs, f_min, h_tol, h_abs)
    for label, _, _ in pairs:
        row[f"depol_block_pre_{label}"] = bool(blk_pre[label][0, 0])
        row[f"frac_depol_block_{label}"] = float(np.mean(blk[label]))
    row["depol_block_pre_any"] = bool(blk_pre["any"][0, 0])
    row["frac_depol_block_any"] = float(np.mean(blk["any"]))
    return blk["any"]


def restoration_per_measure(maps, pre, bands, name):
    """R_k map for one measure. If the measure was normal before stimulation:
    -1 where stimulation pushes it outside tolerance, else 0."""
    D_pre = float(deviation(pre[name], bands[name]))
    D_map = deviation(maps[name], bands[name])
    if D_pre > 0:
        return (D_pre - D_map) / D_pre
    return np.where(D_map > 1, -1.0, 0.0)


def median_restoration_map(maps, pre, bands, names):
    """
    Per grid cell: median over measures of R_k = (D_pre - D_stim) / D_pre.
    Returns (median map, number of measures that got worse per cell).
    """
    R_all, worse_count = [], 0
    for name in names:
        if name not in maps or name not in bands or name not in pre:
            continue
        R = restoration_per_measure(maps, pre, bands, name)
        R_all.append(R)
        worse_count = worse_count + (R < 0)
    return np.nanmedian(np.stack(R_all), axis=0), worse_count


def veto_map(maps, pre, bands, names, margin=0.2):
    """
    True where ANY of the veto measures (e.g. h1, h2) moved at least `margin`
    further from normal (R_k <= -margin), whatever the other measures did.
    """
    flag = None
    for name in names:
        if name not in maps or name not in bands or name not in pre:
            continue
        worse = restoration_per_measure(maps, pre, bands, name) <= -margin
        flag = worse if flag is None else (flag | worse)
    return flag


# One rule for depolarization block, used by the summary table AND the plots.
# Change it here (or pass the arguments) and both stay consistent.
DEPOL = dict(
    f_min=0.5,     # neuron counts as silent below this rate (spikes/s)
    h_tol=1.0,     # h must be below its normal band by more than h_tol
                   # tolerance units (0 = anywhere below the band)
    h_abs=None,    # OR give an absolute threshold, e.g. 0.1: blocked if h < h_abs
                   # (then h_tol is ignored)
)


def _depol_rule(f_min=None, h_tol=None, h_abs=None):
    return (DEPOL["f_min"] if f_min is None else f_min,
            DEPOL["h_tol"] if h_tol is None else h_tol,
            DEPOL["h_abs"] if h_abs is None else h_abs)


def depol_block_map(maps, bands, pairs, f_min=None, h_tol=None, h_abs=None):
    """
    Depolarization block: the neuron is silent (rate < f_min) AND its mean Na+
    inactivation gate h is low:
        h_abs given : h < h_abs
        otherwise   : h below its normal band by more than h_tol tolerance units

    pairs : list of (label, rate key, h key), e.g.
            [("PYR1", "f1", "h1"), ("PYR2", "f2", "h2")]
    Returns dict label -> boolean map, plus "any" (any neuron blocked).
    """
    f_min, h_tol, h_abs = _depol_rule(f_min, h_tol, h_abs)
    out, any_block = {}, None
    for label, f_key, h_key in pairs:
        f = np.asarray(maps[f_key], dtype=float)
        h = np.asarray(maps[h_key], dtype=float)
        if h_abs is not None:
            h_low = h < h_abs
        else:
            lo, hi, scale = bands[h_key]
            below = (lo - h) / scale if scale > 0 else np.where(h < lo, np.inf, 0.0)
            h_low = below > h_tol
        blocked = (f < f_min) & h_low
        out[label] = blocked
        any_block = blocked if any_block is None else (any_block | blocked)
    out["any"] = any_block
    return out


def explain_depol(maps, bands, pairs, cells, amps=None, freqs=None,
                  f_min=None, h_tol=None, h_abs=None):
    """
    Print, for chosen grid cells, why each neuron is or is not counted as
    depolarization block.  cells : list of (row i, column j).
    """
    f_min, h_tol, h_abs = _depol_rule(f_min, h_tol, h_abs)
    rule = (f"h < {h_abs}" if h_abs is not None
            else f"h below normal band by > {h_tol} tolerance units")
    print(f"rule: rate < {f_min} spikes/s  AND  {rule}")
    for i, j in cells:
        where = (f"amp {amps[i]:g}, freq {freqs[j]:g} Hz"
                 if amps is not None and freqs is not None else f"cell ({i}, {j})")
        print(f"-- {where}")
        for label, f_key, h_key in pairs:
            f = float(np.asarray(maps[f_key])[i, j])
            h = float(np.asarray(maps[h_key])[i, j])
            lo, hi, scale = bands[h_key]
            below = (lo - h) / scale if scale > 0 else np.nan
            silent = f < f_min
            low = (h < h_abs) if h_abs is not None else (below > h_tol)
            print(f"   {label}: rate {f:.3g} (silent: {silent})   h {h:.3g}, "
                  f"normal band [{lo:.3g}, {hi:.3g}], below by {below:.2f} "
                  f"tolerance units (low: {low})   -> blocked: {silent and low}")


def change_fractions(phases, pre_phase, R_med, margin=0.2, veto=None):
    """
    improved / unchanged / worsened per cell, counting changes within a phase.
    veto : optional boolean map (from veto_map). Within the same phase, a cell
           flagged there counts as worsened even if the median looks fine, and
           can never count as improved.
    Returns (fractions dict, change map: +1 improved, 0 unchanged, -1 worsened).
    """
    rank = np.vectorize(RANK.get)(phases)
    r0 = RANK[pre_phase]
    if veto is None:
        veto = np.zeros(phases.shape, dtype=bool)

    better_phase = rank > r0
    worse_phase = rank < r0
    same = rank == r0
    worse_median = same & (R_med <= -margin)
    worse_veto = same & veto & ~worse_median           # caught ONLY by the veto
    worse_within = worse_median | worse_veto
    better_within = same & (R_med >= margin) & ~veto

    change = np.zeros(phases.shape, dtype=int)
    change[better_phase | better_within] = 1
    change[worse_phase | worse_within] = -1

    out = {
        "frac_improved":             float(np.mean(change == 1)),
        "frac_unchanged":            float(np.mean(change == 0)),
        "frac_worsened":             float(np.mean(change == -1)),
        "frac_improved_phase":       float(np.mean(better_phase)),
        "frac_improved_within":      float(np.mean(better_within)),
        "frac_worsened_phase":       float(np.mean(worse_phase)),
        "frac_worsened_within":      float(np.mean(worse_within)),
        "frac_worsened_within_veto": float(np.mean(worse_veto)),
        "change_margin":             margin,
    }
    return out, change


# ==========================================================================
# 4. One table row per (condition, stimulation type)
# ==========================================================================
def motif1_summary(label, stim, amps, freqs, maps, pre, bands,
                   ratio_band=(1.9, 3.0), phases=None, pre_phase=None,
                   plv_max=0.3, margin=0.2, return_change=False, h_tol=None):
    """
    label : stressor condition, e.g. "Ko_rest = 8 mM"
    stim  : "ACS" or "DBS"
    maps  : dict, measure name -> heatmap during stimulation (MOTIF1_MEASURES)
    pre   : dict, measure name -> value at this condition WITHOUT stimulation
    bands : dict from normal_bands() on the control sweep
    phases, pre_phase : optional, from motif1_restoration.phase_map / ctrl.phase
    margin : median restoration index needed to count a change within a phase;
             also the threshold for the h1/h2 veto
    return_change : if True, return (row, change_map) instead of row
    h_tol  : depolarization-block override (default: DEPOL["h_tol"]);
             set the rule once in DEPOL so the table and plots agree
    """
    row = {"motif": "Motif 1", "condition": label, "stim": stim}
    change = None

    # every measure: deviation, restoration index, back-to-normal share
    for name in MOTIF1_MEASURES:
        if name in maps and name in bands and name in pre:
            measure_block(row, name, pre[name], maps[name], bands[name], amps, freqs)

    # firing-rate reduction
    for name in MOTIF1_RATES:
        rate_drop_block(row, name, pre[name], maps[name], amps, freqs)

    # PYR1/PYR2 ratio, normal band 1.9-3
    ratio_block(row, "ratio", pre["f1"], pre["f2"], maps["f1"], maps["f2"],
                (ratio_band[0], ratio_band[1], (ratio_band[0] + ratio_band[1]) / 2),
                amps, freqs)

    # synchrony
    desync = synchrony_block(row, pre["PLV_mag"], maps["PLV_mag"], amps, freqs,
                             bands.get("PLV_mag"), plv_max)

    # phase fractions, and change including change within a phase
    if phases is not None:
        from motif1_restoration import summarize
        row.update(summarize(phases, pre_phase))          # frac_A, frac_B, frac_C
        R_med, n_worse = median_restoration_map(maps, pre, bands, CHANGE_MEASURES_M1)
        veto = veto_map(maps, pre, bands, VETO_MEASURES_M1, margin)
        fr, change = change_fractions(phases, pre_phase, R_med, margin, veto)
        row.update(fr)                                    # replaces phase-only improved/worsened
        put(row, "R_median_measures", R_med, amps, freqs, best="max")
        row["frac_A_and_desync"] = float(np.mean((phases == "A") & desync))

    # depolarization block (silent neuron + Na+ inactivation below normal)
    depol_block_block(row, maps, pre, bands, DEPOL_PAIRS_M1, h_tol=h_tol)

    return (row, change) if return_change else row


def motif2_summary(label, stim, amps, freqs, maps, pre, bands,
                   phases=None, pre_phase=None, plv_max=0.3,
                   margin=0.2, return_change=False, h_tol=None,
                   exclude=(), reasons=None):
    """
    One table row for Motif 2 (PYR + INH).

    maps, pre, bands : as for motif1_summary, with the MOTIF2_MEASURES names.
    bands must contain "EI_ratio" = normal band of f_inh / f_pyr (the R of the
    Motif 2 classification), see the example at the bottom.
    phases, pre_phase : from motif2_restoration.phase_map / ctrl.phase
    exclude : measures left out of the within-phase change score and the h veto,
              e.g. ("dEK_PYR", "dEK_INH") for Ko_rest, as in the phase rules
    reasons : optional reason map from phase_map(..., return_reasons=True);
              adds the share of the grid per rule (why cells are B or C)
    """
    row = {"motif": "Motif 2", "condition": label, "stim": stim}

    for name in MOTIF2_MEASURES:
        if name in maps and name in bands and name in pre:
            measure_block(row, name, pre[name], maps[name], bands[name], amps, freqs)

    for name in MOTIF2_RATES:
        rate_drop_block(row, name, pre[name], maps[name], amps, freqs)

    # E/I balance: R = f_INH / f_PYR, as in the Motif 2 phase rules
    ratio_block(row, "EI_ratio", pre["f_inh"], pre["f_pyr"],
                maps["f_inh"], maps["f_pyr"], bands["EI_ratio"], amps, freqs)

    # PYR-INH phase locking (reported only; not a Motif 2 restoration criterion)
    if "PLV_mag" in maps and "PLV_mag" in pre:
        synchrony_block(row, pre["PLV_mag"], maps["PLV_mag"], amps, freqs,
                        bands.get("PLV_mag"), plv_max)

    change = None
    if phases is not None:
        from motif2_restoration import summarize, reason_counts
        row.update(summarize(phases, pre_phase))
        names = [n for n in CHANGE_MEASURES_M2 if n not in exclude]
        R_med, n_worse = median_restoration_map(maps, pre, bands, names)
        veto = veto_map(maps, pre, bands,
                        [n for n in VETO_MEASURES_M2 if n not in exclude], margin)
        fr, change = change_fractions(phases, pre_phase, R_med, margin, veto)
        row.update(fr)
        put(row, "R_median_measures", R_med, amps, freqs, best="max")
        if reasons is not None:
            row.update(reason_counts(reasons))

    depol_block_block(row, maps, pre, bands, DEPOL_PAIRS_M2, h_tol=h_tol)

    return (row, change) if return_change else row

