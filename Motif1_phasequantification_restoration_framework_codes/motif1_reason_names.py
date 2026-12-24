"""Motif 1 phase-reason names: one table shared by the 2D and 3D phase-map notebooks.

Codes  = the reason strings motif1_phase_analysis.classify_motif1 returns (unchanged, as in the 1D analysis).
Labels = the display labels of the 1D reason figure (motif1_phase_quantification_analysis.ipynb,
         'Mechanistic analysis' cell, dict COL -> motif1_phase_reasons_1d.pdf).
Two codes exist only in the 2D/3D maps (in_1d = False):
  'near-silent' : a cell fires but at <= 0.1 Hz -> C (never fires on these grids, f_min already makes them C);
  'no data'     : ionic measures missing, phase N (not classified).
'no_R0' is a 1D classifier code with no label in the 1D figure (it never occurs); it uses the phase name.
"""

REASON_NAMES = {  # code: (phase, display label, in_1d)
    'baseline-like': ('A', 'A: Normal', True),
    'homeostasis':   ('B', 'B: ionic state displaced', True),
    'ratio':         ('B', 'B: tighter coupling (1.05 < R < 1.9)', True),
    'weakening':     ('B', 'B: weakened transmission (3 < R <= 4)', True),
    'entrained':     ('C', 'C: 1:1 entrainment', True),
    'failure':       ('C', 'C: transmission failure', True),
    'silent':        ('C', 'C: silent', True),
    'near-silent':   ('C', 'C: near-silent (<= 0.1 Hz)', False),
    'no_R0':         ('U', 'U: Undetermined', True),
    'no data':       ('N', 'no data', False),
}


def label(code):
    """Full display label, e.g. 'C: 1:1 entrainment'."""
    return REASON_NAMES[code][1]


def short(code):
    """Label without the phase prefix, e.g. '1:1 entrainment' (for 'C: ...' lists)."""
    return label(code).split(': ', 1)[-1]


def codes(phase):
    """Reason codes of one phase, in table order (the 1D figure order)."""
    return [c for c, (p, _, _) in REASON_NAMES.items() if p == phase]
