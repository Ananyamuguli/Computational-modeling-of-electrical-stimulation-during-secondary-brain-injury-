"""Helper functions for the Motif 2 LHS robustness analysis.

Settings come from motif2_lhs_settings.py. Motif 1 functions are imported from lhs_analysis.py where they apply
unchanged; Motif 2 phase labels and restoration come from motif2_phase_analysis.py / motif2_restoration.py
(read-only).

Part B: extract_motif2_scalars(arm_folder) writes <arm>/motif2_csv/<arm>_choice{N}_scalars.csv;
check_motif2_csvs(arm_folder) runs the extraction checks.
"""
import os
import gc
import glob
import pickle as pkl
import numpy as np
import pandas as pd

from motif2_lhs_settings import *


# ---------------------------------------------------------------- Part B: extraction
def pkl_path(arm_dir, seed, choice):
    """The one pickle of an arm for LHS seed (analysis_<seed>) and choice."""
    files = glob.glob(os.path.join(arm_dir, f'*_robustness_analysis_{seed}_choice{choice}_1.pkl'))
    if len(files) != 1:
        raise FileNotFoundError(f'{arm_dir}: expected 1 file for seed {seed} choice {choice}, found {files}')
    return files[0]


def csv_path(arm_dir, choice):
    arm = os.path.basename(os.path.abspath(arm_dir))
    return os.path.join(arm_dir, CSV_SUBDIR, f'{arm}_choice{choice}_scalars.csv')


def read_scalars(arm_dir, choice):
    """Read an arm x choice CSV. round_trip parsing gives back the pickle values exactly
    (pandas' default parser can differ in the last digit, ~1e-13 relative)."""
    return pd.read_csv(csv_path(arm_dir, choice), float_precision='round_trip')


def lhs_column_names(runs):
    """Names of the lhs_space columns: each is matched to the named key with identical values over all runs.
    The last two (no named key) are Amp_dbs, f_dbs."""
    lhs = np.asarray(runs[0]['lhs_space'], dtype=float)
    keys = [k for k in runs[0] if k not in TRACE_COLS]
    names = []
    for j in range(lhs.shape[1]):
        match = [k for k in keys if np.array_equal([r[k] for r in runs], lhs[:, j])]
        names.append(COLUMN_ALIASES.get(match[0], match[0]) if match else None)
    if names[-4:] != ['Amp_ac', 'f_ac', None, None] or None in names[:-2]:
        raise RuntimeError(f'unexpected lhs_space layout: {names}')
    return names[:-2] + ['Amp_dbs', 'f_dbs']


def read_one_pickle(path, seed, choice):
    """Scalar table of one pickle: seed, run_id, parameters, stimulation columns (choices 1-4), outputs."""
    with open(path, 'rb') as fh:
        runs = pkl.load(fh)
    names = lhs_column_names(runs)
    lhs = pd.DataFrame(np.asarray(runs[0]['lhs_space'], dtype=float), columns=names)
    out = pd.DataFrame({k: [r[k] for r in runs] for k in RAW_OUTPUTS}, dtype=float)
    del runs
    gc.collect()

    d = pd.DataFrame({SEED_COL: seed, 'run_id': seed * 10000 + np.arange(len(lhs))})   # run_id as in Motif 1
    for p in PARAMS:      # stressors not varied in this arm -> constant baseline values
        d[p] = lhs[p] if p in lhs else CONSTANT_STRESSORS[p]
    if choice > 0:        # applied pair = sampled values, the other modality was off (0)
        for c in STIM_COLS:
            d[c] = lhs[c] if c in STIM_APPLIED[choice] else 0.0
    return pd.concat([d, out], axis=1)


def extract_motif2_scalars(arm_folder, log=print):
    """One CSV per choice for an arm, pooling the 5 LHS seeds. Pickles are read one at a time."""
    arm_folder = os.path.abspath(arm_folder)
    folder = os.path.basename(arm_folder)
    os.makedirs(os.path.join(arm_folder, CSV_SUBDIR), exist_ok=True)
    for choice in CHOICES:
        parts = [read_one_pickle(pkl_path(arm_folder, s, choice), s, choice) for s in range(N_SEEDS)]
        t = pd.concat(parts, ignore_index=True)
        t.insert(0, 'arm', ARMS[folder])
        t.to_csv(csv_path(arm_folder, choice), index=False)
        log(f'  {folder} choice{choice} ({CHOICES[choice]}): {len(t)} rows -> {os.path.relpath(csv_path(arm_folder, choice), arm_folder)}')
        del parts, t
        gc.collect()


# ---------------------------------------------------------------- Part B: checks
def varied_stressors(arm_folder):
    """Stressors stored in the arm's pickles (the others were held at baseline)."""
    with open(pkl_path(arm_folder, 0, 0), 'rb') as fh:
        keys = {COLUMN_ALIASES.get(k, k) for k in pkl.load(fh)[0]}
    return [s for s in STRESSORS if s in keys]


def check_motif2_csvs(arm_folder, log=print):
    """Row counts, parameter identity across choices, constant stressors, NaN / inf counts.
    Returns a dict of check tables; raises if the parameters differ between choices."""
    arm_folder = os.path.abspath(arm_folder)
    tabs = {c: read_scalars(arm_folder, c) for c in CHOICES}

    # 1. rows per seed and choice
    counts = pd.DataFrame({CHOICES[c]: t.groupby(SEED_COL).size() for c, t in tabs.items()})
    log('  rows per seed x choice:\n' + counts.to_string())

    # 2. model parameters identical across choices for every (seed, run_id)
    key = [SEED_COL, 'run_id']
    base = tabs[0].set_index(key)[PARAMS]
    mism = {}
    for c in list(CHOICES)[1:]:
        other = tabs[c].set_index(key)[PARAMS].reindex(base.index)
        bad = base.values != other.values          # exact equality (deterministic model, same LHS draw)
        mism[CHOICES[c]] = pd.Series(bad.any(axis=1), index=base.index).groupby(level=0).sum()
    mism = pd.DataFrame(mism)
    log('  runs whose parameters differ from baseline, per seed x choice:\n' + mism.to_string())

    # 3. stressors not in the arm equal the baseline values
    varied = varied_stressors(arm_folder)
    const = {s: v for s, v in CONSTANT_STRESSORS.items() if s not in varied}
    const_ok = {s: bool(all((t[s] == v).all() for t in tabs.values())) for s, v in const.items()}
    ranges = {s: (round(tabs[0][s].min(), 4), round(tabs[0][s].max(), 4)) for s in varied}
    log(f'  varied stressors (in the pickles): {ranges}')
    log(f'  constant stressors not stored in the pickles, set to baseline: '
        + ', '.join(f'{s} = {v} ({"ok" if const_ok[s] else "MISMATCH"})' for s, v in const.items()))

    # 4. NaN / inf per column (only columns with any are listed)
    bad_vals = pd.DataFrame({CHOICES[c]: t.select_dtypes('number').apply(lambda x: (~np.isfinite(x)).sum())
                             for c, t in tabs.items()})
    bad_vals = bad_vals[bad_vals.sum(axis=1) > 0]
    log('  NaN / inf counts: ' + ('none in any column' if bad_vals.empty else '\n' + bad_vals.to_string()))

    if mism.values.sum() > 0:
        raise RuntimeError(f'{os.path.basename(arm_folder)}: parameters differ between choices - STOP')
    return dict(counts=counts, mismatches=mism, constant_ok=const_ok, varied_ranges=ranges, nonfinite=bad_vals)


# ---------------------------------------------------------------- Part C: the frozen phase reference
import sys
import inspect
import warnings
if DATA_CODES_V2 not in sys.path:
    sys.path.insert(0, DATA_CODES_V2)
import motif2_phase_analysis as PHASE_FILE      # read-only


def load_baseline(folder):
    """Baseline (choice 0) table of one arm: rates in Hz, stressor flags and the physiology score."""
    d = read_scalars(folder, 0)
    for c in FR_COLS:
        d[c] = d[c] * FR_SCALE
    g, k, a = d['Extrasyn_glutamate'], d['Ko_rest'], d['ATP']
    d['n_abnormal_stressors'] = (g >= GLU_PHYSIO_MAX).astype(int) + (~k.between(*KO_NORMAL)) + (~a.between(*ATP_NORMAL))
    d['physio_score'] = pd.DataFrame({p: d[p].between(*r) for p, r in CORE_PHYSIO.items()}).sum(1)
    return d


def _sweep_1d(stem, frfile, x):
    """One Motif 2 1-D control sweep, read as in motif2_phase_quantification_analysis.ipynb."""
    m = pkl.load(open(os.path.join(DATA_CODES_V2, f'MOTIF2/nostim/1SBI_extrameasures/{stem}_extraanalysis_1.pkl'), 'rb'))
    # frfile: a file name in DATA_finalset_v1/MOTIF2/no_stim/single/, or a full path (os.path.join keeps a full path as is)
    fr = pkl.load(open(os.path.join(DATA_CODES_V2, '../DATA_finalset_v1/MOTIF2/no_stim/single', frfile), 'rb'))
    cell = lambda k, i: np.array([v[i][0] for v in m[k]])
    return dict(x=np.asarray(x, float), f_pyr=np.array(fr['fr_pre']) * 1000, f_inh=np.array(fr['fr_post']) * 1000,
                plv_angle=np.array([b for a, b in m['ple']]), i_gaba=np.array([a for a, b in m['Isyn_glu']]),
                dena_pyr=cell('Ena_drift', 0), dena_inh=cell('Ena_drift', 1), dek_pyr=cell('EK_drift', 0),
                dek_inh=cell('EK_drift', 1), h_pyr=np.array(m['ht_Na_inact_pre']), h_inh=np.array(m['ht_Na_inact_post']))


GLU_5B_FILE = os.path.join(DATA_CODES_V2, 'MOTIF2', 'nostim', '1SBI_extrameasures', 'glutamate_analysis_5b.pkl')   # corrected glutamate firing rates


def load_1d_controls():
    """The three 1-D control sweeps classified with the notebook's settings (cells res_cntrl_glu / _Ko / _atp).
    2026-11-25: Ko and ATP normal ranges come from the settings (KO_NORMAL, ATP_NORMAL_1D; were hard-coded (3.9, 4.75) and
    (10, inf)), and glutamate reads the corrected file glutamate_analysis_5b.pkl (was glutamate_analysis_1.pkl)."""
    atp_x = list(np.arange(0.01, 15, 0.5))
    atp_x += list(np.arange(atp_x[-1], 35, 1))
    atp_x.remove(14.51)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return {
            'glutamate': PHASE_FILE.classify_motif2(**_sweep_1d('glutamate', GLU_5B_FILE, np.arange(0, 0.61, 0.01)),
                                                    x_baseline=0.0, x_normal=(0, 0), tol=0.05, theta=2),
            'Ko_rest': PHASE_FILE.classify_motif2(**_sweep_1d('Ko', 'Ko_dependency_1.pkl', np.arange(2, 12, 0.25)),
                                                  x_baseline=4.0, x_normal=tuple(KO_NORMAL), tol=0.05, theta=2, eps_ratio=0.50),
            'ATP': PHASE_FILE.classify_motif2(**_sweep_1d('atp', 'atp_dependency_1.pkl', atp_x),
                                              x_baseline=20.0, x_normal=tuple(ATP_NORMAL_1D), tol=0.05, eps_ratio=0.50)}


def reference_runs_m2(min_score):
    """Candidate reference runs: baseline runs of all arms, stressors physiological, score >= min_score, both >= f_min, R > 1.05."""
    f_min = inspect.signature(PHASE_FILE.classify_phases).parameters['f_min'].default   # phase-file default (0.5 Hz)
    runs = pd.concat([load_baseline(os.path.join(HERE, f)).assign(folder=f) for f in ARMS], ignore_index=True)
    fP, fI = runs['firing_rate_pyr1'], runs['firing_rate_pyr2']
    return runs[(runs.n_abnormal_stressors == 0) & (runs.physio_score >= min_score)
                & (fP >= f_min) & (fI >= f_min) & (fI / fP.where(fP > 0) > 1.05)]


def build_phase_reference_m2(upper_pct=R_BAND_UPPER_PCT, min_score=REF_MIN_SCORE):
    """Reference from physiological-stressor baseline runs of all arms with physio_score >= min_score (see settings)."""
    f_min = inspect.signature(PHASE_FILE.classify_phases).parameters['f_min'].default
    clean = reference_runs_m2(min_score)
    R = clean['firing_rate_pyr2'] / clean['firing_rate_pyr1']
    ctrl = load_1d_controls()
    meas = {}
    for k, c in PHASE_MEASURES.items():
        v1d = np.concatenate([r.measures[k][(r.f_pyr >= f_min) & (r.f_inh >= f_min)] for r in ctrl.values()])
        meas[k] = dict(column=c, median=clean[c].median(), env_lo=clean[c].quantile(0.05), env_hi=clean[c].quantile(0.95),
                       range_1d_sweeps=float(np.nanmax(v1d) - np.nanmin(v1d)),
                       scale=REF_TOL * float(np.nanmax(v1d) - np.nanmin(v1d)))
    return dict(label=f'LHS physiological stressors + physio_score >= {min_score} (literature ranges), R band {R_BAND_LOWER}-p{upper_pct}',
                runs=f'all 7 arms, choice 0, n_abnormal_stressors == 0, physio_score >= {min_score}, both >= {f_min} Hz, R > 1.05',
                n_runs=len(clean), n_per_arm=clean.folder.value_counts().to_dict(), tol=REF_TOL,
                R_band=[R_BAND_LOWER, float(R.quantile(upper_pct / 100))],
                R_band_sensitivity=[R_BAND_LOWER, float(R.quantile(R_BAND_UPPER_PCT_SENS / 100))],
                R_percentiles={str(q): float(R.quantile(q / 100)) for q in (5, 25, 50, 75, 90, 95)},
                R_band_1d={s: list(map(float, r.params['R_band'])) for s, r in ctrl.items()},
                primary_outcome='Critical vs non-Critical', measures=meas)


def _plain(v):
    """numpy scalars -> plain Python, so the frozen block is readable Python."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v)
    return v


def freeze_reference_m2(refd, settings_path=os.path.join(HERE, 'motif2_lhs_settings.py')):
    """Write the reference into the FROZEN block of motif2_lhs_settings.py."""
    text = open(settings_path).read()
    start, end = '# >>> FROZEN PHASE REFERENCE', '# <<< FROZEN PHASE REFERENCE'
    a = text.index('\n', text.index(start)) + 1
    open(settings_path, 'w').write(text[:a] + 'PHASE_REFERENCE = ' + repr(_plain(refd)) + '\n' + text[text.index(end):])


def to_normal_reference(refd, R_band=None):
    """The phase file's NormalReference from the frozen LHS reference (no stressor range: x_normal = all)."""
    m = refd['measures']
    return PHASE_FILE.NormalReference(x_normal=(-np.inf, np.inf), R_band=tuple(R_band or refd['R_band']),
                                      envelope={k: (v['env_lo'], v['env_hi']) for k, v in m.items()},
                                      scale={k: v['scale'] for k, v in m.items()}, source=refd['label'])


# ================================================================ Part C: baseline analysis (reuses Motif 1's step functions)
# Motif 1's lhs_analysis.py is imported read-only. Its step functions read their settings (parameter list, score groups,
# class sets, labels, ...) from its own module globals, so for this process those globals are pointed at the Motif 2
# values below. No Motif 1 file is changed. Functions that hard-code Motif 1 choices get a Motif 2 wrapper here.
if MOTIF1_DIR not in sys.path:
    sys.path.insert(0, MOTIF1_DIR)
import matplotlib
import matplotlib.category
import matplotlib.text
if 'ipykernel' not in sys.modules:              # scripts: Agg. The MacOSX backend never frees closed figures without an
    matplotlib.use('Agg')                       # event loop (+3.2 GB footprint per scatter figure, ~45 GB per run)
import lhs_analysis as M1                       # Motif 1 pipeline (read-only)
import matplotlib.pyplot as plt
from scipy import stats

_PHASE_SIG = inspect.signature(PHASE_FILE.classify_phases).parameters
PHASE_RULE_DEFAULTS = {k: _PHASE_SIG[k].default for k in ('tol', 'L_crit', 'f_min', 'eps_lock', 'eps_ratio')}
F_MIN = PHASE_RULE_DEFAULTS['f_min']

PRETTY_M2 = {
    'Istim1': 'Istim', 'forward_syn_weight': 'GABA synaptic weight', 'alpha_gabar': 'alpha_gabar', 'beta_gabar': 'beta_gabar',
    'firing_rate_pyr1': 'Firing rate PYR (Hz)', 'firing_rate_pyr2': 'Firing rate INH (Hz)', 'log10_FR_ratio': 'log10(PYR / INH rate)',
    'Isyn_gaba': 'I_syn GABA (model units)', 'Ena_drift_pyr1_mean': 'E_Na drift PYR (mV)', 'Ena_drift_pyr2_mean': 'E_Na drift INH (mV)',
    'EK_drift_pyr1_mean': 'E_K drift PYR (mV)', 'EK_drift_pyr2_mean': 'E_K drift INH (mV)',
    'ht_Na_inact_pyr1': 'Na inactivation h, PYR', 'ht_Na_inact_pyr2': 'Na inactivation h, INH',
    'ple_val': 'PLV (PYR-INH)', 'max_coh_val': 'Max coherence', 'sin_ple_angle': 'sin(PLV angle)', 'cos_ple_angle': 'cos(PLV angle)'}


def use_motif2_settings():
    """Point Motif 1's module settings at the Motif 2 values (this process only)."""
    M1.PARAMS, M1.OUTPUTS, M1.PROFILE_OUTPUTS = PARAMS, OUTPUTS, PROFILE_OUTPUTS
    M1.SCORE_GROUPS, M1.CORE_PHYSIO, M1.KEY_DRIVERS = SCORE_GROUPS, CORE_PHYSIO, KEY_DRIVERS
    M1.REGIME_ORDER, M1.REGIME_V2_ORDER, M1.REGIME_COLORS = REGIME_ORDER, REGIME_V2_ORDER, REGIME_COLORS
    M1.CLASS_SETS.update({'regime': (REGIME_ORDER, REGIME_COLORS), 'regime_v2': (REGIME_V2_ORDER, REGIME_COLORS),
                          'phase': (PHASE_ORDER, M1.PHASE_COLORS), 'critical': (CRIT_ORDER, CRIT_COLORS)})
    M1.SHORT.update({c: c for c in REGIME_V2_ORDER + CRIT_ORDER})
    M1.PRETTY.update(PRETTY_M2)
    M1.PARAM_UNITS.update({'alpha_gabar': '', 'beta_gabar': ''})
    # Motif 2's own stressor categories and labels (2026-11-25). Motif 1 functions read these module globals inside
    # (trend_test, robustness_table, robustness_prob_table, shares_by_category_and_score, rho_dependence, varying_stressor_cats)
    M1.STRESSOR_CATEGORIES, M1.CAT_LABELS, M1.GLU_LOW_EXPOSURE_MAX = STRESSOR_CATEGORIES, CAT_LABELS, GLU_LOW_EXPOSURE_MAX


use_motif2_settings()
nice, Output = M1.nice, M1.Output


# ---------------------------------------------------------------- tables: derived columns, regimes, stressors, score
def tag_regimes_m2(df):
    """Rate-based regimes from R = f_INH / f_PYR with the phase file's cut-offs and the frozen R band (no ionic measures)."""
    out = df.copy()
    fP, fI = out['firing_rate_pyr1'], out['firing_rate_pyr2']
    eps_lock, eps_ratio = PHASE_RULE_DEFAULTS['eps_lock'], PHASE_RULE_DEFAULTS['eps_ratio']
    lo, hi = PHASE_REFERENCE['R_band']
    R = (fI / fP.where(fP > 0)).where((fP >= F_MIN) & (fI >= F_MIN))
    regime = np.select([(fP < F_MIN) | (fI < F_MIN), R < 1 - eps_lock, R <= 1 + eps_lock, R < lo * (1 - eps_ratio), R <= hi * (1 + eps_ratio)],
                       ['silent', 'escape', 'converged', 'eroding', 'normal ratio'], default='dominance')
    out['R_INH_PYR'] = R
    out['regime'] = pd.Categorical(regime, categories=REGIME_ORDER)
    # regime_v2: 'silent' split into a cell at 0 Hz (silent) and both cells > 0 but one below f_min (near-silent)
    v2 = np.where((regime == 'silent') & (fP > 0) & (fI > 0), 'near-silent', regime)
    out['regime_v2'] = pd.Categorical(v2, categories=REGIME_V2_ORDER)
    return out


def tag_stressors_m2(df):
    """Stressor categories (Motif 2 definitions, STRESSOR_CATEGORIES in the settings), n_abnormal_stressors, Motif 2 physiology score and score groups."""
    out = df.copy()
    g, k, a = out['Extrasyn_glutamate'], out['Ko_rest'], out['ATP']
    out['glu_cat'] = pd.Categorical(np.select([g < GLU_PHYSIO_MAX, g <= GLU_LOW_EXPOSURE_MAX], ['normal', 'low-exposure'], 'high-exposure'),
                                    categories=STRESSOR_CATEGORIES['glu_cat'][1])
    out['ko_cat'] = pd.Categorical(np.select([k < KO_NORMAL[0], k <= KO_NORMAL[1]], ['low', 'normal'], 'high'),
                                   categories=STRESSOR_CATEGORIES['ko_cat'][1])
    out['atp_cat'] = pd.Categorical(np.where(a.between(*ATP_NORMAL), 'normal', 'low'), categories=STRESSOR_CATEGORIES['atp_cat'][1])
    out['all_stressors_normal'] = (out.glu_cat == 'normal') & (out.ko_cat == 'normal') & (out.atp_cat == 'normal')
    out['n_abnormal_stressors'] = (out.glu_cat != 'normal').astype(int) + (out.ko_cat != 'normal') + (out.atp_cat != 'normal')
    out['physio_score'] = pd.DataFrame({p: out[p].between(*r) for p, r in CORE_PHYSIO.items()}).sum(1)
    lo = CORE_MIN_SCORE - 3                          # lowest group pools scores <= lo, top group = core
    out['score_group'] = pd.Categorical(np.select([out.physio_score <= lo, out.physio_score >= CORE_MIN_SCORE],
                                                  [SCORE_GROUPS[0], SCORE_GROUPS[-1]], out.physio_score.astype(str)),
                                        categories=SCORE_GROUPS)
    out['core'] = out.physio_score >= CORE_MIN_SCORE
    glu, kol, koh, atpl = out.glu_cat != 'normal', out.ko_cat == 'low', out.ko_cat == 'high', out.atp_cat == 'low'
    kon, atpn, glun = out.ko_cat == 'normal', ~atpl, ~glu
    combo = np.select([out.n_abnormal_stressors == 0, glu & kon & atpn, kol & glun & atpn, koh & glun & atpn, atpl & glun & kon,
                       koh & glu & atpn, kol & glu & atpn, koh & atpl & glun, kol & atpl & glun, glu & atpl & kon, glu & ~kon & atpl],
                      ['floor (all physiological)'] + STRESSOR_COMBOS, 'other')
    out['stressor_combo'] = combo
    return out


def load_arm_m2(arm_folder):
    """Baseline table of one arm, rates in Hz (CSV from Part B)."""
    df = read_scalars(arm_folder, 0)
    for c in FR_COLS:
        df[c] = df[c] * FR_SCALE
    df.attrs['arm'] = ARMS[os.path.basename(os.path.abspath(arm_folder))]
    return df


def prepare_m2(df):
    """Motif 1 transformations (add_derived) + Motif 2 regimes and stressor / score tags."""
    return tag_stressors_m2(tag_regimes_m2(M1.add_derived(df)))


# ---------------------------------------------------------------- phases with the frozen reference
def frozen_reference_m2():
    if PHASE_REFERENCE is None:
        raise RuntimeError('PHASE_REFERENCE is not frozen yet - run freeze_reference_m2(build_phase_reference_m2()).')
    return PHASE_REFERENCE


def classify_lhs_phases_m2(df, refd, R_band=None):
    """Phase-file rules (classify_motif2) on every run against the frozen reference; x = run index keeps the row order.
    Near-silent runs not already Critical become Critical (Motif 1 rule; none expected with f_min = 0.5 Hz)."""
    kw = {PHASE_KWARGS[k]: df[c].values for k, c in PHASE_MEASURES.items()}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = PHASE_FILE.classify_motif2(np.arange(len(df)), df['firing_rate_pyr1'].values, df['firing_rate_pyr2'].values, 0,
                                         reference=to_normal_reference(refd, R_band), **kw)
    phase = pd.Series([PHASE_CODES[p] for p in res.phase], index=df.index)
    reason = pd.Series(res.reason, index=df.index)
    ns = df['near_silent'] & (phase != 'Critical')
    phase[ns], reason[ns] = 'Critical', 'near-silent'
    return pd.Categorical(phase, categories=PHASE_ORDER), reason, int(ns.sum())


def add_phases(df, refd):
    df['phase'], df['phase_reason'], n_override = classify_lhs_phases_m2(df, refd)
    df['critical'] = pd.Categorical(np.where(df.phase == 'Critical', 'Critical', 'non-Critical'), categories=CRIT_ORDER)
    df['phase_Normal'] = df.phase == 'Normal'
    df['phase_not_Critical'] = df.phase != 'Critical'
    return n_override


# ---------------------------------------------------------------- Motif 2 wrappers / extra outputs
def relabel(t):
    """pyr1 / pyr2 -> PYR / INH in column names and text cells (Motif 1 tables use the raw column ids)."""
    f = lambda s: s.replace('pyr1', 'PYR').replace('pyr2', 'INH') if isinstance(s, str) else s
    t = t.rename(columns=f, index=f)
    for c in t.columns[t.dtypes == object]:
        t[c] = t[c].map(f)
    return t


def pairwise_maps_m2(df, outcome, oname, out, name):
    """Motif 1 pairwise_maps with the right panel on the Motif 2 core (physio_score >= CORE_MIN_SCORE) instead of score >= 2."""
    pairs = [(x, y, xc, yc) for x, y, xc, yc in [('Ko_rest', 'ATP', 'ko_cat', 'atp_cat'), ('Ko_rest', 'Extrasyn_glutamate', 'ko_cat', 'glu_cat'),
                                                  ('Extrasyn_glutamate', 'ATP', 'glu_cat', 'atp_cat')] if df[x].nunique() > 1 and df[y].nunique() > 1]
    if not pairs:
        return
    grid = lambda sub, xg, yg: (sub.groupby([yg, xg], observed=False)[outcome].mean().unstack(),
                                sub.groupby([yg, xg], observed=False)[outcome].size().unstack())
    fig, axes = plt.subplots(len(pairs), 2, figsize=(16, 7 * len(pairs)), squeeze=False)
    fig.subplots_adjust(hspace=0.45, wspace=0.35)
    core = df[df.core]
    for row, (xc, yc, xcat, ycat) in enumerate(pairs):
        gx, gy = pd.qcut(df[xc], 6), pd.qcut(df[yc], 6)
        lab = lambda g: [f'{max(iv.left, 0):.2g}–{iv.right:.2g}' for iv in g.cat.categories]
        P1, N1 = grid(df.assign(_x=gx, _y=gy), '_x', '_y')
        P2, N2 = grid(core, xcat, ycat)
        vals = np.r_[P1.values[N1.values >= M1.MIN_CELL_N], P2.values[N2.values >= M1.MIN_CELL_N]].astype(float)
        vmax = max(np.nanmax(vals), 0.05) if len(vals) else 1
        M1.draw_prob_grid(axes[row, 0], P1, N1, vmax, lab(gx), lab(gy), nice(xc), nice(yc), f'Global (all {len(df)} runs), 6×6 bins')
        im = M1.draw_prob_grid(axes[row, 1], P2, N2, vmax, [CAT_LABELS[xcat][c] for c in P2.columns], [CAT_LABELS[ycat][c] for c in P2.index],
                               nice(xc), nice(yc), f'Core, score ≥ {CORE_MIN_SCORE} (n = {len(core)}), categories')
        fig.colorbar(im, ax=axes[row, :], label=oname, shrink=0.8)
    fig.suptitle(f'{oname} over pairs of stressors (grey: n < {M1.MIN_CELL_N}); each cell averages over all other parameters', y=0.93)
    out.fig(fig, name)


def phase_tables(df, out):
    """Phase shares and Critical reasons: pooled, per seed, by n_abnormal_stressors, by score group, core vs global."""
    res = {}
    shares = pd.crosstab(df[SEED_COL], df.phase, normalize='index').reindex(columns=PHASE_ORDER)
    shares.loc['pooled'] = df.phase.value_counts(normalize=True).reindex(PHASE_ORDER)
    shares.loc['seed mean'], shares.loc['seed sd'] = shares.iloc[:5].mean(), shares.iloc[:5].std()
    res['phase_shares'] = shares
    out.table(shares, 'step5_phase_shares_per_seed')
    reasons = pd.crosstab(df[SEED_COL], df.phase_reason, normalize='index')
    reasons.loc['pooled'] = df.phase_reason.value_counts(normalize=True)
    res['reasons'] = reasons
    out.table(reasons, 'step5_phase_reason_shares_per_seed')
    rows = []
    for col, label in (('n_abnormal_stressors', 'n_abnormal_stressors'), ('score_group', 'score group')):
        for region, m in (('global', df.index == df.index), ('core', df.core)):
            for v, g in df[m].groupby(col, observed=True):
                r = dict(by=label, value=str(v), region=region, n=len(g))
                r.update({p: (g.phase == p).mean() for p in PHASE_ORDER})
                r.update({f'C: {c}': (g.phase_reason == c).mean() for c in CRITICAL_REASONS + ['near-silent']})
                r['Critical seed sd'] = g.groupby(SEED_COL).apply(lambda s: (s.phase == 'Critical').mean()).std()
                rows.append(r)
    res['by_group'] = pd.DataFrame(rows)
    out.table(res['by_group'], 'step5_phase_by_n_abnormal_and_score', index=False)
    rows = []
    for region, m in [('global', df.index == df.index), (f'core (score >= {CORE_MIN_SCORE})', df.core)] + \
                     [(f'score {g}', df.score_group == g) for g in SCORE_GROUPS]:
        g = df[m]
        r = dict(region=region, n=len(g))
        r.update({p: (g.phase == p).mean() for p in PHASE_ORDER})
        r.update({f'reason: {c}': (g.phase_reason == c).mean() for c in sorted(df.phase_reason.unique())})
        rows.append(r)
    res['core_vs_global'] = pd.DataFrame(rows)
    out.table(res['core_vs_global'], 'step5_core_vs_global', index=False)
    # figure: phase shares per seed (pooled bar with seed sd) for global and core
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, (region, m) in zip(axes, (('Global', df.index == df.index), (f'Core (score ≥ {CORE_MIN_SCORE})', df.core))):
        g = df[m]
        per_seed = pd.crosstab(g[SEED_COL], g.phase, normalize='index').reindex(columns=PHASE_ORDER, fill_value=0)
        pooled = g.phase.value_counts(normalize=True).reindex(PHASE_ORDER)
        ax.bar(PHASE_ORDER, pooled.values, yerr=per_seed.std().values, capsize=6, color=[M1.PHASE_COLORS[p] for p in PHASE_ORDER])
        for i, v in enumerate(pooled.values):
            ax.text(i, v + 0.03, f'{v:.0%}', ha='center')
        ax.set_title(f'{region}, n = {len(g)}')
    axes[0].set_ylabel('Share of runs (error bar: seed SD)')
    axes[0].set_ylim(0, 1.05)
    fig.suptitle(f"{df.attrs.get('arm', '')}: baseline phase shares")
    fig.tight_layout()
    out.fig(fig, 'step5_phase_shares')
    return res


def reason_bars(t, ax, title):
    """Stacked bars of phase / Critical reason shares per category (rows of t)."""
    cols = ['Normal', 'Subcritical'] + [f'C: {c}' for c in CRITICAL_REASONS if f'C: {c}' in t]
    # Normal, Subcritical, then Critical reasons: silent, PYR suppressed, INH silent, no inhibition, inh. escape, ionic failure
    colors = [M1.PHASE_COLORS['Normal'], M1.PHASE_COLORS['Subcritical'], '#999999', '#D55E00', '#CC79A7', '#000000', '#56B4E9', '#0072B2']
    bottom = np.zeros(len(t))
    for c, col in zip(cols, colors):
        ax.bar(range(len(t)), t[c].values, bottom=bottom, color=col, label=c.replace('C: ', 'Critical: '))
        bottom += t[c].values
    ax.set_xticks(range(len(t)))
    ax.set_xticklabels([f'{i}\n(n={n})' for i, n in zip(t.index, t.n)], rotation=60, ha='right', fontsize=10)
    ax.set_title(title)


def floor_and_combos(df, refd, out):
    """Intrinsic floor = Critical with all stressors physiological, pooled over the baseline runs of all 7 arms (an arm alone
    has too few such runs); stressor effects = excess over the floor, per stressor combination, global and core, with the
    split into Normal / Subcritical / Critical reasons."""
    pool = []
    for f in ARMS:
        d = prepare_m2(load_arm_m2(os.path.join(HERE, f)))
        d = d[d.n_abnormal_stressors == 0].copy()
        add_phases(d, refd)
        pool.append(d.assign(folder=f))
    pool = pd.concat(pool, ignore_index=True)
    rows = []
    for region, m_df, m_pool in (('global', df.index == df.index, pool.index == pool.index), ('core', df.core, pool.core)):
        fl = pool[m_pool]
        floor = (fl.phase == 'Critical').mean()
        seed_floor = fl.groupby(SEED_COL).apply(lambda s: (s.phase == 'Critical').mean())
        groups = [('floor (all physiological, 7 arms pooled)', fl)] + \
                 [(f'n_abnormal = {k}', df[m_df & (df.n_abnormal_stressors == k)]) for k in (1, 2, 3)] + \
                 [(c, df[m_df & (df.stressor_combo == c)]) for c in STRESSOR_COMBOS]
        for name, g in groups:
            if not len(g):
                continue
            r = dict(region=region, category=name, n=len(g), Normal=(g.phase == 'Normal').mean(), Subcritical=(g.phase == 'Subcritical').mean(),
                     Critical=(g.phase == 'Critical').mean())
            r['excess_Critical_pts'] = 100 * (r['Critical'] - floor)
            r['floor_seed_range'] = f'{seed_floor.min():.3f}-{seed_floor.max():.3f}' if name.startswith('floor') else ''
            r.update({f'C: {c}': (g.phase_reason == c).mean() for c in CRITICAL_REASONS})
            r.update({f'B: {c}': (g.phase_reason == c).mean() for c in ['inh. dominance', 'inh. eroding', 'converged', 'ionic load']})
            r['low_n'] = len(g) < M1.MIN_CELL_N
            rows.append(r)
    t = pd.DataFrame(rows)
    out.table(t, 'step5_floor_and_stressor_excess', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.5), sharey=True)
    for ax, region in zip(axes, ('global', 'core')):
        s = t[(t.region == region) & ~t.category.str.startswith('n_abnormal') & ~t.low_n].set_index('category')
        reason_bars(s, ax, f'{region}: phase and Critical reason by stressor combination')
    axes[0].set_ylabel('Share of runs')
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=11)
    fig.suptitle(f"{df.attrs.get('arm', '')}: floor (all stressors physiological, pooled over 7 arms) vs stressor combinations "
                 f"(combinations with n < {M1.MIN_CELL_N} left out; see table)")
    fig.tight_layout()
    out.fig(fig, 'step5_floor_and_stressor_excess')
    return t, len(pool)


def r_band_sensitivity(df, refd, out):
    """Phase shares with the frozen R band vs the sensitivity band (upper edge = LHS 90th percentile)."""
    rows = []
    for name, band in (('frozen', refd['R_band']), ('sensitivity', refd['R_band_sensitivity'])):
        ph, rs, _ = classify_lhs_phases_m2(df, refd, R_band=band)
        ph = pd.Series(ph, index=df.index)
        for region, m in (('global', df.index == df.index), ('core', df.core)):
            r = dict(band=name, R_band=f'{band[0]:.2f}-{band[1]:.2f}', region=region, n=int(m.sum()))
            r.update({p: (ph[m] == p).mean() for p in PHASE_ORDER})
            for k in range(4):
                mk = m & (df.n_abnormal_stressors == k)
                r[f'Normal at n_abnormal={k}'] = (ph[mk] == 'Normal').mean() if mk.sum() else np.nan
            rows.append(r)
    t = pd.DataFrame(rows)
    out.table(t, 'step5_R_band_sensitivity', index=False)
    return t


# ---------------------------------------------------------------- run everything on one arm
REDUCED_TREE_LABEL_M1 = 'stressors + rho_max, Istim1, fws'      # hard-coded in Motif 1's tree_analysis
REDUCED_TREE_LABEL = 'stressors + ' + ', '.join(KEY_DRIVERS)


class OutputM2(M1.Output):
    """Motif 1 Output, with two Motif 2 changes.
    - PDFs are written at PDF_DPI. matplotlib 3.5.1 keeps a full-figure canvas per rasterized panel until the PDF is finalised
      (26 panels x 127 MB at 300 dpi = 3.3 GB per scatter figure). Only rasterized scatter points change.
    - Text that Motif 1 hard-codes is corrected in tables, text files and figures (self.fixes: old text -> new text)."""

    def __init__(self, out_dir, prefix, show=True):
        super().__init__(out_dir, prefix, show=show)
        self.fixes = {REDUCED_TREE_LABEL_M1: REDUCED_TREE_LABEL}

    def _fix(self, s):
        for a, b in self.fixes.items():
            s = s.replace(a, b)
        return s

    def table(self, t, name, **kw):
        if 'features' in t:
            t = t.assign(features=t['features'].map(self._fix))
        super().table(t, name, **kw)

    def text(self, s, name):
        super().text(self._fix(s), name)

    def fig(self, fig, name):
        for ax in fig.axes:                     # categorical tick labels only exist after a draw, so fix them explicitly
            if isinstance(ax.yaxis.get_major_formatter(), matplotlib.category.StrCategoryFormatter):
                fig.canvas.draw()
                labels = [x.get_text() for x in ax.get_yticklabels()]
                if any(self._fix(x) != x for x in labels):
                    ax.set_yticks(ax.get_yticks())
                    ax.set_yticklabels([self._fix(x) for x in labels])
        for x in fig.findobj(matplotlib.text.Text):
            if self._fix(x.get_text()) != x.get_text():
                x.set_text(self._fix(x.get_text()))
        path = os.path.join(self.fig_dir, f'{self.prefix}{name}')
        fig.savefig(path + '.png', facecolor='white', transparent=False)
        fig.savefig(path + '.pdf', facecolor='white', transparent=False, dpi=PDF_DPI)
        plt.show() if self.show else plt.close(fig)


def run_baseline_arm_m2(arm_folder, out_dir=None, prefix=RESULTS_PREFIX, show=False):
    """Part C on one arm: Motif 1's Steps 1-5 adapted to Motif 2, plus the Critical vs non-Critical primary outcome, floor /
    stressor-excess tables, core vs global and R-band sensitivity. Outputs to <arm>/motif2_baseline_results/m2_base_*."""
    M1.setup_style()
    M1._RNG = np.random.default_rng(0)          # same bootstrap draws on every run (reproducible re-runs)
    arm_folder = os.path.abspath(arm_folder)
    arm = ARMS[os.path.basename(arm_folder)]
    out = OutputM2(out_dir or os.path.join(arm_folder, RESULTS_SUBDIR), prefix, show=show)
    refd = frozen_reference_m2()
    df = prepare_m2(load_arm_m2(arm_folder))
    df.attrs['arm'] = arm
    const = {s: float(df[s].iloc[0]) for s in STRESSORS if df[s].nunique() == 1}
    res = {'arm': arm, 'n_runs': len(df), 'constant_stressors': const}
    out.text(GLUTAMATE_NOTE, 'glutamate_note')
    # Step 1: QC (silent tables relabelled PYR / INH)
    res['qc'] = M1.step1_qc(df, OUTPUTS, out, params=PARAMS)
    for k in ('silent_per_seed', 'silent_KS'):
        out.table(relabel(res['qc'][k]), f'step1_{k}', index=(k == 'silent_per_seed'))
    near = pd.DataFrame({'PYR = 0': df.firing_rate_pyr1 == 0, 'PYR 0-0.1 Hz (1 spike)': (df.firing_rate_pyr1 > 0) & (df.firing_rate_pyr1 <= 0.1),
                         f'PYR < {F_MIN} Hz': df.firing_rate_pyr1 < F_MIN, 'PYR < 1 Hz': df.firing_rate_pyr1 < 1,
                         'INH = 0': df.firing_rate_pyr2 == 0, 'INH 0-0.1 Hz (1 spike)': (df.firing_rate_pyr2 > 0) & (df.firing_rate_pyr2 <= 0.1),
                         f'INH < {F_MIN} Hz': df.firing_rate_pyr2 < F_MIN, 'INH < 1 Hz': df.firing_rate_pyr2 < 1, SEED_COL: df[SEED_COL]}).groupby(SEED_COL).mean()
    near.loc['pooled'] = near.mean()
    out.table(near, 'step1_silence_shares_PYR_INH')
    # Steps 2-3: look, PRCC
    M1.step2_look(df, OUTPUTS, out, params=PARAMS)
    res['prcc'], res['prcc_summary'], _ = M1.step3_prcc(df, OUTPUTS, out, params=PARAMS)
    summ = res['prcc_summary'].copy()
    summ.insert(1, 'output_label', summ.output.map(nice))
    out.table(summ, 'step3_prcc_pooled_summary', index=False)
    M1.prcc_heatmap(res['prcc_summary'], OUTPUTS, out, 'step3_prcc_heatmap', f'{arm}: pooled PRCC', params=PARAMS)
    # Step 4: stressor profiles, rate-based regimes
    for s in [s for s in STRESSORS if df[s].nunique() > 1]:
        g = pd.qcut(df[s], 10, duplicates='drop')
        names = [f'{max(iv.left, 0):.3g}–{iv.right:.3g}' for iv in g.cat.categories]
        M1.plot_profiles(df, g.cat.rename_categories(names), names, PROFILE_OUTPUTS, nice(s), f'{arm}: outputs per {s} bin', out, f'step4_profiles_{s}')
    res['mcf_regime'] = M1.mcf_ks(df, 'regime', params=PARAMS)
    out.table(res['mcf_regime'], 'step4_mcf_regime', index=False)
    M1.plot_mcf(res['mcf_regime'], 'regime', out, 'step4_mcf_regime_heatmap', f'{arm}: Monte Carlo filtering, rate-based regimes')
    res['trees_regime'] = M1.tree_analysis(df, 'regime', out, 'step4_regime', 'Rate-based regime', params=PARAMS)
    M1.shares_by_category_and_score(df, 'regime', out, 'step4_regime', 'Rate-based regime')
    res['robust_regime'] = M1.robustness_table(df, 'regime', out, 'step4_regime', 'Rate-based regime')
    # Step 5: near-silent, phases with the frozen reference
    out.table(pd.crosstab(df[SEED_COL], df['near_silent']), 'step5_near_silent_per_seed')
    res['n_near_silent_override'] = add_phases(df, refd)
    out.table(df[[SEED_COL, 'run_id', 'regime', 'regime_v2', 'near_silent', 'physio_score', 'score_group', 'core', 'n_abnormal_stressors',
                  'stressor_combo', 'R_INH_PYR', 'phase', 'phase_reason', 'critical']], 'step5_phase_labels', index=False)
    res.update(phase_tables(df, out))
    # primary outcome: Critical vs non-Critical
    res['mcf_critical'] = M1.mcf_ks(df, 'critical', params=PARAMS)
    out.table(res['mcf_critical'], 'step5_mcf_critical', index=False)
    M1.plot_mcf(res['mcf_critical'], 'critical', out, 'step5_mcf_critical_heatmap', f'{arm}: Monte Carlo filtering, Critical vs non-Critical')
    res['trees_critical'] = M1.tree_analysis(df, 'critical', out, 'step5_critical', 'Critical vs non-Critical', params=PARAMS)
    M1.shares_by_category_and_score(df, 'critical', out, 'step5_critical', 'Critical vs non-Critical')
    # secondary: three phases
    res['mcf_phase'] = M1.mcf_ks(df, 'phase', params=PARAMS)
    out.table(res['mcf_phase'], 'step5_mcf_phase', index=False)
    M1.plot_mcf(res['mcf_phase'], 'phase', out, 'step5_mcf_phase_heatmap', f'{arm}: Monte Carlo filtering, phases')
    res['trees_phase'] = M1.tree_analysis(df, 'phase', out, 'step5_phase', 'Phase', params=PARAMS)
    M1.shares_by_category_and_score(df, 'phase', out, 'step5_phase', 'Phase')
    pairwise_maps_m2(df, 'phase_Normal', 'P(Normal)', out, 'step5_phase_pairwise_maps_Normal')
    pairwise_maps_m2(df, 'phase_not_Critical', 'P(not Critical)', out, 'step5_phase_pairwise_maps_not_Critical')
    res['trend_phase'] = M1.trend_test(df, 'phase_not_Critical', out, 'step5_phase')
    res['robust_phase'] = M1.robustness_table(df, 'phase', out, 'step5_phase', 'Phase')
    res['robust_p_not_critical'] = M1.robustness_prob_table(df, 'phase_not_Critical', 'P(not Critical)', out, 'step5_phase_robustness_P_not_Critical')
    res['robust_p_normal'] = M1.robustness_prob_table(df, 'phase_Normal', 'P(Normal)', out, 'step5_phase_robustness_P_Normal')
    # floor / stressor excess, R-band sensitivity
    res['floor_excess'], res['n_floor_pool'] = floor_and_combos(df, refd, out)
    res['r_band_sensitivity'] = r_band_sensitivity(df, refd, out)
    res['df'] = df
    return res


# ================================================================ Part D: stimulation (structure follows Motif 1's run_stim_arm)
if DATA_CODES_V2 not in sys.path:
    sys.path.insert(0, DATA_CODES_V2)
import motif2_restoration as RESTORE_FILE       # read-only
_LETTER = {v: k for k, v in PHASE_CODES.items()}


# ---------------------------------------------------------------- D.1 labels
def load_choice_m2(arm_folder, choice):
    """One arm x choice table with rates in Hz, Motif 2 tags and phases against the frozen reference."""
    df = read_scalars(arm_folder, choice)
    for c in FR_COLS:
        df[c] = df[c] * FR_SCALE
    df = prepare_m2(df).sort_values([SEED_COL, 'run_id']).reset_index(drop=True)
    add_phases(df, frozen_reference_m2())
    return df


def check_stim_columns(arm_folder, stims):
    """The applied stimulation pair is drawn and non-zero, the other pair is 0, and same-modality conditions share draws."""
    rows = []
    for cond, s in stims.items():
        c = STIM_CONDITIONS_M2[cond]
        other = [p for p in STIM_COLS if p not in (c['amp'], c['freq'])]
        twin = 'ACS_INH' if cond == 'ACS_both' else 'DBS_INH' if cond == 'DBS_both' else None
        rows.append({'cond': cond, 'amp_min': s[c['amp']].min(), 'amp_max': s[c['amp']].max(), 'freq_min': s[c['freq']].min(),
                     'freq_max': s[c['freq']].max(), 'unapplied_pair_all_zero': bool((s[other] == 0).all(None)),
                     'same_draws_as_INH_only': bool((s[[c['amp'], c['freq']]].values == stims[twin][[c['amp'], c['freq']]].values).all()) if twin else np.nan})
    return pd.DataFrame(rows)


def check_restoration_rules(df, refd):
    """Runs where motif2_restoration.phase_of_point disagrees with the labels (same rules, so 0 is expected)."""
    ref, bad = to_normal_reference(refd), 0
    for row in df[['firing_rate_pyr1', 'firing_rate_pyr2', 'phase'] + list(PHASE_MEASURES.values())].itertuples(index=False):
        d = row._asdict()
        ph, _ = RESTORE_FILE.phase_of_point(d['firing_rate_pyr1'], d['firing_rate_pyr2'], {k: d[c] for k, c in PHASE_MEASURES.items()}, ref,
                                            **{k: PHASE_RULE_DEFAULTS[k] for k in ('f_min', 'eps_lock', 'eps_ratio', 'L_crit')})
        bad += ph != _LETTER[d['phase']]
    return bad


def assemble_stim_m2(arm_folder):
    """Baseline and the 4 stimulated tables in the same row order, labelled, with the checks of D.1. Stops if parameters differ."""
    arm_folder = os.path.abspath(arm_folder)
    base = load_choice_m2(arm_folder, 0)
    stims = {cond: load_choice_m2(arm_folder, c['choice']) for cond, c in STIM_CONDITIONS_M2.items()}
    checks = {}
    for cond, s in stims.items():
        checks[cond] = M1.check_param_match(base, s, rtol=STIM_PARAM_RTOL)
        if checks[cond].exact_diff.sum() or checks[cond].attrs['n_joined'] != len(base) or not (s[[SEED_COL, 'run_id']].values == base[[SEED_COL, 'run_id']].values).all():
            raise ValueError(f'{cond}: parameters or (seed, run_id) differ from the baseline\n{checks[cond]}')
    # baseline labels must equal the frozen Part C labels when they exist
    path = os.path.join(arm_folder, RESULTS_SUBDIR, f'{RESULTS_PREFIX}step5_phase_labels.csv')
    n_label_diff = np.nan
    if os.path.exists(path):
        lab = pd.read_csv(path).sort_values([SEED_COL, 'run_id']).reset_index(drop=True)
        n_label_diff = int((lab.phase.values != base.phase.astype(str).values).sum() + (lab.phase_reason.values != base.phase_reason.values).sum())
    return base, stims, checks, n_label_diff


def stim_outcomes_m2(base, stim, cond):
    """One row per run: baseline tags and phases, stimulated phase, and every outcome of the D.2 definitions."""
    c = STIM_CONDITIONS_M2[cond]
    keep = [SEED_COL, 'run_id', 'glu_cat', 'ko_cat', 'atp_cat', 'n_abnormal_stressors', 'stressor_combo', 'physio_score', 'score_group', 'core'] + PARAMS
    t = base[keep].copy()
    t['cond'] = cond
    t['amp'], t['freq'] = stim[c['amp']].values, stim[c['freq']].values
    t['base_phase'], t['base_reason'] = base['phase'].astype(str).values, base['phase_reason'].values
    t['stim_phase'], t['stim_reason'] = stim['phase'].astype(str).values, stim['phase_reason'].values
    t['base_critical'] = t.base_phase == 'Critical'
    t['restored'] = t.base_critical & (t.stim_phase != 'Critical')      # primary (Motif 1): baseline Critical -> not Critical
    t['harmed'] = ~t.base_critical & (t.stim_phase == 'Critical')       # primary (Motif 1): baseline non-Critical -> Critical
    t['reached_normal'] = t.stim_phase == 'Normal'                      # the "restored" of motif2_restoration.summarize
    t['fully_restored'] = t.base_critical & t.reached_normal            # Critical -> Normal
    t['degraded'] = (t.base_phase == 'Normal') & (t.stim_phase == 'Subcritical')
    rb, rs = t.base_phase.map(_LETTER).map(RESTORE_FILE.RANK), t.stim_phase.map(_LETTER).map(RESTORE_FILE.RANK)
    t['change'] = np.select([rs > rb, rs < rb], ['improved', 'worsened'], 'unchanged')
    return t


# Motif 1 stimulation functions (dose_response, rho_dependence, stim_grids, plot_*) read these module globals and column names
M1.COND_COLORS.update(COND_COLORS_M2)
M1.RESCUED_LABEL = 'restored'
M1.CLASS_SETS.update({'restore': (['restored', 'not restored'], {'restored': '#009E73', 'not restored': '#D55E00'})})
M1.SHORT.update({'restored': 'restored', 'not restored': 'not restored'})
BASE_REASONS = [r for r in CRITICAL_REASONS if r != 'no inhibition']       # the LHS has no g_GABA = 0 runs


def add_motif1_aliases(t, base, stim):
    """Column names Motif 1's dose / map functions expect, and rates for the follow-the-stimulus check."""
    t['rescued'] = t['restored']
    t['base_fr1'], t['base_fr2'] = base['firing_rate_pyr1'].values, base['firing_rate_pyr2'].values
    t['stim_fr1'], t['stim_fr2'] = stim['firing_rate_pyr1'].values, stim['firing_rate_pyr2'].values
    return t


def rates_m2(t, eligible, outcome, by=None):
    """Motif 1 rate_table with low_n marked."""
    r = M1.rate_table(t, eligible, outcome, by=by)
    r['low_n'] = r.n < LOW_N
    return r


# ---------------------------------------------------------------- D.2 counts under both definitions
def definition_counts(o):
    """Per condition: the primary (Motif 1) and secondary definitions, and motif2_restoration.summarize's shares applied per run."""
    rows = {}
    for cond, t in o.items():
        bc, nc = t[t.base_critical], t[~t.base_critical]
        rows[cond] = {'baseline Critical': len(bc), 'restored (Critical -> not Critical)': int(t.restored.sum()), 'P(restored)': t.restored.sum() / max(len(bc), 1),
                      'P(restored), seed SD': bc.groupby(SEED_COL).restored.mean().std(), 'restored to Subcritical': int((bc.stim_phase == 'Subcritical').sum()),
                      'fully restored (Critical -> Normal)': int(bc.fully_restored.sum()), 'P(fully restored)': bc.fully_restored.mean(),
                      'baseline non-Critical': len(nc), 'harmed (non-Critical -> Critical)': int(t.harmed.sum()), 'P(harmed)': t.harmed.sum() / max(len(nc), 1),
                      'improved': int((t.change == 'improved').sum()), 'unchanged': int((t.change == 'unchanged').sum()), 'worsened': int((t.change == 'worsened').sum()),
                      'degraded (Normal -> Subcritical)': int(t.degraded.sum()), 'Subcritical -> Normal': int(((t.base_phase == 'Subcritical') & t.reached_normal).sum()),
                      'frac_A (Normal under stimulation, all runs)': t.reached_normal.mean(), 'frac_improved': (t.change == 'improved').mean(), 'frac_worsened': (t.change == 'worsened').mean()}
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- D.3 outcomes
def rates_per_condition(o):
    """Primary and secondary outcome rates per condition: pooled and seed spread."""
    rows = []
    for cond, t in o.items():
        t = t.assign(improved=t.change == 'improved', unchanged=t.change == 'unchanged', worsened=t.change == 'worsened',
                     base_normal=t.base_phase == 'Normal', not_following=t.restored & ~M1.pyr2_follows_not_pyr1(t))
        for out_name, elig, col in [('restored | baseline Critical (primary)', 'base_critical', 'restored'),
                                    ('harmed | baseline non-Critical (primary)', ~t.base_critical, 'harmed'),
                                    ('fully restored (-> Normal) | baseline Critical', 'base_critical', 'fully_restored'),
                                    ('restored, excluding INH-follows-stimulus-not-PYR | baseline Critical', 'base_critical', 'not_following'),
                                    ('degraded (Normal -> Subcritical) | baseline Normal', 'base_normal', 'degraded'),
                                    ('improved | all runs', t.index == t.index, 'improved'), ('unchanged | all runs', t.index == t.index, 'unchanged'),
                                    ('worsened | all runs', t.index == t.index, 'worsened'), ('Normal under stimulation | all runs', t.index == t.index, 'reached_normal')]:
            rows.append(rates_m2(t, elig, col).assign(cond=cond, outcome=out_name))
    return pd.concat(rows, ignore_index=True).drop(columns='group')[['cond', 'outcome', 'n', 'n_outcome', 'rate', 'seed_mean', 'seed_sd', 'seed_min', 'seed_max', 'low_n']]


def per_seed_rates(o):
    return pd.concat([pd.concat([t[t.base_critical].groupby(SEED_COL).restored.mean().rename('P(restored | baseline Critical)'),
                                 t[~t.base_critical].groupby(SEED_COL).harmed.mean().rename('P(harmed | baseline non-Critical)'),
                                 t[t.base_critical].groupby(SEED_COL).fully_restored.mean().rename('P(fully restored | baseline Critical)')], axis=1).assign(cond=c)
                      for c, t in o.items()]).reset_index()


def plot_rates_per_condition(rates, out, name, title):
    """Restored, harmed and fully restored per condition, seed SD as error bars."""
    panels = [('restored | baseline Critical (primary)', 'P(restored | baseline Critical)'),
              ('harmed | baseline non-Critical (primary)', 'P(harmed | baseline non-Critical)'),
              ('fully restored (-> Normal) | baseline Critical', 'P(Normal | baseline Critical)')]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (key, lab) in zip(axes, panels):
        r = rates[rates.outcome == key].set_index('cond').reindex(list(STIM_CONDITIONS_M2))
        ax.bar(r.index, r.rate, yerr=r.seed_sd, capsize=4, color=[COND_COLORS_M2[c] for c in r.index])
        for i, (v, n) in enumerate(zip(r.rate, r.n)):
            ax.text(i, 0, f'n={int(n)}', ha='center', va='bottom', fontsize=10, rotation=90, color='w')
        ax.set_ylabel(lab)
        ax.tick_params(axis='x', rotation=30)
    fig.suptitle(f'{title} (error bars: SD over seeds)')
    fig.tight_layout()
    out.fig(fig, name)


def reason_outcomes(o):
    """What each baseline Critical reason turns into under stimulation, and each reason's share of all restored runs."""
    rows = []
    for cond, t in o.items():
        d = t[t.base_critical]
        n_rest = max(int(d.restored.sum()), 1)
        for reason, x in d.groupby('base_reason'):
            for (ph, why), n in x.groupby(['stim_phase', 'stim_reason']).size().items():
                rows.append({'cond': cond, 'base_reason': reason, 'n_base_reason': len(x), 'stim_phase': ph, 'stim_reason': why, 'n': int(n), 'share_of_reason': n / len(x),
                             'share_of_all_restored_runs': (n / n_rest) if ph != 'Critical' else np.nan})
    return pd.DataFrame(rows)


def restored_contribution(o):
    """Per baseline reason: rate and share of all restored runs (rate and count can rank reasons differently)."""
    rows = []
    for cond, t in o.items():
        d = t[t.base_critical]
        for reason in BASE_REASONS:
            x = d[d.base_reason == reason]
            rows.append({'cond': cond, 'base_reason': reason, 'n_base': len(x), 'share_of_baseline_Critical': len(x) / max(len(d), 1), 'n_restored': int(x.restored.sum()),
                         'P(restored)': x.restored.mean() if len(x) else np.nan, 'share_of_all_restored': x.restored.sum() / max(d.restored.sum(), 1),
                         'P(fully restored)': x.fully_restored.mean() if len(x) else np.nan, 'low_n': len(x) < LOW_N})
    return pd.DataFrame(rows)


def plot_reason_outcomes(o, out, name, title):
    """One panel per condition: stacked shares of what each baseline Critical reason turns into."""
    cats = ['Normal', 'Subcritical'] + BASE_REASONS
    colors = {'Normal': M1.PHASE_COLORS['Normal'], 'Subcritical': M1.PHASE_COLORS['Subcritical'], 'silent': '#999999', 'PYR suppressed': '#D55E00',
              'INH silent': '#CC79A7', 'inh. escape': '#56B4E9', 'ionic failure': '#0072B2'}
    fig, axes = plt.subplots(1, len(o), figsize=(6 * len(o), 5.5), sharey=True)
    for ax, (cond, t) in zip(axes, o.items()):
        d = t[t.base_critical]
        final = np.where(d.stim_phase == 'Critical', d.stim_reason, d.stim_phase)
        tab = pd.crosstab(d.base_reason, final, normalize='index').reindex(index=BASE_REASONS, columns=cats, fill_value=0)
        n = d.base_reason.value_counts().reindex(BASE_REASONS).fillna(0).astype(int)
        left = np.zeros(len(tab))
        for c in cats:
            ax.barh(range(len(tab)), tab[c], left=left, color=colors[c], label=c)
            left += tab[c].values
        ax.set_yticks(range(len(tab)))
        ax.set_yticklabels([f'{r} (n={n[r]})' for r in BASE_REASONS])
        ax.invert_yaxis()
        ax.set_xlabel('Share of runs under stimulation')
        ax.set_title(cond)
    axes[0].set_ylabel('Baseline Critical reason')
    axes[-1].legend(bbox_to_anchor=(1.01, 1), loc='upper left', title='Under stimulation')
    fig.suptitle(title)
    fig.tight_layout()
    out.fig(fig, name)


def net_effect(o):
    """Net = restored - harmed, as a count and as a share of the runs in the group: pooled and per seed."""
    rows = []
    for cond, t in o.items():
        groups = [('all runs', 'all', t), ('core', f'score >= {CORE_MIN_SCORE}', t[t.core])] + \
                 [('n_abnormal_stressors', str(k), x) for k, x in t.groupby('n_abnormal_stressors')]
        for kind, g, x in groups:
            r, h = int(x.restored.sum()), int(x.harmed.sum())
            s = x.groupby(SEED_COL).agg(r=('restored', 'sum'), h=('harmed', 'sum'), n=('restored', 'size'))
            share = (s.r - s.h) / s.n
            row = {'cond': cond, 'group_type': kind, 'group': g, 'n_runs': len(x), 'restored': r, 'harmed': h, 'net': r - h, 'net_share_of_runs': (r - h) / max(len(x), 1),
                   'seed_mean': share.mean(), 'seed_sd': share.std(), 'seed_min': share.min(), 'seed_max': share.max(), 'low_n': len(x) < LOW_N}
            row.update({f'net_seed_{k}': int(v) for k, v in (s.r - s.h).items()})
            rows.append(row)
    return pd.DataFrame(rows)


def plot_net_effect(net, out, name):
    """Net share per condition: all runs, core and by n_abnormal_stressors, with seed SD."""
    groups = list(dict.fromkeys(zip(net.group_type, net.group)))
    fig, ax = plt.subplots(figsize=(max(8, 1.8 * len(groups) + 3), 5))
    w = 0.8 / len(STIM_CONDITIONS_M2)
    for k, cond in enumerate(STIM_CONDITIONS_M2):
        x = net[net.cond == cond].set_index(['group_type', 'group']).reindex(groups)
        ax.bar(np.arange(len(groups)) + (k - 1.5) * w, x.net_share_of_runs, w, yerr=x.seed_sd, capsize=3, color=COND_COLORS_M2[cond], label=cond)
    ax.axhline(0, color='k', lw=1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f'{g}\n(n={int(net[(net.group_type == a) & (net.group == g)].n_runs.iloc[0])})' if a != 'n_abnormal_stressors' else
                        f'n_abnormal = {g}\n(n={int(net[(net.group_type == a) & (net.group == g)].n_runs.iloc[0])})' for a, g in groups])
    ax.set_ylabel('(restored − harmed) / runs in group')
    ax.legend()
    ax.set_title('Net effect of stimulation (error bars: SD over seeds)')
    fig.tight_layout()
    out.fig(fig, name)


def harm_split(o):
    """Harm by baseline phase (Normal / Subcritical -> Critical) and by the Critical reason the harmed runs end up in."""
    phase_rows, reason_rows = [], []
    for cond, t in o.items():
        for region, x in [('global', t), ('core', t[t.core])]:
            d = x[~x.base_critical]
            phase_rows.append(rates_m2(d, d.index == d.index, 'harmed', by='base_phase').rename(columns={'group': 'base_phase'}).assign(cond=cond, region=region))
            h = d[d.harmed]
            for (ph, why), n in h.groupby(['base_phase', 'stim_reason']).size().items():
                reason_rows.append({'cond': cond, 'region': region, 'base_phase': ph, 'stim_reason': why, 'n': int(n), 'share_of_harmed': n / len(h),
                                    'share_of_baseline_phase': n / (d.base_phase == ph).sum()})
    return pd.concat(phase_rows, ignore_index=True), pd.DataFrame(reason_rows)


def plot_harm_split(by_reason, out, name):
    """Harmed counts per condition: baseline phase x final Critical reason."""
    d = by_reason[by_reason.region == 'global']
    colors = {'silent': '#999999', 'PYR suppressed': '#D55E00', 'INH silent': '#CC79A7', 'inh. escape': '#56B4E9', 'ionic failure': '#0072B2'}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, ph in zip(axes, ['Normal', 'Subcritical']):
        tab = d[d.base_phase == ph].pivot_table(index='cond', columns='stim_reason', values='n', aggfunc='sum').reindex(index=list(STIM_CONDITIONS_M2), columns=BASE_REASONS).fillna(0)
        bottom = np.zeros(len(tab))
        for r in BASE_REASONS:
            ax.bar(tab.index, tab[r], bottom=bottom, color=colors[r], label=r)
            bottom += tab[r].values
        ax.set_title(f'{ph} -> Critical')
        ax.tick_params(axis='x', rotation=30)
    axes[0].set_ylabel('Harmed runs')
    axes[1].legend(title='Ends up as')
    fig.tight_layout()
    out.fig(fig, name)


# ---------------------------------------------------------------- D.4 paired comparisons
def cochran_q(X):
    """Cochran's Q on an n x k binary matrix: (Q, p), or NaN when no run differs between conditions."""
    X = np.asarray(X, int)
    k = X.shape[1]
    T, Cj, Ri = X.sum(), X.sum(0), X.sum(1)
    den = k * T - (Ri ** 2).sum()
    if den == 0:
        return np.nan, np.nan
    Q = (k - 1) * (k * (Cj ** 2).sum() - T ** 2) / den
    return Q, stats.chi2.sf(Q, k - 1)


def holm(p):
    """Holm-adjusted p values (NaN stay NaN)."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    running = 0.0
    for rank, i in enumerate(ok[np.argsort(p[ok], kind='stable')]):
        running = max(running, (len(ok) - rank) * p[i])
        out[i] = min(running, 1.0)
    return out


def paired_tests(o, outcome, eligible, group_col):
    """Cochran's Q over the 4 conditions and McNemar (exact) per pair, Holm over the pairs of each group.
    Groups: overall, each value of group_col, core; plus the modality pairs inside the dose range both modalities sampled."""
    m = next(iter(o.values()))[[SEED_COL, 'run_id', 'core', group_col]].copy()
    for cond, t in o.items():
        m[cond], m[f'amp_{cond}'], m[f'freq_{cond}'] = t[outcome].values, t['amp'].values, t['freq'].values
    m = m[eligible]
    groups = [('overall', m)] + [(f'{group_col} = {g}', x) for g, x in m.groupby(group_col)] + [('core', m[m.core])]
    q_rows, pair_rows = [], []
    for g, x in groups:
        Q, p = cochran_q(x[list(o)].values) if len(x) else (np.nan, np.nan)
        q_rows.append({'group': g, 'n': len(x), **{f'rate {c}': x[c].mean() for c in o}, 'Cochran Q': Q, 'df': len(o) - 1, 'p': p, 'low_n': len(x) < LOW_N})
    pair_rows = [_mcnemar_rows(g, x) for g, x in groups]
    ov = lambda c: m[f'amp_{c}'].between(*OVERLAP_AMP) & m[f'freq_{c}'].between(*OVERLAP_FREQ)
    overlap = m[ov('ACS_both') & ov('DBS_both')]
    pair_rows.append(_mcnemar_rows('overall, overlap dose range', overlap, only='modality'))
    pair_rows += [_mcnemar_rows(f'{group_col} = {g}, overlap dose range', x, only='modality') for g, x in overlap.groupby(group_col)]
    return pd.DataFrame(q_rows), pd.concat(pair_rows, ignore_index=True)


def _mcnemar_rows(group, x, only=None):
    rows = []
    for effect, a, b in STIM_PAIRS:
        if only and effect != only:
            continue
        A, B = x[a].astype(bool), x[b].astype(bool)
        n10, n01 = int((A & ~B).sum()), int((~A & B).sum())
        rows.append({'group': group, 'effect': effect, 'A': a, 'B': b, 'n': len(x), 'both': int((A & B).sum()), 'A only': n10, 'B only': n01, 'neither': int((~A & ~B).sum()),
                     'rate A': A.mean() if len(x) else np.nan, 'rate B': B.mean() if len(x) else np.nan,
                     'McNemar exact p': stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else np.nan, 'low_n': len(x) < LOW_N})
    r = pd.DataFrame(rows)
    r['p_Holm'] = holm(r['McNemar exact p'])
    return r


# ---------------------------------------------------------------- D.5 mechanism
def delta_frame_m2(base, stim, cond, t):
    """Model parameters, this condition's amplitude / frequency and stim - baseline differences of the outputs."""
    c = STIM_CONDITIONS_M2[cond]
    d = t[[SEED_COL, 'run_id', 'base_phase', 'base_reason', 'base_critical', 'restored', 'harmed'] + PARAMS].copy()
    d[c['amp']], d[c['freq']] = t['amp'].values, t['freq'].values
    for y in STIM_DELTA_OUTPUTS:
        d['d_' + y] = stim[y].values - base[y].values
    return d


def mechanism_tables(D):
    """Δ synaptic current, Δ rates and Δ log10(PYR / INH): per condition, restored vs not restored, per baseline Critical reason;
    both-target vs INH-only (paired Wilcoxon, Holm), and how Δ PYR tracks Δ Isyn_gaba."""
    outs = ['d_' + y for y in MECHANISM_OUTPUTS]
    summ, coup = [], []
    for cond, d in D.items():
        x = d[d.base_critical]
        for reason, g in [('all', x)] + [(r, x[x.base_reason == r]) for r in BASE_REASONS]:
            for status, s in [('restored', g[g.restored]), ('not restored', g[~g.restored])]:
                for y in outs:
                    v = s[y].dropna()
                    summ.append({'cond': cond, 'base_reason': reason, 'status': status, 'measure': nice(y), 'column': y, 'n_runs': len(s), 'n_defined': len(v), 'median': v.median(), 'q25': v.quantile(.25),
                                 'q75': v.quantile(.75), 'mean': v.mean(), 'share_increased': (v > 0).mean(), 'share_decreased': (v < 0).mean(), 'low_n': len(v) < LOW_N})
            ok = g[['d_Isyn_gaba', 'd_firing_rate_pyr1']].dropna()
            rho = stats.spearmanr(ok.d_Isyn_gaba, ok.d_firing_rate_pyr1).correlation if len(ok) >= LOW_N and ok.d_firing_rate_pyr1.nunique() > 1 and ok.d_Isyn_gaba.nunique() > 1 else np.nan
            coup.append({'cond': cond, 'base_reason': reason, 'n': len(ok), 'Spearman(d_Isyn_gaba, d_PYR rate)': rho, 'share d_PYR rate != 0': (ok.d_firing_rate_pyr1 != 0).mean(), 'share d_Isyn_gaba != 0': (ok.d_Isyn_gaba != 0).mean()})
    pair = []
    for a, b in [('ACS_both', 'ACS_INH'), ('DBS_both', 'DBS_INH')]:
        A, B = D[a], D[b]
        crit = A.base_critical.values
        for reason in ['all'] + BASE_REASONS:
            mask = crit if reason == 'all' else crit & (A.base_reason == reason).values
            for subset, m in [('all baseline Critical', mask), ('restored in both conditions', mask & A.restored.values & B.restored.values)]:
                for y in outs:
                    diff = (A[y].values - B[y].values)[m]
                    diff = diff[np.isfinite(diff)]
                    p = stats.wilcoxon(diff).pvalue if (diff != 0).sum() >= 10 else np.nan
                    pair.append({'both': a, 'INH_only': b, 'base_reason': reason, 'subset': subset, 'measure': nice(y), 'n_defined': len(diff), 'median Δ, both': np.nanmedian(A[y].values[m]) if m.any() else np.nan,
                                 'median Δ, INH-only': np.nanmedian(B[y].values[m]) if m.any() else np.nan, 'median paired difference': np.median(diff) if len(diff) else np.nan, 'Wilcoxon p': p})
    pair = pd.DataFrame(pair)
    pair['p_Holm'] = holm(pair['Wilcoxon p'])
    return pd.DataFrame(summ), pair, pd.DataFrame(coup)


def plot_mechanism(summ, out, name):
    """Median Δ of the 4 measures per baseline reason: both vs INH-only, restored vs not restored, per modality."""
    fig, axes = plt.subplots(len(MECHANISM_OUTPUTS), 2, figsize=(16, 3.4 * len(MECHANISM_OUTPUTS)), sharex=True)
    reasons = ['all'] + BASE_REASONS
    for j, mod in enumerate(['ACS', 'DBS']):
        for i, y in enumerate(MECHANISM_OUTPUTS):
            ax = axes[i, j]
            for k, (cond, status) in enumerate([(f'{mod}_both', 'restored'), (f'{mod}_INH', 'restored'), (f'{mod}_both', 'not restored'), (f'{mod}_INH', 'not restored')]):
                s = summ[(summ.cond == cond) & (summ.status == status) & (summ.column == 'd_' + y)].set_index('base_reason').reindex(reasons)
                s = s.where(~s.low_n.fillna(True).astype(bool))
                ax.errorbar(np.arange(len(reasons)) + (k - 1.5) * 0.15, s['median'], yerr=[(s['median'] - s.q25).clip(lower=0), (s.q75 - s['median']).clip(lower=0)], fmt='o' if status == 'restored' else 's',
                            mfc=COND_COLORS_M2[cond] if status == 'restored' else 'white', color=COND_COLORS_M2[cond], capsize=2, label=f'{cond}, {status}')
            ax.axhline(0, color='k', lw=1)
            ax.set_ylabel(nice('d_' + y), fontsize=11)
            if i == 0:
                ax.set_title(f'{mod}: median Δ (bars: IQR; n < {LOW_N} hidden)')
                ax.legend(fontsize=9, ncol=2)
            if i == len(MECHANISM_OUTPUTS) - 1:
                ax.set_xticks(range(len(reasons)))
                ax.set_xticklabels(reasons, rotation=30, ha='right')
    fig.tight_layout()
    out.fig(fig, name)


def follow_check(t, n_shuffle=200, seed=0):
    """Motif 1's mechanism check, by baseline reason: do restored runs fire at f_stim, f/2 or f/3 (±10%)? Report only (no phase rule uses it).
    Chance level: the same test with stimulation frequencies shuffled among these runs."""
    d = t[t.restored]
    fI, fP = M1._follows(d.stim_fr2, d.freq), M1._follows(d.stim_fr1, d.freq)
    d = d.assign(inh_follows=fI, pyr_follows=fP, inh_not_pyr=fI & ~fP)
    rng = np.random.default_rng(seed)
    rows = []
    for reason, x in [('all', d)] + [(r, d[d.base_reason == r]) for r in BASE_REASONS]:
        chance = np.mean([M1._follows(x.stim_fr2.values, rng.permutation(x.freq.values)).mean() for _ in range(n_shuffle)]) if len(x) else np.nan
        rows.append({'base_reason': reason, 'n_restored': len(x), 'INH follows stimulus': x.inh_follows.mean(), 'INH follows (chance, shuffled f)': chance, 'PYR follows stimulus': x.pyr_follows.mean(),
                     'INH follows, PYR does not': x.inh_not_pyr.mean(), 'median stim PYR (Hz)': x.stim_fr1.median(), 'median stim INH (Hz)': x.stim_fr2.median(), 'median f_stim (Hz)': x.freq.median(), 'low_n': len(x) < LOW_N})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- D.6 what controls efficacy
def delta_summary(D):
    """Δ outputs (stim - baseline) per condition, all runs and baseline-Critical runs."""
    rows = []
    for cond, d in D.items():
        for subset, x in [('all', d), ('baseline Critical', d[d.base_critical])]:
            for y in STIM_DELTA_OUTPUTS:
                v = x['d_' + y].dropna()
                rows.append({'cond': cond, 'subset': subset, 'output': y, 'label': nice('d_' + y), 'n': len(v), 'mean': v.mean(), 'sd': v.std(), 'median': v.median(), 'q25': v.quantile(.25), 'q75': v.quantile(.75),
                             'share_increased': (v > 0).mean(), 'share_decreased': (v < 0).mean()})
    return pd.DataFrame(rows)


def plot_delta_outputs(D, out, name):
    nc = 4
    nr = int(np.ceil(len(STIM_DELTA_OUTPUTS) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(5 * nc, 3.6 * nr))
    for ax, y in zip(axes.flat, STIM_DELTA_OUTPUTS):
        bp = ax.boxplot([d['d_' + y].dropna().values for d in D.values()], showfliers=False, patch_artist=True, widths=0.7)
        for box, c in zip(bp['boxes'], D):
            box.set_facecolor(COND_COLORS_M2[c])
        ax.axhline(0, color='k', lw=1)
        ax.set_xticklabels(list(D), rotation=30, ha='right', fontsize=10)
        ax.set_title(nice('d_' + y), fontsize=12)
    for ax in axes.flat[len(STIM_DELTA_OUTPUTS):]:
        ax.axis('off')
    fig.suptitle('Stimulation − baseline, all runs (boxes without outliers)')
    fig.tight_layout()
    out.fig(fig, name)


def tree_analysis_stim(sub, cls_col, out, tag, label, params, amp, freq):
    """Motif 1 tree_analysis; the reduced trees use stressors + KEY_DRIVERS + this condition's amplitude and frequency."""
    M1.KEY_DRIVERS = KEY_DRIVERS + [amp, freq]
    out.fixes[REDUCED_TREE_LABEL_M1] = f'{REDUCED_TREE_LABEL}, {amp}, {freq}'
    out.fixes.update({c.lower(): c for c in STIM_CONDITIONS_M2})          # Motif 1 lower-cases the label in one figure title
    try:
        return M1.tree_analysis(sub, cls_col, out, tag, label, params=params)
    finally:
        M1.KEY_DRIVERS = KEY_DRIVERS
        out.fixes[REDUCED_TREE_LABEL_M1] = REDUCED_TREE_LABEL


def efficacy_drivers(t, cond, out):
    """Restored vs not (baseline Critical): KS filtering and trees. Harmed vs not (baseline non-Critical): KS filtering (as Motif 1)."""
    c = STIM_CONDITIONS_M2[cond]
    params = PARAMS + [c['amp'], c['freq']]
    r = t.rename(columns={'amp': c['amp'], 'freq': c['freq']})
    sub = r[r.base_critical].copy()
    sub['restore'] = pd.Categorical(np.where(sub.restored, 'restored', 'not restored'), categories=['restored', 'not restored'])
    mcf = M1.mcf_ks(sub, 'restore', params=params)
    mcf = mcf[mcf.restore == 'restored'].sort_values('KS_D', ascending=False)     # in vs out is symmetric for two classes
    out.table(mcf, f'D6_{cond}_restore_mcf', index=False)
    M1.plot_mcf(mcf, 'restore', out, f'D6_{cond}_restore_mcf_heatmap', f'{cond}: parameters separating restored from not restored (baseline Critical)')
    trees = tree_analysis_stim(sub, 'restore', out, f'D6_{cond}_restore', f'{cond} restoration', params, c['amp'], c['freq'])
    sub = r[~r.base_critical].copy()
    sub['harm'] = pd.Categorical(np.where(sub.harmed, 'harmed', 'not harmed'), categories=['harmed', 'not harmed'])
    hmcf = M1.mcf_ks(sub, 'harm', params=params)
    hmcf = hmcf[hmcf.harm == 'harmed'].sort_values('KS_D', ascending=False)
    out.table(hmcf, f'D6_{cond}_harm_mcf', index=False)
    M1.plot_mcf(hmcf, 'harm', out, f'D6_{cond}_harm_mcf_heatmap', f'{cond}: parameters separating harmed from not harmed (baseline non-Critical)')
    return mcf, hmcf, trees


# ---------------------------------------------------------------- D.7 efficacy maps
def grid_panels(G, key, nkey, lab, xlabel, ylabel, out, name, fontsize):
    """2 x 2 panel: rows ACS / DBS, columns both / INH-only, shared colour scale; grey cells have n < MIN_CELL_N."""
    vals = np.concatenate([g[key][(g[nkey] >= M1.MIN_CELL_N) & np.isfinite(g[key])] for g in G.values()])
    vmax = max(vals.max(), 0.05) if len(vals) else 1
    nb = len(next(iter(G.values()))['xl'])
    fig, axes = plt.subplots(2, 2, figsize=(max(16, 2.1 * nb + 3) * 1.15, max(13, 1.7 * nb + 3)))
    fig.subplots_adjust(hspace=0.35, wspace=0.25, bottom=0.14)
    for i, mod in enumerate(['ACS', 'DBS']):
        for j, tgt in enumerate(['both', 'INH']):
            cond = f'{mod}_{tgt}'
            g = G[cond]
            xl = xlabel(cond) if callable(xlabel) else xlabel
            im = M1.draw_prob_grid(axes[i, j], g[key], g[nkey], vmax, g['xl'], g['yl'], xl, ylabel, f'{cond}: {lab}', fontsize=fontsize)
    fig.colorbar(im, ax=axes, shrink=0.8, label=lab)
    fig.text(0.45, 0.04, M1.CAVEAT.format(n=M1.MIN_CELL_N), ha='center', fontsize=13, style='italic')
    out.fig(fig, name)


def efficacy_maps(o, xcol, out, tag, nbins, xlabel, fontsize):
    """P(restored) and P(harmed) maps of amplitude x xcol, plus their long table."""
    G = {cond: M1.stim_grids(t, xcol, 'amp', nbins) for cond, t in o.items()}
    grid_panels(G, 'P_rescued', 'n_rescued', 'P(restored | baseline Critical)', xlabel, 'Stimulation amplitude (µA/cm²)', out, f'{tag}_P_restored', fontsize)
    grid_panels(G, 'P_harmed', 'n_harmed', 'P(harmed | baseline non-Critical)', xlabel, 'Stimulation amplitude (µA/cm²)', out, f'{tag}_P_harmed', fontsize)
    out.table(M1.grids_table(G).rename(columns={'P_rescued': 'P_restored', 'n_rescued': 'n_restored_cell'}), tag, index=False)
    return G


def window_row(t, cond, nbins, group, crit_mask, harm_mask):
    """Share of cells (amplitude x frequency, equal-count bins over all runs of t) with P(restored) >= WINDOW_P_RESTORED and P(harmed) < WINDOW_P_HARMED.
    A cell is evaluable only if both probabilities rest on n >= MIN_CELL_N."""
    bx, _ = M1._bins(t['freq'], nbins)
    by, _ = M1._bins(t['amp'], nbins)
    d = pd.DataFrame({'x': bx, 'y': by, 'r': t.restored.astype(float), 'h': t.harmed.astype(float)})
    grid = lambda s, col, f: s.groupby(['y', 'x'], observed=False)[col].agg(f).unstack().values
    P_r, n_r = grid(d[crit_mask], 'r', 'mean'), grid(d[crit_mask], 'r', 'size')
    P_h, n_h = grid(d[harm_mask], 'h', 'mean'), grid(d[harm_mask], 'h', 'size')
    ok = (n_r >= M1.MIN_CELL_N) & (n_h >= M1.MIN_CELL_N)
    win = ok & (P_r >= WINDOW_P_RESTORED) & (P_h < WINDOW_P_HARMED)
    return {'cond': cond, 'group': group, 'bins': f'{nbins}x{nbins}', 'n_baseline_Critical': int(crit_mask.sum()), 'n_baseline_nonCritical': int(harm_mask.sum()), 'n_cells': P_r.size, 'n_evaluable': int(ok.sum()), 'n_window': int(win.sum()),
            'window_share_of_all_cells': win.sum() / P_r.size, 'window_share_of_evaluable': win.sum() / ok.sum() if ok.sum() else np.nan,
            'max_P_restored_evaluable': P_r[ok].max() if ok.any() else np.nan, 'cells_P_restored_ge_threshold': int((ok & (P_r >= WINDOW_P_RESTORED)).sum())}


def therapeutic_windows(o):
    """Per condition: overall, core, by n_abnormal_stressors and by baseline Critical reason. Non-Critical runs have no Critical reason,
    so the by-reason windows use P(restored) of that reason and P(harmed) of all non-Critical runs in the cell."""
    rows = []
    for cond, t in o.items():
        c, nc = t.base_critical.values, ~t.base_critical.values
        for nbins in (MAP_BINS, MAP_BINS_CORE):
            rows.append(window_row(t, cond, nbins, 'overall', c, nc))
            rows.append(window_row(t, cond, nbins, f'core (score >= {CORE_MIN_SCORE})', c & t.core.values, nc & t.core.values))
            for k in sorted(t.n_abnormal_stressors.unique()):
                m = (t.n_abnormal_stressors == k).values
                rows.append(window_row(t, cond, nbins, f'n_abnormal = {k}', c & m, nc & m))
            for r in BASE_REASONS:
                rows.append(window_row(t, cond, nbins, f'reason = {r} (harm: all non-Critical)', c & (t.base_reason == r).values, nc))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- run any arm
def run_stim_arm_m2(arm_folder, out_dir=None, prefix=STIM_PREFIX, show=False, log=None):
    """Part D on one arm: D.1 and D.3-D.7 (D.2 is the frozen choice PRIMARY_RESTORED / PRIMARY_HARMED). Outputs to <arm>/motif2_stim_results/.
    Run it in a fresh process. log: optional function called with the step name after each step (memory logging)."""
    step = log or (lambda s: None)
    M1.setup_style()
    M1._RNG = np.random.default_rng(0)          # same bootstrap draws on every run (reproducible re-runs)
    arm_folder = os.path.abspath(arm_folder)
    arm = ARMS[os.path.basename(arm_folder)]
    out = OutputM2(out_dir or os.path.join(arm_folder, STIM_RESULTS_SUBDIR), prefix, show=show)
    out.text(GLUTAMATE_NOTE, 'glutamate_note')
    res = {'arm': arm}
    # D.1 labels and checks
    base, stims, checks, n_label_diff = assemble_stim_m2(arm_folder)
    out.table(check_stim_columns(arm_folder, stims), 'D1_stim_columns', index=False)
    refd = frozen_reference_m2()
    o, D, label_checks = {}, {}, []
    for cond, s in stims.items():
        out.table(checks[cond], f'D1_param_check_{cond}')
        label_checks.append({'cond': cond, 'runs': len(s), 'params_differing_from_baseline': int(checks[cond].exact_diff.sum()), 'phase_of_point_mismatches': int(check_restoration_rules(s, refd)),
                             'baseline_labels_differing_from_Part_C': n_label_diff})
        t = add_motif1_aliases(stim_outcomes_m2(base, s, cond), base, s)
        o[cond] = t
        D[cond] = delta_frame_m2(base, s, cond, t)
        t.drop(columns='rescued').to_csv(out.path(f'D3_outcomes_{cond}'), index=False)
    out.table(pd.DataFrame(label_checks), 'D1_label_checks', index=False)
    res['outcomes'] = o
    step('D1')
    # D.2 is the frozen choice; its comparison table is written for every arm
    out.table(definition_counts(o), 'D2_definition_counts')
    # D.3 outcomes
    res['rates'] = rates_per_condition(o)
    out.table(res['rates'], 'D3_rates', index=False)
    out.table(per_seed_rates(o), 'D3_rates_per_seed', index=False)
    plot_rates_per_condition(res['rates'], out, 'D3_rates', f'{arm}: restoration and harm')
    M1.plot_transitions(o, out, 'D3_transition_matrices')
    trans = []
    for cond, t in o.items():
        counts, share, sd = M1.transition_matrices(t)
        for b in PHASE_ORDER:
            for s in PHASE_ORDER:
                trans.append({'cond': cond, 'base_phase': b, 'stim_phase': s, 'n': counts.loc[b, s], 'row_share': share.loc[b, s], 'row_share_seed_sd': sd.loc[b, s]})
    out.table(pd.DataFrame(trans), 'D3_transition_matrices', index=False)
    # lead (a): baseline Critical reason
    tabs = {c: rates_m2(t, 'base_critical', 'restored', by='base_reason') for c, t in o.items()}
    out.table(pd.concat([x.assign(cond=c) for c, x in tabs.items()]), 'D3_restored_by_reason', index=False)
    M1.plot_rates_by(tabs, out, 'D3_restored_by_reason', 'Restored, by baseline Critical reason (error bars: SD over seeds)', 'P(restored | baseline Critical)', order=BASE_REASONS)
    res['contribution'] = restored_contribution(o)
    out.table(res['contribution'], 'D3_restored_contribution_by_reason', index=False)
    out.table(reason_outcomes(o), 'D3_reason_transitions', index=False)
    plot_reason_outcomes(o, out, 'D3_reason_transitions', 'What each baseline Critical reason turns into')
    # lead (b): core only
    core = {c: t[t.core] for c, t in o.items()}
    res['rates_core'] = rates_per_condition(core)
    out.table(res['rates_core'], 'D3_core_rates', index=False)
    plot_rates_per_condition(res['rates_core'], out, 'D3_core_rates', f'{arm}, core (score ≥ {CORE_MIN_SCORE}): restoration and harm')
    tabs = {c: rates_m2(t, 'base_critical', 'restored', by='base_reason') for c, t in core.items()}
    out.table(pd.concat([x.assign(cond=c) for c, x in tabs.items()]), 'D3_core_restored_by_reason', index=False)
    M1.plot_rates_by(tabs, out, 'D3_core_restored_by_reason', f'Core (score ≥ {CORE_MIN_SCORE}): restored, by baseline Critical reason', 'P(restored | baseline Critical)', order=BASE_REASONS)
    out.table(restored_contribution(core), 'D3_core_restored_contribution_by_reason', index=False)
    M1.plot_transitions(core, out, 'D3_core_transition_matrices')
    # other splits
    for by, lab in [('stressor_combo', 'stressor category'), ('n_abnormal_stressors', 'number of abnormal stressors'), ('score_group', 'physiology-score group'),
                    ('glu_cat', 'glutamate category'), ('ko_cat', 'Ko category'), ('atp_cat', 'ATP category')]:
        for outcome, elig, ylab in [('restored', None, 'P(restored | baseline Critical)'), ('harmed', None, 'P(harmed | baseline non-Critical)')]:
            tabs = {c: rates_m2(t, 'base_critical' if outcome == 'restored' else ~t.base_critical, outcome, by=by) for c, t in o.items()}
            out.table(pd.concat([x.assign(cond=c) for c, x in tabs.items()]), f'D3_{outcome}_by_{by}', index=False)
            M1.plot_rates_by(tabs, out, f'D3_{outcome}_by_{by}', f'{outcome.capitalize()}, by {lab}', ylab)
    # net effect, harm split
    res['net'] = net_effect(o)
    out.table(res['net'], 'D3_net_effect', index=False)
    plot_net_effect(res['net'], out, 'D3_net_effect')
    res['harm_phase'], res['harm_reason'] = harm_split(o)
    out.table(res['harm_phase'], 'D3_harm_by_baseline_phase', index=False)
    out.table(res['harm_reason'], 'D3_harm_by_final_reason', index=False)
    plot_harm_split(res['harm_reason'], out, 'D3_harm_split')
    step('D3')
    # D.4 paired comparisons
    first = next(iter(o.values()))
    res['Q_restored'], res['pairs_restored'] = paired_tests(o, 'restored', first.base_critical.values, 'base_reason')
    res['Q_harmed'], res['pairs_harmed'] = paired_tests(o, 'harmed', ~first.base_critical.values, 'base_phase')
    out.table(res['Q_restored'], 'D4_cochran_Q_restored', index=False)
    out.table(res['pairs_restored'], 'D4_mcnemar_restored', index=False)
    out.table(res['Q_harmed'], 'D4_cochran_Q_harmed', index=False)
    out.table(res['pairs_harmed'], 'D4_mcnemar_harmed', index=False)
    step('D4')
    # D.5 mechanism
    res['mech'], res['mech_pairs'], res['mech_coupling'] = mechanism_tables(D)
    out.table(res['mech'], 'D5_mechanism_by_reason', index=False)
    out.table(res['mech_pairs'], 'D5_both_vs_INH_only', index=False)
    out.table(res['mech_coupling'], 'D5_PYR_vs_Isyn_coupling', index=False)
    plot_mechanism(res['mech'], out, 'D5_mechanism')
    out.table(pd.concat([follow_check(t).assign(cond=c) for c, t in o.items()], ignore_index=True), 'D5_follow_stimulus', index=False)
    step('D5')
    # D.6 what controls efficacy
    res['delta'] = delta_summary(D)
    out.table(res['delta'], 'D6_delta_outputs', index=False)
    plot_delta_outputs(D, out, 'D6_delta_outputs')
    outs = ['d_' + y for y in STIM_DELTA_OUTPUTS]
    for cond, d in D.items():
        c = STIM_CONDITIONS_M2[cond]
        params = PARAMS + [c['amp'], c['freq']]
        for subset, x in [('all', d), ('baseCritical', d[d.base_critical])]:
            o2 = OutputM2(out.dir, f'{out.prefix}D6_{cond}_{subset}_', show=show)
            _, summ, _ = M1.step3_prcc(x, outs, o2, params=params, group_col=None)
            M1.prcc_heatmap(summ, outs, o2, 'prcc_heatmap', f'{arm} {cond}: Δ PRCC ({subset} runs)', params=params)
            res[f'prcc_{cond}_{subset}'] = summ
        step(f'D6 PRCC {cond}')
        res[f'mcf_{cond}'], res[f'harm_mcf_{cond}'], res[f'trees_{cond}'] = efficacy_drivers(o[cond], cond, out)
        step(f'D6 trees {cond}')
    top = pd.concat([res[f'mcf_{c}'].assign(cond=c, outcome='restored') for c in o] + [res[f'harm_mcf_{c}'].assign(cond=c, outcome='harmed') for c in o])
    out.table(top.groupby(['outcome', 'cond']).head(6)[['outcome', 'cond', 'param', 'KS_D', 'q_BH', 'median_in', 'median_out']], 'D6_top_efficacy_parameters', index=False)
    # D.7 efficacy maps, therapeutic window, dose-response
    freq_lab = lambda cond: 'Stimulation frequency (Hz)'
    efficacy_maps(o, 'freq', out, f'D7_map_amp_x_freq_{MAP_BINS}x{MAP_BINS}', MAP_BINS, freq_lab, 7)
    for drv in KEY_DRIVERS:
        if first[drv].nunique() > 1:
            efficacy_maps(o, drv, out, f'D7_map_amp_x_{drv}_{MAP_BINS}x{MAP_BINS}', MAP_BINS, nice(drv), 7)
    efficacy_maps(core, 'freq', out, f'D7_core_map_amp_x_freq_{MAP_BINS_CORE}x{MAP_BINS_CORE}', MAP_BINS_CORE, freq_lab, 11)
    res['windows'] = therapeutic_windows(o)
    out.table(res['windows'], 'D7_therapeutic_windows', index=False)
    dose = pd.concat([M1.dose_response(o, x, out, f'D7_dose_response_{n}', lab).assign(x=n) for x, n, lab in
                      [('amp', 'amplitude', 'Stimulation amplitude (µA/cm²)'), ('freq', 'frequency', 'Stimulation frequency (Hz)')]])
    out.table(dose, 'D7_dose_response', index=False)
    out.fixes['Pump-capacity dependence of rescue'] = 'Pump-capacity dependence of restoration'
    out.table(M1.rho_dependence(o, out, 'D7_restored_vs_rho_max_by_ATP'), 'D7_restored_vs_rho_max_by_ATP', index=False)
    step('D7')
    return res



# ---------------------------------------------------------------- Parts E-F: all arms, pooled and cross-motif results
# Each run_*_m2 function below is one step: run it in its own fresh process (scratch/run_pool_rss.py).
import re


class OutputPool(OutputM2):
    """OutputM2 with the pooled wording: the primary outcome is 'rescued' ('rescued from Critical' in text); 'fully restored' stays."""

    def __init__(self, out_dir, prefix, show=False):
        super().__init__(out_dir, prefix, show=show)
        self.fixes.update({'P(restored': 'P(rescued from Critical', 'P(Restored': 'P(rescued from Critical'})

    def table(self, t, name, **kw):
        col = lambda s: re.sub(r'(?<!fully )(?<!fully_)restored', 'rescued', s) if isinstance(s, str) else s
        cell = lambda s: re.sub(r'(?<!fully )(?<!fully_)restored', 'rescued from Critical', s) if isinstance(s, str) else s
        t = t.rename(columns=col)
        for c in t.columns[t.dtypes == object]:
            t[c] = t[c].map(cell)
        super().table(t, col(name), **kw)

    def fig(self, fig, name, **kw):
        super().fig(fig, re.sub(r'(?<!fully_)restored', 'rescued', name), **kw)


def pool_out(prefix=POOL_PREFIX):
    M1.setup_style()
    M1.RESCUED_LABEL = 'rescued from Critical'
    M1._RNG = np.random.default_rng(0)
    return OutputPool(os.path.join(HERE, POOL_SUBDIR), prefix)


def stim_table_path(folder, cond):
    return os.path.join(HERE, folder, STIM_RESULTS_SUBDIR, f'{STIM_PREFIX}D3_outcomes_{cond}.csv')


def pool_outcomes(conds=None):
    """{cond: per-run table of all arms that finished, with 'arm'}, same row order in every condition."""
    o = {}
    for cond in conds or STIM_CONDITIONS_M2:
        parts = [pd.read_csv(stim_table_path(f, cond), low_memory=False).assign(arm=a, folder=f) for f, a in ARMS.items() if os.path.exists(stim_table_path(f, cond))]
        o[cond] = pd.concat(parts, ignore_index=True).sort_values(['arm', SEED_COL, 'run_id']).reset_index(drop=True)
        for c in ('glu_cat', 'ko_cat', 'atp_cat'):
            o[cond][c] = pd.Categorical(o[cond][c], categories=STRESSOR_CATEGORIES[c][1])
    return o


def arm_list(t):
    return [a for a in ARMS.values() if a in set(t.arm)]


def baseline_view(o):
    """One row per run with baseline labels under the names of Part C."""
    b = next(iter(o.values())).rename(columns={'base_phase': 'phase', 'base_reason': 'phase_reason'}).copy()
    b['is_critical'] = b.phase == 'Critical'
    b['not_critical'] = ~b.is_critical
    return b


def seed_sd(x, col):
    return x.groupby(SEED_COL)[col].mean().std() if len(x) else np.nan


# ---------------------------------------------------------------- Part E: per-arm checks
def run_arm_checks_m2():
    """m2_E_arm_checks: runs per seed, parameters across choices, constant stressors, phases, reasons, core n, rescued / harmed per condition."""
    out = pool_out('m2_E_')
    o = pool_outcomes()
    ref_gna = None
    b = baseline_view(o)
    rows = []
    for folder, arm in ARMS.items():
        x = b[b.arm == arm]
        r = dict(arm=arm, folder=folder, finished=len(x) > 0)
        if not len(x):
            rows.append(r)
            continue
        res = os.path.join(HERE, folder, STIM_RESULTS_SUBDIR, STIM_PREFIX)
        lab, cols = pd.read_csv(res + 'D1_label_checks.csv'), pd.read_csv(res + 'D1_stim_columns.csv')
        per_seed = x.groupby(SEED_COL).size()
        r.update(n_runs=len(x), runs_per_seed_min=per_seed.min(), runs_per_seed_max=per_seed.max(), params_differing_across_choices=lab.params_differing_from_baseline.sum(),
                 phase_of_point_mismatches=lab.phase_of_point_mismatches.sum(), baseline_labels_differing_from_Part_C=lab.baseline_labels_differing_from_Part_C.max(),
                 unapplied_stim_pair_all_zero=bool(cols.unapplied_pair_all_zero.all()), same_draws_both_vs_INH=bool(cols.same_draws_as_INH_only.dropna().astype(bool).all()))
        varied = varied_stressors(os.path.join(HERE, folder))
        r['varied_stressors'] = ', '.join(varied)
        const_ok = True
        for s in STRESSORS:
            r[f'{s}_min'], r[f'{s}_max'] = x[s].min(), x[s].max()
            if s not in varied:
                const_ok &= (x[s] == CONSTANT_STRESSORS[s]).all()
        r['constant_stressors_at_0_4_20'] = bool(const_ok)
        r['ATP_above_40_n'] = int((x.ATP > ATP_INFO_MAX).sum())     # information only (ATP has no upper normal edge since 2026-11-25)
        r.update({f'share {p}': (x.phase == p).mean() for p in PHASE_ORDER})
        r['Critical seed sd'] = seed_sd(x, 'is_critical')
        r.update({f'reason: {c}': (x.phase_reason == c).mean() for c in BASE_REASONS})
        r['core n'], r['core Critical'] = int(x.core.sum()), x[x.core].is_critical.mean()
        r['n floor (all physiological)'] = int((x.n_abnormal_stressors == 0).sum())
        r['gNa values shared with Glu_ATP_Ko'] = len(set(x.gNa) & set(b[b.arm == 'Glu_ATP_Ko'].gNa))
        for cond, t in o.items():
            y = t[t.arm == arm]
            r[f'{cond} rescued'], r[f'{cond} harmed'] = y[y.base_critical].restored.mean(), y[~y.base_critical].harmed.mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    ref = t[t.arm == 'Glu_ATP_Ko'].iloc[0]
    flags = []
    for r in t.itertuples():
        d = t.loc[r.Index]
        f = []
        if not d.finished:
            flags.append('did not finish')
            continue
        if abs(d['share Critical'] - ref['share Critical']) * 100 > CHECK_CRITICAL_PTS:
            f.append(f"Critical {d['share Critical']:.1%} vs {ref['share Critical']:.1%}")
        if not CHECK_CORE_N[0] <= d['core n'] <= CHECK_CORE_N[1]:
            f.append(f"core n {d['core n']}")
        for cond in o:
            for k in ('rescued', 'harmed'):
                a, c = d[f'{cond} {k}'], ref[f'{cond} {k}']
                if max(a, c) / max(min(a, c), 1e-9) > CHECK_RATE_RATIO:
                    f.append(f'{cond} {k} {a:.1%} vs {c:.1%}')
        if d.params_differing_across_choices or d.phase_of_point_mismatches or d.baseline_labels_differing_from_Part_C or not d.constant_stressors_at_0_4_20:
            f.append('CHECK FAILED: parameters, labels or constant stressors')
        flags.append('; '.join(f))
    t['flags vs Glu_ATP_Ko'] = flags
    out.table(t, 'arm_checks', index=False)
    print(t.drop(columns=['folder']).T.to_string())


# ---------------------------------------------------------------- F.1 baseline
def phase_row(g, reasons):
    r = dict(n=len(g), Normal=(g.phase == 'Normal').mean(), Subcritical=(g.phase == 'Subcritical').mean(), Critical=(g.phase == 'Critical').mean(), Critical_seed_sd=seed_sd(g, 'is_critical'),
             Normal_seed_sd=seed_sd(g.assign(_n=g.phase == 'Normal'), '_n'), Subcritical_seed_sd=seed_sd(g.assign(_n=g.phase == 'Subcritical'), '_n'))
    r.update({f'C: {c}': (g.phase_reason == c).mean() for c in reasons})
    r['low_n'] = len(g) < LOW_N
    return r


def phase_by_arm(b):
    rows = []
    for region, x in (('global', b), ('core', b[b.core])):
        for a in arm_list(b) + ['pooled']:
            g = x if a == 'pooled' else x[x.arm == a]
            rows.append(dict(region=region, arm=a, **phase_row(g, CRITICAL_REASONS)))
    return pd.DataFrame(rows)


def reason_legend(ax):
    """Legend of reason_bars without 'no inhibition' (no g_GABA = 0 runs in the LHS, share always 0)."""
    keep = [(h, l) for h, l in zip(*ax.get_legend_handles_labels()) if 'no inhibition' not in l]
    ax.legend(*zip(*keep), bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=11)


def plot_phase_by_arm(t, out, name):
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.5), sharey=True)
    for ax, region in zip(axes, ('global', 'core')):
        s = t[t.region == region].set_index('arm')
        reason_bars(s, ax, f'{region}: phase and Critical reason by arm')
        ax.errorbar(range(len(s)), 1 - s.Critical, yerr=s.Critical_seed_sd, fmt='none', ecolor='k', capsize=4)
    axes[0].set_ylabel('Share of runs (error bar: seed SD of Critical)')
    reason_legend(axes[1])
    fig.tight_layout()
    out.fig(fig, name)


def floor_excess_pool(b, reasons):
    """Floor = Critical with all stressors physiological; excess over it by n_abnormal_stressors and stressor category, global and core,
    with the Normal / Subcritical / Critical-reason split. Seed SD of the excess: per-seed Critical minus per-seed floor."""
    rows = []
    for region, x in (('global', b), ('core', b[b.core])):
        fl = x[x.n_abnormal_stressors == 0]
        seed_floor = fl.groupby(SEED_COL).is_critical.mean()
        groups = [('floor (all physiological)', fl)] + [(f'n_abnormal = {k}', x[x.n_abnormal_stressors == k]) for k in sorted(x.n_abnormal_stressors.unique()) if k > 0] + \
                 [(c, x[x.stressor_combo == c]) for c in STRESSOR_COMBOS]
        for name, g in groups:
            if not len(g):
                continue
            r = dict(region=region, category=name, **phase_row(g, reasons))
            r['excess_Critical_pts'] = 100 * (g.is_critical.mean() - fl.is_critical.mean())
            r['excess_seed_sd_pts'] = 100 * (g.groupby(SEED_COL).is_critical.mean() - seed_floor).std()
            r['arms'] = ', '.join(f'{a} {n}' for a, n in g.arm.value_counts().items())
            rows.append(r)
    return pd.DataFrame(rows)


def plot_floor_excess(t, out, name, title):
    fig, axes = plt.subplots(2, 2, figsize=(20, 12), sharex='col', gridspec_kw={'height_ratios': [2, 1]})
    for j, region in enumerate(('global', 'core')):
        s = t[(t.region == region) & ~t.low_n].set_index('category')
        reason_bars(s, axes[0, j], f'{region}: phase and Critical reason')
        ax = axes[1, j]
        ax.bar(range(len(s)), s.excess_Critical_pts, yerr=s.excess_seed_sd_pts, capsize=4, color='#D55E00')
        ax.axhline(0, color='k', lw=1)
        ax.set_xticks(range(len(s)))
        ax.set_xticklabels([f'{i}\n(n={n})' for i, n in zip(s.index, s.n)], rotation=60, ha='right', fontsize=10)
        ax.set_ylabel('Excess Critical over floor (points)')
    axes[0, 0].set_ylabel('Share of runs')
    reason_legend(axes[0, 1])
    fig.suptitle(f'{title} (n < {LOW_N} left out; see table; error bars: seed SD)')
    fig.tight_layout()
    out.fig(fig, name)


def trend_by_combo(b):
    """Logistic regression not_critical ~ physio_score within each stressor category."""
    import statsmodels.formula.api as smf
    rows = []
    for c in COMBO_ORDER:
        g = b[b.stressor_combo == c]
        r = dict(stressor_category=c, n=len(g), not_Critical=g.not_critical.mean() if len(g) else np.nan, low_n=len(g) < LOW_N)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                m = smf.logit('y ~ physio_score', data=pd.DataFrame({'y': g.not_critical.astype(int), 'physio_score': g.physio_score})).fit(disp=0)
            ci = m.conf_int().loc['physio_score']
            r.update({'OR per +1 score': np.exp(m.params['physio_score']), 'CI_low': np.exp(ci[0]), 'CI_high': np.exp(ci[1]), 'p': m.pvalues['physio_score']})
        except Exception:
            pass
        rows.append(r)
    return pd.DataFrame(rows)


def plot_trend(t, out, name):
    s = t[~t.low_n & t['OR per +1 score'].notna()].iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(s) + 2.5))
    y = np.arange(len(s))
    ax.errorbar(s['OR per +1 score'], y, xerr=[s['OR per +1 score'] - s.CI_low, s.CI_high - s['OR per +1 score']], fmt='o', capsize=4, color='#009E73')
    ax.axvline(1, color='k', lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f'{c} (n={n})' for c, n in zip(s.stressor_category, s.n)])
    ax.set_xlabel('Odds ratio of not Critical per +1 physio_score (95% CI)')
    ax.set_title('Trend with physiology score, pooled over arms')
    fig.tight_layout()
    out.fig(fig, name)


def run_F1_tables_m2(log=print):
    """F.1: phase shares and reasons by arm, floor and excess, trend test."""
    out = pool_out()
    out.text(GLUTAMATE_NOTE, 'glutamate_note')
    b = baseline_view(pool_outcomes(['ACS_both']))
    t = phase_by_arm(b)
    out.table(t, 'F1_phase_shares_by_arm', index=False)
    plot_phase_by_arm(t, out, 'F1_phase_shares_by_arm')
    log('F1 shares')
    fe = floor_excess_pool(b, CRITICAL_REASONS)
    out.table(fe, 'F1_floor_and_stressor_excess', index=False)
    plot_floor_excess(fe, out, 'F1_floor_and_stressor_excess', 'Floor (all stressors physiological) and stressor effects, pooled over 7 arms')
    log('F1 floor')
    M1.trend_test(b, 'not_critical', out, 'F1')
    tc = trend_by_combo(b)
    out.table(tc, 'F1_trend_by_stressor_category', index=False)
    plot_trend(tc, out, 'F1_trend_by_stressor_category')
    log('F1 trend')


def pool_baseline_scalars(b):
    """Baseline outputs of every arm (Motif 1 transformations) with the labels of b, and arm dummies (reference Glu_ATP_Ko)."""
    parts = []
    for folder, arm in ARMS.items():
        x = b[b.arm == arm]
        if not len(x):
            continue
        d = prepare_m2(load_arm_m2(os.path.join(HERE, folder))).sort_values([SEED_COL, 'run_id']).reset_index(drop=True)
        x = x.sort_values([SEED_COL, 'run_id']).reset_index(drop=True)
        if not (d[[SEED_COL, 'run_id']].values == x[[SEED_COL, 'run_id']].values).all():
            raise ValueError(f'{arm}: (seed, run_id) differ between the CSV and the outcomes')
        parts.append(d[[SEED_COL, 'run_id'] + PARAMS + OUTPUTS].assign(arm=arm, core=x.core.values, is_critical=x.is_critical.values, not_critical=x.not_critical.values))
    df = pd.concat(parts, ignore_index=True)
    df['critical'] = pd.Categorical(np.where(df.is_critical, 'Critical', 'non-Critical'), categories=CRIT_ORDER)
    dummies = [f'arm_{a}' for a in arm_list(df) if a != 'Glu_ATP_Ko']
    for a in arm_list(df):
        if a != 'Glu_ATP_Ko':
            df[f'arm_{a}'] = (df.arm == a).astype(float)
    return df, dummies


def prcc_binary(df, output, params):
    """Step 3 PRCC for a two-level output (Motif 1's prcc_one needs >= 3 levels): pooled with bootstrap CI, BH-FDR and seed consistency."""
    def one(sub, nb):
        d = sub[params + [output]].dropna()
        X, y = d[params].values, d[output].astype(float).values
        r = M1.prcc_core(X, y)
        dof = len(d) - 2 - (len(params) - 1)
        p = 2 * stats.t.sf(np.abs(r * np.sqrt(dof / np.clip(1 - r ** 2, 1e-12, None))), dof)
        boot = np.array([M1.prcc_core(X[i], y[i]) for i in (M1._RNG.integers(0, len(d), len(d)) for _ in range(nb))])
        return r, p, np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
    r, p, lo, hi = one(df, M1.N_BOOT)
    t = pd.DataFrame({'param': params, 'PRCC': r, 'p': p, 'q_BH': M1.bh_fdr(p), 'CI_low': lo, 'CI_high': hi, 'n': len(df)})
    t['influential'] = (t.q_BH < M1.FDR_ALPHA) & (t.PRCC.abs() > M1.PRCC_THRESH)
    seeds = np.array([M1.prcc_core(g[params].values, g[output].astype(float).values) for _, g in df.groupby(SEED_COL)])
    t['seed_min'], t['seed_max'] = seeds.min(0), seeds.max(0)
    t['n_same_sign'] = (np.sign(seeds) == np.sign(r)).sum(0)
    t['seed_consistent'] = (t.n_same_sign == len(seeds)) & ((np.abs(seeds) > M1.PRCC_THRESH).sum(0) >= M1.SEED_CONSIST_MIN)
    return t


def plot_core_vs_global(drv, stress, out):
    top = drv.assign(m=drv[['KS_D global', 'KS_D core']].max(1)).sort_values('m', ascending=False).head(12).iloc[::-1]
    y = np.arange(len(top))
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
    for k, (region, color) in enumerate((('global', '#0072B2'), ('core', '#D55E00'))):
        axes[0].plot(top[f'KS_D {region}'], y + (k - 0.5) * 0.25, 'o', color=color, label=region)
        v = top[f'PRCC not_critical {region}']
        axes[1].errorbar(v, y + (k - 0.5) * 0.25, xerr=[v - top[f'CI_low {region}'], top[f'CI_high {region}'] - v], fmt='o', capsize=3, color=color, label=region)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([nice(p) for p in top.param])
    axes[0].set_xlabel('KS D (Critical vs non-Critical)')
    axes[1].axvline(0, color='k', lw=1)
    axes[1].set_xlabel('PRCC with not Critical (95% bootstrap CI), arm as covariate')
    axes[0].legend()
    fig.suptitle(f'Drivers of Critical vs non-Critical: core (score ≥ {CORE_MIN_SCORE}) vs global, pooled over 7 arms')
    fig.tight_layout()
    out.fig(fig, 'F1_core_vs_global_drivers')
    P = stress.pivot_table(index='output_label', columns=['region', 'stressor'], values='PRCC')
    order = list(dict.fromkeys(stress.output_label))
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.45 * len(order) + 3), sharey=True)
    for ax, region in zip(axes, ('global', 'core')):
        M = P[region].reindex(index=order, columns=STRESSORS)
        im = ax.imshow(M.values, cmap='RdBu_r', vmin=-0.6, vmax=0.6, aspect='auto')
        for i, j in zip(*np.where(np.isfinite(M.values))):
            ax.text(j, i, f'{M.values[i, j]:.2f}', ha='center', va='center', fontsize=10, color='k' if abs(M.values[i, j]) < 0.4 else 'w')
        ax.set_xticks(range(len(STRESSORS)))
        ax.set_xticklabels([nice(s) for s in STRESSORS], rotation=30, ha='right')
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order, fontsize=11)
        ax.set_title(region)
    fig.colorbar(im, ax=axes, shrink=0.8, label='PRCC (arm as covariate)')
    fig.suptitle('Stressor PRCCs: core vs global')
    out.fig(fig, 'F1_core_vs_global_stressor_prcc')


def run_F1_sensitivity_m2(log=print):
    """F.1: core-only sensitivity, pooled: PRCC (Step 3 settings, arm as covariate) and KS for Critical vs non-Critical; core vs global."""
    out = pool_out()
    b = baseline_view(pool_outcomes(['ACS_both']))
    df, dummies = pool_baseline_scalars(b)
    del b
    log('F1 loaded')
    params = PARAMS + dummies
    label = lambda y: 'not Critical' if y == 'not_critical' else y.replace('pyr1', 'PYR').replace('pyr2', 'INH')
    stress, ks, crit = [], {}, {}
    for region, x in (('global', df), ('core', df[df.core])):
        o2 = OutputPool(out.dir, f'{out.prefix}F1_{region}_')
        _, summ, _ = M1.step3_prcc(x, OUTPUTS, o2, params=params, group_col=None)
        M1.prcc_heatmap(summ, OUTPUTS, o2, 'prcc_heatmap', f'Baseline PRCC, {region}, pooled over 7 arms (arm as covariate; arm terms not shown)', params=PARAMS)
        log(f'F1 PRCC {region}')
        crit[region] = prcc_binary(x, 'not_critical', params)
        o2.table(crit[region], 'prcc_not_critical', index=False)
        m = M1.mcf_ks(x, 'critical', params=PARAMS)
        ks[region] = m[m.critical == 'Critical'].drop(columns='critical')
        o2.table(ks[region], 'ks_critical', index=False)
        rows = summ[summ.param.isin(STRESSORS)][['output', 'param', 'PRCC', 'CI_low', 'CI_high', 'q_BH', 'influential', 'seed_consistent']]
        rows = pd.concat([rows, crit[region][crit[region].param.isin(STRESSORS)].assign(output='not_critical')[['output', 'param', 'PRCC', 'CI_low', 'CI_high', 'q_BH', 'influential', 'seed_consistent']]])
        stress.append(rows.rename(columns={'param': 'stressor'}).assign(region=region, output_label=lambda r: r.output.map(label)))
        log(f'F1 critical {region}')
    drv = ks['global'][['param', 'KS_D', 'q_BH', 'median_in', 'median_out']].rename(columns={'KS_D': 'KS_D global', 'q_BH': 'KS_q global', 'median_in': 'median Critical global', 'median_out': 'median non-Critical global'}).merge(
        ks['core'][['param', 'KS_D', 'q_BH', 'median_in', 'median_out']].rename(columns={'KS_D': 'KS_D core', 'q_BH': 'KS_q core', 'median_in': 'median Critical core', 'median_out': 'median non-Critical core'}), on='param')
    for region in ('global', 'core'):
        c = crit[region][['param', 'PRCC', 'CI_low', 'CI_high', 'q_BH', 'seed_consistent']].rename(columns={'PRCC': f'PRCC not_critical {region}', 'CI_low': f'CI_low {region}', 'CI_high': f'CI_high {region}',
                                                                                                         'q_BH': f'PRCC_q {region}', 'seed_consistent': f'seed_consistent {region}'})
        drv = drv.merge(c, on='param')
    drv['rank global'], drv['rank core'] = drv['KS_D global'].rank(ascending=False).astype(int), drv['KS_D core'].rank(ascending=False).astype(int)
    drv = drv.sort_values('rank global')
    out.table(drv, 'F1_core_vs_global_drivers', index=False)
    stress = pd.concat(stress, ignore_index=True)
    out.table(stress, 'F1_core_vs_global_stressor_prcc', index=False)
    plot_core_vs_global(drv, stress, out)
    log('F1 sensitivity')


# ---------------------------------------------------------------- F.2 stimulation
def strat_outcomes(o, by=None):
    """Per condition and group: rescue, harm and net, each with the seed spread."""
    rows = []
    for cond, t in o.items():
        for g, x in ([('all', t)] if by is None else t.groupby(by, observed=True)):
            c, nc = x[x.base_critical], x[~x.base_critical]
            s = x.groupby(SEED_COL).agg(r=('restored', 'sum'), h=('harmed', 'sum'), n=('restored', 'size'))
            rows.append({'cond': cond, 'group': g, 'n_runs': len(x), 'n_baseline_Critical': len(c), 'n_restored': int(c.restored.sum()), 'P(restored)': c.restored.mean() if len(c) else np.nan,
                         'restored_seed_sd': seed_sd(c, 'restored'), 'P(fully restored)': c.fully_restored.mean() if len(c) else np.nan, 'n_baseline_nonCritical': len(nc), 'n_harmed': int(nc.harmed.sum()),
                         'P(harmed)': nc.harmed.mean() if len(nc) else np.nan, 'harmed_seed_sd': seed_sd(nc, 'harmed'), 'net': int(x.restored.sum() - x.harmed.sum()),
                         'net_share_of_runs': (x.restored.sum() - x.harmed.sum()) / len(x), 'net_seed_sd': ((s.r - s.h) / s.n).std(),
                         'low_n_restored': len(c) < LOW_N, 'low_n_harmed': len(nc) < LOW_N})
    return pd.DataFrame(rows)


def with_pooled(o, by):
    """strat_outcomes per value of by, plus the pooled row."""
    return pd.concat([strat_outcomes(o, by), strat_outcomes(o).assign(group='pooled')], ignore_index=True)


def plot_strat(tab, groups, out, name, title):
    """Rescued, harmed and net per group and condition; error bars: seed SD; low-n bars left out and marked."""
    fig, axes = plt.subplots(3, 1, figsize=(max(11, 1.5 * len(groups) + 3), 13), sharex=True)
    w = 0.8 / len(STIM_CONDITIONS_M2)
    panels = [('P(restored)', 'restored_seed_sd', 'low_n_restored', 'P(rescued from Critical | baseline Critical)'), ('P(harmed)', 'harmed_seed_sd', 'low_n_harmed', 'P(harmed | baseline non-Critical)'),
              ('net_share_of_runs', 'net_seed_sd', None, '(rescued − harmed) / runs in group')]
    for ax, (col, sd, low, lab) in zip(axes, panels):
        for k, cond in enumerate(STIM_CONDITIONS_M2):
            x = tab[tab.cond == cond].set_index('group').reindex(groups)
            v = x[col].where(~x[low].fillna(True).astype(bool)) if low else x[col].where(x.n_runs >= LOW_N)
            ax.bar(np.arange(len(groups)) + (k - 1.5) * w, v, w, yerr=x[sd].where(v.notna()), capsize=3, color=COND_COLORS_M2[cond], label=cond)
        ax.axhline(0, color='k', lw=1)
        ax.set_ylabel(lab, fontsize=12)
    n = tab.groupby('group').n_runs.first()
    axes[-1].set_xticks(range(len(groups)))
    axes[-1].set_xticklabels([f'{g}\n(n={int(n.get(g, 0))})' for g in groups], rotation=45, ha='right', fontsize=11)
    axes[0].legend(ncol=4)
    axes[0].set_title(f'{title} (error bars: seed SD; bars with n < {LOW_N} left out)')
    fig.tight_layout()
    out.fig(fig, name)


def contribution_table(o):
    """Rate and share of rescued runs per baseline Critical reason, with the seed SD of the rate."""
    c = restored_contribution(o)
    sd = pd.concat([rates_m2(t, 'base_critical', 'restored', by='base_reason').assign(cond=k)[['cond', 'group', 'seed_sd']] for k, t in o.items()]).rename(columns={'group': 'base_reason', 'seed_sd': 'P(restored)_seed_sd'})
    return c.merge(sd, on=['cond', 'base_reason'], how='left')


def plot_contribution(c, o, out, name, title):
    """Left: rate per reason; right: share of all rescued runs per reason."""
    colors = {'silent': '#999999', 'PYR suppressed': '#D55E00', 'INH silent': '#CC79A7', 'inh. escape': '#56B4E9', 'ionic failure': '#0072B2'}
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    w, conds = 0.8 / len(o), list(o)
    for k, cond in enumerate(conds):
        x = c[c.cond == cond].set_index('base_reason').reindex(BASE_REASONS)
        v = x['P(restored)'].where(~x.low_n.astype(bool))
        axes[0].bar(np.arange(len(BASE_REASONS)) + (k - 1.5) * w, v, w, yerr=x['P(restored)_seed_sd'].where(v.notna()), capsize=3, color=COND_COLORS_M2[cond], label=cond)
    n = c[c.cond == conds[0]].set_index('base_reason').n_base.reindex(BASE_REASONS)
    axes[0].set_xticks(range(len(BASE_REASONS)))
    axes[0].set_xticklabels([f'{r}\n(n={n[r]})' for r in BASE_REASONS], rotation=30, ha='right')
    axes[0].set_ylabel('P(rescued from Critical | baseline reason)')
    axes[0].legend()
    bottom = np.zeros(len(conds))
    for r in BASE_REASONS:
        v = c[c.base_reason == r].set_index('cond').share_of_all_restored.reindex(conds).values
        axes[1].bar(conds, v, bottom=bottom, color=colors[r], label=r)
        bottom += v
    axes[1].set_ylabel('Share of all rescued runs')
    axes[1].legend(bbox_to_anchor=(1.01, 1), loc='upper left')
    fig.suptitle(f'{title} (error bars: seed SD; n < {LOW_N} left out)')
    fig.tight_layout()
    out.fig(fig, name)


def dbs_inh_by_arm(o):
    """Does DBS_INH's advantage for inh. escape and ionic failure hold in each arm? McNemar against DBS_both (target) and ACS_INH (modality); Holm over arms."""
    rows = []
    first = o['DBS_INH']
    for reason in ('inh. escape', 'ionic failure'):
        for other, effect in (('DBS_both', 'target'), ('ACS_INH', 'modality')):
            part = []
            for a in arm_list(first):
                m = (first.arm == a).values & first.base_critical.values & (first.base_reason == reason).values
                A, B = o['DBS_INH'].restored.values[m], o[other].restored.values[m]
                n10, n01 = int((A & ~B).sum()), int((~A & B).sum())
                part.append(dict(base_reason=reason, effect=effect, comparison=f'DBS_INH vs {other}', arm=a, n=int(m.sum()), rate_DBS_INH=A.mean() if m.sum() else np.nan, rate_other=B.mean() if m.sum() else np.nan,
                                 seed_sd_DBS_INH=seed_sd(first[m], 'restored'), seed_sd_other=seed_sd(o[other][m], 'restored'), DBS_INH_only=n10, other_only=n01,
                                 p=stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else np.nan, low_n=m.sum() < LOW_N))
            part = pd.DataFrame(part)
            part['p_Holm'] = holm(part.p)
            part['DBS_INH_higher'] = part.rate_DBS_INH > part.rate_other
            rows.append(part)
    return pd.concat(rows, ignore_index=True)


def plot_dbs_inh_by_arm(t, out, name):
    fig, axes = plt.subplots(2, 2, figsize=(17, 10), sharey=True)
    for i, reason in enumerate(('inh. escape', 'ionic failure')):
        for j, other in enumerate(('DBS_both', 'ACS_INH')):
            x = t[(t.base_reason == reason) & (t.comparison == f'DBS_INH vs {other}')].set_index('arm')
            pos = np.arange(len(x))
            a, b = x.rate_DBS_INH.where(~x.low_n), x.rate_other.where(~x.low_n)
            axes[i, j].bar(pos - 0.2, a, 0.4, yerr=x.seed_sd_DBS_INH.where(~x.low_n), capsize=3, color=COND_COLORS_M2['DBS_INH'], label='DBS_INH')
            axes[i, j].bar(pos + 0.2, b, 0.4, yerr=x.seed_sd_other.where(~x.low_n), capsize=3, color=COND_COLORS_M2[other], label=other)
            axes[i, j].set_xticks(pos)
            axes[i, j].set_xticklabels([f'{k}\n(n={n})' for k, n in zip(x.index, x.n)], rotation=30, ha='right', fontsize=11)
            axes[i, j].set_title(f'Baseline {reason}: DBS_INH vs {other}')
            axes[i, j].legend(ncol=2, loc='upper right')
            axes[i, j].set_ylim(0, 0.95)
    for ax in axes[:, 0]:
        ax.set_ylabel('P(rescued from Critical)')
    fig.suptitle(f'DBS_INH advantage per arm (error bars: seed SD; n < {LOW_N} left out)')
    fig.tight_layout()
    out.fig(fig, name)


def top_efficacy_pool(o, out):
    """KS (Part D settings): rescued vs not, harmed vs not, pooled; plus each arm's own top parameters."""
    rows = []
    for cond, t in o.items():
        params = PARAMS + ['amp', 'freq']
        for outcome, sub, col in (('rescued', t[t.base_critical], 'restored'), ('harmed', t[~t.base_critical], 'harmed')):
            s = sub.assign(k=pd.Categorical(np.where(sub[col], outcome, f'not {outcome}'), categories=[outcome, f'not {outcome}']))
            M1.CLASS_SETS['k'] = ([outcome, f'not {outcome}'], {})
            m = M1.mcf_ks(s, 'k', params=params)
            rows.append(m[m.k == outcome].drop(columns='k').assign(cond=cond, outcome=outcome).sort_values('KS_D', ascending=False))
    t = pd.concat(rows, ignore_index=True)
    out.table(t, 'F2_efficacy_KS', index=False)
    fig, axes = plt.subplots(2, 4, figsize=(20, 9), sharex=True)
    for i, oc in enumerate(('rescued', 'harmed')):
        for j, cond in enumerate(STIM_CONDITIONS_M2):
            x = t[(t.cond == cond) & (t.outcome == oc)].head(8).iloc[::-1]
            axes[i, j].barh([nice(p) if p not in ('amp', 'freq') else {'amp': 'Amplitude', 'freq': 'Frequency'}[p] for p in x.param], x.KS_D, color=COND_COLORS_M2[cond])
            axes[i, j].set_title(f'{cond}: {oc}', fontsize=14)
            axes[i, j].tick_params(axis='y', labelsize=12)
    for ax in axes[1]:
        ax.set_xlabel('KS D')
    fig.suptitle('Parameters separating rescued from not rescued (top) and harmed from not harmed (bottom), pooled over 7 arms')
    fig.tight_layout()
    out.fig(fig, 'F2_efficacy_KS')
    parts = []
    for f, a in ARMS.items():
        p = os.path.join(HERE, f, STIM_RESULTS_SUBDIR, f'{STIM_PREFIX}D6_top_efficacy_parameters.csv')
        if os.path.exists(p):
            parts.append(pd.read_csv(p).assign(arm=a))
    out.table(pd.concat(parts, ignore_index=True), 'F2_efficacy_top_by_arm', index=False)


def ko_within_reason(o):
    """Session 3 flag 4: rescue by Ko category within each baseline Critical reason, per condition. Crude and reason-standardized rows test the reason-mix explanation:
    standardized = each Ko category's within-reason rates weighted by the reason mix of all baseline Critical runs in that arm set (reasons with no runs in the category are dropped and the weights rescaled).
    OR and p are against Ko normal: Fisher within a reason and for crude rows, Cochran-Mantel-Haenszel across reasons for standardized rows; Holm within arm set x condition. Also on the Ko-varied arms alone, because Ko normal otherwise comes mostly from the Ko-fixed arms."""
    from statsmodels.stats.contingency_tables import StratifiedTable
    first = next(iter(o.values()))
    varied = first.groupby('arm').Ko_rest.nunique()
    rows = []
    for arm_set, arms in (('all 7 arms', list(varied.index)), ('Ko-varied arms', list(varied.index[varied > 1]))):
        for cond, t in o.items():
            x = t[t.arm.isin(arms) & t.base_critical]
            mix = x.base_reason.value_counts(normalize=True)
            part = []

            def row(reason, ko, g, rate, sd):
                part.append(dict(arm_set=arm_set, cond=cond, base_reason=reason, ko_cat=ko, n=len(g), n_rescued=int(g.restored.sum()), rate=rate, seed_sd=sd, low_n=len(g) < LOW_N))

            def standardized(g):
                r = g.groupby('base_reason').restored.mean()
                return (r * mix.reindex(r.index)).sum() / mix.reindex(r.index).sum() if len(g) else np.nan

            def table_2x2(a, b):
                return [[int(a.restored.sum()), int((~a.restored).sum())], [int(b.restored.sum()), int((~b.restored).sum())]]

            for ko in ('low', 'normal', 'high'):
                g = x[x.ko_cat == ko]
                for reason in BASE_REASONS:
                    y = g[g.base_reason == reason]
                    row(reason, ko, y, y.restored.mean() if len(y) else np.nan, seed_sd(y, 'restored'))
                row('all reasons, crude', ko, g, g.restored.mean() if len(g) else np.nan, seed_sd(g, 'restored'))
                row('all reasons, standardized to reason mix', ko, g, standardized(g), g.groupby(SEED_COL).apply(standardized).std() if len(g) else np.nan)
            part = pd.DataFrame(part)
            normal = x[x.ko_cat == 'normal']
            for i, r in part[part.ko_cat != 'normal'].iterrows():
                g = x[x.ko_cat == r.ko_cat]
                if r.base_reason.endswith('standardized to reason mix'):
                    tabs = [np.array(table_2x2(g[g.base_reason == q], normal[normal.base_reason == q])) for q in BASE_REASONS]
                    st = StratifiedTable([k for k in tabs if k.sum(1).min() > 0])
                    part.loc[i, ['OR_vs_normal', 'p_vs_normal']] = st.oddsratio_pooled, st.test_null_odds().pvalue
                else:
                    a, b = (g, normal) if r.base_reason.endswith('crude') else (g[g.base_reason == r.base_reason], normal[normal.base_reason == r.base_reason])
                    if len(a) and len(b):
                        part.loc[i, ['OR_vs_normal', 'p_vs_normal']] = stats.fisher_exact(table_2x2(a, b))
            ok = part.get('p_vs_normal', pd.Series(dtype=float)).notna()
            part.loc[ok, 'p_Holm'] = holm(part.loc[ok, 'p_vs_normal'])
            rows.append(part)
    return pd.concat(rows, ignore_index=True)


def run_F2_tables_m2(log=print):
    """F.2: rates and net by arm and pooled; lead results; stressor splits; paired tests; DBS_INH per arm; efficacy KS."""
    out = pool_out()
    out.text(GLUTAMATE_NOTE, 'glutamate_note')
    o = pool_outcomes()
    arms = arm_list(o['ACS_both'])
    # rates and net, by arm and pooled
    tab = with_pooled(o, 'arm')
    out.table(tab, 'F2_rescue_harm_net_by_arm', index=False)
    plot_strat(tab, arms + ['pooled'], out, 'F2_rescue_harm_net_by_arm', 'Rescue, harm and net by arm and pooled')
    rates = rates_per_condition(o)
    out.table(rates, 'F2_rates_pooled', index=False)
    plot_rates_per_condition(rates, out, 'F2_rates_pooled', 'Pooled over 7 arms: rescued from Critical and harmed')
    out.table(net_effect(o), 'F2_net_effect_pooled', index=False)
    out.table(pd.concat([rates_per_condition({c: t[t.arm == a] for c, t in o.items()}).assign(arm=a) for a in arms], ignore_index=True), 'F2_rates_by_arm', index=False)
    trans = []
    for cond, t in o.items():
        counts, share, sd = M1.transition_matrices(t)
        trans += [{'cond': cond, 'base_phase': b, 'stim_phase': s, 'n': counts.loc[b, s], 'row_share': share.loc[b, s], 'row_share_seed_sd': sd.loc[b, s]} for b in PHASE_ORDER for s in PHASE_ORDER]
    out.table(pd.DataFrame(trans), 'F2_transition_matrices', index=False)
    log('F2 rates')
    # lead (a): baseline Critical reason
    c = contribution_table(o)
    out.table(c, 'F2_rescued_by_reason', index=False)
    plot_contribution(c, o, out, 'F2_rescued_by_reason', 'Rescue by baseline Critical reason, pooled over 7 arms')
    out.table(pd.concat([contribution_table({k: t[t.arm == a] for k, t in o.items()}).assign(arm=a) for a in arms], ignore_index=True), 'F2_rescued_by_reason_by_arm', index=False)
    out.table(ko_within_reason(o), 'F2_rescued_by_ko_within_reason', index=False)
    # lead (b): core
    core = {k: t[t.core] for k, t in o.items()}
    tc = with_pooled(core, 'arm')
    out.table(tc, 'F2_core_rescue_harm_net_by_arm', index=False)
    plot_strat(tc, arms + ['pooled'], out, 'F2_core_rescue_harm_net_by_arm', f'Core (score ≥ {CORE_MIN_SCORE}): rescue, harm and net')
    cc = contribution_table(core)
    out.table(cc, 'F2_core_rescued_by_reason', index=False)
    plot_contribution(cc, core, out, 'F2_core_rescued_by_reason', f'Core (score ≥ {CORE_MIN_SCORE}): rescue by baseline Critical reason')
    out.table(rates_per_condition(core), 'F2_core_rates_pooled', index=False)
    log('F2 lead')
    # stressor splits, global and core
    for tag, x in (('', o), ('core_', core)):
        for by, name, order in (('stressor_combo', 'stressor_category', COMBO_ORDER), ('n_abnormal_stressors', 'n_abnormal', [0, 1, 2, 3])):
            t = strat_outcomes(x, by)
            out.table(t, f'F2_{tag}by_{name}', index=False)
            lab = ('Core: ' if tag else 'Pooled: ') + name.replace('_', ' ')
            plot_strat(t, [g for g in order if g in set(t.group)], out, f'F2_{tag}by_{name}', lab)
    log('F2 stressor splits')
    # paired tests
    first = o['ACS_both']
    Qr, Pr = paired_tests(o, 'restored', first.base_critical.values, 'base_reason')
    Qh, Ph = paired_tests(o, 'harmed', ~first.base_critical.values, 'base_phase')
    out.table(Qr, 'F2_cochran_Q_rescued', index=False)
    out.table(Pr, 'F2_mcnemar_rescued', index=False)
    out.table(Qh, 'F2_cochran_Q_harmed', index=False)
    out.table(Ph, 'F2_mcnemar_harmed', index=False)
    t = dbs_inh_by_arm(o)
    out.table(t, 'F2_DBS_INH_advantage_by_arm', index=False)
    plot_dbs_inh_by_arm(t, out, 'F2_DBS_INH_advantage_by_arm')
    log('F2 paired')
    top_efficacy_pool(o, out)
    log('F2 efficacy')


def run_F2_ek_check_m2(log=print):
    """F.2 report-only: INH-only conditions, Spearman of Δ PYR rate with Δ EK drift (PYR) and (INH), by Critical reason, rescued vs not. One table."""
    out = pool_out()
    o = pool_outcomes(['ACS_INH', 'DBS_INH'])
    cols = [SEED_COL, 'run_id', 'firing_rate_pyr1', 'EK_drift_pyr1_mean', 'EK_drift_pyr2_mean']
    rows = []
    for cond, t in o.items():
        parts = []
        for folder, arm in ARMS.items():
            if arm not in set(t.arm):
                continue
            read = lambda c: pd.read_csv(csv_path(os.path.join(HERE, folder), c), usecols=cols).sort_values([SEED_COL, 'run_id']).reset_index(drop=True)
            b, s = read(0), read(STIM_CONDITIONS_M2[cond]['choice'])
            parts.append(pd.DataFrame({'arm': arm, SEED_COL: b[SEED_COL], 'run_id': b.run_id, 'dPYR': (s.firing_rate_pyr1 - b.firing_rate_pyr1) * FR_SCALE,
                                       'dEK_PYR': s.EK_drift_pyr1_mean - b.EK_drift_pyr1_mean, 'dEK_INH': s.EK_drift_pyr2_mean - b.EK_drift_pyr2_mean}))
        d = t.merge(pd.concat(parts), on=['arm', SEED_COL, 'run_id'])
        d = d[d.base_critical]
        for reason in ['all baseline Critical'] + BASE_REASONS:
            x = d if reason.startswith('all') else d[d.base_reason == reason]
            for group, g in (('rescued', x[x.restored]), ('not rescued', x[~x.restored])):
                r = {'cond': cond, 'base_reason': reason, 'group': group, 'n': len(g), 'median dPYR (Hz)': g.dPYR.median(), 'median dEK_drift PYR': g.dEK_PYR.median(), 'median dEK_drift INH': g.dEK_INH.median(), 'low_n': len(g) < LOW_N}
                for name, col in (('PYR', 'dEK_PYR'), ('INH', 'dEK_INH')):
                    ok = g[['dPYR', col]].dropna()
                    rho, p = stats.spearmanr(ok.dPYR, ok[col]) if len(ok) >= 3 and ok.dPYR.nunique() > 1 and ok[col].nunique() > 1 else (np.nan, np.nan)
                    r[f'Spearman dPYR vs dEK_drift {name}'], r[f'p {name}'] = rho, p
                rows.append(r)
    out.table(pd.DataFrame(rows), 'F2_EK_drift_check_INH_only', index=False)
    log('F2 EK check')


def highest_evaluable(o):
    """Highest evaluable P(rescued) per condition (window_row's cells): when only P(rescued) must have n >= MIN_CELL_N, and when both probabilities must."""
    rows = []
    for cond, t in o.items():
        for nbins in (MAP_BINS, MAP_BINS_CORE):
            bx, xl = M1._bins(t['freq'], nbins)
            by, yl = M1._bins(t['amp'], nbins)
            d = pd.DataFrame({'x': bx, 'y': by, 'r': t.restored.astype(float), 'h': t.harmed.astype(float)})
            grid = lambda s, col, f: s.groupby(['y', 'x'], observed=False)[col].agg(f).unstack().values
            c, nc = t.base_critical.values, ~t.base_critical.values
            for group, m in [('overall', np.ones(len(t), bool)), (f'core (score >= {CORE_MIN_SCORE})', t.core.values)] + [(f'reason = {r}', (t.base_reason == r).values) for r in BASE_REASONS]:
                rc = c & m
                hm = nc & m if not group.startswith('reason') else nc       # non-Critical runs have no reason: all non-Critical, as in therapeutic_windows
                P_r, n_r, P_h, n_h = grid(d[rc], 'r', 'mean'), grid(d[rc], 'r', 'size'), grid(d[hm], 'h', 'mean'), grid(d[hm], 'h', 'size')
                row = {'cond': cond, 'bins': f'{nbins}x{nbins}', 'group': group}
                for tag, ok in (('rescue n>=15', n_r >= M1.MIN_CELL_N), ('both n>=15', (n_r >= M1.MIN_CELL_N) & (n_h >= M1.MIN_CELL_N))):
                    row[f'evaluable cells ({tag})'] = int(ok.sum())
                    if ok.any():
                        i, j = np.unravel_index(np.where(ok, P_r, -1).argmax(), P_r.shape)
                        row.update({f'max P(restored) ({tag})': P_r[i, j], f'n ({tag})': int(n_r[i, j]), f'amp bin ({tag})': yl[i], f'freq bin ({tag})': xl[j],
                                    f'P(harmed) in cell ({tag})': P_h[i, j], f'n harm in cell ({tag})': int(n_h[i, j])})
                rows.append(row)
    return pd.DataFrame(rows)


def run_F2_maps_m2(log=print):
    """F.2: efficacy maps and therapeutic windows on pooled data (10x10, 5x5), core maps 5x5, highest evaluable P(rescued)."""
    out = pool_out()
    o = {cond: t.assign(rescued=t.restored) for cond, t in pool_outcomes().items()}     # M1.stim_grids reads 'rescued'
    freq_lab = lambda cond: 'Stimulation frequency (Hz)'
    for nb, fs in ((MAP_BINS, 7), (MAP_BINS_CORE, 11)):
        efficacy_maps(o, 'freq', out, f'F2_map_amp_x_freq_{nb}x{nb}', nb, freq_lab, fs)
        log(f'F2 map {nb}x{nb}')
    for drv in KEY_DRIVERS:
        efficacy_maps(o, drv, out, f'F2_map_amp_x_{drv}_{MAP_BINS}x{MAP_BINS}', MAP_BINS, nice(drv), 7)
        log(f'F2 map {drv}')
    core = {k: t[t.core] for k, t in o.items()}
    efficacy_maps(core, 'freq', out, f'F2_core_map_amp_x_freq_{MAP_BINS_CORE}x{MAP_BINS_CORE}', MAP_BINS_CORE, freq_lab, 11)
    log('F2 core map')
    out.table(therapeutic_windows(o), 'F2_therapeutic_windows', index=False)
    out.table(highest_evaluable(o), 'F2_highest_evaluable_P_rescued', index=False)
    log('F2 windows')


# ---------------------------------------------------------------- F.3 cross-motif (Motif 1's saved outputs, read-only)
def combo_from_cats(df):
    """stressor_combo from the saved categories (same logic as tag_stressors_m2)."""
    glu, kol, koh, atpl = df.glu_cat != 'normal', df.ko_cat == 'low', df.ko_cat == 'high', df.atp_cat == 'low'
    kon, atpn, glun = df.ko_cat == 'normal', ~atpl, ~glu
    return np.select([df.n_abnormal_stressors == 0, glu & kon & atpn, kol & glun & atpn, koh & glun & atpn, atpl & glun & kon,
                      koh & glu & atpn, kol & glu & atpn, koh & atpl & glun, kol & atpl & glun, glu & atpl & kon, glu & ~kon & atpl],
                     ['floor (all physiological)'] + STRESSOR_COMBOS, 'other')


def motif1_outcomes(cond):
    cols = [SEED_COL, 'run_id', 'glu_cat', 'ko_cat', 'atp_cat', 'n_abnormal_stressors', 'physio_score', 'score_group', 'base_phase', 'base_reason', 'stim_phase', 'base_critical', 'rescued', 'harmed', 'reached_normal']
    parts = [pd.read_csv(os.path.join(MOTIF1_DIR, f, MOTIF1_STIM_SUBDIR, f'{f}_stim_K_outcomes_{cond}.csv'), usecols=cols).assign(arm=f) for f in MOTIF1_FOLDERS]
    t = pd.concat(parts, ignore_index=True)
    t['stressor_combo'] = combo_from_cats(t)
    return t.rename(columns={'rescued': 'restored'})


def motif_trend_rows(name, t, by):
    rows = []
    for g, x in t.groupby(by):
        c, nc = x[x.base_critical], x[~x.base_critical]
        rows.append({'series': name, 'by': by, 'group': g, 'n_baseline_Critical': len(c), 'P(restored)': c.restored.mean() if len(c) else np.nan, 'restored_seed_sd': seed_sd(c, 'restored'),
                     'n_baseline_nonCritical': len(nc), 'P(harmed)': nc.harmed.mean() if len(nc) else np.nan, 'harmed_seed_sd': seed_sd(nc, 'harmed'),
                     'low_n_restored': len(c) < LOW_N, 'low_n_harmed': len(nc) < LOW_N})
    r = pd.DataFrame(rows)
    floor = r[r.group == (0 if by == 'n_abnormal_stressors' else 'floor (all physiological)')].iloc[0]
    r['rescued_minus_own_floor_pts'] = 100 * (r['P(restored)'] - floor['P(restored)'])
    r['harmed_minus_own_floor_pts'] = 100 * (r['P(harmed)'] - floor['P(harmed)'])
    return r


def plot_cross_motif(tab, groups, xlabels, out, name, xlabel, title):
    caption = 'Phase rules differ between motifs: compare trends, not levels. ACS / DBS applied to both cells in both motifs (closest match). Hollow marker: n < 15.'
    categorical = isinstance(groups[0], str)        # stressor categories have no order: no connecting lines
    fig, axes = plt.subplots(2, 1, figsize=(max(10, 1.3 * len(groups) + 3), 11), sharex=True)
    for ax, (col, sd, low, lab) in zip(axes, [('P(restored)', 'restored_seed_sd', 'low_n_restored', 'P(rescued from Critical | baseline Critical)'), ('P(harmed)', 'harmed_seed_sd', 'low_n_harmed', 'P(harmed | baseline non-Critical)')]):
        for s, st in MOTIF_STYLES.items():
            x = tab[tab.series == s].set_index('group').reindex(groups)
            k = list(MOTIF_STYLES).index(s)
            pos = np.arange(len(groups)) + (k - 1.5) * 0.06
            y, e = x[col].values, x[sd].values
            ax.errorbar(pos, y, yerr=[np.minimum(e, y), np.minimum(e, 1 - y)], capsize=3, lw=2, label=s, **(dict(st, ls='none') if categorical else st))   # bars stay within 0-1
            bad = x[low].fillna(True).astype(bool).values
            ax.plot(pos[bad], x[col].values[bad], st['marker'], mfc='white', mec=st['color'], ls='none')
        ax.set_ylabel(lab, fontsize=12)
        ax.set_ylim(0, None)
    axes[0].legend(ncol=2)
    axes[-1].set_xticks(range(len(groups)))
    axes[-1].set_xticklabels(xlabels, rotation=45 if len(groups) > 4 else 0, ha='right' if len(groups) > 4 else 'center', fontsize=11)
    axes[-1].set_xlabel(xlabel)
    axes[0].set_title(f'{title} (error bars: seed SD)')
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.5, 0.012, caption, ha='center', fontsize=12, style='italic')
    out.fig(fig, name)


MOTIF_DEFINITIONS = """Motif 1 vs Motif 2: what was checked before comparing (F.3)
Motif 1 outcomes: <arm>/motif1_stim_results/<arm>_stim_K_outcomes_<ACS|DBS>.csv, 7 arms (Glu_ATP_Ko = the re-run with corrected DBS, not old_DBS_indexbug/).
Definitions: lhs_analysis.stim_outcomes: rescued = base_critical & stim_phase != Critical; harmed = ~base_critical & stim_phase == Critical. Motif 2's primary (restored / harmed in stim_outcomes_m2) is the same expression, so 'rescued from Critical' means the same in both motifs.
How stimulation was applied: motif1_lhs_settings.py: choice 0 baseline, 1 ACS, 2 DBS, on the same parameter sets; the other pair = 0; the same ranges for dose (amp 0.5-9 uA/cm2, freq 0.6-150 Hz).
Model code on this Mac (paper1_codes_NOTS/Main_code_NOTS/motif1_final2.py, motif2_final2.py, March 2025; the LHS drivers are not here): Iext enters both cells in Motif 1 (Vs and Vpost, no target switch). In Motif 2 Iext is multiplied by stim_Vs / stim_Vpost. Same VE_sin and dbs expressions in both.
So Motif 1 ACS / DBS correspond to Motif 2 ACS_both / DBS_both. Motif 1 has no target-only conditions.
Differences that remain: phase rules and references differ (Motif 1: PLV angle, I_syn, entrainment rules; Motif 2: R band and six ionic measures); the synapse differs (Motif 1 excitatory, Motif 2 GABA_A); baseline ATP constant 25 uM (Motif 1) vs 20 uM (Motif 2); Motif 1's core score uses forward_syn_weight 6-12, Motif 2's 5-20; both motifs' core = score >= 3 of 6. Compare trends, not levels.
""" + (f"Stressor ranges (2026-11-25): Motif 1 Ko normal {M1.KO_NORMAL[0]:g}-{M1.KO_NORMAL[1]:g} mM, ATP >= {M1.ATP_LOW:g} uM; "
       f"Motif 2 Ko normal {KO_NORMAL[0]:g}-{KO_NORMAL[1]:g} mM, ATP >= {ATP_NORMAL[0]:g} uM; glutamate < {GLU_PHYSIO_MAX:g} mM in both. "
       f"Frozen phase references: Motif 1 {M1.PHASE_REFERENCE['n_runs']} runs, Motif 2 {PHASE_REFERENCE['n_runs']} runs.")


def run_F3_cross_motif_m2(log=print):
    """F.3: rescue and harm vs n_abnormal_stressors and stressor category, Motif 1 vs Motif 2; Motif 1 floor check."""
    out = pool_out()
    out.text(MOTIF_DEFINITIONS, 'F3_motif_definitions')
    o = pool_outcomes(['ACS_both', 'DBS_both'])
    m1 = {c: motif1_outcomes(c) for c in ('ACS', 'DBS')}
    series = {'Motif 1 ACS': m1['ACS'], 'Motif 1 DBS': m1['DBS'], 'Motif 2 ACS_both': o['ACS_both'], 'Motif 2 DBS_both': o['DBS_both']}
    # same numbers as Motif 1's own cross-arm table?
    saved = pd.read_csv(os.path.join(MOTIF1_DIR, 'cross_arm_results', 'cross_arm_a_rescue_vs_n_abnormal_stressors.csv'))
    mine = pd.concat([m1[c][m1[c].base_critical].groupby('n_abnormal_stressors').restored.agg(['size', 'mean']).reset_index().assign(cond=c) for c in m1])
    chk = saved.merge(mine, on=['cond', 'n_abnormal_stressors'])
    out.table(chk.assign(agree=(chk.n == chk['size']) & np.isclose(chk.rate, chk['mean'])), 'F3_check_against_motif1_cross_arm', index=False)
    t1 = pd.concat([motif_trend_rows(s, t, 'n_abnormal_stressors') for s, t in series.items()], ignore_index=True)
    t2 = pd.concat([motif_trend_rows(s, t, 'stressor_combo') for s, t in series.items()], ignore_index=True)
    out.table(t1, 'F3_cross_motif_by_n_abnormal', index=False)
    out.table(t2, 'F3_cross_motif_by_stressor_category', index=False)
    plot_cross_motif(t1, [0, 1, 2, 3], ['0', '1', '2', '3'], out, 'F3_fig1_cross_motif_by_n_abnormal', 'Number of abnormal stressors', 'Rescue and harm vs stressor load, Motif 1 vs Motif 2')
    combos = [c for c in COMBO_ORDER if c in set(t2.group)]
    plot_cross_motif(t2, combos, combos, out, 'F3_fig2_cross_motif_by_stressor_category', 'Stressor category', 'Rescue and harm by stressor category, Motif 1 vs Motif 2')
    log('F3 figures')
    # Motif 1 floor check from its saved phase labels
    lab = []
    for f in MOTIF1_FOLDERS:
        x = pd.read_csv(os.path.join(MOTIF1_DIR, f, MOTIF1_BASE_SUBDIR, f'{f}_baseline_step5_phase_labels.csv'), usecols=[SEED_COL, 'run_id', 'physio_score', 'phase', 'phase_reason']).assign(arm=f)
        lab.append(x)
    lab = pd.concat(lab, ignore_index=True)
    a = m1['ACS'][['arm', SEED_COL, 'run_id', 'glu_cat', 'ko_cat', 'atp_cat', 'n_abnormal_stressors', 'stressor_combo', 'base_phase']]
    b1 = lab.merge(a, on=['arm', SEED_COL, 'run_id'], how='left')
    n_diff = int((b1.phase != b1.base_phase).sum())
    b1['is_critical'], b1['core'] = b1.phase == 'Critical', b1.physio_score >= MOTIF1_CORE_MIN_SCORE
    b2 = baseline_view(o)
    fl = []
    for motif, x, cut in (('Motif 1', b1, MOTIF1_CORE_MIN_SCORE), ('Motif 2', b2, CORE_MIN_SCORE)):
        for region, y in (('global', x), (f'core (score >= {cut})', x[x.core])):
            g = y[y.n_abnormal_stressors == 0]
            s = g.groupby(SEED_COL).is_critical.mean()
            fl.append(dict(motif=motif, region=region, n=len(g), floor_Critical=g.is_critical.mean(), seed_min=s.min(), seed_max=s.max(), Subcritical=(g.phase == 'Subcritical').mean(),
                           Normal=(g.phase == 'Normal').mean(), low_n=len(g) < LOW_N, labels_differing_from_outcome_tables=n_diff if motif == 'Motif 1' else np.nan))
    fl = pd.DataFrame(fl)
    out.table(fl, 'F3_floor_check', index=False)
    if fl[fl.motif == 'Motif 1'].floor_Critical.max() > FLOOR_CHECK_MOTIF1:
        reasons = sorted(b1[b1.phase == 'Critical'].phase_reason.unique())
        out.table(floor_excess_pool(b1, reasons), 'F3_motif1_floor_and_stressor_excess', index=False)
    log('F3 floor')


# ---------------------------------------------------------------- F.4 supplementary: data-derived functional region
def run_F4_c1_m2(log=print):
    """F.4: floor and Critical / Normal shares, data-derived functional region vs global, pooled; frozen primary phase labels, no primary result changes."""
    out = pool_out()
    b = baseline_view(pool_outcomes(['ACS_both']))
    b['score_C1'] = pd.DataFrame({p: b[p].between(*r) for p, r in C1_PHYSIO.items()}).sum(1)
    b['core_C1'] = b.score_C1 >= C1_MIN_SCORE
    rows = []
    for region, x in (('global', b), (f'{C1_LABEL}: score >= {C1_MIN_SCORE}', b[b.core_C1])):
        for what, g in (('all runs', x), ('floor (all physiological)', x[x.n_abnormal_stressors == 0])):
            s = g.groupby(SEED_COL).is_critical.mean()
            rows.append(dict(region=region, runs=what, seed_min=s.min(), seed_max=s.max(), **phase_row(g, BASE_REASONS)))
    t = pd.DataFrame(rows)
    out.table(t, 'F4_data_derived_region', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, what in zip(axes, ('all runs', 'floor (all physiological)')):
        s = t[t.runs == what].reset_index(drop=True)
        pos, w = np.arange(len(PHASE_ORDER)), 0.38
        for k, (r, c, lab) in enumerate(zip(s.itertuples(), ('#0072B2', '#E69F00'), ('global', C1_LABEL))):
            vals = [s.loc[k, p] for p in PHASE_ORDER]
            sds = [s.loc[k, f'{p}_seed_sd'] for p in PHASE_ORDER]
            ax.bar(pos + (k - 0.5) * w, vals, w, yerr=sds, capsize=4, color=c, label=f'{lab} (n={s.loc[k, "n"]})')
        ax.set_xticks(pos)
        ax.set_xticklabels(PHASE_ORDER)
        ax.set_title(what)
        ax.legend(fontsize=11, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    axes[0].set_ylabel('Share of runs (error bars: seed SD)')
    fig.suptitle(f'{C1_LABEL}: pooled over 7 arms, frozen primary phase labels')
    fig.tight_layout()
    out.fig(fig, 'F4_data_derived_region')
    log('F4')


# ---------------------------------------------------------------- category axis order (Session 6)
_plot_rates_by_m1 = M1.plot_rates_by
AXIS_ORDERS = {'score_group': SCORE_GROUPS, 'glu_cat': STRESSOR_CATEGORIES['glu_cat'][1], 'ko_cat': STRESSOR_CATEGORIES['ko_cat'][1], 'atp_cat': STRESSOR_CATEGORIES['atp_cat'][1],
               'n_abnormal_stressors': ['0', '1', '2', '3'], 'stressor_combo': COMBO_ORDER}


def axis_order(tables, name):
    """Groups present in the tables, in logical order for a known split (None for any other figure). Absent groups get no empty slot; an unlisted group goes last."""
    known = next((v for k, v in AXIS_ORDERS.items() if name.endswith(f'by_{k}')), None)
    if known is None:
        return None
    present = list(dict.fromkeys(g for t in tables.values() for g in t.group))
    return [g for k in known for g in present if str(g) == k] + [g for g in present if str(g) not in known]


def plot_rates_by_m2(tables, out, name, title, ylabel, order=None):
    """Motif 1 plot_rates_by plots groups in table-row order; for the category splits use the logical order instead. Motif 1's file is unchanged."""
    return _plot_rates_by_m1(tables, out, name, title, ylabel, order=order if order is not None else axis_order(tables, name))


M1.plot_rates_by = plot_rates_by_m2
