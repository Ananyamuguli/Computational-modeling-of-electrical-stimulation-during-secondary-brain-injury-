"""Helper functions for the Motif 1 baseline (no-stim) LHS analysis, Steps 1-5.

Settings come from motif1_lhs_settings.py. Phase rules come from motif1_phase_analysis.py, which is
imported read-only: every phase label is produced by its classify_motif1(); only the reference (the
"normal behaviour" each run is compared with) is supplied here.

Main entry point: run_baseline_arm(arm_folder) runs Steps 1-5 on any arm.
"""
import os
import re
import sys
import glob
import inspect
import pickle as pkl
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from scipy import stats

try:
    from IPython.display import display
except ImportError:          # plain Python: print instead
    display = print

from motif1_lhs_settings import *

# ---------------------------------------------------------------- the phase file (read-only)
if DATA_CODES_V2 not in sys.path:
    sys.path.insert(0, DATA_CODES_V2)
import motif1_phase_analysis as PHASE_FILE

_SIG = inspect.signature(PHASE_FILE.classify_motif1).parameters
PHASE_RULE_DEFAULTS = {k: _SIG[k].default for k in ('tol', 'f_min', 'eps_lock', 'eps_ratio', 'r_fail', 'ratio_band')}
PHASE_TOL = PHASE_RULE_DEFAULTS['tol']          # the file's own tolerance


def phase_rules_text():
    """The phase rules as stated in the phase file, plus the defaults read from classify_motif1."""
    doc = PHASE_FILE.__doc__
    rules = doc[doc.index('1. Ratio-based phases'):doc.index('Control reference')].rstrip()
    return (rules + '\n\nDefaults read from motif1_phase_analysis.classify_motif1: '
            + ', '.join(f'{k}={v}' for k, v in PHASE_RULE_DEFAULTS.items())
            + '\nHomeostasis measures (classify_motif1 arguments): ' + ', '.join(PHASE_MEASURES)
            + '\nWith a reference, f1/f2 are excluded from H (file default); scale_k = tol x range(m_k).')


# ================================================================ labels, saving, small helpers
PARAM_UNITS = {p: '' for p in PARAMS}
PARAM_UNITS.update({'Ko_rest': 'mM', 'Extrasyn_glutamate': 'mM', 'ATP': 'µM', 'Nao_rest': 'mM', 'Nai_rest': 'mM',
                    'Ki_rest': 'mM', 'Cao_rest': 'mM', 'Cai_rest': 'mM', 'Cli_rest': 'mM', 'Clo_rest': 'mM'})
PRETTY = {p: (f'{p} ({u})' if u else p) for p, u in PARAM_UNITS.items()}
PRETTY.update({
    'Extrasyn_glutamate': 'Glutamate (mM)', 'ATP': 'ATP (µM)',
    'firing_rate_pyr1': 'Firing rate PYR1 (Hz)', 'firing_rate_pyr2': 'Firing rate PYR2 (Hz)',
    'log10_FR_ratio': 'log10(FR1 / FR2)', 'Isyn_glu': 'Isyn_glu (model units)',
    'Ena_drift_pyr1_mean': 'E_Na drift PYR1 (mV)', 'Ena_drift_pyr2_mean': 'E_Na drift PYR2 (mV)',
    'EK_drift_pyr1_mean': 'E_K drift PYR1 (mV)', 'EK_drift_pyr2_mean': 'E_K drift PYR2 (mV)',
    'ht_Na_inact_pyr1': 'Na inactivation h, PYR1', 'ht_Na_inact_pyr2': 'Na inactivation h, PYR2',
    'ple_val': 'PLV', 'max_coh_val': 'Max coherence', 'sin_ple_angle': 'sin(PLV angle)',
    'cos_ple_angle': 'cos(PLV angle)', 'ple_mean_angle': 'PLV angle (deg)'})
CAT_LABELS = {'glu_cat': {'normal': '<0.005', 'low-exposure': '0.005–0.1', 'high-exposure': '>0.1'},
              'ko_cat': {'low': f'<{KO_NORMAL[0]:g}', 'normal': f'{KO_NORMAL[0]:g}–{KO_NORMAL[1]:g}', 'high': f'>{KO_NORMAL[1]:g}'},
              'atp_cat': {'low': f'<{ATP_LOW:g}', 'normal': f'≥{ATP_LOW:g}'}}
CAT_UNITS = {'glu_cat': ('Glutamate', 'mM'), 'ko_cat': ('Ko_rest', 'mM'), 'atp_cat': ('ATP', 'µM')}
SHORT = {'silent': 'silent', 'near-silent': 'near-silent', '1:1 locked': '1:1 locked', 'intermediate': 'intermediate',
         'normal ratio': 'normal ratio', 'transmission failure': 'trans. failure',
         'Normal': 'Normal', 'Subcritical': 'Subcritical', 'Critical': 'Critical'}
PROFILE_OUTPUTS = ['firing_rate_pyr1', 'firing_rate_pyr2', 'log10_FR_ratio', 'Isyn_glu',
                   'Ena_drift_pyr1_mean', 'Ena_drift_pyr2_mean', 'ht_Na_inact_pyr1', 'ht_Na_inact_pyr2']
CLASS_SETS = {'regime': (REGIME_ORDER, REGIME_COLORS), 'regime_v2': (REGIME_V2_ORDER, REGIME_COLORS),
              'phase': (PHASE_ORDER, PHASE_COLORS)}


PRETTY.update({'Amp_ac': 'ACS amplitude (µA/cm²)', 'f_ac': 'ACS frequency (Hz)',
               'Amp_dbs': 'DBS amplitude (µA/cm²)', 'f_dbs': 'DBS frequency (Hz)'})
PARAM_UNITS.update({'Amp_ac': 'µA/cm²', 'f_ac': 'Hz', 'Amp_dbs': 'µA/cm²', 'f_dbs': 'Hz'})


def nice(col):
    if col.startswith('d_') and col[2:] in PRETTY:
        return 'Δ ' + PRETTY[col[2:]]
    return PRETTY.get(col, col)


def setup_style():
    plt.rcParams.update(RC_PARAMS)


class Output:
    """Where tables and figures go: <out_dir>/<prefix><name>.csv and <out_dir>/figs/<prefix><name>.png/.pdf"""

    def __init__(self, out_dir, prefix, show=True):
        self.dir, self.prefix, self.show = out_dir, prefix, show
        self.fig_dir = os.path.join(out_dir, 'figs')
        os.makedirs(self.fig_dir, exist_ok=True)

    def path(self, name, ext='csv'):
        return os.path.join(self.dir, f'{self.prefix}{name}.{ext}')

    def table(self, t, name, **kw):
        t.to_csv(self.path(name), **kw)

    def text(self, s, name):
        with open(self.path(name, 'txt'), 'w') as f:
            f.write(s + '\n')

    def fig(self, fig, name):
        for ext in ('png', 'pdf'):
            fig.savefig(os.path.join(self.fig_dir, f'{self.prefix}{name}.{ext}'), facecolor='white', transparent=False)
        plt.show() if self.show else plt.close(fig)

    def display(self, t):
        if self.show:
            display(t)


def bh_fdr(p):
    """Benjamini-Hochberg q-values (NaN-safe)."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = ok.sum()
    if m:
        pv = p[ok]
        order = np.argsort(pv)
        ranked = pv[order] * m / np.arange(1, m + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        qq = np.empty(m)
        qq[order] = np.clip(ranked, 0, 1)
        q[ok] = qq
    return q


def med_iqr(x):
    x = pd.Series(x).dropna()
    return f'{x.median():.3g} ({x.quantile(0.25):.3g}–{x.quantile(0.75):.3g})' if len(x) else 'NA'


def class_legend(fig, order, colors, **kw):
    fig.legend(handles=[Patch(color=colors[c], label=c) for c in order], frameon=False, **kw)


def stacked_bars(ax, share, xlabels, order, colors):
    """share: rows = groups, columns = classes (fractions)."""
    bottom = np.zeros(len(share))
    for c in order:
        v = share[c].values if c in share else np.zeros(len(share))
        ax.bar(range(len(share)), v, bottom=bottom, color=colors[c], width=0.8, edgecolor='white', lw=0.5)
        bottom += v
    ax.set_xticks(range(len(share)))
    ax.set_xticklabels(xlabels, rotation=45, ha='right')
    ax.set_ylim(0, 1)


# ================================================================ loading and preparing an arm
def slim_csv_path(arm_dir, cond='baseline'):
    """Pipeline table of one arm and condition (written next to the originals, never over them)."""
    arm = os.path.basename(os.path.abspath(arm_dir))
    if cond == 'baseline':
        return os.path.join(arm_dir, f'{arm}_allseeds_baseline_scalars.csv')
    return os.path.join(arm_dir, f"{arm}_allseeds_{STIM_CONDITIONS[cond]['csv_tag']}_scalars{PIPELINE_STIM_SUFFIX}.csv")


def source_csv_path(arm_dir, cond='baseline'):
    """The combined input file of one arm and condition (as provided)."""
    arm = os.path.basename(os.path.abspath(arm_dir))
    if cond == 'baseline':
        return os.path.join(arm_dir, f'{arm}_allseeds_baseline.csv')
    return os.path.join(arm_dir, f"{arm}_allseeds_{STIM_CONDITIONS[cond]['csv_tag']}_scalars.csv")


def _read_numeric(path, chunksize=500):
    """Numeric scalar columns of a CSV, read in chunks (trace columns and the index column are skipped)."""
    return pd.concat([ch.select_dtypes('number') for ch in
                      pd.read_csv(path, usecols=lambda c: c not in TRACE_COLS and not c.startswith('Unnamed'), chunksize=chunksize)],
                     ignore_index=True)


def _combine_seed_files(arm_dir, cond, n_seeds=5, chunksize=500):
    """Fallback: combine the per-seed files Seed<s>_<arm>[_AC|_DBS].csv, adding seed and run_id."""
    arm = os.path.basename(os.path.abspath(arm_dir))
    suffix = '' if cond == 'baseline' else '_' + STIM_CONDITIONS[cond]['seed_suffix']
    parts = []
    for s in range(1, n_seeds + 1):
        d = _read_numeric(os.path.join(arm_dir, f'Seed{s}_{arm}{suffix}.csv'), chunksize)
        d.insert(0, 'run_id', s * 10000 + np.arange(len(d)))
        d.insert(0, SEED_COL, s)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def _add_seed_run_id(d, runs_per_seed=1000):
    """Combined file without seed / run_id: rows are taken to be stacked seed by seed (as for Glu_ATP_Ko)."""
    if SEED_COL not in d:
        d.insert(0, SEED_COL, np.arange(len(d)) // runs_per_seed + 1)
    if 'run_id' not in d:
        d.insert(1, 'run_id', d[SEED_COL] * 10000 + d.groupby(SEED_COL).cumcount())
    return d


def prepare_tables(arm_dir, log=print):
    """Write the pipeline tables of an arm (baseline, ACS, DBS) if any is missing: numeric columns, seed / run_id, and
    Amp_ac, f_ac, Amp_dbs, f_dbs from the pickles' lhs_space, matched to rows by the model parameter values
    (values applied in each condition: baseline 0/0, ACS with DBS 0, DBS with ACS 0). Returns the match report or None."""
    conds = ['baseline'] + list(STIM_CONDITIONS)
    if all(os.path.exists(slim_csv_path(arm_dir, c)) and set(STIM_COLS) <= set(pd.read_csv(slim_csv_path(arm_dir, c), nrows=0).columns)
           for c in conds):
        return None
    raw = {}
    for c in conds:
        if c == 'baseline' and os.path.exists(slim_csv_path(arm_dir, c)):
            raw[c] = pd.read_csv(slim_csv_path(arm_dir, c))
            log(f'  {c}: read existing pipeline table {os.path.basename(slim_csv_path(arm_dir, c))}')
        elif os.path.exists(source_csv_path(arm_dir, c)):
            raw[c] = _add_seed_run_id(_read_numeric(source_csv_path(arm_dir, c)))
            log(f'  {c}: read {os.path.basename(source_csv_path(arm_dir, c))} ({len(raw[c])} rows)')
        else:
            raw[c] = _combine_seed_files(arm_dir, c)
            log(f'  {c}: combined file missing -> combined the per-seed files ({len(raw[c])} rows)')
        raw[c] = raw[c].rename(columns=COLUMN_ALIASES)
    base_for_match = raw['baseline'].assign(**{k: v for k, v in CONSTANT_STRESSORS.items() if k not in raw['baseline']})
    sp, report = match_pickle_rows(arm_dir, base_for_match)
    log('  pickle match by value: ' + ', '.join(f'seed {i}: {int(r.matched_by_value)}/{int(r.pickle_rows)}' for i, r in report.iterrows())
        + f' (max rel diff {report.max_rel_diff.max():.1e})')
    if report['unmatched'].sum() or report['duplicate_matches'].sum():
        raise RuntimeError(f'pickle rows could not all be matched to table rows by value:\n{report}')
    for c in conds:
        t = raw[c].drop(columns=[x for x in STIM_COLS if x in raw[c]])
        t = t.merge(sp, on=[SEED_COL, 'run_id'], how='left', validate='one_to_one')
        applied = {'baseline': [], 'ACS': ['Amp_ac', 'f_ac'], 'DBS': ['Amp_dbs', 'f_dbs']}[c]
        for x in STIM_COLS:
            if x not in applied:
                t[x] = 0.0          # this stimulation was off in this condition
        t.to_csv(slim_csv_path(arm_dir, c), index=False)
        log(f'  {c}: wrote {os.path.basename(slim_csv_path(arm_dir, c))}')
    return report


def load_arm(arm_dir, cond='baseline'):
    """Pipeline table of one arm and condition ('baseline', 'ACS' or 'DBS'), with seed and run_id; built by
    prepare_tables() if missing. Firing rates in Hz; stressors held constant in the arm are added at CONSTANT_STRESSORS."""
    arm = os.path.basename(os.path.abspath(arm_dir))
    slim = slim_csv_path(arm_dir, cond)
    if not os.path.exists(slim):
        prepare_tables(arm_dir)
    df = pd.read_csv(slim)
    df = df.drop(columns=[c for c in df.columns if c.startswith('Unnamed')]).rename(columns=COLUMN_ALIASES)
    for c in FR_COLS:
        df[c] = df[c] * FR_SCALE
    for s, v in CONSTANT_STRESSORS.items():
        if s not in df:
            df[s] = v
    df.attrs['arm'], df.attrs['cond'] = arm, cond
    df.attrs['constant_stressors'] = {s: CONSTANT_STRESSORS[s] for s in STRESSORS if df[s].nunique() == 1}
    return df


def add_derived(df):
    """Derived outputs + PLV placeholder rule + near-silent flag (see motif1_lhs_settings)."""
    df = df.copy()
    fr1, fr2 = df['firing_rate_pyr1'], df['firing_rate_pyr2']
    either_silent = (fr1 == 0) | (fr2 == 0)
    both = ~either_silent
    df['plv_undefined'] = both & ((df['ple_val'] == 0) | (df['max_coh_val'] == 0) | (np.minimum(fr1, fr2) <= MIN_FR_PLV_HZ))
    df.loc[either_silent | df['plv_undefined'], ['ple_val', 'ple_mean_angle', 'max_coh_val']] = np.nan
    with np.errstate(divide='ignore', invalid='ignore'):
        df['log10_FR_ratio'] = np.where(either_silent, np.nan, np.log10(fr1 / fr2.where(fr2 > 0)))
    ang = np.deg2rad(df['ple_mean_angle'])
    df['sin_ple_angle'], df['cos_ple_angle'] = np.sin(ang), np.cos(ang)
    df['near_silent'] = ((fr1 > 0) & (fr1 <= NEAR_SILENT_HZ)) | ((fr2 > 0) & (fr2 <= NEAR_SILENT_HZ))
    return df


def tag_regimes(df):
    """Ratio-based regime (Step 2) and the updated regime with a separate near-silent class (Part E)."""
    out = df.copy()
    fr1, fr2 = out['firing_rate_pyr1'], out['firing_rate_pyr2']
    R = (fr1 / fr2.where(fr2 > 0)).where(fr2 > 0, np.inf)
    regime = np.select([fr1 == 0, R <= R_LOCKED_MAX, (R >= R_NORMAL[0]) & (R <= R_NORMAL[1]), R > R_FAIL_MIN],
                       ['silent', '1:1 locked', 'normal ratio', 'transmission failure'], default='intermediate')
    out['R_ratio'] = R.where(fr1 > 0)
    out['regime'] = pd.Categorical(regime, categories=REGIME_ORDER)
    v2 = np.where((fr1 > 0) & out['near_silent'], 'near-silent', regime)
    out['regime_v2'] = pd.Categorical(v2, categories=REGIME_V2_ORDER)
    return out


def tag_stressors(df):
    """Stressor categories, the physiology score and the binary outcomes used in Part D."""
    out = df.copy()
    g, k, a = out['Extrasyn_glutamate'], out['Ko_rest'], out['ATP']
    out['glu_cat'] = pd.Categorical(np.select([g < GLU_PHYSIO_MAX, g <= GLU_LOW_EXPOSURE_MAX], ['normal', 'low-exposure'], 'high-exposure'),
                                    categories=STRESSOR_CATEGORIES['glu_cat'][1])
    out['ko_cat'] = pd.Categorical(np.select([k < KO_NORMAL[0], k <= KO_NORMAL[1]], ['low', 'normal'], 'high'),
                                   categories=STRESSOR_CATEGORIES['ko_cat'][1])
    out['atp_cat'] = pd.Categorical(np.where(a < ATP_LOW, 'low', 'normal'), categories=STRESSOR_CATEGORIES['atp_cat'][1])
    out['all_stressors_normal'] = (out.glu_cat == 'normal') & (out.ko_cat == 'normal') & (out.atp_cat == 'normal')
    out['n_abnormal_stressors'] = (out.glu_cat != 'normal').astype(int) + (out.ko_cat != 'normal') + (out.atp_cat != 'normal')
    in_range = pd.DataFrame({p: out[p].between(*r) for p, r in CORE_PHYSIO.items()})
    out['physio_score'] = in_range.sum(1)
    out['score_group'] = pd.Categorical(np.where(out.physio_score >= 3, '>=3', out.physio_score.astype(str)), categories=SCORE_GROUPS)
    R = out['R_ratio']
    out['normal_ratio'] = out.regime == 'normal ratio'
    out['not_critical_ratio'] = (out.firing_rate_pyr1 > 0) & (out.firing_rate_pyr2 > 0) & (R > R_LOCKED_MAX) & (R <= R_FAIL_MIN)
    return out


def prepare(df):
    return tag_stressors(tag_regimes(add_derived(df)))


def varying_stressor_cats(df):
    """Stressor-category columns whose stressor actually varies in this arm."""
    return [c for c, (s, _, _) in STRESSOR_CATEGORIES.items() if df[s].nunique() > 1]


# ================================================================ Step 1 - QC
def step1_qc(df, outputs, out, params=None):
    params = [p for p in (params or PARAMS) if df[p].nunique() > 1]
    res = {}
    nan_tab = df.groupby(SEED_COL)[params + outputs].apply(lambda g: g.isna().sum())
    nan_tab.insert(0, 'n_rows', df.groupby(SEED_COL).size())
    res['nan_per_seed'] = nan_tab.loc[:, (nan_tab != 0).any()]
    s1, s2 = df['firing_rate_pyr1'] == 0, df['firing_rate_pyr2'] == 0
    sil = pd.DataFrame({'pyr1_silent': s1, 'pyr2_silent': s2, 'both_silent': s1 & s2, 'either_silent': s1 | s2,
                        SEED_COL: df[SEED_COL]}).groupby(SEED_COL).sum()
    sil.loc['all'] = sil.sum()
    res['silent_per_seed'] = sil
    rows = []
    for name, mask in [('pyr1_silent', s1), ('either_silent', s1 | s2)]:
        for seed, g in [('pooled', df)] + list(df.groupby(SEED_COL)):
            m = mask.loc[g.index]
            if m.sum() < 5 or (~m).sum() < 5:
                continue
            for p in params:
                ks = stats.ks_2samp(g.loc[m, p], g.loc[~m, p])
                rows.append(dict(silent_def=name, seed=seed, param=p, n_silent=int(m.sum()), KS_D=ks.statistic, p=ks.pvalue,
                                 median_silent=g.loc[m, p].median(), median_active=g.loc[~m, p].median()))
    ks_tab = pd.DataFrame(rows)
    if len(ks_tab):
        ks_tab['q_BH'] = ks_tab.groupby(['silent_def', 'seed'])['p'].transform(bh_fdr)
    res['silent_KS'] = ks_tab
    rows = []
    for seed, g in df.groupby(SEED_COL):
        r = g[params].corr(method='spearman').abs().values
        np.fill_diagonal(r, 0)
        i, j = np.unravel_index(r.argmax(), r.shape)
        rows.append(dict(seed=seed, max_abs_spearman=r.max(), pair=f'{params[i]} - {params[j]}'))
    res['input_corr'] = pd.DataFrame(rows)
    for k, v in res.items():
        out.table(v, f'step1_{k}')
    return res


# ================================================================ Step 2 - look first
def binned_stats(x, y, n_bins=N_BINS):
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    bins = pd.qcut(x, n_bins, labels=False, duplicates='drop')
    g = pd.DataFrame({'x': x, 'y': y, 'b': bins}).groupby('b')
    ss_tot = ((y - y.mean()) ** 2).sum()
    ss_between = (g['y'].count() * (g['y'].mean() - y.mean()) ** 2).sum()
    return g['x'].median().values, g['y'].median().values, (ss_between / ss_tot if ss_tot > 0 else np.nan)


def monotonicity_table(df, outputs, params):
    rows = []
    for o in outputs:
        for p in params:
            x, y = df[p].values.astype(float), df[o].values.astype(float)
            ok = ~(np.isnan(x) | np.isnan(y))
            if ok.sum() < 50 or np.nanstd(y[ok]) == 0:
                continue
            rho = stats.spearmanr(x[ok], y[ok])[0]
            rows.append(dict(output=o, param=p, rho=rho, rho2=rho ** 2, eta2=binned_stats(x, y)[2]))
    t = pd.DataFrame(rows)
    t['rho2_over_eta2'] = t['rho2'] / t['eta2']
    t['non_monotonic'] = (t['eta2'] > MONO_MIN_ETA2) & (t['rho2_over_eta2'] < MONO_RATIO)
    return t


def step2_look(df, outputs, out, params=None):
    params = [p for p in (params or PARAMS) if df[p].nunique() > 1]
    nc = 4
    nr = int(np.ceil(len(outputs) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(5 * nc, 3.6 * nr))
    for ax, c in zip(axes.flat, outputs):
        x = df[c].dropna()
        ax.hist(x, bins=50, color='0.4')
        ax.set_title(f'{nice(c)}\n(n={len(x)})', fontsize=12)
    for ax in axes.flat[len(outputs):]:
        ax.axis('off')
    fig.tight_layout()
    out.fig(fig, 'step2_histograms')
    mono = monotonicity_table(df, outputs, params)
    out.table(mono, 'step2_monotonicity', index=False)
    for o in outputs:
        nc = 4
        nr = int(np.ceil(len(params) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.0 * nr), sharey=True)
        y = df[o].values.astype(float)
        for ax, p in zip(axes.flat, params):
            x = df[p].values.astype(float)
            ax.scatter(x, y, s=2, alpha=0.25, color='0.45', rasterized=True, lw=0)
            cx, my, _ = binned_stats(x, y)
            ax.plot(cx, my, color='#D55E00', lw=2)
            ax.set_xlabel(nice(p), fontsize=11)
            ax.tick_params(labelsize=10)
        for ax in axes.flat[len(params):]:
            ax.axis('off')
        fig.suptitle(f'{nice(o)} vs parameters (red = binned median)')
        fig.tight_layout()
        out.fig(fig, f'step2_scatter_{o}')
    return mono


# ================================================================ Step 3 - PRCC
_RNG = np.random.default_rng(0)


def prcc_core(X, y):
    R = np.column_stack([stats.rankdata(X, axis=0), stats.rankdata(y)])
    with np.errstate(invalid='ignore', divide='ignore'):
        C = np.corrcoef(R, rowvar=False)
    if not np.isfinite(C).all():
        return np.full(X.shape[1], np.nan)
    P = np.linalg.pinv(C)
    return -P[:-1, -1] / np.sqrt(P[:-1, :-1].diagonal() * P[-1, -1])


def srrc_r2(X, y):
    Rx, ry = stats.rankdata(X, axis=0), stats.rankdata(y)
    Rx = (Rx - Rx.mean(0)) / Rx.std(0)
    ry = (ry - ry.mean()) / ry.std()
    beta, *_ = np.linalg.lstsq(Rx, ry, rcond=None)
    return 1 - ((ry - Rx @ beta) ** 2).sum() / (ry ** 2).sum()


def prcc_one(sub, output, params, n_boot):
    d = sub[params + [output]].dropna()
    n, k = len(d), len(params)
    if n < MIN_N_PRCC or d[output].nunique() < 3:
        return None, n
    X, y = d[params].values, d[output].values
    r = prcc_core(X, y)
    dof = n - 2 - (k - 1)
    p = 2 * stats.t.sf(np.abs(r * np.sqrt(dof / np.clip(1 - r ** 2, 1e-12, None))), dof)
    boot = np.array([prcc_core(X[i], y[i]) for i in (_RNG.integers(0, n, n) for _ in range(n_boot))])
    res = pd.DataFrame({'param': params, 'PRCC': r, 'p': p, 'q_BH': bh_fdr(p),
                        'CI_low': np.nanpercentile(boot, 2.5, axis=0), 'CI_high': np.nanpercentile(boot, 97.5, axis=0),
                        'n': n, 'SRRC_R2': srrc_r2(X, y)})
    res['influential'] = (res['q_BH'] < FDR_ALPHA) & (res['PRCC'].abs() > PRCC_THRESH)
    return res, n


def step3_prcc(df, outputs, out, params=None, group_col='regime', suffix=''):
    params = [p for p in (params or PARAMS) if df[p].nunique() > 1]
    groups = [('pooled', 'all', df, N_BOOT)] + [('seed', s, g, N_BOOT_SUB) for s, g in df.groupby(SEED_COL)]
    if group_col and group_col in df:
        groups += [(group_col, str(r), g, N_BOOT_SUB) for r, g in df.groupby(group_col, observed=True)]
    tables, log = [], []
    for o in outputs:
        for kind, name, g, nb in groups:
            res, n_used = prcc_one(g, o, params, nb)
            log.append(dict(output=o, group=kind, name=name, n_total=len(g), n_used=n_used, n_dropped=len(g) - n_used, ran=res is not None))
            if res is not None:
                res.insert(0, 'name', name)
                res.insert(0, 'group', kind)
                res.insert(0, 'output', o)
                tables.append(res)
    prcc = pd.concat(tables, ignore_index=True)
    log = pd.DataFrame(log)
    pooled = prcc[prcc.group == 'pooled'].set_index(['output', 'param'])
    seeds = prcc[prcc.group == 'seed'].pivot_table(index=['output', 'param'], columns='name', values='PRCC')
    same = np.sign(seeds).eq(np.sign(pooled['PRCC']).reindex(seeds.index), axis=0).sum(1)
    big = (seeds.abs() > PRCC_THRESH).sum(1)
    cons = pd.DataFrame({'seed_mean': seeds.mean(1), 'seed_sd': seeds.std(1), 'seed_min': seeds.min(1), 'seed_max': seeds.max(1),
                         'n_same_sign': same, 'n_above_thresh': big})
    cons['seed_consistent'] = (same == seeds.notna().sum(1)) & (big >= SEED_CONSIST_MIN)
    summary = pooled.join(cons).reset_index().drop(columns=['group', 'name'])
    summary['influential_and_consistent'] = summary['influential'] & summary['seed_consistent']
    out.table(prcc, f'step3_prcc_all_groups{suffix}', index=False)
    out.table(summary, f'step3_prcc_pooled_summary{suffix}', index=False)
    out.table(log, f'step3_nan_drop_log{suffix}', index=False)
    out.table(prcc.groupby(['output', 'group', 'name'])[['n', 'SRRC_R2']].first().reset_index(), f'step3_srrc_r2{suffix}', index=False)
    return prcc, summary, log


def prcc_heatmap(summ, outputs, out, name, title, params=None):
    params = [p for p in (params or PARAMS) if p in set(summ.param)]
    outputs = [o for o in outputs if o in set(summ.output)]
    piv = lambda v: summ.pivot(index='param', columns='output', values=v).reindex(index=params, columns=outputs)
    M, I, S = piv('PRCC'), piv('influential').fillna(False), piv('seed_consistent').fillna(False)
    fig, ax = plt.subplots(figsize=(1.0 * len(outputs) + 5, 0.42 * len(params) + 2))
    im = ax.imshow(M.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
    for i in range(len(params)):
        for j in range(len(outputs)):
            if I.iat[i, j]:
                ax.text(j, i, '*', ha='center', va='center', fontsize=15, fontweight='bold')
                if S.iat[i, j]:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec='k', lw=2))
    ax.set_xticks(range(len(outputs)))
    ax.set_xticklabels([nice(o) for o in outputs], rotation=50, ha='right', fontsize=11)
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels([nice(p) for p in params], fontsize=11)
    fig.colorbar(im, ax=ax, label='Pooled PRCC', shrink=0.6)
    ax.set_title(title + f'\n* influential; box = also seed-consistent', fontsize=13)
    out.fig(fig, name)


# ================================================================ Step 4 helpers (generic: any class column)
def group_profile(df, groups, y):
    g = df.groupby(groups, observed=False)[y]
    return pd.DataFrame({'med': g.median(), 'q25': g.quantile(0.25), 'q75': g.quantile(0.75), 'n': g.count()})


def plot_profiles(df, groups, xlabels, outputs, xlabel, title, out, name, cut_x=None, cut_label=None):
    nr = int(np.ceil(len(outputs) / 4))
    fig, axes = plt.subplots(nr, 4, figsize=(20, 4.5 * nr), squeeze=False)
    x = np.arange(len(xlabels))
    for ax, y in zip(axes.flat, outputs):
        p = group_profile(df, groups, y)
        ax.fill_between(x, p.q25, p.q75, color='#0072B2', alpha=0.2, lw=0, label='IQR')
        ax.plot(x, p.med, 'o-', color='#0072B2', ms=5, label='median')
        if cut_x is not None:
            ax.axvline(cut_x, color='k', ls='--', lw=1.2, label=cut_label)
        ax.set_title(nice(y), fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, rotation=45, ha='right', fontsize=11)
    for ax in axes.flat[len(outputs):]:
        ax.axis('off')
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    axes[0, 0].legend(fontsize=11)
    fig.suptitle(title)
    fig.tight_layout()
    out.fig(fig, name)


def classify_shape(df, groups, names, y, flat_frac=0.2, step_frac=0.5, min_bins=6):
    """flat (masked/saturated) / step (threshold) / trend, from the binned medians."""
    med = group_profile(df, groups, y)['med'].values
    yy = df[y].dropna()
    iqr = yy.quantile(0.75) - yy.quantile(0.25)
    span = np.nanmax(med) - np.nanmin(med)
    jumps = np.diff(med)
    k = int(np.nanargmax(np.abs(jumps)))
    if len(med) < min_bins:
        shape, where = 'too few bins', ''
    elif iqr == 0 or span < flat_frac * iqr:
        shape, where = 'flat', ''
    elif abs(jumps[k]) >= step_frac * span:
        shape, where = 'step', f'between {names[k]} and {names[k + 1]}'
    else:
        shape, where = 'trend ' + ('up' if med[-1] > med[0] else 'down'), ''
    return dict(output=y, shape=shape, step_location=where, span_over_IQR=span / iqr if iqr else np.nan)


def compare_two(df, mask_a, mask_b, name_a, name_b, outputs, out, tag, cls_col='regime'):
    """Outputs: Mann-Whitney (BH). Classes: Fisher exact per class (BH) + chi-square on the full table."""
    order, _ = CLASS_SETS[cls_col]
    n_a, n_b = int(mask_a.sum()), int(mask_b.sum())
    rows = []
    for y in outputs:
        a, b = df.loc[mask_a, y].dropna(), df.loc[mask_b, y].dropna()
        rows.append({'output': nice(y), f'n {name_a}': len(a), f'median (IQR) {name_a}': med_iqr(a), f'n {name_b}': len(b),
                     f'median (IQR) {name_b}': med_iqr(b), 'MWU p': stats.mannwhitneyu(a, b).pvalue if min(len(a), len(b)) >= 3 else np.nan})
    res_out = pd.DataFrame(rows).set_index('output')
    res_out['q_BH'] = bh_fdr(res_out['MWU p'].values)
    tab = pd.DataFrame({name_a: df.loc[mask_a, cls_col].value_counts(), name_b: df.loc[mask_b, cls_col].value_counts()}).reindex(order).fillna(0).astype(int).T
    rows = []
    for c in order:
        t2 = [[tab.loc[name_a, c], n_a - tab.loc[name_a, c]], [tab.loc[name_b, c], n_b - tab.loc[name_b, c]]]
        odds, p = stats.fisher_exact(t2)
        rows.append({cls_col: c, f'share {name_a}': t2[0][0] / max(n_a, 1), f'share {name_b}': t2[1][0] / max(n_b, 1), 'odds_ratio': odds, 'fisher_p': p})
    res_cls = pd.DataFrame(rows).set_index(cls_col)
    res_cls['q_BH'] = bh_fdr(res_cls['fisher_p'].values)
    t = tab.loc[:, tab.sum() > 0]
    chi_p = stats.chi2_contingency(t.values)[1] if t.shape[1] > 1 else np.nan
    out.table(res_out, f'{tag}_outputs')
    out.table(res_cls, f'{tag}_{cls_col}')
    return res_out, res_cls, chi_p


def mcf_ks(df, cls_col, params=None):
    order, _ = CLASS_SETS[cls_col]
    params = [p for p in (params or PARAMS) if df[p].nunique() > 1]
    rows = []
    for c in order:
        inside = df[cls_col] == c
        if inside.sum() < 5 or (~inside).sum() < 5:
            continue
        for p in params:
            ks = stats.ks_2samp(df.loc[inside, p], df.loc[~inside, p])
            rows.append({cls_col: c, 'param': p, 'n_in': int(inside.sum()), 'KS_D': ks.statistic, 'p': ks.pvalue,
                         'median_in': df.loc[inside, p].median(), 'median_out': df.loc[~inside, p].median()})
    t = pd.DataFrame(rows)
    t['q_BH'] = bh_fdr(t['p'].values)
    return t


def plot_mcf(mcf, cls_col, out, name, title):
    order, _ = CLASS_SETS[cls_col]
    params = list(dict.fromkeys(mcf.param))
    rows = [c for c in order if c in set(mcf[cls_col])]
    D = mcf.pivot(index=cls_col, columns='param', values='KS_D').reindex(index=rows, columns=params)
    Q = mcf.pivot(index=cls_col, columns='param', values='q_BH').reindex(index=rows, columns=params)
    n_in = mcf.groupby(cls_col).n_in.first().reindex(rows)
    fig, ax = plt.subplots(figsize=(0.75 * len(params) + 2, 1.0 * len(rows) + 2.5))
    im = ax.imshow(D.values, cmap='viridis', vmin=0, aspect='auto')
    for i, j in zip(*np.where(Q.values < FDR_ALPHA)):
        ax.text(j, i, '*', ha='center', va='center', color='w' if D.values[i, j] < 0.4 else 'k', fontsize=14)
    ax.set_xticks(range(len(params)))
    ax.set_xticklabels([nice(p) for p in params], rotation=60, ha='right', fontsize=12)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f'{r} (n={n})' for r, n in n_in.items()])
    fig.colorbar(im, ax=ax, label='KS D (in vs out)', shrink=0.8)
    ax.set_title(f'{title} (* q < {FDR_ALPHA})')
    out.fig(fig, name)


# ---------------------------------------------------------------- classification trees
def make_tree(depth=TREE_DEPTH):
    from sklearn.tree import DecisionTreeClassifier
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_LEAF, class_weight='balanced', random_state=RANDOM_STATE)


def cv_acc(df, feats, cls_col, depth=TREE_DEPTH):
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    sc = cross_val_score(make_tree(depth), df[feats], df[cls_col].astype(str), cv=cv, scoring='balanced_accuracy')
    return sc.mean(), sc.std()


def raw_node_counts(tree, X, y):
    paths = tree.decision_path(X)
    classes = list(tree.classes_)
    yi = np.array([classes.index(v) for v in y])
    return np.column_stack([np.asarray(paths[yi == k].sum(0)).ravel() for k in range(len(classes))])


def tree_splits(tree, feats):
    t, rows = tree.tree_, []

    def walk(node, path):
        if t.children_left[node] == -1:
            return
        f = feats[t.feature[node]]
        rows.append(dict(path=path, depth=len(path) - 1, parameter=f, threshold=t.threshold[node],
                         units=PARAM_UNITS.get(f, ''), n_samples=int(t.n_node_samples[node])))
        walk(t.children_left[node], path + 'L')
        walk(t.children_right[node], path + 'R')

    walk(0, 'R')
    return pd.DataFrame(rows)


def tree_rules(tree, feats, raw):
    t, classes, rules = tree.tree_, list(tree.classes_), []

    def cond(f, op, thr):
        u = PARAM_UNITS.get(f, '')
        return f'{f} {op} {thr:.3g}' + (f' {u}' if u else '')

    def walk(i, conds):
        if t.children_left[i] == -1:
            k = int(np.argmax(t.value[i][0]))
            n = raw[i].sum()
            rules.append(f"IF {' AND '.join(conds)} THEN {classes[k]} (n = {int(n)}, {raw[i, k] / n:.0%} {classes[k]})")
            return
        f, thr = feats[t.feature[i]], t.threshold[i]
        walk(t.children_left[i], conds + [cond(f, '<=', thr)])
        walk(t.children_right[i], conds + [cond(f, '>', thr)])

    walk(0, [])
    return rules


def draw_tree(tree, feats, df, cls_col, title, out, name):
    """sklearn plot_tree; nodes recoloured by predicted class (paler = less pure) and relabelled with raw counts."""
    from sklearn.tree import plot_tree
    order, colors = CLASS_SETS[cls_col]
    t, classes = tree.tree_, list(tree.classes_)
    raw = raw_node_counts(tree, df[feats], df[cls_col].astype(str))
    fig, ax = plt.subplots(figsize=(22, 10) if tree.get_depth() >= 3 else (16, 8))
    anns = plot_tree(tree, feature_names=[nice(f) for f in feats], class_names=[SHORT.get(c, c) for c in classes],
                     filled=True, rounded=True, impurity=False, proportion=True, precision=2, fontsize=12, ax=ax)
    assert len(anns) == t.node_count
    for i, ann in enumerate(anns):
        if t.children_left[i] != -1:
            assert nice(feats[t.feature[i]]) in ann.get_text()       # annotation i belongs to node i
        w = t.value[i][0] / t.value[i][0].sum()
        k = int(np.argmax(w))
        cls = classes[k]
        purity = (w[k] - 1 / len(classes)) / (1 - 1 / len(classes))
        rgb = np.array(mcolors.to_rgb(colors[cls]))
        ann.get_bbox_patch().set_facecolor(1 - (1 - rgb) * (0.15 + 0.6 * purity))
        n_i = raw[i].sum()
        lines = [f'{nice(feats[t.feature[i]])} ≤ {t.threshold[i]:.3g}'] if t.children_left[i] != -1 else []
        lines += [f'n = {int(n_i)} ({n_i / len(df):.0%} of runs)', f'→ {SHORT.get(cls, cls)}', f'{raw[i, k] / n_i:.0%} {SHORT.get(cls, cls)}']
        ann.set_text('\n'.join(lines))
    # plot_tree draws the root box above the axes, so the title goes under the tree, next to the legend
    fig.text(0.5, 0.07, title, ha='center', fontsize=16)
    class_legend(fig, [c for c in order if c in classes], colors, loc='lower center', ncol=len(order), bbox_to_anchor=(0.5, 0.0))
    out.fig(fig, name)
    return raw


def tree_analysis(df, cls_col, out, tag, label, params=None):
    """Depth-3 and depth-2 trees on all parameters, permutation importance, reduced feature sets, seed stability."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import balanced_accuracy_score
    params = [p for p in (params or PARAMS) if df[p].nunique() > 1]
    stress = [s for s in STRESSORS if df[s].nunique() > 1]
    y = df[cls_col].astype(str)
    res = {}
    acc3 = cv_acc(df, params, cls_col)
    t3 = make_tree().fit(df[params], y)
    raw3 = draw_tree(t3, params, df, cls_col, f'{label} tree, all parameters (depth {TREE_DEPTH}); CV balanced accuracy = {acc3[0]:.2f}', out, f'{tag}_tree_full_depth3')
    res['splits'] = tree_splits(t3, params)
    out.table(res['splits'], f'{tag}_tree_full_splits', index=False)
    res['rules'] = tree_rules(t3, params, raw3)
    out.text(f'{label} tree, all parameters, depth {TREE_DEPTH}, min leaf {MIN_LEAF}, balanced classes\n'
             f'5-fold CV balanced accuracy = {acc3[0]:.3f}\nPercent = share of runs in the leaf that belong to the predicted class.\n\n'
             + '\n'.join(res['rules']), f'{tag}_tree_full_rules')
    acc2 = cv_acc(df, params, cls_col, depth=2)
    draw_tree(make_tree(2).fit(df[params], y), params, df, cls_col,
              f'{label} tree, all parameters (depth 2); CV balanced accuracy = {acc2[0]:.2f}', out, f'{tag}_tree_full_depth2')
    # permutation importance on held-out folds
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    imp = []
    for tr, te in cv.split(df[params], y):
        m = make_tree().fit(df[params].iloc[tr], y.iloc[tr])
        imp.append(permutation_importance(m, df[params].iloc[te], y.iloc[te], scoring='balanced_accuracy', n_repeats=10,
                                          random_state=RANDOM_STATE).importances_mean)
    imp = pd.DataFrame({'importance_mean': np.mean(imp, 0), 'importance_sd_over_folds': np.std(imp, 0)}, index=params).sort_values('importance_mean', ascending=False)
    out.table(imp, f'{tag}_tree_permutation_importance')
    top = imp.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([nice(p) for p in top.index], top.importance_mean, xerr=top.importance_sd_over_folds, color='#0072B2')
    ax.set_xlabel('Drop in balanced accuracy when permuted')
    ax.set_title(f'Permutation importance ({label} tree, depth {TREE_DEPTH})')
    out.fig(fig, f'{tag}_tree_permutation_importance')
    res['importance'] = imp
    # reduced feature sets
    acc_rows = [dict(features='all parameters', bal_acc_mean=acc3[0], bal_acc_sd=acc3[1])]
    for name, feats, short in [('stressors only', stress, 'stressors'), ('stressors + rho_max, Istim1, fws', stress + KEY_DRIVERS, 'stressors_drivers')]:
        if not feats:
            continue
        a = cv_acc(df, feats, cls_col)
        acc_rows.append(dict(features=name, bal_acc_mean=a[0], bal_acc_sd=a[1]))
        t = make_tree().fit(df[feats], y)
        raw = draw_tree(t, feats, df, cls_col, f'{label} tree on {name} (depth {TREE_DEPTH}); CV balanced accuracy = {a[0]:.2f}', out, f'{tag}_tree_{short}')
        out.table(tree_splits(t, feats), f'{tag}_tree_{short}_splits', index=False)
        out.text('\n'.join(tree_rules(t, feats, raw)), f'{tag}_tree_{short}_rules')
    acc_tab = pd.DataFrame(acc_rows)
    acc_tab.loc[len(acc_tab)] = dict(features='all parameters, depth 2', bal_acc_mean=acc2[0], bal_acc_sd=acc2[1])
    out.table(acc_tab, f'{tag}_tree_cv_accuracy', index=False)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    a = acc_tab.iloc[::-1]
    ax.barh(a.features, a.bal_acc_mean, xerr=a.bal_acc_sd, color='#0072B2')
    ax.axvline(1 / y.nunique(), color='k', ls='--', lw=1.2, label='chance')
    ax.set_xlim(0, 1)
    ax.set_xlabel('5-fold CV balanced accuracy')
    ax.legend(loc='lower right')
    ax.set_title(f'How well do the parameters predict the {label.lower()}?')
    out.fig(fig, f'{tag}_tree_accuracy_comparison')
    res['accuracy'] = acc_tab
    # seed stability
    rows, acc_seed = [], []
    for s, g in df.groupby(SEED_COL):
        t = make_tree().fit(g[params], g[cls_col].astype(str))
        sp = tree_splits(t, params)
        sp['seed'] = s
        rows.append(sp)
        other = df[df[SEED_COL] != s]
        acc_seed.append(dict(seed=s, bal_acc_on_other_seeds=balanced_accuracy_score(other[cls_col].astype(str), t.predict(other[params]))))
    seed_splits = pd.concat(rows, ignore_index=True)
    out.table(seed_splits, f'{tag}_tree_per_seed_splits', index=False)
    pooled_top = res['splits'][res['splits'].depth <= 1].set_index('path')
    top_seed = seed_splits[seed_splits.depth <= 1]
    agree = []
    for path in ['R', 'RL', 'RR']:
        t = top_seed[top_seed.path == path]
        ref = pooled_top.parameter.get(path, None)
        same = t[t.parameter == ref]
        agree.append(dict(path=path, pooled_param=ref, pooled_threshold=pooled_top.threshold.get(path, np.nan),
                          n_seeds_same_param=len(same), n_seeds=t.seed.nunique(), thr_min=same.threshold.min(), thr_max=same.threshold.max()))
    res['seed_agreement'] = pd.DataFrame(agree)
    res['seed_transfer'] = pd.DataFrame(acc_seed)
    out.table(res['seed_agreement'], f'{tag}_tree_top_split_agreement', index=False)
    out.table(res['seed_transfer'], f'{tag}_tree_seed_transfer_accuracy', index=False)
    return res


# ---------------------------------------------------------------- Part D: physiology score and stressor categories
def shares_by_category_and_score(df, cls_col, out, tag, label):
    order, colors = CLASS_SETS[cls_col]
    for cat in varying_stressor_cats(df):
        sname, unit = CAT_UNITS[cat]
        fig, axes = plt.subplots(1, 4, figsize=(18, 5.5), sharey=True)
        for ax, g in zip(axes, SCORE_GROUPS):
            sub = df[df.score_group == g]
            cats = df[cat].cat.categories
            share = pd.crosstab(sub[cat], sub[cls_col], normalize='index').reindex(index=cats, columns=order, fill_value=0)
            n = sub[cat].value_counts().reindex(cats)
            stacked_bars(ax, share, [f'{CAT_LABELS[cat][c]}\n(n={n[c]})' for c in cats], order, colors)
            ax.set_title(f'score {g}')
            ax.set_xlabel(f'{sname} ({unit})')
        axes[0].set_ylabel('Share of runs')
        fig.suptitle(f'{label} share by {sname} category, per physiology-score group', y=1.02)
        class_legend(fig, order, colors, loc='lower center', ncol=len(order), bbox_to_anchor=(0.5, -0.18))
        out.fig(fig, f'{tag}_shares_by_{cat}_and_score')


def tests_abnormal_vs_normal(df, cls_col, binaries, outputs, out, tag):
    """Each abnormal stressor category vs the normal one, within each score group (and overall)."""
    rows = []
    for cat in varying_stressor_cats(df):
        _, cats, normal = STRESSOR_CATEGORIES[cat]
        for ab in [c for c in cats if c != normal]:
            for g in SCORE_GROUPS + ['all']:
                sub = df if g == 'all' else df[df.score_group == g]
                A, B = sub[sub[cat] == ab], sub[sub[cat] == normal]
                row = dict(stressor=cat, contrast=f'{ab} vs {normal}', score_group=g, n_abnormal=len(A), n_normal=len(B),
                           testable=min(len(A), len(B)) >= MIN_CELL_N)
                for oc in binaries:
                    t2 = [[A[oc].sum(), len(A) - A[oc].sum()], [B[oc].sum(), len(B) - B[oc].sum()]]
                    row[f'P_{oc}_abnormal'], row[f'P_{oc}_normal'] = A[oc].mean(), B[oc].mean()
                    row[f'fisher_p_{oc}'] = stats.fisher_exact(t2)[1] if min(len(A), len(B)) else np.nan
                tab = pd.crosstab(pd.concat([A, B])[cat], pd.concat([A, B])[cls_col])
                tab = tab.loc[tab.sum(1) > 0, tab.sum(0) > 0]
                row[f'chi2_p_{cls_col}'] = stats.chi2_contingency(tab.values)[1] if tab.shape[0] == 2 and tab.shape[1] > 1 else np.nan
                for y in outputs:
                    a, b = A[y].dropna(), B[y].dropna()
                    row[f'median_diff_{y}'] = a.median() - b.median() if len(a) and len(b) else np.nan
                    row[f'mwu_p_{y}'] = stats.mannwhitneyu(a, b).pvalue if min(len(a), len(b)) >= 3 else np.nan
                rows.append(row)
    tests = pd.DataFrame(rows)
    for c in [c for c in tests.columns if c.startswith(('fisher_p_', 'chi2_p_', 'mwu_p_'))]:
        tests[c.replace('_p_', '_q_')] = bh_fdr(tests[c].values)
    out.table(tests, f'{tag}_abnormal_vs_normal_tests', index=False)
    return tests


def draw_prob_grid(ax, P, N, vmax, xl, yl, xlab, ylab, title, fontsize=10):
    """Heatmap of probabilities with 'P / n=' in each cell; cells with n < MIN_CELL_N are grey."""
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#DDDDDD')
    Pv = np.asarray(P, float)
    Nv = np.asarray(N, float)
    M = np.ma.masked_where((Nv < MIN_CELL_N) | np.isnan(Pv), Pv)
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax, origin='lower', aspect='auto')
    for i in range(Pv.shape[0]):
        for j in range(Pv.shape[1]):
            n = int(Nv[i, j])
            ok = n >= MIN_CELL_N
            ax.text(j, i, f'{Pv[i, j]:.2f}\nn={n}' if ok else f'n={n}', ha='center', va='center', fontsize=fontsize,
                    color='k' if (not ok or Pv[i, j] > 0.6 * vmax) else 'w')
    ax.set_xticks(range(len(xl)))
    ax.set_xticklabels(xl, rotation=45, ha='right', fontsize=11)
    ax.set_yticks(range(len(yl)))
    ax.set_yticklabels(yl, fontsize=11)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=14)
    return im


def pairwise_maps(df, outcome, oname, out, name):
    """P(outcome) over pairs of stressors: global 6x6 equal-count bins vs score >= 2 categories (same colour scale)."""
    pairs = [(x, y, xc, yc) for x, y, xc, yc in [('Ko_rest', 'ATP', 'ko_cat', 'atp_cat'), ('Ko_rest', 'Extrasyn_glutamate', 'ko_cat', 'glu_cat'),
                                                  ('Extrasyn_glutamate', 'ATP', 'glu_cat', 'atp_cat')] if df[x].nunique() > 1 and df[y].nunique() > 1]
    if not pairs:
        return

    def grid(sub, xg, yg):
        P = sub.groupby([yg, xg], observed=False)[outcome].mean().unstack()
        N = sub.groupby([yg, xg], observed=False)[outcome].size().unstack()
        return P, N

    draw = draw_prob_grid

    fig, axes = plt.subplots(len(pairs), 2, figsize=(16, 7 * len(pairs)), squeeze=False)
    fig.subplots_adjust(hspace=0.45, wspace=0.35)
    hi = df[df.physio_score >= 2]
    for row, (xc, yc, xcat, ycat) in enumerate(pairs):
        gx, gy = pd.qcut(df[xc], 6), pd.qcut(df[yc], 6)
        lab = lambda g: [f'{max(iv.left, 0):.2g}–{iv.right:.2g}' for iv in g.cat.categories]
        P1, N1 = grid(df.assign(_x=gx, _y=gy), '_x', '_y')
        P2, N2 = grid(hi, xcat, ycat)
        vals = np.r_[P1.values[N1.values >= MIN_CELL_N], P2.values[N2.values >= MIN_CELL_N]].astype(float)
        vmax = max(np.nanmax(vals), 0.05) if len(vals) else 1
        draw(axes[row, 0], P1, N1, vmax, lab(gx), lab(gy), nice(xc), nice(yc), f'Global (all {len(df)} runs), 6×6 bins')
        im = draw(axes[row, 1], P2, N2, vmax, [CAT_LABELS[xcat][c] for c in P2.columns], [CAT_LABELS[ycat][c] for c in P2.index],
                  nice(xc), nice(yc), f'Score ≥ 2 (n = {len(hi)}), categories')
        fig.colorbar(im, ax=axes[row, :], label=oname, shrink=0.8)
    fig.suptitle(f'{oname} over pairs of stressors (grey: n < {MIN_CELL_N})', y=0.93)
    out.fig(fig, name)


def trend_test(df, outcome, out, tag):
    """Logistic regression per stressor: outcome ~ category x physio_score (normal category = reference)."""
    import statsmodels.formula.api as smf
    rows = []
    for cat in varying_stressor_cats(df):
        sname, unit = CAT_UNITS[cat]
        normal = STRESSOR_CATEGORIES[cat][2]
        d = pd.DataFrame({'y': df[outcome].astype(int), 'c': df[cat].astype(str), 'physio_score': df.physio_score})
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                m = smf.logit(f"y ~ C(c, Treatment(reference='{normal}')) * physio_score", data=d).fit(disp=0)
        except Exception as e:
            print(f'{sname}: model failed ({e})')
            continue
        ci, cov = m.conf_int(), m.cov_params()
        for c in df[cat].cat.categories:
            it = None if c == normal else f"C(c, Treatment(reference='{normal}'))[T.{c}]:physio_score"
            slope = m.params['physio_score'] + (m.params[it] if it else 0)
            var = cov.loc['physio_score', 'physio_score'] + ((cov.loc[it, it] + 2 * cov.loc['physio_score', it]) if it else 0)
            se = np.sqrt(var)
            rows.append({'stressor': sname, 'category': f'{c} ({CAT_LABELS[cat][c]} {unit})', 'n': int((df[cat] == c).sum()),
                         'OR per +1 score (slope)': np.exp(slope), 'slope 95% CI': f'{np.exp(slope - 1.96 * se):.2f}–{np.exp(slope + 1.96 * se):.2f}',
                         'interaction OR vs normal': np.exp(m.params[it]) if it else np.nan,
                         'interaction 95% CI': f'{np.exp(ci.loc[it, 0]):.2f}–{np.exp(ci.loc[it, 1]):.2f}' if it else 'reference',
                         'interaction p': m.pvalues[it] if it else np.nan})
    t = pd.DataFrame(rows)
    if len(t):
        t['interaction q_BH'] = bh_fdr(t['interaction p'].values)
    out.table(t, f'{tag}_trend_test_{outcome}', index=False)
    return t


def robustness_table(df, cls_col, out, tag, label):
    """Dominant class per stressor combination, globally and per score group; marks changes and n < MIN_CELL_N."""
    order, colors = CLASS_SETS[cls_col]
    cats = varying_stressor_cats(df)
    cols = ['global'] + SCORE_GROUPS
    combos = pd.MultiIndex.from_product([df[c].cat.categories for c in cats], names=cats)
    rows = []
    for combo in combos:
        combo = combo if isinstance(combo, tuple) else (combo,)
        base = df[np.logical_and.reduce([df[c] == v for c, v in zip(cats, combo)])]
        row = dict(zip(cats, combo))
        doms = []
        for col in cols:
            s = base if col == 'global' else base[base.score_group == col]
            n = len(s)
            vc = s[cls_col].value_counts(normalize=True) if n else pd.Series(dtype=float)
            dom, share = (vc.index[0], vc.iloc[0]) if n else ('none', np.nan)
            row.update({f'{col}: n': n, f'{col}: dominant': dom, f'{col}: share': share})
            if col != 'global' and n >= MIN_CELL_N:
                doms.append(dom)
        row['dominant changes across scores'] = len(set(doms)) > 1
        rows.append(row)
    rob = pd.DataFrame(rows)
    out.table(rob, f'{tag}_robustness_table', index=False)
    fig, ax = plt.subplots(figsize=(17, 0.75 * len(rob) + 2))
    ax.set_xlim(0, len(cols))
    ax.set_ylim(0, len(rob))
    for i, r in rob.iterrows():
        yy = len(rob) - 1 - i
        for j, col in enumerate(cols):
            n, dom, share = r[f'{col}: n'], r[f'{col}: dominant'], r[f'{col}: share']
            if n < MIN_CELL_N or dom == 'none':
                ax.add_patch(plt.Rectangle((j, yy), 1, 1, fc='#EEEEEE', ec='white', hatch='//'))
                ax.text(j + 0.5, yy + 0.5, f'n={n}', ha='center', va='center', fontsize=10, color='0.4')
            else:
                rgb = np.array(mcolors.to_rgb(colors[dom]))
                ax.add_patch(plt.Rectangle((j, yy), 1, 1, fc=1 - (1 - rgb) * (0.25 + 0.6 * share), ec='white', lw=2))
                ax.text(j + 0.5, yy + 0.5, f'{SHORT.get(dom, dom)}\n{share:.0%}  (n={n})', ha='center', va='center', fontsize=10)
    ax.set_xticks(np.arange(len(cols)) + 0.5)
    ax.set_xticklabels(['global'] + [f'score {g}' for g in SCORE_GROUPS])
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(rob)) + 0.5)
    lab = lambda r: ' | '.join(f"{CAT_UNITS[c][0].split('_')[0]} {CAT_LABELS[c][r[c]]}" for c in cats)
    ax.set_yticklabels([('* ' if r['dominant changes across scores'] else '') + lab(r) for _, r in rob.iterrows()][::-1], fontsize=12)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f'Dominant {label.lower()} per stressor combination\n* = changes across score groups; hatched = n < {MIN_CELL_N}', pad=40)
    class_legend(fig, order, colors, loc='lower center', ncol=len(order), bbox_to_anchor=(0.5, 0.0))
    out.fig(fig, f'{tag}_robustness_table')
    return rob


def robustness_prob_table(df, outcome, label, out, name):
    """P(outcome) with n in every stressor-combination x score-group cell (hatched when n < MIN_CELL_N)."""
    cats = varying_stressor_cats(df)
    cols = ['global'] + SCORE_GROUPS
    rows = []
    for combo in pd.MultiIndex.from_product([df[c].cat.categories for c in cats], names=cats):
        combo = combo if isinstance(combo, tuple) else (combo,)
        base = df[np.logical_and.reduce([df[c] == v for c, v in zip(cats, combo)])]
        row = dict(zip(cats, combo))
        for col in cols:
            sub = base if col == 'global' else base[base.score_group == col]
            row[f'{col}: n'], row[f'{col}: P'] = len(sub), (sub[outcome].mean() if len(sub) else np.nan)
        rows.append(row)
    t = pd.DataFrame(rows)
    out.table(t, f'{name}', index=False)
    vmax = max(np.nanmax(np.concatenate([t[f'{c}: P'][t[f'{c}: n'] >= MIN_CELL_N].values for c in cols])), 0.05)
    cmap = plt.get_cmap('viridis')
    fig, ax = plt.subplots(figsize=(15, 0.75 * len(t) + 2))
    ax.set_xlim(0, len(cols))
    ax.set_ylim(0, len(t))
    for i, r in t.iterrows():
        yy = len(t) - 1 - i
        for j, col in enumerate(cols):
            n, p = r[f'{col}: n'], r[f'{col}: P']
            if n < MIN_CELL_N:
                ax.add_patch(plt.Rectangle((j, yy), 1, 1, fc='#EEEEEE', ec='white', hatch='//'))
                ax.text(j + 0.5, yy + 0.5, f'n={n}', ha='center', va='center', fontsize=10, color='0.4')
            else:
                ax.add_patch(plt.Rectangle((j, yy), 1, 1, fc=cmap(p / vmax), ec='white', lw=2))
                ax.text(j + 0.5, yy + 0.5, f'{p:.2f}\n(n={n})', ha='center', va='center', fontsize=10, color='w' if p < 0.6 * vmax else 'k')
    ax.set_xticks(np.arange(len(cols)) + 0.5)
    ax.set_xticklabels(['global'] + [f'score {g}' for g in SCORE_GROUPS])
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(t)) + 0.5)
    ax.set_yticklabels([' | '.join(f"{CAT_UNITS[c][0].split('_')[0]} {CAT_LABELS[c][r[c]]}" for c in cats) for _, r in t.iterrows()][::-1], fontsize=12)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    fig.colorbar(sm, ax=ax, label=label, shrink=0.6)
    ax.set_title(f'{label} per stressor combination and physiology-score group (hatched: n < {MIN_CELL_N})', pad=40)
    out.fig(fig, name)
    return t


# ================================================================ Step 5 - phases
def reference_arm_columns():
    """Which stressors each reference arm stores (varies) and which it holds constant (header only)."""
    rows = []
    for arm, folder in REFERENCE_ARMS.items():
        cols = pd.read_csv(os.path.join(HERE, folder, f'Seed1_{arm}.csv'), nrows=0).columns
        cols = [COLUMN_ALIASES.get(c, c) for c in cols]
        for s in STRESSORS:
            rows.append(dict(arm=arm, stressor=s, in_csv=s in cols,
                             value='sampled (LHS)' if s in cols else f'constant, not stored; assumed {CONSTANT_STRESSORS[s]:g}'))
    return pd.DataFrame(rows)


def load_reference_arms(cache_path, n_seeds=5, chunksize=500):
    """Baseline runs of the glutamate-free arms, combined with arm, seed and run_id; numeric columns only.
    Built in chunks from the per-seed CSVs the first time, then read from cache_path. Firing rates in Hz."""
    if not os.path.exists(cache_path):
        parts = []
        for arm, folder in REFERENCE_ARMS.items():
            for s in range(1, n_seeds + 1):
                f = os.path.join(HERE, folder, f'Seed{s}_{arm}.csv')       # baseline file (no _AC / _DBS)
                chunks = [ch.select_dtypes('number') for ch in
                          pd.read_csv(f, usecols=lambda c: c not in TRACE_COLS and not c.startswith('Unnamed'), chunksize=chunksize)]
                d = pd.concat(chunks, ignore_index=True)
                d.insert(0, 'run_id', s * 10000 + np.arange(len(d)))
                d.insert(0, SEED_COL, s)
                d.insert(0, 'arm', arm)
                parts.append(d)
        pd.concat(parts, ignore_index=True).to_csv(cache_path, index=False)
    ref = pd.read_csv(cache_path).rename(columns=COLUMN_ALIASES)
    for c in FR_COLS:
        ref[c] = ref[c] * FR_SCALE
    for s, v in CONSTANT_STRESSORS.items():          # constant stressors (assumed defaults)
        ref[s] = ref[s].fillna(v) if s in ref else v
    return prepare(ref)


def reference_runs(ref_all, min_score=REF_MIN_SCORE):
    """Runs of the reference arms with all three stressors normal and physio_score >= min_score."""
    return ref_all[ref_all.all_stressors_normal & (ref_all.physio_score >= min_score)]


def build_phase_reference(ref_all, kind='median', min_score=REF_MIN_SCORE, tol=PHASE_TOL):
    """Reference values for every homeostasis measure of the phase file.
    kind 'median': envelope = (median, median); kind 'band': envelope = (5th, 95th percentile).
    scale = tol x (max - min) of the measure over all runs of the reference arms."""
    ref = reference_runs(ref_all, min_score)
    rows = {}
    for k, c in PHASE_MEASURES.items():
        v = ref[c]
        lo, hi = (v.median(), v.median()) if kind == 'median' else (v.quantile(0.05), v.quantile(0.95))
        rows[k] = dict(column=c, median=v.median(), p05=v.quantile(0.05), p95=v.quantile(0.95), env_lo=lo, env_hi=hi,
                       range_all_ref_arms=ref_all[c].max() - ref_all[c].min(), scale=tol * (ref_all[c].max() - ref_all[c].min()))
    return dict(kind=kind, min_score=min_score, tol=tol, n_runs=len(ref), n_per_arm=ref.groupby('arm').size().to_dict(),
                table=pd.DataFrame(rows).T)


def clean_reference_runs(ref_all):
    """Step 6 reference runs: all three stressors normal, both cells fire at >= f_min and R in the
    normal band (f_min and the band are read from the phase file). No physiology-score filter."""
    f_min = PHASE_RULE_DEFAULTS['f_min']
    lo, hi = PHASE_RULE_DEFAULTS['ratio_band']
    f1, f2 = ref_all['firing_rate_pyr1'], ref_all['firing_rate_pyr2']
    R = f1 / f2.where(f2 > 0)
    return ref_all[ref_all.all_stressors_normal & (f1 >= f_min) & (f2 >= f_min) & R.between(lo, hi)]


def sweep_ranges(sweeps):
    """Range (max - min) of every homeostasis measure over the pooled 1-D control sweeps."""
    return {k: float(np.nanmax(v) - np.nanmin(v)) for k, v in
            ((k, np.concatenate([np.asarray(sw[PHASE_KWARGS[k]], float) for sw, _, _ in sweeps.values()])) for k in PHASE_MEASURES)}


def build_clean_reference(ref_all, sweeps, band=(5, 95), tol=0.05, scale_source='1d'):
    """Reference matching the published method: envelope = percentile band of the clean reference runs;
    scale = tol x range of the measure over the 1-D control sweeps ('1d') or over the clean runs' band ('ref')."""
    ref = clean_reference_runs(ref_all)
    rng_1d = sweep_ranges(sweeps)
    rows = {}
    for k, c in PHASE_MEASURES.items():
        v = ref[c].dropna()
        lo, hi = v.quantile(band[0] / 100), v.quantile(band[1] / 100)
        ref_range = v.quantile(0.95) - v.quantile(0.05)
        rows[k] = dict(column=c, median=v.median(), env_lo=lo, env_hi=hi, range_1d_sweeps=rng_1d[k], range_ref_p05_p95=ref_range,
                       scale=tol * (rng_1d[k] if scale_source == '1d' else ref_range))
    return dict(kind=f'band {band[0]}-{band[1]}%', label=f'clean runs, band {band[0]}-{band[1]}%, tol {tol}, scale from {scale_source}',
                runs='stressors normal, both cells >= f_min, 1.9 <= R <= 3 (no score filter)', band=list(band), tol=tol,
                scale_source=scale_source, min_score=None, n_runs=len(ref), n_per_arm=ref.groupby('arm').size().to_dict(),
                table=pd.DataFrame(rows).T)


def to_normal_reference(refd):
    """The phase file's NormalReference built from a fixed LHS reference (replaces the per-trial control)."""
    t = refd['table']
    return PHASE_FILE.NormalReference(x_normal=(-np.inf, np.inf), R_band=tuple(PHASE_RULE_DEFAULTS['ratio_band']),
                                      envelope={k: (float(r.env_lo), float(r.env_hi)) for k, r in t.iterrows()},
                                      scale={k: float(r.scale) for k, r in t.iterrows()},
                                      source=refd.get('label', f"LHS {refd['kind']} (score >= {refd.get('min_score')})"))


def classify_lhs_phases(df, refd):
    """Apply the phase file's rules (classify_motif1) row by row, against the fixed reference.
    Near-silent runs are Critical by default (the file's f_min already makes them Critical)."""
    kw = {PHASE_KWARGS[k]: df[c].values for k, c in PHASE_MEASURES.items()}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = PHASE_FILE.classify_motif1(x=np.arange(len(df)), f1=df['firing_rate_pyr1'].values, f2=df['firing_rate_pyr2'].values,
                                         reference=to_normal_reference(refd), **kw)
    phase = pd.Series([PHASE_CODES[p] for p in res.phase], index=df.index)
    reason = pd.Series(res.reason, index=df.index)
    ns = df['near_silent'] & (phase != 'Critical')
    phase[ns], reason[ns] = 'Critical', 'near-silent'
    return pd.Categorical(phase, categories=PHASE_ORDER), reason


def frozen_reference():
    """The phase reference stored in motif1_lhs_settings.py (raises if it has not been frozen yet)."""
    if PHASE_REFERENCE is None:
        raise RuntimeError('PHASE_REFERENCE is not frozen yet - run the Step 6 notebook first.')
    r = dict(PHASE_REFERENCE)
    r['table'] = pd.DataFrame(r.pop('measures')).T
    return r


def _plain(v):
    """numpy / pandas scalars -> plain Python, so the frozen block is readable Python."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v)
    return v


def freeze_reference(refd, settings_path, extra=None):
    """Write the phase reference (and extra keys, e.g. the primary outcome) into the FROZEN block of motif1_lhs_settings.py."""
    t = refd['table']
    meas = {k: {c: (r[c] if c == 'column' else float(r[c])) for c in t.columns} for k, r in t.iterrows()}
    d = {k: v for k, v in refd.items() if k != 'table'}
    d.update(extra or {})
    d['measures'] = meas
    block = 'PHASE_REFERENCE = ' + repr(_plain(d))
    text = open(settings_path).read()
    start, end = '# >>> FROZEN PHASE REFERENCE', '# <<< FROZEN PHASE REFERENCE'
    a = text.index('\n', text.index(start)) + 1
    text = text[:a] + block + '\n' + text[text.index(end):]
    open(settings_path, 'w').write(text)


# ---------------------------------------------------------------- Part G: the 1-D sweeps
def _sweep_from_files(stem, frfile, x):
    m = pkl.load(open(os.path.join(DATA_CODES_V2, f'MOTIF1/nostim/SBI1_extrameasures/{stem}_extraanalysis_1.pkl'), 'rb'))
    fr = pkl.load(open(os.path.join(DATA_CODES_V2, f'../DATA_finalset_v1/MOTIF1/no_stim/single/{frfile}'), 'rb'))
    p1 = lambda k: np.array([a[0] for a, b in m[k]])
    p2 = lambda k: np.array([b[0] for a, b in m[k]])
    return dict(x=np.asarray(x, float), f1=np.array(fr['fr_pre']) * 1000, f2=np.array(fr['fr_post']) * 1000,
                plv_angle=np.array([b for a, b in m['ple']]), i_syn=np.array([a for a, b in m['Isyn_glu']]),
                dek1=p1('EK_drift'), dek2=p2('EK_drift'), dena1=p1('Ena_drift'), dena2=p2('Ena_drift'),
                h1=np.array(m['ht_Na_inact_pre']), h2=np.array(m['ht_Na_inact_post']))


def load_1d_sweeps():
    """The control 1-D sweeps (I_stim = 2) and the classify_motif1 settings used in
    motif1_phase_quantification_analysis.ipynb (cells res_cntrl_glu / _Ko / _atp)."""
    atp_x = list(np.arange(0.01, 15, 0.5))
    atp_x.extend(list(np.arange(atp_x[-1], 35, 1)))
    atp_x.remove(14.51)
    return {
        'glutamate': (_sweep_from_files('glutamate', 'glutamate_analysis_1.pkl', np.arange(0, 0.61, 0.01)),
                      dict(x_baseline=0, x_normal=(0, 0), tol=0.05), 'Glutamate (mM)'),
        'Ko_rest': (_sweep_from_files('Ko', 'Ko_dependency_1.pkl', np.arange(2, 12, 0.25)),
                    dict(x_baseline=4, x_normal=tuple(KO_NORMAL), tol=0.05), 'Ko_rest (mM)'),   # = the standalone notebook (re-classified 2026-11-14)
        'ATP': (_sweep_from_files('atp', 'atp_dependency_1.pkl', atp_x),
                dict(x_baseline=25, x_normal=(ATP_LOW, np.inf), tol=0.05, exclude=('PLV_angle',)), 'ATP (µM)'),   # = the standalone notebook
    }


def load_1d_istim_trials(controls):
    """I_stim trials (11 per stressor incl. the control at I_stim = 2), classified in the notebook with
    reference = make_reference(control). Returns {stressor: (list of sweeps, istim, kwargs)}."""
    spec = {'glutamate': ('Istim_glu_processed.pkl', 'glu', dict(x_baseline=0, tol=0.05)),
            'Ko_rest': ('Istim_Ko_processed.pkl', 'Ko', dict(x_baseline=4, tol=0.15, exclude=('f1', 'f2'))),
            'ATP': ('Istim_atp_processed.pkl', 'atp', dict(x_baseline=25, x_normal=(ATP_LOW, np.inf), tol=0.2, exclude=('f1', 'f2', 'PLV_angle')))}
    keys = dict(f1='fr_pre', f2='fr_post', plv_angle='PEIang', i_syn='Isyn_glu_mean', h1='ht_Na_pyr1', h2='ht_Na_pyr2',
                dena1='ENa_pyr1', dena2='ENa_pyr2', dek1='EK_pyr1', dek2='EK_pyr2')
    outd = {}
    for s, (fname, xkey, kw) in spec.items():
        a = pkl.load(open(os.path.join(DATA_CODES_V2, 'MOTIF1/nostim/SBI2_extrameasures', fname), 'rb'))
        ctrl = controls[s][0]
        istim = np.insert(a['Istim'], 3, 2.0)
        arr = {k: np.insert(a[v], 3, ctrl[k], axis=0) for k, v in keys.items()}
        sweeps = [dict(x=np.asarray(a[xkey], float), **{k: arr[k][i, :] for k in keys}) for i in range(len(istim))]
        outd[s] = (sweeps, istim, kw)
    return outd


def classify_1d(sweep, kw, reference=None):
    """Original method (reference=None: the notebook's own settings) or the LHS fixed reference."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if reference is None:
            res = PHASE_FILE.classify_motif1(**sweep, **kw)
        else:
            ex = tuple(set(kw.get('exclude', ())) | {'f1', 'f2'})      # file default with a reference + the notebook's exclusions
            res = PHASE_FILE.classify_motif1(**sweep, x_baseline=kw.get('x_baseline'), reference=reference, exclude=ex)
    return res


def phase_names(res):
    return np.array([PHASE_CODES[p] for p in res.phase])


def boundaries_text(res):
    return '; '.join(f"{PHASE_CODES[b['from']][0]}→{PHASE_CODES[b['to']][0]} at {b['x']:.3g}" for b in res.boundaries) or 'none'


def plot_1d_strips(sweep, results, xlabel, out, name, title):
    """Firing rates of one sweep with one phase strip per method underneath."""
    x = sweep['x']
    edges = np.r_[x[0] - (x[1] - x[0]) / 2, (x[:-1] + x[1:]) / 2, x[-1] + (x[-1] - x[-2]) / 2]
    n = len(results)
    fig, axes = plt.subplots(1 + n, 1, figsize=(11, 4 + 0.7 * n), sharex=True, gridspec_kw=dict(height_ratios=[4] + [0.7] * n))
    axes[0].plot(x, sweep['f1'], 'o-', ms=3.5, color='#0072B2', label='PYR1')
    axes[0].plot(x, sweep['f2'], 'o-', ms=3.5, color='#009E73', label='PYR2')
    axes[0].set_ylabel('Firing rate (Hz)')
    axes[0].legend()
    axes[0].set_title(title)
    for ax, (label, res) in zip(axes[1:], results.items()):
        for i, p in enumerate(phase_names(res)):
            ax.axvspan(edges[i], edges[i + 1], color=PHASE_COLORS.get(p, '#BBBBBB'), lw=0)
        ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha='right', va='center', fontsize=12)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[-1].set_xlabel(xlabel)
    class_legend(fig, PHASE_ORDER, PHASE_COLORS, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    out.fig(fig, name)


# ================================================================ run everything on one arm
def run_baseline_arm(arm_folder, out_dir=None, prefix=None, show=False):
    """Steps 1-5 of the baseline analysis on one arm; outputs to <arm>/motif1_baseline_results/ (or out_dir).
    Uses the frozen phase reference from motif1_lhs_settings.py. Returns a dict of key results."""
    setup_style()
    arm = os.path.basename(os.path.abspath(arm_folder))
    out = Output(out_dir or os.path.join(arm_folder, RESULTS_SUBDIR), prefix or f'{arm}_baseline_', show=show)
    df = prepare(load_arm(arm_folder))
    res = {'arm': arm, 'n_runs': len(df), 'constant_stressors': df.attrs.get('constant_stressors', {})}
    # Steps 1-3
    res['qc'] = step1_qc(df, OUTPUTS, out)
    step2_look(df, OUTPUTS, out)
    res['prcc'], res['prcc_summary'], _ = step3_prcc(df, OUTPUTS, out)
    prcc_heatmap(res['prcc_summary'], OUTPUTS, out, 'step3_prcc_heatmap', f'{arm}: pooled PRCC')
    # Step 4: stressor profiles, regime boundaries, score analysis (ratio-based regimes)
    for s in [s for s in STRESSORS if df[s].nunique() > 1]:
        g = pd.qcut(df[s], 10, duplicates='drop')
        names = [f'{max(iv.left, 0):.3g}–{iv.right:.3g}' for iv in g.cat.categories]
        plot_profiles(df, g.cat.rename_categories(names), names, PROFILE_OUTPUTS, nice(s),
                      f'{arm}: outputs per {s} bin', out, f'step4_profiles_{s}')
    res['mcf_regime'] = mcf_ks(df, 'regime')
    out.table(res['mcf_regime'], 'step4_mcf_regime', index=False)
    plot_mcf(res['mcf_regime'], 'regime', out, 'step4_mcf_regime_heatmap', f'{arm}: Monte Carlo filtering, ratio-based regimes')
    res['trees_regime'] = tree_analysis(df, 'regime', out, 'step4_regime', 'Ratio-based regime')
    shares_by_category_and_score(df, 'regime', out, 'step4_regime', 'Ratio-based regime')
    res['robust_regime'] = robustness_table(df, 'regime', out, 'step4_regime', 'Ratio-based regime')
    # Step 5: near-silent relabel, phases with the frozen reference, Parts C/D with phases
    ns = pd.crosstab(df[SEED_COL], df['near_silent'])
    out.table(ns, 'step5_near_silent_per_seed')
    refd = frozen_reference()
    df['phase'], df['phase_reason'] = classify_lhs_phases(df, refd)
    df['phase_Normal'] = df.phase == 'Normal'
    df['phase_not_Critical'] = df.phase != 'Critical'
    out.table(df[[SEED_COL, 'run_id', 'regime', 'regime_v2', 'near_silent', 'physio_score', 'phase', 'phase_reason']], 'step5_phase_labels', index=False)
    res['phase_shares'] = df.phase.value_counts(normalize=True).reindex(PHASE_ORDER)
    res['mcf_phase'] = mcf_ks(df, 'phase')
    out.table(res['mcf_phase'], 'step5_mcf_phase', index=False)
    plot_mcf(res['mcf_phase'], 'phase', out, 'step5_mcf_phase_heatmap', f'{arm}: Monte Carlo filtering, phases')
    res['trees_phase'] = tree_analysis(df, 'phase', out, 'step5_phase', 'Phase')
    shares_by_category_and_score(df, 'phase', out, 'step5_phase', 'Phase')
    pairwise_maps(df, 'phase_Normal', 'P(Normal)', out, 'step5_phase_pairwise_maps_Normal')
    pairwise_maps(df, 'phase_not_Critical', 'P(not Critical)', out, 'step5_phase_pairwise_maps_not_Critical')
    res['trend_phase'] = trend_test(df, 'phase_not_Critical', out, 'step5_phase')
    res['robust_phase'] = robustness_table(df, 'phase', out, 'step5_phase', 'Phase')
    res['robust_p_not_critical'] = robustness_prob_table(df, 'phase_not_Critical', 'P(not Critical)', out, 'step5_phase_robustness_P_not_Critical')
    res['robust_p_normal'] = robustness_prob_table(df, 'phase_Normal', 'P(Normal)', out, 'step5_phase_robustness_P_Normal')
    res['df'] = df
    return res


# ================================================================ Steps 7 / 7b - stimulation (ACS / DBS)
import motif1_restoration as RESTORE_FILE      # restoration criterion of the 1-D stimulation analysis (read-only)

COND_COLORS = {'ACS': '#0072B2', 'DBS': '#CC79A7'}
CLASS_SETS.update({'rescue': (['rescued', 'not rescued'], {'rescued': '#009E73', 'not rescued': '#D55E00'}),
                   'harm': (['harmed', 'not harmed'], {'harmed': '#D55E00', 'not harmed': '#009E73'})})
SHORT.update({'rescued': 'rescued', 'not rescued': 'not rescued', 'harmed': 'harmed', 'not harmed': 'not harmed'})
RESCUED_LABEL = 'rescued from Critical'
CAVEAT = 'Each cell averages over all other parameters (it is not a slice with everything else fixed). Grey: n < {n}.'


def restoration_rules_text():
    """How motif1_restoration.py defines restoration, in plain words (its docstring + phase ranks)."""
    doc = RESTORE_FILE.__doc__
    return (doc[doc.index('Idea'):].strip() + f'\nPhase ranks (higher = better): {RESTORE_FILE.RANK}\n'
            'Per point it uses phase_of_point(): the same rules and order as classify_phases (f_min, 1:1 entrainment, '
            'failure, weakening, then Normal if the ratio is in the band and H <= 1 against a NormalReference).')


# ---------------------------------------------------------------- Part J: stimulation columns and assembly
ROW_MATCH_RTOL = 1e-9       # pickle and table parameter values must agree to this relative tolerance


def match_pickle_rows(arm_dir, base, n_seeds=5):
    """Stimulation parameters per run from the pickles' 'lhs_space', matched to table rows by the model
    parameter VALUES (not by position). Returns (stim parameter table keyed by seed / run_id, report per seed)."""
    params = [p for p in PARAMS if base[p].nunique() > 1]          # parameters sampled in this arm
    parts, report = [], []
    for i in range(n_seeds):
        files = sorted(glob.glob(os.path.join(arm_dir, f'*_ACStim_robustness_analysis_{i}_choice1_2.pkl')))
        if not files:
            raise FileNotFoundError(f'No *_ACStim_robustness_analysis_{i}_choice1_2.pkl in {arm_dir}')
        L = np.asarray(pkl.load(open(files[0], 'rb'))[0]['lhs_space'], float)
        b = base[base[SEED_COL] == i + 1]
        model = L[:, :-len(STIM_COLS)]
        # which lhs_space column holds which parameter: the column whose sorted values equal the parameter's
        col_of = {}
        for p in params:
            hits = [j for j in range(model.shape[1]) if np.allclose(np.sort(model[:, j]), np.sort(b[p].values), rtol=1e-9)]
            if len(hits) != 1:
                raise RuntimeError(f'seed {i + 1}: cannot identify the lhs_space column of {p} ({hits})')
            col_of[p] = hits[0]
        # each pickle row -> the table row whose parameters all agree within ROW_MATCH_RTOL (nearest by max relative diff)
        T = b[params].values.astype(float)
        X = model[:, [col_of[p] for p in params]]
        rid, max_rel = [], []
        for r in range(len(L)):
            rel = (np.abs(T - X[r]) / np.maximum(np.abs(X[r]), 1e-300)).max(1)
            k = int(np.argmin(rel))
            max_rel.append(rel[k])
            rid.append(int(b['run_id'].values[k]) if rel[k] <= ROW_MATCH_RTOL else None)
        d = pd.DataFrame(L[:, -len(STIM_COLS):], columns=STIM_COLS)
        d.insert(0, 'run_id', rid)
        d.insert(0, SEED_COL, i + 1)
        n_unmatched = int(pd.isna(d.run_id).sum())
        position = (i + 1) * 10000 + np.arange(len(L))
        report.append({SEED_COL: i + 1, 'pickle_rows': len(L), 'table_rows': len(b), 'matched_by_value': len(L) - n_unmatched,
                       'unmatched': n_unmatched, 'duplicate_matches': int(d.run_id.dropna().duplicated().sum()),
                       'same_as_position': int((d.run_id.values == position).sum()), 'max_rel_diff': float(np.max(max_rel))})
        parts.append(d.dropna(subset=['run_id']).astype({'run_id': int}))
    return pd.concat(parts, ignore_index=True), pd.DataFrame(report).set_index(SEED_COL)


def check_param_match(base, stim, rtol=PARAM_MATCH_RTOL):
    """Per seed: rows whose model parameters differ from the baseline (exactly, and beyond rtol)."""
    params = [p for p in PARAMS if p in base and p in stim]
    m = base[[SEED_COL, 'run_id'] + params].merge(stim[[SEED_COL, 'run_id'] + params], on=[SEED_COL, 'run_id'], suffixes=('', '_s'))
    X, Y = m[params].values.astype(float), m[[p + '_s' for p in params]].values.astype(float)
    rel = np.abs(X - Y) / np.maximum(np.abs(X), 1e-300)
    t = pd.DataFrame({SEED_COL: m[SEED_COL], 'exact_diff': (X != Y).any(1), 'beyond_rtol': (rel > rtol).any(1)}).groupby(SEED_COL).sum()
    t['rows'] = m.groupby(SEED_COL).size()
    t['max_rel_diff'] = pd.Series(rel.max(1), index=m.index).groupby(m[SEED_COL]).max()
    t.attrs['n_joined'], t.attrs['n_base'], t.attrs['n_stim'] = len(m), len(base), len(stim)
    return t


def assemble_stim(arm_dir, refd=None):
    """Baseline + ACS + DBS runs of one arm, prepared and phase-labelled with the same frozen reference.
    Stimulation parameters are read from the pipeline tables (written first if missing). Stops if parameters do not match.
    Returns (base, {cond: stim}, {cond: parameter check})."""
    refd = refd or frozen_reference()
    prepare_tables(arm_dir)                 # no-op if the pipeline tables exist
    base = prepare(load_arm(arm_dir))
    base['phase'], base['phase_reason'] = classify_lhs_phases(base, refd)
    stims, checks = {}, {}
    for cond in STIM_CONDITIONS:
        s = prepare(load_arm(arm_dir, cond))
        checks[cond] = check_param_match(base, s)
        if checks[cond]['beyond_rtol'].sum() or checks[cond].attrs['n_joined'] != len(base):
            raise RuntimeError(f'{cond}: model parameters do not match the baseline\n{checks[cond]}')
        s = s.set_index(base.index)
        if not (s[[SEED_COL, 'run_id']].values == base[[SEED_COL, 'run_id']].values).all():
            raise RuntimeError(f'{cond}: rows are not in the same (seed, run_id) order as the baseline')
        s['phase'], s['phase_reason'] = classify_lhs_phases(s, refd)
        stims[cond] = s
    return base, stims, checks


def file_phases(df, refd):
    """Phases from motif1_restoration.phase_of_point (to confirm it matches classify_motif1 run by run)."""
    ref = to_normal_reference(refd)
    letters = [RESTORE_FILE.phase_of_point(r.firing_rate_pyr1, r.firing_rate_pyr2,
                                           {k: getattr(r, c) for k, c in PHASE_MEASURES.items()}, ref)
               for r in df[['firing_rate_pyr1', 'firing_rate_pyr2'] + list(PHASE_MEASURES.values())].itertuples()]
    return np.array([PHASE_CODES[x] for x in letters])


# ---------------------------------------------------------------- Part K: per-run outcomes
LETTER = {v: k for k, v in PHASE_CODES.items()}        # 'Normal' -> 'A', ...


def stim_outcomes(base, stim, cond):
    """One row per run: baseline and stimulated phase and firing rates, outcomes, stressors, score, stimulation."""
    c = STIM_CONDITIONS[cond]
    keep = [SEED_COL, 'run_id', 'glu_cat', 'ko_cat', 'atp_cat', 'n_abnormal_stressors', 'physio_score', 'score_group'] + PARAMS
    t = base[keep].copy()
    t['cond'] = cond
    t['amp'], t['freq'] = stim[c['amp']].values, stim[c['freq']].values
    t['base_phase'], t['base_reason'] = base['phase'].astype(str).values, base['phase_reason'].values
    t['stim_phase'], t['stim_reason'] = stim['phase'].astype(str).values, stim['phase_reason'].values
    t['base_fr1'], t['base_fr2'] = base['firing_rate_pyr1'].values, base['firing_rate_pyr2'].values
    t['stim_fr1'], t['stim_fr2'] = stim['firing_rate_pyr1'].values, stim['firing_rate_pyr2'].values
    t['base_critical'] = t.base_phase == 'Critical'
    # primary (reference-independent): rescued from Critical / harmed
    t['rescued'] = t.base_critical & (t.stim_phase != 'Critical')
    t['harmed'] = ~t.base_critical & (t.stim_phase == 'Critical')
    # reported alongside: the definitions of motif1_restoration.py (phase rank C < B < A)
    t['reached_normal'] = t.stim_phase == 'Normal'
    rb = t.base_phase.map(LETTER).map(RESTORE_FILE.RANK)
    rs = t.stim_phase.map(LETTER).map(RESTORE_FILE.RANK)
    t['change'] = np.select([rs > rb, rs < rb], ['improved', 'worsened'], 'unchanged')
    return t


def rate_table(t, eligible, outcome, by=None):
    """Rate of outcome among eligible runs: pooled, and mean / SD over seeds; optionally per group."""
    d = t[t[eligible]] if isinstance(eligible, str) else t[eligible]
    groups = [('all', d)] if by is None else list(d.groupby(by, observed=True))
    rows = []
    for g, x in groups:
        per_seed = x.groupby(SEED_COL)[outcome].mean()
        rows.append({'group': g, 'n': len(x), 'n_outcome': int(x[outcome].sum()), 'rate': x[outcome].mean(),
                     'seed_mean': per_seed.mean(), 'seed_sd': per_seed.std(), 'seed_min': per_seed.min(), 'seed_max': per_seed.max()})
    return pd.DataFrame(rows)


def transition_matrices(t):
    """Baseline x stimulated phase: counts, row shares (pooled) and SD of the row shares over seeds."""
    counts = pd.crosstab(t.base_phase, t.stim_phase).reindex(index=PHASE_ORDER, columns=PHASE_ORDER, fill_value=0)
    share = counts.div(counts.sum(1).replace(0, np.nan), axis=0)
    per_seed = [pd.crosstab(g.base_phase, g.stim_phase, normalize='index').reindex(index=PHASE_ORDER, columns=PHASE_ORDER, fill_value=0)
                for _, g in t.groupby(SEED_COL)]
    sd = pd.concat(per_seed).groupby(level=0).std().reindex(PHASE_ORDER)
    return counts, share, sd


def plot_transitions(outcomes, out, name):
    fig, axes = plt.subplots(1, len(outcomes), figsize=(7.5 * len(outcomes), 6))
    for ax, (cond, t) in zip(np.atleast_1d(axes), outcomes.items()):
        counts, share, sd = transition_matrices(t)
        im = ax.imshow(share.values, cmap='Blues', vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                v = share.values[i, j]
                ax.text(j, i, f'{v:.2f} ± {sd.values[i, j]:.2f}\nn={counts.values[i, j]}', ha='center', va='center',
                        fontsize=11, color='w' if v > 0.6 else 'k')
        ax.set_xticks(range(3))
        ax.set_xticklabels(PHASE_ORDER)
        ax.set_yticks(range(3))
        ax.set_yticklabels(PHASE_ORDER)
        ax.set_xlabel(f'Phase under {cond}')
        ax.set_ylabel('Baseline phase')
        ax.set_title(f'{cond}: row share ± SD over seeds')
    fig.colorbar(im, ax=axes, shrink=0.7, label='Share of baseline row')
    out.fig(fig, name)


def plot_rates_by(tables, out, name, title, ylabel, order=None):
    """Grouped bars (one bar per condition) with seed SD error bars. tables: {cond: rate_table(..., by=...)}."""
    groups = order or list(dict.fromkeys(g for t in tables.values() for g in t.group))
    x = np.arange(len(groups))
    w = 0.8 / len(tables)
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(groups) + 3), 5))
    for k, (cond, t) in enumerate(tables.items()):
        t = t.set_index('group').reindex(groups)
        ax.bar(x + (k - (len(tables) - 1) / 2) * w, t.rate, w, yerr=t.seed_sd, capsize=3, color=COND_COLORS.get(cond, f'C{k}'), label=cond)
        for xi, (r, n) in enumerate(zip(t.rate, t.n)):
            if np.isfinite(r):
                ax.text(xi + (k - (len(tables) - 1) / 2) * w, 0.01, f'n={int(n)}', ha='center', va='bottom', fontsize=9, rotation=90, color='w')
    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in groups], rotation=30, ha='right')
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title(title)
    out.fig(fig, name)


def paired_mcnemar(t_acs, t_dbs, by=None, keep=None):
    """Baseline-Critical runs: rescued by both, ACS only, DBS only, neither; exact McNemar test on the discordant pairs.
    keep: optional function of the paired table (columns amp_ACS, freq_ACS, amp_DBS, freq_DBS) selecting runs."""
    m = t_acs[[SEED_COL, 'run_id', 'base_critical', 'base_reason', 'rescued', 'amp', 'freq']].merge(
        t_dbs[[SEED_COL, 'run_id', 'rescued', 'amp', 'freq']], on=[SEED_COL, 'run_id'], suffixes=('_ACS', '_DBS'))
    m = m[m.base_critical]
    if keep is not None:
        m = m[keep(m)]
    groups = [('all', m)] + (list(m.groupby(by)) if by else [])
    rows = []
    for g, x in groups:
        a, d = x.rescued_ACS, x.rescued_DBS
        b_, c_ = int((a & ~d).sum()), int((~a & d).sum())
        rows.append({'group': g, 'n': len(x), 'both': int((a & d).sum()), 'ACS only': b_, 'DBS only': c_, 'neither': int((~a & ~d).sum()),
                     'ACS rescued': a.mean(), 'DBS rescued': d.mean(),
                     'McNemar exact p': stats.binomtest(b_, b_ + c_, 0.5).pvalue if b_ + c_ else np.nan})
    return pd.DataFrame(rows), m


def matched_dose(t_acs, t_dbs):
    """Paired ACS vs DBS comparison on all baseline-Critical runs and on the dose ranges both conditions sampled."""
    variants = {
        'all runs': None,
        f'amplitude {OVERLAP_AMP[0]:g}–{OVERLAP_AMP[1]:g} µA/cm² (both)':
            lambda m: m.amp_ACS.between(*OVERLAP_AMP) & m.amp_DBS.between(*OVERLAP_AMP),
        f'frequency {OVERLAP_FREQ[0]:g}–{OVERLAP_FREQ[1]:g} Hz (both)':
            lambda m: m.freq_ACS.between(*OVERLAP_FREQ) & m.freq_DBS.between(*OVERLAP_FREQ),
        'amplitude and frequency both in overlap':
            lambda m: m.amp_ACS.between(*OVERLAP_AMP) & m.amp_DBS.between(*OVERLAP_AMP) & m.freq_ACS.between(*OVERLAP_FREQ) & m.freq_DBS.between(*OVERLAP_FREQ)}
    tabs, freq_rows = [], []
    for name, keep in variants.items():
        tab, m = paired_mcnemar(t_acs, t_dbs, by='base_reason', keep=keep)
        tabs.append(tab.assign(subset=name))
        for col in ('amp_ACS', 'amp_DBS', 'freq_ACS', 'freq_DBS'):
            q = m[col].quantile([0, 0.25, 0.5, 0.75, 1]).values
            freq_rows.append({'subset': name, 'column': col, 'n': len(m), 'min': q[0], 'q25': q[1], 'median': q[2], 'q75': q[3], 'max': q[4]})
    return pd.concat(tabs, ignore_index=True)[['subset'] + list(tabs[0].columns[:-1])], pd.DataFrame(freq_rows)


# ---------------------------------------------------------------- Part L: what controls efficacy
def delta_frame(base, stim, cond):
    """Parameters (model + this condition's amplitude / frequency) and stim - baseline differences of the outputs."""
    c = STIM_CONDITIONS[cond]
    d = base[[SEED_COL, 'run_id'] + PARAMS].copy()
    d[c['amp']], d[c['freq']] = stim[c['amp']].values, stim[c['freq']].values
    d['base_phase'] = base['phase'].astype(str).values
    for y in STIM_DELTA_OUTPUTS:
        d['d_' + y] = stim[y].values - base[y].values
    return d


def rescue_drivers(t, cond, out, tag):
    """Rescued vs not among baseline-Critical runs: KS Monte Carlo filtering and classification trees on 28 parameters."""
    c = STIM_CONDITIONS[cond]
    sub = t[t.base_critical].rename(columns={'amp': c['amp'], 'freq': c['freq']}).copy()
    sub['rescue'] = pd.Categorical(np.where(sub.rescued, 'rescued', 'not rescued'), categories=['rescued', 'not rescued'])
    params = PARAMS + [c['amp'], c['freq']]
    mcf = mcf_ks(sub, 'rescue', params=params)
    mcf = mcf[mcf.rescue == 'rescued']        # in vs out is symmetric for two classes: keep one row per parameter
    out.table(mcf, f'{tag}_mcf', index=False)
    plot_mcf(mcf, 'rescue', out, f'{tag}_mcf_heatmap', f'{cond}: parameters separating runs {RESCUED_LABEL} from the rest')
    trees = tree_analysis(sub, 'rescue', out, f'{tag}', f'{cond} rescue', params=params)
    return mcf, trees


# ---------------------------------------------------------------- Step 7b: mechanism, harm, dose-response
def _follows(fr, f):
    """True where fr is within FOLLOW_TOL of f x k for some k in FOLLOW_FRACTIONS (and f > 0)."""
    fr, f = np.asarray(fr, float), np.asarray(f, float)
    hit = np.zeros(len(fr), bool)
    for k in FOLLOW_FRACTIONS:
        target = f * k
        hit |= (target > 0) & (np.abs(fr - target) <= FOLLOW_TOL * target)
    return hit


def pyr2_follows_not_pyr1(t):
    """Per run: under stimulation PYR2 fires at f_stim, f/2 or f/3 (±FOLLOW_TOL) while PYR1 does not."""
    return pd.Series(_follows(t.stim_fr2, t.freq) & ~_follows(t.stim_fr1, t.freq), index=t.index)


def mechanism_check(t, n_shuffle=200, seed=0):
    """Runs rescued from 'failure' or 'silent': does PYR2 (or PYR1) fire at f_stim, f/2 or f/3 (±10%) under
    stimulation, and is FR1/FR2 in the normal band? Flag = PYR2 follows the stimulus while PYR1 does not.
    Chance level: the same test with the stimulation frequencies shuffled among these runs."""
    lo, hi = PHASE_RULE_DEFAULTS['ratio_band']
    d = t[t.rescued & t.base_reason.isin(['failure', 'silent'])].copy()
    d['fr2_follows_stim'] = _follows(d.stim_fr2, d.freq)
    d['fr1_follows_stim'] = _follows(d.stim_fr1, d.freq)
    with np.errstate(divide='ignore', invalid='ignore'):
        d['stim_ratio'] = d.stim_fr1 / d.stim_fr2.where(d.stim_fr2 > 0)
    d['ratio_in_normal_band'] = d.stim_ratio.between(lo, hi)
    d['pyr2_follows_stimulus_not_pyr1'] = d.fr2_follows_stim & ~d.fr1_follows_stim
    rng = np.random.default_rng(seed)
    rows = []
    for reason, x in [('all', d)] + list(d.groupby('base_reason')):
        chance = np.mean([_follows(x.stim_fr2.values, rng.permutation(x.freq.values)).mean() for _ in range(n_shuffle)]) if len(x) else np.nan
        rows.append({'base_reason': reason, 'n_rescued': len(x), 'FR2 follows stimulus': x.fr2_follows_stim.mean(),
                     'FR2 follows (chance, shuffled f)': chance, 'FR1 follows stimulus': x.fr1_follows_stim.mean(),
                     'PYR2 follows stimulus, not PYR1': x.pyr2_follows_stimulus_not_pyr1.mean(),
                     'FR1/FR2 in normal band': x.ratio_in_normal_band.mean(),
                     'median stim FR1 (Hz)': x.stim_fr1.median(), 'median stim FR2 (Hz)': x.stim_fr2.median(),
                     'median f_stim (Hz)': x.freq.median()})
    return pd.DataFrame(rows), d


def harm_breakdown(t):
    """Baseline non-Critical runs harmed by stimulation: which Critical rule they fall into."""
    h = t[t.harmed]
    tab = h.stim_reason.value_counts().rename('n').to_frame()
    tab['share of harmed'] = tab.n / max(len(h), 1)
    tab['share of baseline non-Critical'] = tab.n / max((~t.base_critical).sum(), 1)
    by_base = pd.crosstab(h.base_phase, h.stim_reason)
    return tab, by_base


def harm_drivers(t, cond, out, tag):
    """Harmed vs not among baseline non-Critical runs: KS Monte Carlo filtering on 28 parameters (no tree: n is small)."""
    c = STIM_CONDITIONS[cond]
    sub = t[~t.base_critical].rename(columns={'amp': c['amp'], 'freq': c['freq']}).copy()
    sub['harm'] = pd.Categorical(np.where(sub.harmed, 'harmed', 'not harmed'), categories=['harmed', 'not harmed'])
    mcf = mcf_ks(sub, 'harm', params=PARAMS + [c['amp'], c['freq']])
    mcf = mcf[mcf.harm == 'harmed']
    out.table(mcf, f'{tag}_mcf', index=False)
    plot_mcf(mcf, 'harm', out, f'{tag}_mcf_heatmap', f'{cond}: parameters separating harmed from not harmed (baseline non-Critical)')
    return mcf


def _bins(x, n):
    b = pd.qcut(x, n, duplicates='drop')
    return b, [f'{max(iv.left, 0):.3g}–{iv.right:.3g}' for iv in b.cat.categories]


def binned_rate(t, mask, outcome, xcol, nbins):
    """Rate of outcome among runs in mask per equal-count bin of xcol (bins over ALL runs of t), with seed SD."""
    b, labels = _bins(t[xcol], nbins)
    d = pd.DataFrame({'bin': b, 'x': t[xcol], 'o': t[outcome].astype(float), SEED_COL: t[SEED_COL]})[np.asarray(mask)]
    g = d.groupby('bin', observed=False)
    cats = b.cat.categories
    per_seed = d.groupby(['bin', SEED_COL], observed=False)['o'].mean().unstack().reindex(cats)   # one row per bin, even if empty
    return pd.DataFrame({'bin': labels, 'x_median': g['x'].median().reindex(cats).values, 'n': g['o'].size().reindex(cats).values,
                         'rate': g['o'].mean().reindex(cats).values, 'seed_sd': per_seed.std(1).values})


def dose_response(outcomes, xcol, out, name, xlabel):
    """P(rescued | baseline Critical) and P(harmed | baseline non-Critical) vs xcol ('amp' or 'freq'), DOSE_BINS
    equal-count bins per condition, seed SD error bars, ACS and DBS on the same axes."""
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, (outcome, elig, lab) in zip(axes, [('rescued', True, f'P({RESCUED_LABEL} | baseline Critical)'),
                                               ('harmed', False, 'P(harmed | baseline non-Critical)')]):
        for cond, t in outcomes.items():
            mask = t.base_critical.values if elig else ~t.base_critical.values
            r = binned_rate(t, mask, outcome, xcol, DOSE_BINS).assign(cond=cond, outcome=outcome)
            rows.append(r)
            ax.errorbar(r.x_median, r.rate, yerr=r.seed_sd, marker='o', capsize=3, lw=2, color=COND_COLORS[cond], label=cond)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(lab)
        ax.set_ylim(0, None)
        ax.legend()
        ax.set_title(lab)
    fig.text(0.5, -0.04, f'{DOSE_BINS} equal-count bins per condition; points at bin medians; error bars = SD over seeds. '
             'Each point averages over all other parameters.', ha='center', fontsize=12, style='italic')
    fig.tight_layout()
    out.fig(fig, name)
    return pd.concat(rows, ignore_index=True)


def stim_grids(t, xcol, ycol, nbins):
    """Per (y bin, x bin) cell (equal-count bins over all runs): P(rescued | baseline Critical), P(harmed | baseline
    non-Critical) and net benefit = (rescued - harmed) per 100 runs in the cell, each with its n."""
    bx, xl = _bins(t[xcol], nbins)
    by, yl = _bins(t[ycol], nbins)
    d = pd.DataFrame({'x': bx, 'y': by, 'r': t.rescued.astype(float), 'h': t.harmed.astype(float), 'c': t.base_critical})
    grid = lambda s, col, f: s.groupby(['y', 'x'], observed=False)[col].agg(f).unstack().values
    return dict(xl=xl, yl=yl,
                P_rescued=grid(d[d.c], 'r', 'mean'), n_rescued=grid(d[d.c], 'r', 'size'),
                P_harmed=grid(d[~d.c], 'h', 'mean'), n_harmed=grid(d[~d.c], 'h', 'size'),
                net_per_100=100 * (grid(d, 'r', 'sum') - grid(d, 'h', 'sum')) / grid(d, 'r', 'size'), n_all=grid(d, 'r', 'size'))


def stim_maps(outcomes, xcol, ycol, out, name, nbins=STIM_MAP_BINS, xlabel=None, ylabel=None):
    """Three rows (P rescued, P harmed, net benefit per 100 runs) x one column per condition; shared colour scale per row."""
    G = {cond: stim_grids(t, xcol, ycol, nbins) for cond, t in outcomes.items()}
    fig, axes = plt.subplots(3, len(G), figsize=(9 * len(G), 23), squeeze=False)
    fig.subplots_adjust(hspace=0.4, wspace=0.3)
    rows = [('P_rescued', 'n_rescued', f'P({RESCUED_LABEL} | baseline Critical)'),
            ('P_harmed', 'n_harmed', 'P(harmed | baseline non-Critical)'),
            ('net_per_100', 'n_all', 'Net benefit: (rescued − harmed) per 100 runs')]
    for r, (pk, nk, lab) in enumerate(rows):
        vals = np.concatenate([g[pk][g[nk] >= MIN_CELL_N] for g in G.values()])
        for k, (cond, g) in enumerate(G.items()):
            ax = axes[r, k]
            xc = xcol(cond) if callable(xcol) else xcol
            yc = ycol(cond) if callable(ycol) else ycol
            if pk == 'net_per_100':                       # diverging scale centred on 0
                lim = max(np.nanmax(np.abs(vals)), 1) if len(vals) else 1
                cmap = plt.get_cmap('RdBu').copy()
                cmap.set_bad('#DDDDDD')
                M = np.ma.masked_where((g[nk] < MIN_CELL_N) | np.isnan(g[pk]), g[pk])
                im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, origin='lower', aspect='auto')
                for i in range(M.shape[0]):
                    for j in range(M.shape[1]):
                        n = int(g[nk][i, j])
                        ax.text(j, i, f'{g[pk][i, j]:+.1f}\nn={n}' if n >= MIN_CELL_N else f'n={n}', ha='center', va='center', fontsize=10)
                ax.set_xticks(range(len(g['xl'])))
                ax.set_xticklabels(g['xl'], rotation=45, ha='right', fontsize=11)
                ax.set_yticks(range(len(g['yl'])))
                ax.set_yticklabels(g['yl'], fontsize=11)
                ax.set_xlabel(xlabel or nice(xc))
                ax.set_ylabel(ylabel or nice(yc))
                ax.set_title(f'{cond}: {lab}', fontsize=14)
            else:
                vmax = max(np.nanmax(vals), 0.05) if len(vals) else 1
                im = draw_prob_grid(ax, g[pk], g[nk], vmax, g['xl'], g['yl'], xlabel or nice(xc), ylabel or nice(yc), f'{cond}: {lab}', fontsize=10)
        fig.colorbar(im, ax=axes[r, :], shrink=0.8, label=lab)
    fig.text(0.5, 0.06, CAVEAT.format(n=MIN_CELL_N), ha='center', fontsize=13, style='italic')
    out.fig(fig, name)
    return G


def grids_table(G):
    """Long table of a stim_grids() result per condition."""
    rows = []
    for cond, g in G.items():
        for i, yl in enumerate(g['yl']):
            for j, xl in enumerate(g['xl']):
                rows.append({'cond': cond, 'y_bin': yl, 'x_bin': xl, **{k: g[k][i, j] for k in
                             ('P_rescued', 'n_rescued', 'P_harmed', 'n_harmed', 'net_per_100', 'n_all')}})
    return pd.DataFrame(rows)


def rho_dependence(outcomes, out, name):
    """P(rescued | baseline Critical) vs rho_max (RHO_BINS equal-count bins), split by ATP low / normal, per condition."""
    rows = []
    fig, ax = plt.subplots(figsize=(10, 6))
    for cond, t in outcomes.items():
        for atp, ls in [('low', '--'), ('normal', '-')]:
            mask = t.base_critical.values & (t.atp_cat == atp).values
            if not mask.any():          # e.g. ATP held constant in this arm: only one ATP category exists
                continue
            r = binned_rate(t, mask, 'rescued', 'rho_max', RHO_BINS).assign(cond=cond, atp_cat=atp)
            rows.append(r)
            ax.errorbar(r.x_median, r.rate, yerr=r.seed_sd, marker='o', ls=ls, capsize=3, lw=2, color=COND_COLORS[cond],
                        label=f'{cond}, ATP {CAT_LABELS["atp_cat"][atp]} µM')
    ax.set_xlabel(nice('rho_max'))
    ax.set_ylabel(f'P({RESCUED_LABEL} | baseline Critical)')
    ax.set_ylim(0, None)
    ax.legend()
    ax.set_title('Pump-capacity dependence of rescue (error bars: SD over seeds)')
    out.fig(fig, name)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- run any arm, pool arms
def run_stim_arm(arm_folder, out_dir=None, prefix=None, show=False, prcc=True):
    """Stimulation analysis (Steps 7 / 7b) for one arm; outputs to <arm>/motif1_stim_results/ (or out_dir).
    Uses the frozen baseline settings and phase reference; stimulation parameters are read from the tables."""
    setup_style()
    arm = os.path.basename(os.path.abspath(arm_folder))
    out = Output(out_dir or os.path.join(arm_folder, STIM_RESULTS_SUBDIR), prefix or f'{arm}_stim_', show=show)
    base, stims, checks = assemble_stim(arm_folder)
    res = {'arm': arm, 'checks': checks, 'outcomes': {}, 'rates': {}}
    for cond, s in stims.items():
        out.table(checks[cond], f'J_param_check_{cond}')
        t = stim_outcomes(base, s, cond)
        t.insert(0, 'arm', arm)
        out.table(t, f'K_outcomes_{cond}', index=False)
        res['outcomes'][cond] = t
        res['rates'][cond] = pd.concat([rate_table(t, 'base_critical', 'rescued').assign(outcome=f'{RESCUED_LABEL} | baseline Critical'),
                                        rate_table(t, 'base_critical', 'reached_normal').assign(outcome='reached Normal | baseline Critical'),
                                        rate_table(t, ~t.base_critical, 'harmed').assign(outcome='harmed | baseline non-Critical'),
                                        rate_table(t.assign(rescued_not_following=t.rescued & ~pyr2_follows_not_pyr1(t)), 'base_critical',
                                                   'rescued_not_following').assign(
                                            outcome=f'{RESCUED_LABEL}, excluding PYR2-follows-stimulus-not-PYR1 | baseline Critical')],
                                       ignore_index=True)
        out.table(res['rates'][cond], f'K_rates_{cond}', index=False)
    o = res['outcomes']
    plot_transitions(o, out, 'K_transition_matrices')
    for by, lab in [('base_reason', 'baseline Critical reason'), ('n_abnormal_stressors', 'number of abnormal stressors'),
                    ('score_group', 'physiology-score group'), ('glu_cat', 'glutamate category'), ('ko_cat', 'Ko category'), ('atp_cat', 'ATP category')]:
        tabs = {cond: rate_table(t, 'base_critical', 'rescued', by=by) for cond, t in o.items()}
        pd.concat([x.assign(cond=c) for c, x in tabs.items()]).to_csv(out.path(f'K_rescued_by_{by}'), index=False)
        plot_rates_by(tabs, out, f'K_rescued_by_{by}', f'Rescued from Critical, by {lab}', f'P({RESCUED_LABEL})')
    res['matched'], res['matched_doses'] = matched_dose(o['ACS'], o['DBS'])
    out.table(res['matched'], 'K_paired_ACS_vs_DBS_matched_dose', index=False)
    out.table(res['matched_doses'], 'K_matched_dose_distributions', index=False)
    for cond, s in stims.items():
        c = STIM_CONDITIONS[cond]
        params = PARAMS + [c['amp'], c['freq']]
        if prcc:
            d = delta_frame(base, s, cond)
            for subset, mask in [('all', np.ones(len(d), bool)), ('baseCritical', d.base_phase.values == 'Critical')]:
                o2 = Output(out.dir, f'{out.prefix}L_{cond}_{subset}_', show=show)
                _, summ, _ = step3_prcc(d[mask], ['d_' + y for y in STIM_DELTA_OUTPUTS], o2, params=params, group_col=None)
                prcc_heatmap(summ, ['d_' + y for y in STIM_DELTA_OUTPUTS], o2, 'prcc_heatmap', f'{arm} {cond}: Δ PRCC ({subset} runs)', params=params)
                res[f'prcc_{cond}_{subset}'] = summ
        res[f'rescue_drivers_{cond}'] = rescue_drivers(o[cond], cond, out, f'L_{cond}_rescue')
        res[f'harm_mcf_{cond}'] = harm_drivers(o[cond], cond, out, f'H_{cond}_harm')
        res[f'mechanism_{cond}'], runs = mechanism_check(o[cond])
        out.table(res[f'mechanism_{cond}'], f'M_mechanism_{cond}', index=False)
        out.table(runs, f'M_mechanism_runs_{cond}', index=False)
        res[f'harm_{cond}'], by_base = harm_breakdown(o[cond])
        out.table(res[f'harm_{cond}'], f'H_harm_breakdown_{cond}')
        out.table(by_base, f'H_harm_by_baseline_phase_{cond}')
    res['dose_amp'] = dose_response(o, 'amp', out, 'D_dose_response_amplitude', 'Stimulation amplitude (µA/cm²)')
    res['dose_freq'] = dose_response(o, 'freq', out, 'D_dose_response_frequency', 'Stimulation frequency (Hz)')
    out.table(pd.concat([res['dose_amp'].assign(x='amplitude'), res['dose_freq'].assign(x='frequency')]), 'D_dose_response', index=False)
    res['maps'] = grids_table(stim_maps(o, 'freq', 'amp', out, 'D_maps_amp_x_freq_5x5',
                                        xlabel='Stimulation frequency (Hz)', ylabel='Stimulation amplitude (µA/cm²)'))
    out.table(res['maps'], 'D_maps_amp_x_freq_5x5', index=False)
    for drv in STIM_DRIVERS:
        if base[drv].nunique() > 1:
            G = stim_maps(o, drv, 'amp', out, f'D_maps_amp_x_{drv}_5x5', ylabel='Stimulation amplitude (µA/cm²)')
            out.table(grids_table(G), f'D_maps_amp_x_{drv}_5x5', index=False)
    res['rho'] = rho_dependence(o, out, 'D_rescue_vs_rho_max_by_ATP')
    out.table(res['rho'], 'D_rescue_vs_rho_max_by_ATP', index=False)
    return res


def collect_stim_outcomes(arm_folders, prefix_fmt='{arm}_stim_', results_subdir=STIM_RESULTS_SUBDIR):
    """Per-run outcome tables of every arm (written by run_stim_arm), stacked."""
    parts = []
    for f in arm_folders:
        arm = os.path.basename(os.path.abspath(f))
        for cond in STIM_CONDITIONS:
            parts.append(pd.read_csv(os.path.join(f, results_subdir, f"{prefix_fmt.format(arm=arm)}K_outcomes_{cond}.csv")))
    return pd.concat(parts, ignore_index=True)


def plot_pooled_restoration(outcomes, out, name):
    """Rescued from Critical vs number of abnormal stressors (0-3), ACS vs DBS, pooled over arms, seed SD error bars."""
    d = outcomes[outcomes.base_critical]
    rows = []
    for (cond, k), x in d.groupby(['cond', 'n_abnormal_stressors']):
        per_seed = x.groupby(SEED_COL).rescued.mean()
        rows.append(dict(cond=cond, n_abnormal_stressors=k, n=len(x), rate=x.rescued.mean(), seed_sd=per_seed.std()))
    tab = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 5))
    for cond, g in tab.groupby('cond'):
        ax.errorbar(g.n_abnormal_stressors, g.rate, yerr=g.seed_sd, marker='o', capsize=4, lw=2, color=COND_COLORS.get(cond), label=cond)
    top = float((tab.rate + tab.seed_sd.fillna(0)).max())
    for k, g in tab.groupby('n_abnormal_stressors'):         # n is the same for both conditions: label it once, under the points
        ax.annotate(f'n={g.n.iloc[0]}', (k, 0), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=9, color='0.35')
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel('Number of abnormal stressors')
    ax.set_ylabel(f'P({RESCUED_LABEL})\n(baseline-Critical runs)')
    ax.set_ylim(0, top * 1.4)
    ax.legend(loc='upper left', frameon=False)
    ax.set_title(f"Rescue vs stressor load, pooled over {outcomes['arm'].nunique()} arms", pad=12)
    fig.tight_layout()
    out.fig(fig, name)
    return tab
