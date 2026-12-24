"""Motif 1 LHS: does the stimulation window depend on model parameters or on stressor severity?

Reads the per-run outcome tables (<arm>/motif1_stim_results/<arm>_stim_K_outcomes_{ACS,DBS}.csv), uses the
Step 10 dose grid and effective-region rule unchanged, and asks for each parameter stratum / stressor-severity bin:
  - overall rescue (level)
  - enrichment of the fixed 1-D region (does the published window still work?)
  - the stratum's own window: cells with rescue >= 1.5 x the stratum's rate and Wilson lower bound above it
  - rescue per frequency bin (ACS) / amplitude bin (DBS)
plus a parameter x region interaction (logistic, arm and seed adjusted) for every sampled parameter.
Primary outcome = rescued from Critical (baseline Critical -> not Critical), as in the paper.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = sys.argv[1] if len(sys.argv) > 1 else '/mnt/user-data/uploads/multiarm_data_motif1'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/home/claude/analysis/out'
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)

ARMS = {'Glutamate': '1-D', 'Ko': '1-D', 'ATP': '1-D', 'Glu_Ko': '2-D', 'ATP_Ko': '2-D', 'Glu_ATP': '2-D', 'Glu_ATP_Ko': '3-D'}
CONDS = ['ACS', 'DBS']
GRID = {'ACS': ([0.5, 2.2, 3.9, 5.6, 7.3, 9.0], [0.6, 10, 20, 50, 100, 150]),        # Step 10 grid
        'DBS': ([1.5, 3.3, 5.1, 6.9, 8.7, 10.5], [50, 70, 90, 110, 130, 150])}
MIN_N = 30
FOLLOW_TOL, FOLLOW_FRACTIONS = 0.10, (1.0, 1 / 2, 1 / 3)
PARAMS = ['Ko_rest', 'Extrasyn_glutamate', 'ATP', 'gNa', 'gK', 'gCl', 'gCas', 'Istim1',
          'forward_syn_weight', 'Nao_rest', 'Nai_rest', 'Ki_rest', 'Cao_rest', 'Cai_rest',
          'Cli_rest', 'Clo_rest', 'Mg2', 'rho_max', 'glia_uptake', 'epsilon_kmax', 'Ukcc2',
          'Unkcc1', 'alpha_ampar', 'beta_ampar', 'alpha_nmdar', 'beta_nmdar']
STRESSOR_ARMS = {'Ko_rest': ['Ko', 'Glu_Ko', 'ATP_Ko', 'Glu_ATP_Ko'],
                 'Extrasyn_glutamate': ['Glutamate', 'Glu_Ko', 'Glu_ATP', 'Glu_ATP_Ko'],
                 'ATP': ['ATP', 'ATP_Ko', 'Glu_ATP', 'Glu_ATP_Ko']}
FOCUS = ['Istim1', 'forward_syn_weight', 'rho_max', 'Ko_rest']
CORE = {'rho_max': (10, 20), 'Istim1': (1.7, 3), 'forward_syn_weight': (6, 12)}


# ---------------------------------------------------------------- helpers
def follows(fr, f):
    fr, f = np.asarray(fr, float), np.asarray(f, float)
    hit = np.zeros(len(fr), bool)
    for k in FOLLOW_FRACTIONS:
        hit |= (f * k > 0) & (np.abs(fr - f * k) <= FOLLOW_TOL * f * k)
    return hit


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def bin_index(x, edges):
    return np.clip(np.searchsorted(edges, x, side='right') - 1, 0, len(edges) - 2)


def load():
    O = {}
    for c in CONDS:
        parts = []
        for a, dim in ARMS.items():
            t = pd.read_csv(f'{ROOT}/{a}/motif1_stim_results/{a}_stim_K_outcomes_{c}.csv')
            t['arm'], t['dim'] = a, dim
            parts.append(t)
        d = pd.concat(parts, ignore_index=True)
        ea, ef = GRID[c]
        d['ai'], d['fi'] = bin_index(d.amp.values, ea), bin_index(d.freq.values, ef)
        d['cell'] = d.ai * (len(ef) - 1) + d.fi
        d['follows'] = follows(d.stim_fr2, d.freq) & ~follows(d.stim_fr1, d.freq)
        O[c] = d
    return O


def cell_table(d, c):
    ea, ef = GRID[c]
    nf = len(ef) - 1
    cr = d[d.base_critical]
    g = cr.groupby('cell').rescued.agg(['sum', 'size']).reindex(range((len(ea) - 1) * nf), fill_value=0)
    lo, hi = wilson(g['sum'], g['size'])
    return pd.DataFrame({'cell': g.index, 'ai': g.index // nf, 'fi': g.index % nf, 'n_crit': g['size'].values,
                         'n_rescued': g['sum'].values, 'P': (g['sum'] / g['size'].replace(0, np.nan)).values,
                         'lo': lo, 'hi': hi})


def region_rule(ct, r):
    ok = ct.n_crit >= MIN_N
    return sorted(int(x) for x in ct.cell[ok & (ct.P >= 1.5 * r) & (ct.lo > r)])


def enrichment(d, region, B=500):
    cr = d[d.base_critical]
    y, inr, seeds = cr.rescued.values.astype(int), cr.cell.isin(region).values, cr.seed.values
    r_in = y[inr].mean() if inr.any() else np.nan
    r_out = y[~inr].mean() if (~inr).any() else np.nan
    groups = [np.flatnonzero(seeds == s) for s in np.unique(seeds)]
    bs = []
    for _ in range(B):
        idx = np.concatenate([g[RNG.integers(0, len(g), len(g))] for g in groups])
        yi, ii = y[idx], inr[idx]
        if ii.any() and (~ii).any() and yi[~ii].mean() > 0:
            bs.append(yi[ii].mean() / yi[~ii].mean())
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
    return dict(n_crit=len(cr), rescue=y.mean(), rescue_in=r_in, rescue_out=r_out,
                enrichment=r_in / r_out if r_out else np.nan, enr_lo=lo, enr_hi=hi)


def window_summary(d, c):
    """the stratum's own window, defined with the Step 10 rule against the stratum's own rescue rate"""
    ct = cell_table(d, c)
    r = d.rescued[d.base_critical].mean()
    reg = region_rule(ct, r)
    ea, ef = GRID[c]
    sel = ct[ct.cell.isin(reg)]
    return dict(own_cells=len(reg), own_region=reg,
                own_fmax=ef[sel.fi.max() + 1] if len(sel) else np.nan,
                own_amp_min=ea[sel.ai.min()] if len(sel) else np.nan,
                peak=ct.P[ct.n_crit >= MIN_N].max(), cells_tested=int((ct.n_crit >= MIN_N).sum()))


def marginal(d, c, by):
    """rescue per frequency bin (by='fi') or amplitude bin (by='ai'), with Wilson CI"""
    cr = d[d.base_critical]
    g = cr.groupby(by).rescued.agg(['sum', 'size'])
    lo, hi = wilson(g['sum'], g['size'])
    return pd.DataFrame({by: g.index, 'n': g['size'].values, 'P': (g['sum'] / g['size']).values, 'lo': lo, 'hi': hi})


def interaction(d, param, region, arms=None):
    """logit(rescued) ~ inr * z + C(arm) + C(seed) among baseline-Critical runs; z = rank-normal score of param.
    Returns main-effect OR (outside region, per SD) and interaction OR (how the region's advantage changes per SD)."""
    x = d[d.base_critical]
    if arms is not None:
        x = x[x.arm.isin(arms)]
    z = stats.norm.ppf((stats.rankdata(x[param]) - 0.5) / len(x))
    f = pd.DataFrame({'y': x.rescued.astype(int).values, 'inr': x.cell.isin(region).astype(int).values,
                      'z': z, 'arm': x.arm.values, 'seed': x.seed.values})
    m1 = smf.logit('y ~ inr * z + C(arm) + C(seed)', f).fit(disp=0)
    m0 = smf.logit('y ~ inr + z + C(arm) + C(seed)', f).fit(disp=0)
    # sign of the interaction in each seed separately
    signs = []
    for s, fs in f.groupby('seed'):
        try:
            signs.append(np.sign(smf.logit('y ~ inr * z + C(arm)', fs).fit(disp=0).params['inr:z']))
        except Exception:
            signs.append(np.nan)
    b, se = m1.params['inr:z'], m1.bse['inr:z']
    bm, sem = m1.params['z'], m1.bse['z']
    return dict(param=param, n=len(f), main_OR=np.exp(bm), main_lo=np.exp(bm - 1.96 * sem), main_hi=np.exp(bm + 1.96 * sem),
                main_p=m1.pvalues['z'], int_OR=np.exp(b), int_lo=np.exp(b - 1.96 * se), int_hi=np.exp(b + 1.96 * se),
                int_p=stats.chi2.sf(2 * (m1.llf - m0.llf), 1),
                seeds_same_sign=int(np.nansum(np.array(signs) == np.sign(b))))


# ---------------------------------------------------------------- run
O = load()
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    LOG.append(s)

# 1) reproduce Step 10 / guide numbers
REGION, R1 = {}, {}
for c in CONDS:
    d = O[c]
    log(f'{c}: pooled rescue {100 * d.rescued[d.base_critical].mean():.2f}%, harm {100 * d.harmed[~d.base_critical].mean():.2f}%')
    d1 = d[d.dim == '1-D']
    R1[c] = d1.rescued[d1.base_critical].mean()
    REGION[c] = region_rule(cell_table(d1, c), R1[c])
    log(f'{c}: r1 = {R1[c]:.4f}; 1-D region cells = {REGION[c]}')
    for dim in ['1-D', '2-D', '3-D']:
        e = enrichment(d[d.dim == dim], REGION[c], B=300)
        log(f'  {dim}: inside {100 * e["rescue_in"]:.1f}% outside {100 * e["rescue_out"]:.1f}% enrichment {e["enrichment"]:.2f} '
            f'({e["enr_lo"]:.2f}-{e["enr_hi"]:.2f})')
crit = O['ACS'][O['ACS'].base_critical]
log('Critical reasons (pooled):', (crit.base_reason.value_counts(normalize=True) * 100).round(1).to_dict())

# 2) window by parameter stratum (terciles, pooled over arms that sample the parameter)
rows, margs, owncells = [], [], []
for c in CONDS:
    d = O[c]
    for p in FOCUS:
        dd = d[d.arm.isin(STRESSOR_ARMS[p])] if p in STRESSOR_ARMS else d
        q = dd[p].quantile([1 / 3, 2 / 3]).values
        strata = [('low', dd[p] <= q[0]), ('mid', (dd[p] > q[0]) & (dd[p] <= q[1])), ('high', dd[p] > q[1])]
        if p in CORE:
            lo_, hi_ = CORE[p]
            strata += [('core', dd[p].between(lo_, hi_))]
        for name, m in strata:
            x = dd[m]
            e = enrichment(x, REGION[c])
            w = window_summary(x, c)
            rows.append({'cond': c, 'param': p, 'stratum': name, 'range': f'{x[p].min():.3g}–{x[p].max():.3g}',
                         **{k: v for k, v in e.items()}, **{k: v for k, v in w.items() if k != 'own_region'}})
            owncells.append({'cond': c, 'param': p, 'stratum': name, 'cells': w['own_region']})
            for reason in ['failure', 'entrained']:
                xr = x[(x.base_reason == reason) | ~x.base_critical]
                er = enrichment(xr, REGION[c], B=200)
                rows.append({'cond': c, 'param': p, 'stratum': f'{name} | {reason}', 'range': '',
                             **{k: v for k, v in er.items()}})
            mm = marginal(x, c, 'fi' if c == 'ACS' else 'ai')
            margs.append(mm.assign(cond=c, param=p, stratum=name))
STRATA = pd.DataFrame(rows)
MARG = pd.concat(margs, ignore_index=True)
OWN = pd.DataFrame(owncells)

# 3) interaction screen over all parameters
irows = []
for c in CONDS:
    for p in PARAMS:
        arms = STRESSOR_ARMS.get(p)
        r = interaction(O[c], p, REGION[c], arms)
        irows.append({'cond': c, **r})
INTER = pd.DataFrame(irows)
for c in CONDS:
    m = INTER.cond == c
    INTER.loc[m, 'int_q'] = multipletests(INTER.loc[m, 'int_p'], method='fdr_bh')[1]
    INTER.loc[m, 'main_q'] = multipletests(INTER.loc[m, 'main_p'], method='fdr_bh')[1]

# 4) severity bins of each stressor (runs of the arms that sample it)
SEV = {'Extrasyn_glutamate': [('normal (<0.005)', 0, 0.005), ('0.005–0.1', 0.005, 0.1), ('0.1–0.3', 0.1, 0.3),
                              ('0.3–0.6', 0.3, 0.6), ('0.6–1.0', 0.6, 1.01)],
       'Ko_rest': [('<3', 0, 3), ('3–3.5', 3, 3.5), ('normal 3.5–4.25', 3.5, 4.25), ('4.25–6', 4.25, 6),
                   ('6–8', 6, 8), ('8–10', 8, 10), ('>10', 10, 13)],
       'ATP': [('<1', 0, 1), ('1–5', 1, 5), ('5–10', 5, 10), ('normal ≥10', 10, 40)]}
srows, smarg = [], []
for c in CONDS:
    d = O[c]
    for p, bins in SEV.items():
        dd = d[d.arm.isin(STRESSOR_ARMS[p])]
        for name, lo, hi in bins:
            x = dd[(dd[p] >= lo) & (dd[p] < hi)]
            e = enrichment(x, REGION[c])
            w = window_summary(x, c)
            srows.append({'cond': c, 'stressor': p, 'bin': name, 'n_runs': len(x),
                          **e, **{k: v for k, v in w.items() if k != 'own_region'}, 'own_region': w['own_region']})
            smarg.append(marginal(x, c, 'fi' if c == 'ACS' else 'ai').assign(cond=c, stressor=p, bin=name))
SEVT = pd.DataFrame(srows)
SEVM = pd.concat(smarg, ignore_index=True)

# severity trend test: region x severity (ordinal bin index, abnormal side only) interaction
trows = []
for c in CONDS:
    d = O[c]
    for p, bins, side in [('Extrasyn_glutamate', SEV['Extrasyn_glutamate'][1:], 'exposed'),
                          ('Ko_rest', SEV['Ko_rest'][3:], 'high'), ('Ko_rest', SEV['Ko_rest'][:3][::-1], 'low (toward 2 mM)'),
                          ('ATP', SEV['ATP'][::-1], 'low (toward 0)')]:
        dd = d[d.arm.isin(STRESSOR_ARMS[p]) & d.base_critical].copy()
        dd['sev'] = np.nan
        for i, (_, lo, hi) in enumerate(bins):
            dd.loc[(dd[p] >= lo) & (dd[p] < hi), 'sev'] = i
        dd = dd.dropna(subset=['sev'])
        f = pd.DataFrame({'y': dd.rescued.astype(int).values, 'inr': dd.cell.isin(REGION[c]).astype(int).values,
                          'sev': dd.sev.values, 'arm': dd.arm.values, 'seed': dd.seed.values})
        m1 = smf.logit('y ~ inr * sev + C(arm) + C(seed)', f).fit(disp=0)
        b, se = m1.params['inr:sev'], m1.bse['inr:sev']
        trows.append({'cond': c, 'stressor': p, 'direction': side, 'n_bins': len(bins), 'n_crit': len(f),
                      'int_OR_per_bin': np.exp(b), 'lo': np.exp(b - 1.96 * se), 'hi': np.exp(b + 1.96 * se),
                      'p': m1.pvalues['inr:sev'], 'main_OR_per_bin': np.exp(m1.params['sev']), 'main_p': m1.pvalues['sev']})
TREND = pd.DataFrame(trows)

# ---------------------------------------------------------------- save
STRATA.to_csv(f'{OUT}/wbp_A_strata_window.csv', index=False)
OWN.to_csv(f'{OUT}/wbp_A_strata_own_region_cells.csv', index=False)
MARG.to_csv(f'{OUT}/wbp_B_marginal_by_stratum.csv', index=False)
INTER.to_csv(f'{OUT}/wbp_C_interaction_screen.csv', index=False)
SEVT.to_csv(f'{OUT}/wbp_D_severity_window.csv', index=False)
SEVM.to_csv(f'{OUT}/wbp_D_severity_marginal.csv', index=False)
TREND.to_csv(f'{OUT}/wbp_D_severity_trend_test.csv', index=False)
pd.to_pickle({'O': O, 'REGION': REGION, 'R1': R1}, f'{OUT}/_cache.pkl')
open(f'{OUT}/wbp_log.txt', 'w').write('\n'.join(LOG))
print('done')
