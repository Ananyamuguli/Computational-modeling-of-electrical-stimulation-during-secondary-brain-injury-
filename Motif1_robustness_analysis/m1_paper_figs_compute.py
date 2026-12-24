"""Tables behind the Motif 1 robustness paper figures (Fig. A drivers of criticality, Fig. B SIN restoration and window).
Inputs: per-run outcome tables (cached by m1_window_by_parameter.py) and the per-arm pooled PRCC summaries."""
import os, sys
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score

ROOT = sys.argv[1] if len(sys.argv) > 1 else '/mnt/user-data/uploads/multiarm_data_motif1'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/home/claude/analysis/out'
C = pd.read_pickle(f'{OUT}/_cache.pkl')
O, REGION = C['O'], C['REGION']
ARMS = ['Glutamate', 'Ko', 'ATP', 'Glu_Ko', 'ATP_Ko', 'Glu_ATP', 'Glu_ATP_Ko']
DIM = {'Glutamate': 1, 'Ko': 1, 'ATP': 1, 'Glu_Ko': 2, 'ATP_Ko': 2, 'Glu_ATP': 2, 'Glu_ATP_Ko': 3}
SAMPLED = {'Ko_rest': ['Ko', 'Glu_Ko', 'ATP_Ko', 'Glu_ATP_Ko'], 'Extrasyn_glutamate': ['Glutamate', 'Glu_Ko', 'Glu_ATP', 'Glu_ATP_Ko'],
           'ATP': ['ATP', 'ATP_Ko', 'Glu_ATP', 'Glu_ATP_Ko']}
PARAMS = ['Ko_rest', 'Extrasyn_glutamate', 'ATP', 'gNa', 'gK', 'gCl', 'gCas', 'Istim1', 'forward_syn_weight', 'Nao_rest',
          'Nai_rest', 'Ki_rest', 'Cao_rest', 'Cai_rest', 'Cli_rest', 'Clo_rest', 'Mg2', 'rho_max', 'glia_uptake',
          'epsilon_kmax', 'Ukcc2', 'Unkcc1', 'alpha_ampar', 'beta_ampar', 'alpha_nmdar', 'beta_nmdar']
RNG = np.random.default_rng(1)
T = {}

# ---------------------------------------------------------------- A1: PRCC across arms
parts = []
for a in ARMS:
    t = pd.read_csv(f'{ROOT}/{a}/motif1_baseline_results/{a}_baseline_step3_prcc_pooled_summary.csv')
    parts.append(t.assign(arm=a))
P = pd.concat(parts, ignore_index=True)
agg = (P.groupby(['output', 'param'])
       .agg(PRCC_median=('PRCC', 'median'), PRCC_min=('PRCC', 'min'), PRCC_max=('PRCC', 'max'), n_arms=('arm', 'size'),
            n_infl_consistent=('influential_and_consistent', 'sum'),
            same_sign=('PRCC', lambda s: int(max((s > 0).sum(), (s < 0).sum()))))
       .reset_index())
agg['all_arms_consistent'] = agg.n_infl_consistent == agg.n_arms
T['A1_prcc_across_arms'] = agg
T['A1_prcc_per_arm'] = P

# ---------------------------------------------------------------- baseline table (all 35,000 runs)
B = O['ACS'].copy()                         # baseline columns are identical in the ACS and DBS tables
B['cls'] = np.where(B.base_critical, B.base_reason, 'not Critical')
B['cls'] = B.cls.replace({'near-silent': 'silent'})

# A2: decision tree, 4 classes (silent / failure / 1:1 entrained / not Critical), all 26 parameters
X, y = B[PARAMS].values, B.cls.values
tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, class_weight='balanced', random_state=0).fit(X, y)
# leave-one-seed-out balanced accuracy and split stability
cv, roots, lvl1 = [], [], []
for s in sorted(B.seed.unique()):
    tr, te = B.seed != s, B.seed == s
    m = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, class_weight='balanced', random_state=0).fit(X[tr], y[tr])
    cv.append(balanced_accuracy_score(y[te], m.predict(X[te])))
    ms = DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, class_weight='balanced', random_state=0).fit(X[te], y[te])
    tt = ms.tree_
    roots.append((PARAMS[tt.feature[0]], tt.threshold[0]))
    lvl1 += [PARAMS[tt.feature[c]] for c in (tt.children_left[0], tt.children_right[0]) if tt.feature[c] >= 0]
tt = tree.tree_
nodes = []
for i in range(tt.node_count):
    v = tt.value[i][0] * tt.n_node_samples[i]          # sklearn >= 1.4 stores fractions
    counts = {}
    mask = np.ones(len(B), bool)
    nodes.append({'node': i, 'feature': PARAMS[tt.feature[i]] if tt.feature[i] >= 0 else '', 'threshold': tt.threshold[i],
                  'left': tt.children_left[i], 'right': tt.children_right[i], 'n': int(tt.n_node_samples[i])})
NODES = pd.DataFrame(nodes)
# true class counts per node (unweighted)
path = tree.decision_path(X)
classes = ['silent', 'failure', 'entrained', 'not Critical']
for c in classes:
    NODES[f'n_{c}'] = np.asarray(path[y == c].sum(axis=0)).ravel()
NODES['predicted'] = [tree.classes_[np.argmax(tt.value[i][0])] for i in range(tt.node_count)]
T['A2_tree_nodes'] = NODES
T['A2_tree_cv'] = pd.DataFrame({'seed_left_out': sorted(B.seed.unique()), 'balanced_accuracy': cv})
T['A2_tree_seed_splits'] = pd.DataFrame({'seed': sorted(B.seed.unique()), 'root': [r[0] for r in roots],
                                         'root_threshold': [r[1] for r in roots]})
T['A2_tree_level1_counts'] = pd.Series(lvl1).value_counts().rename_axis('param').reset_index(name='n_of_10')
imp = pd.Series(tree.feature_importances_, index=PARAMS).sort_values(ascending=False)
T['A2_tree_importance'] = imp.rename_axis('param').reset_index(name='importance')

# A3: drive x coupling map; A4: Ko x drive
IST = [0, 1.7, 3, 4.5, 6, 9]
W = [0, 6, 12, 24, 36, 47, 70]
B['ist'] = pd.cut(B.Istim1, IST, include_lowest=True)
B['wb'] = pd.cut(B.forward_syn_weight, W, include_lowest=True)
g = B.groupby(['wb', 'ist'], observed=True)
A3 = g.agg(n=('cls', 'size'), P_notC=('base_critical', lambda s: 1 - s.mean()),
           dominant=('cls', lambda s: s.value_counts().index[0]),
           share_dominant=('cls', lambda s: s.value_counts(normalize=True).iloc[0])).reset_index()
A3[['wb', 'ist']] = A3[['wb', 'ist']].astype(str)
T['A3_drive_x_weight'] = A3
K = B[B.arm.isin(SAMPLED['Ko_rest'])].copy()
K['kob'] = pd.cut(K.Ko_rest, [2, 3, 3.5, 4.25, 6, 8, 10, 12], include_lowest=True)
K['drive'] = pd.cut(K.Istim1, [0, 1.7, 3, 6, 9], include_lowest=True, labels=['< 1.7', '1.7–3 (physiological)', '3–6', '6–9'])
A4 = K.groupby(['drive', 'kob'], observed=True).agg(n=('cls', 'size'), P_notC=('base_critical', lambda s: 1 - s.mean()),
                                                     P_silent=('cls', lambda s: (s == 'silent').mean())).reset_index()
A4['kob'] = A4.kob.astype(str)
T['A4_ko_x_drive'] = A4

# ---------------------------------------------------------------- Fig B tables
def rate(x, col='rescued'):
    return x[col].mean() if len(x) else np.nan


rows = []
for c in ['ACS', 'DBS']:
    d = O[c]
    cr = d[d.base_critical]
    for lab, m in [('all Critical', np.ones(len(cr), bool)), ('failure', cr.base_reason == 'failure'),
                   ('1:1 entrained', cr.base_reason == 'entrained'), ('silent', cr.base_reason == 'silent')]:
        x = cr[m]
        ps = x.groupby('seed').rescued.mean()
        rows.append({'cond': c, 'group': lab, 'n': len(x), 'rate': rate(x), 'seed_sd': ps.std(), 'arm_min': x.groupby('arm').rescued.mean().min(),
                     'arm_max': x.groupby('arm').rescued.mean().max()})
    h = d[~d.base_critical]
    ps = h.groupby('seed').harmed.mean()
    rows.append({'cond': c, 'group': 'harmed (healthy runs)', 'n': len(h), 'rate': h.harmed.mean(), 'seed_sd': ps.std(),
                 'arm_min': h.groupby('arm').harmed.mean().min(), 'arm_max': h.groupby('arm').harmed.mean().max()})
T['B1_rescue_by_reason'] = pd.DataFrame(rows)

# B2: per arm, SIN rescue of 1:1-entrained runs inside the < 20 Hz region, by drive; PULSE for comparison
d, dp = O['ACS'], O['DBS']
cr, crp = d[d.base_critical].copy(), dp[dp.base_critical].copy()
cr['inr'] = cr.cell.isin(REGION['ACS'])
rows = []
for a in ARMS + ['all arms']:
    x = cr if a == 'all arms' else cr[cr.arm == a]
    xp = crp if a == 'all arms' else crp[crp.arm == a]
    e, ep = x[x.base_reason == 'entrained'], xp[xp.base_reason == 'entrained']
    f = x[x.base_reason == 'failure']
    rows.append({'arm': a, 'entrained share of Critical': (x.base_reason == 'entrained').mean(),
                 'SIN entrained, all settings': rate(e), 'SIN entrained, < 20 Hz region': rate(e[e.inr]),
                 'SIN entrained, region, Istim1 1.7–3': rate(e[e.inr & e.Istim1.between(1.7, 3)]),
                 'n entrained, region, Istim1 1.7–3': int((e.inr & e.Istim1.between(1.7, 3)).sum()),
                 'SIN entrained, region, Istim1 > 3': rate(e[e.inr & (e.Istim1 > 3)]),
                 'n entrained, region, Istim1 > 3': int((e.inr & (e.Istim1 > 3)).sum()),
                 'PULSE entrained, all settings': rate(ep),
                 'SIN failure, region': rate(f[f.inr]), 'SIN failure, region, Istim1 1.7–3': rate(f[f.inr & f.Istim1.between(1.7, 3)]),
                 'SIN all Critical, region': rate(x[x.inr]),
                 'SIN entrained, region, excl. stimulus-following': rate(e[e.inr], 'rescued') - (e[e.inr].rescued & e[e.inr].follows).mean()})
T['B2_desync_per_arm'] = pd.DataFrame(rows)

# B3 already: wbp_E_rescue_by_drive_reason_freq.csv
# B4: window vs number of stressors and by drive (dimension x drive)
def enrich(x, region, B_=400):
    y, inr, seeds = x.rescued.values.astype(int), x.cell.isin(region).values, x.seed.values
    ri, ro = y[inr].mean() if inr.any() else np.nan, y[~inr].mean() if (~inr).any() else np.nan
    groups = [np.flatnonzero(seeds == s) for s in np.unique(seeds)]
    bs = []
    for _ in range(B_):
        idx = np.concatenate([gg[RNG.integers(0, len(gg), len(gg))] for gg in groups])
        yi, ii = y[idx], inr[idx]
        if ii.any() and (~ii).any() and yi[~ii].mean() > 0:
            bs.append(yi[ii].mean() / yi[~ii].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    return ri, ro, (ri / ro if ro else np.nan), lo, hi


GRID_ACS = ([0.5, 2.2, 3.9, 5.6, 7.3, 9.0], [0.6, 10, 20, 50, 100, 150])
GRID_DBS = ([1.5, 3.3, 5.1, 6.9, 8.7, 10.5], [50, 70, 90, 110, 130, 150])


def own_cells(x, ncell=25, min_n=30):
    r = x.rescued.mean()
    g = x.groupby('cell').rescued.agg(['sum', 'size']).reindex(range(ncell), fill_value=0)
    k, n = g['sum'].values.astype(float), g['size'].values.astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        p = k / n
        z = 1.96
        dd = 1 + z * z / n
        lo = (p + z * z / (2 * n)) / dd - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd
    sel = (n >= min_n) & (p >= 1.5 * r) & (lo > r)
    return int(sel.sum()), np.nanmax(np.where(n >= min_n, p, np.nan)), int((n >= min_n).sum())


rows = []
for c, dd in [('SIN', O['ACS']), ('PULSE', O['DBS'])]:
    crr = dd[dd.base_critical].copy()
    crr['dim'] = crr.arm.map(DIM)
    reg = REGION['ACS' if c == 'SIN' else 'DBS']
    for dimv in [1, 2, 3]:
        for drive, m in [('all', None), ('Istim1 ≤ 3', crr.Istim1 <= 3), ('Istim1 > 3', crr.Istim1 > 3)]:
            x = crr[crr.dim == dimv] if m is None else crr[(crr.dim == dimv) & m]
            ri, ro, e, lo, hi = enrich(x, reg)
            nc, pk, nt = own_cells(x)
            rows.append({'stim': c, 'n_stressors': dimv, 'drive': drive, 'n_crit': len(x), 'rescue': x.rescued.mean(),
                         'inside': ri, 'outside': ro, 'enrichment': e, 'lo': lo, 'hi': hi, 'own_window_cells': nc,
                         'peak_cell': pk, 'cells_testable': nt})
T['B4_window_by_nstressors_and_drive'] = pd.DataFrame(rows)

# B6: window size (own cells) and enrichment by tercile of the dominant parameters, x number of stressors
rows = []
crr = O['ACS'][O['ACS'].base_critical].copy()
crr['dim'] = crr.arm.map(DIM)
for p in ['Istim1', 'forward_syn_weight', 'rho_max']:
    q = crr[p].quantile([1 / 3, 2 / 3]).values
    crr['t'] = np.where(crr[p] <= q[0], 'low', np.where(crr[p] <= q[1], 'mid', 'high'))
    for dimv in [1, 2, 3]:
        for t in ['low', 'mid', 'high']:
            x = crr[(crr.dim == dimv) & (crr.t == t)]
            ri, ro, e, lo, hi = enrich(x, REGION['ACS'], 300)
            nc, pk, nt = own_cells(x)
            rows.append({'param': p, 'tercile': t, 'range': f'{x[p].min():.3g}–{x[p].max():.3g}', 'n_stressors': dimv,
                         'n_crit': len(x), 'rescue': x.rescued.mean(), 'inside': ri, 'outside': ro, 'enrichment': e,
                         'lo': lo, 'hi': hi, 'own_window_cells': nc, 'peak_cell': pk, 'cells_testable': nt})
T['B6_window_by_param_and_nstressors'] = pd.DataFrame(rows)

for k, v in T.items():
    v.to_csv(f'{OUT}/paperfig_{k}.csv', index=False)
pd.to_pickle({'tree': tree, 'PARAMS': PARAMS}, f'{OUT}/_tree.pkl')
print({k: v.shape for k, v in T.items()})
print(T['A2_tree_cv'].balanced_accuracy.round(3).tolist(), T['A2_tree_seed_splits'].to_string())
print(T['A2_tree_level1_counts'].to_string())
print(NODES.to_string())
print(T['B1_rescue_by_reason'].round(4).to_string())
print(T['B2_desync_per_arm'].round(3).to_string())
print(T['B4_window_by_nstressors_and_drive'].round(3).to_string())
print(T['B6_window_by_param_and_nstressors'].round(3).to_string())
