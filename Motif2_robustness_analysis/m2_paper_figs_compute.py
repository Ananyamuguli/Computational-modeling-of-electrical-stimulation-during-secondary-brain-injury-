"""Motif 2 (PYR <- INH) global robustness: tables behind the paper figures.

Reads the frozen per-arm outputs (read-only) and writes CSV tables to tables/.
Mirrors Motif 1's m1_paper_figs_compute.py: PRCC across arms, decision tree, drive x coupling map,
[K+]o,rest x drive, rescue by reason, per-arm rescue, drive / coupling dependence, f relative to the
baseline firing rate, window by number of SBI processes, severity, parameter thirds, interaction screen.

Outcome definitions are the ones in the per-arm tables (motif2_restoration rules, frozen reference):
  moved out of the Critical phase = baseline Critical -> not Critical under stimulation
  harm (worse phase)               = baseline non-Critical -> Critical under stimulation
"""
import os, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))
# paper_figures/ sits inside multiarm_data_baselineACSDBS_motif2/, so the data folder is one level up
DATA = os.environ.get('M2_DATA', os.path.dirname(HERE) + os.sep)
OUT = os.environ.get('M2_TABLES', os.path.join(HERE, 'tables'))
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)
NBOOT = 1000

# folder -> arm name used in the tables (folder Glu_ATP = arm ATP_Glu, Ko_Glu_ATP = Glu_ATP_Ko)
ARMS = {'Glutamate': 'Glu', 'Ko': 'Ko', 'ATP': 'ATP', 'Glu_Ko': 'Glu_Ko', 'Ko_ATP': 'Ko_ATP',
        'Glu_ATP': 'ATP_Glu', 'Ko_Glu_ATP': 'Glu_ATP_Ko'}
ARM_ORDER = ['Glu', 'Ko', 'ATP', 'Glu_Ko', 'Ko_ATP', 'ATP_Glu', 'Glu_ATP_Ko']
N_SBI = {'Glu': 1, 'Ko': 1, 'ATP': 1, 'Glu_Ko': 2, 'Ko_ATP': 2, 'ATP_Glu': 2, 'Glu_ATP_Ko': 3}
KO_VARIED = ['Ko', 'Glu_Ko', 'Ko_ATP', 'Glu_ATP_Ko']
CONDS = ['ACS_both', 'ACS_INH', 'DBS_both', 'DBS_INH']          # file names; labels SIN / PULSE in figures
REASONS = ['silent', 'PYR suppressed', 'INH silent', 'inh. escape', 'ionic failure']
PARAMS = ['Ko_rest', 'Extrasyn_glutamate', 'ATP', 'gNa', 'gK', 'gCl', 'gCas', 'Istim1', 'forward_syn_weight',
          'Nao_rest', 'Nai_rest', 'Ki_rest', 'Cao_rest', 'Cai_rest', 'Cli_rest', 'Clo_rest', 'Mg2', 'rho_max',
          'glia_uptake', 'epsilon_kmax', 'Ukcc2', 'Unkcc1', 'alpha_gabar', 'beta_gabar', 'alpha_nmdar', 'beta_nmdar']
STRESSORS = ['Ko_rest', 'Extrasyn_glutamate', 'ATP']

# binning (same edges as Motif 1 where the parameter is shared)
ISTIM_EDGES = [0.1, 1.7, 3, 4.5, 6, 9]                           # 1.7-3 = nominal
ISTIM_LABELS = ['0.1–1.7', '1.7–3', '3–4.5', '4.5–6', '6–9']
SYN_EDGES = [1, 5, 10, 20, 35, 50, 70]                           # S_syn_GABA; 5-20 = literature range, 15 = operating point
SYN_LABELS = ['1–5', '5–10', '10–20', '20–35', '35–50', '50–70']
KO_EDGES = [2, 3, 3.5, 4.25, 6, 8, 10, 12.01]
KO_LABELS = ['<3', '3–3.5', '3.5–4.25', '4.25–6', '6–8', '8–10', '>10']
GLU_EDGES = [-1, 0.005, 0.1, 0.3, 0.6, 1.01]
GLU_LABELS = ['<0.005', '0.005–0.1', '0.1–0.3', '0.3–0.6', '0.6–1']
ATP_EDGES = [0, 1, 5, 10, 1e9]
ATP_LABELS = ['<1', '1–5', '5–10', '≥10']

# Step 10 dose grid and the SIN-both window (effective region, defined in the 1-SBI-process arms only)
ACS_AMP = [0.5, 2.2, 3.9, 5.6, 7.3, 9.0001]
ACS_F = [0, 10, 20, 50, 100, 150.0001]
DBS_AMP = [1.5, 3.3, 5.1, 6.9, 8.7, 10.5001]
DBS_F = [50, 70, 90, 110, 130, 150.0001]


def save(df, name, index=False):
    df.to_csv(os.path.join(OUT, name + '.csv'), index=index)
    return df


# ------------------------------------------------------------------ load
def load_outcomes():
    rows = []
    for folder, arm in ARMS.items():
        for c in CONDS:
            t = pd.read_csv(os.path.join(DATA, folder, 'motif2_stim_results', f'm2_stim_D3_outcomes_{c}.csv'))
            t['arm'] = arm
            rows.append(t)
    o = pd.concat(rows, ignore_index=True)
    o['n_sbi'] = o.arm.map(N_SBI)
    o['istim_bin'] = pd.cut(o.Istim1, ISTIM_EDGES, labels=ISTIM_LABELS, include_lowest=True)
    o['syn_bin'] = pd.cut(o.forward_syn_weight, SYN_EDGES, labels=SYN_LABELS, include_lowest=True)
    o['ko_bin'] = pd.cut(o.Ko_rest, KO_EDGES, labels=KO_LABELS, right=False)
    o['glu_bin'] = pd.cut(o.Extrasyn_glutamate, GLU_EDGES, labels=GLU_LABELS, right=False)
    o['atp_bin'] = pd.cut(o.ATP, ATP_EDGES, labels=ATP_LABELS, right=False)
    o['base_noncrit'] = ~o.base_critical
    return o


def baseline_view(o):
    b = o[o.cond == 'ACS_both'].copy()          # every condition carries the same baseline columns
    b['cls'] = np.where(~b.base_critical, 'not Critical',
                        np.where(b.base_reason.isin(['inh. escape', 'ionic failure']), 'escape / ionic failure', b.base_reason))
    return b


# ------------------------------------------------------------------ Q1: criticality
def prcc_across_arms():
    rows = []
    for folder, arm in ARMS.items():
        p = pd.read_csv(os.path.join(DATA, folder, 'motif2_baseline_results', 'm2_base_step3_prcc_pooled_summary.csv'))
        p['arm'] = arm
        rows.append(p)
    p = pd.concat(rows, ignore_index=True)
    save(p, 'm2pf_A_prcc_all_arms')
    g = p.groupby(['output', 'param'])
    med = g.PRCC.median().rename('PRCC_median').to_frame()
    med['n_arms'] = g.size()
    med['consistent_all_arms'] = g.influential_and_consistent.all()
    med['PRCC_min'] = g.PRCC.min()
    med['PRCC_max'] = g.PRCC.max()
    med = med.reset_index()
    save(med, 'm2pf_A_prcc_median')
    return p, med


def tree_analysis(b):
    X, y, seed = b[PARAMS].values, b.cls.values, b.seed.values
    kw = dict(max_depth=3, class_weight='balanced', min_samples_leaf=100, random_state=0)
    full = DecisionTreeClassifier(**kw).fit(X, y)
    # leave-one-replicate-out balanced accuracy
    acc = []
    for s in sorted(np.unique(seed)):
        m = DecisionTreeClassifier(**kw).fit(X[seed != s], y[seed != s])
        acc.append(balanced_accuracy_score(y[seed == s], m.predict(X[seed == s])))
    # per-replicate split stability: root and level-2 split variables
    per = []
    for s in sorted(np.unique(seed)):
        m = DecisionTreeClassifier(**kw).fit(X[seed == s], y[seed == s])
        t = m.tree_
        lvl2 = [PARAMS[t.feature[c]] for c in (t.children_left[0], t.children_right[0]) if t.feature[c] >= 0]
        per.append({'seed': s, 'root': PARAMS[t.feature[0]], 'root_thr': t.threshold[0], 'level2': ';'.join(lvl2)})
    per = pd.DataFrame(per)
    t = full.tree_
    full_l2 = [PARAMS[t.feature[c]] for c in (t.children_left[0], t.children_right[0])]
    l2_match = sum(sum(v in r.split(';') for v in full_l2) for r in per.level2)
    nodes = []
    classes = list(full.classes_)
    for i in range(t.node_count):
        counts = t.value[i][0]
        # sklearn stores weighted class fractions when class_weight is set: recover raw counts from the data
        nodes.append({'node': i, 'feature': PARAMS[t.feature[i]] if t.feature[i] >= 0 else '', 'threshold': t.threshold[i],
                      'left': t.children_left[i], 'right': t.children_right[i], 'n': t.n_node_samples[i]})
    nodes = pd.DataFrame(nodes)
    leaf = full.apply(X)
    comp = pd.crosstab(leaf, y)
    comp.index.name = 'node'
    imp = pd.DataFrame({'param': PARAMS, 'gini_importance': full.feature_importances_}).sort_values('gini_importance', ascending=False)
    summ = {'balanced_accuracy_LORO_mean': float(np.mean(acc)), 'balanced_accuracy_LORO_per_seed': [float(a) for a in acc],
            'chance': 1 / len(classes), 'classes': classes, 'root': PARAMS[t.feature[0]], 'root_threshold': float(t.threshold[0]),
            'root_same_in_seeds': int((per.root == PARAMS[t.feature[0]]).sum()),
            'root_thr_range': [float(per[per.root == PARAMS[t.feature[0]]].root_thr.min()), float(per[per.root == PARAMS[t.feature[0]]].root_thr.max())],
            'level2_full': full_l2, 'level2_matches_of_10': int(l2_match)}
    save(nodes, 'm2pf_A_tree_nodes'); save(comp.reset_index(), 'm2pf_A_tree_leaf_composition')
    save(per, 'm2pf_A_tree_per_seed'); save(imp, 'm2pf_SX_tree_importance')
    json.dump(summ, open(os.path.join(OUT, 'm2pf_A_tree_summary.json'), 'w'), indent=1)
    return summ


def drive_coupling_map(b):
    g = b.groupby(['syn_bin', 'istim_bin'], observed=False)
    t = g.apply(lambda x: pd.Series({'n': len(x), 'P_not_Critical': (~x.base_critical).mean() if len(x) else np.nan,
                                     'top_class': x.cls.value_counts().index[0] if len(x) else ''})).reset_index()
    return save(t, 'm2pf_A_drive_x_coupling')


def ko_x_drive(b):
    x = b[b.arm.isin(KO_VARIED)]
    g = x.groupby(['istim_bin', 'ko_bin'], observed=False)
    t = g.apply(lambda d: pd.Series({'n': len(d), 'P_not_Critical': (~d.base_critical).mean() if len(d) else np.nan})).reset_index()
    return save(t, 'm2pf_A_ko_x_drive')


def phase_reason_by_arm(b):
    t = pd.crosstab(b.arm, b.cls, normalize='index').reindex(ARM_ORDER)
    return save(t.reset_index(), 'm2pf_SX_phase_reason_by_arm')


def not_critical_by_category(b):
    rows = []
    for col, cats, src in [('glu_cat', ['normal', 'low-exposure', 'high-exposure'], 'Extrasyn_glutamate'),
                           ('ko_cat', ['low', 'normal', 'high'], 'Ko_rest'),
                           ('atp_cat', ['low', 'normal'], 'ATP')]:
        for arm in ARM_ORDER:
            x = b[b.arm == arm]
            if x[src].nunique() < 3:
                continue
            for c in cats:
                d = x[x[col] == c]
                rows.append({'process': col, 'arm': arm, 'category': c, 'n': len(d), 'P_not_Critical': (~d.base_critical).mean() if len(d) else np.nan})
    return save(pd.DataFrame(rows), 'm2pf_SX_not_critical_by_category')


# ------------------------------------------------------------------ Q2: stimulation
def rate_with_seed_sd(x, mask, outcome):
    d = x[mask]
    r = d[outcome].mean() if len(d) else np.nan
    sd = d.groupby('seed')[outcome].mean().std() if len(d) else np.nan
    return len(d), int(d[outcome].sum()), r, sd


def by_reason(o):
    rows = []
    for c in CONDS:
        x = o[o.cond == c]
        n, k, r, sd = rate_with_seed_sd(x, x.base_critical, 'restored')
        rows.append({'cond': c, 'group': 'all Critical', 'n': n, 'k': k, 'rate': r, 'seed_sd': sd})
        for rs in REASONS:
            n, k, r, sd = rate_with_seed_sd(x, x.base_critical & (x.base_reason == rs), 'restored')
            rows.append({'cond': c, 'group': rs, 'n': n, 'k': k, 'rate': r, 'seed_sd': sd})
        n, k, r, sd = rate_with_seed_sd(x, ~x.base_critical, 'harmed')
        rows.append({'cond': c, 'group': 'Harm (worse phase)', 'n': n, 'k': k, 'rate': r, 'seed_sd': sd})
        n, k, r, sd = rate_with_seed_sd(x, x.base_critical, 'reached_normal')
        rows.append({'cond': c, 'group': 'reached Normal', 'n': n, 'k': k, 'rate': r, 'seed_sd': sd})
    return save(pd.DataFrame(rows), 'm2pf_B_by_reason')


def per_arm(o):
    rows = []
    for c in CONDS:
        for arm in ARM_ORDER + ['all 7 arms']:
            x = o[o.cond == c] if arm == 'all 7 arms' else o[(o.cond == c) & (o.arm == arm)]
            N = len(x)
            crit_base, crit_stim = x.base_critical.sum(), (x.stim_phase == 'Critical').sum()
            ef = x.base_critical & x.base_reason.isin(['inh. escape', 'ionic failure'])
            rows.append({'cond': c, 'arm': arm, 'N': N, 'n_base_crit': int(crit_base),
                         'moved_out': x.restored[x.base_critical].mean(), 'moved_out_sd': x[x.base_critical].groupby('seed').restored.mean().std(),
                         'harm': x.harmed[~x.base_critical].mean(), 'harm_sd': x[~x.base_critical].groupby('seed').harmed.mean().std(),
                         'n_escape_ionic': int(ef.sum()), 'moved_out_escape_ionic': x.restored[ef].mean() if ef.sum() else np.nan,
                         'k_escape_ionic': int(x.restored[ef].sum()),
                         'net_pct_all': 100 * (x.restored.sum() - x.harmed.sum()) / N,
                         'critical_base_pct': 100 * crit_base / N, 'critical_stim_pct': 100 * crit_stim / N,
                         'delta_critical_pct': 100 * (crit_stim - crit_base) / N,
                         'normal_base_pct': 100 * (x.base_phase == 'Normal').mean(), 'normal_stim_pct': 100 * (x.stim_phase == 'Normal').mean()})
    return save(pd.DataFrame(rows), 'm2pf_B_per_arm')


def per_arm_by_reason(o):
    rows = []
    for c in CONDS:
        for arm in ARM_ORDER:
            for rs in REASONS:
                x = o[(o.cond == c) & (o.arm == arm) & o.base_critical & (o.base_reason == rs)]
                rows.append({'cond': c, 'arm': arm, 'reason': rs, 'n': len(x), 'moved_out': x.restored.mean() if len(x) else np.nan})
    return save(pd.DataFrame(rows), 'm2pf_SY_per_arm_by_reason')


def paired_dbs_inh(o):
    """Paired McNemar-type comparison of PULSE INH-only against each other condition, same runs."""
    w = o.pivot_table(index=['arm', 'seed', 'run_id'], columns='cond', values='restored', aggfunc='first')
    meta = o[o.cond == 'DBS_INH'].set_index(['arm', 'seed', 'run_id'])[['base_critical', 'base_reason']]
    w = w.join(meta)
    rows = []
    for grp, m in [('all Critical', w.base_critical), ('escape + ionic failure', w.base_critical & w.base_reason.isin(['inh. escape', 'ionic failure'])),
                   ('silent + PYR suppressed + INH silent', w.base_critical & w.base_reason.isin(['silent', 'PYR suppressed', 'INH silent']))]:
        x = w[m]
        for c in ['ACS_both', 'ACS_INH', 'DBS_both']:
            b_ = int((x.DBS_INH & ~x[c]).sum()); c_ = int((~x.DBS_INH & x[c]).sum())
            p = stats.binomtest(b_, b_ + c_, 0.5).pvalue if b_ + c_ else np.nan
            rows.append({'group': grp, 'vs': c, 'n': len(x), 'DBS_INH': x.DBS_INH.mean(), 'other': x[c].mean(),
                         'only_DBS_INH': b_, 'only_other': c_, 'p_exact': p})
    t = pd.DataFrame(rows)
    t['p_holm'] = multipletests(t.p_exact, method='holm')[1]
    return save(t, 'm2pf_B_paired_DBS_INH')


def drive_coupling_dependence(o):
    rows = []
    for c in CONDS:
        x = o[(o.cond == c) & o.base_critical]
        for var, lab in [('istim_bin', ISTIM_LABELS), ('syn_bin', SYN_LABELS)]:
            for v in lab:
                d = x[x[var] == v]
                rows.append({'cond': c, 'by': var, 'bin': v, 'n': len(d), 'moved_out': d.restored.mean() if len(d) else np.nan,
                             'sd': d.groupby('seed').restored.mean().std() if len(d) else np.nan})
        # trend tests (logistic, arm + seed adjusted)
        for var in ['Istim1', 'forward_syn_weight']:
            m = smf.logit(f'restored ~ np.log({var}) + C(arm) + C(seed)', data=x.assign(restored=x.restored.astype(int))).fit(disp=0)
            rows.append({'cond': c, 'by': 'trend_' + var, 'bin': 'OR per e-fold', 'n': len(x),
                         'moved_out': np.exp(m.params[f'np.log({var})']), 'sd': m.pvalues[f'np.log({var})']})
    return save(pd.DataFrame(rows), 'm2pf_B_drive_coupling_dependence')


def f_relative(o):
    """Does moving out of Critical depend on f relative to the baseline INH or PYR rate?
    Only baseline-Critical runs in which that cell fires (>= 0.5 Hz) at baseline."""
    bins = [0, 0.25, 0.5, 1, 2, 4, 8, np.inf]
    labels = ['≤¼', '¼–½', '½–1', '1–2', '2–4', '4–8', '>8']
    rows, tests = [], []
    for c in CONDS:
        x = o[(o.cond == c) & o.base_critical]
        for cell, col in [('INH', 'base_fr2'), ('PYR', 'base_fr1')]:
            d = x[x[col] >= 0.5].copy()
            d['ratio'] = d.freq / d[col]
            d['rbin'] = pd.cut(d.ratio, bins, labels=labels)
            for v in labels:
                e = d[d.rbin == v]
                rows.append({'cond': c, 'cell': cell, 'bin': v, 'n': len(e), 'moved_out': e.restored.mean() if len(e) else np.nan})
            d = d.assign(y=d.restored.astype(int), lr=np.log(d.ratio), lf=np.log(d.freq), lb=np.log(d[col]))
            m_r = smf.logit('y ~ lr + C(arm) + C(seed)', data=d).fit(disp=0)
            m_f = smf.logit('y ~ lf + lb + C(arm) + C(seed)', data=d).fit(disp=0)
            tests.append({'cond': c, 'cell': cell, 'n': len(d), 'OR_per_e_ratio': np.exp(m_r.params['lr']), 'p_ratio': m_r.pvalues['lr'],
                          'coef_logf': m_f.params['lf'], 'coef_logbase': m_f.params['lb'], 'p_logf': m_f.pvalues['lf'], 'p_logbase': m_f.pvalues['lb'],
                          # a pure ratio effect means coef(log f) = -coef(log base rate); test that equality
                          'p_ratio_restriction': m_f.wald_test('lf + lb = 0', scalar=True).pvalue,
                          'AIC_ratio': m_r.aic, 'AIC_f_and_base': m_f.aic})
    save(pd.DataFrame(rows), 'm2pf_SY_f_relative_bins')
    return save(pd.DataFrame(tests), 'm2pf_SY_f_relative_tests')


def follow_share():
    rows = []
    for folder, arm in ARMS.items():
        t = pd.read_csv(os.path.join(DATA, folder, 'motif2_stim_results', 'm2_stim_D5_follow_stimulus.csv'))
        t['arm'] = arm
        rows.append(t[t.base_reason == 'all'])
    t = pd.concat(rows, ignore_index=True)
    cols = ['INH follows stimulus', 'INH follows (chance, shuffled f)', 'PYR follows stimulus', 'INH follows, PYR does not']
    out = []
    for c, g in t.groupby('cond'):
        w = g.n_restored
        out.append({'cond': c, 'n_moved_out': int(w.sum()), **{k: float((g[k] * w).sum() / w.sum()) for k in cols}})
    return save(pd.DataFrame(out), 'm2pf_B_follow_share')


# ------------------------------------------------------------------ Q3: window
def grid_cells(x, cond):
    amp, f = (ACS_AMP, ACS_F) if cond.startswith('ACS') else (DBS_AMP, DBS_F)
    ai = np.clip(np.digitize(x.amp, amp) - 1, 0, 4)
    fi = np.clip(np.digitize(x.freq, f) - 1, 0, 4)
    return ai * 5 + fi


def load_regions():
    r = pd.read_csv(os.path.join(DATA, 'stim_transfer_m2', 'm2_step10_A1_regions.csv'))
    reg = {}
    for c in CONDS:
        m = r[(r.cond == c) & (r.definition == 'main')]
        reg[(c, 'main')] = sorted(m.cell.tolist())
        reg[(c, 'top20')] = sorted(r[(r.cond == c) & (r.definition == 'top20')].cell.tolist())
    return reg


def enrich(d, nboot=NBOOT):
    """Rescue inside / outside the region among baseline-Critical runs, bootstrap CI over runs."""
    y, ins = d.restored.values.astype(float), d.inside.values
    def ratio(yy, ii):
        a, b = yy[ii].mean() if ii.any() else np.nan, yy[~ii].mean() if (~ii).any() else np.nan
        return a / b if b > 0 else np.nan
    est = ratio(y, ins)
    idx = RNG.integers(0, len(y), (nboot, len(y)))
    bs = np.array([ratio(y[i], ins[i]) for i in idx])
    return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5), y[ins].mean(), y[~ins].mean(), int(ins.sum()), len(y)


def window_by_nsbi(o, reg):
    rows = []
    for c in CONDS:
        x = o[(o.cond == c) & o.base_critical].copy()
        x['cell'] = grid_cells(x, c)
        for defin in ['main', 'top20']:
            cells = reg[(c, defin)]
            if not cells:
                continue
            x['inside'] = x.cell.isin(cells)
            for k in [1, 2, 3]:
                for sub, m in [('all', x.n_sbi == k), ('Istim > 3', (x.n_sbi == k) & (x.Istim1 > 3)), ('Istim ≤ 3', (x.n_sbi == k) & (x.Istim1 <= 3))]:
                    e = enrich(x[m])
                    rows.append({'cond': c, 'region': defin, 'n_cells': len(cells), 'n_sbi': k, 'subset': sub, 'enrichment': e[0], 'lo': e[1], 'hi': e[2],
                                 'rescue_inside': e[3], 'rescue_outside': e[4], 'n_inside': e[5], 'n': e[6]})
    return save(pd.DataFrame(rows), 'm2pf_B_window_by_nsbi')


def severity(o, reg):
    """SIN both: rescue inside / outside the window by severity bin of each SBI process (arms that vary it);
    all conditions: rescue level by severity bin (all doses)."""
    rows, trend = [], []
    procs = [('glu_bin', GLU_LABELS, 'Extrasyn_glutamate', ['Glu', 'Glu_Ko', 'ATP_Glu', 'Glu_ATP_Ko']),
             ('ko_bin', KO_LABELS, 'Ko_rest', KO_VARIED),
             ('atp_bin', ATP_LABELS, 'ATP', ['ATP', 'Ko_ATP', 'ATP_Glu', 'Glu_ATP_Ko'])]
    for c in CONDS:
        x = o[(o.cond == c) & o.base_critical].copy()
        x['cell'] = grid_cells(x, c)
        x['inside'] = x.cell.isin(reg[(c, 'main')]) if c == 'ACS_both' else False
        for col, labs, src, arms in procs:
            d = x[x.arm.isin(arms)]
            for v in labs:
                e = d[d[col] == v]
                r = {'cond': c, 'process': src, 'bin': v, 'n': len(e), 'moved_out_all': e.restored.mean() if len(e) else np.nan}
                if c == 'ACS_both':
                    i, oo = e[e.inside], e[~e.inside]
                    r.update({'n_inside': len(i), 'rescue_inside': i.restored.mean() if len(i) else np.nan,
                              'rescue_outside': oo.restored.mean() if len(oo) else np.nan})
                    r['enrichment'] = r['rescue_inside'] / r['rescue_outside'] if r['rescue_outside'] else np.nan
                rows.append(r)
            # trend test: severity distance from the normal range (ordinal), arm + seed adjusted
            d = d.assign(y=d.restored.astype(int))
            if src == 'Ko_rest':
                order = {'3.5–4.25': 0, '4.25–6': 1, '6–8': 2, '8–10': 3, '>10': 4}       # high side; low side tested separately
                sides = [('high', order), ('low', {'3.5–4.25': 0, '3–3.5': 1, '<3': 2})]
            elif src == 'ATP':
                sides = [('low', {'≥10': 0, '5–10': 1, '1–5': 2, '<1': 3})]
            else:
                sides = [('high', {'<0.005': 0, '0.005–0.1': 1, '0.1–0.3': 2, '0.3–0.6': 3, '0.6–1': 4})]
            for side, mp in sides:
                e = d[d[col].astype(str).isin(mp)].copy()
                e['sev'] = e[col].astype(str).map(mp)
                if c == 'ACS_both':
                    e['ins'] = e.inside.astype(int)
                    m = smf.logit('y ~ sev * ins + C(arm) + C(seed)', data=e).fit(disp=0)
                    trend.append({'cond': c, 'process': src, 'side': side, 'n': len(e), 'OR_sev_outside': np.exp(m.params['sev']), 'p_sev': m.pvalues['sev'],
                                  'OR_sev_x_inside': np.exp(m.params['sev:ins']), 'p_interaction': m.pvalues['sev:ins']})
                else:
                    m = smf.logit('y ~ sev + C(arm) + C(seed)', data=e).fit(disp=0)
                    trend.append({'cond': c, 'process': src, 'side': side, 'n': len(e), 'OR_sev_outside': np.exp(m.params['sev']), 'p_sev': m.pvalues['sev'],
                                  'OR_sev_x_inside': np.nan, 'p_interaction': np.nan})
    save(pd.DataFrame(rows), 'm2pf_B_severity')
    return save(pd.DataFrame(trend), 'm2pf_B_severity_trend')


def interaction_screen(o, reg):
    """SIN both: does a model parameter change the window advantage? logit(rescue) ~ inside * z(param) + arm + seed,
    baseline-Critical runs, all arms; BH over parameters. (Stressors: only arms that vary them.)"""
    x = o[(o.cond == 'ACS_both') & o.base_critical].copy()
    x['ins'] = np.isin(grid_cells(x, 'ACS_both'), reg[('ACS_both', 'main')]).astype(int)
    x['y'] = x.restored.astype(int)
    rows = []
    for p in PARAMS:
        d = x.copy()
        if p in STRESSORS:
            d = d[d[p].groupby(d.arm).transform('nunique') > 5]
        d['z'] = (d[p] - d[p].mean()) / d[p].std()
        m = smf.logit('y ~ ins * z + C(arm) + C(seed)', data=d).fit(disp=0)
        rows.append({'param': p, 'n': len(d), 'OR_interaction_per_SD': np.exp(m.params['ins:z']),
                     'lo': np.exp(m.conf_int().loc['ins:z', 0]), 'hi': np.exp(m.conf_int().loc['ins:z', 1]), 'p': m.pvalues['ins:z'],
                     'OR_main_per_SD': np.exp(m.params['z']), 'p_main': m.pvalues['z']})
    t = pd.DataFrame(rows)
    t['q_BH'] = multipletests(t.p, method='fdr_bh')[1]
    return save(t.sort_values('p'), 'm2pf_SY_interaction_screen')


def thirds_by_nsbi(o, reg, params):
    x = o[(o.cond == 'ACS_both') & o.base_critical].copy()
    x['inside'] = np.isin(grid_cells(x, 'ACS_both'), reg[('ACS_both', 'main')])
    rows = []
    for p in params:
        q = x[p].quantile([1 / 3, 2 / 3]).values
        x['third'] = pd.cut(x[p], [-np.inf, q[0], q[1], np.inf], labels=['L', 'M', 'H'])
        for k in [1, 2, 3]:
            for th in ['L', 'M', 'H']:
                d = x[(x.n_sbi == k) & (x.third == th)]
                i, oo = d[d.inside], d[~d.inside]
                rows.append({'param': p, 'n_sbi': k, 'third': th, 'edges': f'{q[0]:.3g}/{q[1]:.3g}', 'n_inside': len(i),
                             'rescue_inside': i.restored.mean(), 'rescue_outside': oo.restored.mean()})
    return save(pd.DataFrame(rows), 'm2pf_B_thirds_by_nsbi')


def dose_grids():
    g = pd.read_csv(os.path.join(DATA, 'stim_transfer_m2', 'm2_step10_B_cells_5x5.csv'))
    return save(g, 'm2pf_SY_dose_grids_step10')


def main():
    o = load_outcomes()
    b = baseline_view(o)
    nums = {}
    # check against the pooled source tables before anything else
    src = pd.read_csv(os.path.join(DATA, 'motif2_pooled_results', 'm2_pool_F2_rates_pooled.csv'))
    for c in CONDS:
        x = o[o.cond == c]
        mine = x.restored[x.base_critical].mean()
        ref = src[(src.cond == c) & src.outcome.str.startswith('rescued from Critical | baseline')].rate.iloc[0]
        assert abs(mine - ref) < 1e-9, (c, mine, ref)
    nums['critical_pooled'] = float(b.base_critical.mean())
    prcc_across_arms()
    nums['tree'] = tree_analysis(b)
    drive_coupling_map(b); ko_x_drive(b); phase_reason_by_arm(b); not_critical_by_category(b)
    by_reason(o); per_arm(o); per_arm_by_reason(o); paired_dbs_inh(o)
    drive_coupling_dependence(o); f_relative(o); follow_share()
    reg = load_regions()
    json.dump({f'{k[0]}|{k[1]}': v for k, v in reg.items()}, open(os.path.join(OUT, 'm2pf_window_regions.json'), 'w'))
    window_by_nsbi(o, reg); severity(o, reg)
    scr = interaction_screen(o, reg)
    # thirds: the three model parameters (not SBI processes, which are fixed in some arms and have their own
    # severity panel) with the strongest window x parameter interaction (q < 0.05)
    top = [p for p in scr[scr.q_BH < 0.05].param if p not in STRESSORS][:3]
    nums['thirds_params'] = top
    thirds_by_nsbi(o, reg, top)
    dose_grids()
    json.dump(nums, open(os.path.join(OUT, 'm2pf_compute_numbers.json'), 'w'), indent=1, default=str)
    print('done', OUT)


if __name__ == '__main__':
    main()
