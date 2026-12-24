"""Motif 2 (PYR <- INH) global robustness: paper figures from the tables written by m2_paper_figs_compute.py.

Layout mirrors Motif 1's m1_paper_figs_plot.py (Fig. A criticality, Fig. B stimulation / window,
Supplementary criticality and stimulation). Motif 2 has four stimulation conditions, so the stimulation
material is split over two supplementary figures.
"""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
T = os.environ.get('M2_TABLES', os.path.join(HERE, 'tables'))
FIGDIR = os.environ.get('M2_FIGS', os.path.join(HERE, 'figs'))
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'legend.frameon': False})

INK, MUTED = '#222222', '#6b6b6b'
PHASE = {'Normal': '#d9f5d9', 'Subcritical': '#ffe0b3', 'Critical': '#ffd9dc'}
NORMAL_BAND = '#d9f5d9'
# Critical-reason colours. PYR suppressed and inhibitory escape are the values of the shared REASONS table
# (figure_scripts/make_reason_figs.py, via figure_style_handoff.md); silent / not Critical as in the Motif 1 robustness
# figures. INH silent and ionic failure: PROVISIONAL - replace with REASONS values when that file is available.
RCOL = {'silent': '#9a9a9a', 'PYR suppressed': '#3b4a8c', 'INH silent': '#8c6bb1', 'inh. escape': '#d93a25',
        'ionic failure': '#1b7f79', 'escape / ionic failure': '#d93a25', 'not Critical': '#7fbf7b'}
RLAB = {'silent': 'silent', 'PYR suppressed': 'PYR suppressed', 'INH silent': 'INH silent', 'inh. escape': 'inhibitory escape',
        'ionic failure': 'ionic failure', 'escape / ionic failure': 'inh. escape / ionic failure', 'not Critical': 'not Critical'}
RLET = {'silent': 'S', 'PYR suppressed': 'P', 'INH silent': 'I', 'escape / ionic failure': 'E', 'not Critical': 'N'}

CONDS = ['ACS_both', 'ACS_INH', 'DBS_both', 'DBS_INH']
CLAB = {'ACS_both': 'SIN-BN', 'ACS_INH': 'SIN-INH', 'DBS_both': 'PULSE-BN', 'DBS_INH': 'PULSE-INH'}
CCOL = {'ACS_both': '#1f7f8a', 'ACS_INH': '#86c5cc', 'DBS_both': '#e39ac0', 'DBS_INH': '#a3346f'}
CMRK = {'ACS_both': 'o', 'ACS_INH': 's', 'DBS_both': '^', 'DBS_INH': 'D'}

ARMS = ['Glu', 'Ko', 'ATP', 'Glu_Ko', 'Ko_ATP', 'ATP_Glu', 'Glu_ATP_Ko']
GLU, KO = r'$[Glu^-]_e$', r'$[K^+]_{o,rest}$'
ALAB = {'Glu': GLU, 'Ko': KO, 'ATP': 'ATP', 'Glu_Ko': GLU + ' + ' + KO, 'Ko_ATP': 'ATP + ' + KO, 'ATP_Glu': GLU + ' + ATP',
        'Glu_ATP_Ko': GLU + ' + ATP + ' + KO, 'all 7 arms': 'all 7 arms'}
KO_FIXED = ['Glu', 'ATP', 'ATP_Glu']

PLAB = {'Istim1': r'$I_{stim}$ (drive)', 'forward_syn_weight': r'$S_{syn_{GABA}}$', 'rho_max': r'$\rho_0$ (pump)',
        'glia_uptake': r'$\rho_{glial\ uptake}$', 'gNa': r'$g_{Na}$', 'gK': r'$g_K$', 'gCas': r'$g_{Ca,s}$', 'gCl': r'$g_{Cl}$',
        'Ko_rest': KO, 'Extrasyn_glutamate': GLU, 'ATP': 'ATP', 'epsilon_kmax': r'$\epsilon_{K,max}$', 'Ukcc2': r'$U_{KCC2}$',
        'Unkcc1': r'$U_{NKCC1}$', 'Nai_rest': r'$[Na^+]_{i,rest}$', 'Nao_rest': r'$[Na^+]_{o,rest}$', 'Ki_rest': r'$[K^+]_{i,rest}$',
        'Cao_rest': r'$[Ca^{2+}]_{o,rest}$', 'Cai_rest': r'$[Ca^{2+}]_{i,rest}$', 'Cli_rest': r'$[Cl^-]_{i,rest}$',
        'Clo_rest': r'$[Cl^-]_{o,rest}$', 'Mg2': r'$Mg^{2+}$', 'alpha_gabar': r'$\alpha_{GABA}$', 'beta_gabar': r'$\beta_{GABA}$',
        'alpha_nmdar': r'$\alpha_{NMDA}$', 'beta_nmdar': r'$\beta_{NMDA}$'}
OLAB = {'firing_rate_pyr1': r'$\Gamma_{PYR}$', 'firing_rate_pyr2': r'$\Gamma_{INH}$', 'log10_FR_ratio': r'log$_{10}$($\Gamma_{PYR}$/$\Gamma_{INH}$)',
        'Isyn_gaba': r'$\langle I_{syn_{GABA}}\rangle$', 'ht_Na_inact_pyr1': r'$\langle h_t\rangle_{PYR}$', 'ht_Na_inact_pyr2': r'$\langle h_t\rangle_{INH}$',
        'EK_drift_pyr1_mean': r'$\langle\Delta E_{K^+}\rangle_{PYR}$', 'EK_drift_pyr2_mean': r'$\langle\Delta E_{K^+}\rangle_{INH}$',
        'Ena_drift_pyr1_mean': r'$\langle\Delta E_{Na^+}\rangle_{PYR}$', 'Ena_drift_pyr2_mean': r'$\langle\Delta E_{Na^+}\rangle_{INH}$'}
TITLE = 'Motif 2 (PYR ← INH)'


def rd(name):
    return pd.read_csv(os.path.join(T, name + '.csv'))


def letter(ax, s, dx=-0.16, dy=1.08):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


def savefig(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIGDIR, f'{name}.{ext}'), dpi=300 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)


# ================================================================== Fig. A: criticality
def panel_prcc(ax, cax):
    med = rd('m2pf_A_prcc_median')
    outs = list(OLAB)
    m = med[med.output.isin(outs)]
    nonstress = [p for p in m.param.unique() if p not in ('Ko_rest', 'Extrasyn_glutamate', 'ATP')]
    strength = m[m.param.isin(nonstress)].groupby('param').PRCC_median.apply(lambda s: s.abs().max()).sort_values(ascending=False)
    rows = ['Istim1', 'Ko_rest'] + [p for p in strength.index if p not in ('Istim1',)][:9] + ['Extrasyn_glutamate', 'ATP']
    rows = list(dict.fromkeys(rows))
    Z = m.pivot(index='param', columns='output', values='PRCC_median').reindex(index=rows, columns=outs)
    C = m.pivot(index='param', columns='output', values='consistent_all_arms').reindex(index=rows, columns=outs)
    NA = m.pivot(index='param', columns='output', values='n_arms').reindex(index=rows, columns=outs)
    im = ax.imshow(Z.values, cmap='RdBu_r', vmin=-0.85, vmax=0.85, aspect='auto')
    for i in range(len(rows)):
        for j in range(len(outs)):
            if C.values[i, j] == True:
                ax.plot(j, i, 'o', ms=2.2, color='k')
    ax.axhline(len(rows) - 2.5, color='k', lw=0.8)
    lab = []
    for p in rows:
        n = int(NA.loc[p].max())
        lab.append(PLAB[p] + (f' ({n} arms)' if n < 7 else ''))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(lab)
    ax.set_xticks(range(len(outs))); ax.set_xticklabels([OLAB[o] for o in outs], rotation=60, ha='right')
    ax.set_title('Drivers of the measures that define the phase', pad=4)
    for s in ax.spines.values(): s.set_visible(True)
    cb = plt.colorbar(im, cax=cax); cb.set_label('PRCC (median of 7 arms)'); cb.outline.set_linewidth(0.5)
    return rows


def panel_tree(ax):
    """Depth-3 tree drawn as in the revised Motif 1 panel: white split boxes, right-angled yes/no branches,
    % not Critical above each leaf (largest in bold), stacked class bars, leaf n underneath."""
    nodes = rd('m2pf_A_tree_nodes').set_index('node')
    comp = rd('m2pf_A_tree_leaf_composition').set_index('node')
    classes = ['silent', 'PYR suppressed', 'INH silent', 'escape / ionic failure', 'not Critical']
    ax.set_xlim(-0.75, 8.2); ax.set_ylim(-0.35, 4.3); ax.axis('off')
    YL = [3.95, 3.3, 2.65]                    # split rows
    pos = {}

    def place(i, x, depth, dx):
        pos[i] = (x, depth)
        r = nodes.loc[i]
        if r.left >= 0:
            place(r.left, x - dx, depth + 1, dx / 2); place(r.right, x + dx, depth + 1, dx / 2)
    place(0, 4.0, 0, 2.0)

    def label(p, v):
        name = {'Istim1': r'$I_{stim}$', 'rho_max': r'$\rho_0$', 'gNa': r'$g_{Na}$', 'gK': r'$g_K$', 'Ko_rest': KO,
                'forward_syn_weight': r'$S_{syn_{GABA}}$'}.get(p, PLAB.get(p, p))
        return f'{label_txt(name)} ≤ {v:.3g}' + (' mM' if p == 'Ko_rest' else '')

    def label_txt(n):
        return n
    box = dict(boxstyle='round,pad=0.32', fc='white', ec=INK, lw=0.6)
    leaves = []
    for i, (x, depth) in pos.items():
        r = nodes.loc[i]
        if r.left < 0:
            leaves.append(i); continue
        y = YL[depth]
        ax.text(x, y, label(r.feature, r.threshold), ha='center', va='center', fontsize=6.3, bbox=box, zorder=3)
        for ch, yn in ((r.left, 'yes'), (r.right, 'no')):
            cx, cd = pos[ch]
            ytop = (YL[cd] + 0.13) if nodes.loc[ch].left >= 0 else 1.86
            ymid = y - 0.27
            ax.plot([x, x, cx, cx], [y - 0.13, ymid, ymid, ytop], color=MUTED, lw=0.5, zorder=1)
            ax.text(cx, ymid - 0.05, yn, ha='center', va='top', fontsize=5.6, color=MUTED,
                    bbox=dict(fc='white', ec='none', pad=0.3), zorder=2)
    leaves = sorted(leaves, key=lambda k: pos[k][0])
    fr = {i: comp.loc[i].reindex(classes).fillna(0) for i in leaves}
    pnc = {i: fr[i]['not Critical'] / fr[i].sum() for i in leaves}
    best = max(pnc, key=pnc.get)
    w, h0, hb = 0.62, 0.12, 1.33
    for i in leaves:
        x = pos[i][0]; c = fr[i]; n = c.sum(); y0 = h0
        for cl in classes:
            ax.add_patch(Rectangle((x - w / 2, y0), w, c[cl] / n * hb, color=RCOL[cl], lw=0))
            y0 += c[cl] / n * hb
        ax.text(x, 1.55, f'{100 * pnc[i]:.0f}%', ha='center', va='bottom', fontsize=6.3, color='#2e8b2e',
                fontweight='bold' if i == best else 'normal')
        ax.text(x, -0.05, f'{int(n):,}', ha='center', va='top', fontsize=5.6, color=MUTED)
    ax.text(-0.75, 1.55, 'not\nCritical', ha='left', va='bottom', fontsize=5.6, color='#2e8b2e')
    ax.text(-0.75, -0.05, 'n', ha='left', va='top', fontsize=5.6, color=MUTED)
    hs = [Rectangle((0, 0), 1, 1, color=RCOL[c]) for c in classes]
    ax.legend(hs, [RLAB[c] for c in classes], loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=5, fontsize=5.6,
              handlelength=1, handleheight=0.8, columnspacing=0.9, handletextpad=0.4)
    ax.set_title('Decision tree for baseline runs', pad=14)


def panel_drive_coupling(ax, cax):
    t = rd('m2pf_A_drive_x_coupling')
    syn = ['1–5', '5–10', '10–20', '20–35', '35–50', '50–70']; ist = ['0.1–1.7', '1.7–3', '3–4.5', '4.5–6', '6–9']
    Z = t.pivot(index='syn_bin', columns='istim_bin', values='P_not_Critical').reindex(index=syn, columns=ist) * 100
    L = t.pivot(index='syn_bin', columns='istim_bin', values='top_class').reindex(index=syn, columns=ist)
    im = ax.imshow(Z.values, origin='lower', cmap='Greens', vmin=0, vmax=max(40, np.nanmax(Z.values)), aspect='auto')
    for i in range(len(syn)):
        for j in range(len(ist)):
            v = Z.values[i, j]
            ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=6, color='white' if v > 25 else INK)
            cl = L.values[i, j]
            ax.text(j + 0.42, i + 0.4, RLET.get(cl, '?'), ha='right', va='top', fontsize=4.8, color=RCOL.get(cl, INK), fontweight='bold')
    # literature range S_syn_GABA 5-20 x nominal I_stim 1.7-3; operating point (I_stim 2, S_syn_GABA 15)
    ax.add_patch(Rectangle((0.5, 0.5), 1, 2, fill=False, ec='#e07b00', lw=1.1))
    ax.set_xticks(range(len(ist))); ax.set_xticklabels(ist); ax.set_yticks(range(len(syn))); ax.set_yticklabels(syn)
    ax.set_xlabel(r'$I_{stim}$ (µA/cm²)'); ax.set_ylabel(r'$S_{syn_{GABA}}$')
    ax.set_title(r'$I_{stim}$ vs. synaptic strength', pad=4)
    for s in ax.spines.values(): s.set_visible(True)
    cb = plt.colorbar(im, cax=cax); cb.set_label('P(not Critical) (%)'); cb.outline.set_linewidth(0.5)


def panel_ko_drive(ax):
    t = rd('m2pf_A_ko_x_drive')
    ko = ['<3', '3–3.5', '3.5–4.25', '4.25–6', '6–8', '8–10', '>10']
    cols = {'0.1–1.7': '#c6dbef', '1.7–3': '#d95f0e', '3–4.5': '#6baed6', '4.5–6': '#3182bd', '6–9': '#08306b'}
    for ib, c in cols.items():
        d = t[t.istim_bin == ib].set_index('ko_bin').reindex(ko)
        lab = r'$I_{stim}$ ' + ib + (' (nominal)' if ib == '1.7–3' else '')
        ax.plot(range(len(ko)), d.P_not_Critical * 100, marker='o', ms=3, lw=1.2, color=c, ls='--' if ib == '1.7–3' else '-', label=lab)
    ax.axvspan(1.5, 2.5, color=NORMAL_BAND, zorder=0)
    ax.set_xticks(range(len(ko))); ax.set_xticklabels(ko, rotation=30)
    ax.set_xlabel(KO + ' (mM)'); ax.set_ylabel('P(not Critical) (%)')
    ax.set_title('Share of non-Critical runs vs. ' + KO, pad=4)
    ax.legend(loc='upper left', fontsize=5.6)
    ax.set_ylim(0, None)


def fig_A():
    fig = plt.figure(figsize=(7.4, 6.6))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.42, left=0.14, right=0.97, top=0.9, bottom=0.08)
    ax = fig.add_axes([0.14, 0.53, 0.25, 0.34]); cax = fig.add_axes([0.405, 0.6, 0.012, 0.25])
    panel_prcc(ax, cax); letter(ax, 'A', dx=-0.5)
    ax = fig.add_axes([0.5, 0.52, 0.47, 0.37]); panel_tree(ax); letter(ax, 'B', dx=-0.03)
    ax = fig.add_axes([0.14, 0.09, 0.27, 0.3]); cax = fig.add_axes([0.43, 0.09, 0.012, 0.3])
    panel_drive_coupling(ax, cax); letter(ax, 'C', dx=-0.3)
    ax = fig.add_axes([0.58, 0.09, 0.38, 0.3]); panel_ko_drive(ax); letter(ax, 'D', dx=-0.2)
    fig.suptitle(f'{TITLE}: what makes the motif Critical across parameter space (7 SBI-process arms, 35,000 runs)', x=0.02, ha='left', fontsize=8)
    savefig(fig, 'Fig_M2_robustness_A_criticality')


# ================================================================== Fig. B: stimulation and window
def panel_by_reason(ax):
    t = rd('m2pf_B_by_reason')
    groups = ['all Critical', 'silent', 'PYR suppressed', 'INH silent', 'inh. escape', 'ionic failure']
    xl = ['all', 'silent', 'PYR\nsupp.', 'INH\nsilent', 'inh.\nesc.', 'ionic\nfail.']
    w = 0.2
    for k, c in enumerate(CONDS):
        d = t[t.cond == c].set_index('group').reindex(groups)
        x = np.arange(len(groups)) + (k - 1.5) * w
        ax.bar(x, d.rate * 100, w, color=CCOL[c], label=CLAB[c], yerr=d.seed_sd * 100, error_kw=dict(lw=0.5, capsize=1))
    for gi in (4, 5):
        d = t[(t.cond == 'DBS_INH') & (t.group == groups[gi])].iloc[0]
        v, e = d.rate * 100, d.seed_sd * 100
        ax.text(gi + 1.5 * w, v + e + 1.5, f'{v:.0f}', ha='center', va='bottom', fontsize=6, color=CCOL['DBS_INH'], fontweight='bold')
    ax.set_ylim(0, 72)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(xl, fontsize=5.8)
    ax.set_ylabel('Moved out of the Critical phase (%)')
    ax.set_xlabel('Baseline Critical\nphase reason', fontsize=7)
    ax.set_title('Phase reasons corrected\nby each strategy', pad=4)


def panel_tradeoff(ax):
    """Benefit against harm for the four conditions: pooled (large, replicate SD) and per arm (small)."""
    r = rd('m2pf_B_by_reason'); a = rd('m2pf_B_per_arm')
    for c in CONDS:
        d = a[(a.cond == c) & (a.arm != 'all 7 arms')]
        ax.scatter(d.harm * 100, d.moved_out * 100, marker=CMRK[c], s=9, color=CCOL[c], alpha=0.35, lw=0, zorder=2)
        m = r[(r.cond == c) & (r.group == 'all Critical')].iloc[0]; h = r[(r.cond == c) & (r.group == 'Harm (worse phase)')].iloc[0]
        ax.errorbar(h.rate * 100, m.rate * 100, xerr=h.seed_sd * 100, yerr=m.seed_sd * 100, fmt=CMRK[c], ms=6.5, color=CCOL[c],
                    mec='k', mew=0.5, lw=0.7, capsize=1.5, zorder=4, label=CLAB[c])
        p = a[(a.cond == c) & (a.arm == 'all 7 arms')].iloc[0]
        n_better = int((d.delta_critical_pct < 0).sum())
        lab = {'ACS_both': (24.6, 11.8, 'center'), 'ACS_INH': (13.2, 13.4, 'center'), 'DBS_both': (11.2, 5.4, 'center'), 'DBS_INH': (20.5, 5.4, 'center')}[c]
        ax.annotate(CLAB[c], xy=(h.rate * 100, m.rate * 100), xytext=lab[:2],
                    fontsize=5.3, color=CCOL[c] if c != 'DBS_both' else '#b0457d', ha=lab[2], va='center', fontweight='bold',
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.4, shrinkA=2, shrinkB=4), zorder=5)
    ax.set_xlim(8.5, 29); ax.set_ylim(2.5, 14.5)
    ax.set_xlabel('Harm (worse phase): non-Critical runs\npushed into Critical (%)')
    ax.set_ylabel('Moved out of the Critical phase (%)')
    ax.set_title('Benefit vs. harm', pad=4)


def panel_net_per_arm(ax):
    t = rd('m2pf_B_per_arm')
    rows = ARMS + ['all 7 arms']; y = np.arange(len(rows))[::-1]
    for k, c in enumerate(CONDS):
        d = t[t.cond == c].set_index('arm').reindex(rows)
        ax.scatter(d.delta_critical_pct, y + (1.5 - k) * 0.14, marker=CMRK[c], s=13, color=CCOL[c], label=CLAB[c], zorder=3, lw=0)
    ax.axvline(0, color=INK, lw=0.6)
    ax.axhspan(-0.5, 0.5, color='#f2f2f2', zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([ALAB[r] + (' †' if r in KO_FIXED else '') for r in rows], fontsize=5.8)
    ax.set_xlim(-4.8, 3.0)
    ax.set_xlabel('Change in Critical share')
    ax.set_title('Change in criticality', pad=4)


def panel_per_arm(ax):
    t = rd('m2pf_B_per_arm')
    rows = ARMS + ['all 7 arms']
    y = np.arange(len(rows))[::-1]
    d = t[t.cond == 'DBS_INH'].set_index('arm').reindex(rows)
    others = t[t.cond != 'DBS_INH'].groupby('arm').moved_out_escape_ionic.max().reindex(rows)
    for yi, r in zip(y, rows):
        ax.plot([d.moved_out.loc[r] * 100, d.moved_out_escape_ionic.loc[r] * 100], [yi, yi], color='#cccccc', lw=0.8, zorder=1)
    ax.scatter(d.moved_out_escape_ionic * 100, y, s=16, color=CCOL['DBS_INH'], zorder=3, label='PULSE-INH: inh. escape + ionic failure')
    ax.scatter(d.moved_out * 100, y, s=16, facecolor='white', edgecolor=CCOL['DBS_INH'], lw=0.9, zorder=3, label='PULSE-INH: all Critical runs')
    ax.scatter(others * 100, y, s=12, marker='|', color=INK, lw=1, zorder=2, label='best other condition: inh. escape + ionic failure')
    ax.set_yticks(y); ax.set_yticklabels([ALAB[r] + (' †' if r in KO_FIXED else '') for r in rows], fontsize=6)
    ax.set_xlim(0, 65); ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_xlabel('Moved out of the Critical phase (%)')
    ax.set_title('PULSE-INH, per arm', pad=4)
    ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.17), fontsize=5.4, handletextpad=0.3)


def panel_drive(ax1, ax2):
    t = rd('m2pf_B_drive_coupling_dependence')
    for ax, by, labs, xlab in [(ax1, 'istim_bin', ['0.1–1.7', '1.7–3', '3–4.5', '4.5–6', '6–9'], r'$I_{stim}$ (µA/cm²)'),
                               (ax2, 'syn_bin', ['1–5', '5–10', '10–20', '20–35', '35–50', '50–70'], r'$S_{syn_{GABA}}$')]:
        for c in CONDS:
            d = t[(t.cond == c) & (t.by == by)].set_index('bin').reindex(labs)
            ax.errorbar(range(len(labs)), d.moved_out * 100, yerr=d.sd * 100, marker=CMRK[c], ms=3, lw=1, color=CCOL[c], label=CLAB[c], capsize=1, elinewidth=0.5)
        band = (0.5, 1.5) if by == 'istim_bin' else (0.5, 2.5)
        ax.axvspan(*band, color=NORMAL_BAND, zorder=0)
        ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=65, fontsize=5.3); ax.set_xlabel(xlab)
        ax.set_ylim(0, 19)
    ax1.set_ylabel('Moved out of Critical (%)')
    ax2.set_yticklabels([])
    ax1.set_title(r'$I_{stim}$, $S_{syn_{GABA}}$', pad=4, loc='left')


def panel_window_nsbi(ax):
    t = rd('m2pf_B_window_by_nsbi')
    spec = [(('ACS_both', 'main', 'all'), CCOL['ACS_both'], 'o', True, 'SIN-BN, all runs', -0.2),
            (('ACS_both', 'main', 'Istim > 3'), '#0b3d4a', 'o', True, r'SIN-BN, $I_{stim}$ > 3', -0.07),
            (('ACS_both', 'main', 'Istim ≤ 3'), '#d95f0e', 'o', False, r'SIN-BN, $I_{stim}$ ≤ 3', 0.06),
            (('DBS_INH', 'main', 'all'), CCOL['DBS_INH'], 'D', True, 'PULSE-INH (1-cell region)', 0.2)]
    for (c, reg, sub), col, mk, filled, lab, dx in spec:
        d = t[(t.cond == c) & (t.region == reg) & (t.subset == sub)].set_index('n_sbi')
        x = np.array([1, 2, 3]) + dx
        ax.errorbar(x, d.enrichment, yerr=[d.enrichment - d.lo, d.hi - d.enrichment], fmt=mk, ms=4, color=col, mfc=col if filled else 'white',
                    mew=0.9, capsize=1.5, lw=0.8, label=lab)
    ax.axhline(1, color=MUTED, lw=0.5, ls='--')
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(['1 process\n(defines window)', '2', '3'])
    ax.set_xlabel('Number of SBI processes\nsampled together'); ax.set_ylabel('Window enrichment\n(moved out inside / outside)')
    ax.set_xlim(0.55, 3.5); ax.set_ylim(0, 6.2)
    ax.set_title('Enrichment analysis', pad=4)
    ax.legend(loc='upper right', fontsize=5.3)


def panel_severity(axs):
    s = rd('m2pf_B_severity')
    spec = [('Extrasyn_glutamate', ['0.005–0.1', '0.1–0.3', '0.3–0.6', '0.6–1'], GLU + ' (mM)', None),
            ('Ko_rest', ['<3', '3–3.5', '3.5–4.25', '4.25–6', '6–8', '8–10', '>10'], KO + ' (mM)', 2),
            ('ATP', ['<1', '1–5', '5–10', '≥10'], 'ATP (µM)', 3)]
    for ax, (p, labs, xl, nidx) in zip(axs, spec):
        a = s[(s.cond == 'ACS_both') & (s.process == p)].set_index('bin').reindex(labs)
        b = s[(s.cond == 'DBS_INH') & (s.process == p)].set_index('bin').reindex(labs)
        x = np.arange(len(labs))
        ax.plot(x, a.rescue_inside * 100, 'o-', ms=3, lw=1.1, color=CCOL['ACS_both'])
        ax.plot(x, a.rescue_outside * 100, 'o-', ms=3, lw=1.1, color='#9fcfd4')
        ax.plot(x, b.moved_out_all * 100, 'D--', ms=2.6, lw=0.9, color=CCOL['DBS_INH'])
        if nidx is not None:
            ax.axvspan(nidx - 0.4, nidx + 0.4, color=NORMAL_BAND, zorder=0)
        lab_ = ['N' if i == nidx else l for i, l in enumerate(labs)]
        ax.set_xticks(x); ax.set_xticklabels(lab_, rotation=60, fontsize=5.3); ax.set_xlabel(xl, fontsize=6)
        ax.set_ylim(0, 36)
    axs[0].set_ylabel('Moved out of Critical (%)')
    axs[0].text(1.5, 30, 'SIN-BN,\ninside window', fontsize=5.2, color=CCOL['ACS_both'], ha='center')
    axs[0].text(1.5, 11.5, 'outside', fontsize=5.2, color='#6fb3ba', ha='center')
    axs[0].text(1.5, 2.0, 'PULSE-INH,\nall doses', fontsize=5.2, color=CCOL['DBS_INH'], ha='center')
    for ax in axs[1:]:
        ax.set_yticklabels([])
    axs[0].set_title('SBI-process severity', pad=4, loc='left')


def panel_thirds(ax):
    t = rd('m2pf_B_thirds_by_nsbi')
    params = list(dict.fromkeys(t.param))
    cols = {1: '#0b3d4a', 2: '#4a7fbf', 3: '#8fb3e0'}
    mk = {1: 'o', 2: 's', 3: '^'}
    for i, p in enumerate(params):
        for k in (1, 2, 3):
            d = t[(t.param == p) & (t.n_sbi == k)].set_index('third').reindex(['L', 'M', 'H'])
            x = i * 1.2 + np.array([-0.3, 0, 0.3])
            ax.plot(x, d.rescue_inside * 100, marker=mk[k], ms=3, lw=1, color=cols[k], label=f'{k} SBI process' + ('es' if k > 1 else '') if i == 0 else None)
        ax.text(i * 1.2, -4.2, PLAB[p].replace(' (drive)', ''), ha='center', fontsize=6.5)
        for xx, l in zip(i * 1.2 + np.array([-0.3, 0, 0.3]), 'LMH'):
            ax.text(xx, -1.6, l, ha='center', fontsize=4.8, color=MUTED)
    ax.set_xticks([]); ax.spines['bottom'].set_visible(False)
    ax.set_ylim(0, 42); ax.set_xlim(-0.6, len(params) * 1.2 - 0.6)
    ax.set_ylabel('SIN-BN: moved out inside\nthe < 20 Hz window (%)')
    ax.set_title('Model parameters and SBI processes', pad=4)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=5.3, handletextpad=0.3, columnspacing=0.8)


def fig_B():
    n_crit = int(rd('m2pf_B_by_reason').query("cond == 'ACS_both' and group == 'all Critical'").n.iloc[0])
    fig = plt.figure(figsize=(8.8, 7.0))
    ax = fig.add_axes([0.065, 0.56, 0.2, 0.3]); panel_tradeoff(ax)
    ax = fig.add_axes([0.4, 0.56, 0.12, 0.3]); panel_net_per_arm(ax)
    ax = fig.add_axes([0.6, 0.56, 0.16, 0.3]); panel_by_reason(ax)
    a1 = fig.add_axes([0.81, 0.56, 0.08, 0.3]); a2 = fig.add_axes([0.9, 0.56, 0.08, 0.3]); panel_drive(a1, a2)
    for lx, l in ((0.012, 'A'), (0.285, 'B'), (0.55, 'C'), (0.765, 'D')):
        fig.text(lx, 0.905, l, fontsize=10, fontweight='bold', va='bottom')
    h = [Line2D([], [], color=CCOL[c], marker=CMRK[c], ms=4, lw=1) for c in CONDS]
    fig.legend(h, [CLAB[c] for c in CONDS], loc='upper center', bbox_to_anchor=(0.5, 0.97), ncol=4, fontsize=6.5, handlelength=1.8, columnspacing=1.6)
    ax = fig.add_axes([0.07, 0.09, 0.23, 0.3]); panel_window_nsbi(ax); letter(ax, 'E', dx=-0.3)
    axs = [fig.add_axes([x0, 0.09, w, 0.3]) for x0, w in ((0.39, 0.075), (0.475, 0.11), (0.595, 0.065))]; panel_severity(axs); letter(axs[0], 'F', dx=-0.75)
    ax = fig.add_axes([0.76, 0.13, 0.22, 0.26]); panel_thirds(ax); letter(ax, 'G', dx=-0.35)
    fig.suptitle(f'{TITLE}: what each stimulation condition achieves, and whether the window changes '
                 f'(7 arms, {n_crit:,} baseline-Critical runs)', x=0.02, y=0.995, ha='left', fontsize=8)
    savefig(fig, 'Fig_M2_robustness_B_stimulation_window')


# ================================================================== Supplementary: criticality
def fig_SX():
    p = rd('m2pf_A_prcc_all_arms')
    med = rd('m2pf_A_prcc_median')
    key = med[(med.consistent_all_arms) & med.output.isin(list(OLAB))].copy()
    key['a'] = key.PRCC_median.abs()
    key = key.sort_values('a', ascending=False).head(6)
    fig = plt.figure(figsize=(8.0, 6.6))
    ax = fig.add_axes([0.2, 0.58, 0.22, 0.32])
    colors = ['#2456a6', '#7a3e9d', '#c8811b', '#15803d', '#6b6b6b', '#d93a25']
    mk = ['o', 's', 'D', '^', 'v', 'P']
    y = np.arange(len(ARMS))[::-1]
    for k, (_, r) in enumerate(key.iterrows()):
        d = p[(p.output == r.output) & (p.param == r.param)].set_index('arm').reindex(ARMS)
        ax.errorbar(d.PRCC, y + (k - 2.5) * 0.07, xerr=[d.PRCC - d.CI_low, d.CI_high - d.PRCC], fmt=mk[k], ms=3, color=colors[k], lw=0.6,
                    label=f'{PLAB[r.param]} → {OLAB[r.output]}')
    ax.axvline(0, color=MUTED, lw=0.5); ax.axvline(-0.2, color=INK, lw=0.5, ls=':'); ax.axvline(0.2, color=INK, lw=0.5, ls=':')
    ax.set_yticks(y); ax.set_yticklabels([ALAB[a] for a in ARMS]); ax.set_xlim(-1, 1); ax.set_xlabel('PRCC (95% CI)')
    ax.set_title('Same drivers in every arm', pad=4)
    ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.17), ncol=2, fontsize=5.2)
    fig.text(0.02, 0.935, 'A', fontsize=10, fontweight='bold')
    ax = fig.add_axes([0.52, 0.58, 0.12, 0.32])
    imp = rd('m2pf_SX_tree_importance')
    imp = imp[imp.gini_importance > 0.005]
    ax.barh(range(len(imp))[::-1], imp.gini_importance, color='#6b6b6b')
    ax.set_yticks(range(len(imp))[::-1]); ax.set_yticklabels([PLAB[q] for q in imp.param])
    ax.set_xlabel('Gini importance'); ax.set_title('Tree importance', pad=4)
    fig.text(0.44, 0.935, 'B', fontsize=10, fontweight='bold')
    ax = fig.add_axes([0.83, 0.58, 0.15, 0.32])
    t = rd('m2pf_SX_phase_reason_by_arm').set_index('arm').reindex(ARMS)
    classes = ['silent', 'PYR suppressed', 'INH silent', 'escape / ionic failure', 'not Critical']
    left = np.zeros(len(ARMS))
    for cl in classes:
        ax.barh(y, t[cl] * 100, left=left, color=RCOL[cl], height=0.7, label=RLAB[cl]); left += t[cl].values * 100
    ax.set_yticks(y); ax.set_yticklabels([ALAB[a] for a in ARMS]); ax.set_xlabel('Share of runs (%)'); ax.set_xlim(0, 100)
    ax.set_title('Baseline phase-reason per arm', pad=4)
    ax.legend(loc='upper center', bbox_to_anchor=(0.3, -0.17), ncol=2, fontsize=5.2)
    fig.text(0.68, 0.935, 'C', fontsize=10, fontweight='bold')
    c = rd('m2pf_SX_not_critical_by_category')
    spec = [('glu_cat', ['low-exposure', 'high-exposure'], ['low', 'high'], GLU + ' (low 0.005–0.1, high > 0.1 mM)', ['Glu', 'Glu_Ko', 'ATP_Glu', 'Glu_ATP_Ko']),
            ('ko_cat', ['low', 'normal', 'high'], ['low', 'normal', 'high'], KO + ' (< 3.5, 3.5–4.25, > 4.25 mM)', ['Ko', 'Glu_Ko', 'Ko_ATP', 'Glu_ATP_Ko']),
            ('atp_cat', ['low', 'normal'], ['low', 'normal'], r'ATP (< 10, ≥ 10 µM)', ['ATP', 'Ko_ATP', 'ATP_Glu', 'Glu_ATP_Ko'])]
    am = ['o', 's', 'D', '^']; ac = ['#222222', '#555555', '#888888', '#b5b5b5']
    for i, (proc, cats, xl, xlab, arms) in enumerate(spec):
        ax = fig.add_axes([0.08 + i * 0.32, 0.08, 0.24, 0.3])
        for j, a in enumerate(arms):
            d = c[(c.process == proc) & (c.arm == a)].set_index('category').reindex(cats)
            ax.plot(range(len(cats)), d.P_not_Critical * 100, marker=am[j], ms=3.5, lw=0.9, color=ac[j], label=ALAB[a])
        ax.set_xticks(range(len(cats))); ax.set_xticklabels(xl); ax.set_xlabel(xlab, fontsize=6)
        ax.set_xlim(-0.4, len(cats) - 0.6); ax.set_ylim(0, 60)
        if i == 0: ax.set_ylabel('P(not Critical) (%)')
        ax.legend(loc='upper left', fontsize=5.2)
        letter(ax, 'DEF'[i], dx=-0.25)
    fig.suptitle(f'{TITLE}: supplementary support for Fig. A (normal {GLU} category omitted: few runs per arm)', x=0.02, ha='left', fontsize=8)
    savefig(fig, 'FigS_M2_robustness_criticality')


# ================================================================== Supplementary: dose grids
def fig_SY_grids():
    g = rd('m2pf_SY_dose_grids_step10')
    reg = json.load(open(os.path.join(T, 'm2pf_window_regions.json')))
    fig = plt.figure(figsize=(7.6, 9.4))
    ctx = ['1-D', '2-D', '3-D']; ctxlab = {'1-D': '1 SBI process', '2-D': '2 SBI processes', '3-D': '3 SBI processes'}
    for r, c in enumerate(CONDS):
        vmax = {'ACS_both': 45, 'ACS_INH': 25, 'DBS_both': 18, 'DBS_INH': 18}[c]
        cells = reg.get(f'{c}|main', [])
        for k, cx in enumerate(ctx):
            ax = fig.add_axes([0.1 + k * 0.27, 0.75 - r * 0.232, 0.22, 0.17])
            d = g[(g.cond == c) & (g.context == cx)].sort_values('cell')
            Z = (d.P_rescued.values * 100).reshape(5, 5)
            im = ax.imshow(Z, origin='lower', cmap='viridis', vmin=0, vmax=vmax, aspect='auto')
            for i in range(5):
                for j in range(5):
                    ax.text(j, i, f'{Z[i, j]:.0f}', ha='center', va='center', fontsize=5.5, color='white' if Z[i, j] < vmax * 0.6 else INK)
            for cell in cells:
                ai, fi = divmod(cell, 5)
                ax.add_patch(Rectangle((fi - 0.5, ai - 0.5), 1, 1, fill=False, ec='white', lw=1.3))
            amps = d.drop_duplicates('ai').sort_values('ai')['amp bin'].tolist(); fr = d.drop_duplicates('fi').sort_values('fi')['freq bin'].tolist()
            ax.set_xticks(range(5)); ax.set_xticklabels(fr, rotation=40, fontsize=5.3)
            ax.set_yticks(range(5)); ax.set_yticklabels(amps if k == 0 else [], fontsize=5.3)
            if k == 0: ax.set_ylabel('Amplitude (µA/cm²)')
            if r == 3: ax.set_xlabel('Frequency (Hz)')
            ax.set_title(f'{CLAB[c]}, {ctxlab[cx]}', pad=3, fontsize=6.8)
            for s in ax.spines.values(): s.set_visible(True)
            if k == 0: letter(ax, 'ABCD'[r], dx=-0.45)
        cax = fig.add_axes([0.915, 0.75 - r * 0.232, 0.01, 0.17])
        cb = plt.colorbar(im, cax=cax); cb.set_label('Moved out of Critical (%)', fontsize=6); cb.outline.set_linewidth(0.5)
    fig.suptitle(f'{TITLE}: dose grids for the four stimulation conditions (white outline: effective region defined in the\n'
                 'single-SBI-process arms; SIN-BN 8 cells, PULSE-INH 1 cell, none for SIN-INH and PULSE-BN)', x=0.02, ha='left', fontsize=7.5)
    savefig(fig, 'FigS_M2_robustness_stimulation')


# ================================================================== Supplementary: the four conditions
def fig_SY_conditions():
    fig = plt.figure(figsize=(8.0, 6.8))
    t = rd('m2pf_B_per_arm')
    rows = ARMS + ['all 7 arms']; y = np.arange(len(rows))[::-1]
    # A: change in Critical share per arm (negative = fewer Critical runs under stimulation)
    ax = fig.add_axes([0.17, 0.6, 0.15, 0.27])
    panel_per_arm(ax)
    letter(ax, 'A', dx=-1.15)
    h = [Line2D([], [], color=CCOL[c], marker=CMRK[c], ms=4, lw=1) for c in CONDS]
    fig.legend(h, [CLAB[c] for c in CONDS], loc='upper center', bbox_to_anchor=(0.5, 0.975), ncol=4, fontsize=6.5, handlelength=1.8)
    # B: harm per arm, mean +- seed SD
    ax = fig.add_axes([0.39, 0.6, 0.13, 0.27])
    for k, c in enumerate(CONDS):
        d = t[t.cond == c].set_index('arm').reindex(rows)
        ax.errorbar(d.harm * 100, y + (k - 1.5) * 0.12, xerr=d.harm_sd * 100, fmt=CMRK[c], ms=3, color=CCOL[c], lw=0.6, capsize=1)
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.set_xlabel('Non-Critical runs pushed into\nCritical (%; mean ± replicate SD)'); ax.set_title('Harm (worse phase)', pad=4); ax.set_xlim(0, 32); ax.set_ylim(-0.6, len(rows) - 0.4)
    letter(ax, 'B', dx=-0.12)
    # C: per arm x reason for PULSE INH-only and the mean of the other three (heat)
    ax = fig.add_axes([0.74, 0.6, 0.16, 0.27])
    r_ = rd('m2pf_SY_per_arm_by_reason')
    reasons = ['silent', 'PYR suppressed', 'INH silent', 'inh. escape', 'ionic failure']
    dd = r_[r_.cond == 'DBS_INH'].pivot(index='arm', columns='reason', values='moved_out').reindex(index=ARMS, columns=reasons)
    oth = r_[r_.cond != 'DBS_INH'].groupby(['arm', 'reason']).moved_out.mean().unstack().reindex(index=ARMS, columns=reasons)
    nn = r_[r_.cond == 'DBS_INH'].pivot(index='arm', columns='reason', values='n').reindex(index=ARMS, columns=reasons)
    D = (dd - oth) * 100
    im = ax.imshow(D.values, cmap='PiYG', vmin=-30, vmax=30, aspect='auto')
    for i in range(len(ARMS)):
        for j in range(len(reasons)):
            n = nn.values[i, j]
            ax.text(j, i, '–' if n < 15 else f'{D.values[i, j]:+.0f}', ha='center', va='center', fontsize=5.3, color=INK)
    ax.set_xticks(range(len(reasons))); ax.set_xticklabels(['silent', 'PYR\nsupp.', 'INH\nsilent', 'inh.\nesc.', 'ionic\nfail.'], fontsize=5.5)
    ax.set_yticks(range(len(ARMS))); ax.set_yticklabels([ALAB[a] for a in ARMS], fontsize=5.5)
    for s in ax.spines.values(): s.set_visible(True)
    cb = plt.colorbar(im, cax=fig.add_axes([0.915, 0.6, 0.01, 0.27])); cb.set_label('PULSE-INH minus mean of the\nother three (percentage points)', fontsize=5.5); cb.outline.set_linewidth(0.5)
    ax.set_title('Where PULSE-INH differs', pad=4)
    letter(ax, 'C', dx=-0.85)
    # D: f relative to the baseline rates
    f = rd('m2pf_SY_f_relative_bins')
    bins = ['≤¼', '¼–½', '½–1', '1–2', '2–4', '4–8', '>8']
    for k, cell in enumerate(['PYR', 'INH']):
        ax = fig.add_axes([0.08 + k * 0.17, 0.09, 0.14, 0.3])
        for c in CONDS:
            d = f[(f.cond == c) & (f.cell == cell)].set_index('bin').reindex(bins)
            d.loc[d.n < 30, 'moved_out'] = np.nan
            ax.plot(range(len(bins)), d.moved_out * 100, marker=CMRK[c], ms=3, lw=1, color=CCOL[c], label=CLAB[c])
        ax.set_xticks(range(len(bins))); ax.set_xticklabels(bins, fontsize=5.5, rotation=45)
        ax.set_xlabel(f'f / baseline ' + (r'$\Gamma_{PYR}$' if cell == 'PYR' else r'$\Gamma_{INH}$'))
        ax.set_ylim(0, 50)
        if k == 0:
            ax.set_ylabel('Moved out of Critical (%)'); letter(ax, 'D', dx=-0.4)
        else:
            ax.set_yticklabels([])
    ax.legend(loc='upper right', fontsize=5)
    # E: interaction screen (SIN both window)
    ax = fig.add_axes([0.53, 0.09, 0.16, 0.3])
    s = rd('m2pf_SY_interaction_screen').head(12)
    yy = np.arange(len(s))[::-1]
    sig = s.q_BH < 0.05
    ax.errorbar(s.OR_interaction_per_SD, yy, xerr=[s.OR_interaction_per_SD - s.lo, s.hi - s.OR_interaction_per_SD], fmt='none', ecolor=CCOL['ACS_both'], lw=0.6)
    ax.scatter(s.OR_interaction_per_SD[sig], yy[sig.values], color=CCOL['ACS_both'], s=12, zorder=3)
    ax.scatter(s.OR_interaction_per_SD[~sig], yy[~sig.values], facecolor='white', edgecolor=CCOL['ACS_both'], s=12, zorder=3)
    ax.axvline(1, color=INK, lw=0.5, ls='--'); ax.set_xticks([0.7, 1, 1.3]); ax.set_xlim(0.65, 1.45)
    ax.set_yticks(yy); ax.set_yticklabels([PLAB[q] for q in s.param], fontsize=5.8)
    ax.set_xlabel('Change in window advantage'); ax.set_title('Factors reshaping\nSIN-BN window', pad=4)
    letter(ax, 'E', dx=-0.55)
    # F: stimulus following among runs moved out
    ax = fig.add_axes([0.8, 0.09, 0.17, 0.3])
    fs = rd('m2pf_B_follow_share').set_index('cond').reindex(CONDS)
    x = np.arange(len(CONDS))
    ax.bar(x, fs['INH follows stimulus'] * 100, 0.6, color=[CCOL[c] for c in CONDS])
    ax.scatter(x, fs['INH follows (chance, shuffled f)'] * 100, marker='_', s=120, color=INK, zorder=3, label='chance (shuffled f)')
    ax.set_xticks(x); ax.set_xticklabels([CLAB[c].replace('-', '-\n') for c in CONDS], fontsize=5.8)
    ax.set_ylabel(r'INH follows the stimulus (%)'); ax.set_ylim(0, 45)
    ax.set_title('Following stimulation\nfrequency', pad=4)
    ax.legend(loc='upper right', fontsize=5.2)
    letter(ax, 'F', dx=-0.45)
    fig.suptitle(f'{TITLE}: the four stimulation conditions compared (supplementary support for Fig. B)', x=0.02, y=0.995, ha='left', fontsize=8)
    savefig(fig, 'FigS_M2_robustness_stimulation_conditions')


if __name__ == '__main__':
    fig_A(); fig_B(); fig_SX(); fig_SY_grids(); fig_SY_conditions()
    print('figures in', FIGDIR)
