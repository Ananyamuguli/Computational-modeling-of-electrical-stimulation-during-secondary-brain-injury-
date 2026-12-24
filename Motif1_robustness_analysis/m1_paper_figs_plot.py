"""Main-text figures (Fig. A: what makes Motif 1 Critical; Fig. B: SIN restoration and the stimulation window)
and two supplementary figures. Reads the paperfig_*.csv / wbp_*.csv tables in OUT."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/analysis/out'
FIG = os.path.join(OUT, 'paper_figs')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'font.size': 6.5, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'figure.facecolor': 'white', 'axes.titlesize': 6.8})
INK, MUTED = '#222222', '#6b6b6b'
SIN_C, PULSE_C = '#1b7f8c', '#b04a7a'                          # PLACEHOLDER (check stim_phase_plots.py)
CLS_C = {'silent': '#9a9a9a', 'failure': '#3b4a8c', 'entrained': '#d7301f', 'not Critical': '#7fbf7f'}   # silent/failure/notC PLACEHOLDER
CLS_LAB = {'silent': 'silent', 'failure': 'transmission failure', 'entrained': '1:1 entrained', 'not Critical': 'not Critical'}
ARMS = ['Glutamate', 'Ko', 'ATP', 'Glu_Ko', 'ATP_Ko', 'Glu_ATP', 'Glu_ATP_Ko']
ALAB = {'Glutamate': 'Glu', 'Ko': 'K$_o$', 'ATP': 'ATP', 'Glu_Ko': 'Glu + K$_o$', 'ATP_Ko': 'ATP + K$_o$',
        'Glu_ATP': 'Glu + ATP', 'Glu_ATP_Ko': 'Glu + ATP + K$_o$', 'all arms': 'all 7 arms'}
PLAB = {'Istim1': 'I$_{stim}$ (drive)', 'forward_syn_weight': 'synaptic weight', 'Ko_rest': '$[K^+]_{o,rest}$',
        'rho_max': 'ρ$_{max}$ (pump)', 'gNa': 'g$_{Na}$', 'gK': 'g$_K$', 'gCas': 'g$_{Ca,s}$', 'Ki_rest': '$[K^+]_{i,rest}$',
        'Extrasyn_glutamate': 'extrasyn. glutamate', 'ATP': 'ATP', 'Mg2': 'Mg$^{2+}$', 'Ukcc2': 'U$_{KCC2}$',
        'gCl': 'g$_{Cl}$', 'Cli_rest': '$[Cl^-]_{i,rest}$', 'beta_ampar': 'β$_{AMPA}$', 'Nai_rest': '$[Na^+]_{i,rest}$',
        'glia_uptake': 'glial uptake', 'epsilon_kmax': 'ε$_{K,max}$'}
OLAB = {'firing_rate_pyr1': 'Γ PYR1', 'firing_rate_pyr2': 'Γ PYR2', 'log10_FR_ratio': 'log$_{10}$ Γ$_1$/Γ$_2$',
        'cos_ple_angle': 'cos PLV angle', 'ple_val': 'PLV', 'ht_Na_inact_pyr1': '⟨h$_t$⟩ PYR1', 'ht_Na_inact_pyr2': '⟨h$_t$⟩ PYR2',
        'Isyn_glu': '⟨$I_{syn_{Glu}}$⟩', 'EK_drift_pyr1_mean': '⟨ΔE$_{K^+}$⟩ PYR1', 'EK_drift_pyr2_mean': '⟨ΔE$_{K^+}$⟩ PYR2',
        'Ena_drift_pyr1_mean': '⟨ΔE$_{Na^+}$⟩ PYR1', 'Ena_drift_pyr2_mean': '⟨ΔE$_{Na^+}$⟩ PYR2'}
FB = ['0.6–10', '10–20', '20–50', '50–100', '100–150']
TITLE = 'Motif 1 (PYR1 → PYR2)'


def rd(n):
    return pd.read_csv(f'{OUT}/{n}.csv')


def tag(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


def save(fig, name):
    for e in ('pdf', 'png'):
        fig.savefig(f'{FIG}/{name}.{e}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


DIV = LinearSegmentedColormap.from_list('div', ['#2166ac', '#92c5de', '#f7f7f7', '#f4a582', '#b2182b'])

# ================================================================ FIGURE A
A1, NODES, A3, A4 = rd('paperfig_A1_prcc_across_arms'), rd('paperfig_A2_tree_nodes'), rd('paperfig_A3_drive_x_weight'), rd('paperfig_A4_ko_x_drive')
CV = rd('paperfig_A2_tree_cv')
SPL = rd('paperfig_A2_tree_seed_splits')

fig = plt.figure(figsize=(7.2, 6.0))
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1, 1.25], hspace=0.75, wspace=0.32)

# --- A: PRCC heatmap (median over arms)
ax = fig.add_subplot(gs[0, 0])
outs = ['firing_rate_pyr1', 'firing_rate_pyr2', 'log10_FR_ratio', 'cos_ple_angle', 'ple_val', 'Isyn_glu',
        'ht_Na_inact_pyr1', 'ht_Na_inact_pyr2', 'EK_drift_pyr1_mean', 'EK_drift_pyr2_mean', 'Ena_drift_pyr2_mean']
a = A1[A1.output.isin(outs)]
top = a.groupby('param').PRCC_median.apply(lambda s: s.abs().max()).sort_values(ascending=False)
params = [p for p in top.index if top[p] >= 0.2][:10]
for p in ['Extrasyn_glutamate', 'ATP']:
    if p not in params:
        params.append(p)
M = a.pivot(index='param', columns='output', values='PRCC_median').loc[params, outs]
S = a.pivot(index='param', columns='output', values='all_arms_consistent').loc[params, outs]
NA = a.pivot(index='param', columns='output', values='n_arms').loc[params, outs]
im = ax.imshow(M.values, cmap=DIV, norm=TwoSlopeNorm(0, -0.9, 0.9), aspect='auto')
for i in range(len(params)):
    for j in range(len(outs)):
        v = M.values[i, j]
        if S.values[i, j] and abs(v) > 0.2:
            ax.plot(j, i, 'o', ms=2.2, color='white' if abs(v) > 0.55 else INK, mew=0)
ax.set_xticks(range(len(outs)), [OLAB[o] for o in outs], rotation=55, ha='right', fontsize=5.6)
ax.set_yticks(range(len(params)), [PLAB.get(p, p) + (f' ({int(NA.values[i, 0])} arms)' if NA.values[i, 0] < 7 else '')
                                   for i, p in enumerate(params)], fontsize=5.8)
ax.axhline(len(params) - 2.5, color=INK, lw=0.6)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label('PRCC (median of 7 arms)', fontsize=5.8)
cb.ax.tick_params(labelsize=5.5)
ax.set_title('Drivers of the measures that define the phase', loc='left')
ax.text(0, -0.43, '● |PRCC| > 0.2, FDR q < 0.05, same sign in 5/5 seeds,\n   in every arm that samples the parameter',
        transform=ax.transAxes, fontsize=5.1, color=MUTED, va='top')
tag(ax, 'A', x=-0.42)

# --- B: decision tree
ax = fig.add_subplot(gs[0, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
N = NODES.set_index('node')
pos = {0: (0.5, 0.86), 1: (0.25, 0.66), 8: (0.75, 0.66), 2: (0.125, 0.46), 5: (0.375, 0.46), 9: (0.625, 0.46), 12: (0.875, 0.46)}
SHORT = {'forward_syn_weight': 'w$_{syn}$', 'Ko_rest': 'K$_o$', 'rho_max': 'ρ$_{max}$', 'Istim1': 'I$_{stim}$'}
UNIT = {'Ko_rest': ' mM', 'forward_syn_weight': '', 'rho_max': '', 'Istim1': ' µA/cm²'}
classes = ['silent', 'failure', 'entrained', 'not Critical']
for n, (x, y) in pos.items():
    r = N.loc[n]
    ax.text(x, y, f'{SHORT.get(r.feature, r.feature)} ≤ {r.threshold:.3g}{UNIT.get(r.feature, "")}\nn = {r.n:,}',
            ha='center', va='center', fontsize=5.3, bbox=dict(boxstyle='round,pad=0.25', fc='#f2f2f2', ec='#bbbbbb', lw=0.5))
    for side, ch in (('yes', r.left), ('no', r.right)):
        if ch in pos:
            cx, cy = pos[ch]
        else:
            cx, cy = None, None
        if cx is not None:
            ax.annotate('', xy=(cx, cy + 0.045), xytext=(x, y - 0.045), arrowprops=dict(arrowstyle='-', lw=0.5, color=MUTED))
            ax.text((x + cx) / 2 + (-0.02 if side == 'yes' else 0.02), (y + cy) / 2, side, fontsize=5, color=MUTED,
                    ha='right' if side == 'yes' else 'left')
leaves = [n for n in N.index if N.loc[n, 'feature'] != N.loc[n, 'feature'] or N.loc[n, 'left'] == -1]
leaf_x = np.linspace(0.06, 0.94, len(leaves))
parent = {int(N.loc[p, 'left']): p for p in N.index if N.loc[p, 'left'] >= 0}
parent.update({int(N.loc[p, 'right']): p for p in N.index if N.loc[p, 'right'] >= 0})
bw, bh, by = 0.085, 0.2, 0.02
for lx, n in zip(leaf_x, leaves):
    r = N.loc[n]
    px, py = pos[parent[n]]
    ax.annotate('', xy=(lx, by + bh + 0.07), xytext=(px, py - 0.045), arrowprops=dict(arrowstyle='-', lw=0.5, color=MUTED))
    tot = sum(r[f'n_{c}'] for c in classes)
    y0 = by
    for c in classes:
        h = bh * r[f'n_{c}'] / tot
        ax.add_patch(Rectangle((lx - bw / 2, y0), bw, h, fc=CLS_C[c], ec='white', lw=0.3))
        y0 += h
    nc = 100 * r['n_not Critical'] / tot
    ax.text(lx, by + bh + 0.012, f'{r.n:,}\n{nc:.0f}%', ha='center', fontsize=4.6, color=MUTED, va='bottom', linespacing=1.1)
ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=CLS_C[c]) for c in classes], labels=[CLS_LAB[c] for c in classes],
          loc='upper left', bbox_to_anchor=(-0.02, 1.0), fontsize=5.0, ncol=1, handlelength=1, handleheight=0.8)
ax.set_title('Decision tree for the baseline class (35,000 runs)', loc='left', x=0.0, y=1.02)
ax.text(1.0, -0.04, f'balanced accuracy {CV.balanced_accuracy.mean():.2f} (chance 0.25, leave-one-seed-out)\n'
        f'root = w$_{{syn}}$ in 5/5 seeds ({SPL.root_threshold.min():.0f}–{SPL.root_threshold.max():.0f}); K$_o$ at level 2 in 10/10\n'
        'leaves: n and % not Critical; w$_{syn}$ = synaptic weight',
        transform=ax.transAxes, fontsize=4.8, color=MUTED, ha='right', va='top')

tag(ax, 'B', x=-0.09, y=1.02)

# --- C: drive x synaptic weight
ax = fig.add_subplot(gs[1, 0])
ist = ['(-0.001, 1.7]', '(1.7, 3.0]', '(3.0, 4.5]', '(4.5, 6.0]', '(6.0, 9.0]']
wbs = ['(-0.001, 6.0]', '(6.0, 12.0]', '(12.0, 24.0]', '(24.0, 36.0]', '(36.0, 47.0]', '(47.0, 70.0]']
Mv = A3.pivot(index='wb', columns='ist', values='P_notC').reindex(index=wbs, columns=ist)
Dm = A3.pivot(index='wb', columns='ist', values='dominant').reindex(index=wbs, columns=ist)
im = ax.imshow(100 * Mv.values, origin='lower', cmap='Greens', vmin=0, vmax=22, aspect='auto')
LET = {'silent': 'S', 'failure': 'F', 'entrained': 'E', 'not Critical': 'N'}
for i in range(len(wbs)):
    for j in range(len(ist)):
        v = 100 * Mv.values[i, j]
        ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=5.6, color='white' if v > 14 else INK)
        ax.text(j + 0.36, i + 0.3, LET[Dm.values[i, j]], ha='center', va='center', fontsize=4.8, color=CLS_C[Dm.values[i, j]], fontweight='bold')
ax.add_patch(Rectangle((0.5, 0.5), 1, 1, fill=False, ec='#d95f0e', lw=1.0))
ax.set_xticks(range(len(ist)), ['0.1–1.7', '1.7–3', '3–4.5', '4.5–6', '6–9'])
ax.set_yticks(range(len(wbs)), ['1–6', '6–12', '12–24', '24–36', '36–47', '47–70'])
ax.set_xlabel('I$_{stim}$ (µA/cm²)')
ax.set_ylabel('Synaptic weight')
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
cb.set_label('P(not Critical) (%)', fontsize=5.8)
cb.ax.tick_params(labelsize=5.5)
ax.set_title('Drive × coupling (letters: most common class)', loc='left')
ax.text(0.55, 0.55, 'phys.', color='#d95f0e', fontsize=4.5, ha='left', va='bottom')
tag(ax, 'C', x=-0.2)

# --- D: Ko x drive
ax = fig.add_subplot(gs[1, 1])
kob = ['(1.999, 3.0]', '(3.0, 3.5]', '(3.5, 4.25]', '(4.25, 6.0]', '(6.0, 8.0]', '(8.0, 10.0]', '(10.0, 12.0]']
kx = ['2–3', '3–3.5', '3.5–4.25', '4.25–6', '6–8', '8–10', '10–12']
dcol = {'< 1.7': '#c6dbef', '1.7–3 (physiological)': '#d95f0e', '3–6': '#4292c6', '6–9': '#08306b'}
for dv, c in dcol.items():
    t = A4[A4.drive == dv].set_index('kob').reindex(kob)
    ax.plot(range(len(kob)), 100 * t.P_notC, marker='o', ms=2.6, lw=1.0, color=c, ls='--' if 'phys' in dv else '-', label=f'I$_{{stim}}$ {dv}')
ax.axvspan(1.5, 2.5, color='#d9f5d9', zorder=0)
ax.text(2, 0.4, 'normal\nrange', ha='center', fontsize=5, color='#2e7d32', va='bottom')
ax.set_xticks(range(len(kob)), kx, rotation=30, ha='right')
ax.set_xlabel('$[K^+]_{o,rest}$ (mM)')
ax.set_ylabel('P(not Critical) (%)')
ax.set_ylim(0, 24)
ax.legend(fontsize=5.3, loc='upper left', handlelength=1.8)
ax.set_title('K$_o$ × drive: the one stressor that moves the phase', loc='left')
tag(ax, 'D', x=-0.12)
fig.suptitle(f'{TITLE}: what makes the motif Critical across parameter space (7 stressor arms, 35,000 runs)', x=0.02, ha='left', y=0.995, fontsize=7.5)
save(fig, 'Fig_M1_robustness_A_criticality')

# ================================================================ FIGURE B
B1, B2, B4, B6 = rd('paperfig_B1_rescue_by_reason'), rd('paperfig_B2_desync_per_arm'), rd('paperfig_B4_window_by_nstressors_and_drive'), rd('paperfig_B6_window_by_param_and_nstressors')
DR, SV = rd('wbp_E_rescue_by_drive_reason_freq'), rd('wbp_D_severity_window')

fig = plt.figure(figsize=(7.2, 5.6))
gs = fig.add_gridspec(2, 3, hspace=0.7, wspace=0.55, width_ratios=[1.0, 1.05, 1])

# --- A: pooled rescue by Critical reason
ax = fig.add_subplot(gs[0, 0])
groups = ['all Critical', 'failure', '1:1 entrained', 'silent', 'harmed (healthy runs)']
glab = ['all', 'failure', '1:1', 'silent', 'harm']
w = 0.38
for k, (cond, col, dx) in enumerate([('ACS', SIN_C, -w / 2), ('DBS', PULSE_C, w / 2)]):
    t = B1[B1.cond == cond].set_index('group').loc[groups]
    xs = np.arange(len(groups)) + dx
    ax.bar(xs, 100 * t.rate, w, color=col, label='SIN' if cond == 'ACS' else 'PULSE', yerr=100 * t.seed_sd,
           error_kw=dict(lw=0.6, capsize=1.2, ecolor=INK))
    for xx, v in zip(xs, t.rate):
        ax.text(xx, 100 * v + 2.6, f'{100 * v:.1f}', ha='center', fontsize=4.6, rotation=90, va='bottom')
ax.axvline(3.5, color=MUTED, lw=0.5, ls='--')
ax.set_xticks(range(len(groups)), glab, fontsize=5.6)
ax.set_xlabel('Critical reason  |  healthy runs', fontsize=5.6)
ax.set_ylabel('Runs changing phase (%)')
ax.set_ylim(0, 60)
ax.legend(loc='upper left', fontsize=5.6)
ax.set_title('By Critical reason', loc='left')
tag(ax, 'A')

# --- B: across arms, 1:1 entrainment relieved by low-frequency SIN, by drive
ax = fig.add_subplot(gs[0, 1])
rows = ARMS + ['all arms']
y = np.arange(len(rows))[::-1]
t = B2.set_index('arm').loc[rows]
ax.scatter(100 * t['SIN entrained, region, Istim1 > 3'], y, s=12, color=SIN_C, label='SIN < 20 Hz, I$_{stim}$ > 3', zorder=3)
ax.scatter(100 * t['SIN entrained, region, Istim1 1.7–3'], y, s=12, facecolor='white', edgecolor=SIN_C, lw=0.8,
           label='SIN < 20 Hz, I$_{stim}$ 1.7–3 (physiol.)', zorder=3)
ax.scatter(100 * t['PULSE entrained, all settings'], y, s=10, marker='D', color=PULSE_C, label='PULSE, all settings', zorder=3)
for yi, (_, r) in zip(y, t.iterrows()):
    ax.plot([100 * r['SIN entrained, region, Istim1 1.7–3'], 100 * r['SIN entrained, region, Istim1 > 3']], [yi, yi], color='#cccccc', lw=0.8, zorder=1)
    ax.text(44.5, yi, f"{int(r['n entrained, region, Istim1 1.7–3'])}/{int(r['n entrained, region, Istim1 > 3'])}", fontsize=4.5, color=MUTED, va='center', ha='right')
ax.text(44.5, len(rows) - 0.4, 'n', fontsize=4.5, color=MUTED, ha='right')
ax.axhline(0.5, color=MUTED, lw=0.4)
ax.set_yticks(y, [ALAB[a] for a in rows], fontsize=5.6)
ax.set_xlim(0, 45)
ax.set_xticks([0, 10, 20, 30])
ax.set_xlabel('1:1-entrained runs moved out (%)')
ax.legend(fontsize=5.0, loc='upper center', bbox_to_anchor=(0.45, -0.24), ncol=1)
ax.set_title('Desynchronization, per arm', loc='left')
tag(ax, 'B', x=-0.42)

# --- C: entrained rescue vs SIN frequency, by drive
ax = fig.add_subplot(gs[0, 2])
dcol = {'< 1.7': '#c6dbef', '1.7–3 (core)': '#d95f0e', '3–4.5': '#9ecae1', '4.5–6': '#4292c6', '6–9': '#08306b'}
for dv, c in dcol.items():
    tt = DR[(DR.base_reason == 'entrained') & (DR.drive == dv)].sort_values('fi')
    ax.plot(tt.fi, 100 * tt.P, marker='o', ms=2.4, lw=1.0, color=c, ls='--' if 'core' in dv else '-',
            label=f'I$_{{stim}}$ {dv.replace("core", "physiol.")}')
ax.axvspan(-0.3, 1.5, color='#eeeeee', zorder=0)
ax.set_xticks(range(5), FB, rotation=35, ha='right', fontsize=5.6)
ax.set_xlabel('SIN frequency (Hz)')
ax.set_ylabel('1:1-entrained moved out (%)')
ax.set_ylim(0, 40)
ax.legend(fontsize=5.0, loc='upper right', handlelength=1.6)
ax.set_title('Only at high drive', loc='left')
tag(ax, 'C')

# --- D: window vs number of stressors (and drive)
ax = fig.add_subplot(gs[1, 0])
for (stim, drive, col, mk, fill, dx, lab) in [('SIN', 'all', SIN_C, 'o', True, -0.2, 'SIN, all runs'),
                                              ('SIN', 'Istim1 > 3', '#08306b', 'o', True, -0.07, 'SIN, I$_{stim}$ > 3'),
                                              ('SIN', 'Istim1 ≤ 3', '#d95f0e', 'o', False, 0.06, 'SIN, I$_{stim}$ ≤ 3'),
                                              ('PULSE', 'all', PULSE_C, 'D', True, 0.19, 'PULSE, all runs')]:
    t = B4[(B4.stim == stim) & (B4.drive == drive)].sort_values('n_stressors')
    xs = t.n_stressors + dx
    ax.errorbar(xs, t.enrichment, yerr=[t.enrichment - t.lo, t.hi - t.enrichment], fmt=mk, ms=3, color=col,
                mfc=col if fill else 'white', elinewidth=0.6, capsize=1.2, label=lab)
    if stim == 'SIN' and drive == 'all':
        for xx, (_, r) in zip(xs, t.iterrows()):
            ax.text(xx, r.lo - 0.55, f'{r.own_window_cells}\ncells', fontsize=4.4, color=SIN_C, ha='center', va='top', linespacing=1)
ax.axhline(1, color=MUTED, lw=0.5, ls='--')
ax.set_xticks([1, 2, 3], ['1 stressor\n(defines window)', '2', '3'])
ax.set_xlabel('Number of stressors sampled together')
ax.set_ylabel('Window enrichment\n(rescue inside / outside)')
ax.set_ylim(0, 8.5)
ax.legend(fontsize=5.0, loc='upper right')
ax.set_title('Adding stressors: window kept', loc='left')
tag(ax, 'D')

# --- E: severity (three mini axes)
sub = gs[1, 1].subgridspec(1, 3, wspace=0.12, width_ratios=[4, 6, 4])
axes = [fig.add_subplot(sub[0, i]) for i in range(3)]
for i, (ax, p, lab) in enumerate(zip(axes, ['Extrasyn_glutamate', 'Ko_rest', 'ATP'], ['Glu (mM)', '$[K^+]_o$ (mM)', 'ATP (µM)'])):
    t = SV[(SV.cond == 'ACS') & (SV.stressor == p)]
    if p == 'Extrasyn_glutamate':
        t = t[~t.bin.str.startswith('normal')]
    xs = np.arange(len(t))
    ax.plot(xs, 100 * t.rescue_in, 'o-', ms=2.4, lw=1.0, color=SIN_C, label='inside window')
    ax.plot(xs, 100 * t.rescue_out, 'o-', ms=2.4, lw=1.0, color=SIN_C, alpha=0.4, label='outside')
    if p == 'Ko_rest':
        nidx = list(t.bin).index('normal 3.5–4.25')
        ax.axvspan(nidx - 0.4, nidx + 0.4, color='#d9f5d9', zorder=0)
    if p == 'ATP':
        ax.axvspan(len(t) - 1.4, len(t) - 0.6, color='#d9f5d9', zorder=0)
    labs = [b.replace('normal ', '').replace('3.5–4.25', 'N').replace('≥10', 'N') for b in t.bin]
    ax.set_xticks(xs, labs, rotation=60, ha='right', fontsize=5.0)
    ax.set_xlabel(lab, fontsize=5.8)
    ax.set_ylim(0, 22)
    if i:
        ax.set_yticklabels([])
axes[0].set_ylabel('SIN: moved out of Critical (%)')
axes[0].text(3, 100 * SV[(SV.cond == 'ACS') & (SV.stressor == 'Extrasyn_glutamate')].rescue_in.iloc[-1] + 1.2, 'inside\nwindow', fontsize=4.6, color=SIN_C, ha='right')
axes[0].text(3, 100 * SV[(SV.cond == 'ACS') & (SV.stressor == 'Extrasyn_glutamate')].rescue_out.iloc[-1] + 0.8, 'outside', fontsize=4.6, color=SIN_C, alpha=0.6, ha='right')
axes[0].set_title('Stressor severity', loc='left')
tag(axes[0], 'E', x=-0.55)

# --- F: dominant parameters x number of stressors
ax = fig.add_subplot(gs[1, 2])
pcol = {'Istim1': '#08306b', 'forward_syn_weight': '#7a3e9d', 'rho_max': '#2e7d32'}
xs_off = {'low': -0.25, 'mid': 0, 'high': 0.25}
for k, p in enumerate(['Istim1', 'forward_syn_weight', 'rho_max']):
    for dimv, mk in [(1, 'o'), (2, 's'), (3, '^')]:
        t = B6[(B6.param == p) & (B6.n_stressors == dimv)].set_index('tercile').loc[['low', 'mid', 'high']]
        xs = k + np.array([xs_off[s] for s in t.index]) + (dimv - 2) * 0.05
        ax.plot(xs, 100 * t.inside, marker=mk, ms=2.6, lw=0.7, color=pcol[p], alpha=[1, 0.7, 0.45][dimv - 1],
                label=f'{dimv} stressor{"s" if dimv > 1 else ""}' if k == 0 else None)
ax.set_xticks([0, 1, 2], ['I$_{stim}$', 'syn. weight', 'ρ$_{max}$'])
for k in range(3):
    for s, dx in xs_off.items():
        ax.text(k + dx, -3.8, s[0].upper(), ha='center', fontsize=4.8, color=MUTED)
ax.set_ylim(0, 27)
ax.set_ylabel('SIN rescue inside the\n< 20 Hz window (%)')
ax.legend(fontsize=4.8, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=3, title='lines join thirds L–M–H of each parameter', title_fontsize=4.6)
ax.set_title('Parameters × stressors', loc='left')
tag(ax, 'F')
fig.suptitle(f'{TITLE}: how far SIN restores the motif, and whether its window changes (7 arms, 32,803 baseline-Critical runs)',
             x=0.02, ha='left', y=0.995, fontsize=7.5)
save(fig, 'Fig_M1_robustness_B_SIN_window')

# ================================================================ SUPPLEMENT S1: criticality support
P = rd('paperfig_A1_prcc_per_arm')
IMP = rd('paperfig_A2_tree_importance')
fig = plt.figure(figsize=(7.2, 6.2))
gs = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.45, width_ratios=[1.3, 1, 1])
# S1A: per-arm PRCC for the three dominant pairs
ax = fig.add_subplot(gs[0, 0])
pairs = [('Istim1', 'cos_ple_angle', '#2456a6', 'o'), ('forward_syn_weight', 'cos_ple_angle', '#7a3e9d', 'o'),
         ('Istim1', 'ht_Na_inact_pyr1', '#2456a6', 's'), ('Ko_rest', 'EK_drift_pyr1_mean', '#c8811b', 'D'),
         ('Extrasyn_glutamate', 'firing_rate_pyr2', '#555555', 'v'), ('ATP', 'firing_rate_pyr2', '#999999', '^')]
yy = np.arange(len(ARMS))[::-1]
for prm, out, col, mk in pairs:
    t = P[(P.param == prm) & (P.output == out)].set_index('arm').reindex(ARMS)
    ax.errorbar(t.PRCC, yy, xerr=[t.PRCC - t.CI_low, t.CI_high - t.PRCC], fmt=mk, ms=3, color=col, elinewidth=0.5,
                label=f'{PLAB[prm]} → {OLAB[out]}')
ax.axvline(0, color=MUTED, lw=0.5)
for v in (-0.2, 0.2):
    ax.axvline(v, color=MUTED, lw=0.4, ls=':')
ax.set_yticks(yy, [ALAB[a] for a in ARMS])
ax.set_xlim(-1, 1)
ax.set_xlabel('PRCC (95% CI)')
ax.legend(fontsize=4.8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
ax.set_title('Same drivers in every arm', loc='left')
tag(ax, 'A', x=-0.3)
# S1B: tree importance
ax = fig.add_subplot(gs[0, 1])
t = IMP[IMP.importance > 0.005]
ax.barh(np.arange(len(t))[::-1], t.importance, color='#6b6b6b')
ax.set_yticks(np.arange(len(t))[::-1], [PLAB.get(p, p) for p in t.param])
ax.set_xlabel('Gini importance (tree in Fig. A, panel B)')
ax.set_title('Tree: what splits the classes', loc='left')
tag(ax, 'B', x=-0.45)
# S1C: Critical composition per arm
ax = fig.add_subplot(gs[0, 2])
BB = pd.read_pickle(f'{OUT}/_cache.pkl')['O']['ACS']
BB['cls'] = np.where(BB.base_critical, BB.base_reason, 'not Critical')
comp = BB.groupby('arm').cls.value_counts(normalize=True).unstack().reindex(ARMS)[['silent', 'failure', 'entrained', 'not Critical']]
left = np.zeros(len(ARMS))
for c in comp.columns:
    ax.barh(yy, 100 * comp[c], left=left, color=CLS_C[c], height=0.7, label=CLS_LAB[c])
    left += 100 * comp[c].values
ax.set_yticks(yy, [ALAB[a] for a in ARMS])
ax.set_xlabel('Share of runs (%)')
ax.legend(fontsize=4.8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
ax.set_title('Baseline class per arm', loc='left')
tag(ax, 'C', x=-0.55)
# S1D-F: P(not Critical) by stressor category per arm (glutamate, Ko, ATP)
CAT = {'glu_cat': ['low-exposure', 'high-exposure'], 'ko_cat': ['low', 'normal', 'high'], 'atp_cat': ['low', 'normal']}
XL = {'glu_cat': 'Glutamate (low 0.005–0.1, high > 0.1 mM)', 'ko_cat': '$[K^+]_{o,rest}$ (< 3.5, 3.5–4.25, > 4.25 mM)', 'atp_cat': 'ATP (< 10, ≥ 10 µM)'}
SAMP = {'glu_cat': ['Glutamate', 'Glu_Ko', 'Glu_ATP', 'Glu_ATP_Ko'], 'ko_cat': ['Ko', 'Glu_Ko', 'ATP_Ko', 'Glu_ATP_Ko'],
        'atp_cat': ['ATP', 'ATP_Ko', 'Glu_ATP', 'Glu_ATP_Ko']}
for i, (cat, levels) in enumerate(CAT.items()):
    ax = fig.add_subplot(gs[1, i])
    for k, a in enumerate(SAMP[cat]):
        x = BB[BB.arm == a]
        v = [100 * (1 - x[x[cat] == l].base_critical.mean()) for l in levels]
        ax.plot(range(len(levels)), v, marker='osD^'[k], ms=2.8, lw=0.7, color=['#222222', '#555555', '#888888', '#bbbbbb'][k], label=ALAB[a])
    ax.set_xticks(range(len(levels)), [l.replace('-exposure', '') for l in levels])
    ax.set_xlabel(XL[cat], fontsize=5.6)
    ax.set_ylim(0, 13)
    ax.set_xlim(-0.4, len(levels) - 0.6)
    if i == 0:
        ax.set_ylabel('P(not Critical) (%)')
    ax.legend(fontsize=4.8, loc='upper left')
    tag(ax, 'DEF'[i], x=-0.25)
fig.suptitle(f'{TITLE}: supplementary support for Fig. A (normal glutamate category omitted: 25 runs per arm)', x=0.02, ha='left', y=0.995, fontsize=7.2)
save(fig, 'FigS_M1_robustness_criticality')

# ================================================================ SUPPLEMENT S2: stimulation support
O = pd.read_pickle(f'{OUT}/_cache.pkl')
REG = O['REGION']
O = O['O']
DIM = {'Glutamate': 1, 'Ko': 1, 'ATP': 1, 'Glu_Ko': 2, 'ATP_Ko': 2, 'Glu_ATP': 2, 'Glu_ATP_Ko': 3}
RT = rd('wbp_E_rescue_by_f_over_FR1')
I = rd('wbp_C_interaction_screen')
fig = plt.figure(figsize=(7.2, 6.8))
gs = fig.add_gridspec(3, 3, hspace=0.75, wspace=0.6)
GRID = {'ACS': ([0.5, 2.2, 3.9, 5.6, 7.3, 9.0], FB), 'DBS': ([1.5, 3.3, 5.1, 6.9, 8.7, 10.5], ['50–70', '70–90', '90–110', '110–130', '130–150'])}
for r, (cond, name) in enumerate([('ACS', 'SIN'), ('DBS', 'PULSE')]):
    d = O[cond]
    cr = d[d.base_critical].copy()
    cr['dim'] = cr.arm.map(DIM)
    vmax = 25 if cond == 'ACS' else 10
    for j, dimv in enumerate([1, 2, 3]):
        ax = fig.add_subplot(gs[r, j])
        g = cr[cr.dim == dimv].groupby('cell').rescued.agg(['mean', 'size']).reindex(range(25))
        Mv = (100 * g['mean']).values.reshape(5, 5)
        Nn = g['size'].values.reshape(5, 5)
        im = ax.imshow(np.where(Nn >= 30, Mv, np.nan), origin='lower', cmap='viridis', vmin=0, vmax=vmax, aspect='auto')
        for a_ in range(5):
            for f_ in range(5):
                if Nn[a_, f_] >= 30:
                    ax.text(f_, a_, f'{Mv[a_, f_]:.0f}', ha='center', va='center', fontsize=4.8, color='white' if Mv[a_, f_] < 0.6 * vmax else 'black')
        for cell in REG[cond]:
            a_, f_ = divmod(cell, 5)
            ax.add_patch(Rectangle((f_ - 0.5, a_ - 0.5), 1, 1, fill=False, ec='white', lw=1.0))
        ea, fl = GRID[cond]
        ax.set_xticks(range(5), fl, rotation=40, ha='right', fontsize=5)
        ax.set_yticks(range(5), [f'{ea[i]:g}–{ea[i + 1]:g}' for i in range(5)], fontsize=5)
        ax.set_title(f'{name}, {dimv} stressor{"s" if dimv > 1 else ""}', loc='left')
        if j == 0:
            ax.set_ylabel('Amplitude (µA/cm²)')
            tag(ax, 'AB'[r], x=-0.42)
        if r == 1:
            ax.set_xlabel('Frequency (Hz)')
    cb = fig.colorbar(im, ax=fig.axes[-3:], fraction=0.02, pad=0.02)
    cb.set_label('Moved out of Critical (%)', fontsize=5.6)
    cb.ax.tick_params(labelsize=5)
# C: f / FR1
ax = fig.add_subplot(gs[2, 0])
labs = ['≤ ¼', '¼–½', '½–1', '1–2', '2–4', '4–8', '> 8']
for reason, c, mk in [('entrained', CLS_C['entrained'], 'o'), ('failure', CLS_C['failure'], 's')]:
    t = RT[RT.base_reason == reason]
    ax.plot(range(len(t)), 100 * t.P, marker=mk, ms=2.6, lw=1.0, color=c, label=CLS_LAB[reason])
    ax.plot(range(len(t)), 100 * t.P_nf, marker=mk, ms=2.2, lw=0.6, color=c, ls=':', mfc='white')
ax.set_xticks(range(len(labs)), labs, fontsize=5.4)
ax.set_xlabel('SIN frequency / baseline PYR1 rate')
ax.set_ylabel('Moved out of Critical (%)')
ax.legend(handles=ax.get_legend_handles_labels()[0] + [Line2D([], [], color=MUTED, ls=':', lw=0.6, label='excl. PYR2 following stimulus')],
          fontsize=4.8, loc='upper right')
ax.set_title('SIN slower than PYR1', loc='left')
tag(ax, 'C', x=-0.3)
# D: interaction screen (SIN), top 10
ax = fig.add_subplot(gs[2, 1])
t = I[I.cond == 'ACS'].sort_values('int_p').head(10).iloc[::-1]
yy = np.arange(len(t))
sig = t.int_q < 0.05
ax.errorbar(t.int_OR, yy, xerr=[t.int_OR - t.int_lo, t.int_hi - t.int_OR], fmt='none', ecolor='#9a9a9a', elinewidth=0.6)
ax.scatter(t.int_OR, yy, s=10, color=np.where(sig, SIN_C, 'white'), edgecolor=SIN_C, lw=0.7, zorder=3)
ax.axvline(1, color=MUTED, lw=0.5, ls='--')
ax.set_xscale('log')
ax.set_xticks([0.7, 1, 1.4], ['0.7', '1', '1.4'])
ax.minorticks_off()
ax.set_yticks(yy, [PLAB.get(p, p) for p in t.param], fontsize=5.4)
ax.set_xlabel('Change in window advantage\n(odds ratio per SD; filled: q < 0.05)')
ax.set_title('What reshapes the window', loc='left')
tag(ax, 'D', x=-0.45)
# E: harm per arm
ax = fig.add_subplot(gs[2, 2])
yy = np.arange(len(ARMS))[::-1]
for cond, col, dy in [('ACS', SIN_C, 0.15), ('DBS', PULSE_C, -0.15)]:
    d = O[cond]
    h = d[~d.base_critical]
    m = h.groupby('arm').harmed.mean().reindex(ARMS)
    sd = h.groupby(['arm', 'seed']).harmed.mean().groupby('arm').std().reindex(ARMS)
    ax.errorbar(100 * m, yy + dy, xerr=100 * sd, fmt='o', ms=2.8, color=col, elinewidth=0.6, capsize=1, label='SIN' if cond == 'ACS' else 'PULSE')
ax.set_yticks(yy, [ALAB[a] for a in ARMS], fontsize=5.4)
ax.set_xlim(0, 90)
ax.set_xlabel('Healthy runs pushed into Critical (%)')
ax.legend(fontsize=5, loc='lower left')
ax.set_title('Harm (mean ± seed SD)', loc='left')
tag(ax, 'E', x=-0.45)
fig.suptitle(f'{TITLE}: supplementary support for Fig. B (white outline: window defined in the single-stressor arms)', x=0.02, ha='left', y=0.995, fontsize=7.2)
save(fig, 'FigS_M1_robustness_stimulation')
print(sorted(os.listdir(FIG)))
