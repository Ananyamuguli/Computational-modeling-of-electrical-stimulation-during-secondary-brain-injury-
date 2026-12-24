"""Figures for the window-by-parameter and severity analysis (reads the outputs of m1_window_by_parameter.py)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/analysis/out'
FIG = os.path.join(OUT, 'figs')
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'figure.facecolor': 'white'})
INK, MUTED = '#222222', '#6b6b6b'
SIN_C, PULSE_C = '#1b7f8c', '#b04a7a'          # PLACEHOLDER until checked against stim_phase_plots.py
STRAT_C = {'low': '#c6dbef', 'mid': '#6baed6', 'high': '#08519c', 'core': '#d95f0e'}
LABEL = {'Istim1': 'Drive, Istim1 (µA/cm²)', 'forward_syn_weight': 'Synaptic weight', 'rho_max': 'Pump capacity, ρ$_{max}$',
         'Ko_rest': '$[K^+]_{o,rest}$ (mM)', 'Extrasyn_glutamate': 'Extrasynaptic glutamate (mM)', 'ATP': 'ATP (µM)'}
FBINS = ['0.6–10', '10–20', '20–50', '50–100', '100–150']
ABINS = ['1.5–3.3', '3.3–5.1', '5.1–6.9', '6.9–8.7', '8.7–10.5']
TITLE = 'Motif 1 (PYR1 → PYR2)'


def save(fig, name):
    for e in ('pdf', 'png'):
        fig.savefig(f'{FIG}/{name}.{e}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


S = pd.read_csv(f'{OUT}/wbp_A_strata_window.csv')
M = pd.read_csv(f'{OUT}/wbp_B_marginal_by_stratum.csv')
I = pd.read_csv(f'{OUT}/wbp_C_interaction_screen.csv')
SV = pd.read_csv(f'{OUT}/wbp_D_severity_window.csv')
C = pd.read_pickle(f'{OUT}/_cache.pkl')
O = C['O']

# ---------------------------------------------------------------- extra tables: drive x reason, f / FR1
d = O['ACS']
d = d[d.base_critical].copy()
d['drive'] = pd.cut(d.Istim1, [0, 1.7, 3, 4.5, 6, 9], labels=['< 1.7', '1.7–3 (core)', '3–4.5', '4.5–6', '6–9'])
DR = (d[d.base_reason.isin(['entrained', 'failure'])].groupby(['base_reason', 'drive', 'fi'], observed=True)
      .rescued.agg(['sum', 'size']).reset_index())
DR['P'] = DR['sum'] / DR['size']
DR.to_csv(f'{OUT}/wbp_E_rescue_by_drive_reason_freq.csv', index=False)
x = d[d.base_reason.isin(['entrained', 'failure']) & (d.base_fr1 > 0.5)].copy()
x['ratio'] = x.freq / x.base_fr1
rb = [0, 0.25, 0.5, 1, 2, 4, 8, 1e9]
x['rb'] = pd.cut(x.ratio, rb)
x['nf'] = x.rescued & ~x.follows
RT = x.groupby(['base_reason', 'rb'], observed=True).agg(n=('rescued', 'size'), P=('rescued', 'mean'), P_nf=('nf', 'mean')).reset_index()
RT['rb'] = RT.rb.astype(str)
RT.to_csv(f'{OUT}/wbp_E_rescue_by_f_over_FR1.csv', index=False)
x['drive3'] = pd.cut(x.Istim1, [0, 3, 6, 9], labels=['≤ 3', '3–6', '6–9'])
x['slow'] = x.ratio <= 0.5
RD = x.groupby(['base_reason', 'drive3', 'slow'], observed=True).agg(n=('rescued', 'size'), P=('rescued', 'mean'), P_nf=('nf', 'mean')).reset_index()
RD.to_csv(f'{OUT}/wbp_E_rescue_slow_vs_fast_by_drive.csv', index=False)

# ---------------------------------------------------------------- Fig W1: SIN rescue vs frequency, by parameter stratum
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.0), sharey=True, gridspec_kw={'wspace': 0.12})
for ax, p in zip(axs, ['Istim1', 'forward_syn_weight', 'rho_max', 'Ko_rest']):
    for st in ['low', 'mid', 'high', 'core']:
        m = M[(M.cond == 'ACS') & (M.param == p) & (M.stratum == st)].sort_values('fi')
        if not len(m):
            continue
        rng = S[(S.cond == 'ACS') & (S.param == p) & (S.stratum == st)]['range'].iloc[0]
        ax.fill_between(m.fi, 100 * m.lo, 100 * m.hi, color=STRAT_C[st], alpha=0.18, lw=0)
        ax.plot(m.fi, 100 * m.P, marker='o', ms=2.5, lw=1.0, color=STRAT_C[st], ls='--' if st == 'core' else '-',
                label=f'{st} ({rng})' if st != 'core' else f'physiological ({rng})')
    ax.axvspan(-0.3, 1.5, color='#eeeeee', zorder=0)
    ax.set_xticks(range(5), FBINS, rotation=35, ha='right', fontsize=6)
    ax.set_xlabel('SIN frequency (Hz)')
    ax.set_title(LABEL[p], fontsize=7, loc='left')
    ax.legend(fontsize=5.3, loc='upper right', handlelength=1.6)
axs[0].set_ylabel('Rescued from Critical (%)')
axs[0].text(0.6, 0.8, '< 20 Hz region', fontsize=5.3, color=MUTED, ha='center')
axs[0].set_ylim(0, 37)
fig.suptitle(f'{TITLE}: SIN rescue by frequency, split into thirds of each parameter (all 7 arms pooled)', x=0.05, ha='left', y=1.05, fontsize=7)
save(fig, 'wbp_W1_SIN_rescue_vs_freq_by_param')

# ---------------------------------------------------------------- Fig W2: which parameters change the level vs the window
fig, axs = plt.subplots(1, 2, figsize=(5.6, 3.6), sharey=True, gridspec_kw={'wspace': 0.08})
ii = I[I.cond == 'ACS'].copy()
order = ii.assign(k=np.abs(np.log(ii.int_OR))).sort_values('k').param.tolist()
nice = {p: LABEL.get(p, p).split(',')[0] if p in LABEL else p for p in order}
nice.update({'Istim1': 'Istim1 (drive)', 'forward_syn_weight': 'synaptic weight', 'rho_max': 'ρ$_{max}$ (pump)',
             'Ko_rest': 'K$_o$', 'Extrasyn_glutamate': 'glutamate', 'ATP': 'ATP'})
y = np.arange(len(order))
for ax, (col, lo, hi, q, title) in zip(axs, [('main_OR', 'main_lo', 'main_hi', 'main_q', 'Level: rescue outside region'),
                                              ('int_OR', 'int_lo', 'int_hi', 'int_q', 'Window: change in region advantage')]):
    t = ii.set_index('param').loc[order]
    sig = t[q] < 0.05
    ax.errorbar(t[col], y, xerr=[t[col] - t[lo], t[hi] - t[col]], fmt='none', ecolor='#9a9a9a', elinewidth=0.6)
    ax.scatter(t[col], y, s=10, color=np.where(sig, SIN_C, 'white'), edgecolor=SIN_C, lw=0.7, zorder=3)
    ax.axvline(1, color=MUTED, lw=0.5, ls='--')
    ax.set_xscale('log')
    ax.set_xticks([0.5, 0.7, 1, 1.4, 2], ['0.5', '0.7', '1', '1.4', '2'])
    ax.minorticks_off()
    ax.set_title(title, fontsize=7, loc='left')
    ax.set_xlabel('Odds ratio per SD of the parameter')
axs[0].set_yticks(y, [nice[p] for p in order], fontsize=6)
axs[1].text(1.03, 0.02, 'filled = BH q < 0.05\nwhiskers = 95% CI', transform=axs[1].transAxes, fontsize=5.5, color=MUTED)
fig.suptitle(f'{TITLE}: SIN, logistic model on baseline-Critical runs (arm and seed adjusted)', x=0.02, ha='left', y=0.98, fontsize=7)
save(fig, 'wbp_W2_SIN_parameter_level_vs_window')

# ---------------------------------------------------------------- Fig W3: desynchronisation needs drive; f relative to PYR1 rate
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.1), gridspec_kw={'wspace': 0.35, 'width_ratios': [1, 1, 1.1]})
dcol = {'< 1.7': '#d9d9d9', '1.7–3 (core)': '#d95f0e', '3–4.5': '#9ecae1', '4.5–6': '#4292c6', '6–9': '#08306b'}
for ax, reason, ttl in [(axs[0], 'entrained', '1:1-entrained runs'), (axs[1], 'failure', 'Transmission-failure runs')]:
    for dv, c in dcol.items():
        t = DR[(DR.base_reason == reason) & (DR.drive == dv)].sort_values('fi')
        ax.plot(t.fi, 100 * t.P, marker='o', ms=2.5, lw=1.0, color=c, ls='--' if 'core' in dv else '-', label=f'Istim1 {dv}')
    ax.axvspan(-0.3, 1.5, color='#eeeeee', zorder=0)
    ax.set_xticks(range(5), FBINS, rotation=35, ha='right', fontsize=6)
    ax.set_xlabel('SIN frequency (Hz)')
    ax.set_title(ttl, fontsize=7, loc='left')
    ax.set_ylim(0, 60)
axs[0].set_ylabel('Rescued from Critical (%)')
axs[0].legend(fontsize=5.3, loc='upper right', handlelength=1.6)
ax = axs[2]
labs = ['≤ ¼', '¼–½', '½–1', '1–2', '2–4', '4–8', '> 8']
for reason, c, mk in [('entrained', '#d7301f', 'o'), ('failure', '#3b4a8c', 's')]:
    t = RT[RT.base_reason == reason]
    ax.plot(range(len(t)), 100 * t.P, marker=mk, ms=3, lw=1.0, color=c, label=f'{"1:1 entrained" if reason == "entrained" else "failure"}')
    ax.plot(range(len(t)), 100 * t.P_nf, marker=mk, ms=2.5, lw=0.7, color=c, ls=':', mfc='white')
ax.set_xticks(range(len(labs)), labs, fontsize=6)
ax.set_xlabel('SIN frequency / baseline PYR1 rate')
ax.set_title('Stimulus slower than PYR1', fontsize=7, loc='left')
ax.legend(handles=ax.get_legend_handles_labels()[0] + [Line2D([], [], color=MUTED, ls=':', lw=0.7, label='excl. stimulus-following')],
          fontsize=5.3, loc='upper right')
ax.set_ylim(0, 60)
fig.suptitle(f'{TITLE}: SIN rescue by baseline Critical reason, drive and relative frequency', x=0.05, ha='left', y=1.05, fontsize=7)
save(fig, 'wbp_W3_SIN_desync_needs_drive')

# ---------------------------------------------------------------- Fig W4: severity of each stressor
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True, gridspec_kw={'wspace': 0.1, 'width_ratios': [4, 7, 4]})
for ax, p in zip(axs, ['Extrasyn_glutamate', 'Ko_rest', 'ATP']):
    t = SV[(SV.cond == 'ACS') & (SV.stressor == p)]
    if p == 'Extrasyn_glutamate':
        t = t[~t.bin.str.startswith('normal')]          # 93 Critical runs, region empty
    xs = np.arange(len(t))
    w = 0.38
    ax.bar(xs - w / 2, 100 * t.rescue_in, w, color=SIN_C, label='inside SIN region (< 20 Hz)')
    ax.bar(xs + w / 2, 100 * t.rescue_out, w, color=SIN_C, alpha=0.35, label='outside')
    for xi, (_, r) in zip(xs, t.iterrows()):
        ax.text(xi, 100 * r.rescue_in + 0.8, f'×{r.enrichment:.1f}', ha='center', fontsize=5.3, color=INK)
        ax.text(xi, -3.6, f'n={r.n_crit}', ha='center', fontsize=4.8, color=MUTED)
    ax.set_xticks(xs, t.bin, rotation=30, ha='right', fontsize=6)
    ax.set_xlabel(LABEL[p], labelpad=8)
    ax.set_ylim(-5, 26)
    ax.axhline(0, color=INK, lw=0.6)
    ax.spines['bottom'].set_visible(False)
axs[0].set_ylabel('SIN rescue from Critical (%)')
axs[0].legend(fontsize=5.5, loc='upper left')
fig.suptitle(f'{TITLE}: does the SIN window shrink with stressor severity? (×: enrichment inside / outside)', x=0.05, ha='left', y=1.04, fontsize=7)
save(fig, 'wbp_W4_SIN_window_by_severity')

# ---------------------------------------------------------------- Fig W5: PULSE amplitude dependence by parameter stratum
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.0), sharey=True, gridspec_kw={'wspace': 0.12})
for ax, p in zip(axs, ['Istim1', 'forward_syn_weight', 'rho_max', 'Ko_rest']):
    for st in ['low', 'mid', 'high', 'core']:
        m = M[(M.cond == 'DBS') & (M.param == p) & (M.stratum == st)].sort_values('ai')
        if not len(m):
            continue
        rng = S[(S.cond == 'DBS') & (S.param == p) & (S.stratum == st)]['range'].iloc[0]
        ax.plot(m.ai, 100 * m.P, marker='o', ms=2.5, lw=1.0, color=STRAT_C[st], ls='--' if st == 'core' else '-',
                label=f'{st} ({rng})' if st != 'core' else f'physiological ({rng})')
    ax.set_xticks(range(5), ABINS, rotation=35, ha='right', fontsize=6)
    ax.set_xlabel('PULSE amplitude (µA/cm²)')
    ax.set_title(LABEL[p], fontsize=7, loc='left')
    ax.legend(fontsize=5.3, loc='upper left', handlelength=1.6)
axs[0].set_ylabel('Rescued from Critical (%)')
axs[0].set_ylim(0, 19)
fig.suptitle(f'{TITLE}: PULSE rescue by amplitude, split into thirds of each parameter', x=0.05, ha='left', y=1.05, fontsize=7)
save(fig, 'wbp_W5_PULSE_rescue_vs_amp_by_param')
print(sorted(os.listdir(FIG)))
