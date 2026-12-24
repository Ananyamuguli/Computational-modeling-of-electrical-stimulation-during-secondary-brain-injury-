"""Frozen settings for the Motif 1 baseline (no-stim) LHS analysis.

Shared by every arm in multiarm_data_motif1/ (imported by lhs_analysis.py).
The block between the FROZEN PHASE REFERENCE markers at the end is written by
motif1_baseline_step5.ipynb (Part I) - do not edit it by hand.
"""
import os

# ---------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))                 # .../multiarm_data_motif1
DATA_CODES_V2 = os.path.abspath(os.path.join(HERE, '..', '..'))   # holds motif1_phase_analysis.py (read-only)
RESULTS_SUBDIR = 'motif1_baseline_results'

# ---------------------------------------------------------------- data columns
TRACE_COLS = ['freq', 'coherence', 'lhs_space']   # array-valued columns stored as strings -> never loaded
SEED_COL = 'seed'
FR_COLS = ['firing_rate_pyr1', 'firing_rate_pyr2']
FR_SCALE = 1000.0                                  # firing rates are stored in kHz -> multiply to get Hz

STRESSORS = ['Ko_rest', 'Extrasyn_glutamate', 'ATP']
# Stressors held constant in an arm are not stored in its CSVs; they are added as constant columns with these values.
# All three are CONFIRMED from the simulation code (not assumed): glutamate 0 mM, Ko_rest 4 mM, ATP 20 uM (confirmed 2026-11-14).
# Constant columns are left out of PRCC, KS tests and trees, but kept for stressor categories and n_abnormal_stressors.
CONSTANT_STRESSORS = {'Extrasyn_glutamate': 0.0, 'Ko_rest': 4.0, 'ATP': 20.0}    # mM, mM, uM
STRESSOR_DEFAULTS = CONSTANT_STRESSORS          # older name, kept so earlier notebooks still import
COLUMN_ALIASES = {'Extrasyn_glu': 'Extrasyn_glutamate'}            # the Glutamate arm uses a short name

PARAMS = ['Ko_rest', 'Extrasyn_glutamate', 'ATP', 'gNa', 'gK', 'gCl', 'gCas', 'Istim1',
          'forward_syn_weight', 'Nao_rest', 'Nai_rest', 'Ki_rest', 'Cao_rest', 'Cai_rest',
          'Cli_rest', 'Clo_rest', 'Mg2', 'rho_max', 'glia_uptake', 'epsilon_kmax', 'Ukcc2',
          'Unkcc1', 'alpha_ampar', 'beta_ampar', 'alpha_nmdar', 'beta_nmdar']

RAW_OUTPUTS = ['firing_rate_pyr1', 'firing_rate_pyr2', 'ht_Na_inact_pyr1', 'ht_Na_inact_pyr2',
               'Isyn_glu', 'Ena_drift_pyr1_mean', 'Ena_drift_pyr2_mean',
               'EK_drift_pyr1_mean', 'EK_drift_pyr2_mean', 'ple_val', 'ple_mean_angle', 'max_coh_val']
DERIVED_OUTPUTS = ['log10_FR_ratio', 'sin_ple_angle', 'cos_ple_angle']
GIBBS_OUTPUTS = ['ENaG_gibbs_pyr1_mean', 'ENaG_gibbs_pyr2_mean', 'EKG_gibbs_pyr1_mean',
                 'EKG_gibbs_pyr2_mean', 'pump_gibbs_pyr1_mean', 'pump_gibbs_pyr2_mean']
INCLUDE_GIBBS = False
# PRCC outputs: the raw angle is circular, so its sin / cos are used instead
OUTPUTS = [o for o in RAW_OUTPUTS if o != 'ple_mean_angle'] + DERIVED_OUTPUTS + (GIBBS_OUTPUTS if INCLUDE_GIBBS else [])
PLV_OUTPUTS = ['ple_val', 'max_coh_val', 'sin_ple_angle', 'cos_ple_angle']

# ---------------------------------------------------------------- transformations
# log10_FR_ratio = log10(FR1 / FR2), NaN if either cell is silent
# sin / cos of ple_mean_angle (degrees)
# PLV placeholder rule: PLV, coherence and angle are NaN when either cell is silent, or when both fire but
#   ple_val == 0, max_coh_val == 0, or either cell fires <= MIN_FR_PLV_HZ (one spike: no phase).
MIN_FR_PLV_HZ = 0.1
# Near-silent rule: a cell fires, but at <= NEAR_SILENT_HZ (one spike in the 10 s window), in either cell.
NEAR_SILENT_HZ = 0.1

# ---------------------------------------------------------------- ratio-based regimes (R = FR1 / FR2)
REGIME_ORDER = ['silent', '1:1 locked', 'intermediate', 'normal ratio', 'transmission failure']
REGIME_V2_ORDER = ['silent', 'near-silent', '1:1 locked', 'intermediate', 'normal ratio', 'transmission failure']
R_LOCKED_MAX = 1.05
R_NORMAL = (1.9, 3.0)
R_FAIL_MIN = 4.0

# ---------------------------------------------------------------- stressor ranges and categories
GLU_PHYSIO_MAX = 0.005          # mM; midpoint between 0 and the first 1-D sweep point (0.01 mM)
GLU_EXPOSED_MIN = 0.01          # mM
GLU_LOW_EXPOSURE_MAX = 0.1      # mM
GLU_BINS = [0, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
KO_NORMAL = (3.5, 4.25)         # mM; adopted 2026-11-25 (was 3.25-4.25, archive_ko_3p25_4p25/; 3.75-5, archive_ko_3p75_5/)
ATP_LOW = 10.0                  # uM; ATP >= 10 is normal (was 7; adopted 2026-11-25). LHS samples up to 35 uM
STRESSOR_CATEGORIES = {
    'glu_cat': ('Extrasyn_glutamate', ['normal', 'low-exposure', 'high-exposure'], 'normal'),  # <0.005 | 0.005-0.1 | >0.1
    'ko_cat':  ('Ko_rest', ['low', 'normal', 'high'], 'normal'),                              # <3.5 | 3.5-4.25 | >4.25
    'atp_cat': ('ATP', ['low', 'normal'], 'normal'),                                           # <10 | >=10
}

# ---------------------------------------------------------------- physiology score of the core parameters
CORE_PHYSIO = {"rho_max": (10, 20), "Istim1": (1.7, 3), "forward_syn_weight": (6, 12),
               "gNa": (40, 65), "gK": (12, 25), "gCas": (0.1, 0.3)}
SCORE_GROUPS = ['0', '1', '2', '>=3']
KEY_DRIVERS = ['rho_max', 'Istim1', 'forward_syn_weight']

# ---------------------------------------------------------------- PRCC settings
PRCC_THRESH = 0.2               # |PRCC| > 0.2 = meaningful effect
FDR_ALPHA = 0.05                # Benjamini-Hochberg
N_BOOT = 500                    # bootstrap resamples, pooled
N_BOOT_SUB = 200                # bootstrap resamples, per seed / per regime
MIN_N_PRCC = 100
N_BINS = 10
MONO_RATIO, MONO_MIN_ETA2 = 0.5, 0.05
SEED_CONSIST_MIN = 4            # same sign as pooled in every seed AND |PRCC| > 0.2 in >= 4 of 5 seeds
# Influential and seed-consistent parameters in the pooled PRCC of the Glu_ATP_Ko arm
# (Step 3 PRCC for non-phase outputs + Step 4 '_v2' PRCC for the PLV outputs), ordered by largest |PRCC|
INFLUENTIAL_PARAMS = ['Istim1', 'Ko_rest', 'forward_syn_weight', 'gK', 'rho_max', 'Ki_rest', 'gCas', 'gNa',
                      'epsilon_kmax', 'Ukcc2', 'gCl', 'Mg2', 'Cli_rest', 'Nai_rest']

# ---------------------------------------------------------------- trees
TREE_DEPTH, MIN_LEAF, CV_FOLDS, RANDOM_STATE = 3, 50, 5, 0
MIN_CELL_N = 15

# ---------------------------------------------------------------- phases (rules come from motif1_phase_analysis.py)
PHASE_ORDER = ['Normal', 'Subcritical', 'Critical']
PHASE_CODES = {'A': 'Normal', 'B': 'Subcritical', 'C': 'Critical', 'U': 'Undetermined'}
# Map from the phase file's homeostasis measure names to LHS columns (the file's measures, nothing added)
PHASE_MEASURES = {'PLV_angle': 'ple_mean_angle', 'I_syn': 'Isyn_glu',
                  'dEK1': 'EK_drift_pyr1_mean', 'dEK2': 'EK_drift_pyr2_mean',
                  'dENa1': 'Ena_drift_pyr1_mean', 'dENa2': 'Ena_drift_pyr2_mean',
                  'h1': 'ht_Na_inact_pyr1', 'h2': 'ht_Na_inact_pyr2'}
PHASE_KWARGS = {'PLV_angle': 'plv_angle', 'I_syn': 'i_syn', 'dEK1': 'dek1', 'dEK2': 'dek2',
                'dENa1': 'dena1', 'dENa2': 'dena2', 'h1': 'h1', 'h2': 'h2'}
# Reference runs: glutamate-free arms, baseline files, all three stressors normal, physio_score >= REF_MIN_SCORE
REFERENCE_ARMS = {'Ko': 'Ko', 'ATP': 'ATP', 'ATP_Ko': 'ATP_Ko'}        # arm -> folder (siblings of Glu_ATP_Ko)
REF_MIN_SCORE = 2
# Tolerance scale per measure = tol x (max - min) of the measure over ALL runs of the reference arms
# ("range" mode of the phase file; tol = the file's default, read from classify_motif1).

# ---------------------------------------------------------------- figure colours (Okabe-Ito, colour-blind friendly)
REGIME_COLORS = {'silent': '#999999', 'near-silent': '#CCCCCC', '1:1 locked': '#0072B2',
                 'intermediate': '#E69F00', 'normal ratio': '#009E73', 'transmission failure': '#D55E00'}
PHASE_COLORS = {'Normal': '#009E73', 'Subcritical': '#E69F00', 'Critical': '#D55E00'}
RC_PARAMS = {"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 13,
             "ytick.labelsize": 13, "legend.fontsize": 13, "figure.dpi": 120, "savefig.dpi": 300,
             "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False,
             # white backgrounds everywhere, so figures stay readable in dark mode
             "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
             "savefig.transparent": False}

# ---------------------------------------------------------------- stimulation (Steps 7 / 7b)
STIM_RESULTS_SUBDIR = 'motif1_stim_results'
# ACS and DBS are separate conditions on the same parameter sets as the baseline (choice0 = baseline, choice1 = ACS,
# choice2 = DBS). Baseline runs had both stimulations at 0, ACS runs had DBS at 0, DBS runs had ACS at 0.
# The stimulation parameters are columns of the combined scalar tables (<arm>_allseeds_<baseline|ACS|DBS>_scalars.csv).
# For an arm whose tables lack them, add_stim_columns() takes them from the last four entries of each run's
# 'lhs_space' in the *_ACStim_robustness_analysis_<seed-1>_choice<k>_2.pkl files - in order Amp_sin (= Amp_ac),
# f_sin (= f_ac), Amp_dbs, f_dbs (confirmed by the author) - matching pickle rows to table rows by the model
# parameter values, not by position.
STIM_COLS = ['Amp_ac', 'f_ac', 'Amp_dbs', 'f_dbs']           # order of the last four lhs_space entries
# Input / pipeline tables per arm (the originals are never overwritten):
#   source:   <arm>_allseeds_baseline.csv (may hold trace columns), <arm>_allseeds_<ACS|DBS>_scalars.csv
#             (fallback if a combined file is missing: Seed<s>_<arm>[_AC|_DBS].csv)
#   pipeline: <arm>_allseeds_baseline_scalars.csv, <arm>_allseeds_<ACS|DBS>_scalars_with_stim.csv
#             (numeric columns only, seed / run_id, and the four stimulation columns)
PIPELINE_STIM_SUFFIX = '_with_stim'
STIM_CONDITIONS = {
    'ACS': dict(csv_tag='ACS', seed_suffix='AC', choice=1, amp='Amp_ac', freq='f_ac'),
    'DBS': dict(csv_tag='DBS', seed_suffix='DBS', choice=2, amp='Amp_dbs', freq='f_dbs'),
}
STIM_PARAM_UNITS = {'Amp_ac': 'µA/cm²', 'f_ac': 'Hz', 'Amp_dbs': 'µA/cm²', 'f_dbs': 'Hz'}
PARAM_MATCH_RTOL = 1e-12        # baseline vs stimulated parameters must agree to this relative tolerance
# Outcomes (per run, per condition)
#   primary (reference-independent): rescued = "rescued from Critical": baseline Critical -> not Critical;
#                                    harmed = baseline not Critical -> Critical
#   reported alongside: reached_normal = stimulated phase Normal (the "restored" of motif1_restoration.py);
#   improved / unchanged / worsened by phase rank (C < B < A), as in motif1_restoration.py
STIM_DELTA_OUTPUTS = ['firing_rate_pyr1', 'firing_rate_pyr2', 'log10_FR_ratio', 'Ena_drift_pyr1_mean', 'Ena_drift_pyr2_mean',
                      'EK_drift_pyr1_mean', 'EK_drift_pyr2_mean', 'ht_Na_inact_pyr1', 'ht_Na_inact_pyr2', 'Isyn_glu',
                      'ple_val', 'sin_ple_angle', 'cos_ple_angle']
STIM_DRIVERS = ['forward_syn_weight', 'Istim1', 'Ko_rest', 'rho_max']
# Matched-dose comparison: the ranges both conditions sampled
OVERLAP_AMP = (1.5, 9.0)        # µA/cm²
OVERLAP_FREQ = (50.0, 150.0)    # Hz
# Mechanism check: PYR2 "follows the stimulus" if FR2 is within FOLLOW_TOL of f_stim x k, k in FOLLOW_FRACTIONS
FOLLOW_TOL = 0.10
FOLLOW_FRACTIONS = (1.0, 1 / 2, 1 / 3)
# Dose-response and maps (the therapeutic window of Step 7 is replaced by these)
DOSE_BINS = 8                   # equal-count bins of amplitude / frequency for the dose-response curves
STIM_MAP_BINS = 5               # equal-count bins per axis of the amplitude x frequency maps
RHO_BINS = 8                    # equal-count bins of rho_max for the pump-capacity dependence

# >>> FROZEN PHASE REFERENCE (written by motif1_baseline_step5.ipynb, Part I)
PHASE_REFERENCE = {'kind': 'band 5-95%', 'label': 'clean runs, band 5-95%, tol 0.05, scale from 1d', 'runs': 'stressors normal, both cells >= f_min, 1.9 <= R <= 3 (no score filter)', 'band': [5, 95], 'tol': 0.05, 'scale_source': '1d', 'min_score': None, 'n_runs': 93, 'n_per_arm': {'ATP': 79, 'ATP_Ko': 6, 'Ko': 8}, 'primary_outcome': 'Critical vs non-Critical', 'ko_normal': [3.5, 4.25], 'atp_low': 10.0, 'frozen_by': 'range_comparison_ko3p5_atp10/freeze_and_step6_check.py (Step 6 rules, Ko 3.5-4.25, ATP >= 10)', 'measures': {'PLV_angle': {'column': 'ple_mean_angle', 'median': 14.13900499363047, 'env_lo': 3.345457469790669, 'env_hi': 68.61198859680466, 'range_1d_sweeps': 72.23562280953257, 'range_ref_p05_p95': 65.26653112701399, 'scale': 3.6117811404766287}, 'I_syn': {'column': 'Isyn_glu', 'median': -0.1650390931916933, 'env_lo': -0.2263126828145491, 'env_hi': -0.11624778094571954, 'range_1d_sweeps': 0.1809836493419795, 'range_ref_p05_p95': 0.11006490186882957, 'scale': 0.009049182467098975}, 'dEK1': {'column': 'EK_drift_pyr1_mean', 'median': 16.18999852344775, 'env_lo': 6.555223625822806, 'env_hi': 25.720951161217958, 'range_1d_sweeps': 39.88882667991155, 'range_ref_p05_p95': 19.165727535395153, 'scale': 1.9944413339955778}, 'dEK2': {'column': 'EK_drift_pyr2_mean', 'median': 0.0092590801100976, 'env_lo': -7.241441587006294, 'env_hi': 7.882745369429268, 'range_1d_sweeps': 35.50838687015044, 'range_ref_p05_p95': 15.124186956435562, 'scale': 1.775419343507522}, 'dENa1': {'column': 'Ena_drift_pyr1_mean', 'median': -30.08575348843197, 'env_lo': -47.630393673377306, 'env_hi': -15.329741692668312, 'range_1d_sweeps': 24.98963710469864, 'range_ref_p05_p95': 32.30065198070899, 'scale': 1.249481855234932}, 'dENa2': {'column': 'Ena_drift_pyr2_mean', 'median': -18.32324820469412, 'env_lo': -47.27963387836425, 'env_hi': -4.62851397504397, 'range_1d_sweeps': 46.78111908068868, 'range_ref_p05_p95': 42.65111990332028, 'scale': 2.3390559540344342}, 'h1': {'column': 'ht_Na_inact_pyr1', 'median': 0.5108186291899055, 'env_lo': 0.42187525552522553, 'env_hi': 0.5854149369876028, 'range_1d_sweeps': 0.23191987184580348, 'range_ref_p05_p95': 0.1635396814623773, 'scale': 0.011595993592290174}, 'h2': {'column': 'ht_Na_inact_pyr2', 'median': 0.8615003576611044, 'env_lo': 0.7133320966207978, 'env_hi': 0.9044408046383547, 'range_1d_sweeps': 0.5022274221757579, 'range_ref_p05_p95': 0.19110870801755697, 'scale': 0.025111371108787896}}}
# <<< FROZEN PHASE REFERENCE
