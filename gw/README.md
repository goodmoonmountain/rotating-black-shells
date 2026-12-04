# `gw/`: the code of the gravitational paper

This folder holds the code and the stored results of the gravitational paper ("Gravitational waves and pulsar timing can
tell a rotating black-hole mimicker from a Kerr black hole"). The commands that reproduce its results are in the top-level
[`README.md`](../README.md) ("Gravitational waves", "Pulsar timing", "Figures of the gravitational paper"); the
methods document [`docs/methods.pdf`](../docs/methods.pdf), Sec. 7, describes how the code works. Here we list the files.

Everything starts from κ(χ) = M₂/M₂^Kerr of the rotating black shell, the ratio of its spin-induced quadrupole to that of
a Kerr black hole with the same mass and spin, taken from the rows of the nonlinear solver
(`tidal_ads/nonpert/results/thermal_combined_fine.pkl`). The deviation from Kerr is written with one amplitude A,
δκᵢ = A[κ(χᵢ) − 1] for each body at its own spin, so that A = 0 is a Kerr binary and A = 1 a binary of black shells.
Here χ is always a spin.

Environments: the figure scripts of Figs. 1-4, `siqm_reweight.py`, the extraction scripts and `pulsar_forecast/` run in
the environment of [`../requirements.txt`](../requirements.txt); everything that computes waveforms needs LALSuite and
bilby ([`requirements_gw.txt`](requirements_gw.txt), Python 3.12). The LVK data release of GW241011 is expected in
`~/gw241011` (see the top-level README).

## The quadrupole in the waveform

| file | what it does |
|---|---|
| `tiger_siqm.py` | κ(χ) of the black shell (monotone cubic interpolation of the solver rows) and the map of δκᵢ onto the 2PN and 3PN spin-spin phase coefficients of IMRPhenomXPHM through its public TIGER deviation parameters; the 3PN coefficient table `results/tiger_c6_table.npz` is built on first import |
| `shell_phase.py`, `shell_phase_waveform.md` | the independent model: the analytic post-Newtonian phase of the spin-induced moments (2PN, 3PN; with `phase235` also the 3.5PN terms with the octupole) applied to every harmonic of IMRPhenomXPHM up to 458 Hz |
| `SIQM_PHASE_EXPLAINED.md` | how the quadrupole enters the inspiral phase, in words |
| `validate_tiger_siqm.py`, `check_tiger_siqm.py`, `check_tiger_postinspiral.py` | checks of the TIGER route: the mapped coefficients reproduce the post-Newtonian quadrupole phase (`results/validate_tiger_siqm.txt`); the response of the higher harmonics and of the precessing model, the accuracy of the fast likelihood, the quadrupole in the precession equations (`results/check_tiger_siqm_{A,B,C,D}.txt`); where in frequency the deviation acts (`results/tiger_postinspiral.txt`: below about 207 Hz in the dominant harmonic) |

## The public LVK posteriors of GW241011

| file | what it does |
|---|---|
| `extract_siqm_columns.py` | the posterior columns of LVK's two quadrupole runs → `data/siqm_columns.npz` (shipped) |
| `extract_gw190412.py` | the same for GW190412 → `data/siqm_gw190412.npz` (shipped; not used in the paper) |
| `siqm_reweight.py` | prediction band of δκ over the posterior, residual per posterior sample, Bayes factors of the black shell against Kerr (generalized Savage-Dickey ratio) → `results/siqm_reweight.{txt,json}` |
| `run_gw241011_dks.py` | LVK's set-up of GW241011 (maximum-likelihood sample, noise curves, priors, data settings), imported by the Fisher and injection scripts; `check` recomputes the likelihood on the GWOSC strain (`runs/dks_tiger/`) |

## Forecasts

| file | what it does |
|---|---|
| `fisher_forecast.py` | 16-parameter Fisher matrix for GW241011 at O4, A+, A#, Einstein Telescope and Cosmic Explorer, full band → `results/fisher_forecast_pv223.{txt,csv}` |
| `fisher_inspiral_phase.py` | the same with the likelihood cut at 458 Hz, for TIGER and for the analytic phase (with and without 3.5PN) → `results/fisher_inspiral_phase_pv223.{txt,csv}` |
| `fisher_spin_scan.py` | σ(A) as a function of the primary's spin → `results/fisher_spin_scan_TIGER_{full,cut}_pv223.{csv,md}` (one file per spin in the folders of the same name) |
| `diag_tiger_spin_jumps.py` | the diagnosis of the irregular spin dependence with the numerical precession angles (the reason for `PHENOMX_PV=223`) |
| `snr_future_detectors.py`, `noise_curves/` | the detector networks and the noise curves not included in bilby (A#, Cosmic Explorer) |

The output logs of the stored forecasts are in `results/pv223_logs/`.

## Simulated signals

| file | what it does |
|---|---|
| `injection_timing.py` | one zero-noise injection of GW241011 (A = 1 or 0) recovered by nested sampling with A free; settings through environment variables (`INJ_A`, `INJ_FCUT`, `INJ_MODEL`, `NPOOL`, `INJ_RESUME`) |
| `run_injection.sh` | runs it to the end, with the options of the six stored runs |
| `runs/inj_A50/` | the six runs: `A{1,0}_full_np24` (TIGER, full band), `A{1,0}_fcut458_np24` (TIGER, f < 458 Hz), `A{1,0}_fcut458_phase23_np24` (analytic phase); posteriors in `inj_timing_result.json` |
| `analyse_injections.py` | σ(A), medians, Savage-Dickey ratios, comparison with the Fisher widths → `results/inj_A50_summary.{md,txt}`, `inj_A50_posteriors.csv`, `inj_A50_histograms.csv` |
| `profile_A_phase23.py` | the likelihood of the phase23 injection maximized over the other parameters, as a function of A → `runs/profile_A_phase23/profile.{md,csv}` |

## The published LVK analysis

| file | what it does |
|---|---|
| `compare_lvk_branch.py`, `fit_lvk_branch_scales.py`, `fit_lvk_branch_analytic.py` | our likelihood at LVK's posterior samples, compared with the log-likelihoods stored in their release, for rescaled TIGER terms and for the analytic phase at all frequencies → `results/fit_lvk_branch_*.{txt,npz}`, `runs/dks_tiger/compare_lvk_branch.txt` |
| `fisher_analytic_phase.py` | the Fisher width of δκ for that analytic version → `results/fisher_analytic_phase.txt` |
| `lalsiqm/build.sh`, `lalsiqm/patch.py` | builds LALSimulation 7.0.1 with one patch that adds the quadrupole to the spin-precession equations of IMRPhenomXPHM when `LALSIM_SIQM_PREC=1` (a separate conda environment) |
| `fit_lvk_branch_precession.py`, `fisher_siqm_precession.py` | the same comparison and Fisher width with the patched library → `results/fit_lvk_branch_precession.txt`, `results/fisher_siqm_precession.md` |
| `benchmark_divyajyoti.py`, `benchmark_divyajyoti_run.py`, `corner_benchmark_divyajyoti.py` | the q = 5 injection of Divyajyoti et al. (arXiv:2311.05506), as a Fisher calculation and sampled → `results/benchmark_divyajyoti.md`, `runs/bench_div/`, `results/bench_div_corner.md` |

## Pulsar timing

`pulsar_forecast/`: timing model and Fisher forecast for a pulsar around Sgr A*; see its
[`README.md`](pulsar_forecast/README.md) and, for the derivation, `derivation_explained.md` and `back_of_envelope.md`.

## Figures

`figures/`: the scripts of Figs. 1-4 and Extended Data Fig. 1, the figures and the tables of their data
(`*_data.csv`, `*_data.md`). `bash gw/make_figures.sh` redraws them.
