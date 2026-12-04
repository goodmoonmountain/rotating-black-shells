# Rotating black shells: code, results and figure data

This repository accompanies two papers by Ulf Danielsson and Suvendu Giri:

1. **A rotating black-hole mimicker at all spins: the black shell, its thermodynamics and its electromagnetic observables**
   (the "electromagnetic paper" below). [arXiv:2612.06195](https://arxiv.org/abs/2612.06195).
2. **Gravitational waves and pulsar timing can tell a rotating black-hole mimicker from a Kerr black hole** (the
   "gravitational paper" below). arXiv: *link to be added*.

A black shell is a horizonless black-hole mimicker motivated by string theory: a brane carrying a gas of traceless matter
separates an anti-de Sitter (AdS) interior from a vacuum exterior. The electromagnetic paper constructs the rotating black shell at
all spins with the matter in thermal equilibrium, studies its thermodynamics, and computes what it looks like to
electromagnetic observations. The gravitational paper asks how its larger spin-induced quadrupole moment can be tested
with gravitational waves and pulsar timing: it compares the prediction with the public LVK posteriors of GW241011,
forecasts what future detector networks can measure, checks the forecast with simulated signals, and forecasts the timing
of a pulsar orbiting Sgr A*. Its code and results are in the folder `gw/`.

The repository contains

- the solvers that construct the rotating shell: a series in the spin and a nonlinear elliptic solver, the entropy
  calculation, and the solver for the AdS interior;
- the ray tracer and what is computed with it: light rings, images, the photon ring, a plunging hot spot, thin-disk
  spectra and the disk tables of our XSPEC models;
- the X-ray fits of LMC X-1, Cyg X-1 and GRS 1915+105, with the scripts that download and reduce the public data;
- the gravitational-wave analysis (the quadrupole in the waveform, the reanalysis of the LVK posteriors of GW241011,
  Fisher forecasts, simulated signals recovered by nested sampling) and the pulsar-timing forecast;
- the stored results of all of these, so that the numbers in the papers can be checked without rerunning anything;
- the script behind every figure, and for every figure a table of its full data (`*_data.csv`, `*_data.md`).

The methods document [`docs/methods.pdf`](docs/methods.pdf) describes how the code works and which file implements which
step.

Throughout, χ = J/M² is the spin of the black shell and a* the spin of a Kerr black hole. In X-ray results χ² is the
goodness-of-fit statistic, never the spin. Units G = c = 1, and M = 1 in the solvers.

## Layout

| folder | content |
|---|---|
| `tidal_ads/` | **the rotating black shell in thermal equilibrium** (the solution of the electromagnetic paper). `num_mp_thermal.py`: series in the spin to χ¹⁴; `nonpert/`: nonlinear solver, continued to χ = 0.999; `raytracing/`: images, photon ring, plunge and disk spectra of this solution; `xspec/`: fits of X-ray data; `figures/`: figure scripts, `figures/electromagnetic/`: the figures of the electromagnetic paper with their data tables; `results/`: stored results |
| `maxent/` | the entropy of the shell at fixed M and J: first law, entropy extremum and maximum (Sec. VII and App. D of the electromagnetic paper) |
| `bubble/` | the AdS interior: the vacuum Einstein equations with negative cosmological constant, solved inside the shell (Einstein–DeTurck) |
| `perturbative/` | the exterior solved exactly, order by order in the spin (rational arithmetic); the junction conditions at 30–50 digits. `tidal_ads/num_mp_thermal.py` builds on it |
| `nonperturbative/` | the elliptic free-boundary solver (Chebyshev collocation, Newton, JAX). `tidal_ads/nonpert/` builds on it. Run on its own it gives the shell with a pure-AdS interior (App. G of the electromagnetic paper) |
| `stress/`, `comparison/` | the stress tensor on the shell and the comparison of the two solvers, for the pure-AdS shell of App. G |
| `raytracing/` | the ray tracer (null geodesics in any stationary axisymmetric metric, JAX), the Kerr and black-shell metrics, light rings, circular orbits, thin disks, fits of disk spectra, disk tables for XSPEC |
| `xspec/` | the XSPEC models `krdisk` (Kerr), `thdisk` (the rotating black shell) and `bsdisk` (the shell with a pure-AdS interior) and the fits of real spectra; setup and pitfalls in [`xspec/README_XRAY.md`](xspec/README_XRAY.md) |
| `gw/` | **the gravitational paper**: the spin-induced quadrupole in the gravitational waveform, the reanalysis of the public GW241011 posteriors, Fisher forecasts, simulated signals, the comparison with the published LVK analysis (`gw/`), the pulsar-timing forecast (`gw/pulsar_forecast/`), the figures with their data tables (`gw/figures/`); file guide in [`gw/README.md`](gw/README.md) |
| `docs/` | the methods document; `docs/figures/shared/` holds the shared plot style and the figure scripts of App. G |

The folder names are those of our working repository. In particular `tidal_ads` stands for "tidally deformed AdS
interior", and file names containing `thermal` refer to the shell in thermal equilibrium, which the papers call simply
the rotating black shell. `pure` refers to the shell with a pure-AdS interior of App. G.

## Setup

All Python code outside `xspec/` runs in one environment (Python 3.11 or newer):

```
python3 -m venv ~/.venvs/blackshell
source ~/.venvs/blackshell/bin/activate
python3 -m pip install -r requirements.txt     # numpy, scipy, sympy, mpmath, gmpy2, matplotlib, jax, h5py
```

We used Python 3.14.3, numpy 2.5.4, scipy 1.18.1, sympy 1.14.0, mpmath 1.3.0, gmpy2 2.3.2, matplotlib 3.11.2 and
jax 0.12.0.1 (CPU). Several shell scripts activate `~/.venvs/blackshell` themselves. The figures use the Latin Modern
Roman fonts ("LM Roman 8") if they are installed and fall back to another serif font otherwise; Fig. 2 also needs
`pdflatex` with TikZ and `pdftoppm`.

The X-ray fits need HEASoft with PyXspec in a separate conda environment ([`xspec/README_XRAY.md`](xspec/README_XRAY.md),
section 1).

The gravitational-wave code (everything in `gw/` except `gw/pulsar_forecast/` and the figure scripts of Figs. 1-4) needs
LALSuite and bilby, in a second environment with Python 3.12:

```
python3.12 -m venv ~/.venvs/gw
source ~/.venvs/gw/bin/activate
python3 -m pip install -r gw/requirements_gw.txt     # bilby 2.8.2, dynesty 3.1.0, lalsuite 8.0.2, gwpy, corner, ...
```

The pulsar-timing forecast needs only numpy and scipy. One comparison with the published LVK analysis uses a patched
LALSimulation, built by `gw/lalsiqm/build.sh` (see the methods document).

## Data archive

The ray-traced images are too large for a git repository (3.3 GB): the thin-disk images of the shell and of Kerr
(`tidal_ads/results/disk/`, `tidal_ads/results/disk_fig15/`, `raytracing/results/disk/`) and the traces of the plunging
hot spot (`tidal_ads/results/plunge/*.npz`). They are in a separate data archive, *link to be added*, which has the same
folder layout and is unpacked on top of the repository. Everything derived from them (fitted spins, spectra, light
curves, XSPEC tables) is in the repository, and only three figures need the archive: Fig. 14(b), Fig. 16 and Fig. 31.

## Figures of the electromagnetic paper

`bash make_figures.sh` redraws all figures from the stored results in about three minutes
(`bash make_figures.sh data` includes the three that need the data archive; `bash make_figures.sh ridge vlbi` redraws
single figures). The script is also the record of the options used for each published figure. The figures and their
data tables are written to `tidal_ads/figures/electromagnetic/`.

| Fig. | file | script | reads |
|---|---|---|---|
| 1 | `blackshell_art_thermal.pdf` | `adsinterior_fields.py`, `make_blackshell_art_thermal.py` | `bubble/results/bubble_chi0.7000_24_20_rot.pkl`, `tidal_ads/figures/data/gas_thermal.pkl`, `tidal_ads/figures/data/gas_thermal_art_0.70.pkl`, `tidal_ads/nonpert/results/prodlayout_thermal_56_32.pkl` |
| 2 | `construction.pdf` | `fig_construction_thermal.py`, `fig_shape_bl_thermal.py`, `shell_geometry_np.py` | `tidal_ads/nonpert/results/prodlayout_thermal_96_72.pkl` |
| 3 | `matching.pdf` | `fig_matching_thermal.py` | `tidal_ads/nonpert/results/thermal_combined_fine.pkl` |
| 4 | `tides.pdf` | `fig_tides_thermal.py` | `tidal_ads/nonpert/results/thermal_combined_fine.pkl` |
| 5 | `adsinterior.pdf` | `adsinterior_fields.py`, `fig_adsinterior_thermal.py` | `bubble/results/bubble_chi0.*` (6 files) |
| 6 | `gasspin.pdf` | `fig_gasspin_thermal.py` | `tidal_ads/figures/fine/data/gas_thermal_combined.pkl` |
| 7 | `ridge.pdf` | `fig_ridge_thermal.py` | `maxent/surface/data/*.npz` (37 files), `maxent/results/*.pkl` (5 files), `tidal_ads/nonpert/results/family_thermal_56_32_25.pkl` |
| 8 | `multipoles.pdf` | `fig_multipoles_paper.py`, `run_fine.py` | `tidal_ads/nonpert/results/thermal_combined_fine.pkl`, `tidal_ads/results/mp_thermal/multipoles_N14.pkl` |
| 9 | `shape.pdf` | `fig_construction_thermal.py`, `fig_shape_bl_thermal.py`, `shell_geometry_np.py` | `tidal_ads/nonpert/results/prodlayout_thermal_96_72.pkl` |
| 10 | `lightrings.pdf` | `fig_lightrings_thermal.py` | `raytracing/results/*` (4 files), `tidal_ads/figures/data/lightrings_thermal_48_28.pkl`, `tidal_ads/figures/fine/data/lightrings_thermal_combined.pkl` |
| 11 | `image.pdf` | `fig_image_thermal.py` | `tidal_ads/results/images/shell_bands_chi0.9_i60_56_32.pkl` |
| 12 | `vlbi.pdf` | `fig_vlbi_thermal.py` | `tidal_ads/results/images/vlbi/vlbi_ring.pkl` |
| 13 | `ehttwins.pdf` | `fig_ehttwins_thermal.py` | `tidal_ads/results/eht/*.npz` (4 files), `tidal_ads/results/images/vlbi/vlbi_ring.pkl` |
| 14a | `plunge_chi0.9.pdf` | `fig_plunge_thermal.py` | `tidal_ads/results/plunge/plunge_psfig_chi0.90.csv` |
| 14b | `plunge_images_chi0.9.pdf` | `fig_plunge_images_thermal.py` | `tidal_ads/nonpert/results/thermal_combined_pre26nov.pkl`, `tidal_ads/results/plunge/*` (5 files) |
| 15 | `fit27.pdf` | `fig_fit27_thermal.py` | `raytracing/results/disk/fit_160x96_i27.5.pkl`, `raytracing/results/disk/fit_160x96_i47.pkl`, `raytracing/results/disk/fit_160x96_i60.pkl`, `tidal_ads/results/disk/fit_320x192_i27.5.pkl`, `tidal_ads/results/disk/fit_640x384_i27.5.pkl`, `tidal_ads/results/disk_fig15/fit_160x96_i*.pkl` (4 files) |
| 16 | `spectra.pdf` | `fig_spectra_thermal.py` | `raytracing/results/disk/fit_160x96_i27.5.pkl`, `tidal_ads/results/disk/*.pkl` (129 files) |
| 17 | `xray_fits.pdf` | `fig_cyg_fit_thermal.py`, `fig_lmc_fit_thermal.py`, `fig_xray_fits_thermal.py` | `tidal_ads/results/disk/fit_kev_160x96_i27.5_CygX-1_binary.txt`, `tidal_ads/results/disk/fit_kev_160x96_i36.4_LMCX-1.txt`, `tidal_ads/results/xspec/cygx1/fit_real_CygX-1_664301010*.txt` (13 files), `tidal_ads/results/xspec/lmcx1/fit_real_LMCX-1_U_thermal_all4.txt` |
| 18 | `diskgeom.pdf` | `fig_diskgeom.py` | (a schematic) |
| 19 | `winding.pdf` | `adsinterior_fields.py`, `fig_adsinterior_thermal.py`, `fig_tides_thermal.py`, `fig_winding_thermal.py` | `bubble/results/bubble_chi0.*` (6 files), `tidal_ads/nonpert/results/thermal_combined_fine.pkl` |
| 20 | `coords.pdf` | `fig_coords_thermal.py` | `bubble/results/bubble_chi0.9000_24_20_rot.pkl`, `tidal_ads/nonpert/results/thermal_combined_fine.pkl` |
| 21 | `conv.pdf` | `fig_convergence_thermal.py` | `tidal_ads/nonpert/results/*.pkl` (27 files), `tidal_ads/results/areal_thermal/areal_N*.pkl` (4 files), `tidal_ads/results/mp_thermal/multipoles_N*.pkl` (4 files) |
| 22 | `pertconv.pdf` | `fig_convergence_thermal.py` | `tidal_ads/nonpert/results/*.pkl` (27 files), `tidal_ads/results/areal_thermal/areal_N*.pkl` (4 files), `tidal_ads/results/mp_thermal/multipoles_N*.pkl` (4 files) |
| 23 | `continuation.pdf` | `fig_continuation_thermal.py` | `tidal_ads/nonpert/results/thermal_combined_fine.pkl` |
| 24 | `bubbleconv.pdf` | `fig_bubbleconv_thermal.py` | `bubble/results/bubble_chi0.*.txt` (26 files) |
| 25 | `tides_pole.pdf` | `fig_tides_thermal.py` | `tidal_ads/nonpert/results/thermal_combined_fine.pkl` |
| 26 | `spectrum_all.pdf` | `fig_spectrum_thermal.py` | `tidal_ads/results/xspec/cygx1/fit_real_CygX-1_664301010*.npz` (10 files), `tidal_ads/results/xspec/lmcx1/fit_real_LMCX-1_U_thermal_all4_spectra.npz` |
| 27 | `pure_fig_lightrings.pdf` | `fig_lightrings.py` | `raytracing/results/*` (4 files) |
| 28 | `pure_fig_image.pdf` | `fig_image.py` | `raytracing/results/shell_bands_chi0.9_i60_56_32.pkl` |
| 29 | `pure_fit27.pdf` | `fig_fit27.py` | `raytracing/results/disk/fit_160x96_i27.5.txt`, `raytracing/results/disk/fit_160x96_i47.txt`, `raytracing/results/disk/fit_160x96_i60.txt` |
| 30 | `pure_kev.pdf` | `fig_kev.py` | `docs/figures/shared/kev_spectra.npz`, `raytracing/results/disk/fit_kev_160x96_i27.5.txt`, `raytracing/results/disk/fit_kev_160x96_i47.txt`, `raytracing/results/disk/fit_kev_160x96_i60.txt` |
| 31 | `pure_spectra.pdf` | `fig_spectra.py` | `raytracing/results/disk/*.pkl` (5 files) |
| 32 | `pure_lmcx1_edges.pdf` | `fig_edges.py` | `raytracing/results/disk/fit_kev_160x96_i36.4_LMCX-1.txt`, `xspec/results/uniform/channels.json`, `xspec/results/uniform/lmcx1/fit_real_LMCX-1_U*.txt` (7 files) |
| 33 | `pure_cygx1_edges.pdf` | `fig_edges.py` | `raytracing/results/disk/fit_kev_160x96_i27.5_CygX-1_binary.txt`, `xspec/results/uniform/channels.json`, `xspec/results/uniform/cygx1/fit_real_CygX-1_664301010*.txt` (21 files) |
| 34 | `pure_grs1915_edges.pdf` | `fig_edges.py` | `raytracing/results/disk/fit_kev_160x96_i60_GRS1915+105.txt`, `xspec/results/uniform/channels.json`, `xspec/results/uniform/grs1915/fit_real_GRS1915+105_*.txt` (33 files) |

The scripts of Figs. 1-26 are in `tidal_ads/figures/`, those of Figs. 18 and 27-34 in `docs/figures/shared/`. Inputs under
`tidal_ads/results/disk*/kerr_a*`, `raytracing/results/disk/kerr_a*` and `tidal_ads/results/plunge/*.npz` are in the data
archive. Fig. 18 is a schematic drawn by `docs/figures/shared/fig_diskgeom.py`; the stored file is the published one (the
plot style has changed its font size since, so `bash make_figures.sh diskgeom` gives slightly different lettering).

## Figures of the gravitational paper

`bash gw/make_figures.sh` redraws Figs. 1-4 from the stored results in about half a minute; `bash gw/make_figures.sh ed`
also draws Extended Data Fig. 1, which needs the gravitational-wave environment and the LVK data release (below). The
figures and their data tables are written to `gw/figures/`.

| Fig. | file | script | reads |
|---|---|---|---|
| 1 | `fig1_halves.pdf` | `gw/figures/fig1_halves.py` | `tidal_ads/figures/electromagnetic/shape_data.csv` |
| 2 | `fig2_quadrupole.pdf` | `gw/figures/fig2_quadrupole.py` | `tidal_ads/nonpert/results/thermal_combined.pkl`, `gw/data/siqm_columns.npz` |
| 3 | `fig3_forecast.pdf` | `gw/figures/fig3_forecast.py` | `gw/results/fisher_forecast_pv223.csv`, `fisher_inspiral_phase_pv223.csv`, `fisher_spin_scan_TIGER_{full,cut}_pv223.csv` |
| 4 | `fig4_pulsar.pdf` | `gw/pulsar_forecast/plot_forecast.py`, `gw/figures/fig4_pulsar.py` | `gw/pulsar_forecast/results/scan.jsonl`, `tidal_ads/figures/electromagnetic/multipoles_data.csv` |
| ED 1 | `edfig1_injections.pdf` | `gw/figures/edfig1_injections.py` | `gw/runs/inj_A50/A{1,0}_full_np24/inj_timing_result.json`, `tidal_ads/nonpert/results/thermal_combined_fine.pkl`, the LVK posterior files of GW241011 |
| ED Table 1 | (in the text) | | `gw/results/fisher_forecast_pv223.csv`, `gw/results/fisher_inspiral_phase_pv223.csv` |

## Which solution rows were used where

The nonlinear solver stores one "row" per spin. Two sets of rows appear in the results:

- `tidal_ads/nonpert/results/thermal_combined_fine.pkl` (128 rows, χ = 0.02 to 0.999): the final rows, from the
  96×72×57 grid up to χ = 0.95 and the 80×112×71 grid above. All figures of the solution itself use them (Figs. 3, 4,
  6, 8, 9, 10, 23, 25). `thermal_combined.pkl` holds the same rows up to χ = 0.9942 (107 rows).
- `tidal_ads/nonpert/results/thermal_combined_pre26nov.pkl`: the earlier rows, on the 56×32×25 grid up to
  χ = 0.95 and mostly on the 80×56×33 grid above. The stored ray tracing (lensing bands, photon rings, plunge, thin-disk images, the limb test up to
  χ = 0.9942) and the AdS interiors at χ = 0.3, 0.7 and 0.9 were computed from these. The two sets agree to better
  than 10⁻⁶ in the quantities that enter (the convergence study is Fig. 21), and
  `tidal_ads/results/images/vlbi_res96/compare.md` repeats the photon-ring analysis on the final rows.

To reproduce a stored ray-traced file exactly, select the earlier rows with
`THERMAL_ROWS=tidal_ads/nonpert/results/thermal_combined_pre26nov.pkl` (absolute path) in front of the command.

## Reproducing the results

The scripts write into the `results/` folder of their own directory, so a rerun overwrites the stored files and
`git diff` shows what changed. Times are wall-clock times on a laptop (Apple M-series) with the number of threads or
processes stated; each stored result has its log next to it where one was kept. The methods document gives the
equations behind each step.

### The solution: series in the spin (`perturbative/`, `tidal_ads/num_mp_thermal.py`)

```
cd perturbative/results
python3 -u ../run_order.py N dps D > result_aN.txt       # exact exterior to chi^N -> ernst_N{N}.pkl (N = 14: about 3 h)
cd ../../tidal_ads/results                                # ernst_N{N}.pkl here are links to perturbative/results
python3 ../num_mp_thermal.py N D dps thermal > run_N{N}_thermal.txt     # junction with thermal equilibrium
```
Stored: (N, D, dps) = (8, 20, 30), (10, 20, 30), (12, 30, 40), (14, 40, 50); 39 s, 2 min, 12 min, 76 min. The exact
exteriors `ernst_N*.pkl` are stored, so only the second step has to be rerun. Mode `pure` instead of `thermal` gives the
pure-AdS shell, mode `tolman` imposes Tolman's law without rigid rotation. Radii and multipoles of a series solution:
`python3 ../../../perturbative/areal.py N` and `multipoles.py N`, run inside `tidal_ads/results/areal_thermal/` and
`mp_thermal/` (they read `nummp_N{N}.pkl` and `ernst_N{N}.pkl` from the current folder, where these are links).

### The solution: nonlinear solver (`nonperturbative/`, `tidal_ads/nonpert/`)

```
cd tidal_ads/nonpert
K=18 python3 -u run_family_thermal.py 96 72 57 > results/family_96_72_57_K18.log    # chi = 0.02 ... 0.95; 56 min, 3 threads
python3 -u run_family_thermal.py 80 56 33 0.95 > results/family_80_56_33.log        # seed of the high-spin runs; 15 min
python3 -u run_limit_thermal.py 80 56 33 0.01 21600 > results/limit_80_56_33.log    # continuation in the lapse; 20 min
FINE_SUFFIX=_low python3 -u run_limit_fine.py 80 56 33 0.1109 80 112 71 34 0.0489 25200    # chi = 0.953 ... 0.988; 1 h
python3 -u run_limit_fine.py 80 56 33 0.049 80 112 71 34 0.014 36000                       # chi = 0.989 ... 0.999; 3.9 h
python3 combine_thermal_best.py      # -> results/thermal_combined_fine_best.pkl (= thermal_combined_fine.pkl)
python3 export_rows.py 96 72 57 18   # rows in the layout of nonperturbative/, for the ray tracer
```
Grids are Ns × Ny × Nu (exterior radial × angular × interior nodes) and K is the number of tide modes. The runs on the
80×112×71 grid need about 10 GB of memory. The other grids of the convergence study (Fig. 21) are made with the same
two scripts; `results/launch_*.sh` are the launchers used, the logs are next to the results, and `results/fine_rows.md` lists the rows
at high spin.
Checks: `check_causality_thermal.py` (signature, axis, timelike matter), `first_law.py`.

### Entropy (`maxent/`)

The scripts, run inside `maxent/`: `pure_start.py` (starting point), `maxent.py CHI` (climb in entropy at fixed M
and J; 3–6 min), `maxent_branch.py` (the branch of maxima; 26 min), `first_variation.py` and `hess_thermal.py` (first
and second variation at the equilibrium solution), `surface/ridge_data.py`, `surface/contour_data.py`, `surface/contour_fill.py`
(the entropy surface of Fig. 7).

### The AdS interior (`bubble/`)

```
python3 bubble/boundary_data.py 0.3 0.7 0.9                 # boundary metric of the interior from the solver rows
cd bubble && python3 run_bubble.py 0.9 24 20 --rot          # Einstein-DeTurck solve, continued from pure AdS; 8 min
bash results/launch_best_conv.sh                            # the resolution study of Fig. 24 (1.2 h on 8 processes)
python3 linear_check.py                                     # against the analytic linear solution
```
The interior at χ = 0.999 (`run_bubble.py 0.9990 56 40 --best --rot --dl 0.1 --ftol 3e-9 --grow 6`) takes about 3 h.
The stored interiors at χ = 0.3, 0.7, 0.9 used the earlier rows (`BUBBLE_SRC=thermal_combined_pre26nov.pkl`).

### Light rings, orbits, images (`raytracing/`, `tidal_ads/raytracing/`)

```
python3 tidal_ads/figures/run_fine.py lightrings_thermal_data.py combined     # light rings; 20 s
python3 tidal_ads/figures/run_fine.py isco_thermal_data.py                    # circular orbits, ISCO, efficiency; 16 s
python3 tidal_ads/raytracing/images_thermal.py bands 0.9 60                   # lensing bands (Fig. 11); 24 min
python3 tidal_ads/raytracing/images_thermal.py vlbi CHI 17,30,40,50,60,70,80  # photon rings; about 10 core-hours for 8 spins
python3 tidal_ads/raytracing/vlbi_thermal.py                                  # Kerr fits to the rings (Fig. 12)
python3 tidal_ads/raytracing/eht_thermal.py shell thermal 96 72 0.95 80 --N 512    # images of Fig. 13; 29 core-hours each
python3 tidal_ads/raytracing/plunge_thermal.py trace thermal 0.9 20 --N 400 --nproc 2    # plunging hot spot; 2.8 h
python3 tidal_ads/raytracing/plunge_thermal.py ring thermal 0.9 20 --nproc 8             # 1.8 h
python3 tidal_ads/raytracing/run_ps_fig_thermal.py --chi 0.9 --twin 0.8832               # light curves of Fig. 14(a)
python3 tidal_ads/raytracing/grazing_rays.py thermal 0.95                     # rays tangent to the shell (none escapes); 2 min
```
`run_fine.py SCRIPT` runs a script of `tidal_ads/figures/` on the final rows and writes under `tidal_ads/figures/fine/`.
The ray tracer is validated on Kerr by `raytracing/checks/`.

### Thin-disk spectra and what a Kerr analysis infers

```
python3 tidal_ads/raytracing/run_grid_thermal.py            # disk images of the shell, 160x96, four inclinations; 19 core-hours
python3 raytracing/run_table_grid.py 6 kerr                 # the Kerr images at 160x96 (320x192, 640x384: run_line320.py, run_kerr640.py)
bash tidal_ads/raytracing/fig15_continuum_fill.sh           # additional spins for Fig. 15, then the continuum fits
bash tidal_ads/raytracing/shell640_all.sh                   # 640x384 images for the iron line; 58 core-hours, then:
cd raytracing && DISK_DIR=../tidal_ads/results/disk LINE_DEPOSIT=tsc python3 fit_disk.py 640 384 27.5
```
`fit_disk.py` fits Kerr continuum spectra and iron-line profiles to the shell's; `fit_disk_kev.py` does the same for
keV spectra with the parameters of a source (`tidal_ads/raytracing/fits_thermal.sh`). The fitted spins are stored in
`tidal_ads/results/disk*/fit_*.{txt,pkl}`; the images themselves are in the data archive.

### X-ray data

The public NICER, NuSTAR and RXTE observations are downloaded and reduced by `xspec/runs/01_get_data.sh` (they are
listed in `xspec/results/observations.md`; the data are not in this repository). `python3
tidal_ads/raytracing/make_templates_thermal.py` builds the XSPEC table of the rotating black shell from the disk images
(data archive); the stored table is `tidal_ads/results/disk/templates_thermal.npz`. The fits of Fig. 17 and App. F are run
by `tidal_ads/xspec/fit_lmc_thermal.sh` and `tidal_ads/xspec/fit_cyg_thermal*.sh` (outputs in
`tidal_ads/results/xspec/`), those of App. G by `xspec/runs/07_fit_uniform.sh` to `11_fit_uniform_corners.sh` (outputs in
`xspec/results/uniform/`). Section 6 of the methods document describes the models and the fit protocol.

### Gravitational waves (`gw/`)

The quadrupole enters through κ(χ) = M₂/M₂^Kerr of the nonlinear solver's rows (`thermal_combined_fine.pkl`, read by
`gw/tiger_siqm.py`). Most scripts also read the public LVK data release of GW241011 and GW241110 (Zenodo,
doi:10.5281/zenodo.17343574, CC BY 4.0, 4.1 GB), which is not in this repository. Download it and unpack it into
`~/gw241011` (the scripts look for `~/gw241011/data/spin_induced_quadrupole/GW241011_{1param,2params}_posterior_samples.h5`):

```
mkdir -p ~/gw241011 && cd ~/gw241011
curl -L -o GW241011_GW241110_data_release.tar.gz \
  'https://zenodo.org/records/17343574/files/GW241011_GW241110_data_release.tar.gz?download=1'
tar xzf GW241011_GW241110_data_release.tar.gz
```
The few posterior columns that the reanalysis and Fig. 2 use are shipped in `gw/data/` (`extract_siqm_columns.py` and
`extract_gw190412.py` rebuild them from the release). Only the check of the likelihood on the real strain
(`run_gw241011_dks.py check`) needs the GWOSC strain files of GW241011, `H-H1_GWOSC_O4b_16KHZ_R1-1412722688-4096.hdf5`
and `V-V1_...` (from https://gwosc.org), in `~/gw241011/strain/`.

```
python3 gw/siqm_reweight.py                     # prediction band, Bayes factors (blackshell environment; 1 min)
source ~/.venvs/gw/bin/activate
PHENOMX_PV=223 STEP_SCALE=0.5 python gw/fisher_forecast.py          # Fisher forecasts, full band -> results/fisher_forecast_pv223.*
PHENOMX_PV=223 STEP_SCALE=0.5 python gw/fisher_inspiral_phase.py    # f < 458 Hz, and the analytic-phase check columns
PHENOMX_PV=223 STEP_SCALE=0.5 OMP_NUM_THREADS=1 python gw/fisher_spin_scan.py --model TIGER --band full 0.30 0.40 0.50 0.60 0.70 0.80 0.90 0.95
python gw/fisher_spin_scan.py --collect _TIGER_full_pv223           # (and the same with --band cut, _TIGER_cut_pv223)
NPOOL=24 bash gw/run_injection.sh               # one simulated signal; options in the script; 8-37 h on 24 cores
python gw/analyse_injections.py                 # summary of the six runs in gw/runs/inj_A50/
```
The stored `_pv223` outputs took about 6 minutes, with the two forecasts and the two spin scans (two processes per band) run at the same time. `PHENOMX_PV=223`
selects the analytic precession angles of IMRPhenomXPHM and `STEP_SCALE=0.5` halves the finite-difference steps; without
them the scripts write the superseded files without the suffix `_pv223`. The six injection runs (`gw/runs/inj_A50/`) took
1226 core-hours for the four TIGER runs and about 1500 for the two `phase23` runs; their posteriors
(`inj_timing_result.json`) are stored, the sampler checkpoints are not. The scripts of the comparison with the published
LVK analysis (`fit_lvk_branch_*.py`, `fisher_analytic_phase.py`, `fisher_siqm_precession.py`, `benchmark_divyajyoti*.py`)
give their commands in their headers; [`gw/README.md`](gw/README.md) lists every file.

### Pulsar timing (`gw/pulsar_forecast/`)

```
cd gw/pulsar_forecast
python3 scan.py --nproc 8              # 768 Fisher forecasts -> results/scan.jsonl; 40 min on 8 processes
python3 plot_forecast.py               # results/pulsar_kappa_data.{csv,md}, the input of Fig. 4
python3 back_of_envelope.py            # the estimate in the main text -> results/back_of_envelope.md
python3 validate_precession.py; python3 validate_literature.py        # checks
```
[`gw/pulsar_forecast/README.md`](gw/pulsar_forecast/README.md) describes the model and the results.

### The shell with a pure-AdS interior (App. G)

The folders `nonperturbative/`, `perturbative/`, `stress/`, `comparison/`, `raytracing/` and `xspec/` hold the code and
stored results for the pure-AdS shell: the solution to χ = 0.9995, the stress tensor and the maximum spin χ = 0.938,
the light rings and the visible limb, the jump of the disk's inner edge, and the fits of the three X-ray binaries.

## Licence

The code is released under the MIT licence ([`LICENSE`](LICENSE)). The stored results, the figures with their data
tables and the methods document are released under the Creative Commons Attribution 4.0 International licence
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/).
`gw/data/siqm_columns.npz` and `gw/data/siqm_gw190412.npz` are columns of the public posterior samples of the LIGO, Virgo
and KAGRA Collaborations (doi:10.5281/zenodo.17343574), also under CC BY 4.0; `gw/noise_curves/` holds published
detector noise curves (sources in [`gw/noise_curves/README.md`](gw/noise_curves/README.md)).

## Citation

If you use this code or these results, please cite the two papers above: U. Danielsson and S. Giri, "A rotating black-hole mimicker at all spins: the black
shell, its thermodynamics and its electromagnetic observables", [arXiv:2612.06195](https://arxiv.org/abs/2612.06195),
and the gravitational paper (*reference to be added*).
