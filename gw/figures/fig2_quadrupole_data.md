# Data of fig2_quadrupole.pdf (gravitational paper, Fig. 2)

Black shell: thermal_combined.pkl (107 solutions, chi up to 0.9942). GW241011: LVK Zenodo 10.5281/zenodo.17343574, IMRPhenomXPHM with the spin-induced quadrupole, 20-1792 Hz; kappa = 1 + delta kappa. (a), (b): samples with 90% and 95% regions of a 2D Gaussian KDE (1.6 x Scott bandwidth) of (chi_1, kappa_s) and (chi_1, kappa_1). (c), (d): histograms, LVK 5% and 95% dotted; black-shell band over the central 90% of chi_1, line at the median chi_1; tail = two-sided posterior mass beyond the value. chi is the spin; no chi^2 fit statistic appears.

| posterior | samples | delta kappa 5/50/95% | chi_1 5/50/95% | black shell over chi_1 90% | at median chi_1 | tail black shell | tail Kerr |
|---|---|---|---|---|---|---|---|
| delta kappa_s (symmetric, dkappa_a = 0) | 7342 | -0.017 / +0.095 / +0.190 | 0.705 / 0.784 / 0.853 | [+0.025, +0.056] | +0.039 | 0.355 | 0.142 |
| delta kappa_1 (independent) | 4116 | -0.724 / +0.095 / +0.919 | 0.717 / 0.787 / 0.853 | [+0.025, +0.054] | +0.039 | 0.710 | 0.588 |

Exact per-sample comparison (keeps the correlation of delta kappa with chi_1): residual r = delta kappa - delta kappa_shell(chi_1), with the shell evaluated at each sample's own chi_1; the shell is consistent where r = 0 lies in the bulk of the r posterior. Panels (c), (d) instead show the shell's value over the marginal chi_1 interval on the marginal delta kappa.

| posterior | corr(chi_1, delta kappa) | r 5/50/95% | tail of r at 0 (black shell, exact) | tail at median chi_1 (panels c, d) | tail Kerr |
|---|---|---|---|---|---|
| delta kappa_s (symmetric, dkappa_a = 0) | 0.63 | -0.068 / +0.056 / +0.160 | 0.398 | 0.355 | 0.142 |
| delta kappa_1 (independent) | 0.05 | -0.761 / +0.057 / +0.879 | 0.726 | 0.710 | 0.588 |

| chi | kappa black shell |
|---|---|
| 0.00 | 1.16591 |
| 0.05 | 1.16521 |
| 0.10 | 1.16286 |
| 0.15 | 1.15894 |
| 0.20 | 1.15368 |
| 0.25 | 1.14709 |
| 0.30 | 1.13944 |
| 0.35 | 1.13081 |
| 0.40 | 1.12142 |
| 0.45 | 1.11141 |
| 0.50 | 1.10094 |
| 0.55 | 1.09017 |
| 0.60 | 1.07921 |
| 0.65 | 1.06819 |
| 0.70 | 1.05721 |
| 0.75 | 1.04637 |
| 0.80 | 1.03577 |
| 0.85 | 1.02551 |
| 0.90 | 1.01576 |
| 0.95 | 1.00681 |

Black shell inside the kappa_s 90% region (2D Gaussian KDE, as drawn) for chi in [0.692, 0.823]
