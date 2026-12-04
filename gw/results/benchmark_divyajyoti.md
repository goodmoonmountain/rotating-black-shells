# Benchmark: Divyajyoti et al. 2024 (arXiv:2311.05506) injections, Fisher with our TIGER quadrupole map

Total mass 30 Msun, chi_1z = 0.6, chi_2z = 0.35, theta_jn = 0.4606, network SNR 40 (H1, L1 aLIGO design; V1 AdV design),
20-2048 Hz, aligned-spin recovery, dkappa_s with dkappa_a = 0. Paper (XHM recovery, sampled): 90% bound 1.3 at q = 1.5,
0.18 at q = 5 (whether half-width or full width is not stated). Fisher was ~1.4x too narrow against our sampled runs.
Script gw/benchmark_divyajyoti.py.

| q | recovery model | Fisher sigma(dk_s) | step/2 | 90% half-width (1.645 sigma) | 90% full width | x1.4 half / full | corr(dk_s, chi_1) | fixed-others sigma | d_L (Mpc) | paper |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.5 | IMRPhenomXHM | 1.0979 | 1.0975 | 1.806 | 3.612 | 2.529 / 5.057 | +0.04 | 0.0133 | 551 | 1.3 |
| 1.5 | IMRPhenomXAS | 1.1140 | 1.1136 | 1.833 | 3.665 | 2.566 / 5.131 | +0.10 | 0.0133 | 543 |  |
| 3.0 | IMRPhenomXHM | 0.6565 | 0.6598 | 1.080 | 2.160 | 1.512 / 3.024 | +0.13 | 0.0072 | 479 | - |
| 3.0 | IMRPhenomXAS | 0.6891 | 0.6874 | 1.134 | 2.267 | 1.587 / 3.174 | +0.13 | 0.0073 | 469 |  |
| 5.0 | IMRPhenomXHM | 0.4572 | 0.4540 | 0.752 | 1.504 | 1.053 / 2.106 | +0.13 | 0.0045 | 405 | 0.18 |
| 5.0 | IMRPhenomXAS | 0.4795 | 0.4790 | 0.789 | 1.578 | 1.104 / 2.209 | +0.15 | 0.0045 | 395 |  |

## Variant: analytic 2PN+3PN quadrupole phase at all frequencies (IMRPhenomXAS)

| q | Fisher sigma(dk_s) | 90% half-width | 90% full width | corr(dk_s, chi_1) | paper (XHM) |
|---|---|---|---|---|---|
| 1.5 | 0.4914 | 0.808 | 1.617 | +0.46 | 1.3 |
| 3.0 | 0.4093 | 0.673 | 1.346 | +0.88 | - |
| 5.0 | 0.2453 | 0.404 | 0.807 | +0.89 | 0.18 |
