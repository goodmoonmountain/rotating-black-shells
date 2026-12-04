# O4 injection-recovery of the black-shell amplitude A (gw/runs/inj_A50)

Zero-noise injection of LVK's maximum-likelihood GW241011 signal into H1+V1 with LVK's PSDs; IMRPhenomXPHM (PV320) with the
textbook spin-induced-quadrupole term through the TIGER map; recovery with $A\sim U(-50,50)$, LVK's other priors (no
calibration). $\delta\kappa_i = A[\kappa(\chi_i)-1]$; at the injected $a_1=0.78$, $\delta\kappa_1 = 0.0393A$.
$B = p(A=1|d)/p(A=0|d)$ is the Savage-Dickey ratio (flat prior). Fisher: O4 rows of gw/results/fisher_forecast_pv223.csv (full band) and fisher_inspiral_phase_pv223.csv (sigma_A_TIGER, f < 458 Hz). Script: gw/analyse_injections.py.

| injection | band | samples | A median | A 90% | sigma(A) | Fisher sigma(A) | sigma(dk_1) | B (shell/Kerr) | B bootstrap 16-84% | B at KDE width 0.5/1/2/4 | corr(A, a_1) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| black-shell injection (A = 1) | full band, 20-1792 Hz | 3056 | +4.23 | [-10.39, +24.24] | 10.66 | 10.95 | 0.419 | 1.031 | 1.020-1.044 | 0.967/0.996/1.030/1.031 | +0.50 |
| Kerr injection (A = 0) | full band, 20-1792 Hz | 3287 | +3.32 | [-11.44, +23.42] | 10.71 | 10.95 | 0.421 | 1.010 | 0.999-1.022 | 0.951/0.989/1.009/1.015 | +0.51 |
| black-shell injection (A = 1) | inspiral only, f < 458 Hz | 3194 | +1.93 | [-28.10, +33.46] | 18.02 | 15.34 | 0.708 | 1.011 | 1.005-1.016 | 1.141/1.069/1.030/1.010 | +0.41 |
| Kerr injection (A = 0) | inspiral only, f < 458 Hz | 3115 | +0.23 | [-30.42, +30.77] | 18.03 | 15.34 | 0.709 | 0.996 | 0.991-1.003 | 1.084/1.000/0.992/0.996 | +0.44 |

| injection | band | ln Z | max ln L | H (nats) | iterations | likelihood calls | wall time (h, 24 workers) |
|---|---|---|---|---|---|---|---|
| black-shell injection (A = 1) | full band, 20-1792 Hz | -46.53 +- 0.32 | 589.09 | 35.7 | 22264 | 3.79e+07 | 16.8 |
| Kerr injection (A = 0) | full band, 20-1792 Hz | -47.13 +- 0.31 | 589.37 | 36.2 | 22743 | 3.94e+07 | 17.1 |
| black-shell injection (A = 1) | inspiral only, f < 458 Hz | -43.60 +- 0.29 | 565.25 | 32.8 | 21061 | 3.34e+07 | 8.2 |
| Kerr injection (A = 0) | inspiral only, f < 458 Hz | -43.80 +- 0.30 | 565.14 | 33.0 | 20991 | 3.27e+07 | 8.9 |

Real GW241011 data, through LVK's public posteriors (their implementation of the quadrupole term, common run): A median 2.82, 90% [-0.08, 8.20] (Gaussian-equivalent sigma 2.52), B = 2.50 (gw/results/siqm_reweight.json).
