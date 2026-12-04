# Sampled benchmark: Divyajyoti et al. 2024 (arXiv:2311.05506), q = 5, our TIGER quadrupole map

Precessing IMRPhenomXPHM injection (m1 = 25, m2 = 5, a1 = 0.6164, a2 = 0.5913, tilts 0.2315 / 0.9374, theta_jn 0.4606, SNR 40, H1 L1 V1
design, zero noise, 20-2048 Hz, dkappa_s = 0), recovered with aligned-spin IMRPhenomXHM + TIGER map, their priors; dynesty nlive 500.
3007 samples; ln Z ratio 743.97 +- 0.35; max ln L ratio 792.67 (SNR^2/2 = 800).
Script gw/corner_benchmark_divyajyoti.py; figure gw/figures/bench_div_corner.pdf.

dkappa_s: 90% symmetric interval [-0.646, +0.655], half-width 0.650; 90% bound on |dkappa_s| 0.650; std 0.404.
Paper (their implementation): 90% bound 0.18. Our Fisher (aligned injection): 90% half-width 0.75 (x1.4: 1.05).
Ratio ours / paper: 3.6.

| parameter | injected | 5% | median | 95% | corr. with dkappa_s |
|---|---|---|---|---|---|
| dQuadMonS | 0 | -0.6458 | -0.0265 | 0.6547 | +1.00 |
| chirp_mass | 9.177 | 9.154 | 9.177 | 9.203 | +0.45 |
| mass_ratio | 0.2 | 0.1567 | 0.1961 | 0.2688 | +0.40 |
| chi_eff | 0.5583 | 0.4779 | 0.5471 | 0.617 | +0.55 |
| chi_1 | 0.6 | 0.5668 | 0.6375 | 0.6946 | +0.55 |
| chi_2 | 0.35 | -0.2964 | 0.08163 | 0.5279 | +0.25 |
| theta_jn | 0.4606 | 0.3076 | 0.461 | 0.6538 | +0.22 |
