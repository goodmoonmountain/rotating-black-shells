# Comparison with published pulsar-timing forecasts for Sgr A*

Written by `validate_literature.py`. Our errors are Fisher-matrix errors of `fisher_run.py` at the published configurations; literature values are read off the published figures (about 20% reading accuracy on a log axis). `clean` = full timing model; `periodic` = secular precession free; `agnostic` = in addition Einstein and Shapiro amplitudes free. chi is the spin.

## Liu et al. 2012 (chi = 1, 100 us, TOAs uniform in true anomaly), quadrupole at 95% C.L. (2 sigma)

| Pb [yr] | e | Liu+12 delta q | ours clean | ours periodic | ours agnostic |
|---|---|---|---|---|---|
| 0.1 | 0.5 | 5.5e-03 | 1.2e-04 | 2.0e-04 | 2.5e-04 |
| 0.3 | 0.5 | 1.2e-02 | 1.8e-03 | 3.8e-03 | 3.9e-03 |
| 0.5 | 0.5 | 1.6e-02 | 6.1e-03 | 1.7e-02 | 1.9e-02 |
| 0.1 | 0.8 | 1.2e-03 | 3.3e-06 | 2.1e-05 | 2.3e-05 |
| 0.3 | 0.8 | 1.2e-02 | 5.8e-05 | 7.7e-05 | 9.1e-05 |
| 0.5 | 0.8 | 1.5e-02 | 1.7e-04 | 3.9e-04 | 4.8e-04 |

Spin, Pb = 0.3 yr, e = 0.5, weekly TOAs: Liu+12 delta chi = 1.0e-3 (95%); ours 1.5e-03 (clean), 9.8e-03 (periodic), 1.1e-02 (agnostic).

## Hu, Wang & Shao 2026 (chi = 0.6, e = 0.8, 1 ms, weekly TOAs), fractional 1-sigma errors

| Pb [yr] | line of sight | Hu+26 sigma_q/|q| | ours clean | ours agnostic | Hu+26 sigma_chi/chi | ours clean | ours agnostic |
|---|---|---|---|---|---|---|---|
| 0.1 | +K | 1e-04 | 6.5e-05 | 4.2e-04 | 3e-05 | 1.5e-05 | 3.2e-04 |
| 0.1 | -K | 1e-04 | 5.0e-05 | 4.0e-04 | 3e-05 | 3.0e-05 | 2.9e-04 |
| 0.3 | +K | 2e-03 | 1.7e-03 | 1.5e-02 | 6e-04 | 4.2e-04 | 8.9e-03 |
| 0.3 | -K | 2e-03 | 1.4e-03 | 1.5e-02 | 6e-04 | 8.4e-04 | 9.6e-03 |
| 0.5 | +K | 1e-02 | 5.1e-03 | 6.3e-02 | 3e-03 | 2.0e-03 | 3.8e-02 |
| 0.5 | -K | 1e-02 | 4.9e-03 | 7.9e-02 | 3e-03 | 2.7e-03 | 4.9e-02 |
