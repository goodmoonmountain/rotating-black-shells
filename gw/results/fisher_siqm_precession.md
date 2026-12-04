# Fisher: spin-induced quadrupole in the phase only vs also in the spin precession (GW241011, O4)

Set-up as gw/fisher_forecast.py (H1+V1, LVK PSDs, LVK max-L sample, XPHM PV320, 16 parameters + distance, broad Gaussian
priors). "phase": TIGER map (2PN+3PN); "prec": patched LALSimulation (gw/lalsiqm), quadparam in the SpinTaylor precession
equations of PV320. LVK real data (1param run): dkappa_s 90% [-0.017, +0.190], i.e. sigma ~0.063. Script gw/fisher_siqm_precession.py.

| parameter | band | quadrupole enters | Fisher sigma | sigma with all other parameters fixed | corr. with chi_1 | corr. with chirp mass | corr. with q | corr. with tilt_1 |
|---|---|---|---|---|---|---|---|---|
| dkappa_s | full 20-1792 Hz | phase | 0.3039 | 0.01361 | +0.67 | +0.40 | +0.22 | -0.42 |
| dkappa_s | full 20-1792 Hz | phase+prec | 0.3102 | 0.0129 | +0.78 | +0.53 | +0.03 | -0.21 |
| dkappa_s | full 20-1792 Hz | prec | 0.3064 | 0.1499 | +0.29 | +0.19 | -0.22 | +0.21 |
| dkappa_s | f < 458 Hz | phase | 0.5026 | 0.01435 | +0.80 | +0.70 | +0.22 | -0.27 |
| dkappa_s | f < 458 Hz | phase+prec | 0.4419 | 0.01369 | +0.82 | +0.70 | -0.18 | -0.40 |
| dkappa_s | f < 458 Hz | prec | 0.3919 | 0.1709 | +0.20 | +0.09 | -0.32 | -0.18 |
| A | full 20-1792 Hz | phase | 7.747 | 0.3463 | +0.67 | +0.40 | +0.22 | -0.42 |
| A | full 20-1792 Hz | phase+prec | 7.891 | 0.3291 | +0.74 | +0.60 | +0.03 | -0.12 |
| A | full 20-1792 Hz | prec | 7.07 | 2.406 | +0.14 | +0.28 | -0.19 | +0.27 |
| A | f < 458 Hz | phase | 12.77 | 0.3651 | +0.80 | +0.69 | +0.22 | -0.27 |
| A | f < 458 Hz | phase+prec | 10.85 | 0.356 | +0.76 | +0.71 | -0.19 | -0.37 |
| A | f < 458 Hz | prec | 9.211 | 5.861 | +0.02 | +0.16 | -0.31 | -0.14 |
