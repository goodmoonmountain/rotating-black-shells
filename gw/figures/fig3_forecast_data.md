# Data of fig3_forecast.pdf (gravitational paper, Fig. 3)

Fisher-matrix width sigma(A) of the black-shell amplitude A (A = 0 Kerr, A = 1 black shell) for a GW241011-like source; separation = 1/sigma(A); events for 3 sigma = (3 sigma(A))^2 for identical independent events. Quadrupole model: TIGER (LVK convention; XPHM inspiral 2PN/3PN coefficients rescaled, acting below ~207 Hz), full band (to 2048 Hz) and cut band (likelihood to 458 Hz). phase23 = our analytic 2PN+3PN phase to 458 Hz, validation only (not plotted). Sources: gw/results/fisher_forecast_pv223.csv, gw/results/fisher_inspiral_phase_pv223.csv, gw/results/fisher_spin_scan_TIGER_{full,cut}_pv223.csv. XPHM precession version 223, steps x0.5. At O4 the sampled posteriors (version 320) were 10.7 (full) and 18.0 (cut), 1.0 and 1.2 times these Fisher widths. chi_1 is a spin; no chi^2 fit statistic appears.

## (a) GW241011-like source, each network

| network | TIGER full: sigma(A) | sep | TIGER cut: sigma(A) | sep | phase23 (validation) | sep | phase23+3.5PN | sep |
|---|---|---|---|---|---|---|---|---|
| O4 | 10.949 | 0.09 | 15.339 | 0.07 | 8.923 | 0.11 | 19.180 | 0.05 |
| A+ | 2.994 | 0.33 | 3.480 | 0.29 | 1.803 | 0.55 | 3.815 | 0.26 |
| A# | 1.620 | 0.62 | 1.857 | 0.54 | 0.976 | 1.02 | 2.063 | 0.48 |
| ET | 0.292 | 3.43 | 0.301 | 3.32 | 0.221 | 4.52 | 0.402 | 2.49 |
| CE | 0.146 | 6.84 | 0.150 | 6.68 | 0.108 | 9.23 | 0.207 | 4.83 |

## (b) one event against the primary spin (TIGER)

| network | chi_1 | full: sigma(A) | full: events for 3 sigma | cut: sigma(A) | cut: events for 3 sigma |
|---|---|---|---|---|---|
| A# | 0.30 | 3.162 | 90 | 3.380 | 103 |
| A# | 0.40 | 1.942 | 34 | 2.059 | 38 |
| A# | 0.50 | 1.488 | 20 | 1.618 | 24 |
| A# | 0.60 | 1.362 | 17 | 1.460 | 19 |
| A# | 0.70 | 1.398 | 18 | 1.531 | 21 |
| A# | 0.80 | 1.706 | 26 | 1.928 | 33 |
| A# | 0.90 | 2.370 | 51 | 3.134 | 88 |
| A# | 0.95 | 4.749 | 203 | 6.552 | 386 |
| A+ | 0.30 | 5.708 | 293 | 6.134 | 339 |
| A+ | 0.40 | 3.505 | 111 | 3.771 | 128 |
| A+ | 0.50 | 2.702 | 66 | 3.012 | 82 |
| A+ | 0.60 | 2.490 | 56 | 2.731 | 67 |
| A+ | 0.70 | 2.580 | 60 | 2.847 | 73 |
| A+ | 0.80 | 3.157 | 90 | 3.614 | 118 |
| A+ | 0.90 | 4.345 | 170 | 5.867 | 310 |
| A+ | 0.95 | 8.812 | 699 | 12.280 | 1357 |
| O4 | 0.30 | 20.801 | 3894 | 24.059 | 5210 |
| O4 | 0.40 | 12.647 | 1440 | 15.761 | 2236 |
| O4 | 0.50 | 9.779 | 861 | 13.813 | 1717 |
| O4 | 0.60 | 9.220 | 765 | 12.540 | 1415 |
| O4 | 0.70 | 9.416 | 798 | 12.290 | 1359 |
| O4 | 0.80 | 11.865 | 1267 | 16.160 | 2350 |
| O4 | 0.90 | 16.126 | 2340 | 26.777 | 6453 |
| O4 | 0.95 | 32.955 | 9774 | 55.853 | 28077 |
