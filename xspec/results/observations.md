# Observations used in the X-ray fits (paper Table tab:obs)

Written by xspec/runs/obs_table.py from the spectrum headers (DATE-OBS, EXPOSURE), uniform/channels.json and the stored fit summaries. Exposure per spectrum (NuSTAR: FPMA/FPMB). dof: of the fit the spectrum enters (joint = NICER+NuSTAR of LMC X-1; epoch = one Cyg X-1 epoch). chi^2 is the goodness-of-fit statistic, chi the black-shell spin.

| source | instrument | obsid | date_start_utc | exposure_ks | band_keV | channels_in_fit | dof |
|---|---|---|---|---|---|---|---|
| LMC X-1 | NICER | 5100070106 | 2022-10-24 | 2.21 | 1.0-10 | 120 | 638 (joint) |
| LMC X-1 | NuSTAR FPMA/B | 90801324002 | 2022-10-24 | 14.99/14.75 | 3-30 | 270+262 | 638 (joint) |
| LMC X-1 | Swift XRT (WT) | 00037079002 | 2007-12-06 | 9.77 | 0.7-10 | - | 726 |
| LMC X-1 | Swift XRT (WT) | 00037079003 | 2007-12-10 | 4.44 | 0.7-10 | - | 703 |
| Cyg X-1 | NICER | 6643010101 | 2023-05-24 | 4.75 | 1.0-10 | 155 | 2107 (epoch) |
| Cyg X-1 | NuSTAR FPMA/B (part 1) | 80902318002 | 2023-05-24 | 5.24/5.56 | 3-79 | 983+984 | 2107 (epoch) |
| Cyg X-1 | NICER | 6643010102 | 2023-05-24 | 2.84 | 1.0-10 | 152 | 2194 (epoch) |
| Cyg X-1 | NuSTAR FPMA/B (part 2) | 80902318002 | 2023-05-24 | 5.55/6.37 | 3-79 | 1023+1034 | 2194 (epoch) |
| Cyg X-1 | NICER | 6643010103 | 2023-06-20 | 1.95 | 1.0-10 | 155 | 2546 (epoch) |
| Cyg X-1 | NuSTAR FPMA/B | 80902318006 | 2023-06-20 | 8.56/8.89 | 3-79 | 1211+1195 | 2546 (epoch) |
| GRS 1915+105 | RXTE PCA | 10408-01-20-00 | 1996-07-03 | 3.31 | 3-25 | 51 | 36 |
| GRS 1915+105 | RXTE PCA | 10408-01-20-01 | 1996-07-03 | 2.90 | 3-25 | 51 | 36 |
| GRS 1915+105 | RXTE PCA | 30703-01-13-00 | 1998-03-29 | 4.70 | 3-25 | 52 | 37 |
| GRS 1915+105 | NuSTAR FPMA/B | 10102003002 | 2015-11-14 | 3.14/3.15 | 3-79 | - | 1106 |
| GRS 1915+105 | NuSTAR FPMA/B | 30202033002 | 2016-06-14 | 5.25/5.51 | 3-79 | - | 1197 |
| GRS 1915+105 | NuSTAR FPMA/B | 30202033004 | 2016-07-19 | 10.69/10.87 | 3-79 | - | 1073 |
| GRS 1915+105 | NuSTAR FPMA/B | 30302018002 | 2017-06-24 | 14.28/14.51 | 3-79 | - | 1250 |
| GRS 1915+105 | NuSTAR FPMA/B | 30302020004 | 2017-10-12 | 4.78/4.95 | 3-79 | - | 1213 |
