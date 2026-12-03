# Data of electromagnetic/shape.pdf (black shell with tides and Kerr; no pure-AdS shell)

Produced by `tidal_ads/figures/fig_shape_bl_thermal.py --paper`. Black-shell rows: `tidal_ads/nonpert/results/prodlayout_thermal_56_32.pkl`.

## Shape summary

rBL_eq, rBL_pole: Boyer-Lindquist-mapped radius r_BL/M of the shell on the equator and at the pole (Kerr's focal length; Kerr r_+/M = 1.866, 1.714, 1.436 at chi = 0.5, 0.7, 0.9). Req = equatorial circumference/(2 pi M) from the embedding; Rpol = polar (meridional) circumference/(2 pi M) from the shell metric; Ceq_row, Cpol_row the same stored in the rows. Req < Rpol: intrinsically prolate; Req > Rpol: oblate. emb_height = half height of the embedding / M. ergo_frac = fraction of the shell's area with g_tt > 0; ergo_edge_y = cos(theta) of the edge of the ergo band (sin of latitude), blank if none.

| family | chi | rBL_eq | rBL_pole | Req | Rpol | Ceq_row | Cpol_row | emb_height | ergo_frac | ergo_edge_y | shape |
|---|---|---|---|---|---|---|---|---|---|---|---|
| black shell | 0.50 | 2.0809 | 2.0935 | 2.2357 | 2.1097 | 2.2357 | 2.1058 | 2.1645 | 0.0000 |  | oblate |
| black shell | 0.70 | 1.8918 | 1.9261 | 2.2176 | 1.9586 | 2.2176 | 1.9551 | 1.8512 | 0.5865 | 0.5698 | oblate |
| black shell | 0.90 | 1.5483 | 1.6182 | 2.1921 | 1.6953 | 2.1921 | 1.6925 | 1.2336 | 0.8634 | 0.8248 | oblate |

## Top row: plotted meridians

Shells and their exterior ergosurfaces mapped from Weyl (rho, z) to Kerr Boyer-Lindquist with sigma_K = M sqrt(1-chi^2); Kerr horizon and ergosphere in BL. theta from the spin axis, northern half (the figure mirrors it). Drawn at x = sqrt(r^2+a^2) sin(theta), z = r cos(theta), a = chi M. The same table is in shape_data.csv.

| chi | curve | r_BL/M | theta (deg) |
|---|---|---|---|
| 0.5 | black shell shell | 2.080909 | 90.0000 |
| 0.5 | black shell shell | 2.080911 | 89.5448 |
| 0.5 | black shell shell | 2.080918 | 89.0896 |
| 0.5 | black shell shell | 2.080928 | 88.6344 |
| 0.5 | black shell shell | 2.080943 | 88.1791 |
| 0.5 | black shell shell | 2.080962 | 87.7239 |
| 0.5 | black shell shell | 2.080985 | 87.2687 |
| 0.5 | black shell shell | 2.081012 | 86.8135 |
| 0.5 | black shell shell | 2.081044 | 86.3583 |
| 0.5 | black shell shell | 2.081079 | 85.9031 |
| 0.5 | black shell shell | 2.081119 | 85.4478 |
| 0.5 | black shell shell | 2.081163 | 84.9926 |
| 0.5 | black shell shell | 2.081211 | 84.5374 |
| 0.5 | black shell shell | 2.081263 | 84.0822 |
| 0.5 | black shell shell | 2.081319 | 83.6270 |
| 0.5 | black shell shell | 2.081379 | 83.1718 |
| 0.5 | black shell shell | 2.081443 | 82.7166 |
| 0.5 | black shell shell | 2.081511 | 82.2614 |
| 0.5 | black shell shell | 2.081583 | 81.8062 |
| 0.5 | black shell shell | 2.081659 | 81.3510 |
| 0.5 | black shell shell | 2.081738 | 80.8958 |
| 0.5 | black shell shell | 2.081822 | 80.4406 |
| 0.5 | black shell shell | 2.081909 | 79.9854 |
| 0.5 | black shell shell | 2.082000 | 79.5302 |
| 0.5 | black shell shell | 2.082095 | 79.0750 |
| 0.5 | black shell shell | 2.082194 | 78.6198 |
| 0.5 | black shell shell | 2.082296 | 78.1646 |
| 0.5 | black shell shell | 2.082401 | 77.7095 |
| 0.5 | black shell shell | 2.082511 | 77.2543 |
| 0.5 | black shell shell | 2.082623 | 76.7991 |
| 0.5 | black shell shell | 2.082739 | 76.3439 |
| 0.5 | black shell shell | 2.082859 | 75.8888 |
| 0.5 | black shell shell | 2.082982 | 75.4336 |
| 0.5 | black shell shell | 2.083108 | 74.9784 |
| 0.5 | black shell shell | 2.083237 | 74.5233 |
| 0.5 | black shell shell | 2.083369 | 74.0681 |
| 0.5 | black shell shell | 2.083505 | 73.6130 |
| 0.5 | black shell shell | 2.083643 | 73.1578 |
| 0.5 | black shell shell | 2.083784 | 72.7027 |
| 0.5 | black shell shell | 2.083928 | 72.2475 |
| 0.5 | black shell shell | 2.084075 | 71.7924 |
| 0.5 | black shell shell | 2.084225 | 71.3373 |
| 0.5 | black shell shell | 2.084378 | 70.8822 |
| 0.5 | black shell shell | 2.084532 | 70.4271 |
| 0.5 | black shell shell | 2.084690 | 69.9719 |
| 0.5 | black shell shell | 2.084850 | 69.5168 |
| 0.5 | black shell shell | 2.085012 | 69.0617 |
| 0.5 | black shell shell | 2.085176 | 68.6066 |
| 0.5 | black shell shell | 2.085343 | 68.1516 |
| 0.5 | black shell shell | 2.085512 | 67.6965 |
| 0.5 | black shell shell | 2.085683 | 67.2414 |
| 0.5 | black shell shell | 2.085855 | 66.7863 |
| 0.5 | black shell shell | 2.086030 | 66.3313 |
| 0.5 | black shell shell | 2.086206 | 65.8762 |
| 0.5 | black shell shell | 2.086384 | 65.4212 |
| 0.5 | black shell shell | 2.086563 | 64.9662 |
| 0.5 | black shell shell | 2.086744 | 64.5112 |
| 0.5 | black shell shell | 2.086927 | 64.0561 |
| 0.5 | black shell shell | 2.087110 | 63.6011 |
| 0.5 | black shell shell | 2.087295 | 63.1461 |
| 0.5 | black shell shell | 2.087481 | 62.6912 |
| 0.5 | black shell shell | 2.087668 | 62.2362 |
| 0.5 | black shell shell | 2.087855 | 61.7812 |
| 0.5 | black shell shell | 2.088044 | 61.3263 |
| 0.5 | black shell shell | 2.088233 | 60.8714 |
| 0.5 | black shell shell | 2.088423 | 60.4164 |
| 0.5 | black shell shell | 2.088613 | 59.9615 |
| 0.5 | black shell shell | 2.088804 | 59.5066 |
| 0.5 | black shell shell | 2.088995 | 59.0517 |
| 0.5 | black shell shell | 2.089186 | 58.5969 |
| 0.5 | black shell shell | 2.089377 | 58.1420 |
| 0.5 | black shell shell | 2.089568 | 57.6872 |
| 0.5 | black shell shell | 2.089759 | 57.2323 |
| 0.5 | black shell shell | 2.089949 | 56.7775 |
| 0.5 | black shell shell | 2.090140 | 56.3227 |
| 0.5 | black shell shell | 2.090329 | 55.8680 |
| 0.5 | black shell shell | 2.090519 | 55.4132 |
| 0.5 | black shell shell | 2.090707 | 54.9585 |
| 0.5 | black shell shell | 2.090895 | 54.5038 |
| 0.5 | black shell shell | 2.091081 | 54.0491 |
| 0.5 | black shell shell | 2.091267 | 53.5944 |
| 0.5 | black shell shell | 2.091452 | 53.1397 |
| 0.5 | black shell shell | 2.091635 | 52.6851 |
| 0.5 | black shell shell | 2.091817 | 52.2305 |
| 0.5 | black shell shell | 2.091997 | 51.7759 |
| 0.5 | black shell shell | 2.092176 | 51.3213 |
| 0.5 | black shell shell | 2.092353 | 50.8668 |
| 0.5 | black shell shell | 2.092529 | 50.4123 |
| 0.5 | black shell shell | 2.092702 | 49.9578 |
| 0.5 | black shell shell | 2.092873 | 49.5033 |
| 0.5 | black shell shell | 2.093043 | 49.0489 |
| 0.5 | black shell shell | 2.093210 | 48.5945 |
| 0.5 | black shell shell | 2.093374 | 48.1401 |
| 0.5 | black shell shell | 2.093537 | 47.6858 |
| 0.5 | black shell shell | 2.093696 | 47.2314 |
| 0.5 | black shell shell | 2.093853 | 46.7772 |
| 0.5 | black shell shell | 2.094008 | 46.3229 |
| 0.5 | black shell shell | 2.094159 | 45.8687 |
| 0.5 | black shell shell | 2.094308 | 45.4145 |
| 0.5 | black shell shell | 2.094453 | 44.9604 |
| 0.5 | black shell shell | 2.094596 | 44.5063 |
| 0.5 | black shell shell | 2.094735 | 44.0522 |
| 0.5 | black shell shell | 2.094870 | 43.5982 |
| 0.5 | black shell shell | 2.095003 | 43.1443 |
| 0.5 | black shell shell | 2.095132 | 42.6903 |
| 0.5 | black shell shell | 2.095257 | 42.2364 |
| 0.5 | black shell shell | 2.095379 | 41.7826 |
| 0.5 | black shell shell | 2.095497 | 41.3288 |
| 0.5 | black shell shell | 2.095611 | 40.8750 |
| 0.5 | black shell shell | 2.095721 | 40.4214 |
| 0.5 | black shell shell | 2.095827 | 39.9677 |
| 0.5 | black shell shell | 2.095930 | 39.5141 |
| 0.5 | black shell shell | 2.096028 | 39.0606 |
| 0.5 | black shell shell | 2.096122 | 38.6071 |
| 0.5 | black shell shell | 2.096212 | 38.1537 |
| 0.5 | black shell shell | 2.096298 | 37.7003 |
| 0.5 | black shell shell | 2.096379 | 37.2470 |
| 0.5 | black shell shell | 2.096456 | 36.7938 |
| 0.5 | black shell shell | 2.096528 | 36.3406 |
| 0.5 | black shell shell | 2.096597 | 35.8875 |
| 0.5 | black shell shell | 2.096660 | 35.4344 |
| 0.5 | black shell shell | 2.096720 | 34.9815 |
| 0.5 | black shell shell | 2.096774 | 34.5286 |
| 0.5 | black shell shell | 2.096825 | 34.0757 |
| 0.5 | black shell shell | 2.096870 | 33.6230 |
| 0.5 | black shell shell | 2.096911 | 33.1703 |
| 0.5 | black shell shell | 2.096948 | 32.7177 |
| 0.5 | black shell shell | 2.096980 | 32.2652 |
| 0.5 | black shell shell | 2.097007 | 31.8128 |
| 0.5 | black shell shell | 2.097030 | 31.3605 |
| 0.5 | black shell shell | 2.097049 | 30.9082 |
| 0.5 | black shell shell | 2.097063 | 30.4560 |
| 0.5 | black shell shell | 2.097072 | 30.0040 |
| 0.5 | black shell shell | 2.097077 | 29.5520 |
| 0.5 | black shell shell | 2.097078 | 29.1001 |
| 0.5 | black shell shell | 2.097074 | 28.6484 |
| 0.5 | black shell shell | 2.097066 | 28.1967 |
| 0.5 | black shell shell | 2.097054 | 27.7451 |
| 0.5 | black shell shell | 2.097038 | 27.2937 |
| 0.5 | black shell shell | 2.097017 | 26.8423 |
| 0.5 | black shell shell | 2.096993 | 26.3911 |
| 0.5 | black shell shell | 2.096964 | 25.9399 |
| 0.5 | black shell shell | 2.096932 | 25.4889 |
| 0.5 | black shell shell | 2.096896 | 25.0380 |
| 0.5 | black shell shell | 2.096856 | 24.5872 |
| 0.5 | black shell shell | 2.096813 | 24.1366 |
| 0.5 | black shell shell | 2.096766 | 23.6861 |
| 0.5 | black shell shell | 2.096716 | 23.2356 |
| 0.5 | black shell shell | 2.096663 | 22.7854 |
| 0.5 | black shell shell | 2.096607 | 22.3352 |
| 0.5 | black shell shell | 2.096547 | 21.8852 |
| 0.5 | black shell shell | 2.096485 | 21.4353 |
| 0.5 | black shell shell | 2.096420 | 20.9856 |
| 0.5 | black shell shell | 2.096353 | 20.5360 |
| 0.5 | black shell shell | 2.096283 | 20.0866 |
| 0.5 | black shell shell | 2.096211 | 19.6372 |
| 0.5 | black shell shell | 2.096138 | 19.1881 |
| 0.5 | black shell shell | 2.096062 | 18.7390 |
| 0.5 | black shell shell | 2.095984 | 18.2902 |
| 0.5 | black shell shell | 2.095905 | 17.8414 |
| 0.5 | black shell shell | 2.095825 | 17.3928 |
| 0.5 | black shell shell | 2.095743 | 16.9444 |
| 0.5 | black shell shell | 2.095661 | 16.4961 |
| 0.5 | black shell shell | 2.095577 | 16.0480 |
| 0.5 | black shell shell | 2.095493 | 15.6000 |
| 0.5 | black shell shell | 2.095409 | 15.1522 |
| 0.5 | black shell shell | 2.095324 | 14.7045 |
| 0.5 | black shell shell | 2.095240 | 14.2569 |
| 0.5 | black shell shell | 2.095155 | 13.8096 |
| 0.5 | black shell shell | 2.095071 | 13.3623 |
| 0.5 | black shell shell | 2.094987 | 12.9152 |
| 0.5 | black shell shell | 2.094904 | 12.4683 |
| 0.5 | black shell shell | 2.094822 | 12.0215 |
| 0.5 | black shell shell | 2.094741 | 11.5749 |
| 0.5 | black shell shell | 2.094661 | 11.1283 |
| 0.5 | black shell shell | 2.094583 | 10.6820 |
| 0.5 | black shell shell | 2.094506 | 10.2357 |
| 0.5 | black shell shell | 2.094432 | 9.7896 |
| 0.5 | black shell shell | 2.094359 | 9.3437 |
| 0.5 | black shell shell | 2.094288 | 8.8978 |
| 0.5 | black shell shell | 2.094220 | 8.4521 |
| 0.5 | black shell shell | 2.094154 | 8.0065 |
| 0.5 | black shell shell | 2.094090 | 7.5610 |
| 0.5 | black shell shell | 2.094030 | 7.1157 |
| 0.5 | black shell shell | 2.093972 | 6.6704 |
| 0.5 | black shell shell | 2.093918 | 6.2252 |
| 0.5 | black shell shell | 2.093867 | 5.7802 |
| 0.5 | black shell shell | 2.093819 | 5.3352 |
| 0.5 | black shell shell | 2.093774 | 4.8903 |
| 0.5 | black shell shell | 2.093733 | 4.4454 |
| 0.5 | black shell shell | 2.093695 | 4.0007 |
| 0.5 | black shell shell | 2.093662 | 3.5560 |
| 0.5 | black shell shell | 2.093632 | 3.1114 |
| 0.5 | black shell shell | 2.093605 | 2.6668 |
| 0.5 | black shell shell | 2.093583 | 2.2223 |
| 0.5 | black shell shell | 2.093565 | 1.7778 |
| 0.5 | black shell shell | 2.093551 | 1.3333 |
| 0.5 | black shell shell | 2.093540 | 0.8889 |
| 0.5 | black shell shell | 2.093534 | 0.4444 |
| 0.5 | black shell shell | 2.093532 | 0.0000 |
| 0.5 | Kerr horizon | 1.866025 | 0.0000 |
| 0.5 | Kerr ergosphere | 1.866025 | 0.0000 |
| 0.5 | Kerr horizon | 1.866025 | 2.0000 |
| 0.5 | Kerr ergosphere | 1.866201 | 2.0000 |
| 0.5 | Kerr horizon | 1.866025 | 4.0000 |
| 0.5 | Kerr ergosphere | 1.866727 | 4.0000 |
| 0.5 | Kerr horizon | 1.866025 | 6.0000 |
| 0.5 | Kerr ergosphere | 1.867601 | 6.0000 |
| 0.5 | Kerr horizon | 1.866025 | 8.0000 |
| 0.5 | Kerr ergosphere | 1.868817 | 8.0000 |
| 0.5 | Kerr horizon | 1.866025 | 10.0000 |
| 0.5 | Kerr ergosphere | 1.870367 | 10.0000 |
| 0.5 | Kerr horizon | 1.866025 | 12.0000 |
| 0.5 | Kerr ergosphere | 1.872242 | 12.0000 |
| 0.5 | Kerr horizon | 1.866025 | 14.0000 |
| 0.5 | Kerr ergosphere | 1.874432 | 14.0000 |
| 0.5 | Kerr horizon | 1.866025 | 16.0000 |
| 0.5 | Kerr ergosphere | 1.876923 | 16.0000 |
| 0.5 | Kerr horizon | 1.866025 | 18.0000 |
| 0.5 | Kerr ergosphere | 1.879700 | 18.0000 |
| 0.5 | Kerr horizon | 1.866025 | 20.0000 |
| 0.5 | Kerr ergosphere | 1.882748 | 20.0000 |
| 0.5 | Kerr horizon | 1.866025 | 22.0000 |
| 0.5 | Kerr ergosphere | 1.886049 | 22.0000 |
| 0.5 | Kerr horizon | 1.866025 | 24.0000 |
| 0.5 | Kerr ergosphere | 1.889583 | 24.0000 |
| 0.5 | Kerr horizon | 1.866025 | 26.0000 |
| 0.5 | Kerr ergosphere | 1.893332 | 26.0000 |
| 0.5 | Kerr horizon | 1.866025 | 28.0000 |
| 0.5 | Kerr ergosphere | 1.897274 | 28.0000 |
| 0.5 | Kerr horizon | 1.866025 | 30.0000 |
| 0.5 | Kerr ergosphere | 1.901388 | 30.0000 |
| 0.5 | Kerr horizon | 1.866025 | 32.0000 |
| 0.5 | Kerr ergosphere | 1.905651 | 32.0000 |
| 0.5 | Kerr horizon | 1.866025 | 34.0000 |
| 0.5 | Kerr ergosphere | 1.910041 | 34.0000 |
| 0.5 | Kerr horizon | 1.866025 | 36.0000 |
| 0.5 | Kerr ergosphere | 1.914534 | 36.0000 |
| 0.5 | Kerr horizon | 1.866025 | 38.0000 |
| 0.5 | Kerr ergosphere | 1.919108 | 38.0000 |
| 0.5 | Kerr horizon | 1.866025 | 40.0000 |
| 0.5 | Kerr ergosphere | 1.923739 | 40.0000 |
| 0.5 | Kerr horizon | 1.866025 | 42.0000 |
| 0.5 | Kerr ergosphere | 1.928404 | 42.0000 |
| 0.5 | Kerr horizon | 1.866025 | 44.0000 |
| 0.5 | Kerr ergosphere | 1.933080 | 44.0000 |
| 0.5 | Kerr horizon | 1.866025 | 46.0000 |
| 0.5 | Kerr ergosphere | 1.937743 | 46.0000 |
| 0.5 | Kerr horizon | 1.866025 | 48.0000 |
| 0.5 | Kerr ergosphere | 1.942373 | 48.0000 |
| 0.5 | Kerr horizon | 1.866025 | 50.0000 |
| 0.5 | Kerr ergosphere | 1.946946 | 50.0000 |
| 0.5 | Kerr horizon | 1.866025 | 52.0000 |
| 0.5 | Kerr ergosphere | 1.951441 | 52.0000 |
| 0.5 | Kerr horizon | 1.866025 | 54.0000 |
| 0.5 | Kerr ergosphere | 1.955838 | 54.0000 |
| 0.5 | Kerr horizon | 1.866025 | 56.0000 |
| 0.5 | Kerr ergosphere | 1.960118 | 56.0000 |
| 0.5 | Kerr horizon | 1.866025 | 58.0000 |
| 0.5 | Kerr ergosphere | 1.964260 | 58.0000 |
| 0.5 | Kerr horizon | 1.866025 | 60.0000 |
| 0.5 | Kerr ergosphere | 1.968246 | 60.0000 |
| 0.5 | Kerr horizon | 1.866025 | 62.0000 |
| 0.5 | Kerr ergosphere | 1.972059 | 62.0000 |
| 0.5 | Kerr horizon | 1.866025 | 64.0000 |
| 0.5 | Kerr ergosphere | 1.975683 | 64.0000 |
| 0.5 | Kerr horizon | 1.866025 | 66.0000 |
| 0.5 | Kerr ergosphere | 1.979102 | 66.0000 |
| 0.5 | Kerr horizon | 1.866025 | 68.0000 |
| 0.5 | Kerr ergosphere | 1.982302 | 68.0000 |
| 0.5 | Kerr horizon | 1.866025 | 70.0000 |
| 0.5 | Kerr ergosphere | 1.985269 | 70.0000 |
| 0.5 | Kerr horizon | 1.866025 | 72.0000 |
| 0.5 | Kerr ergosphere | 1.987991 | 72.0000 |
| 0.5 | Kerr horizon | 1.866025 | 74.0000 |
| 0.5 | Kerr ergosphere | 1.990457 | 74.0000 |
| 0.5 | Kerr horizon | 1.866025 | 76.0000 |
| 0.5 | Kerr ergosphere | 1.992657 | 76.0000 |
| 0.5 | Kerr horizon | 1.866025 | 78.0000 |
| 0.5 | Kerr ergosphere | 1.994582 | 78.0000 |
| 0.5 | Kerr horizon | 1.866025 | 80.0000 |
| 0.5 | Kerr ergosphere | 1.996224 | 80.0000 |
| 0.5 | Kerr horizon | 1.866025 | 82.0000 |
| 0.5 | Kerr ergosphere | 1.997576 | 82.0000 |
| 0.5 | Kerr horizon | 1.866025 | 84.0000 |
| 0.5 | Kerr ergosphere | 1.998633 | 84.0000 |
| 0.5 | Kerr horizon | 1.866025 | 86.0000 |
| 0.5 | Kerr ergosphere | 1.999392 | 86.0000 |
| 0.5 | Kerr horizon | 1.866025 | 88.0000 |
| 0.5 | Kerr ergosphere | 1.999848 | 88.0000 |
| 0.5 | Kerr horizon | 1.866025 | 90.0000 |
| 0.5 | Kerr ergosphere | 2.000000 | 90.0000 |
| 0.7 | black shell shell | 1.891825 | 90.0000 |
| 0.7 | black shell shell | 1.891830 | 89.5368 |
| 0.7 | black shell shell | 1.891842 | 89.0736 |
| 0.7 | black shell shell | 1.891864 | 88.6104 |
| 0.7 | black shell shell | 1.891894 | 88.1472 |
| 0.7 | black shell shell | 1.891932 | 87.6840 |
| 0.7 | black shell shell | 1.891979 | 87.2208 |
| 0.7 | black shell shell | 1.892034 | 86.7577 |
| 0.7 | black shell shell | 1.892098 | 86.2945 |
| 0.7 | black shell shell | 1.892170 | 85.8313 |
| 0.7 | black shell shell | 1.892251 | 85.3681 |
| 0.7 | black shell shell | 1.892340 | 84.9050 |
| 0.7 | black shell shell | 1.892437 | 84.4418 |
| 0.7 | black shell shell | 1.892543 | 83.9787 |
| 0.7 | black shell shell | 1.892657 | 83.5155 |
| 0.7 | black shell shell | 1.892779 | 83.0524 |
| 0.7 | black shell shell | 1.892909 | 82.5893 |
| 0.7 | black shell shell | 1.893047 | 82.1262 |
| 0.7 | black shell shell | 1.893193 | 81.6631 |
| 0.7 | black shell shell | 1.893347 | 81.2000 |
| 0.7 | black shell shell | 1.893509 | 80.7369 |
| 0.7 | black shell shell | 1.893679 | 80.2739 |
| 0.7 | black shell shell | 1.893857 | 79.8108 |
| 0.7 | black shell shell | 1.894042 | 79.3478 |
| 0.7 | black shell shell | 1.894235 | 78.8848 |
| 0.7 | black shell shell | 1.894435 | 78.4218 |
| 0.7 | black shell shell | 1.894642 | 77.9588 |
| 0.7 | black shell shell | 1.894857 | 77.4959 |
| 0.7 | black shell shell | 1.895079 | 77.0329 |
| 0.7 | black shell shell | 1.895308 | 76.5700 |
| 0.7 | black shell shell | 1.895544 | 76.1071 |
| 0.7 | black shell shell | 1.895787 | 75.6442 |
| 0.7 | black shell shell | 1.896037 | 75.1814 |
| 0.7 | black shell shell | 1.896293 | 74.7186 |
| 0.7 | black shell shell | 1.896556 | 74.2557 |
| 0.7 | black shell shell | 1.896826 | 73.7930 |
| 0.7 | black shell shell | 1.897101 | 73.3302 |
| 0.7 | black shell shell | 1.897383 | 72.8675 |
| 0.7 | black shell shell | 1.897670 | 72.4048 |
| 0.7 | black shell shell | 1.897964 | 71.9421 |
| 0.7 | black shell shell | 1.898263 | 71.4795 |
| 0.7 | black shell shell | 1.898568 | 71.0169 |
| 0.7 | black shell shell | 1.898879 | 70.5543 |
| 0.7 | black shell shell | 1.899194 | 70.0917 |
| 0.7 | black shell shell | 1.899515 | 69.6292 |
| 0.7 | black shell shell | 1.899841 | 69.1667 |
| 0.7 | black shell shell | 1.900171 | 68.7043 |
| 0.7 | black shell shell | 1.900507 | 68.2419 |
| 0.7 | black shell shell | 1.900847 | 67.7795 |
| 0.7 | black shell shell | 1.901191 | 67.3172 |
| 0.7 | black shell shell | 1.901539 | 66.8549 |
| 0.7 | black shell shell | 1.901891 | 66.3927 |
| 0.7 | black shell shell | 1.902248 | 65.9305 |
| 0.7 | black shell shell | 1.902607 | 65.4683 |
| 0.7 | black shell shell | 1.902971 | 65.0062 |
| 0.7 | black shell shell | 1.903337 | 64.5442 |
| 0.7 | black shell shell | 1.903707 | 64.0822 |
| 0.7 | black shell shell | 1.904080 | 63.6202 |
| 0.7 | black shell shell | 1.904455 | 63.1583 |
| 0.7 | black shell shell | 1.904833 | 62.6964 |
| 0.7 | black shell shell | 1.905213 | 62.2346 |
| 0.7 | black shell shell | 1.905596 | 61.7729 |
| 0.7 | black shell shell | 1.905980 | 61.3112 |
| 0.7 | black shell shell | 1.906366 | 60.8495 |
| 0.7 | black shell shell | 1.906754 | 60.3880 |
| 0.7 | black shell shell | 1.907143 | 59.9264 |
| 0.7 | black shell shell | 1.907534 | 59.4650 |
| 0.7 | black shell shell | 1.907925 | 59.0036 |
| 0.7 | black shell shell | 1.908317 | 58.5423 |
| 0.7 | black shell shell | 1.908710 | 58.0810 |
| 0.7 | black shell shell | 1.909103 | 57.6198 |
| 0.7 | black shell shell | 1.909496 | 57.1587 |
| 0.7 | black shell shell | 1.909889 | 56.6977 |
| 0.7 | black shell shell | 1.910282 | 56.2367 |
| 0.7 | black shell shell | 1.910675 | 55.7759 |
| 0.7 | black shell shell | 1.911067 | 55.3151 |
| 0.7 | black shell shell | 1.911458 | 54.8543 |
| 0.7 | black shell shell | 1.911848 | 54.3937 |
| 0.7 | black shell shell | 1.912237 | 53.9331 |
| 0.7 | black shell shell | 1.912624 | 53.4727 |
| 0.7 | black shell shell | 1.913010 | 53.0123 |
| 0.7 | black shell shell | 1.913394 | 52.5520 |
| 0.7 | black shell shell | 1.913775 | 52.0918 |
| 0.7 | black shell shell | 1.914155 | 51.6317 |
| 0.7 | black shell shell | 1.914532 | 51.1718 |
| 0.7 | black shell shell | 1.914906 | 50.7119 |
| 0.7 | black shell shell | 1.915278 | 50.2521 |
| 0.7 | black shell shell | 1.915646 | 49.7924 |
| 0.7 | black shell shell | 1.916012 | 49.3328 |
| 0.7 | black shell shell | 1.916374 | 48.8734 |
| 0.7 | black shell shell | 1.916732 | 48.4140 |
| 0.7 | black shell shell | 1.917087 | 47.9548 |
| 0.7 | black shell shell | 1.917437 | 47.4957 |
| 0.7 | black shell shell | 1.917784 | 47.0368 |
| 0.7 | black shell shell | 1.918126 | 46.5779 |
| 0.7 | black shell shell | 1.918464 | 46.1192 |
| 0.7 | black shell shell | 1.918797 | 45.6606 |
| 0.7 | black shell shell | 1.919126 | 45.2022 |
| 0.7 | black shell shell | 1.919449 | 44.7439 |
| 0.7 | black shell shell | 1.919768 | 44.2857 |
| 0.7 | black shell shell | 1.920081 | 43.8277 |
| 0.7 | black shell shell | 1.920389 | 43.3698 |
| 0.7 | black shell shell | 1.920691 | 42.9121 |
| 0.7 | black shell shell | 1.920988 | 42.4546 |
| 0.7 | black shell shell | 1.921279 | 41.9972 |
| 0.7 | black shell shell | 1.921564 | 41.5400 |
| 0.7 | black shell shell | 1.921843 | 41.0829 |
| 0.7 | black shell shell | 1.922117 | 40.6261 |
| 0.7 | black shell shell | 1.922383 | 40.1694 |
| 0.7 | black shell shell | 1.922644 | 39.7129 |
| 0.7 | black shell shell | 1.922898 | 39.2566 |
| 0.7 | black shell shell | 1.923146 | 38.8004 |
| 0.7 | black shell shell | 1.923387 | 38.3445 |
| 0.7 | black shell shell | 1.923621 | 37.8888 |
| 0.7 | black shell shell | 1.923849 | 37.4333 |
| 0.7 | black shell shell | 1.924070 | 36.9780 |
| 0.7 | black shell shell | 1.924284 | 36.5229 |
| 0.7 | black shell shell | 1.924491 | 36.0681 |
| 0.7 | black shell shell | 1.924691 | 35.6134 |
| 0.7 | black shell shell | 1.924885 | 35.1590 |
| 0.7 | black shell shell | 1.925071 | 34.7049 |
| 0.7 | black shell shell | 1.925250 | 34.2510 |
| 0.7 | black shell shell | 1.925423 | 33.7973 |
| 0.7 | black shell shell | 1.925588 | 33.3439 |
| 0.7 | black shell shell | 1.925747 | 32.8908 |
| 0.7 | black shell shell | 1.925898 | 32.4380 |
| 0.7 | black shell shell | 1.926042 | 31.9854 |
| 0.7 | black shell shell | 1.926180 | 31.5331 |
| 0.7 | black shell shell | 1.926311 | 31.0811 |
| 0.7 | black shell shell | 1.926434 | 30.6294 |
| 0.7 | black shell shell | 1.926551 | 30.1780 |
| 0.7 | black shell shell | 1.926661 | 29.7269 |
| 0.7 | black shell shell | 1.926765 | 29.2761 |
| 0.7 | black shell shell | 1.926862 | 28.8256 |
| 0.7 | black shell shell | 1.926952 | 28.3755 |
| 0.7 | black shell shell | 1.927036 | 27.9257 |
| 0.7 | black shell shell | 1.927114 | 27.4762 |
| 0.7 | black shell shell | 1.927185 | 27.0271 |
| 0.7 | black shell shell | 1.927250 | 26.5784 |
| 0.7 | black shell shell | 1.927309 | 26.1300 |
| 0.7 | black shell shell | 1.927362 | 25.6820 |
| 0.7 | black shell shell | 1.927409 | 25.2344 |
| 0.7 | black shell shell | 1.927451 | 24.7871 |
| 0.7 | black shell shell | 1.927487 | 24.3403 |
| 0.7 | black shell shell | 1.927518 | 23.8938 |
| 0.7 | black shell shell | 1.927544 | 23.4478 |
| 0.7 | black shell shell | 1.927564 | 23.0021 |
| 0.7 | black shell shell | 1.927580 | 22.5569 |
| 0.7 | black shell shell | 1.927590 | 22.1121 |
| 0.7 | black shell shell | 1.927597 | 21.6678 |
| 0.7 | black shell shell | 1.927598 | 21.2239 |
| 0.7 | black shell shell | 1.927596 | 20.7804 |
| 0.7 | black shell shell | 1.927590 | 20.3374 |
| 0.7 | black shell shell | 1.927579 | 19.8948 |
| 0.7 | black shell shell | 1.927565 | 19.4527 |
| 0.7 | black shell shell | 1.927548 | 19.0110 |
| 0.7 | black shell shell | 1.927527 | 18.5698 |
| 0.7 | black shell shell | 1.927504 | 18.1291 |
| 0.7 | black shell shell | 1.927477 | 17.6888 |
| 0.7 | black shell shell | 1.927448 | 17.2491 |
| 0.7 | black shell shell | 1.927416 | 16.8098 |
| 0.7 | black shell shell | 1.927382 | 16.3710 |
| 0.7 | black shell shell | 1.927345 | 15.9326 |
| 0.7 | black shell shell | 1.927307 | 15.4948 |
| 0.7 | black shell shell | 1.927267 | 15.0574 |
| 0.7 | black shell shell | 1.927226 | 14.6205 |
| 0.7 | black shell shell | 1.927183 | 14.1841 |
| 0.7 | black shell shell | 1.927140 | 13.7482 |
| 0.7 | black shell shell | 1.927095 | 13.3127 |
| 0.7 | black shell shell | 1.927050 | 12.8778 |
| 0.7 | black shell shell | 1.927004 | 12.4433 |
| 0.7 | black shell shell | 1.926958 | 12.0092 |
| 0.7 | black shell shell | 1.926911 | 11.5757 |
| 0.7 | black shell shell | 1.926865 | 11.1425 |
| 0.7 | black shell shell | 1.926819 | 10.7098 |
| 0.7 | black shell shell | 1.926773 | 10.2776 |
| 0.7 | black shell shell | 1.926727 | 9.8458 |
| 0.7 | black shell shell | 1.926683 | 9.4144 |
| 0.7 | black shell shell | 1.926639 | 8.9834 |
| 0.7 | black shell shell | 1.926596 | 8.5528 |
| 0.7 | black shell shell | 1.926555 | 8.1226 |
| 0.7 | black shell shell | 1.926514 | 7.6928 |
| 0.7 | black shell shell | 1.926475 | 7.2633 |
| 0.7 | black shell shell | 1.926438 | 6.8342 |
| 0.7 | black shell shell | 1.926402 | 6.4054 |
| 0.7 | black shell shell | 1.926368 | 5.9769 |
| 0.7 | black shell shell | 1.926336 | 5.5487 |
| 0.7 | black shell shell | 1.926305 | 5.1208 |
| 0.7 | black shell shell | 1.926277 | 4.6931 |
| 0.7 | black shell shell | 1.926251 | 4.2657 |
| 0.7 | black shell shell | 1.926228 | 3.8385 |
| 0.7 | black shell shell | 1.926206 | 3.4115 |
| 0.7 | black shell shell | 1.926187 | 2.9846 |
| 0.7 | black shell shell | 1.926171 | 2.5580 |
| 0.7 | black shell shell | 1.926156 | 2.1314 |
| 0.7 | black shell shell | 1.926145 | 1.7050 |
| 0.7 | black shell shell | 1.926136 | 1.2787 |
| 0.7 | black shell shell | 1.926129 | 0.8524 |
| 0.7 | black shell shell | 1.926125 | 0.4262 |
| 0.7 | black shell shell | 1.926124 | 0.0000 |
| 0.7 | black shell shell ergosurface | 2.013698 | 90.0000 |
| 0.7 | black shell shell ergosurface | 2.013667 | 89.4002 |
| 0.7 | black shell shell ergosurface | 2.013573 | 88.8004 |
| 0.7 | black shell shell ergosurface | 2.013417 | 88.2005 |
| 0.7 | black shell shell ergosurface | 2.013199 | 87.6007 |
| 0.7 | black shell shell ergosurface | 2.012918 | 87.0008 |
| 0.7 | black shell shell ergosurface | 2.012576 | 86.4010 |
| 0.7 | black shell shell ergosurface | 2.012172 | 85.8011 |
| 0.7 | black shell shell ergosurface | 2.011706 | 85.2012 |
| 0.7 | black shell shell ergosurface | 2.011178 | 84.6013 |
| 0.7 | black shell shell ergosurface | 2.010588 | 84.0013 |
| 0.7 | black shell shell ergosurface | 2.009935 | 83.4013 |
| 0.7 | black shell shell ergosurface | 2.009223 | 82.8013 |
| 0.7 | black shell shell ergosurface | 2.008449 | 82.2012 |
| 0.7 | black shell shell ergosurface | 2.007613 | 81.6011 |
| 0.7 | black shell shell ergosurface | 2.006716 | 81.0010 |
| 0.7 | black shell shell ergosurface | 2.005759 | 80.4008 |
| 0.7 | black shell shell ergosurface | 2.004741 | 79.8006 |
| 0.7 | black shell shell ergosurface | 2.003662 | 79.2003 |
| 0.7 | black shell shell ergosurface | 2.002524 | 78.6000 |
| 0.7 | black shell shell ergosurface | 2.001324 | 77.9996 |
| 0.7 | black shell shell ergosurface | 2.000067 | 77.3991 |
| 0.7 | black shell shell ergosurface | 1.998748 | 76.7986 |
| 0.7 | black shell shell ergosurface | 1.997372 | 76.1980 |
| 0.7 | black shell shell ergosurface | 1.995935 | 75.5973 |
| 0.7 | black shell shell ergosurface | 1.994441 | 74.9965 |
| 0.7 | black shell shell ergosurface | 1.992888 | 74.3957 |
| 0.7 | black shell shell ergosurface | 1.991278 | 73.7947 |
| 0.7 | black shell shell ergosurface | 1.989608 | 73.1937 |
| 0.7 | black shell shell ergosurface | 1.987884 | 72.5926 |
| 0.7 | black shell shell ergosurface | 1.986101 | 71.9914 |
| 0.7 | black shell shell ergosurface | 1.984262 | 71.3900 |
| 0.7 | black shell shell ergosurface | 1.982368 | 70.7886 |
| 0.7 | black shell shell ergosurface | 1.980417 | 70.1870 |
| 0.7 | black shell shell ergosurface | 1.978411 | 69.5853 |
| 0.7 | black shell shell ergosurface | 1.976351 | 68.9835 |
| 0.7 | black shell shell ergosurface | 1.974236 | 68.3816 |
| 0.7 | black shell shell ergosurface | 1.972066 | 67.7795 |
| 0.7 | black shell shell ergosurface | 1.969844 | 67.1773 |
| 0.7 | black shell shell ergosurface | 1.967569 | 66.5749 |
| 0.7 | black shell shell ergosurface | 1.965241 | 65.9724 |
| 0.7 | black shell shell ergosurface | 1.962861 | 65.3697 |
| 0.7 | black shell shell ergosurface | 1.960429 | 64.7668 |
| 0.7 | black shell shell ergosurface | 1.957946 | 64.1637 |
| 0.7 | black shell shell ergosurface | 1.955414 | 63.5605 |
| 0.7 | black shell shell ergosurface | 1.952832 | 62.9570 |
| 0.7 | black shell shell ergosurface | 1.950200 | 62.3533 |
| 0.7 | black shell shell ergosurface | 1.947520 | 61.7495 |
| 0.7 | black shell shell ergosurface | 1.944791 | 61.1454 |
| 0.7 | black shell shell ergosurface | 1.942015 | 60.5410 |
| 0.7 | black shell shell ergosurface | 1.939192 | 59.9364 |
| 0.7 | black shell shell ergosurface | 1.936322 | 59.3316 |
| 0.7 | black shell shell ergosurface | 1.933407 | 58.7265 |
| 0.7 | black shell shell ergosurface | 1.930446 | 58.1211 |
| 0.7 | black shell shell ergosurface | 1.927442 | 57.5154 |
| 0.7 | black shell shell ergosurface | 1.924393 | 56.9094 |
| 0.7 | black shell shell ergosurface | 1.921301 | 56.3030 |
| 0.7 | black shell shell ergosurface | 1.918167 | 55.6964 |
| 0.7 | black shell shell ergosurface | 1.914991 | 55.0893 |
| 0.7 | black shell shell ergosurface | 1.911773 | 54.4819 |
| 0.7 | Kerr horizon | 1.714143 | 0.0000 |
| 0.7 | Kerr ergosphere | 1.714143 | 0.0000 |
| 0.7 | Kerr horizon | 1.714143 | 2.0000 |
| 0.7 | Kerr ergosphere | 1.714561 | 2.0000 |
| 0.7 | Kerr horizon | 1.714143 | 4.0000 |
| 0.7 | Kerr ergosphere | 1.715810 | 4.0000 |
| 0.7 | Kerr horizon | 1.714143 | 6.0000 |
| 0.7 | Kerr ergosphere | 1.717881 | 6.0000 |
| 0.7 | Kerr horizon | 1.714143 | 8.0000 |
| 0.7 | Kerr ergosphere | 1.720757 | 8.0000 |
| 0.7 | Kerr horizon | 1.714143 | 10.0000 |
| 0.7 | Kerr ergosphere | 1.724414 | 10.0000 |
| 0.7 | Kerr horizon | 1.714143 | 12.0000 |
| 0.7 | Kerr ergosphere | 1.728822 | 12.0000 |
| 0.7 | Kerr horizon | 1.714143 | 14.0000 |
| 0.7 | Kerr ergosphere | 1.733947 | 14.0000 |
| 0.7 | Kerr horizon | 1.714143 | 16.0000 |
| 0.7 | Kerr ergosphere | 1.739749 | 16.0000 |
| 0.7 | Kerr horizon | 1.714143 | 18.0000 |
| 0.7 | Kerr ergosphere | 1.746184 | 18.0000 |
| 0.7 | Kerr horizon | 1.714143 | 20.0000 |
| 0.7 | Kerr ergosphere | 1.753206 | 20.0000 |
| 0.7 | Kerr horizon | 1.714143 | 22.0000 |
| 0.7 | Kerr ergosphere | 1.760764 | 22.0000 |
| 0.7 | Kerr horizon | 1.714143 | 24.0000 |
| 0.7 | Kerr ergosphere | 1.768806 | 24.0000 |
| 0.7 | Kerr horizon | 1.714143 | 26.0000 |
| 0.7 | Kerr ergosphere | 1.777279 | 26.0000 |
| 0.7 | Kerr horizon | 1.714143 | 28.0000 |
| 0.7 | Kerr ergosphere | 1.786128 | 28.0000 |
| 0.7 | Kerr horizon | 1.714143 | 30.0000 |
| 0.7 | Kerr ergosphere | 1.795299 | 30.0000 |
| 0.7 | Kerr horizon | 1.714143 | 32.0000 |
| 0.7 | Kerr ergosphere | 1.804735 | 32.0000 |
| 0.7 | Kerr horizon | 1.714143 | 34.0000 |
| 0.7 | Kerr ergosphere | 1.814384 | 34.0000 |
| 0.7 | Kerr horizon | 1.714143 | 36.0000 |
| 0.7 | Kerr ergosphere | 1.824191 | 36.0000 |
| 0.7 | Kerr horizon | 1.714143 | 38.0000 |
| 0.7 | Kerr ergosphere | 1.834104 | 38.0000 |
| 0.7 | Kerr horizon | 1.714143 | 40.0000 |
| 0.7 | Kerr ergosphere | 1.844071 | 40.0000 |
| 0.7 | Kerr horizon | 1.714143 | 42.0000 |
| 0.7 | Kerr ergosphere | 1.854044 | 42.0000 |
| 0.7 | Kerr horizon | 1.714143 | 44.0000 |
| 0.7 | Kerr ergosphere | 1.863973 | 44.0000 |
| 0.7 | Kerr horizon | 1.714143 | 46.0000 |
| 0.7 | Kerr ergosphere | 1.873814 | 46.0000 |
| 0.7 | Kerr horizon | 1.714143 | 48.0000 |
| 0.7 | Kerr ergosphere | 1.883521 | 48.0000 |
| 0.7 | Kerr horizon | 1.714143 | 50.0000 |
| 0.7 | Kerr ergosphere | 1.893053 | 50.0000 |
| 0.7 | Kerr horizon | 1.714143 | 52.0000 |
| 0.7 | Kerr ergosphere | 1.902370 | 52.0000 |
| 0.7 | Kerr horizon | 1.714143 | 54.0000 |
| 0.7 | Kerr ergosphere | 1.911432 | 54.0000 |
| 0.7 | Kerr horizon | 1.714143 | 56.0000 |
| 0.7 | Kerr ergosphere | 1.920206 | 56.0000 |
| 0.7 | Kerr horizon | 1.714143 | 58.0000 |
| 0.7 | Kerr ergosphere | 1.928655 | 58.0000 |
| 0.7 | Kerr horizon | 1.714143 | 60.0000 |
| 0.7 | Kerr ergosphere | 1.936750 | 60.0000 |
| 0.7 | Kerr horizon | 1.714143 | 62.0000 |
| 0.7 | Kerr ergosphere | 1.944459 | 62.0000 |
| 0.7 | Kerr horizon | 1.714143 | 64.0000 |
| 0.7 | Kerr ergosphere | 1.951755 | 64.0000 |
| 0.7 | Kerr horizon | 1.714143 | 66.0000 |
| 0.7 | Kerr ergosphere | 1.958612 | 66.0000 |
| 0.7 | Kerr horizon | 1.714143 | 68.0000 |
| 0.7 | Kerr ergosphere | 1.965007 | 68.0000 |
| 0.7 | Kerr horizon | 1.714143 | 70.0000 |
| 0.7 | Kerr ergosphere | 1.970918 | 70.0000 |
| 0.7 | Kerr horizon | 1.714143 | 72.0000 |
| 0.7 | Kerr ergosphere | 1.976324 | 72.0000 |
| 0.7 | Kerr horizon | 1.714143 | 74.0000 |
| 0.7 | Kerr ergosphere | 1.981209 | 74.0000 |
| 0.7 | Kerr horizon | 1.714143 | 76.0000 |
| 0.7 | Kerr ergosphere | 1.985557 | 76.0000 |
| 0.7 | Kerr horizon | 1.714143 | 78.0000 |
| 0.7 | Kerr ergosphere | 1.989353 | 78.0000 |
| 0.7 | Kerr horizon | 1.714143 | 80.0000 |
| 0.7 | Kerr ergosphere | 1.992585 | 80.0000 |
| 0.7 | Kerr horizon | 1.714143 | 82.0000 |
| 0.7 | Kerr ergosphere | 1.995243 | 82.0000 |
| 0.7 | Kerr horizon | 1.714143 | 84.0000 |
| 0.7 | Kerr ergosphere | 1.997319 | 84.0000 |
| 0.7 | Kerr horizon | 1.714143 | 86.0000 |
| 0.7 | Kerr ergosphere | 1.998807 | 86.0000 |
| 0.7 | Kerr horizon | 1.714143 | 88.0000 |
| 0.7 | Kerr ergosphere | 1.999702 | 88.0000 |
| 0.7 | Kerr horizon | 1.714143 | 90.0000 |
| 0.7 | Kerr ergosphere | 2.000000 | 90.0000 |
| 0.9 | black shell shell | 1.548317 | 90.0000 |
| 0.9 | black shell shell | 1.548324 | 89.5084 |
| 0.9 | black shell shell | 1.548345 | 89.0168 |
| 0.9 | black shell shell | 1.548381 | 88.5252 |
| 0.9 | black shell shell | 1.548431 | 88.0337 |
| 0.9 | black shell shell | 1.548495 | 87.5421 |
| 0.9 | black shell shell | 1.548573 | 87.0506 |
| 0.9 | black shell shell | 1.548665 | 86.5592 |
| 0.9 | black shell shell | 1.548772 | 86.0677 |
| 0.9 | black shell shell | 1.548892 | 85.5763 |
| 0.9 | black shell shell | 1.549027 | 85.0850 |
| 0.9 | black shell shell | 1.549175 | 84.5937 |
| 0.9 | black shell shell | 1.549338 | 84.1025 |
| 0.9 | black shell shell | 1.549514 | 83.6113 |
| 0.9 | black shell shell | 1.549704 | 83.1202 |
| 0.9 | black shell shell | 1.549907 | 82.6292 |
| 0.9 | black shell shell | 1.550125 | 82.1383 |
| 0.9 | black shell shell | 1.550355 | 81.6474 |
| 0.9 | black shell shell | 1.550599 | 81.1567 |
| 0.9 | black shell shell | 1.550856 | 80.6660 |
| 0.9 | black shell shell | 1.551127 | 80.1755 |
| 0.9 | black shell shell | 1.551410 | 79.6851 |
| 0.9 | black shell shell | 1.551707 | 79.1948 |
| 0.9 | black shell shell | 1.552016 | 78.7046 |
| 0.9 | black shell shell | 1.552338 | 78.2145 |
| 0.9 | black shell shell | 1.552672 | 77.7246 |
| 0.9 | black shell shell | 1.553019 | 77.2348 |
| 0.9 | black shell shell | 1.553377 | 76.7451 |
| 0.9 | black shell shell | 1.553748 | 76.2556 |
| 0.9 | black shell shell | 1.554131 | 75.7663 |
| 0.9 | black shell shell | 1.554525 | 75.2771 |
| 0.9 | black shell shell | 1.554931 | 74.7881 |
| 0.9 | black shell shell | 1.555348 | 74.2992 |
| 0.9 | black shell shell | 1.555776 | 73.8106 |
| 0.9 | black shell shell | 1.556215 | 73.3221 |
| 0.9 | black shell shell | 1.556664 | 72.8338 |
| 0.9 | black shell shell | 1.557124 | 72.3457 |
| 0.9 | black shell shell | 1.557595 | 71.8578 |
| 0.9 | black shell shell | 1.558075 | 71.3701 |
| 0.9 | black shell shell | 1.558565 | 70.8826 |
| 0.9 | black shell shell | 1.559065 | 70.3953 |
| 0.9 | black shell shell | 1.559574 | 69.9083 |
| 0.9 | black shell shell | 1.560092 | 69.4214 |
| 0.9 | black shell shell | 1.560618 | 68.9348 |
| 0.9 | black shell shell | 1.561154 | 68.4485 |
| 0.9 | black shell shell | 1.561697 | 67.9624 |
| 0.9 | black shell shell | 1.562249 | 67.4765 |
| 0.9 | black shell shell | 1.562808 | 66.9909 |
| 0.9 | black shell shell | 1.563375 | 66.5055 |
| 0.9 | black shell shell | 1.563948 | 66.0204 |
| 0.9 | black shell shell | 1.564529 | 65.5356 |
| 0.9 | black shell shell | 1.565116 | 65.0510 |
| 0.9 | black shell shell | 1.565710 | 64.5667 |
| 0.9 | black shell shell | 1.566309 | 64.0827 |
| 0.9 | black shell shell | 1.566915 | 63.5990 |
| 0.9 | black shell shell | 1.567525 | 63.1156 |
| 0.9 | black shell shell | 1.568141 | 62.6325 |
| 0.9 | black shell shell | 1.568761 | 62.1497 |
| 0.9 | black shell shell | 1.569386 | 61.6672 |
| 0.9 | black shell shell | 1.570015 | 61.1850 |
| 0.9 | black shell shell | 1.570648 | 60.7031 |
| 0.9 | black shell shell | 1.571285 | 60.2216 |
| 0.9 | black shell shell | 1.571925 | 59.7404 |
| 0.9 | black shell shell | 1.572567 | 59.2595 |
| 0.9 | black shell shell | 1.573212 | 58.7790 |
| 0.9 | black shell shell | 1.573860 | 58.2988 |
| 0.9 | black shell shell | 1.574509 | 57.8189 |
| 0.9 | black shell shell | 1.575160 | 57.3394 |
| 0.9 | black shell shell | 1.575813 | 56.8603 |
| 0.9 | black shell shell | 1.576467 | 56.3815 |
| 0.9 | black shell shell | 1.577121 | 55.9031 |
| 0.9 | black shell shell | 1.577776 | 55.4251 |
| 0.9 | black shell shell | 1.578430 | 54.9474 |
| 0.9 | black shell shell | 1.579085 | 54.4702 |
| 0.9 | black shell shell | 1.579740 | 53.9933 |
| 0.9 | black shell shell | 1.580393 | 53.5168 |
| 0.9 | black shell shell | 1.581046 | 53.0407 |
| 0.9 | black shell shell | 1.581697 | 52.5651 |
| 0.9 | black shell shell | 1.582346 | 52.0898 |
| 0.9 | black shell shell | 1.582994 | 51.6150 |
| 0.9 | black shell shell | 1.583640 | 51.1406 |
| 0.9 | black shell shell | 1.584283 | 50.6666 |
| 0.9 | black shell shell | 1.584924 | 50.1930 |
| 0.9 | black shell shell | 1.585561 | 49.7199 |
| 0.9 | black shell shell | 1.586196 | 49.2473 |
| 0.9 | black shell shell | 1.586827 | 48.7750 |
| 0.9 | black shell shell | 1.587454 | 48.3033 |
| 0.9 | black shell shell | 1.588078 | 47.8320 |
| 0.9 | black shell shell | 1.588697 | 47.3612 |
| 0.9 | black shell shell | 1.589312 | 46.8909 |
| 0.9 | black shell shell | 1.589923 | 46.4210 |
| 0.9 | black shell shell | 1.590529 | 45.9517 |
| 0.9 | black shell shell | 1.591129 | 45.4828 |
| 0.9 | black shell shell | 1.591725 | 45.0145 |
| 0.9 | black shell shell | 1.592315 | 44.5467 |
| 0.9 | black shell shell | 1.592900 | 44.0794 |
| 0.9 | black shell shell | 1.593479 | 43.6126 |
| 0.9 | black shell shell | 1.594053 | 43.1463 |
| 0.9 | black shell shell | 1.594620 | 42.6807 |
| 0.9 | black shell shell | 1.595181 | 42.2155 |
| 0.9 | black shell shell | 1.595736 | 41.7510 |
| 0.9 | black shell shell | 1.596284 | 41.2870 |
| 0.9 | black shell shell | 1.596826 | 40.8235 |
| 0.9 | black shell shell | 1.597361 | 40.3607 |
| 0.9 | black shell shell | 1.597889 | 39.8985 |
| 0.9 | black shell shell | 1.598410 | 39.4369 |
| 0.9 | black shell shell | 1.598924 | 38.9759 |
| 0.9 | black shell shell | 1.599431 | 38.5155 |
| 0.9 | black shell shell | 1.599931 | 38.0558 |
| 0.9 | black shell shell | 1.600423 | 37.5967 |
| 0.9 | black shell shell | 1.600908 | 37.1383 |
| 0.9 | black shell shell | 1.601386 | 36.6805 |
| 0.9 | black shell shell | 1.601856 | 36.2235 |
| 0.9 | black shell shell | 1.602319 | 35.7671 |
| 0.9 | black shell shell | 1.602774 | 35.3114 |
| 0.9 | black shell shell | 1.603221 | 34.8565 |
| 0.9 | black shell shell | 1.603660 | 34.4022 |
| 0.9 | black shell shell | 1.604092 | 33.9488 |
| 0.9 | black shell shell | 1.604516 | 33.4960 |
| 0.9 | black shell shell | 1.604933 | 33.0440 |
| 0.9 | black shell shell | 1.605341 | 32.5928 |
| 0.9 | black shell shell | 1.605742 | 32.1424 |
| 0.9 | black shell shell | 1.606135 | 31.6928 |
| 0.9 | black shell shell | 1.606520 | 31.2440 |
| 0.9 | black shell shell | 1.606898 | 30.7960 |
| 0.9 | black shell shell | 1.607267 | 30.3489 |
| 0.9 | black shell shell | 1.607629 | 29.9026 |
| 0.9 | black shell shell | 1.607984 | 29.4571 |
| 0.9 | black shell shell | 1.608330 | 29.0126 |
| 0.9 | black shell shell | 1.608669 | 28.5689 |
| 0.9 | black shell shell | 1.609001 | 28.1262 |
| 0.9 | black shell shell | 1.609325 | 27.6843 |
| 0.9 | black shell shell | 1.609641 | 27.2434 |
| 0.9 | black shell shell | 1.609950 | 26.8034 |
| 0.9 | black shell shell | 1.610252 | 26.3644 |
| 0.9 | black shell shell | 1.610547 | 25.9263 |
| 0.9 | black shell shell | 1.610834 | 25.4892 |
| 0.9 | black shell shell | 1.611114 | 25.0531 |
| 0.9 | black shell shell | 1.611387 | 24.6180 |
| 0.9 | black shell shell | 1.611653 | 24.1840 |
| 0.9 | black shell shell | 1.611912 | 23.7509 |
| 0.9 | black shell shell | 1.612164 | 23.3189 |
| 0.9 | black shell shell | 1.612409 | 22.8879 |
| 0.9 | black shell shell | 1.612648 | 22.4580 |
| 0.9 | black shell shell | 1.612880 | 22.0291 |
| 0.9 | black shell shell | 1.613106 | 21.6013 |
| 0.9 | black shell shell | 1.613325 | 21.1747 |
| 0.9 | black shell shell | 1.613538 | 20.7491 |
| 0.9 | black shell shell | 1.613745 | 20.3246 |
| 0.9 | black shell shell | 1.613945 | 19.9012 |
| 0.9 | black shell shell | 1.614140 | 19.4789 |
| 0.9 | black shell shell | 1.614328 | 19.0577 |
| 0.9 | black shell shell | 1.614511 | 18.6377 |
| 0.9 | black shell shell | 1.614688 | 18.2188 |
| 0.9 | black shell shell | 1.614860 | 17.8010 |
| 0.9 | black shell shell | 1.615026 | 17.3844 |
| 0.9 | black shell shell | 1.615186 | 16.9689 |
| 0.9 | black shell shell | 1.615342 | 16.5545 |
| 0.9 | black shell shell | 1.615491 | 16.1413 |
| 0.9 | black shell shell | 1.615636 | 15.7292 |
| 0.9 | black shell shell | 1.615776 | 15.3182 |
| 0.9 | black shell shell | 1.615911 | 14.9084 |
| 0.9 | black shell shell | 1.616041 | 14.4997 |
| 0.9 | black shell shell | 1.616166 | 14.0921 |
| 0.9 | black shell shell | 1.616287 | 13.6856 |
| 0.9 | black shell shell | 1.616403 | 13.2802 |
| 0.9 | black shell shell | 1.616515 | 12.8759 |
| 0.9 | black shell shell | 1.616622 | 12.4727 |
| 0.9 | black shell shell | 1.616725 | 12.0706 |
| 0.9 | black shell shell | 1.616824 | 11.6695 |
| 0.9 | black shell shell | 1.616919 | 11.2694 |
| 0.9 | black shell shell | 1.617009 | 10.8704 |
| 0.9 | black shell shell | 1.617096 | 10.4724 |
| 0.9 | black shell shell | 1.617179 | 10.0753 |
| 0.9 | black shell shell | 1.617258 | 9.6792 |
| 0.9 | black shell shell | 1.617333 | 9.2840 |
| 0.9 | black shell shell | 1.617405 | 8.8898 |
| 0.9 | black shell shell | 1.617473 | 8.4964 |
| 0.9 | black shell shell | 1.617538 | 8.1040 |
| 0.9 | black shell shell | 1.617599 | 7.7123 |
| 0.9 | black shell shell | 1.617657 | 7.3214 |
| 0.9 | black shell shell | 1.617711 | 6.9314 |
| 0.9 | black shell shell | 1.617763 | 6.5420 |
| 0.9 | black shell shell | 1.617811 | 6.1534 |
| 0.9 | black shell shell | 1.617855 | 5.7654 |
| 0.9 | black shell shell | 1.617897 | 5.3781 |
| 0.9 | black shell shell | 1.617936 | 4.9914 |
| 0.9 | black shell shell | 1.617971 | 4.6052 |
| 0.9 | black shell shell | 1.618004 | 4.2196 |
| 0.9 | black shell shell | 1.618034 | 3.8344 |
| 0.9 | black shell shell | 1.618060 | 3.4497 |
| 0.9 | black shell shell | 1.618084 | 3.0654 |
| 0.9 | black shell shell | 1.618105 | 2.6814 |
| 0.9 | black shell shell | 1.618123 | 2.2978 |
| 0.9 | black shell shell | 1.618139 | 1.9144 |
| 0.9 | black shell shell | 1.618151 | 1.5312 |
| 0.9 | black shell shell | 1.618161 | 1.1483 |
| 0.9 | black shell shell | 1.618168 | 0.7654 |
| 0.9 | black shell shell | 1.618172 | 0.3827 |
| 0.9 | black shell shell | 1.618173 | 0.0000 |
| 0.9 | black shell shell ergosurface | 2.007647 | 90.0000 |
| 0.9 | black shell shell ergosurface | 2.007524 | 89.0332 |
| 0.9 | black shell shell ergosurface | 2.007155 | 88.0665 |
| 0.9 | black shell shell ergosurface | 2.006539 | 87.0997 |
| 0.9 | black shell shell ergosurface | 2.005677 | 86.1328 |
| 0.9 | black shell shell ergosurface | 2.004572 | 85.1659 |
| 0.9 | black shell shell ergosurface | 2.003218 | 84.1988 |
| 0.9 | black shell shell ergosurface | 2.001623 | 83.2317 |
| 0.9 | black shell shell ergosurface | 1.999782 | 82.2645 |
| 0.9 | black shell shell ergosurface | 1.997696 | 81.2970 |
| 0.9 | black shell shell ergosurface | 1.995368 | 80.3295 |
| 0.9 | black shell shell ergosurface | 1.992799 | 79.3617 |
| 0.9 | black shell shell ergosurface | 1.989986 | 78.3938 |
| 0.9 | black shell shell ergosurface | 1.986935 | 77.4256 |
| 0.9 | black shell shell ergosurface | 1.983643 | 76.4571 |
| 0.9 | black shell shell ergosurface | 1.980112 | 75.4884 |
| 0.9 | black shell shell ergosurface | 1.976343 | 74.5194 |
| 0.9 | black shell shell ergosurface | 1.972338 | 73.5500 |
| 0.9 | black shell shell ergosurface | 1.968097 | 72.5803 |
| 0.9 | black shell shell ergosurface | 1.963622 | 71.6102 |
| 0.9 | black shell shell ergosurface | 1.958915 | 70.6397 |
| 0.9 | black shell shell ergosurface | 1.953977 | 69.6688 |
| 0.9 | black shell shell ergosurface | 1.948808 | 68.6974 |
| 0.9 | black shell shell ergosurface | 1.943411 | 67.7255 |
| 0.9 | black shell shell ergosurface | 1.937787 | 66.7530 |
| 0.9 | black shell shell ergosurface | 1.931938 | 65.7799 |
| 0.9 | black shell shell ergosurface | 1.925866 | 64.8062 |
| 0.9 | black shell shell ergosurface | 1.919573 | 63.8319 |
| 0.9 | black shell shell ergosurface | 1.913058 | 62.8568 |
| 0.9 | black shell shell ergosurface | 1.906328 | 61.8809 |
| 0.9 | black shell shell ergosurface | 1.899379 | 60.9041 |
| 0.9 | black shell shell ergosurface | 1.892218 | 59.9265 |
| 0.9 | black shell shell ergosurface | 1.884844 | 58.9479 |
| 0.9 | black shell shell ergosurface | 1.877259 | 57.9682 |
| 0.9 | black shell shell ergosurface | 1.869466 | 56.9874 |
| 0.9 | black shell shell ergosurface | 1.861466 | 56.0054 |
| 0.9 | black shell shell ergosurface | 1.853262 | 55.0221 |
| 0.9 | black shell shell ergosurface | 1.844854 | 54.0373 |
| 0.9 | black shell shell ergosurface | 1.836245 | 53.0510 |
| 0.9 | black shell shell ergosurface | 1.827437 | 52.0629 |
| 0.9 | black shell shell ergosurface | 1.818431 | 51.0730 |
| 0.9 | black shell shell ergosurface | 1.809228 | 50.0811 |
| 0.9 | black shell shell ergosurface | 1.799829 | 49.0869 |
| 0.9 | black shell shell ergosurface | 1.790235 | 48.0903 |
| 0.9 | black shell shell ergosurface | 1.780447 | 47.0910 |
| 0.9 | black shell shell ergosurface | 1.770465 | 46.0887 |
| 0.9 | black shell shell ergosurface | 1.760287 | 45.0830 |
| 0.9 | black shell shell ergosurface | 1.749913 | 44.0736 |
| 0.9 | black shell shell ergosurface | 1.739340 | 43.0600 |
| 0.9 | black shell shell ergosurface | 1.728565 | 42.0416 |
| 0.9 | black shell shell ergosurface | 1.717582 | 41.0177 |
| 0.9 | black shell shell ergosurface | 1.706385 | 39.9875 |
| 0.9 | black shell shell ergosurface | 1.694962 | 38.9501 |
| 0.9 | black shell shell ergosurface | 1.683301 | 37.9040 |
| 0.9 | black shell shell ergosurface | 1.671382 | 36.8478 |
| 0.9 | black shell shell ergosurface | 1.659180 | 35.7794 |
| 0.9 | black shell shell ergosurface | 1.646655 | 34.6959 |
| 0.9 | black shell shell ergosurface | 1.633756 | 33.5935 |
| 0.9 | black shell shell ergosurface | 1.620400 | 32.4665 |
| 0.9 | black shell shell ergosurface | 1.606467 | 31.3068 |
| 0.9 | Kerr horizon | 1.435890 | 0.0000 |
| 0.9 | Kerr ergosphere | 1.435890 | 0.0000 |
| 0.9 | Kerr horizon | 1.435890 | 2.0000 |
| 0.9 | Kerr ergosphere | 1.437020 | 2.0000 |
| 0.9 | Kerr horizon | 1.435890 | 4.0000 |
| 0.9 | Kerr ergosphere | 1.440388 | 4.0000 |
| 0.9 | Kerr horizon | 1.435890 | 6.0000 |
| 0.9 | Kerr ergosphere | 1.445926 | 6.0000 |
| 0.9 | Kerr horizon | 1.435890 | 8.0000 |
| 0.9 | Kerr ergosphere | 1.453530 | 8.0000 |
| 0.9 | Kerr horizon | 1.435890 | 10.0000 |
| 0.9 | Kerr ergosphere | 1.463060 | 10.0000 |
| 0.9 | Kerr horizon | 1.435890 | 12.0000 |
| 0.9 | Kerr ergosphere | 1.474357 | 12.0000 |
| 0.9 | Kerr horizon | 1.435890 | 14.0000 |
| 0.9 | Kerr ergosphere | 1.487243 | 14.0000 |
| 0.9 | Kerr horizon | 1.435890 | 16.0000 |
| 0.9 | Kerr ergosphere | 1.501538 | 16.0000 |
| 0.9 | Kerr horizon | 1.435890 | 18.0000 |
| 0.9 | Kerr ergosphere | 1.517057 | 18.0000 |
| 0.9 | Kerr horizon | 1.435890 | 20.0000 |
| 0.9 | Kerr ergosphere | 1.533622 | 20.0000 |
| 0.9 | Kerr horizon | 1.435890 | 22.0000 |
| 0.9 | Kerr ergosphere | 1.551060 | 22.0000 |
| 0.9 | Kerr horizon | 1.435890 | 24.0000 |
| 0.9 | Kerr ergosphere | 1.569212 | 24.0000 |
| 0.9 | Kerr horizon | 1.435890 | 26.0000 |
| 0.9 | Kerr ergosphere | 1.587926 | 26.0000 |
| 0.9 | Kerr horizon | 1.435890 | 28.0000 |
| 0.9 | Kerr ergosphere | 1.607064 | 28.0000 |
| 0.9 | Kerr horizon | 1.435890 | 30.0000 |
| 0.9 | Kerr ergosphere | 1.626498 | 30.0000 |
| 0.9 | Kerr horizon | 1.435890 | 32.0000 |
| 0.9 | Kerr ergosphere | 1.646111 | 32.0000 |
| 0.9 | Kerr horizon | 1.435890 | 34.0000 |
| 0.9 | Kerr ergosphere | 1.665796 | 34.0000 |
| 0.9 | Kerr horizon | 1.435890 | 36.0000 |
| 0.9 | Kerr ergosphere | 1.685455 | 36.0000 |
| 0.9 | Kerr horizon | 1.435890 | 38.0000 |
| 0.9 | Kerr ergosphere | 1.704998 | 38.0000 |
| 0.9 | Kerr horizon | 1.435890 | 40.0000 |
| 0.9 | Kerr ergosphere | 1.724343 | 40.0000 |
| 0.9 | Kerr horizon | 1.435890 | 42.0000 |
| 0.9 | Kerr ergosphere | 1.743415 | 42.0000 |
| 0.9 | Kerr horizon | 1.435890 | 44.0000 |
| 0.9 | Kerr ergosphere | 1.762145 | 44.0000 |
| 0.9 | Kerr horizon | 1.435890 | 46.0000 |
| 0.9 | Kerr ergosphere | 1.780471 | 46.0000 |
| 0.9 | Kerr horizon | 1.435890 | 48.0000 |
| 0.9 | Kerr ergosphere | 1.798332 | 48.0000 |
| 0.9 | Kerr horizon | 1.435890 | 50.0000 |
| 0.9 | Kerr ergosphere | 1.815676 | 50.0000 |
| 0.9 | Kerr horizon | 1.435890 | 52.0000 |
| 0.9 | Kerr ergosphere | 1.832453 | 52.0000 |
| 0.9 | Kerr horizon | 1.435890 | 54.0000 |
| 0.9 | Kerr ergosphere | 1.848618 | 54.0000 |
| 0.9 | Kerr horizon | 1.435890 | 56.0000 |
| 0.9 | Kerr ergosphere | 1.864127 | 56.0000 |
| 0.9 | Kerr horizon | 1.435890 | 58.0000 |
| 0.9 | Kerr ergosphere | 1.878943 | 58.0000 |
| 0.9 | Kerr horizon | 1.435890 | 60.0000 |
| 0.9 | Kerr ergosphere | 1.893029 | 60.0000 |
| 0.9 | Kerr horizon | 1.435890 | 62.0000 |
| 0.9 | Kerr ergosphere | 1.906352 | 62.0000 |
| 0.9 | Kerr horizon | 1.435890 | 64.0000 |
| 0.9 | Kerr ergosphere | 1.918881 | 64.0000 |
| 0.9 | Kerr horizon | 1.435890 | 66.0000 |
| 0.9 | Kerr ergosphere | 1.930590 | 66.0000 |
| 0.9 | Kerr horizon | 1.435890 | 68.0000 |
| 0.9 | Kerr ergosphere | 1.941452 | 68.0000 |
| 0.9 | Kerr horizon | 1.435890 | 70.0000 |
| 0.9 | Kerr ergosphere | 1.951445 | 70.0000 |
| 0.9 | Kerr horizon | 1.435890 | 72.0000 |
| 0.9 | Kerr ergosphere | 1.960548 | 72.0000 |
| 0.9 | Kerr horizon | 1.435890 | 74.0000 |
| 0.9 | Kerr ergosphere | 1.968741 | 74.0000 |
| 0.9 | Kerr horizon | 1.435890 | 76.0000 |
| 0.9 | Kerr ergosphere | 1.976009 | 76.0000 |
| 0.9 | Kerr horizon | 1.435890 | 78.0000 |
| 0.9 | Kerr ergosphere | 1.982337 | 78.0000 |
| 0.9 | Kerr horizon | 1.435890 | 80.0000 |
| 0.9 | Kerr ergosphere | 1.987712 | 80.0000 |
| 0.9 | Kerr horizon | 1.435890 | 82.0000 |
| 0.9 | Kerr ergosphere | 1.992124 | 82.0000 |
| 0.9 | Kerr horizon | 1.435890 | 84.0000 |
| 0.9 | Kerr ergosphere | 1.995565 | 84.0000 |
| 0.9 | Kerr horizon | 1.435890 | 86.0000 |
| 0.9 | Kerr ergosphere | 1.998027 | 86.0000 |
| 0.9 | Kerr horizon | 1.435890 | 88.0000 |
| 0.9 | Kerr ergosphere | 1.999507 | 88.0000 |
| 0.9 | Kerr horizon | 1.435890 | 90.0000 |
| 0.9 | Kerr ergosphere | 2.000000 | 90.0000 |
