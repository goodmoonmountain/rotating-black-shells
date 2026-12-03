# Fig. adsinterior: AdS interior at three spins

Source: bubble/results/bubble_chi*_rot.pkl (both tides, lambda = 1); script tidal_ads/figures/fig_adsinterior_thermal.py.
Every plotted value (C^2/24, N_hat, omega, omega/W_pole on the (rho, theta) grid, one hemisphere) is in adsinterior_data.csv.
AdS units (L = 1); C^2 = C_abcd C^abcd, 24 = Riemann^2 of pure AdS; N_hat = lapse of cos^2(rho) g (= e^T on the boundary);
omega = -g_tphi/g_phiphi in boundary time; region rho < 0.06 (u < 0.04) not evaluated (polar-coordinate singularity).

| chi | run (Nr x Nt) | e^T pole | W_pole | C^2/24 core | C^2/24 max (grid) | max DeTurck xi^2 | min N^2 | spectral tail |
|---|---|---|---|---|---|---|---|---|
| 0.3 | bubble_chi0.3000_24_20_rot.pkl (24 x 20) | 1.0877 | 1.1303e-03 | 0.001001 | 0.001001 | 8.6e-21 | 1.00029 | 2.7e-10 |
| 0.9 | bubble_chi0.9000_24_20_rot.pkl (24 x 20) | 2.6278 | 1.5471e-02 | 0.1197 | 0.1204 | 1.1e-09 | 1.00914 | 2.6e-06 |
| 0.999 | bubble_chi0.9990_56_40_rot_best.pkl (56 x 40) | 6.9261 | 9.1338e-04 | 0.3737 | 0.3803 | 1.1e-08 | 1.01365 | 7.5e-07 |
