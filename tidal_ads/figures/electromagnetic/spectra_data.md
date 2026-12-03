# Data of spectra_thermal.pdf (thermal-branch analog of paper Fig. fig:spectra, Fig. 18)

i = 27.5 deg, continuum 160x96 screen, iron line 320x192 screen, dimensionless units of raytracing/fit_disk.py (E in units of the flux temperature, same accretion
rate for all curves). Panel (a): Kerr spectrum interpolated to the continuum fit's spin (ln S linear in ln r_ISCO between grid
spins, as fit_disk.thermal_fit). Panel (b): Kerr GRID line profile at the grid spin within 0.0025 of the LINE fit's own spin
a*_Fe (not interpolated: interpolation misplaces the red edge), so the difference shows shape and noise only. rms_ln, max|res| = misfit of the best Kerr continuum fit over 0.25-6 x peak;
line_diff = max |shell - Kerr(a*_Fe)| of the peak-normalised profiles after 7-bin smoothing (as drawn), over all energies and in
the red wing 0.45-0.7 E_line; pixel_noise = rms of the unsmoothed shell profile about its smoothed version in the red wing.
Full curves in spectra_thermal_data.csv. Produced by `tidal_ads/figures/fig_spectra_thermal.py`.

| chi | edge | a*_continuum | rms_ln | max_abs_resid | a*_Fe | line_diff_max | line_diff_red | pixel_noise_red | E_peak |
|---|---|---|---|---|---|---|---|---|---|
| 0.8700 | isco | 0.85651 | 2.33e-04 | 5.54e-04 | 0.85075 | 0.0026 | 0.0024 | 0.0021 | 0.2192 |
| 0.8800 | isco | 0.86706 | 2.42e-04 | 5.78e-04 | 0.86127 | 0.0027 | 0.0025 | 0.0018 | 0.2216 |
| 0.9500 | isco | 0.94218 | 1.92e-04 | 4.30e-04 | 0.93853 | 0.0023 | 0.0023 | 0.0006 | 0.2446 |
| 0.9942 | isco | 0.99301 | 4.05e-05 | 7.98e-05 | 0.99228 | 0.0007 | 0.0003 | 0.0001 | 0.2767 |
