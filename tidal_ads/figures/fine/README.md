# Thermal figures on the family extended to chi ~ 0.999

Made by `python3 tidal_ads/figures/run_fine.py <script> [args]` (24 Nov 2026, night) from the same scripts as the figures one
level up, with `tidal_ads/nonpert/results/thermal_combined_fine.pkl` in place of `thermal_combined.pkl`. That file holds the rows
of thermal_combined.pkl below chi = 0.9912 plus the 27 rows of the 80x112x71 (K = 34) run from 0.9912 to 0.998969. Those rows
are clean on both fine grids (anisotropy, Tolman and Omega_L flatness < 1e-3) and converged (|80x112x71 - 72x96x61| < 1e-6
in chi and the multipole ratios): `tidal_ads/nonpert/results/fine_rows.md`. Here chi is the spin J/M^2.

The data scripts (isco_thermal_data, lightrings_thermal_data combined, gas_data_thermal combined) run first, then the figures.
the main curve (MAIN extended; no effect on the default figures, whose source has no such rows).

Text in the figures and tables that names the source or the spin range ("thermal_combined.pkl", "chi = 0.02..0.988", "up to
chi = 0.988") is the scripts' own and is stale here: the actual source and range are the ones above. The originals in
tidal_ads/figures/ and tidal_ads/figures/data/ are unchanged.

Selected results at the top of the range (chi = 0.9990, 80x112x71): prograde light ring 0.0082 M outside the surface
(r_BL), ISCO 0.147 M outside; extrapolated chi at which the light ring would reach the surface: 1.00006 (i.e. not below
extremality); matter NEC holds on all drawn rows (min 0.0063), total (matter + brane) NEC fails from chi = 0.924 as before.
