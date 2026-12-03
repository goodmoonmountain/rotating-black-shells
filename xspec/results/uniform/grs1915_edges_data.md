# GRS 1915+105: data behind the edges figure (grs1915_edges.pdf)

Uniform comparison (fits: xspec/runs/07_fit_uniform.sh; this table: xspec/runs/plot_edges.py grs): Three RXTE PCA spectra, 3-25 keV, 1% systematics, wind absorption; inclination 60 deg (jet, 60 +- 5 deg) except in the inclination rows, no prior. Common spin: the three spectra together, every other parameter per observation. Each run moves one of mass, distance, colour correction to its 1-sigma edge, the others at their central values. chi^2 is the goodness-of-fit statistic; chi is the black-shell spin. krdisk is our ray-traced Kerr disk (the reference for Delta chi^2), kerrbb the standard Kerr model, shell the black-shell disk (bsdisk). Each chi^2 is the minimum of the spin profile (parabolic refinement; black shell per branch, never across the jump at chi_2 = 0.8822). Channels: noticed after grouping and removal of bad channels (count_channels.py); free parameters = channels - dof. Rescaled: Delta chi^2 / s2, with s2 the chi^2 per dof of the better of the two fits (krdisk or shell), in both directions (s2 > 1 inflates the errors, s2 < 1 shrinks them); Delta chi^2 = -2 ln(likelihood ratio) only if the errors are right, and s2 = 1 is what right errors give. Gap at 60 deg (Kerr spins no black shell mimics, ray-traced): 0.9322-0.9753. All columns, including the per-branch minima and the Kerr spin each best black shell mimics: grs1915_edges_data.csv.

| run | incl. [deg] | data | channels (RXTE PCA) | dof | kerrbb a / chi^2 | krdisk a / chi^2 (per dof) | shell chi [branch] / chi^2 (per dof) | other branch chi^2 | Delta chi^2 (rescaled to chi^2/dof = 1) |
|---|---|---|---|---|---|---|---|---|---|
| nominal | 60 | observation 1 alone | 51 = 51 | 36 | 0.9999 / 20.4 | 0.9999 / 20.0 (0.556) | 0.9380 [surface] / 12.9 (0.358) | 554.4 | -7.1 (-19.8) |
| nominal | 60 | observation 2 alone | 51 = 51 | 36 | 0.9999 / 12.9 | 0.9999 / 12.8 (0.356) | 0.9380 [surface] / 12.0 (0.333) | 486.4 | -0.8 (-2.4) |
| nominal | 60 | observation 3 alone | 52 = 52 | 37 | 0.9999 / 41.1 | 0.9999 / 39.7 (1.073) | 0.9380 [surface] / 19.1 (0.516) | 756.2 | -20.6 (-39.9) |
| nominal | 60 | 3 observations, common spin | 154 = 154 | 111 | 0.9999 / 74.4 | 0.9999 / 72.5 (0.653) | 0.9380 [surface] / 44.0 (0.396) | 1797.0 | -28.5 (-71.9) |
| M10.4 | 60 | observation 1 alone | 51 = 51 | 36 | 0.9945 / 13.0 | 0.9944 / 12.9 (0.358) | 0.9037 [surface] / 12.4 (0.345) | 260.9 | -0.5 (-1.4) |
| M10.4 | 60 | observation 2 alone | 51 = 51 | 36 | 0.9929 / 12.3 | 0.9933 / 12.0 (0.333) | 0.9009 [surface] / 12.4 (0.344) | 205.2 | +0.4 (+1.2) |
| M10.4 | 60 | observation 3 alone | 52 = 52 | 37 | 0.9999 / 12.1 | 0.9999 / 12.1 (0.327) | 0.9322 [surface] / 11.5 (0.310) | 385.0 | -0.6 (-2.0) |
| M10.4 | 60 | 3 observations, common spin | 154 = 154 | 111 | 0.9966 / 41.7 | 0.9969 / 40.6 (0.366) | 0.9084 [surface] / 40.6 (0.366) | 851.1 | +0.0 (+0.0) |
| M14.4 | 60 | observation 1 alone | 51 = 51 | 36 | 0.9999 / 104.5 | 0.9999 / 108.2 (3.006) | 0.9380 [surface] / 55.6 (1.544) | 888.9 | -52.6 (-34.1) |
| M14.4 | 60 | observation 2 alone | 51 = 51 | 36 | 0.9999 / 78.4 | 0.9999 / 74.3 (2.064) | 0.9380 [surface] / 35.3 (0.981) | 753.7 | -39.0 (-39.8) |
| M14.4 | 60 | observation 3 alone | 52 = 52 | 37 | 0.9999 / 190.7 | 0.9999 / 178.0 (4.811) | 0.9380 [surface] / 108.4 (2.930) | 1185.1 | -69.6 (-23.8) |
| M14.4 | 60 | 3 observations, common spin | 154 = 154 | 111 | 0.9999 / 373.6 | 0.9999 / 360.5 (3.248) | 0.9380 [surface] / 199.3 (1.795) | 2827.7 | -161.2 (-89.8) |
| D7.0 | 60 | observation 1 alone | 51 = 51 | 36 | 0.9999 / 156.3 | 0.9999 / 157.6 (4.378) | 0.9380 [surface] / 101.9 (2.831) | 980.4 | -55.7 (-19.7) |
| D7.0 | 60 | observation 2 alone | 51 = 51 | 36 | 0.9999 / 118.2 | 0.9999 / 128.7 (3.575) | 0.9380 [surface] / 70.3 (1.953) | 859.8 | -58.4 (-29.9) |
| D7.0 | 60 | observation 3 alone | 52 = 52 | 37 | 0.9999 / 268.3 | 0.9999 / 245.2 (6.627) | 0.9380 [surface] / 161.1 (4.354) | 1314.7 | -84.1 (-19.3) |
| D7.0 | 60 | 3 observations, common spin | 154 = 154 | 111 | 0.9999 / 542.8 | 0.9999 / 531.5 (4.788) | 0.9380 [surface] / 333.3 (3.003) | 3154.9 | -198.2 (-66.0) |
| D10.6 | 60 | observation 1 alone | 51 = 51 | 36 | 0.9922 / 13.0 | 0.9919 / 13.1 (0.363) | 0.8992 [surface] / 13.8 (0.383) | 218.0 | +0.7 (+2.0) |
| D10.6 | 60 | observation 2 alone | 51 = 51 | 36 | 0.9920 / 11.9 | 0.9898 / 12.0 (0.333) | 0.8950 [surface] / 11.6 (0.321) | 166.2 | -0.4 (-1.4) |
| D10.6 | 60 | observation 3 alone | 52 = 52 | 37 | 0.9999 / 11.9 | 0.9999 / 11.7 (0.316) | 0.9250 [surface] / 11.4 (0.309) | 330.2 | -0.3 (-0.8) |
| D10.6 | 60 | 3 observations, common spin | 154 = 154 | 111 | 0.9950 / 40.9 | 0.9945 / 40.8 (0.368) | 0.9044 [surface] / 39.9 (0.360) | 714.4 | -0.9 (-2.6) |
| f1.6 | 60 | observation 1 alone | 51 = 51 | 36 | 0.9999 / 83.5 | 0.9999 / 80.4 (2.233) | 0.9380 [surface] / 40.1 (1.114) | 846.6 | -40.3 (-36.2) |
| f1.6 | 60 | observation 2 alone | 51 = 51 | 36 | 0.9999 / 56.0 | 0.9999 / 55.1 (1.531) | 0.9380 [surface] / 24.1 (0.669) | 710.1 | -31.0 (-46.3) |
| f1.6 | 60 | observation 3 alone | 52 = 52 | 37 | 0.9999 / 153.0 | 0.9999 / 150.2 (4.059) | 0.9380 [surface] / 80.6 (2.178) | 1114.8 | -69.6 (-32.0) |
| f1.6 | 60 | 3 observations, common spin | 154 = 154 | 111 | 0.9999 / 292.5 | 0.9999 / 285.7 (2.574) | 0.9380 [surface] / 144.8 (1.305) | 2671.5 | -140.9 (-108.0) |
| f1.8 | 60 | observation 1 alone | 51 = 51 | 36 | 0.9983 / 13.0 | 0.9983 / 13.0 (0.360) | 0.9126 [surface] / 12.8 (0.356) | 377.5 | -0.1 (-0.4) |
| f1.8 | 60 | observation 2 alone | 51 = 51 | 36 | 0.9971 / 11.9 | 0.9967 / 11.9 (0.331) | 0.9095 [surface] / 12.3 (0.342) | 307.1 | +0.4 (+1.1) |
| f1.8 | 60 | observation 3 alone | 52 = 52 | 37 | 0.9999 / 14.3 | 0.9999 / 14.2 (0.384) | 0.9380 [surface] / 12.3 (0.332) | 500.1 | -1.9 (-5.7) |
| f1.8 | 60 | 3 observations, common spin | 154 = 154 | 111 | 0.9999 / 40.9 | 0.9995 / 41.1 (0.370) | 0.9222 [surface] / 41.3 (0.372) | 1184.7 | +0.2 (+0.4) |
| i55 | 55 | observation 1 alone | 51 = 51 | 36 | 0.9999 / 130.4 | 0.9999 / 130.5 (3.625) | 0.9380 [surface] / 93.6 (2.600) | 871.1 | -36.9 (-14.2) |
| i55 | 55 | observation 2 alone | 51 = 51 | 36 | 0.9999 / 89.5 | 0.9999 / 94.0 (2.611) | 0.9380 [surface] / 65.5 (1.819) | 730.9 | -28.5 (-15.7) |
| i55 | 55 | observation 3 alone | 52 = 52 | 37 | 0.9999 / 220.3 | 0.9999 / 207.1 (5.597) | 0.9380 [surface] / 155.9 (4.214) | 1168.0 | -51.2 (-12.2) |
| i55 | 55 | 3 observations, common spin | 154 = 154 | 111 | 0.9999 / 440.2 | 0.9999 / 431.6 (3.888) | 0.9380 [surface] / 315.0 (2.838) | 2770.0 | -116.6 (-41.1) |
| i57.5 | 57.5 | observation 1 alone | 51 = 51 | 36 | 0.9999 / 44.9 | 0.9999 / 56.9 (1.581) | 0.9380 [surface] / 32.1 (0.892) | 697.2 | -24.8 (-27.8) |
| i57.5 | 57.5 | observation 2 alone | 51 = 51 | 36 | 0.9999 / 27.3 | 0.9999 / 35.4 (0.983) | 0.9380 [surface] / 19.1 (0.531) | 588.8 | -16.3 (-30.7) |
| i57.5 | 57.5 | observation 3 alone | 52 = 52 | 37 | 0.9999 / 88.6 | 0.9999 / 109.6 (2.962) | 0.9380 [surface] / 65.9 (1.781) | 992.7 | -43.7 (-24.5) |
| i57.5 | 57.5 | 3 observations, common spin | 154 = 154 | 111 | 0.9999 / 160.8 | 0.9999 / 201.9 (1.819) | 0.9380 [surface] / 117.1 (1.055) | 2278.7 | -84.8 (-80.4) |
| i62.5 | 62.5 | observation 1 alone | 51 = 51 | 36 | 0.9987 / 12.9 | 0.9992 / 12.8 (0.356) | 0.9126 [surface] / 12.7 (0.353) | 448.8 | -0.1 (-0.3) |
| i62.5 | 62.5 | observation 2 alone | 51 = 51 | 36 | 0.9979 / 12.0 | 0.9984 / 11.9 (0.330) | 0.9075 [surface] / 12.0 (0.334) | 366.3 | +0.1 (+0.4) |
| i62.5 | 62.5 | observation 3 alone | 52 = 52 | 37 | 0.9999 / 14.9 | 0.9999 / 15.5 (0.419) | 0.9380 [surface] / 12.2 (0.330) | 589.4 | -3.3 (-10.0) |
| i62.5 | 62.5 | 3 observations, common spin | 154 = 154 | 111 | 0.9999 / 41.0 | 0.9999 / 40.9 (0.368) | 0.9275 [surface] / 41.5 (0.374) | 1404.5 | +0.6 (+1.6) |
| i65 | 65 | observation 1 alone | 51 = 51 | 36 | 0.9947 / 12.9 | 0.9949 / 13.1 (0.364) | 0.8942 [surface] / 12.2 (0.338) | 293.0 | -0.9 (-2.7) |
| i65 | 65 | observation 2 alone | 51 = 51 | 36 | 0.9927 / 11.4 | 0.9928 / 11.8 (0.328) | 0.8910 [surface] / 12.7 (0.352) | 260.9 | +0.9 (+2.7) |
| i65 | 65 | observation 3 alone | 52 = 52 | 37 | 0.9999 / 12.3 | 0.9999 / 12.2 (0.330) | 0.9183 [surface] / 11.6 (0.314) | 443.4 | -0.6 (-1.9) |
| i65 | 65 | 3 observations, common spin | 154 = 154 | 111 | 0.9961 / 41.3 | 0.9964 / 41.0 (0.369) | 0.9039 [surface] / 42.9 (0.387) | 997.3 | +2.0 (+5.3) |
