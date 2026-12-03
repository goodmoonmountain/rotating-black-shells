# Cyg X-1: data behind the edges figure (cygx1_edges.pdf)

Uniform comparison (fits: xspec/runs/07_fit_uniform.sh; this table: xspec/runs/plot_edges.py cyg): NICER 1-10 keV + NuSTAR FPMA/FPMB 3-79 keV per epoch, inclination 27.5 deg. Epochs 1 and 2: NICER 6643010101 and 6643010102 (2023 May), each with the half of NuSTAR 80902318002 it overlaps; epoch 3: NICER 6643010103 with NuSTAR 80902318006 (June). Common spin: the nine spectra together, every other parameter per epoch, dof = sum of the epochs' dof + 2. Each run moves one of mass, distance, colour correction to its 1-sigma edge, the others at their central values. chi^2 is the goodness-of-fit statistic; chi is the black-shell spin. krdisk is our ray-traced Kerr disk (the reference for Delta chi^2), kerrbb the standard Kerr model, shell the black-shell disk (bsdisk). Each chi^2 is the minimum of the spin profile (parabolic refinement; black shell per branch, never across the jump at chi_2 = 0.8822). Channels: noticed after grouping and removal of bad channels (count_channels.py); free parameters = channels - dof. Rescaled: Delta chi^2 / s2, with s2 the chi^2 per dof of the better of the two fits (krdisk or shell), in both directions (s2 > 1 inflates the errors, s2 < 1 shrinks them); Delta chi^2 = -2 ln(likelihood ratio) only if the errors are right, and s2 = 1 is what right errors give. Gap at 27.5 deg (Kerr spins no black shell mimics, ray-traced): 0.9275-0.9545. All columns, including the per-branch minima and the Kerr spin each best black shell mimics: cygx1_edges_data.csv.

| run | data | channels (NICER + NuSTAR A + B) | dof | kerrbb a / chi^2 | krdisk a / chi^2 (per dof) | shell chi [branch] / chi^2 (per dof) | other branch chi^2 | Delta chi^2 (rescaled to chi^2/dof = 1) |
|---|---|---|---|---|---|---|---|---|
| nominal | epoch 1 alone | 155 + 983 + 984 = 2122 | 2107 | 0.9519 / 2560.8 | 0.9551 / 2566.2 (1.218) | 0.8830 [surface] / 2568.1 (1.219) | 2643.2 | +1.9 (+1.6) |
| nominal | epoch 2 alone | 152 + 1023 + 1034 = 2209 | 2194 | 0.9429 / 2965.3 | 0.9460 / 2975.4 (1.356) | 0.8830 [surface] / 2987.9 (1.362) | 3007.8 | +12.5 (+9.2) |
| nominal | epoch 3 alone | 155 + 1211 + 1195 = 2561 | 2546 | 0.9804 / 3009.8 | 0.9825 / 3010.7 (1.183) | 0.9083 [surface] / 3010.2 (1.182) | 3281.6 | -0.5 (-0.4) |
| nominal | 3 observations, common spin | 462 + 3217 + 3213 = 6892 | 6849 | 0.9570 / 8624.3 | 0.9593 / 8639.9 (1.261) | 0.8860 [surface] / 8645.6 (1.262) | 8932.6 | +5.7 (+4.5) |
| M19.0 | epoch 1 alone | 155 + 983 + 984 = 2122 | 2107 | 0.9130 / 2563.3 | 0.9172 / 2569.3 (1.219) | 0.8712 [ISCO] / 2568.2 (1.219) | 2705.5 | -1.1 (-0.9) |
| M19.0 | epoch 2 alone | 152 + 1023 + 1034 = 2209 | 2194 | 0.9011 / 2971.6 | 0.9060 / 2980.2 (1.358) | 0.8593 [ISCO] / 2978.7 (1.358) | 3193.3 | -1.5 (-1.1) |
| M19.0 | epoch 3 alone | 155 + 1211 + 1195 = 2561 | 2546 | 0.9534 / 3012.0 | 0.9555 / 3012.5 (1.183) | 0.8830 [surface] / 3012.4 (1.183) | 3062.7 | -0.1 (-0.1) |
| M19.0 | 3 observations, common spin | 462 + 3217 + 3213 = 6892 | 6849 | 0.9200 / 8634.5 | 0.9243 / 8649.9 (1.263) | 0.8783 [ISCO] / 8645.9 (1.262) | 8911.2 | -4.0 (-3.2) |
| M23.4 | epoch 1 alone | 155 + 983 + 984 = 2122 | 2107 | 0.9774 / 2558.2 | 0.9790 / 2564.5 (1.217) | 0.9038 [surface] / 2564.5 (1.217) | 2929.6 | +0.0 (+0.0) |
| M23.4 | epoch 2 alone | 152 + 1023 + 1034 = 2209 | 2194 | 0.9708 / 2964.1 | 0.9720 / 2973.3 (1.355) | 0.8975 [surface] / 2975.8 (1.356) | 3247.1 | +2.5 (+1.9) |
| M23.4 | epoch 3 alone | 155 + 1211 + 1195 = 2561 | 2546 | 0.9956 / 3008.2 | 0.9966 / 3008.0 (1.181) | 0.9380 [surface] / 3007.6 (1.181) | 3653.3 | -0.4 (-0.4) |
| M23.4 | 3 observations, common spin | 462 + 3217 + 3213 = 6892 | 6849 | 0.9808 / 8619.8 | 0.9828 / 8633.8 (1.261) | 0.9081 [surface] / 8635.1 (1.261) | 9830.0 | +1.3 (+1.0) |
| D2.05 | epoch 1 alone | 155 + 983 + 984 = 2122 | 2107 | 0.9732 / 2560.2 | 0.9752 / 2564.4 (1.217) | 0.8990 [surface] / 2565.9 (1.218) | 2857.5 | +1.5 (+1.3) |
| D2.05 | epoch 2 alone | 152 + 1023 + 1034 = 2209 | 2194 | 0.9665 / 2963.6 | 0.9681 / 2973.1 (1.355) | 0.8934 [surface] / 2974.7 (1.356) | 3176.8 | +1.6 (+1.2) |
| D2.05 | epoch 3 alone | 155 + 1211 + 1195 = 2561 | 2546 | 0.9934 / 3007.5 | 0.9943 / 3009.2 (1.182) | 0.9306 [surface] / 3007.8 (1.181) | 3567.5 | -1.4 (-1.2) |
| D2.05 | 3 observations, common spin | 462 + 3217 + 3213 = 6892 | 6849 | 0.9769 / 8617.1 | 0.9787 / 8635.7 (1.261) | 0.9033 [surface] / 8634.0 (1.261) | 9601.8 | -1.8 (-1.4) |
| D2.40 | epoch 1 alone | 155 + 983 + 984 = 2122 | 2107 | 0.9251 / 2562.2 | 0.9289 / 2568.2 (1.219) | 0.8820 [ISCO] / 2568.0 (1.219) | 2638.7 | -0.2 (-0.2) |
| D2.40 | epoch 2 alone | 152 + 1023 + 1034 = 2209 | 2194 | 0.9150 / 2968.3 | 0.9182 / 2978.8 (1.358) | 0.8722 [ISCO] / 2977.3 (1.357) | 3112.9 | -1.5 (-1.1) |
| D2.40 | epoch 3 alone | 155 + 1211 + 1195 = 2561 | 2546 | 0.9620 / 3011.7 | 0.9640 / 3012.2 (1.183) | 0.8890 [surface] / 3011.7 (1.183) | 3107.5 | -0.5 (-0.4) |
| D2.40 | 3 observations, common spin | 462 + 3217 + 3213 = 6892 | 6849 | 0.9319 / 8633.9 | 0.9354 / 8646.8 (1.262) | 0.8820 [ISCO] / 8658.8 (1.264) | 8771.2 | +12.0 (+9.5) |
| f1.6 | epoch 1 alone | 155 + 983 + 984 = 2122 | 2107 | 0.9821 / 2558.6 | 0.9838 / 2563.9 (1.217) | 0.9097 [surface] / 2564.6 (1.217) | 3026.4 | +0.7 (+0.5) |
| f1.6 | epoch 2 alone | 152 + 1023 + 1034 = 2209 | 2194 | 0.9762 / 2961.6 | 0.9777 / 2972.0 (1.355) | 0.9026 [surface] / 2973.1 (1.355) | 3319.0 | +1.1 (+0.8) |
| f1.6 | epoch 3 alone | 155 + 1211 + 1195 = 2561 | 2546 | 0.9977 / 3007.5 | 0.9987 / 3009.0 (1.182) | 0.9380 [surface] / 3010.5 (1.182) | 3760.4 | +1.5 (+1.3) |
| f1.6 | 3 observations, common spin | 462 + 3217 + 3213 = 6892 | 6849 | 0.9851 / 8617.5 | 0.9868 / 8636.1 (1.261) | 0.9137 [surface] / 8629.1 (1.260) | 10105.8 | -7.0 (-5.5) |
| f1.8 | epoch 1 alone | 155 + 983 + 984 = 2122 | 2107 | 0.9119 / 2563.0 | 0.9153 / 2569.5 (1.220) | 0.8693 [ISCO] / 2568.9 (1.219) | 2717.5 | -0.6 (-0.5) |
| f1.8 | epoch 2 alone | 152 + 1023 + 1034 = 2209 | 2194 | 0.8972 / 2971.3 | 0.9044 / 2980.1 (1.358) | 0.8570 [ISCO] / 2979.3 (1.358) | 3207.5 | -0.8 (-0.6) |
| f1.8 | epoch 3 alone | 155 + 1211 + 1195 = 2561 | 2546 | 0.9515 / 3011.7 | 0.9551 / 3013.1 (1.183) | 0.8830 [surface] / 3012.9 (1.183) | 3057.7 | -0.2 (-0.2) |
| f1.8 | 3 observations, common spin | 462 + 3217 + 3213 = 6892 | 6849 | 0.9186 / 8632.4 | 0.9220 / 8649.2 (1.263) | 0.8761 [ISCO] / 8646.9 (1.262) | 8937.9 | -2.4 (-1.9) |
