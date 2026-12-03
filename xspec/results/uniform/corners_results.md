# Corner fits: results against the predictions (16 Nov 2026)

Predictions: corners_predictions.md (written before the runs). Kerr a* = our krdisk (Cyg X-1: common spin of the three
epochs, summed profiles as in summarise_uniform.py). chi^2 = goodness-of-fit statistic, chi = black-shell spin.

## cygx1

edge fits only: s = 1.504 (intercept -0.0110)

| run | setting | xi | predicted a* | fitted a* | fitted - predicted | shell chi | Delta chi^2 (shell - Kerr) |
|---|---|---|---|---|---|---|---|
| CA | XM19.0D2.05 | 1.030 | 0.9526 | 0.9507 | -0.0019 | 0.883 | +9.4 |
| CB | XD2.05f1.8 | 1.035 | 0.9511 | 0.9494 | -0.0017 | 0.883 | +13.2 |
| CC | XM19.0D2.40f1.6 | 1.069 | 0.9403 | 0.9394 | -0.0009 | 0.882 | +30.7 |

edge fits + corners: s = 1.512 (intercept -0.0091), rms scatter 0.0011 in spin over 10 fits

## lmcx1

edge fits only: s = 1.192 (intercept -0.0041)

| run | setting | xi | predicted a* | fitted a* | fitted - predicted | shell chi | Delta chi^2 (shell - Kerr) |
|---|---|---|---|---|---|---|---|
| L1 | XM12.32D45.88f1.6 | 0.748 | 0.9622 | 0.9673 | +0.0051 | 0.889 | +0.0 |
| L2 | XM12.32f1.6 | 0.784 | 0.9512 | 0.9554 | +0.0042 | 0.883 | +0.5 |
| L3a | XM12.32D45.88 | 0.845 | 0.9300 | 0.9319 | +0.0019 | 0.882 | +0.3 |
| L3b | XD45.88f1.6 | 0.845 | 0.9299 | 0.9362 | +0.0063 | 0.882 | -0.8 |

edge fits + corners: s = 1.254 (intercept -0.0066), rms scatter 0.0036 in spin over 11 fits

## grs1915

chi^2 of the three RXTE observations summed (spin shared), at the inclination of the corner.

| run | setting | Kerr chi^2 | shell chi^2 | Delta | predicted p=1.0 | p=1.3 | p=1.6 |
|---|---|---|---|---|---|---|---|
| G1 | XD10.6, i 55 | 52.6 | 44.1 | -8.5 | 43 / 42 (-1.5) | 61 / 43 (-18) | 80 / 48 (-31.5) |
| G2 | XD7.0, i 65 | 98.6 | 43.5 | -55.1 | 124 / 74 (-50.5) | 68 / 44 (-23.9) | 53 / 43 (-10.5) |
| G3 | XM14.4, i 62.5 | 149.5 | 57.3 | -92.2 | 196 / 114 (-82) | 120 / 71 (-49) | 88 / 53 (-35) |
