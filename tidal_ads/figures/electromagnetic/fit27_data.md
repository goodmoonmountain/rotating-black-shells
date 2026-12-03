# Data of electromagnetic/fit27.pdf (black shell with tides; Kerr fits)

Kerr spin a* returned by a continuum fit (band 0.25-6 x spectral peak, fixed color correction) and by an iron-line fit
(emissivity r^-3, i = 27.5 deg) of ray-traced thin-disk spectra of the black shell: continuum from the 160x96 screen, iron line
from the 640x384 screen (line profiles with quadratic bin deposit; Kerr line grid of 100 spins, spacing <= 0.02 from 0.04); continuum Kerr grid of 57 spins
to 0.9999 (pegged = fit at the grid edge). rms_ln = rms of ln(shell/Kerr) over the band (noise-free misfit). The figure draws
i = 27.5, 47, 60 deg (continuum) and 27.5 deg (iron line); 36.4 deg is tabulated only. Rows from
tidal_ads/nonpert/results/thermal_combined_pre26nov.pkl (56x32x25 to 0.95, 80x56x33 above); edge = inner edge of the disk (ISCO or
surface). Continuum fits read from tidal_ads/results/disk_fig15/fit_160x96_i<inc>.pkl (production images plus fill shells and
Kerr spins, tidal_ads/raytracing/fig15_continuum_fill.sh); figure by `tidal_ads/figures/fig_fit27_thermal.py --paper`.

| branch | chi | edge | r_in | eta | a_cont_27.5 | pegged_27.5 | rms_ln_27.5 | a_cont_36.4 | pegged_36.4 | rms_ln_36.4 | a_cont_47 | pegged_47 | rms_ln_47 | a_cont_60 | pegged_60 | rms_ln_60 | a_Fe_27.5 | a_Fe_pegged_27.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| black shell | 0.1000 | isco | 5.67120 | 0.06062 | 0.09955 | False | 1.74e-06 | 0.09954 | False | 9.14e-07 | 0.09947 | False | 8.78e-06 | 0.09953 | False | 4.56e-06 | 0.10000 | False |
| black shell | 0.1600 | isco | 5.47161 | 0.06291 | 0.15875 | False | 1.31e-05 | 0.15882 | False | 8.75e-06 | 0.15879 | False | 2.43e-06 | 0.15884 | False | 2.07e-05 | 0.15822 | False |
| black shell | 0.2000 | isco | 5.33743 | 0.06456 | 0.19813 | False | 7.79e-06 | 0.19815 | False | 3.71e-06 | 0.19811 | False | 6.50e-06 | 0.19814 | False | 2.52e-05 | 0.19914 | False |
| black shell | 0.2400 | isco | 5.20220 | 0.06631 | 0.23732 | False | 1.76e-05 | 0.23731 | False | 4.70e-06 | 0.23719 | False | 3.97e-05 | 0.23722 | False | 1.40e-05 | 0.23650 | False |
| black shell | 0.3000 | isco | 4.99706 | 0.06915 | 0.29586 | False | 2.00e-05 | 0.29585 | False | 2.01e-05 | 0.29577 | False | 1.54e-05 | 0.29567 | False | 3.86e-05 | 0.29480 | False |
| black shell | 0.3500 | isco | 4.82356 | 0.07176 | 0.34439 | False | 4.15e-05 | 0.34449 | False | 5.88e-05 | 0.34425 | False | 5.83e-05 | 0.34423 | False | 3.55e-05 | 0.34165 | False |
| black shell | 0.4000 | isco | 4.64721 | 0.07463 | 0.39297 | False | 2.11e-05 | 0.39298 | False | 5.23e-05 | 0.39273 | False | 3.88e-05 | 0.39281 | False | 4.28e-05 | 0.39110 | False |
| black shell | 0.4500 | isco | 4.46741 | 0.07780 | 0.44134 | False | 2.85e-05 | 0.44109 | False | 6.54e-05 | 0.44108 | False | 5.48e-05 | 0.44096 | False | 4.77e-05 | 0.43855 | False |
| black shell | 0.5000 | isco | 4.28340 | 0.08134 | 0.48962 | False | 5.73e-05 | 0.48966 | False | 8.93e-05 | 0.48930 | False | 1.33e-04 | 0.48918 | False | 1.06e-04 | 0.48638 | False |
| black shell | 0.5500 | isco | 4.09423 | 0.08533 | 0.53809 | False | 1.47e-04 | 0.53825 | False | 1.45e-04 | 0.53802 | False | 1.75e-04 | 0.53758 | False | 1.27e-04 | 0.53463 | False |
| black shell | 0.6000 | isco | 3.89871 | 0.08989 | 0.58680 | False | 1.01e-04 | 0.58646 | False | 2.20e-04 | 0.58618 | False | 1.76e-04 | 0.58598 | False | 6.49e-05 | 0.58201 | False |
| black shell | 0.6500 | isco | 3.69526 | 0.09518 | 0.63576 | False | 1.75e-04 | 0.63554 | False | 1.83e-04 | 0.63536 | False | 1.57e-04 | 0.63494 | False | 2.53e-04 | 0.62921 | False |
| black shell | 0.7000 | isco | 3.48174 | 0.10145 | 0.68460 | False | 1.57e-04 | 0.68436 | False | 2.02e-04 | 0.68406 | False | 2.61e-04 | 0.68363 | False | 2.52e-04 | 0.67863 | False |
| black shell | 0.7500 | isco | 3.25508 | 0.10906 | 0.73463 | False | 2.07e-04 | 0.73436 | False | 2.54e-04 | 0.73414 | False | 9.09e-05 | 0.73351 | False | 2.48e-04 | 0.72800 | False |
| black shell | 0.8000 | isco | 3.01057 | 0.11865 | 0.78490 | False | 2.26e-04 | 0.78463 | False | 2.66e-04 | 0.78430 | False | 4.13e-04 | 0.78388 | False | 2.62e-04 | 0.77836 | False |
| black shell | 0.8500 | isco | 2.74026 | 0.13139 | 0.83609 | False | 2.51e-04 | 0.83582 | False | 2.96e-04 | 0.83541 | False | 3.16e-04 | 0.83488 | False | 5.49e-04 | 0.82926 | False |
| black shell | 0.8600 | isco | 2.68196 | 0.13450 | 0.84610 | False | 2.30e-04 | 0.84583 | False | 2.76e-04 | 0.84541 | False | 3.88e-04 | 0.84494 | False | 3.81e-04 | 0.83983 | False |
| black shell | 0.8700 | isco | 2.62187 | 0.13787 | 0.85651 | False | 2.33e-04 | 0.85622 | False | 2.77e-04 | 0.85584 | False | 3.32e-04 | 0.85516 | False | 5.43e-04 | 0.85030 | False |
| black shell | 0.8800 | isco | 2.55978 | 0.14152 | 0.86706 | False | 2.42e-04 | 0.86679 | False | 2.87e-04 | 0.86641 | False | 4.06e-04 | 0.86579 | False | 5.53e-04 | 0.86086 | False |
| black shell | 0.8900 | isco | 2.49541 | 0.14552 | 0.87739 | False | 2.28e-04 | 0.87714 | False | 2.73e-04 | 0.87676 | False | 3.88e-04 | 0.87619 | False | 6.43e-04 | 0.87121 | False |
| black shell | 0.9000 | isco | 2.42843 | 0.14993 | 0.88804 | False | 2.32e-04 | 0.88778 | False | 2.76e-04 | 0.88742 | False | 3.32e-04 | 0.88684 | False | 6.44e-04 | 0.88227 | False |
| black shell | 0.9100 | isco | 2.35841 | 0.15482 | 0.89859 | False | 2.24e-04 | 0.89835 | False | 2.68e-04 | 0.89802 | False | 3.24e-04 | 0.89747 | False | 5.66e-04 | 0.89278 | False |
| black shell | 0.9200 | isco | 2.28480 | 0.16032 | 0.90948 | False | 2.29e-04 | 0.90925 | False | 2.72e-04 | 0.90892 | False | 3.29e-04 | 0.90838 | False | 5.09e-04 | 0.90394 | False |
| black shell | 0.9300 | isco | 2.20687 | 0.16658 | 0.92014 | False | 2.10e-04 | 0.91992 | False | 2.53e-04 | 0.91962 | False | 3.08e-04 | 0.91912 | False | 5.27e-04 | 0.91520 | False |
| black shell | 0.9400 | isco | 2.12360 | 0.17383 | 0.93130 | False | 2.19e-04 | 0.93110 | False | 2.59e-04 | 0.93082 | False | 3.13e-04 | 0.93035 | False | 4.51e-04 | 0.92673 | False |
| black shell | 0.9500 | isco | 2.03350 | 0.18241 | 0.94218 | False | 1.92e-04 | 0.94199 | False | 2.29e-04 | 0.94173 | False | 2.79e-04 | 0.94129 | False | 4.22e-04 | 0.93833 | False |
| black shell | 0.9653 | isco | 1.87670 | 0.19953 | 0.95933 | False | 1.61e-04 | 0.95920 | False | 1.92e-04 | 0.95900 | False | 2.35e-04 | 0.95868 | False | 2.97e-04 | 0.95588 | False |
| black shell | 0.9796 | isco | 1.69386 | 0.22403 | 0.97593 | False | 1.26e-04 | 0.97584 | False | 1.48e-04 | 0.97571 | False | 1.74e-04 | 0.97548 | False | 2.13e-04 | 0.97372 | False |
| black shell | 0.9880 | isco | 1.55421 | 0.24721 | 0.98560 | False | 7.92e-05 | 0.98554 | False | 9.11e-05 | 0.98546 | False | 1.06e-04 | 0.98531 | False | 1.25e-04 | 0.98419 | False |
| black shell | 0.9942 | isco | 1.40957 | 0.27690 | 0.99301 | False | 4.05e-05 | 0.99299 | False | 4.46e-05 | 0.99295 | False | 4.88e-05 | 0.99289 | False | 4.97e-05 | 0.99233 | False |

## Iron line at every shell, both screens (the figure draws the 640x384 values for chi < 0.99)

| chi | a_Fe 320x192 | chi - a_Fe 320x192 | a_Fe 640x384 | chi - a_Fe 640x384 |
|---|---|---|---|---|
| 0.1000 | 0.09968 | 0.00032 | 0.10000 | -0.00000 |
| 0.1600 | 0.15990 | 0.00010 | 0.15822 | 0.00178 |
| 0.2000 | 0.19683 | 0.00317 | 0.19914 | 0.00086 |
| 0.2400 | 0.23758 | 0.00242 | 0.23650 | 0.00350 |
| 0.3000 | 0.29533 | 0.00467 | 0.29480 | 0.00520 |
| 0.3500 | 0.34311 | 0.00689 | 0.34165 | 0.00835 |
| 0.4000 | 0.39350 | 0.00650 | 0.39110 | 0.00890 |
| 0.4500 | 0.43825 | 0.01175 | 0.43855 | 0.01145 |
| 0.5000 | 0.48588 | 0.01412 | 0.48638 | 0.01362 |
| 0.5500 | 0.53537 | 0.01463 | 0.53463 | 0.01537 |
| 0.6000 | 0.58517 | 0.01483 | 0.58201 | 0.01799 |
| 0.6500 | 0.63181 | 0.01819 | 0.62921 | 0.02079 |
| 0.7000 | 0.67901 | 0.02099 | 0.67863 | 0.02137 |
| 0.7500 | 0.72849 | 0.02151 | 0.72800 | 0.02200 |
| 0.8000 | 0.77937 | 0.02063 | 0.77836 | 0.02164 |
| 0.8500 | 0.83046 | 0.01954 | 0.82926 | 0.02074 |
| 0.8600 | 0.84098 | 0.01902 | 0.83983 | 0.02017 |
| 0.8700 | 0.85075 | 0.01925 | 0.85030 | 0.01970 |
| 0.8800 | 0.86127 | 0.01873 | 0.86086 | 0.01914 |
| 0.8900 | 0.87151 | 0.01849 | 0.87121 | 0.01879 |
| 0.9000 | 0.88267 | 0.01733 | 0.88227 | 0.01773 |
| 0.9100 | 0.89367 | 0.01633 | 0.89278 | 0.01722 |
| 0.9200 | 0.90412 | 0.01588 | 0.90394 | 0.01606 |
| 0.9300 | 0.91555 | 0.01445 | 0.91520 | 0.01480 |
| 0.9400 | 0.92694 | 0.01306 | 0.92673 | 0.01327 |
| 0.9500 | 0.93853 | 0.01147 | 0.93833 | 0.01167 |
| 0.9653 | 0.95596 | 0.00934 | 0.95588 | 0.00942 |
| 0.9796 | 0.97369 | 0.00596 | 0.97372 | 0.00592 |
| 0.9880 | 0.98402 | 0.00396 | 0.98419 | 0.00380 |
| 0.9942 | 0.99228 | 0.00194 | 0.99233 | 0.00189 |
