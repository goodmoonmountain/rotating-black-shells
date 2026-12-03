"""Onset inclination of the limb arc at the maximum spin, i_onset(chi_max = 0.938).

Backs: the earlier draft, the onset value at chi_max (40.90 deg, Fig. fig:onset, docs/figures/shared/fig_onset.py, which only prints
it). No solution was traced at chi_max; as in fig_onset.py the value is a monotone cubic (PCHIP) interpolation through
(chi_crit, 90 deg) and the main-resolution onsets (family 56x32 for chi <= 0.90, limit 88x44 for 0.95 <= chi <= 0.9904),
read here from results/limb_onset_summary.txt (fig_onset.py has the same numbers typed in) and chi_crit from
results/light_rings.txt. Also printed: the linear interpolation between the bracketing spins 0.90 and 0.952, and PCHIP
with the other resolution's onsets (48x28, 72x36) in place of the main ones, as a spread.

    source ~/.venvs/blackshell/bin/activate && python3 onset_at_chimax.py     (from raytracing/; < 1 s)
    -> results/onset_at_chimax.txt
"""
import os, re, numpy as np
from scipy.interpolate import PchipInterpolator
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
CHI_MAX = 0.938

rows = []
for line in open(os.path.join(RES, 'limb_onset_summary.txt')).read().splitlines()[1:]:
    p = line.split()
    rows.append((p[0], p[1], float(p[2]), float(p[3])))
chi_crit = float(re.search(r"\('family', 56, 32\).*chi_crit = ([0-9.]+)", open(os.path.join(RES, 'light_rings.txt')).read()).group(1))
main = [(c, i) for k, g, c, i in rows if (k, g) in (('family', '56x32'), ('limit', '88x44')) and c <= 0.991]
alt = dict(main)
for k, g, c, i in rows:                                # other resolution where available (nearest spin)
    if (k, g) in (('family', '48x28'), ('limit', '72x36')):
        cm = min(alt, key=lambda q: abs(q - c)); alt[cm] = i


def pchip(pts):
    c = np.r_[chi_crit, [p[0] for p in pts]]; i = np.r_[90.0, [p[1] for p in pts]]
    return float(PchipInterpolator(c, i)(CHI_MAX))


v = pchip(main); va = pchip(sorted(alt.items()))
lo = max(p for p in main if p[0] < CHI_MAX); hi = min(p for p in main if p[0] > CHI_MAX)
lin = lo[1] + (hi[1] - lo[1]) * (CHI_MAX - lo[0]) / (hi[0] - lo[0])
out = [f"i_onset at chi_max = {CHI_MAX} (onset_at_chimax.py; inputs results/limb_onset_summary.txt, chi_crit = {chi_crit} from light_rings.txt)",
       "points used (chi, i_onset deg): " + ", ".join(f"({c:.6f}, {i:.3f})" for c, i in main),
       f"PCHIP (as docs/figures/shared/fig_onset.py)          : i_onset = {v:.2f} deg",
       f"PCHIP with the 48x28 / 72x36 onsets where available: i_onset = {va:.2f} deg",
       f"linear between chi = {lo[0]:.3f} and {hi[0]:.6f}         : i_onset = {lin:.2f} deg",
       "paper: 40.90 deg (quoted as about 41 deg)"]
open(os.path.join(RES, 'onset_at_chimax.txt'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
