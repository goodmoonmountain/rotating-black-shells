"""THERMAL BRANCH copy of docs/figures/shared/fig_plunge.py (data tidal_ads/results/plunge/, twin a* = 0.5832).
paper Fig. fig:plunge, panel (a): light curve of a hot spot plunging from the ISCO, black shell chi = 0.6 (solid) and its Kerr twin
a* = 0.636 (dashed, lighter), i = 20 deg, by image order n (colour, plasma) with the totals in black/grey. Pink line: the
moment the observer sees the spot reach the shell's surface. Single column, printed size.
Data: raytracing/results/plunge/plunge_psfig_chi0.60.csv (written by raytracing/plunge_ps_fig.py; point-source lensing,
plunge_pointsource.py), converged to ~0.05 dex down to 1e-6 of the orbital flux.

    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/fig_plunge.py
"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../docs/figures/shared'))
import plotstyle as S
S.HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'electromagnetic')   # outputs -> tidal_ads/figures/electromagnetic/
import matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

S.setup()
CHI = float(sys.argv[sys.argv.index('--chi') + 1]) if '--chi' in sys.argv else 0.6
TWIN, FLOOR = {0.6: 0.5832, 0.9: 0.8832}[CHI], 1e-6; SUF = '' if CHI == 0.6 else f'_chi{CHI:g}'     # thermal row; twin = same prograde ISCO M Omega (tidal_ads/raytracing/plunge_thermal.py)
L = [l for l in open(os.path.join(S.REPO, f'tidal_ads/results/plunge/plunge_psfig_chi{CHI:.2f}.csv')) if not l.startswith('#')]
names = L[0].strip().split(','); d = np.array([[float(x) for x in l.split(',')] for l in L[1:]]); T = d[:, 0]
col = lambda n: d[:, names.index(n)]
T_abs = T[np.where(col('shell order 0') > 0)[0][-1]]                    # last direct light of the shell's spot

PS = [mpl.colormaps['plasma'](q) for q in (0.25, 0.42, 0.57, 0.70, 0.81, 0.92)]   # image orders n = 0..5
light = lambda c, f=0.45: tuple(np.array(mpl.colors.to_rgb(c)) * (1 - f) + f)     # Kerr: lighter tint
KD, KT = (0, (2.2, 1.8)), (0, (4, 2.5)); PINK = '#ff1f8e'
clip = lambda F: np.maximum(F, FLOOR / 10)                                          # cliffs run off the bottom

fig, a = plt.subplots(figsize=(S.COL, 2.75))
for n in range(5, -1, -1):
    a.semilogy(T, clip(col(f'Kerr order {n}')), color=light(PS[n]), ls=KD, lw=0.8 if n == 0 else 0.55)
a.semilogy(T, clip(col(f'Kerr twin a*={TWIN:g}')), color='0.45', ls=KT, lw=1.4)
for n in range(5, -1, -1):
    a.semilogy(T, clip(col(f'shell order {n}')), color=PS[n], lw=0.95 if n == 0 else 0.7)
a.semilogy(T, clip(col(f'black shell chi={CHI:g}')), color='k', lw=1.4)
a.axvline(T_abs, color=PINK, lw=0.8)
a.text(T_abs + 1.2, 3.7, 'spot reaches\nthe surface', color=PINK, fontsize=6.5, va='top', ha='left')   # right of the line: clear of the curves

# labels on the curves
box = dict(boxstyle='round,pad=0.1', fc='w', ec='none', alpha=0.9)
def lab(t, y, s, c, ha='center'):
    a.text(t, y, s, color=c, fontsize=6.5, ha=ha, va='center', bbox=box, zorder=6)
at = lambda t: int(np.argmin(np.abs(T - t)))
def peak(n, t0, t1):
    w = (T > t0) & (T < t1); return np.where(w)[0][np.argmax(col(f'shell order {n}')[w])]
if CHI == 0.6:
    for n in (1, 2, 3):
        lab(T[at(-52)], col(f'shell order {n}')[at(-52)], f'$n={n}$', PS[n])
    k4 = peak(4, -50, -35); lab(T[k4], col('shell order 4')[k4], '$n=4$', PS[4])
    k5 = peak(5, -32, -12); lab(T[k5], col('shell order 5')[k5] * 2.2, '$n=5$', PS[5])   # thermal: n = 5 < 1e-6 at T = -52
    kt = at(-40)
else:                                                  # chi = 0.9: orbit period 29 M, labels in the first trough
    lab(T[at(-45)], col('shell order 1')[at(-45)], '$n=1$', PS[1])
    for n in (2, 3, 4):
        lab(T[at(-56)], col(f'shell order {n}')[at(-56)], f'$n={n}$', PS[n])
    k5 = peak(5, -50, -35); lab(T[k5] + 4, col('shell order 5')[k5] * 0.4, '$n=5$', PS[5])
    kt = None                                          # 'total' in the empty space above the trough between the first two peaks
k0 = at(15.5); lab(T[k0], np.sqrt(col('shell order 0')[k0] * col('Kerr order 0')[k0]), '$n=0$', PS[0])
if kt is None: a.text(-37, 2.6, 'total', color='k', fontsize=6.5, ha='center', va='center')
else: a.text(T[kt], col(f'black shell chi={CHI:g}')[kt] * 2.3, 'total', color='k', fontsize=6.5, ha='center', va='center')

a.set_xlim(-60, 90); a.set_ylim(FLOOR, 4)
fig.text(0.005, 0.985, '(a)', fontsize=8, va='top')                   # panel (a) of the combined figure* fig:plunge
a.set_xlabel(r'observer time $T$ [$M$]'); a.set_ylabel('flux / ISCO-orbit mean')
hs = [Line2D([], [], color='k', lw=1.4, label=rf'black shell $\chi={CHI:g}$'),
      Line2D([], [], color='0.45', ls=KT, lw=1.4, label=rf'Kerr twin $a_*={TWIN:g}$')]
a.legend(handles=hs, loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=6.5, handlelength=2.2, borderaxespad=0.2)
fig.subplots_adjust(left=0.165, right=0.985, top=S.PLUNGE_TOP, bottom=S.PLUNGE_BOT)   # aligned with panel (b)
S.save(fig, 'plunge' + SUF)
