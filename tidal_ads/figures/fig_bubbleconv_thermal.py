"""Convergence of the bubble fillings (App. B of the new paper, fig:bubbleconv): the largest squared DeTurck vector
max xi^a xi_a over the bubble at lambda = 1 against the angular resolution N_Theta, one line per spin, the radial resolution
raised with it. Runs on the final boundary data (run_bubble.py --best: boundary_best_chi*.npz from the 96x72x57 K18 rows to
0.95 and the 80x112x71 K34 row at 0.9942), static fillings (W = 0; the current-type tide leaves max xi^2 unchanged on
every grid where both were run, see the older runs bubble_chi*_{static,rot}.txt):
    chi 0.3, 0.7, 0.9, 0.95: (N_rho, N_Theta) = (12,8) (16,12) (20,16) (24,20) (28,24)
    chi 0.9942: (24,16) (32,20) (40,24) (48,28) [(56,32) deferred]
    chi 0.999 (28 Nov): (48,32) (56,40), WITH rotation (bubble_chi0.9990_*_rot_best.txt; --best --rot --ftol 3e-9 --grow 6)
launched by bubble/results/launch_best_conv.sh. Data: bubble/results/bubble_chi<chi>_<Nrho>_<NTheta>_static_best.txt (last
row before 'reached lambda = 1'). Writes tidal_ads/figures/electromagnetic/bubbleconv.{pdf,png} and bubbleconv_data.{csv,md}.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_bubbleconv_thermal.py
"""
import os, sys, glob, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.path.join(HERE, 'electromagnetic')
HDR = ['lambda', 'it', 'F', 'xi2', 'minN2', 'maxgtt', 'maxC2', 'smin_smax', 'tail', 'sec']

runs = []
for f in sorted(glob.glob(os.path.join(REPO, 'bubble', 'results', 'bubble_chi*_static_best.txt'))
               + glob.glob(os.path.join(REPO, 'bubble', 'results', 'bubble_chi0.9990_*_rot_best.txt'))):
    m = re.search(r'bubble_chi([\d.]+)_(\d+)_(\d+)_(?:static|rot)_best\.txt$', f)
    L = open(f).read().splitlines()
    if not any(l.startswith('reached lambda = 1') for l in L): continue
    row = [l for l in L if re.match(r'\s+1\.0000\s', l)][-1].split()
    runs.append(dict(chi=float(m[1]), Nr=int(m[2]), Nt=int(m[3]), **{k: float(v) for k, v in zip(HDR, row)}))
runs.sort(key=lambda r: (r['chi'], r['Nt']))

chis = sorted({r['chi'] for r in runs})
PV = dict(zip([0.3, 0.7, 0.9, 0.95, 0.9942, 0.999], [0.85, 0.68, 0.5, 0.3, 0.13, 0.0]))
S.setup()
fig, ax = plt.subplots(figsize=(S.COL, 2.4))
for c in chis:
    pts = [r for r in runs if r['chi'] == c]
    x = np.array([r['Nt'] for r in pts]); y = np.array([r['xi2'] for r in pts])
    col = matplotlib.colormaps['plasma'](PV.get(c, 0.0))
    ax.semilogy(x, y, '-o', c=col, lw=1.1, ms=3.2, mew=0)
    if c > 0.998: ax.text(35.0, np.sqrt(y[0] * y[-1]) * 3.5, rf'$\chi={c:.3g}$', color=col, fontsize=7,
                          va='bottom', ha='left')    # above its line, chi just northeast of its midpoint (as for 0.994)
    elif c > 0.99: ax.text(22.3, np.sqrt(y[x == 20][0] * y[x == 24][0]) * 2.2, rf'$\chi={c:.3g}$', color=col, fontsize=7,
                           va='bottom', ha='left')   # chi just northeast of the midpoint between the N = 20 and 24 points
    elif c == 0.95: lab95 = (x, y, col)                    # placed after the axes limits are fixed (needs the final axes geometry)
    else: ax.text(x[-1] + 0.6, y[-1], rf'$\chi={c:.3g}$', color=col, fontsize=7, va='center', ha='left')
ax.set_xlabel(r'angular resolution $N_\Theta$ (radial raised with it)'); ax.set_ylabel(r'$\max\,\xi_a\xi^a$')
ax.set_xlim(6, 42)
fig.subplots_adjust(left=0.16, right=0.97, top=0.97, bottom=0.17)   # before the pixel-based label placement
x95, y95, c95 = lab95                                       # chi = 0.95: above the 0.9 label, its '=' centred on N = 25
rend = fig.canvas.get_renderer()
wid = lambda t: ax.text(0, 0, t, fontsize=7).get_window_extent(rend).width
w_chi, w_chieq = wid(r'$\chi$'), wid(r'$\chi=$'); [t.remove() for t in ax.texts[-2:]]
x0 = ax.transData.transform((25, 1))[0] - 0.5 * (w_chi + w_chieq)          # left edge so that '=' sits on N = 25
ax.text(ax.transData.inverted().transform((x0, 0))[0], 2e-9, r'$\chi=0.95$', color=c95, fontsize=7, va='center', ha='left')
for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'bubbleconv.{ext}'), dpi=220 if ext == 'png' else None)
print('wrote', os.path.join(OUT, 'bubbleconv.pdf'))

cols = ['chi', 'N_rho', 'N_Theta', 'max_xi2', 'residual_F', 'min_N2', 'max_gtt', 'max_C2', 'smin_over_smax', 'tail', 'seconds_last_step']
rows = [[f"{r['chi']:g}", str(r['Nr']), str(r['Nt']), f"{r['xi2']:.2e}", f"{r['F']:.1e}", f"{r['minN2']:.5f}",
         f"{r['maxgtt']:.3e}", f"{r['maxC2']:.6e}", f"{r['smin_smax']:.3e}", f"{r['tail']:.1e}", f"{r['sec']:g}"] for r in runs]
open(os.path.join(OUT, 'bubbleconv_data.csv'), 'w').write(','.join(cols) + '\n' + '\n'.join(','.join(r) for r in rows) + '\n')
open(os.path.join(OUT, 'bubbleconv_data.md'), 'w').write(
    '# Data of electromagnetic/bubbleconv.pdf: convergence of the bubble fillings\n\n'
    'chi = 0.999 rows (28 Nov): with rotation (W included), run_bubble.py --best --rot --ftol 3e-9 --grow 6.\n'
    'Static bubble fillings (W = 0) at lambda = 1 on the final boundary data (bubble/run_bubble.py --best; launched by\n'
    'bubble/results/launch_best_conv.sh). max_xi2: largest squared DeTurck vector over the bubble (drawn); residual_F: Newton residual;\n'
    'min_N2: smallest squared lapse relative to the boundary equator; max_gtt (< 0: t stays timelike); max_C2: largest Weyl invariant\n'
    '(AdS units); smin_over_smax: condition of the Jacobian; tail: size of the last spectral coefficients. Produced by\n'
    '`tidal_ads/figures/fig_bubbleconv_thermal.py`. chi is the spin, not a goodness-of-fit statistic.\n\n'
    '| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows) + '\n')
for r in runs: print(r['chi'], r['Nr'], r['Nt'], f"xi2 {r['xi2']:.1e}  C2 {r['maxC2']:.6e}  tail {r['tail']:.1e}")
