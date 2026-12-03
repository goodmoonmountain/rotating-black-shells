"""paper appendix Fig. fig:spectra: thermal disk spectra and iron-line profiles of black shells and of the Kerr disks that
continuum fitting confuses them with, at i = 27.5 deg (dimensionless units of raytracing/fit_disk.py).

Black shells chi = 0.85, 0.882 (ISCO branch), 0.883, 0.938 (surface branch), solid; Kerr disks at the grid spin nearest to the
continuum-fit twin of each (0.90, 0.92, 0.95, 0.997), dashed, same colour; all at the same accretion rate. Shell spectra and
lines from raytracing/results/disk/fit_160x96_i27.5.pkl (written by fit_disk.py); Kerr ones recomputed from the Kerr disk
pickles with fit_disk.thermal / fit_disk.line (a few seconds).
    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/fig_spectra.py   -> docs/figures/shared/spectra.pdf
"""
import os, sys, pickle
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D as L
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plotstyle as S
sys.path.insert(0, os.path.join(S.REPO, 'raytracing'))
import fit_disk as FD

D = os.path.join(S.REPO, 'raytracing', 'results', 'disk')
rows = pickle.load(open(os.path.join(D, 'fit_160x96_i27.5.pkl'), 'rb'))['rows']
PAIRS = [(0.85, 0.90, S.BLUE), (0.882, 0.92, S.GREEN), (0.883, 0.95, S.ORANGE), (0.938, 0.997, S.RED)]


def shell(chi):
    return min(rows, key=lambda r: abs(r['chi'] - chi))


def kerr(a):
    c = pickle.load(open(os.path.join(D, f'kerr_a{a:.5f}_i27.5_160x96.pkl'), 'rb'))
    return FD.thermal(c), FD.line(c)


S.setup()
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
H = 6.40
fig = plt.figure(figsize=(S.COL, H))
def ax_at(y0, h):                                   # inches from the bottom
    return fig.add_axes([0.16, y0 / H, 0.81, h / H])
a3 = ax_at(0.36, 0.72); a2 = ax_at(1.08, 1.30); ai = ax_at(2.84, 0.62); a0 = ax_at(3.84, 0.72); a1 = ax_at(4.88, 1.44)
E, EC = FD.E, FD.EC
peak = 0
for chi, ak, col in PAIRS:
    r = shell(chi); SK, LK = kerr(ak)
    a1.loglog(E, E * r['S'], c=col, lw=1.1)
    a1.loglog(E, E * SK, c=col, lw=0.9, ls='--')
    a0.plot(np.log(r['band']), 100 * r['resid'], c=col, lw=1.1)
    ls, lk = r['L'] / r['L'].max(), LK / LK.max()
    a2.plot(EC, ls, c=col, lw=1.1)
    a2.plot(EC, lk, c=col, lw=0.9, ls='--')
    k = np.ones(7) / 7
    a3.plot(EC, 100 * np.convolve(ls - lk, k, mode='same'), c=col, lw=1.0)
    peak = max(peak, np.max(E * r['S']))
    print(f"chi={r['chi']:.4f} {r['edge']}: continuum a*={r['a_th']:.4f} rms {r['rms_th']:.1e} max|res| {np.max(np.abs(r['resid'])):.1e}, "
          f"line a*={r['a_fe']:.4f}; Kerr shown a={ak}; max line diff {np.max(np.abs(ls-lk)):.3f}")
a1.set_xlim(0.05, 6); a1.set_ylim(3e-3 * peak, 1.5 * peak)
a1.set_ylabel(r'$E\,\Phi(E)$, same $\dot M$')
a1.set_xlabel(r'$E$ (units of the flux temperature)', labelpad=1)
S.panel_label(a1, '(a) thermal spectrum', x=0.97, y=0.95, ha='right')   # top right: the peak is top left
a0.axhline(0, c=S.MUTED, lw=0.5)
tk = [0.25, 0.5, 1, 2, 4, 6]
a0.set_xlim(np.log(0.25), np.log(6)); a0.set_ylim(-0.6, 0.6)
a0.xaxis.set_major_locator(FixedLocator(np.log(tk))); a0.xaxis.set_major_formatter(FixedFormatter([str(t) for t in tk]))
a0.xaxis.set_minor_locator(NullLocator())
a0.set_xlabel(r'$E/E_{\rm peak}$ (fit band)', labelpad=1)
a0.set_ylabel(r'resid. [%]')
S.panel_label(a0, r'best Kerr fit: $\ln(\Phi_{\rm shell}/\Phi_{\rm Kerr})$', x=0.03, y=0.93, fontsize=7)
a2.set_xlim(0.25, 1.1); a2.set_ylim(0, 1.05); a2.tick_params(labelbottom=False)
a2.set_ylabel('line flux (peak = 1)')
S.panel_label(a2, r'(b) iron line, emissivity $\propto r_{\rm BL}^{-3}$', x=0.03, y=0.95)
a3.axhline(0, c=S.MUTED, lw=0.5); a3.set_xlim(0.25, 1.1)
a3.set_xlabel(r'$E/E_{\rm line}$ (both panels)', labelpad=1); a3.set_ylabel('shell$-$Kerr\n[%]', linespacing=1.0)
h = [L([], [], c=col, lw=1.1, label=(fr'$\chi={chi}$' + (' (ISCO)' if chi <= 0.882 else ' (surface)'))) for chi, ak, col in PAIRS]
h2 = [L([], [], c=col, lw=0.9, ls='--', label=fr'$a_*={ak}$') for chi, ak, col in PAIRS]
leg1 = a1.legend(handles=h, loc='lower left', bbox_to_anchor=(0.0, 0.0), fontsize=6.8, title=S.SHELL, title_fontsize=6.8)
a1.add_artist(leg1)
a1.legend(handles=h2, loc='lower right', fontsize=6.8, title='Kerr (dashed)', title_fontsize=6.8)

# inset: peak energy of E Phi along the spin grid -- the abrupt hardening at chi_2
def epeak(r):
    x, y = np.log(E), np.log(E * r['S']); k = int(np.argmax(y))
    c2, c1, _ = np.polyfit(x[k-2:k+3], y[k-2:k+3], 2)
    return np.exp(-c1 / (2 * c2))
CHI2 = 0.8822
for br in ('isco', 'surf'):
    rr = sorted([r for r in rows if str(r['edge']).startswith(br) and r['chi'] >= 0.6], key=lambda r: r['chi'])
    ai.plot([r['chi'] for r in rr], [epeak(r) for r in rr], c=S.INK, lw=0.9, marker='o', ms=2.0)
ai.axvline(CHI2, c=S.MUTED, lw=0.6, ls=':')
for chi, ak, col in PAIRS:
    ai.plot(shell(chi)['chi'], epeak(shell(chi)), 'o', ms=4.0, c=col, zorder=5)
ai.set_xlim(0.6, 0.945); ai.set_ylim(0.18, 0.29)
ai.set_xlabel(r'$\chi$', labelpad=1); ai.set_ylabel(r'$E_{\rm peak}$')
ai.text(CHI2 - 0.004, 0.195, r'$\chi_2$', ha='right', fontsize=7, color=S.INK2)
S.panel_label(ai, r'peak energy of $E\,\Phi$ along the family', x=0.03, y=0.93, fontsize=7)
for r in rows:
    if abs(r['chi'] - 0.882) < 1e-4 or abs(r['chi'] - 0.883) < 1e-4: print('Epeak', r['chi'], epeak(r))
fig.align_ylabels([a1, a0, ai, a2, a3])
S.save(fig, 'spectra')
