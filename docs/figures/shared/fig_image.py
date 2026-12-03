"""paper Fig. fig:image: image structure of the black shell at chi = 0.9 seen at 60 deg, against Kerr with the same M, J.
Data: raytracing/results/shell_bands_chi0.9_i60_56_32.pkl (run_shell_bands.py), as in raytracing/plot_shell_bands.py.
    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/fig_image.py
(a) the screen: inner shadow (filled), first lensed band n = 1 (shaded), critical curve; shell solid, Kerr dashed;
    the limb arc of the shell (critical curve bounded by the surface, no photon ring) in orange; the two support points of a
    horizontal baseline (extremes of alpha on the shell's critical curve) and the projected diameter d(varphi=0), which
    used to be the separate fig:vlbiscreen (fig_vlbiscreen.py).
(b) rho_shell - rho_Kerr against the screen angle phi for the inner shadow, the edges of band n = 1 and the critical curve.
"""
import os, sys, pickle, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import plotstyle as S
sys.path.insert(0, os.path.join(S.REPO, 'raytracing'))
from bands import resample_periodic

r = pickle.load(open(os.path.join(S.REPO, 'raytracing', 'results', 'shell_bands_chi0.9_i60_56_32.pkl'), 'rb'))
phi = r['phi']; sh, ke = r['shell'], r['kerr']
limb = np.array(sh['limb'], bool)
lo, hi = np.degrees(phi[limb]).min() - 2.5, np.degrees(phi[limb]).max() + 2.5   # 145-215 deg


def smooth(rho, n=1024):
    p, s = resample_periodic(phi, np.asarray(rho, float), n)
    return np.append(p, p[0] + 2 * np.pi), np.append(s, s[0])


def xy(p, s):
    return s * np.cos(p), s * np.sin(p)


S.setup()
fig = plt.figure(figsize=(S.COL, 4.3))
a = fig.add_axes([0.15, 0.405, 0.82, 0.585])
b = fig.add_axes([0.15, 0.08, 0.82, 0.25])

C_SH, C_B1, C_CR = S.INK, S.BLUE, S.INK
for R, ls, lw, al in ((ke, '--', 0.8, 0), (sh, '-', 1.1, 1)):
    p, s0 = smooth(R['inner'][0]); _, s1i = smooth(R['inner'][1]); _, s1o = smooth(R['outer'][1]); _, sc = smooth(R['rho_c'])
    if al:
        x, y = xy(p, s0); a.fill(x, y, color='#2b2b2b', lw=0, zorder=1)
        xo, yo = xy(p, s1o); xi, yi = xy(p, s1i)
        a.fill(np.r_[xo, xi[::-1]], np.r_[yo, yi[::-1]], color=S.LIGHTBLUE, alpha=0.4, lw=0, zorder=0)
    a.plot(*xy(p, s0), ls=ls, color='#2b2b2b' if not al else S.INK, lw=lw, zorder=3, dashes=(3, 2) if ls == '--' else ())
    for s_ in (s1i, s1o):
        a.plot(*xy(p, s_), ls=ls, color=C_B1, lw=lw * 0.9, zorder=3, dashes=(3, 2) if ls == '--' else ())
    a.plot(*xy(p, sc), ls=ls, color=S.RED if al else S.RED, lw=lw, zorder=4, dashes=(3, 2) if ls == '--' else ())
# limb arc of the shell, on the raw samples (no photon ring there)
pl = np.radians(np.linspace(lo, hi, 200)); _, sc = smooth(sh['rho_c'], 4096)
pp = np.linspace(0, 2 * np.pi, 4096 + 1)
a.plot(*xy(pl, np.interp(pl, pp, sc)), color=S.ORANGE, lw=2.6, solid_capstyle='butt', zorder=5)
a.set_aspect('equal'); a.set_xlim(-6.6, 8.9); a.set_ylim(-8.6, 7.7)
a.set_xlabel(r'$\alpha/M$', labelpad=1); a.set_ylabel(r'$\beta/M$')
a.text(0.6, 0.15, 'inner\nshadow', color='white', fontsize=7, ha='center', va='center', zorder=6)
a.annotate('surface arc' if S.PURE else 'limb arc', (-2.75, 1.6), (-6.1, 4.6), color=S.ORANGE, fontsize=7, ha='left',
           arrowprops=dict(arrowstyle='-', color=S.ORANGE, lw=0.6))
_, scc = smooth(sh['rho_c'], 4096); pcc = np.linspace(0, 2 * np.pi, 4096 + 1)
p30 = np.radians(32); r30 = np.interp(p30, pcc, scc)
a.annotate('critical\ncurve', (r30 * np.cos(p30), r30 * np.sin(p30)), (6.75, 4.6), color=S.RED, fontsize=7, ha='left',
           va='center', linespacing=0.95, arrowprops=dict(arrowstyle='-', color=S.RED, lw=0.6))
# projected diameter for a horizontal baseline (formerly fig:vlbiscreen): the two support points of the shell's critical
# curve, the extremes of alpha, and their separation d(varphi=0)
xc, yc = scc * np.cos(pcc), scc * np.sin(pcc); kmx, kmn = np.argmax(xc), np.argmin(xc); y0 = 6.45
for k in (kmx, kmn):
    a.plot([xc[k]] * 2, [yc[k], y0], c=S.MUTED, lw=0.5, ls=':', zorder=6)
    a.plot(xc[k], yc[k], 'o', ms=3.6, mfc='white', mec=S.INK, mew=0.9, zorder=7)
a.annotate('', (xc[kmx], y0), (xc[kmn], y0), arrowprops=dict(arrowstyle='<->', lw=0.7, color=S.INK2, shrinkA=0, shrinkB=0))
a.text(0.5 * (xc[kmx] + xc[kmn]), y0 + 0.2, r'$d(\varphi=0)$', ha='center', va='bottom', fontsize=7)
a.annotate(r'lensing band $n=1$', (4.2, -6.3), (4.0, -7.7), color=C_B1, fontsize=7, ha='left', va='center',
           arrowprops=dict(arrowstyle='-', color=C_B1, lw=0.6))
from matplotlib.lines import Line2D as L
a.legend(handles=[L([], [], color=S.INK, lw=1.1, label=S.SHELL + r', $\chi=0.9$, $i=60^\circ$'),
                  L([], [], color=S.INK, lw=0.8, ls='--', dashes=(3, 2), label=r'Kerr, same $M$, $J$')],
         loc='lower left', fontsize=7, handlelength=1.8, bbox_to_anchor=(0.0, 0.0))
S.panel_label(a, '(a)')

# (b) differences
deg = np.degrees(phi)
b.axvspan(lo, hi, color=S.ORANGE, alpha=0.15, lw=0)
b.axhline(0, color=S.MUTED, lw=0.5)
for key, n, col, ls, lab in ((('inner', 0), 0, S.INK, '-', 'inner shadow'),
                             (('inner', 1), 1, C_B1, '-', r'band $n=1$, inner'),
                             (('outer', 1), 1, C_B1, ':', r'band $n=1$, outer'),
                             (('rho_c', None), None, S.RED, '-', 'critical curve')):
    if key[0] == 'rho_c':
        d = np.asarray(sh['rho_c']) - np.asarray(ke['rho_c'])
    else:
        d = np.asarray(sh[key[0]][key[1]]) - np.asarray(ke[key[0]][key[1]])
    p, s = smooth(d)
    b.plot(np.degrees(p), s, color=col, ls=ls, lw=1.0, label=lab)
for x_, y_, t, c in ((60, 0.118, 'inner shadow', S.INK), (292, 0.128, r'$n=1$ inner', S.BLUE),
                     (250, -0.25, 'critical curve', S.RED), (300, -0.04, r'$n=1$ outer (dotted)', S.BLUE)):
    b.text(x_, y_, t, color=c, fontsize=6.5, ha='center', va='center')
b.set_xlim(0, 360); b.set_xticks(range(0, 361, 60))
b.set_xlabel(r'screen angle $\phi$ (deg)', labelpad=1); b.set_ylabel(r'$\rho_{\rm shell}-\rho_{\rm Kerr}$ $(M)$')
b.text(180, 0.14, 'surface arc' if S.PURE else 'limb arc', color=S.ORANGE, fontsize=6.5, ha='center', va='center')
b.set_ylim(-0.32, 0.18)
S.panel_label(b, '(b)', y=0.12, x=0.02)
S.save(fig, 'fig_image')
