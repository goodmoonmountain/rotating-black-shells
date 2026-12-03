"""Electromagnetic paper, Fig. fig:fit27 (and Fig. fig:pure-fit27): the Kerr spin a continuum fit (and an iron-line fit) infers from a black shell, against its spin.

1 - a* (log) vs chi, continuum fitting at i = 27.5, 47, 60 deg over the band 0.25-6 times the spectral peak, and the
iron line (emissivity r^-3) at 27.5 deg (not in the PURE_ADS=1 copy for App. G). Data (no recomputation): raytracing/results/disk/fit_160x96_i<inc>.txt, written by
raytracing/fit_disk.py. ">0.99990" = fit at the edge of the Kerr grid (triangles).
    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/fig_fit27.py   -> docs/figures/shared/fit27.pdf
"""
import os, sys, re
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D as L
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plotstyle as S

D = os.path.join(S.REPO, 'raytracing', 'results', 'disk')
INC = {'27.5': S.BLUE, '47': S.GREEN, '60': S.PURPLE}


def read(inc):
    rows = []
    for ln in open(os.path.join(D, f'fit_160x96_i{inc}.txt')):
        m = re.match(r'\s*(0\.\d+)\s+(isco|surface)\s+[\d.]+\s+[\d.]+\s+[\d.]+\s*\|\s*(>?)([\d.]+)\s+\S+\s+\S+\s*\|\s*>?[\d.]+\s+\S+\s*\|\s*(>?)([\d.]+)', ln)
        if m:
            rows.append((float(m[1]), m[2], m[3] == '>', float(m[4]), m[5] == '>', float(m[6])))
    return rows


S.setup()
fig, ax = plt.subplots(figsize=(S.COL, 2.55))
fig.subplots_adjust(left=0.145, right=0.87, top=0.975, bottom=0.15)
ax.axvspan(S.CHI_2, S.CHI_MAX, color=S.BAND, lw=0, zorder=0)
xx = np.linspace(0.68, S.CHI_MAX, 50)
ax.plot(xx, 1 - xx, ':', c=S.INK2, lw=0.8)
ax.text(0.80, 1 - 0.80, r'$a_*=\chi$', color=S.INK2, fontsize=7, rotation=-14, ha='center', va='bottom')
ax.axhline(1 - 0.9985, c=S.INK2, lw=0.6, ls='--')
ax.text(0.705, (1 - 0.9985) * 1.15, r'Cyg X-1: $a_*>0.9985$', color=S.INK2, fontsize=7, va='bottom')
for inc, col in INC.items():
    r = read(inc)
    for br in ('isco', 'surface'):
        q = [x for x in r if x[1] == br]
        c = np.array([x[0] for x in q]); a = np.array([x[3] for x in q]); pg = np.array([x[2] for x in q])
        ax.plot(c[~pg], 1 - a[~pg], '-o', c=col, lw=1.1, ms=2.2, mew=0)
        if pg.any():
            ax.plot(c[pg], 1 - a[pg], 'v', c=col, ms=4, mfc='white', mew=0.9)
            ax.plot([c[~pg][-1], c[pg][0]], [1 - a[~pg][-1], 1 - a[pg][0]], ':', c=col, lw=0.8)
    if inc == '27.5' and not S.PURE:               # iron line (not in the App. G copy, which shows the continuum alone)
        for br in ('isco', 'surface'):
            q = [x for x in r if x[1] == br]
            ax.plot([x[0] for x in q], [1 - x[5] for x in q], '--', c=col, lw=1.0)
        fi = [x for x in r if x[1] == 'isco'][-1]; fs = [x for x in r if x[1] == 'surface'][0]
        ax.plot([fi[0], fs[0]], [1 - fi[5], 1 - fs[5]], ':', c=col, lw=0.8)
    # dotted connector across the jump
    ci = [x for x in r if x[1] == 'isco'][-1]; cs = [x for x in r if x[1] == 'surface'][0]
    ax.plot([ci[0], cs[0]], [1 - ci[3], 1 - cs[3]], ':', c=col, lw=0.8)
ax.set_yscale('log'); ax.set_ylim(7e-5, 1)
ax.set_xlim(0.70, 0.945)
ax.axvline(S.CHI_MAX, c=S.INK2, lw=0.6)
ax.text(S.CHI_2 - 0.004, 0.5, r'$\chi_2$', ha='right', va='center', fontsize=7, color=S.INK2)
ax.text(S.CHI_MAX - 0.003, 0.5, r'$\chi_{\max}$', ha='right', va='center', fontsize=7, color=S.INK2)
ax.set_xlabel(('pure-AdS-shell' if S.PURE else 'black-shell') + r' spin $\chi$', labelpad=1)
ax.set_ylabel(r'$1-a_*$ inferred by a Kerr fit')
h = [L([], [], c=col, lw=1.1, marker='o', ms=2.2, mew=0, label=rf'continuum, $i={inc}^\circ$') for inc, col in INC.items()]
if not S.PURE:
    h.append(L([], [], c=INC['27.5'], lw=1.0, ls='--', label=r'iron line, $i=27.5^\circ$'))
ax.legend(handles=h, loc='lower left', fontsize=7, bbox_to_anchor=(0.0, 0.0))
ax.tick_params(axis='y', which='both', right=False)
t = ax.twinx(); t.set_yscale('log'); t.set_ylim(ax.get_ylim())
t.set_yticks([1e-1, 1e-2, 1e-3, 1e-4]); t.set_yticklabels(['0.9', '0.99', '0.999', '0.9999'])
t.minorticks_off(); t.tick_params(axis='y', labelsize=7, colors=S.INK2)
t.set_ylabel(r'$a_*$', color=S.INK2, labelpad=1)
S.save(fig, 'fit27')
