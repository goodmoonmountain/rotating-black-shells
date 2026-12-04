"""Fig. 4 of the gravitational paper: how far a pulsar around Sgr A* would separate the black shell from Kerr.

Separation (kappa_shell - 1)/sigma_kappa against the spin chi of Sgr A*, for five years of weekly timing at 100 us, orbital periods
P_b = 0.1, 0.3, 0.5 yr; lines are medians and bands 16-84% over 16 orientations of the spin of Sgr A*.
One row: e = 0.8 (a, b) and e = 0.5 (c, d); full timing model ('clean'; a, c) and secular precession and the Einstein and
Shapiro amplitudes fitted freely ('agnostic', "conservative"; b, d). Before 3 Dec 2026: two panels with e = 0.5 dashed and without
bands; briefly a 2x2 grid.
Same quantity as the separation 1/sigma(A) of Fig. 3, since A scales kappa - 1. Separations scale inversely with the timing precision.
Source: gw/pulsar_forecast/results/pulsar_kappa_data.csv (plot_forecast.py; columns separation_med/p16/p84).
Here chi is the spin; no chi^2 fit statistic appears.
    source ~/.venvs/blackshell/bin/activate && python3 gw/figures/fig4_pulsar.py
-> fig4_pulsar.{pdf,png}, fig4_pulsar_data.md next to this script.
"""
import os, sys, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

T = list(csv.DictReader(open(os.path.join(REPO, 'gw', 'pulsar_forecast', 'results', 'pulsar_kappa_data.csv'))))
for t in T:
    for k in t:
        if k != 'variant': t[k] = float(t[k])
PBS = [0.1, 0.3, 0.5]; COL = {0.1: '#0d0887', 0.3: '#b12a90', 0.5: '#f89540'}   # plasma at 0, 0.4, 0.75 (short period dark; 0.3/0.5 kept far apart)
VAR = [('clean', 'full timing model'), ('agnostic', 'precession, Einstein and Shapiro terms free')]

S.setup()
plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})
fig, axr = plt.subplots(1, 4, figsize=(S.WIDE, 2.3), sharey=True, gridspec_kw=dict(wspace=0.06))
axs = np.array([[axr[0], axr[1]], [axr[2], axr[3]]])
labels = iter('abcd')
for r, e in enumerate((0.8, 0.5)):
    for c, (v, title) in enumerate(VAR):
        ax = axs[r, c]
        ax.axhspan(1e-3, 3, color=S.BAND, lw=0, zorder=0); ax.axhline(3, color=S.MUTED, lw=0.6, ls='--', zorder=1)
        for Pb in PBS:
            R = sorted([t for t in T if t['variant'] == v and t['Pb_yr'] == Pb and t['e'] == e], key=lambda t: t['chi'])
            x = np.array([t['chi'] for t in R])
            ax.fill_between(x, [t['separation_p16'] for t in R], [t['separation_p84'] for t in R], color=COL[Pb], alpha=0.18, lw=0, zorder=2)
            ax.plot(x, [t['separation_med'] for t in R], color=COL[Pb], lw=1.4, zorder=3)
        ax.set_yscale('log'); ax.set_ylim(0.15, 1e5); ax.set_xlim(0.18, 0.92)
        ax.set_title({'clean': 'full model', 'agnostic': 'conservative'}[v], fontsize=8, pad=3)
        ax.set_xlabel(r'spin $\chi$'); ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        ax.text(0.03, 0.93, f'({next(labels)})  $e={e:g}$', transform=ax.transAxes, ha='left', va='top', fontsize=8)
        ax.text(0.975, 0.04, '$<3\\sigma$', transform=ax.transAxes, ha='right', fontsize=7, color=S.INK2)
axs[1, 1].legend([Line2D([], [], color=COL[P], lw=1.4) for P in PBS], [rf'$P_b={P:g}$ yr' for P in PBS], loc='upper right',
                 fontsize=7.5, frameon=False, title='orbital period', title_fontsize=7.5)
for ax in [axr[0]]: ax.set_ylabel(r'separation, $(\kappa-1)/\sigma_\kappa$')
fig.text(0.5, 0.995, '', ha='center')
fig.subplots_adjust(left=0.07, right=0.995, top=0.91, bottom=0.17)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, f'fig4_pulsar.{ext}'), dpi=300)

md = ['# Data of fig4_pulsar.pdf (gravitational paper, Fig. 4)', '',
      'Pulsar around Sgr A*, 5 yr of weekly timing (261 TOAs) at 100 us. separation = (kappa_shell - 1)/sigma_kappa, median and 16-84% over '
      '16 spin orientations; sigma_kappa is the Fisher 1-sigma error (scales linearly with the TOA error). clean = full timing model; '
      'agnostic = secular precession (linear and quadratic in time) and Einstein and Shapiro amplitudes free. Source: '
      'gw/pulsar_forecast/results/pulsar_kappa_data.csv. chi is the spin; no chi^2 fit statistic appears.', '',
      '| variant | P_b [yr] | e | chi | kappa_shell - 1 | sigma_kappa (median) | separation median (16-84%) |', '|---|---|---|---|---|---|---|']
for t in T:
    md.append(f"| {t['variant']} | {t['Pb_yr']:g} | {t['e']:g} | {t['chi']:g} | {t['kappa_shell_minus_1']:.4f} | {t['sig_kappa_med']:.2e} | "
              f"{t['separation_med']:.3g} ({t['separation_p16']:.2g}-{t['separation_p84']:.2g}) |")
open(os.path.join(HERE, 'fig4_pulsar_data.md'), 'w').write('\n'.join(md) + '\n')
