"""Figure of the electromagnetic paper: the direct fits of LMC X-1 (left) and Cyg X-1 (right, three epochs summed) with the Kerr disk
and the black-shell disk, side by side (one figure* in Sec. XI, replacing lmc_fit and cyg_fit).

Nothing is fitted or recomputed here: the two panels are drawn from the namespaces of fig_lmc_fit_thermal.py and
fig_cyg_fit_thermal.py (run with runpy, which also rewrites their single-column figures and their data tables
lmc_fit_data.{csv,md} and cyg_fit_data.{csv,md}, the full data of this figure). chi^2 is the goodness of fit, chi the spin.
(a)/(c) chi^2 profiles: Kerr against a*, black shell against chi, Kerr shifted to the chi it mimics.
(b)/(d) black shell minus shifted Kerr (Cyg: each epoch thin, the sum bold).
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_xray_fits_thermal.py
Writes tidal_ads/figures/electromagnetic/xray_fits.{pdf,png} and xray_fits_data.md (pointer to the two tables + minima)."""
import os, sys, runpy
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D as L
from matplotlib.offsetbox import TextArea, HPacker, AnchoredOffsetbox
OUT = os.path.join(HERE, 'electromagnetic')
lmc = runpy.run_path(os.path.join(HERE, 'fig_lmc_fit_thermal.py'))
cyg = runpy.run_path(os.path.join(HERE, 'fig_cyg_fit_thermal.py'))
plt.close('all')


def top(A, K, T, kspl, a_of_chi, ok, X0, X1, ak, ck, xt, ct, ylim, ylabel, arrow_y, text_y):
    mk = (K[:, 0] >= X0 - 1e-9) & (K[:, 0] <= X1 + 1e-9); mt = (T[:, 0] >= X0 - 1e-9) & (T[:, 0] <= X1 + 1e-9)
    xs = np.linspace(K[mk, 0].min(), K[mk, 0].max(), 300)
    A.plot(xs, kspl(xs), '--', color=S.INK2, lw=0.9, dashes=(3, 2))
    A.plot(K[mk, 0], K[mk, 1], 'o', color=S.INK2, ms=2.6, mfc='white', mew=0.7)
    xc = np.linspace(max(X0, T[mt & ok, 0].min()), min(X1, T[mt & ok, 0].max()), 300)
    A.plot(xc, kspl(a_of_chi(xc)), color=S.ORANGE, lw=0.9, zorder=1)
    A.plot(T[mt, 0], T[mt, 1], '-o', color=S.BLUE, lw=1.2, ms=2.6, mew=0, zorder=3)
    A.annotate('', xy=(xt, arrow_y), xytext=(ak, arrow_y), arrowprops=dict(arrowstyle='->', color=S.INK, lw=0.7, shrinkA=0, shrinkB=0))
    A.text(0.5 * (ak + xt), text_y, r'shift $\chi-a_*$', ha='center', va='top', fontsize=6.5)
    A.set_ylim(*ylim); A.set_xlim(X0, X1); A.set_ylabel(ylabel)
    A.legend([L([], [], color=S.INK2, lw=0.9, ls='--', dashes=(3, 2), marker='o', ms=2.6, mfc='white', mew=0.7),
              L([], [], color=S.BLUE, lw=1.2, marker='o', ms=2.6, mew=0), L([], [], color=S.ORANGE, lw=0.9)],
             [rf'Kerr disk, against $a_*$ (min. {ck:.1f} at {ak:.3f})', rf'black shell, against $\chi$ (min. {ct:.1f} at {xt:.3f})',
              r'Kerr, shifted to the $\chi$ it mimics'], loc='upper center', fontsize=6.5, handlelength=2.0)


def bottom_label(B, s):
    _t = lambda txt, c: TextArea(txt, textprops=dict(color=c, fontsize=8))
    B.add_artist(AnchoredOffsetbox(loc='upper left', child=HPacker(children=[_t(f'{s} ', S.INK), _t('black shell', S.BLUE), _t(' $-$ ', S.INK),
                                     _t('shifted Kerr', S.ORANGE)], align='baseline', pad=0, sep=0), pad=0.2, frameon=False,
                                   bbox_to_anchor=(0.02, 0.98), bbox_transform=B.transAxes, borderpad=0))


S.setup()
fig, ax = plt.subplots(2, 2, figsize=(S.WIDE, 3.3), sharex='col', gridspec_kw=dict(height_ratios=[1, 0.45]))
fig.subplots_adjust(left=0.075, right=0.99, top=0.93, bottom=0.12, hspace=0.07, wspace=0.2)

# LMC X-1
g = lmc; A, B = ax[:, 0]
top(A, g['K'], g['T'], g['kspl'], g['a_of_chi'], g['inK'], g['X0'], g['X1'], g['ak'], g['ck'], g['xt'], g['ct'],
    (596, 700), r'$\chi^2_{\rm fit}$ (638 dof)', g['ck'] - 4, g['ck'] - 6)
A.set_title('LMC X-1', fontsize=8, pad=3); S.panel_label(A, '(a)', x=0.03)
mt = (g['T'][:, 0] >= g['X0'] - 1e-9) & (g['T'][:, 0] <= g['X1'] + 1e-9) & g['inK']
B.axhline(0, color=S.MUTED, lw=0.5, ls=':')
B.plot(g['T'][mt, 0], (g['T'][:, 1] - g['pred'])[mt], '-o', color=S.INK, lw=1.0, ms=2.4, mew=0)
B.set_ylim(-2.5, 2.5); B.set_ylabel(r'$\Delta\chi^2_{\rm fit}$', fontsize=7.5)
B.set_xlabel(r'spin: $a_*$ for Kerr, $\chi$ for the black shell', labelpad=1); bottom_label(B, '(b)')

# Cyg X-1, three epochs summed
g = cyg; A, B = ax[:, 1]; r = g['res']['sum']; X0, X1 = g['X0'], g['X1']
(ak, ck, _), (xt, ct, _) = r['kmin'], r['tmin']; y0 = min(ck, ct); span = 560
top(A, r['K'], r['T'], r['kspl'], g['a_of_chi'], r['ok'], X0, X1, ak, ck, xt, ct,
    (y0 - 0.14 * span, y0 + span), rf'$\chi^2_{{\rm fit}}$, 3 epochs ({g["DOF"]} dof)', y0 - 0.04 * span, y0 - 0.06 * span)
A.set_title('Cyg X-1, three epochs', fontsize=8, pad=3); S.panel_label(A, '(c)', x=0.03)
B.axhline(0, color=S.MUTED, lw=0.5, ls=':')
for n, ls in zip(g['EP'], ['-', '--', ':']):
    q = g['res'][n]; m = (q['T'][:, 0] >= X0 - 1e-9) & (q['T'][:, 0] <= X1 + 1e-9) & q['ok']
    B.plot(q['T'][m, 0], (q['T'][:, 1] - q['pred'])[m], ls, color=S.INK2, lw=0.7, label=f'epoch {g["EP"].index(n) + 1}')
T = r['T']; mt = (T[:, 0] >= X0 - 1e-9) & (T[:, 0] <= X1 + 1e-9) & r['ok']
B.plot(T[mt, 0], (T[:, 1] - r['pred'])[mt], '-o', color=S.INK, lw=1.1, ms=2.4, mew=0, label='sum')
dd = np.concatenate([(g['res'][k]['T'][:, 1] - g['res'][k]['pred'])[(g['res'][k]['T'][:, 0] >= X0 - 1e-9) & (g['res'][k]['T'][:, 0] <= X1 + 1e-9) & g['res'][k]['ok']] for k in g['res']])
lim = max(2.5, 1.15 * np.nanmax(np.abs(dd))); B.set_ylim(-lim, lim)
B.set_ylabel(r'$\Delta\chi^2_{\rm fit}$', fontsize=7.5)
B.set_xlabel(r'spin: $a_*$ for Kerr, $\chi$ for the black shell', labelpad=1)
B.legend(loc='lower left', fontsize=6, ncol=4, handlelength=1.8, columnspacing=0.8, frameon=False); bottom_label(B, '(d)')

for a in ax.flat: a.grid(True, color=S.GRID, lw=0.5); a.set_axisbelow(True)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'xray_fits.{ext}'), dpi=200 if ext == 'png' else None)

with open(os.path.join(OUT, 'xray_fits_data.md'), 'w') as fh:
    fh.write('# Data of electromagnetic/xray_fits.pdf: LMC X-1 and Cyg X-1 fitted with the Kerr disk and the black-shell disk\n\n'
             'Left panels (a, b): every point in `lmc_fit_data.csv` / `lmc_fit_data.md`; right panels (c, d): every point in '
             '`cyg_fit_data.csv` / `cyg_fit_data.md` (sum and the three epochs), with sources, binaries, channels and dof. '
             'chi^2 = goodness of fit (absolute), chi = black-shell spin, a* = Kerr spin. Generated by '
             '`tidal_ads/figures/fig_xray_fits_thermal.py`.\n\n'
             '| source | dof | Kerr profile min (a*, chi^2) | shell profile min (chi, chi^2) | Delta chi^2 (shell - Kerr) |\n|---|---|---|---|---|\n'
             f'| LMC X-1 | 638 | {lmc["ak"]:.4f}, {lmc["ck"]:.2f} | {lmc["xt"]:.4f}, {lmc["ct"]:.2f} | {lmc["ct"] - lmc["ck"]:+.2f} |\n'
             f'| Cyg X-1, 3 epochs summed | {cyg["DOF"]} | {ak:.4f}, {ck:.2f} | {xt:.4f}, {ct:.2f} | {ct - ck:+.2f} |\n')
print(f'LMC: Kerr {lmc["ck"]:.2f} at {lmc["ak"]:.4f}, shell {lmc["ct"]:.2f} at {lmc["xt"]:.4f}; '
      f'Cyg sum: Kerr {ck:.2f} at {ak:.4f}, shell {ct:.2f} at {xt:.4f}')
