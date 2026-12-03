"""Figure of the electromagnetic paper: X-ray spectra with the best Kerr-disk and black-shell-disk fits drawn through the data.

Data (nothing is fitted here): <fit>_spectra.npz written by xspec/fit_real.py at its best fits (arrays exactly as XSPEC
plots them, rebinned for display with setRebin(5, 20); the fit itself uses every channel).
    lmc: tidal_ads/results/xspec/lmcx1/fit_real_LMCX-1_U_thermal_all4_spectra.npz (tidal_ads/xspec/fit_lmc_thermal.sh with MODELS=kerrbb,krdisk,bsdisk,thdisk TAG=U_thermal_all4)
    cyg: tidal_ads/results/xspec/cygx1/fit_real_CygX-1_<obsid>_U_<pass>_spectra.npz (the pass with the lowest Kerr + shell chi^2), three epochs side by side
         (tidal_ads/xspec/fit_cyg_thermal_all4.sh, _ep3.sh, _top12.sh)
Per spectrum (column): (a) unfolded spectrum E F_E (XSPEC eeufspec, unfolded through the Kerr fit; the shell's unfolded data
differ from these by far less than the error bars) with both models: Kerr light blue underneath, the black shell
dark-magenta dashed on top (one curve per model: the first spectrum's model over its band, the second's above it).
(b) Residuals (data - model)/error for Kerr and for the black shell. (c) Difference of the two folded models in units of
the error, (shell - Kerr)/error: what separates them channel by channel.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_spectrum_thermal.py lmc|cyg|all   (all: the paper figure)
Writes tidal_ads/figures/electromagnetic/spectrum_<src>.{pdf,png} and spectrum_<src>_data.{csv,md}."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D as L
OUT = os.path.join(HERE, 'electromagnetic')
def CY(n):   # every pass of the epoch that saved spectra (all4, ep3, top); the one whose Kerr + shell chi^2 is lowest
    import glob
    fs = [os.path.relpath(f, REPO) for f in glob.glob(os.path.join(REPO, f'tidal_ads/results/xspec/cygx1/fit_real_CygX-1_{n}_U_*_spectra.npz'))]
    if not fs: return None
    return min(fs, key=lambda f: (lambda d: d['krdisk_fit'][1] + d['thdisk_fit'][1])(np.load(os.path.join(REPO, f))))
SRC = {'lmc': dict(name='LMC~X-1', cols=[('', 'tidal_ads/results/xspec/lmcx1/fit_real_LMCX-1_U_thermal_all4_spectra.npz')]),
       'cyg': dict(name='Cyg~X-1', cols=[(f'epoch {i + 1}', CY(n)) for i, n in enumerate(['6643010101', '6643010102', '6643010103'])])}
# all: LMC X-1 and the three Cyg X-1 epochs in one figure* (LMC with its own flux axis, the Cyg epochs sharing one)
SRC['all'] = dict(name='LMC~X-1 and Cyg~X-1', cols=[('LMC X-1', SRC['lmc']['cols'][0][1])] +
                  [(f'Cyg X-1, epoch 1' if i == 0 else f'epoch {i + 1}', f) for i, (_, f) in enumerate(SRC['cyg']['cols'])])
INST = ['NICER', 'NuSTAR FPMA', 'NuSTAR FPMB']
COL = ['k', '0.42', '0.72']; MK = ['o', 's', 'D']   # NICER black, FPMA dark gray, FPMB light gray (differ in lightness only)
ALPHA = [0.75, 0.5, 0.5]                                           # translucent, so overlapping FPMA/FPMB bins show through
KC, SC = '#6CA6E0', '#A0005A'              # Kerr light blue underneath, black shell dark-magenta dashed on top
key = sys.argv[1] if len(sys.argv) > 1 else 'lmc'; cfg = SRC[key]; NC = len(cfg['cols'])
D = [np.load(os.path.join(REPO, f)) for _, f in cfg['cols']]


def draw(d, A, B, C, title, first, short=False, loc=None):
    NS = int(d['nspec']); g = lambda m, kind, n, q: d[f'{m}_{kind}_{n}_{q}']
    fitK, fitT = d['krdisk_fit'], d['thdisk_fit']
    for n in range(1, NS + 1):
        x, xe, y, ye = (g('krdisk', 'eeufspec', n, q) for q in ('x', 'xErr', 'y', 'yErr'))
        A.errorbar(x, y, ye, xe, fmt=MK[n - 1], color=COL[n - 1], ms=1.0, mew=0, elinewidth=0.3, zorder=2, label=INST[n - 1], alpha=ALPHA[n - 1])
        for m, c in (('krdisk', KC), ('thdisk', SC)):
            xd, yd, yde, md = (g(m, 'data', n, q) for q in ('x', 'y', 'yErr', 'model'))
            B.plot(xd, (yd - md) / yde, '.', color=c, ms=1.8 if m == 'krdisk' else 1.0, mew=0, zorder=2 if m == 'krdisk' else 3)
        xd, yde = g('krdisk', 'data', n, 'x'), g('krdisk', 'data', n, 'yErr')
        C.plot(xd, (g('thdisk', 'data', n, 'model') - g('krdisk', 'data', n, 'model')) / yde, '-', color=COL[n - 1], lw=0.65, alpha=0.85)

    def curve(m):   # one curve per model (each detector has its own, offset by its cross-normalisation)
        x1, y1 = g(m, 'eeufspec', 1, 'x'), g(m, 'eeufspec', 1, 'model')
        if NS == 1: return x1, y1
        x2, y2 = g(m, 'eeufspec', 2, 'x'), g(m, 'eeufspec', 2, 'model'); k = x2 > x1.max()
        return np.r_[x1, x2[k]], np.r_[y1, y2[k]]
    A.plot(*curve('krdisk'), '-', color=KC, lw=0.9, zorder=3)
    A.plot(*curve('thdisk'), '--', color=SC, lw=0.9, dashes=(4, 2.5), zorder=4)
    A.set_xscale('log'); A.set_yscale('log')
    h, l = A.get_legend_handles_labels() if (first and not short) else ([], [])
    h += [L([], [], color=KC, lw=0.9), L([], [], color=SC, lw=0.9, ls='--', dashes=(4, 2.5))]
    if short:      # four columns: spin and chi^2/dof only; the instruments get their own legend in the first column
        l += [rf'Kerr $a_*={fitK[0]:.3f}$ ({fitK[1]:.1f}/{int(fitK[2])})', rf'shell $\chi={fitT[0]:.3f}$ ({fitT[1]:.1f}/{int(fitT[2])})']
        if first:
            hi, li = A.get_legend_handles_labels()
            A.add_artist(A.legend(hi, li, loc='lower left', fontsize=5.5, handlelength=1.2, frameon=True, framealpha=0.9, edgecolor='none'))
    else:
        l += [rf'Kerr, $a_*={fitK[0]:.3f}$, $\chi^2_{{\rm fit}}={fitK[1]:.1f}/{int(fitK[2])}$',
              rf'black shell, $\chi={fitT[0]:.3f}$, $\chi^2_{{\rm fit}}={fitT[1]:.1f}/{int(fitT[2])}$']
    A.legend(h, l, loc=loc or ('lower left' if NC == 1 else 'upper right'), fontsize=5.5 if short else 5.8, handlelength=1.8,
             frameon=True, framealpha=0.9, edgecolor='none')
    if title: A.set_title(title, fontsize=8, pad=3)
    B.axhline(0, color=S.MUTED, lw=0.4, alpha=0.5, zorder=1); B.set_ylim(-4, 4); C.axhline(0, color=S.MUTED, lw=0.4, alpha=0.5, zorder=1)
    dd = np.concatenate([(g('thdisk', 'data', n, 'model') - g('krdisk', 'data', n, 'model')) / g('krdisk', 'data', n, 'yErr') for n in range(1, NS + 1)])
    xmin = min(g('krdisk', 'data', n, 'x').min() for n in range(1, NS + 1)); xmax = max(g('krdisk', 'data', n, 'x').max() for n in range(1, NS + 1))
    C.set_xlim(xmin * 0.93, xmax * 1.07); C.set_xlabel('energy (keV)', labelpad=1)
    for ax in (A, B, C): ax.grid(True, color=S.GRID, lw=0.5); ax.set_axisbelow(True)
    return np.abs(dd).max()


S.setup()
if key == 'all':
    fig = plt.figure(figsize=(S.WIDE, 3.9))
    gs = fig.add_gridspec(3, 5, height_ratios=[1, 0.38, 0.32], width_ratios=[1, 0.16, 1, 1, 1], hspace=0.06, wspace=0.05,
                          left=0.07, right=0.995, top=0.955, bottom=0.10)
    ax = np.empty((3, 4), object)
    for j, gc in enumerate([0, 2, 3, 4]):
        for i in range(3):
            sy = None if j == 0 else (ax[i, 1] if (i == 0 and j > 1) else (ax[i, 0] if i > 0 else None))
            ax[i, j] = fig.add_subplot(gs[i, gc], sharex=ax[0, j] if i > 0 else None, sharey=sy)
    dmax = [draw(d, *ax[:, j], cfg['cols'][j][0], j == 0, short=True) for j, d in enumerate(D)]
    ax[0, 1].set_ylim(top=ax[0, 1].get_ylim()[1] * 5)                 # headroom for the legends of the Cyg columns
    ax[0, 0].set_ylim(top=ax[0, 0].get_ylim()[1] * 3)
    for j in range(4):
        for i in range(3):
            if i < 2: plt.setp(ax[i, j].get_xticklabels(), visible=False)
            if j > 1 or (j == 1 and i > 0): plt.setp(ax[i, j].get_yticklabels(), visible=False)
        if j != 2: ax[2, j].set_xlabel('')
    ax[2, 2].set_xlabel('energy (keV)', labelpad=1); ax[2, 2].xaxis.set_label_coords(0.0, -0.33)
    lim = max(0.1, 1.3 * max(dmax)); ax[2, 0].set_ylim(-lim, lim)
    ax[0, 0].set_ylabel(r'$E\,F_E$ (keV$^2$ cm$^{-2}$ s$^{-1}$ keV$^{-1}$)', fontsize=7)
    ax[1, 0].set_ylabel(r'residual ($\sigma$)', fontsize=7)
    ax[2, 0].set_ylabel(r'shell$-$Kerr ($\sigma$)', fontsize=7)
    box = dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.85)
    for j in range(4):
        s = 'abcd'[j]
        S.panel_label(ax[0, j], f'({s}1)', x=0.03, y=0.82 if j == 0 else 0.10, bbox=box, zorder=6)
        S.panel_label(ax[1, j], f'({s}2)', x=0.03, y=0.93, bbox=box, zorder=6)
        S.panel_label(ax[2, j], f'({s}3)', x=0.03, y=0.92, bbox=box, zorder=6)
    NC = 4
else:
  fig, ax = plt.subplots(3, NC, figsize=(S.COL if NC == 1 else S.WIDE, 3.9), sharex='col', sharey='row', squeeze=False,
                         gridspec_kw=dict(height_ratios=[1, 0.38, 0.32]))
  fig.subplots_adjust(left=0.16 if NC == 1 else 0.075, right=0.97 if NC == 1 else 0.99, top=0.985 if NC == 1 else 0.955,
                      bottom=0.10, hspace=0.06, wspace=0.22 if NC == 1 else 0.05)
  dmax = [draw(d, *ax[:, j], cfg['cols'][j][0], j == 0) for j, d in enumerate(D)]
  if NC > 1:            # one y axis per row (shared): headroom for the legends above the disk peak, labels only on the left,
      ax[0, 0].set_ylim(top=ax[0, 0].get_ylim()[1] * 5)   # one x label for the three columns
      for j in range(NC):
          for i in range(3): ax[i, j].label_outer()
          if j != NC // 2: ax[2, j].set_xlabel('')
  lim = max(0.1, 1.3 * max(dmax))
  for j in range(NC):
      ax[2, j].set_ylim(-lim, lim)
  ax[0, 0].set_ylabel(r'$E\,F_E$ (keV$^2$ cm$^{-2}$ s$^{-1}$ keV$^{-1}$)', fontsize=7)
  ax[1, 0].set_ylabel(r'residual ($\sigma$)', fontsize=7)
  ax[2, 0].set_ylabel(r'shell$-$Kerr ($\sigma$)', fontsize=7)
  for j in range(NC):
      s = '' if NC == 1 else 'abc'[j]
      if not s:
          S.panel_label(ax[0, j], '(a)', x=0.03)
          S.panel_label(ax[1, j], '(b)', x=0.93, y=0.88)
          S.panel_label(ax[2, j], '(c)', x=0.93, y=0.86)
      else:                  # three columns: legend top right, so row a is labelled bottom left; rows b, c on a white patch
          ax[0, j].text(0.03, 0.04, f'({s}1)', transform=ax[0, j].transAxes, va='bottom', ha='left', fontsize=8, color=S.INK)
          box = dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.85)
          S.panel_label(ax[1, j], f'({s}2)', x=0.015, y=0.93, bbox=box, zorder=6)
          S.panel_label(ax[2, j], f'({s}3)', x=0.015, y=0.92, bbox=box, zorder=6)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'spectrum_{key}.{ext}'), dpi=200 if ext == 'png' else None)

# companion data: every plotted bin
with open(os.path.join(OUT, f'spectrum_{key}_data.csv'), 'w') as fh:
    fh.write('column,spectrum,instrument,E_keV,E_halfwidth_keV,EFE_data_kerr_unfolded,EFE_err,EFE_kerr,EFE_shell,'
             'rate_data,rate_err,rate_kerr,rate_shell,resid_kerr,resid_shell,shell_minus_kerr_over_err\n')
    for (lab, _), d in zip(cfg['cols'], D):
        g = lambda m, kind, n, q: d[f'{m}_{kind}_{n}_{q}']
        for n in range(1, int(d['nspec']) + 1):
            ue = [g('krdisk', 'eeufspec', n, q) for q in ('x', 'xErr', 'y', 'yErr', 'model')] + [g('thdisk', 'eeufspec', n, 'model')]
            dk = [g('krdisk', 'data', n, q) for q in ('y', 'yErr', 'model')]; mt = g('thdisk', 'data', n, 'model'); yt = g('thdisk', 'data', n, 'y')
            for i in range(len(ue[0])):
                fh.write(f'{lab or key},{n},{INST[n - 1]},{ue[0][i]:.5g},{ue[1][i]:.4g},{ue[2][i]:.5g},{ue[3][i]:.4g},{ue[4][i]:.5g},{ue[5][i]:.5g},'
                         f'{dk[0][i]:.5g},{dk[1][i]:.4g},{dk[2][i]:.5g},{mt[i]:.5g},{(dk[0][i] - dk[2][i]) / dk[1][i]:+.3f},'
                         f'{(yt[i] - mt[i]) / dk[1][i]:+.3f},{(mt[i] - dk[2][i]) / dk[1][i]:+.4f}\n')
with open(os.path.join(OUT, f'spectrum_{key}_data.md'), 'w') as fh:
    fh.write(f'# Data of electromagnetic/spectrum_{key}.pdf: {cfg["name"].replace("~", " ")}, data with the best Kerr and black-shell fits\n\n'
             f'Sources: ' + ', '.join(f'`{f}`' for _, f in cfg['cols']) + ' (xspec/fit_real.py; display rebinning setRebin(5, 20), '
             'the fit uses every channel). chi^2 = goodness of fit (absolute), chi = black-shell spin, a* = Kerr spin. Unfolded '
             'data E F_E through the Kerr fit (XSPEC eeufspec). Full per-bin table: `spectrum_' + key + '_data.csv`. '
             'Generated by `tidal_ads/figures/fig_spectrum_thermal.py`.\n\n'
             '| column | spectrum | bins | E range (keV) | Kerr a*, chi^2/dof | shell chi, chi^2/dof | max abs(shell - Kerr)/error | rms resid Kerr | rms resid shell |\n'
             '|---|---|---|---|---|---|---|---|---|\n')
    for (lab, _), d in zip(cfg['cols'], D):
        g = lambda m, kind, n, q: d[f'{m}_{kind}_{n}_{q}']; fK, fT = d['krdisk_fit'], d['thdisk_fit']
        for n in range(1, int(d['nspec']) + 1):
            x = g('krdisk', 'data', n, 'x'); e = g('krdisk', 'data', n, 'yErr')
            rk = (g('krdisk', 'data', n, 'y') - g('krdisk', 'data', n, 'model')) / e; rt = (g('thdisk', 'data', n, 'y') - g('thdisk', 'data', n, 'model')) / e
            dm = (g('thdisk', 'data', n, 'model') - g('krdisk', 'data', n, 'model')) / e
            fh.write(f'| {lab or key} | {INST[n - 1]} | {len(x)} | {x.min():.2f}-{x.max():.2f} | {fK[0]:.4f}, {fK[1]:.2f}/{int(fK[2])} | '
                     f'{fT[0]:.4f}, {fT[1]:.2f}/{int(fT[2])} | {np.abs(dm).max():.3f} | {np.sqrt(np.mean(rk**2)):.3f} | {np.sqrt(np.mean(rt**2)):.3f} |\n')
for (lab, _), d, m in zip(cfg['cols'], D, dmax):
    fK, fT = d['krdisk_fit'], d['thdisk_fit']
    print(f'{lab or key}: Kerr a*={fK[0]:.4f} chi2={fK[1]:.2f}/{int(fK[2])}; shell chi={fT[0]:.4f} chi2={fT[1]:.2f}/{int(fT[2])}; max |shell-Kerr|/err = {m:.3f}')
