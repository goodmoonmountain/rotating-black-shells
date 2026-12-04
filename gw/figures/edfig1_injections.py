"""Extended Data Fig. 1 of the gravitational paper: simulated GW241011 signals against the LVK posterior, at printed size.

Paper version of gw/plot_lvk_vs_injection_all.py (model 'full': TIGER map, full band 20-1792 Hz), drawn at the two-column width
(7.1 in) with readable fonts, no in-figure title and a short legend. Parameters: dkappa_s, dkappa_1, chi_eff, q (dkappa_2 left out:
LVK's fills its +-500 prior). LVK: dkappa_s, chi_eff, q from the common-deviation run, dkappa_1 from the independent-deviation run;
no LVK contour in the dkappa_s x dkappa_1 panel (separate runs). Contours: 50% and 90%.
Here chi_eff is the effective spin; no chi^2 fit statistic appears.
    source ~/.venvs/gw/bin/activate && python gw/figures/edfig1_injections.py
-> edfig1_injections.{pdf,png}, edfig1_injections_data.md next to this script.
"""
import os, sys, h5py, numpy as np, corner, bilby
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, glob
from matplotlib import font_manager as _fm
for _f in glob.glob(os.path.expanduser('~/Library/Fonts/lmroman10-*.otf')): _fm.fontManager.addfont(_f)
from matplotlib.lines import Line2D
bilby.core.utils.logger.setLevel('ERROR')
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
GW = os.path.join(REPO, 'gw'); sys.path.insert(0, GW)
import tiger_siqm as T

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.serif': ['cmr10'], 'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False, 'pdf.fonttype': 42,
                     'font.size': 9, 'axes.labelsize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6})
SRC = os.path.expanduser('~/gw241011/data/spin_induced_quadrupole/GW241011_{}_posterior_samples.h5')
RUN = os.path.join(GW, 'runs', 'inj_A50', 'A{}_full_np24', 'inj_timing_result.json')
LVKC, SHC, KC = '#A0005A', '#1f77b4', '#52514e'
KEYS = ['dQuadMonS', 'dQuadMon1', 'chi_eff', 'mass_ratio']
LAB = [r'$\delta\kappa_s$', r'$\delta\kappa_1$', r'$\chi_{\rm eff}$', r'$q$']


def mapped(d, A):
    q, a1, a2 = np.asarray(d['mass_ratio']), np.asarray(d['a_1']), np.asarray(d['a_2'])
    c1, c2 = np.cos(np.asarray(d['tilt_1'])), np.cos(np.asarray(d['tilt_2']))
    f1, f2 = T.DKAPPA_BS(a1), T.DKAPPA_BS(a2); X1, X2 = 1 / (1 + q), q / (1 + q)
    w1, w2 = X1**2 * a1**2 * (3 * c1**2 - 1), X2**2 * a2**2 * (3 * c2**2 - 1)
    return dict(dQuadMonS=A * (w1 * f1 + w2 * f2) / (w1 + w2), dQuadMon1=A * f1, chi_eff=(a1 * c1 + q * a2 * c2) / (1 + q), mass_ratio=q)


def lvk(tag):
    h = h5py.File(SRC.format(tag), 'r'); g = [k for k in h if k.endswith(':Resampled')][0]; ps = h[g]['posterior_samples']
    return {k: ps[k][()] for k in KEYS if k in ps.dtype.names}


L1, L2 = lvk('1param'), lvk('2params')
OURS, INJ = {}, {}
for a in (1, 0):
    r = bilby.core.result.read_in_result(RUN.format(a))
    OURS[a] = mapped(r.posterior, r.posterior['A'].to_numpy())
    INJ[a] = {k: float(np.atleast_1d(v)[0]) for k, v in mapped(r.injection_parameters, float(r.injection_parameters['A'])).items()}
RNG = []
for k in KEYS:
    v = np.r_[OURS[1][k], OURS[0][k], (L2 if k == 'dQuadMon1' else L1)[k]]
    lo, hi = np.percentile(v, [0.5, 99.5]); p = 0.05 * (hi - lo); RNG.append((lo - p, hi + p))


def kw():
    return dict(bins=30, smooth=1.0, levels=(0.5, 0.9), plot_datapoints=True, data_kwargs=dict(alpha=0.3, ms=1.0, mec='none'),
                plot_density=True, fill_contours=False, no_fill_contours=True, pcolor_kwargs=dict(alpha=0.55, rasterized=True),
                contour_kwargs=dict(linewidths=1.0))


def lvk_src(j, i=None):
    ks = [KEYS[j]] + ([KEYS[i]] if i is not None else [])
    if 'dQuadMonS' in ks and 'dQuadMon1' in ks: return None
    src = L2 if 'dQuadMon1' in ks else L1
    return [src[k] for k in ks]


n = len(KEYS)
O1 = np.column_stack([OURS[1][k] for k in KEYS]); O0 = np.column_stack([OURS[0][k] for k in KEYS])
fig = plt.figure(figsize=(7.1, 7.6))
corner.corner(O1, fig=fig, labels=LAB, range=RNG, color=SHC, hist_kwargs=dict(density=True, lw=1.1), max_n_ticks=4,
              labelpad=0.0, **kw())
corner.corner(O0, fig=fig, range=RNG, color=KC, hist_kwargs=dict(density=True, lw=1.1), max_n_ticks=4, **kw())
ax = np.array(fig.axes).reshape(n, n)
for i in range(n):
    for j in range(i):
        s = lvk_src(j, i)
        if s is not None:
            corner.hist2d(s[0], s[1], ax=ax[i, j], range=[RNG[j], RNG[i]], color=LVKC, **kw())
            ax[i, j].set_xlim(RNG[j]); ax[i, j].set_ylim(RNG[i])
            if j > 0: ax[i, j].set_yticklabels([])
            if i < n - 1: ax[i, j].set_xticklabels([])
for a_ in fig.axes:
    for t in a_.get_xticklabels() + a_.get_yticklabels(): t.set_rotation(0)
md = ['# Data of edfig1_injections.pdf (gravitational paper, Extended Data Fig. 1)', '',
      'Zero-noise GW241011 injections at O4 (TIGER map, full band 20-1792 Hz), black shell (A = 1) and Kerr (A = 0), against the LVK '
      'posterior of the real event. 5% / 50% / 95% quantiles. chi_eff is the effective spin.', '',
      '| parameter | LVK real data | black shell injected | Kerr injected | injected (shell / Kerr) |', '|---|---|---|---|---|']
fq = lambda x: '{:.3f} / {:.3f} / {:.3f}'.format(*np.percentile(x, [5, 50, 95]))
QS = [(O1, SHC), (O0, KC)]
for j, k in enumerate(KEYS):
    a = ax[j, j]; s = lvk_src(j); runs = [(O1[:, j], SHC), (O0[:, j], KC), (s[0], LVKC)]
    a.hist(s[0], bins=30, range=RNG[j], density=True, histtype='step', color=LVKC, lw=1.1)
    a.set_ylim(0, 1.1 * max(np.histogram(x, bins=30, range=RNG[j], density=True)[0].max() for x, _ in runs))
    fmt = '{:.2f}' if k != 'mass_ratio' else '{:.3f}'
    for row, (x, col) in enumerate(runs):              # median (solid) and 5%, 95% (dashed), up to the histogram only
        hh, e = np.histogram(x, bins=30, range=RNG[j], density=True); q5, q50, q95 = np.percentile(x, [5, 50, 95])
        for qv, ls in ((q5, (0, (3, 1.5))), (q50, '-'), (q95, (0, (3, 1.5)))):
            a.plot([qv, qv], [0, hh[np.clip(np.digitize(qv, e) - 1, 0, len(hh) - 1)]], color=col, ls=ls, lw=0.9, zorder=3)
        a.text(0.5, 1.03 + 0.135 * (2 - row), f'{fmt.format(q50)}$^{{+{fmt.format(q95 - q50)}}}_{{-{fmt.format(q50 - q5)}}}$',
               transform=a.transAxes, ha='center', va='bottom', color=col, fontsize=8)
    a.text(0.5, 1.03 + 0.135 * 3, 'inj. ' + (f'{INJ[1][k]:.3f} / 0' if k.startswith('dQuadMon') else fmt.format(INJ[1][k])),
           transform=a.transAxes, ha='center', va='bottom', color='0.45', fontsize=8)
    dk = k.startswith('dQuadMon')
    for v, c, ls in [(INJ[1][k], '0.45', (0, (3, 2)))] + ([(0.0, '0.2', (0, (1, 1.5)))] if dk else []):
        for i in range(j, n): ax[i, j].axvline(v, color=c, lw=0.7, ls=ls)
        for c2 in range(j): ax[j, c2].axhline(v, color=c, lw=0.7, ls=ls)
    md.append(f'| {k} | {fq((L2 if k == "dQuadMon1" else L1)[k])} | {fq(O1[:, j])} | {fq(O0[:, j])} | {INJ[1][k]:.4g} / {INJ[0][k]:.4g} |')
hd = [Line2D([], [], color=SHC, lw=1.3, label='simulated black-shell signal ($A=1$)'),
      Line2D([], [], color=KC, lw=1.3, label='simulated Kerr signal ($A=0$)'),
      Line2D([], [], color=LVKC, lw=1.3, label='LVK, real event'),
      Line2D([], [], color='0.45', lw=0.9, ls=(0, (3, 2)), label='injected values'),
      Line2D([], [], color='0.2', lw=0.9, ls=(0, (1, 1.5)), label=r'Kerr, $\delta\kappa=0$'),
      Line2D([], [], color='none', label='above each column: median and 5-95%\n(shell, Kerr, LVK from top; inj. shell / Kerr)')]
fig.legend(handles=hd, loc='upper right', bbox_to_anchor=(0.99, 0.93), frameon=False)
fig.subplots_adjust(left=0.09, bottom=0.095, right=0.98, top=0.88, wspace=0.06, hspace=0.06)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, f'edfig1_injections.{ext}'), dpi=250)
open(os.path.join(HERE, 'edfig1_injections_data.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
