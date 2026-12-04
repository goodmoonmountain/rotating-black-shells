"""Fig. 2 of the gravitational paper: the quadrupole of the black shell against GW241011.

(a) kappa = M2/M2^Kerr of the black shell (nonperturbative family, tidal_ads/nonpert/results/thermal_combined.pkl) and of Kerr
    over all spins, with the GW241011 posterior of the primary: kappa_s (symmetric deviation with dkappa_a = 0, magenta) and kappa_1 (independent
    deviations, grey) as samples with 90% and 95% regions of a 2D Gaussian KDE (1.6 x Scott's bandwidth).
(b) The boxed region of (a), chi 0.6-1, kappa 0.55-1.6.
(c) Histogram of delta kappa_s, (d) of delta kappa_1, LVK 5% and 95% dotted; black-shell prediction over the central 90% of the
    primary's spin (band) and at its median (line); Kerr at 0; median and 90% interval of each written above the panel.
Paper version of tidal_ads/figures/fig_multipoles_gw_thermal.py (same data), redrawn at printed size for this paper.
Data: LVK Zenodo 10.5281/zenodo.17343574 (CC BY 4.0) in gw/data/siqm_columns.npz.
Here chi is the spin; no chi^2 fit statistic appears.
    source ~/.venvs/blackshell/bin/activate && python3 gw/figures/fig2_quadrupole.py
-> fig2_quadrupole.{pdf,png}, fig2_quadrupole_data.md next to this script.
"""
import os, sys, pickle, warnings
import numpy as np
from scipy.stats import gaussian_kde
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

R = pickle.load(open(os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined.pkl'), 'rb'))
c = np.array([float(r['chi']) for r in R]); m2 = np.array([float(r['M2_ratio']) for r in R]); o = np.argsort(c); c, m2 = c[o], m2[o]
M2 = lambda x: np.interp(x, c, m2)
d = np.load(os.path.join(REPO, 'gw', 'data', 'siqm_columns.npz'))
assert str(d['12_approximant']) == 'IMRPhenomXPHM'
SETS = {'ks': (d['s_a_1'], d['s_dQuadMonS']), 'k1': (d['12_a_1'], d['12_dQuadMon1'])}

S.setup()
plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})
fig = plt.figure(figsize=(S.WIDE, 2.5))
gs0 = fig.add_gridspec(1, 2, width_ratios=[2.0, 1.25], wspace=0.06)       # (a, b) | (c, d): small gap between b and c, d
gl = gs0[0].subgridspec(1, 2, wspace=0.2); gr = gs0[1].subgridspec(2, 1, hspace=0.85)
o = fig.add_subplot(gl[0]); a = fig.add_subplot(gl[1]); b = fig.add_subplot(gr[0]); cx = fig.add_subplot(gr[1])

BW = lambda k: 1.6 * k.scotts_factor()   # KDE bandwidth for the contours: 1.6 x Scott's rule (smoother lines)
KSC, K1C = '#A0005A', '#7d7c78'       # GW241011 kappa_s (symmetric), kappa_1 (independent)
COL = {'ks': KSC, 'k1': K1C}; FILL = {'ks': '#ecd2de', 'k1': '#e3e2dd'}
# (a) kappa(chi) with the kappa_s posterior
a1, dk = SETS['ks']; kap = 1 + dk
from scipy.ndimage import gaussian_filter
from matplotlib.colors import LinearSegmentedColormap
xe, ye = np.linspace(0.55, 1.0, 46), np.linspace(0.8, 1.4, 61)
H, _, _ = np.histogram2d(a1, kap, bins=(xe, ye)); H = gaussian_filter(H, 1.6)
Hs = np.sort(H.ravel())[::-1]; cum = np.cumsum(Hs) / Hs.sum()
V50, V90, V99 = (Hs[np.searchsorted(cum, q)] for q in (0.5, 0.9, 0.995))
xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
a.scatter(a1, kap, s=1.4, c=KSC, alpha=0.1, lw=0, rasterized=True, zorder=1)
# kappa_1 (independent deviations): 90% region only, light; it extends far beyond the frame in kappa
b1, k1 = SETS['k1'][0], 1 + SETS['k1'][1]
a.scatter(b1, k1, s=1.4, c=K1C, alpha=0.15, lw=0, rasterized=True, zorder=0.9)          # kappa_1 samples, behind kappa_s
xe1, ye1 = np.linspace(0.55, 1.0, 46), np.linspace(-1.5, 3.5, 120)
H1, _, _ = np.histogram2d(b1, k1, bins=(xe1, ye1)); H1 = gaussian_filter(H1, 1.6)
Hs1 = np.sort(H1.ravel())[::-1]; cum1 = np.cumsum(Hs1) / Hs1.sum()
V1, V1_50 = Hs1[np.searchsorted(cum1, 0.9)], Hs1[np.searchsorted(cum1, 0.5)]
for (xs_, ys_), col, z in (((SETS['k1'][0], 1 + SETS['k1'][1]), K1C, 2), ((a1, kap), KSC, 3)):   # as panel (a): KDE 90% solid, 95% dashed
    kd = gaussian_kde(np.vstack([xs_, ys_]), bw_method=BW); dd = kd(np.vstack([xs_, ys_]))
    X_, Y_ = np.meshgrid(np.linspace(0.55, 1.0, 250), np.linspace(0.5, 1.65, 300))
    Z_ = kd(np.vstack([X_.ravel(), Y_.ravel()])).reshape(X_.shape)
    a.contour(X_, Y_, Z_, levels=[np.quantile(dd, 0.10)], colors=[col], linewidths=0.9, zorder=z)
    a.contour(X_, Y_, Z_, levels=[np.quantile(dd, 0.05)], colors=[col], linestyles=['--'], linewidths=0.7, zorder=z)
a.axhline(1, color=S.INK, lw=0.9, ls=(0, (4, 2)), zorder=3)
a.plot(c, m2, color=S.BLUE, lw=1.8, zorder=4)
from matplotlib.lines import Line2D
lg = o.legend([Line2D([], [], color=KSC, lw=1.2), Line2D([], [], color=K1C, lw=1.2)], [r'$\kappa_s$ (symmetric)', r'$\kappa_1$ (independent)'],
               title='GW241011 posterior', title_fontsize=7.5, loc='lower left', bbox_to_anchor=(0.0, 0.1), fontsize=7.5, frameon=False,
               handlelength=1.8, borderpad=0.3)
o.add_artist(lg)
o.legend([Line2D([], [], color=S.INK2, lw=0.9), Line2D([], [], color=S.INK2, lw=0.7, ls='--')], ['90%', '95%'], ncol=2,
         loc='lower left', fontsize=7.5, frameon=False, handlelength=1.8, borderpad=0.3, columnspacing=1.0)
a.set_xlim(0.6, 1); a.set_ylim(0.55, 1.6)
a.set_xlabel(r'spin $\chi=J/M^2$')
S.panel_label(a, '(b)', x=0.04, y=0.95)
# (a) overview: whole curve and both posteriors (as Fig. 3a of the first draft); the box is panel (b)
from matplotlib.patches import Rectangle
# samples and, as in the first draft's Fig. 3a, 90% (solid) and 95% (dashed) highest-density regions of a 2D Gaussian KDE
for (xs_, ys_), col, al, z, sz in (((b1, k1), K1C, 0.25, 1, 0.5), ((a1, kap), KSC, 0.07, 2, 0.25)):
    o.scatter(xs_, ys_, s=sz, c=col, alpha=al, lw=0, rasterized=True, zorder=z)
    kd = gaussian_kde(np.vstack([xs_, ys_]), bw_method=BW); dd = kd(np.vstack([xs_, ys_]))
    X_, Y_ = np.meshgrid(np.linspace(0.5, 1.0, 250), np.linspace(-1.2, 2.8, 400))
    Z_ = kd(np.vstack([X_.ravel(), Y_.ravel()])).reshape(X_.shape)
    o.contour(X_, Y_, Z_, levels=[np.quantile(dd, 0.10)], colors=[col], linewidths=0.9, zorder=z + 2)
    o.contour(X_, Y_, Z_, levels=[np.quantile(dd, 0.05)], colors=[col], linestyles=['--'], linewidths=0.7, zorder=z + 2)
o.axhline(1, color=S.INK, lw=0.8, ls=(0, (4, 2)), zorder=3)
o.plot(c, m2, color=S.BLUE, lw=1.6, zorder=4)
o.plot([0], [M2(0)], 'o', color=S.BLUE, ms=3, clip_on=False, zorder=5)
o.text(-0.035, M2(0), r'$1.166$', color=S.BLUE, fontsize=7, va='bottom', ha='right')
o.text(0.3, M2(0.3) + 0.08, 'black shell', color=S.BLUE, ha='center', va='bottom', fontsize=8.5)
o.text(0.3, 0.92, 'Kerr', color=S.INK, ha='center', va='top', fontsize=8.5)
o.add_patch(Rectangle((0.6, 0.55), 0.4, 1.05, fill=False, ec=S.INK2, lw=0.6, zorder=6))
o.set_xlim(0, 1); o.set_ylim(-1.2, 2.8); o.set_yticks([-1, 0, 2])
o.set_xlabel(r'spin $\chi=J/M^2$'); o.set_ylabel(r'$\kappa=M_2/M_2^{\rm Kerr}$', labelpad=9)
S.panel_label(o, '(a)', x=0.04, y=0.95)

# (b), (c) marginal posteriors
rows = {}
for ax, k, xl, lab, pl in ((b, 'ks', (-0.2, 0.32), r'$\delta\kappa_s$ (symmetric)', '(c)'),
                           (cx, 'k1', (-1.2, 1.4), r'$\delta\kappa_1$ (independent deviations)', '(d)')):
    s1, x = SETS[k]
    lo, md, hi = np.quantile(x, [.05, .5, .95]); c05, cmed, c95 = np.quantile(s1, [.05, .5, .95])
    edges = np.linspace(*xl, 70)
    hh, _, _ = ax.hist(x, edges, density=True, color=FILL[k], alpha=0.6, ec=COL[k], lw=0.15, zorder=1)  # faint bars, thin inner edges
    for patch in ax.patches[-len(hh):]: patch.set_edgecolor((*matplotlib.colors.to_rgb(COL[k]), 0.35))
    ax.stairs(hh, edges, color=COL[k], lw=0.4, zorder=2)  # outline at the previous weight
    for v in (lo, hi): ax.axvline(v, color=COL[k], ls=':', lw=1.0, zorder=4)
    ax.text(1.0, 1.03, f'LVK ${md:+.2f}^{{+{hi - md:.2f}}}_{{-{md - lo:.2f}}}$', transform=ax.transAxes, ha='right', va='bottom',
            fontsize=7.5, color=COL[k])
    p = hh
    _m, _l, _h = M2(cmed) - 1, min(M2(c95), M2(c05)) - 1, max(M2(c95), M2(c05)) - 1
    ax.text(0.0, 1.03, f'shell ${_m:+.3f}^{{+{_h - _m:.3f}}}_{{-{_m - _l:.3f}}}$', transform=ax.transAxes, ha='left', va='bottom',
            fontsize=7.5, color=S.BLUE)
    b0, b1 = sorted((M2(c95) - 1, M2(c05) - 1))
    ax.axvspan(b0, b1, color=S.BLUE, alpha=0.4, lw=0, zorder=3); ax.axvline(M2(cmed) - 1, color=S.BLUE, lw=1.4, zorder=4)
    ax.axvline(0, color='k', lw=0.9, ls=(0, (4, 1.5)), zorder=6)
    ax.set_xlim(*xl); ax.set_ylim(0, 1.4 * p.max()); ax.set_yticks([])
    ax.set_xlabel(lab, labelpad=1); S.panel_label(ax, pl, x=0.025, y=0.88)
    tail = lambda v: 2 * min(np.mean(x <= v), np.mean(x >= v))
    rows[k] = (lo, md, hi, c05, cmed, c95, b0, b1, M2(cmed) - 1, tail(M2(cmed) - 1), tail(0.0))
yb = b.get_ylim()[1]
b.annotate('Kerr', (0, 0.62 * yb), (-0.11, 0.72 * yb), color=S.INK, fontsize=7.5, va='center', ha='center',
           arrowprops=dict(arrowstyle='-|>', color=S.INK, lw=0.6, mutation_scale=6, shrinkA=1, shrinkB=0))
fig.subplots_adjust(left=0.075, right=0.99, top=0.92, bottom=0.15)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, f'fig2_quadrupole.{ext}'), dpi=300)

md = ['# Data of fig2_quadrupole.pdf (gravitational paper, Fig. 2)', '',
      f'Black shell: thermal_combined.pkl ({len(c)} solutions, chi up to {c.max():.4f}). GW241011: LVK Zenodo 10.5281/zenodo.17343574, '
      'IMRPhenomXPHM with the spin-induced quadrupole, 20-1792 Hz; kappa = 1 + delta kappa. (a), (b): samples with 90% and 95% regions of a 2D '
      'Gaussian KDE (1.6 x Scott bandwidth) of (chi_1, kappa_s) and (chi_1, kappa_1). (c), (d): histograms, LVK 5% and 95% dotted; black-shell band over the central 90% of chi_1, line at the median chi_1; tail = '
      'two-sided posterior mass beyond the value. chi is the spin; no chi^2 fit statistic appears.', '',
      '| posterior | samples | delta kappa 5/50/95% | chi_1 5/50/95% | black shell over chi_1 90% | at median chi_1 | tail black shell | tail Kerr |',
      '|---|---|---|---|---|---|---|---|']
for k, n in (('ks', 'delta kappa_s (symmetric, dkappa_a = 0)'), ('k1', 'delta kappa_1 (independent)')):
    r = rows[k]
    md.append(f'| {n} | {len(SETS[k][1])} | {r[0]:+.3f} / {r[1]:+.3f} / {r[2]:+.3f} | {r[3]:.3f} / {r[4]:.3f} / {r[5]:.3f} | '
              f'[{r[6]:+.3f}, {r[7]:+.3f}] | {r[8]:+.3f} | {r[9]:.3f} | {r[10]:.3f} |')
md += ['', 'Exact per-sample comparison (keeps the correlation of delta kappa with chi_1): residual r = delta kappa - delta kappa_shell(chi_1), '
       'with the shell evaluated at each sample\'s own chi_1; the shell is consistent where r = 0 lies in the bulk of the r posterior. '
       'Panels (c), (d) instead show the shell\'s value over the marginal chi_1 interval on the marginal delta kappa.', '',
       '| posterior | corr(chi_1, delta kappa) | r 5/50/95% | tail of r at 0 (black shell, exact) | tail at median chi_1 (panels c, d) | tail Kerr |',
       '|---|---|---|---|---|---|']
for k, n in (('ks', 'delta kappa_s (symmetric, dkappa_a = 0)'), ('k1', 'delta kappa_1 (independent)')):
    s1, x = SETS[k]; r = x - (M2(s1) - 1); q5, q50, q95 = np.quantile(r, [.05, .5, .95])
    t = 2 * min(np.mean(r <= 0), np.mean(r >= 0))
    md.append(f'| {n} | {np.corrcoef(s1, x)[0, 1]:.2f} | {q5:+.3f} / {q50:+.3f} / {q95:+.3f} | {t:.3f} | {rows[k][9]:.3f} | {rows[k][10]:.3f} |')
md += ['', '| chi | kappa black shell |', '|---|---|'] + [f'| {x:.2f} | {M2(x):.5f} |' for x in np.round(np.arange(0, 1.0, 0.05), 2)]
open(os.path.join(HERE, 'fig2_quadrupole_data.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md[:9]))
# where along chi the black-shell curve lies inside the kappa_s 90% region of panel (a)
_kd = gaussian_kde(np.vstack([a1, kap]), bw_method=BW); _lev = np.quantile(_kd(np.vstack([a1, kap])), 0.10)
_cs = np.linspace(0.6, 0.95, 701); _in = _kd(np.vstack([_cs, M2(_cs)])) >= _lev
_l = f'Black shell inside the kappa_s 90% region (2D Gaussian KDE, as drawn) for chi in [{_cs[_in].min():.3f}, {_cs[_in].max():.3f}]'
open(os.path.join(HERE, 'fig2_quadrupole_data.md'), 'a').write('\n' + _l + '\n'); print(_l)
