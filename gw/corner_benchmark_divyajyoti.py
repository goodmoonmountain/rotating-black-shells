"""Corner plot of the sampled public benchmark (gw/benchmark_divyajyoti_run.py -> gw/runs/bench_div): Divyajyoti et al. 2024
(arXiv:2311.05506) q = 5 injection (precessing IMRPhenomXPHM, SNR 40, HLV design, zero noise, dkappa_s = 0), recovered with
aligned-spin IMRPhenomXHM + our TIGER quadrupole map. House style (dots, density pixels, 50/90% contours; histogram lines at
median and 5/95%; median and 5-95% above each column, injected values in grey). On the dkappa_s histogram the paper's quoted
90% bound (0.18) and our Fisher 90% half-width (0.75) are marked as +- lines.
Companion table gw/results/bench_div_corner.md.
Run: source ~/.venvs/gw/bin/activate && python gw/corner_benchmark_divyajyoti.py
"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import corner, bilby
bilby.core.utils.logger.setLevel('ERROR')
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
S.setup()
PAPER, FISHER = 0.18, 0.75
r = bilby.core.result.read_in_result(os.path.join(HERE, 'runs', 'bench_div', 'bench_div_result.json')); P = r.posterior.copy()
inj = dict(r.injection_parameters)
ce = lambda d: (d['chi_1'] + d['mass_ratio'] * d['chi_2']) / (1 + d['mass_ratio'])
P['chi_eff'] = ce(P); inj['chi_eff'] = ce(inj)
PARS = [('dQuadMonS', r'$\delta\kappa_s$'), ('chirp_mass', r'$\mathcal{M}\,[M_\odot]$'), ('mass_ratio', r'$q$'), ('chi_eff', r'$\chi_{\rm eff}$'),
        ('chi_1', r'$\chi_{1z}$'), ('chi_2', r'$\chi_{2z}$'), ('theta_jn', r'$\theta_{JN}$')]
X = np.column_stack([P[k].to_numpy() for k, _ in PARS]); n = len(PARS)
lo, hi = np.percentile(X, [0.2, 99.8], axis=0); pad = 0.05 * (hi - lo); RNG = [(a - p, b + p) for a, b, p in zip(lo, hi, pad)]
Q = np.percentile(X, [5, 50, 95], axis=0)
fig = corner.corner(X, labels=[l for _, l in PARS], range=RNG, bins=30, color=S.BLUE, smooth=1.0, levels=(0.5, 0.9),
                    plot_datapoints=True, data_kwargs=dict(alpha=0.3, ms=1.3, mec='none'), plot_density=True,
                    fill_contours=False, no_fill_contours=True, pcolor_kwargs=dict(alpha=0.55),
                    hist_kwargs=dict(density=True, lw=1.1), contour_kwargs=dict(linewidths=1.0), label_kwargs=dict(fontsize=10), labelpad=0.08)
ax = np.array(fig.axes).reshape(n, n)
for j, (k, _) in enumerate(PARS):
    for i in range(j, n): ax[i, j].axvline(inj[k], color=S.MUTED, lw=0.7, ls=(0, (3, 2)))
    for c in range(j): ax[j, c].axhline(inj[k], color=S.MUTED, lw=0.7, ls=(0, (3, 2)))
    a = ax[j, j]; h, e = np.histogram(X[:, j], bins=30, range=RNG[j], density=True)
    for qv, ls in zip(Q[:, j], ((0, (3, 1.5)), '-', (0, (3, 1.5)))):
        a.plot([qv, qv], [0, h[np.clip(np.digitize(qv, e) - 1, 0, len(h) - 1)]], color=S.BLUE, ls=ls, lw=0.9, zorder=3)
    fmt = '{:.3f}'
    a.text(0.5, 1.04, f'{fmt.format(Q[1, j])}$^{{+{fmt.format(Q[2, j] - Q[1, j])}}}_{{-{fmt.format(Q[1, j] - Q[0, j])}}}$',
           transform=a.transAxes, ha='center', va='bottom', color=S.BLUE, fontsize=8.5)
    a.text(0.5, 1.19, 'inj. ' + fmt.format(inj[k]), transform=a.transAxes, ha='center', va='bottom', color=S.MUTED, fontsize=8)
a = ax[0, 0]; top = a.get_ylim()[1]
for v, col in ((PAPER, S.RED), (FISHER, S.ORANGE)):
    for sgn in (-1, 1): a.plot([sgn * v] * 2, [0, 0.35 * top], color=col, lw=1.1, zorder=4)
hd = [Line2D([], [], color=S.BLUE, lw=1.2, label=f'our recovery (IMRPhenomXHM + TIGER map): {len(X)} samples'),
      Line2D([], [], color=S.MUTED, lw=0.7, ls=(0, (3, 2)), label='injected values (spins: aligned components)'),
      Line2D([], [], color=S.RED, lw=1.1, label=rf'$\pm{PAPER}$: 90% bound quoted in the paper'),
      Line2D([], [], color=S.ORANGE, lw=1.1, label=rf'$\pm{FISHER}$: our Fisher 90% half-width (aligned injection)'),
      Line2D([], [], color='none', label='histograms: solid line median, dashed 5% and 95%\nabove: median and 5-95% range')]
fig.legend(handles=hd, loc='upper right', bbox_to_anchor=(0.97, 0.97), frameon=False, fontsize=9.5, title_fontsize=9.5,
           title='Benchmark: Divyajyoti et al. 2024, $q = 5$, $M = 30\\,M_\\odot$, SNR 40, HLV design, zero noise\n'
                 r'precessing IMRPhenomXPHM injection ($\delta\kappa_s = 0$), aligned-spin recovery; 50% and 90% regions')
fig.set_size_inches(10.5, 10.5)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, 'figures', f'bench_div_corner.{ext}'), dpi=160, bbox_inches='tight')
x = X[:, 0]
md = ['# Sampled benchmark: Divyajyoti et al. 2024 (arXiv:2311.05506), q = 5, our TIGER quadrupole map', '',
      'Precessing IMRPhenomXPHM injection (m1 = 25, m2 = 5, a1 = 0.6164, a2 = 0.5913, tilts 0.2315 / 0.9374, theta_jn 0.4606, SNR 40, H1 L1 V1',
      'design, zero noise, 20-2048 Hz, dkappa_s = 0), recovered with aligned-spin IMRPhenomXHM + TIGER map, their priors; dynesty nlive 500.',
      f'{len(x)} samples; ln Z ratio {r.log_bayes_factor:.2f} +- {r.log_evidence_err:.2f}; max ln L ratio {P["log_likelihood"].max():.2f} (SNR^2/2 = 800).',
      'Script gw/corner_benchmark_divyajyoti.py; figure gw/figures/bench_div_corner.pdf.', '',
      f'dkappa_s: 90% symmetric interval [{Q[0, 0]:+.3f}, {Q[2, 0]:+.3f}], half-width {(Q[2, 0] - Q[0, 0]) / 2:.3f}; 90% bound on |dkappa_s| '
      f'{np.percentile(np.abs(x), 90):.3f}; std {x.std():.3f}.',
      f'Paper (their implementation): 90% bound {PAPER}. Our Fisher (aligned injection): 90% half-width {FISHER} (x1.4: 1.05).',
      f'Ratio ours / paper: {(Q[2, 0] - Q[0, 0]) / 2 / PAPER:.1f}.', '',
      '| parameter | injected | 5% | median | 95% | corr. with dkappa_s |', '|---|---|---|---|---|---|']
for j, (k, _) in enumerate(PARS):
    md.append(f'| {k} | {inj[k]:.4g} | {Q[0, j]:.4g} | {Q[1, j]:.4g} | {Q[2, j]:.4g} | {np.corrcoef(x, X[:, j])[0, 1]:+.2f} |')
open(os.path.join(HERE, 'results', 'bench_div_corner.md'), 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
