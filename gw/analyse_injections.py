"""Analyse the O4 injection-recovery runs of the black-shell amplitude A (run on a cluster, gw/runs/inj_A50; set-up in
gw/injection_timing.py and gw/README.md).

Four zero-noise injections of LVK's maximum-likelihood GW241011 signal (H1+V1, LVK PSDs, IMRPhenomXPHM PV320 + textbook
quadrupole through the TIGER map), recovered with A ~ U(-50, 50):
  A = 1 (black shell) or A = 0 (Kerr), each with the full band (20-1792 Hz) or inspiral only (f < 458 Hz, the shell's ISCO).
For each run: posterior of A (median, standard deviation, 90% interval), Savage-Dickey ratio B = p(A=1|d)/p(A=0|d) (flat
prior, so the prior ratio is 1) with its dependence on the KDE width and a bootstrap error, the A-a_1 correlation, widths of
the masses and spins, and the sampler statistics (iterations, likelihood calls, information H, wall time) used to cost
future-detector runs. Compared with the Fisher sigma(A) of gw/results/fisher_{forecast,inspiral_phase}_pv223.csv and with the real-data A
posterior obtained from LVK's public posteriors (their implementation of the quadrupole, gw/results/siqm_reweight.json).

Writes gw/results/inj_A50_summary.{txt,md}, gw/results/inj_A50_posteriors.csv (p(A) curves), gw/figures/inj_A50.{pdf,png}.
Run: source ~/.venvs/gw/bin/activate && python gw/analyse_injections.py  
"""
import os, sys, json, re
import numpy as np
from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import bilby
bilby.core.utils.logger.setLevel('ERROR')

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
S.setup()
RUNDIR = os.path.join(HERE, 'runs', 'inj_A50')
FISHER = {'full': 10.949, 'cut': 15.339}         # O4 rows of gw/results/fisher_forecast_pv223.csv and fisher_inspiral_phase_pv223.csv
DK1_PER_A = 0.0393                                # delta kappa_1 per unit A at the injected a_1 = 0.78
RUNS = [('A1_full_np24', 1, 'full'), ('A0_full_np24', 0, 'full'), ('A1_fcut458_np24', 1, 'cut'), ('A0_fcut458_np24', 0, 'cut')]
BAND = {'full': 'full band, 20-1792 Hz', 'cut': 'inspiral only, f < 458 Hz'}
NAME = {1: 'black-shell injection (A = 1)', 0: 'Kerr injection (A = 0)'}
GRID = np.linspace(-50, 50, 2001)
rng = np.random.default_rng(1)


def kde_at(x, pts, bw=None):
    k = gaussian_kde(x) if bw is None else gaussian_kde(x, bw_method=bw / np.std(x, ddof=1))
    return k(pts)


def wall_hours(log):
    txt = open(log, errors='ignore').read().replace('\r', '\n')
    m = re.findall(r'(\d+)it \[(?:(\d+) days?, )?(\d+):(\d\d):(\d\d) ', txt)
    if not m: return np.nan, np.nan
    it, d, h, mi, s = m[-1]
    return int(it), (int(d or 0) * 86400 + int(h) * 3600 + int(mi) * 60 + int(s)) / 3600


rows, curves, posts = [], {}, {}
for tag, Ainj, band in RUNS:
    f = os.path.join(RUNDIR, tag, 'inj_timing_result.json')
    if not os.path.exists(f):
        print(f'{tag}: no result yet'); continue
    r = bilby.core.result.read_in_result(f)
    P = r.posterior; A = P['A'].to_numpy(); posts[tag] = P
    q05, q50, q95 = np.percentile(A, [5, 50, 95])
    # Savage-Dickey: flat prior on A, so B(shell/Kerr) = p(A=1|d) / p(A=0|d); KDE width scan + bootstrap (Scott width)
    p01 = kde_at(A, [0.0, 1.0]); B = p01[1] / p01[0]
    widths = (0.5, 1.0, 2.0, 4.0)
    Bw = [np.divide(*kde_at(A, [1.0, 0.0], w)) for w in widths]
    boot = [np.divide(*kde_at(A[rng.integers(0, len(A), len(A))], [1.0, 0.0])) for _ in range(200)]
    it_log, hrs = wall_hours(os.path.join(RUNDIR, tag, 'run.log'))
    ncall = getattr(r, 'num_likelihood_evaluations', np.nan)
    H = getattr(r, 'information_gain', np.nan)
    inj = r.injection_parameters or {}
    wid = {k: (np.percentile(P[k], 95) - np.percentile(P[k], 5)) / 3.29 for k in ('chirp_mass', 'mass_ratio', 'a_1', 'chi_eff')
           if k in P}
    bias = {k: (np.median(P[k]) - inj[k]) / np.std(P[k]) for k in ('chirp_mass', 'mass_ratio', 'a_1') if k in P and k in inj}
    rows.append(dict(tag=tag, Ainj=Ainj, band=band, n=len(A), median=q50, mean=A.mean(), std=A.std(ddof=1), q05=q05, q95=q95,
                     B=B, Bw=Bw, B16=np.percentile(boot, 16), B84=np.percentile(boot, 84), corr=np.corrcoef(A, P['a_1'])[0, 1],
                     lnZ=r.log_evidence, lnZerr=r.log_evidence_err, lnLmax=P['log_likelihood'].max(), H=H, ncall=ncall,
                     iters=len(r.nested_samples) if r.nested_samples is not None else it_log, hours=hrs,
                     fisher=FISHER[band], wid=wid, bias=bias))
    curves[tag] = kde_at(A, GRID)

if not rows:
    sys.exit('no results')

# ---- real-data comparison (LVK's own implementation, common-deviation run), from gw/siqm_reweight.py
J = json.load(open(os.path.join(HERE, 'results', 'siqm_reweight.json')))
Ag = np.array(J['A_grid']); lL = np.array(J['logL']['GW241011 common, tilted weights']); pr = np.exp(lL - lL.max()); pr /= np.trapezoid(pr, Ag)
real = {r_['name']: r_ for r_ in J['results']}['GW241011 common, tilted weights']
real_sig = (real['A_90'][1] - real['A_90'][0]) / 3.29

# ---- text + markdown summary
L = ['O4 injection-recovery of the black-shell amplitude A (GW241011 max-L, zero noise, H1+V1, LVK PSDs; XPHM PV320 + textbook',
     'quadrupole via TIGER; A ~ U(-50, 50); dynesty nlive 500, acceptance-walk, naccept 60). B = p(A=1|d)/p(A=0|d) (Savage-Dickey).',
     'chi^2 does not appear here; chi (a_1) is the spin.', '']
md = ['# O4 injection-recovery of the black-shell amplitude A (gw/runs/inj_A50)', '',
      'Zero-noise injection of LVK\'s maximum-likelihood GW241011 signal into H1+V1 with LVK\'s PSDs; IMRPhenomXPHM (PV320) with the',
      'textbook spin-induced-quadrupole term through the TIGER map; recovery with $A\\sim U(-50,50)$, LVK\'s other priors (no',
      'calibration). $\\delta\\kappa_i = A[\\kappa(\\chi_i)-1]$; at the injected $a_1=0.78$, $\\delta\\kappa_1 = 0.0393A$.',
      '$B = p(A=1|d)/p(A=0|d)$ is the Savage-Dickey ratio (flat prior). Fisher: O4 rows of gw/results/fisher_forecast_pv223.csv (full band) and fisher_inspiral_phase_pv223.csv (sigma_A_TIGER, f < 458 Hz). Script: gw/analyse_injections.py.', '',
      '| injection | band | samples | A median | A 90% | sigma(A) | Fisher sigma(A) | sigma(dk_1) | B (shell/Kerr) | B bootstrap 16-84% | B at KDE width 0.5/1/2/4 | corr(A, a_1) |',
      '|---|---|---|---|---|---|---|---|---|---|---|---|']
for x in rows:
    L.append(f"{NAME[x['Ainj']]}, {BAND[x['band']]}: {x['n']} samples")
    L.append(f"  A median {x['median']:+.2f}, mean {x['mean']:+.2f}, std {x['std']:.2f} (Fisher {x['fisher']:.2f}), 90% [{x['q05']:+.2f}, {x['q95']:+.2f}]"
             f"  -> sigma(dkappa_1) = {DK1_PER_A * x['std']:.3f}")
    L.append(f"  B(shell/Kerr) = {x['B']:.3f} (bootstrap 16-84% {x['B16']:.3f}-{x['B84']:.3f}; KDE width 0.5/1/2/4: "
             + '/'.join(f'{b:.3f}' for b in x['Bw']) + f"); corr(A, a_1) = {x['corr']:+.2f}")
    L.append('  90%-equivalent widths: ' + ', '.join(f'{k} {v:.4f}' for k, v in x['wid'].items())
             + ';  (median - injected)/std: ' + ', '.join(f'{k} {v:+.2f}' for k, v in x['bias'].items()))
    L.append(f"  ln Z = {x['lnZ']:.2f} +- {x['lnZerr']:.2f}, max ln L = {x['lnLmax']:.2f}, H = {x['H']:.1f} nats, "
             f"{x['iters']} iterations, {x['ncall']:.3g} likelihood calls, {x['hours']:.1f} h wall (24 workers, half node)")
    md.append(f"| {NAME[x['Ainj']]} | {BAND[x['band']]} | {x['n']} | {x['median']:+.2f} | [{x['q05']:+.2f}, {x['q95']:+.2f}] | {x['std']:.2f} | "
              f"{x['fisher']:.2f} | {DK1_PER_A * x['std']:.3f} | {x['B']:.3f} | {x['B16']:.3f}-{x['B84']:.3f} | "
              + '/'.join(f'{b:.3f}' for b in x['Bw']) + f" | {x['corr']:+.2f} |")
md += ['', '| injection | band | ln Z | max ln L | H (nats) | iterations | likelihood calls | wall time (h, 24 workers) |', '|---|---|---|---|---|---|---|---|']
for x in rows:
    md.append(f"| {NAME[x['Ainj']]} | {BAND[x['band']]} | {x['lnZ']:.2f} +- {x['lnZerr']:.2f} | {x['lnLmax']:.2f} | {x['H']:.1f} | "
              f"{x['iters']} | {x['ncall']:.3g} | {x['hours']:.1f} |")
L += ['', f"Real data (LVK public posteriors, LVK's own quadrupole implementation, common run): A median {real['A_median']:.2f}, "
      f"90% [{real['A_90'][0]:.2f}, {real['A_90'][1]:.2f}] (Gaussian-equivalent sigma {real_sig:.2f}), B = {real['B']:.2f}."]
md += ['', f"Real GW241011 data, through LVK's public posteriors (their implementation of the quadrupole term, common run): "
       f"A median {real['A_median']:.2f}, 90% [{real['A_90'][0]:.2f}, {real['A_90'][1]:.2f}] (Gaussian-equivalent sigma {real_sig:.2f}), "
       f"B = {real['B']:.2f} (gw/results/siqm_reweight.json)."]
open(os.path.join(HERE, 'results', 'inj_A50_summary.txt'), 'w').write('\n'.join(L) + '\n')
open(os.path.join(HERE, 'results', 'inj_A50_summary.md'), 'w').write('\n'.join(md) + '\n')
np.savetxt(os.path.join(HERE, 'results', 'inj_A50_posteriors.csv'), np.column_stack([GRID] + [curves[t] for t, *_ in RUNS if t in curves]),
           delimiter=',', header='A,' + ','.join(f'p_{t}' for t, *_ in RUNS if t in curves), comments='', fmt='%.6g')
print('\n'.join(L))

# ---- figure: (a) full band, (b) inspiral only: histogram outlines of A for the shell and Kerr injections with the Fisher
# Gaussian; (c) A against the primary spin (shell injections)
os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
R_ = {(x['band'], x['Ainj']): x for x in rows}
fig, axs = plt.subplots(1, 3, figsize=(S.WIDE, 2.25), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
BINS = np.linspace(-50, 50, 41)
for ax, band, tag in ((axs[0], 'full', 'a'), (axs[1], 'cut', 'b')):
    for Ainj, col, nm in ((0, S.KERR, 'Kerr injected'), (1, S.BLUE, 'black shell injected')):
        x = R_.get((band, Ainj))
        if x is None: continue
        A = posts[x['tag']]['A'].to_numpy()
        # smooth curve: Gaussian KDE with the samples mirrored at the prior edges (+-50), so the estimate does not leak
        # out of the prior range or dip artificially at the edges; the raw histogram of the same samples is drawn faintly
        M3 = np.r_[A, -100 - A, 100 - A]                       # kernel width: Scott's rule for the original samples
        k = gaussian_kde(M3, bw_method=len(A) ** (-0.2) * A.std(ddof=1) / M3.std(ddof=1)); pk = 3 * k(GRID)
        ax.hist(A, bins=BINS, density=True, histtype='step', color=col, lw=0.5, alpha=0.45)
        if Ainj == 1: ax.fill_between(GRID, pk, color=S.BLUE, alpha=0.13, lw=0)
        ax.plot(GRID, pk, color=col, lw=1.2, label=f"{nm}: $\\sigma_A={x['std']:.1f}$")
    s = FISHER[band]
    ax.plot(GRID, np.exp(-0.5 * GRID ** 2 / s ** 2) / (s * np.sqrt(2 * np.pi)), color=S.MUTED, lw=0.8, ls=(0, (4, 2)),
            label=f'Fisher: $\\sigma_A={s:.1f}$')
    ax.axvline(0, ymax=0.7, color=S.KERR, lw=0.6, ls=(0, (1, 2)), zorder=0); ax.axvline(1, ymax=0.7, color=S.BLUE, lw=0.6, ls=(0, (1, 2)), zorder=0)
    ax.set_xlim(-50, 50); ax.set_ylim(0, 0.078); ax.set_xlabel(r'amplitude $A$')
    ax.legend(fontsize=5.6, frameon=False, loc='upper left', handlelength=1.6, borderaxespad=0.3)
    ax.text(0.97, 0.95, f"{tag}", transform=ax.transAxes, ha='right', va='top', weight='bold')
    ax.text(0.97, 0.66, 'full band\n20-1792 Hz' if band == 'full' else 'inspiral only\n$f<458$ Hz', transform=ax.transAxes, ha='right', va='top', fontsize=6)
axs[0].set_ylabel(r'$p(A)$'); axs[1].set_yticklabels([])
ax = axs[2]
for band, ls, fa in (('cut', (0, (4, 1.5)), 0.08), ('full', '-', 0.18)):
    x = R_.get((band, 1))
    if x is None: continue
    P = posts[x['tag']]
    H2, xe, ye = np.histogram2d(P['a_1'], P['A'], bins=50, range=[[0.5, 1.0], [-50, 50]])
    H2 = gaussian_filter(H2, 1.5)                 # ~3000 samples: smooth before drawing the 90% contour
    Hs = np.sort(H2.ravel())[::-1]; cdf = np.cumsum(Hs) / Hs.sum(); lev = Hs[np.searchsorted(cdf, 0.9)]
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    ax.contourf(xc, yc, H2.T, levels=[lev, H2.max() * 1.01], colors=[S.BLUE], alpha=fa)
    ax.contour(xc, yc, H2.T, levels=[lev], colors=[S.BLUE], linestyles=[ls], linewidths=1.0)
ax.axhline(0, color=S.KERR, lw=0.6, ls=(0, (1, 2)))
ax.plot([0.78], [1], 'o',   # injected a_1 = 0.78, A = 1
        color=S.BLUE, ms=3.2, mec='white', mew=0.5, zorder=5)
ax.set_xlabel(r'primary spin $\chi_1$'); ax.set_ylabel(r'$A$', labelpad=-2); ax.set_xlim(0.5, 1.0); ax.set_ylim(-50, 50)
ax.text(0.97, 0.95, 'c', transform=ax.transAxes, ha='right', va='top', weight='bold')
ax.text(0.04, 0.04, '90% regions,\nshell injected\nsolid: full band\ndashed: $f<458$ Hz', transform=ax.transAxes, ha='left', va='bottom', fontsize=5.4)
fig.subplots_adjust(left=0.065, right=0.975, bottom=0.17, top=0.97, wspace=0.08)
pos = ax.get_position(); ax.set_position([pos.x0 + 0.045, pos.y0, pos.width - 0.045, pos.height])
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, 'figures', f'inj_A50.{ext}'), dpi=250)
# companion data for the histograms (bin edges and densities)
hc = [BINS[:-1], BINS[1:]] + [np.histogram(posts[t]['A'], bins=BINS, density=True)[0] for t, *_ in RUNS if t in posts]
np.savetxt(os.path.join(HERE, 'results', 'inj_A50_histograms.csv'), np.column_stack(hc), delimiter=',', comments='', fmt='%.6g',
           header='A_lo,A_hi,' + ','.join(f'density_{t}' for t, *_ in RUNS if t in posts))
print('wrote gw/results/inj_A50_summary.{txt,md}, inj_A50_posteriors.csv, inj_A50_histograms.csv, gw/figures/inj_A50.{pdf,png}')
