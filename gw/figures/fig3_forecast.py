"""Fig. 3 of the gravitational paper: when gravitational waves can tell the black shell from Kerr.

Quadrupole model: LVK's convention (TIGER map: the 2PN and 3PN coefficients of IMRPhenomXPHM's inspiral rescaled, acting below
~207 Hz), in two bands: the full band (likelihood to 2048 Hz; Kerr merger and ringdown fix masses and spins) and the inspiral
band (likelihood cut at 458 Hz, the black-shell ISCO of the primary; no use of the merger). Our analytic 2PN+3PN phase model
(phase23) serves only as validation and is not plotted (it lies between and below the two, see the data table).
(a) Separation of the black-shell prediction from Kerr, 1/sigma(A), for a GW241011-like source observed with each network
(Fisher matrix). Sources: gw/results/fisher_forecast_pv223.csv (full band, column sigma_A) and gw/results/fisher_inspiral_phase_pv223.csv
(column sigma_A_TIGER: cut band; columns sigma_A_2PN3PN, sigma_A_2PN3PN35PN: phase23 validation).
(b) The same for one event as a function of the primary's spin, all other parameters as in GW241011, for O4, A+ and A#
(gw/results/fisher_spin_scan_TIGER_{full,cut}_pv223.csv). Right axis: number N of such events needed for a 3 sigma separation
when their information is combined, N = (3 sigma(A))^2, since A is common to all events.
All Fisher matrices with IMRPhenomXPHM precession version 223 (MSA angles) and finite-difference steps x0.5 (converged;
version 320's numerical angles are not smooth in the spins; see the methods document). Zero-noise injections at O4
(version 320) gave sampled widths 1.0 (full), 1.2 (cut) and 1.4 (phase23) times these Fisher widths.
Here chi is the spin; no chi^2 fit statistic appears.
Writes fig3_forecast.{pdf,png} and fig3_forecast_data.{csv,md} next to this script.
    source ~/.venvs/blackshell/bin/activate && python3 gw/figures/fig3_forecast.py
"""
import os, sys, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

RES = os.path.join(REPO, 'gw', 'results')
short = lambda n: 'O4' if n.startswith('O4') else 'A+' if n.startswith('A+') else 'A$\\#$' if n.startswith('A#') else \
    'ET' if n.startswith('ET') else 'CE'
plain = lambda n: short(n).replace('$\\#$', '#')
FULL = list(csv.DictReader(open(os.path.join(RES, 'fisher_forecast_pv223.csv'))))
CUT = list(csv.DictReader(open(os.path.join(RES, 'fisher_inspiral_phase_pv223.csv'))))
assert [plain(r['network']) for r in FULL] == [plain(r['network']) for r in CUT]
nets = [short(r['network']) for r in FULL]
sf = np.array([float(r['sigma_A']) for r in FULL]); sc = np.array([float(r['sigma_A_TIGER']) for r in CUT])
p23 = np.array([float(r['sigma_A_2PN3PN']) for r in CUT]); p35 = np.array([float(r['sigma_A_2PN3PN35PN']) for r in CUT])
SCAN = {b: list(csv.DictReader(open(os.path.join(RES, f'fisher_spin_scan_TIGER_{b}_pv223.csv')))) for b in ('full', 'cut')}

S.setup()
plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(S.WIDE, 2.3), gridspec_kw=dict(width_ratios=[0.8, 1.25], wspace=0.24))
x = np.arange(len(nets))
for i in x:
    ax.plot([i, i], sorted([1 / sf[i], 1 / sc[i]]), color=S.BLUE, lw=2.5, alpha=0.35, solid_capstyle='butt')
ax.plot(x, 1 / sf, 'o', color=S.BLUE, ms=5, label='full band')
ax.plot(x, 1 / sc, 'o', mfc='white', mec=S.BLUE, ms=5, label='inspiral only ($f<458$ Hz)')
ax.axhspan(1e-3, 3, color=S.BAND, lw=0, zorder=0)
ax.axhline(3, color=S.MUTED, lw=0.6, ls='--', zorder=0); ax.text(-0.45, 3 * 1.12, '3$\\sigma$', fontsize=7, color=S.INK2)
for i in x:
    if i < len(x) - 1: ax.text(i + 0.2, 1 / sf[i], f'{1/sf[i]:.2g}', fontsize=7, color=S.INK2, va='center')
    else: ax.text(i - 0.2, 1 / sf[i], f'{1/sf[i]:.2g}', fontsize=7, color=S.INK2, va='center', ha='right')
ax.set_yscale('log'); ax.set_ylim(0.04, 60); ax.set_xticks(x); ax.set_xticklabels(nets); ax.set_xlim(-0.6, len(nets) - 0.4)
ax.set_ylabel(r'separation from Kerr, $1/\sigma(A)$'); ax.set_xlabel('detector network', labelpad=1)
ax.legend(loc='upper left', bbox_to_anchor=(0.1, 1.0), fontsize=7, frameon=False, handletextpad=0.2); S.panel_label(ax, '(a)', x=0.03, y=0.95)

cols = {'O4': S.MUTED, 'A+': S.BLUE, 'A$\\#$': S.RED}
for n in ('O4', 'A+', 'A$\\#$'):
    cur = {}
    for b in ('full', 'cut'):
        rr = [r for r in SCAN[b] if short(r['network']) == n]
        cur[b] = (np.array([float(r['a_1']) for r in rr]), np.array([float(r['separation']) for r in rr]))
    c = cur['full'][0]; assert np.allclose(c, cur['cut'][0])
    bx.fill_between(c, np.minimum(cur['full'][1], cur['cut'][1]), np.maximum(cur['full'][1], cur['cut'][1]),
                    color=cols[n], alpha=0.18, lw=0)
    bx.plot(c, cur['full'][1], 'o-', color=cols[n], ms=2.5, lw=1.0, label=n)
    bx.plot(c, cur['cut'][1], 'o--', color=cols[n], ms=2.5, lw=1.0, mfc='white')
bx.axvspan(0.705, 0.853, color=S.BAND, zorder=0); bx.text(0.779, 2.2, 'GW241011', ha='center', va='top', fontsize=7, color=S.INK2)
bx.set_yscale('log'); bx.set_ylim(0.018, 2.6); bx.set_xlim(0.28, 0.97)
bx.set_xlabel(r"primary's spin $\chi_1$"); bx.set_ylabel(r'separation for one event, $1/\sigma(A)$')
bx.legend(loc='upper left', bbox_to_anchor=(0.07, 1.0), fontsize=7, frameon=False, ncol=3, handlelength=1.5, columnspacing=1.0); S.panel_label(bx, '(b)', x=0.025, y=0.95)
r2 = bx.twinx(); r2.set_yscale('log'); lo, hi = bx.get_ylim(); r2.set_ylim(lo, hi)
ticks = [1, 3, 10, 30, 100, 1000, 10000]
r2.set_yticks([3 / np.sqrt(N) for N in ticks]); r2.set_yticklabels([f'{N}' for N in ticks]); r2.minorticks_off()
r2.set_ylabel(r'number of events needed for 3$\sigma$')
for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, f'fig3_forecast.{ext}'), dpi=300, bbox_inches='tight')

with open(os.path.join(HERE, 'fig3_forecast_data.csv'), 'w') as f:
    w = csv.writer(f); w.writerow(['panel', 'network', 'chi_1', 'model', 'band', 'sigma_A', 'separation', 'events_for_3sigma'])
    for i, n in enumerate(FULL):
        for mod, band, s in (('TIGER', 'full', sf[i]), ('TIGER', 'cut458', sc[i]), ('phase23 (validation)', 'cut458', p23[i]),
                             ('phase23+3.5PN (validation)', 'cut458', p35[i])):
            w.writerow(['a', plain(n['network']), 'GW241011 (max-L)', mod, band, f'{s:.4f}', f'{1/s:.3f}', f'{(3*s)**2:.2f}'])
    for b in ('full', 'cut'):
        for r in SCAN[b]:
            s = float(r['sigma_A'])
            w.writerow(['b', plain(r['network']), r['a_1'], 'TIGER', b, f'{s:.4f}', f'{1/s:.3f}', f'{(3*s)**2:.1f}'])
md = ['# Data of fig3_forecast.pdf (gravitational paper, Fig. 3)', '',
      'Fisher-matrix width sigma(A) of the black-shell amplitude A (A = 0 Kerr, A = 1 black shell) for a GW241011-like source; '
      'separation = 1/sigma(A); events for 3 sigma = (3 sigma(A))^2 for identical independent events. Quadrupole model: TIGER '
      '(LVK convention; XPHM inspiral 2PN/3PN coefficients rescaled, acting below ~207 Hz), full band (to 2048 Hz) and cut band '
      '(likelihood to 458 Hz). phase23 = our analytic 2PN+3PN phase to 458 Hz, validation only (not plotted). Sources: '
      'gw/results/fisher_forecast_pv223.csv, gw/results/fisher_inspiral_phase_pv223.csv, gw/results/fisher_spin_scan_TIGER_{full,cut}_pv223.csv. '
      'XPHM precession version 223, steps x0.5. At O4 the sampled posteriors (version 320) were 10.7 (full) and 18.0 (cut), '
      '1.0 and 1.2 times these Fisher widths. '
      'chi_1 is a spin; no chi^2 fit statistic appears.', '',
      '## (a) GW241011-like source, each network', '',
      '| network | TIGER full: sigma(A) | sep | TIGER cut: sigma(A) | sep | phase23 (validation) | sep | phase23+3.5PN | sep |',
      '|---|---|---|---|---|---|---|---|---|']
for i, n in enumerate(FULL):
    md.append(f'| {plain(n["network"])} | {sf[i]:.3f} | {1/sf[i]:.2f} | {sc[i]:.3f} | {1/sc[i]:.2f} | {p23[i]:.3f} | {1/p23[i]:.2f} | '
              f'{p35[i]:.3f} | {1/p35[i]:.2f} |')
md += ['', '## (b) one event against the primary spin (TIGER)', '',
       '| network | chi_1 | full: sigma(A) | full: events for 3 sigma | cut: sigma(A) | cut: events for 3 sigma |', '|---|---|---|---|---|---|']
cutd = {(plain(r['network']), r['a_1']): float(r['sigma_A']) for r in SCAN['cut']}
for r in SCAN['full']:
    s = float(r['sigma_A']); t = cutd[(plain(r['network']), r['a_1'])]
    md.append(f'| {plain(r["network"])} | {r["a_1"]} | {s:.3f} | {(3*s)**2:.0f} | {t:.3f} | {(3*t)**2:.0f} |')
open(os.path.join(HERE, 'fig3_forecast_data.md'), 'w').write('\n'.join(md) + '\n')
print('\n'.join(md))
