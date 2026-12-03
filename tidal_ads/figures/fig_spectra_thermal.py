"""Thermal-branch analog of paper Fig. fig:spectra (Fig. 18): thermal disk spectra and iron-line profiles of thermal shells and
of the Kerr disks that continuum fitting confuses them with, at i = 27.5 deg (dimensionless units of raytracing/fit_disk.py).
Thermal shells chi = 0.87, 0.88, 0.95, 0.9942 (solid), chosen because the iron-line fit's own a* (320x192) lies within 0.0025 of a
Kerr grid spin (0.85, 0.86, 0.94, 0.993). Panel (b) uses the 320x192 images (shells and Kerr), panel (a) the 160x96 ones. (a) dashed: Kerr spectrum interpolated to the continuum fit's a* (ln S linear in ln r_ISCO,
as fit_disk.thermal_fit; accurate for smooth spectra). (b) dashed: the Kerr GRID line profile at that spin, not interpolated --
linear interpolation of line profiles misplaces their sharp red edge (leave-one-out test: 0.5-2.7% error), which would fake
shape differences. So the difference strip shows shape differences and noise only, not a spin offset (unlike the paper figure,
which draws the grid spin nearest the continuum twin). All at the same accretion rate. Inset: peak energy of E Phi along the thermal branch (black) and pure AdS (gray, paper; the
step at chi_2). Shell spectra and lines from tidal_ads/results/disk/fit_160x96_i27.5.pkl (fit_disk.py with DISK_DIR), Kerr ones
recomputed from the Kerr disk pickles with fit_disk.thermal / fit_disk.line.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_spectra_thermal.py
Writes spectra_thermal.{pdf,png}, spectra_thermal_data.md (summary + peak energies) and spectra_thermal_data.csv (all curves)."""
import os, sys, pickle
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D as L
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
DT = os.path.join(REPO, 'tidal_ads', 'results', 'disk'); DP = os.path.join(REPO, 'raytracing', 'results', 'disk')
os.environ['DISK_DIR'] = DT
sys.path.insert(0, os.path.join(REPO, 'raytracing'))
import fit_disk as FD
FD.LINE_DEPOSIT = "tsc"                      # line profiles with quadratic deposit, as fit_320x192_i27.5 (2 Dec 2026)

rows = pickle.load(open(os.path.join(DT, 'fit_160x96_i27.5.pkl'), 'rb'))['rows']
prow = pickle.load(open(os.path.join(DP, 'fit_160x96_i27.5.pkl'), 'rb'))['rows']
_PL = matplotlib.colormaps['plasma']                 # sequential in spin: plasma over 0.05-0.80 (no pale yellow end), colour-blind safe
_C = [matplotlib.colors.to_hex(_PL(x)) for x in (0.85, 0.62, 0.40, 0.0)]   # darker at higher spin, as in fig:vlbi and fig:bubbleconv; wider step at the dark end, where plasma changes slowly
PAIRS = [(0.87, 0.85, _C[0]), (0.88, 0.86, _C[1]), (0.95, 0.94, _C[2]), (0.9942, 0.993, _C[3])]   # (chi, Kerr grid spin within 0.0025 of the 320x192 line fit's a*)
# iron line (panel b) from the 320x192 images (2 Dec 2026; at 160x96 the line fit depended on the redshift binning by up to
# 0.01); continuum (panel a) stays at 160x96, where it is converged (to 1e-4 in a*)
rows320 = pickle.load(open(os.path.join(DT, 'fit_320x192_i27.5.pkl'), 'rb'))['rows']
shellL = lambda chi: min(rows320, key=lambda r: abs(r['chi'] - chi))
shell = lambda chi: min(rows, key=lambda r: abs(r['chi'] - chi))


import glob
from isco import kerr_isco
KC = sorted([pickle.load(open(f, 'rb')) for f in glob.glob(os.path.join(DT, 'kerr_*_i27.5_160x96.pkl'))], key=lambda c: c['meta']['spin'])
KS = np.array([c['meta']['spin'] for c in KC]); KU = np.log([kerr_isco(a)['r_bl'] for a in KS])
KT = [FD.thermal(c) for c in KC]; KL = [FD.line(c) for c in KC]
KC320 = sorted([pickle.load(open(f, 'rb')) for f in glob.glob(os.path.join(DT, 'kerr_*_i27.5_320x192.pkl'))], key=lambda c: c['meta']['spin'])
KS320 = np.array([c['meta']['spin'] for c in KC320]); KL320 = [FD.line(c) for c in KC320]


def kerr_at(a, which):
    """Kerr spectrum ('S': ln S linear in u = ln r_ISCO, as fit_disk.thermal_fit) or line profile ('L': linear in u) at any spin a"""
    u = np.log(kerr_isco(a)['r_bl']); i = int(np.clip(np.searchsorted(-KU, -u) - 1, 0, len(KS) - 2)); w = (u - KU[i]) / (KU[i + 1] - KU[i])
    if which == 'S':
        return np.exp((1 - w) * np.log(np.maximum(KT[i], 1e-300)) + w * np.log(np.maximum(KT[i + 1], 1e-300)))
    return (1 - w) * KL[i] + w * KL[i + 1]


def epeak(r):
    x, y = np.log(FD.E), np.log(FD.E * r['S']); k = int(np.argmax(y))
    c2, c1, _ = np.polyfit(x[k-2:k+3], y[k-2:k+3], 2)
    return np.exp(-c1 / (2 * c2))


S.setup()
H = 5.42
fig = plt.figure(figsize=(S.COL, H))
ax_at = lambda y0, h: fig.add_axes([0.16, y0 / H, 0.81, h / H])
a3 = ax_at(0.36, 0.72); a2 = ax_at(1.08, 1.30); a0 = ax_at(2.86, 0.72); a1 = ax_at(3.90, 1.44)   # peak-energy panel dropped (27 Nov)
E, EC = FD.E, FD.EC
peak = 0; summary = []; curves = {}
for chi, ag, col in PAIRS:
    r = shell(chi); rL = shellL(chi); SK = kerr_at(r['a_th'], 'S'); LK = KL320[int(np.argmin(np.abs(KS320 - ag)))]
    assert abs(KS320[int(np.argmin(np.abs(KS320 - ag)))] - ag) < 1e-6 and abs(rL['a_fe'] - ag) < 0.0025, (chi, rL['a_fe'])
    a1.loglog(E, E * r['S'], c=col, lw=1.1); a1.loglog(E, E * SK, c=col, lw=0.9, ls='--')
    a0.plot(np.log(r['band']), 100 * r['resid'], c=col, lw=1.1)
    ls, lk = rL['L'] / rL['L'].max(), LK / LK.max()
    a2.plot(EC, ls, c=col, lw=1.1); a2.plot(EC, lk, c=col, lw=0.9, ls='--')
    k = np.ones(7) / 7; dl = np.convolve(ls - lk, k, mode='same')
    a3.plot(EC, 100 * dl, c=col, lw=1.0)
    peak = max(peak, np.max(E * r['S']))
    red = (EC > 0.45) & (EC < 0.7)
    summary.append((r['chi'], r['edge'], r['a_th'], r['rms_th'], np.max(np.abs(r['resid'])), rL['a_fe'], np.max(np.abs(dl)), np.max(np.abs(dl[red])),
                    np.std((ls - np.convolve(ls, k, mode='same'))[red]), epeak(r)))
    curves[r['chi']] = (r['S'], SK, ls, lk)
    print(f"chi={r['chi']:.4f}: continuum a*={r['a_th']:.4f} rms {r['rms_th']:.1e} max|res| {np.max(np.abs(r['resid'])):.1e}; line a*={rL['a_fe']:.4f}; "
          f"smoothed line diff vs Kerr(a_line): max {100*np.max(np.abs(dl)):.2f}%, red wing {100*np.max(np.abs(dl[red])):.2f}%")
a1.set_xlim(0.05, 6); a1.set_ylim(3e-3 * peak, 1.5 * peak)
a1.set_ylabel(r'$E\,\Phi(E)$, same $\dot M$'); a1.set_xlabel(r'$E$ (units of the flux temperature)', labelpad=1)
S.panel_label(a1, '(a) thermal spectrum', x=0.97, y=0.95, ha='right')
a0.axhline(0, c=S.MUTED, lw=0.5)
tk = [0.25, 0.5, 1, 2, 4, 6]
a0.set_xlim(np.log(0.25), np.log(6)); a0.set_ylim(-0.6, 0.6)
a0.xaxis.set_major_locator(FixedLocator(np.log(tk))); a0.xaxis.set_major_formatter(FixedFormatter([str(t) for t in tk]))
a0.xaxis.set_minor_locator(NullLocator())
a0.set_xlabel(r'$E/E_{\rm peak}$ (fit band)', labelpad=1); a0.set_ylabel(r'resid. [%]')
S.panel_label(a0, r'best Kerr fit: $\ln(\Phi_{\rm shell}/\Phi_{\rm Kerr})$', x=0.03, y=0.93, fontsize=7)
a2.set_xlim(0.25, 1.1); a2.set_ylim(0, 1.05); a2.tick_params(labelbottom=False); a2.set_ylabel('line flux (peak = 1)')
S.panel_label(a2, r'(b) iron line, emissivity $\propto r_{\rm BL}^{-3}$;' + '\n' + r'Kerr (dashed) at $a_*=0.85$, $0.86$, $0.94$, $0.993$', x=0.03, y=0.95, fontsize=7)
a3.axhline(0, c=S.MUTED, lw=0.5); a3.set_xlim(0.25, 1.1)
a3.set_xlabel(r'$E/E_{\rm line}$ (both panels)', labelpad=1); a3.set_ylabel('shell$-$Kerr\n[%]', linespacing=1.0)
h = [L([], [], c=col, lw=1.1, label=fr'$\chi={chi}$') for chi, ag, col in PAIRS]
h2 = [L([], [], c=col, lw=0.9, ls='--', label=fr"$a_*={shell(chi)['a_th']:.3f}$") for chi, ag, col in PAIRS]
leg1 = a1.legend(handles=h, loc='lower left', bbox_to_anchor=(0.0, 0.0), fontsize=6.8, title='black shell', title_fontsize=6.8)
a1.add_artist(leg1)
a1.legend(handles=h2, loc='lower right', fontsize=6.8, title='Kerr at fitted $a_*$', title_fontsize=6.8)

fig.align_ylabels([a1, a0, a2, a3])
for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, f'spectra_thermal.{ext}'), dpi=220 if ext == 'png' else None)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, 'electromagnetic', f'spectra.{ext}'), dpi=220 if ext == 'png' else None)   # paper copy
print('wrote', os.path.join(HERE, 'spectra_thermal.pdf'))

# ---- data
md = ['# Data of spectra_thermal.pdf (thermal-branch analog of paper Fig. fig:spectra, Fig. 18)', '',
      'i = 27.5 deg, continuum 160x96 screen, iron line 320x192 screen, dimensionless units of raytracing/fit_disk.py (E in units of the flux temperature, same accretion',
      'rate for all curves). Panel (a): Kerr spectrum interpolated to the continuum fit\'s spin (ln S linear in ln r_ISCO between grid',
      'spins, as fit_disk.thermal_fit). Panel (b): Kerr GRID line profile at the grid spin within 0.0025 of the LINE fit\'s own spin',
      'a*_Fe (not interpolated: interpolation misplaces the red edge), so the difference shows shape and noise only. rms_ln, max|res| = misfit of the best Kerr continuum fit over 0.25-6 x peak;',
      'line_diff = max |shell - Kerr(a*_Fe)| of the peak-normalised profiles after 7-bin smoothing (as drawn), over all energies and in',
      'the red wing 0.45-0.7 E_line; pixel_noise = rms of the unsmoothed shell profile about its smoothed version in the red wing.',
      'Full curves in spectra_thermal_data.csv. Produced by `tidal_ads/figures/fig_spectra_thermal.py`.', '',
      '| chi | edge | a*_continuum | rms_ln | max_abs_resid | a*_Fe | line_diff_max | line_diff_red | pixel_noise_red | E_peak |', '|---|---|---|---|---|---|---|---|---|---|']
md += [f"| {c:.4f} | {e} | {a:.5f} | {rm:.2e} | {mx:.2e} | {af:.5f} | {ld:.4f} | {lr:.4f} | {pn:.4f} | {ep:.4f} |" for c, e, a, rm, mx, af, ld, lr, pn, ep in summary]
open(os.path.join(HERE, 'spectra_thermal_data.md'), 'w').write('\n'.join(md) + '\n')
ch = sorted(curves); hd = ['E'] + [f'EPhi_shell_{c:.4f}' for c in ch] + [f'EPhi_kerr_at_a_cont_for_{c:.4f}' for c in ch]
with open(os.path.join(HERE, 'spectra_thermal_data.csv'), 'w') as f:
    f.write('# panel (a): E Phi on the energy grid of fit_disk.E\n' + ','.join(hd) + '\n')
    for k in range(len(E)):
        f.write(','.join([f'{E[k]:.6e}'] + [f'{E[k]*curves[c][0][k]:.6e}' for c in ch] + [f'{E[k]*curves[c][1][k]:.6e}' for c in ch]) + '\n')
    f.write('# panel (b): peak-normalised line profiles on fit_disk.EC (E/E_line)\n' +
            ','.join(['E_over_Eline'] + [f'line_shell_{c:.4f}' for c in ch] + [f'line_kerr_grid_for_{c:.4f}' for c in ch]) + '\n')
    for k in range(len(EC)):
        f.write(','.join([f'{EC[k]:.6e}'] + [f'{curves[c][2][k]:.6e}' for c in ch] + [f'{curves[c][3][k]:.6e}' for c in ch]) + '\n')
