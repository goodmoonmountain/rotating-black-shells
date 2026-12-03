"""Thermal-branch analog of paper Fig. fig:fit27: the Kerr spin a* that a continuum fit (and an iron-line fit) infers from the
shell, against its spin chi. (a) 1 - a* (log), as in the paper; (b) a* - chi. Thermal: solid/colored; pure AdS (paper): faint.
Data (no recomputation): tidal_ads/results/disk/fit_160x96_i<inc>.pkl (thermal; raytracing/fit_disk.py with DISK_DIR, via
tidal_ads/raytracing/fits_thermal.sh) and raytracing/results/disk/fit_160x96_i<inc>.pkl (pure AdS, paper). Continuum band
0.25-6 x spectral peak; iron line emissivity r^-3 at 27.5 deg. Kerr grid to a* = 0.9999 (triangles: fit pegged at its edge).
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_fit27_thermal.py
Writes fit27_thermal.{pdf,png} and fit27_thermal_data.{csv,md} (full data of both branches).
With --paper: the new paper's version, with (a) = (1 - a*)/(1 - chi) on a linear axis, electromagnetic/fit27.{pdf,png} + fit27_data.{csv,md}: black shell only (no pure-AdS
curves or legend entry; panel (b) y range set by the black-shell data)."""
import os, sys, pickle
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt; import matplotlib.patches
from matplotlib.lines import Line2D as L
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
PAPER = '--paper' in sys.argv
OUT, BASE = (os.path.join(HERE, 'electromagnetic'), 'fit27') if PAPER else (HERE, 'fit27_thermal')

DT = os.path.join(REPO, 'tidal_ads', 'results', 'disk'); DP = os.path.join(REPO, 'raytracing', 'results', 'disk')
INC = {'27.5': S.BLUE, '47': S.GREEN, '60': S.PURPLE}
ALL = ['27.5', '36.4', '47', '60']
rd = lambda d, inc: sorted(pickle.load(open(os.path.join(d, f'fit_160x96_i{inc}.pkl'), 'rb'))['rows'], key=lambda r: r['chi'])
# paper: continuum from tidal_ads/results/disk_fig15 (3 Dec 2026): the production 160x96 images plus fill shells 0.1-0.65 and a
# continuum Kerr grid filled below 0.7 (57 spins; tidal_ads/raytracing/fig15_continuum_fill.sh), so the production tables stay as they are
DTC = os.path.join(REPO, 'tidal_ads', 'results', 'disk_fig15') if PAPER else DT
NKC = len(pickle.load(open(os.path.join(DTC, 'fit_160x96_i27.5.pkl'), 'rb'))['kerr_spins'])
T = {i: rd(DTC, i) for i in ALL}; P = {i: rd(DP, i) for i in ALL if os.path.exists(os.path.join(DP, f'fit_160x96_i{i}.pkl'))}   # paper: no 36.4
# iron line from the 320x192 images (2 Dec 2026): at 160x96 the line fit moved by up to 0.01 with the redshift binning, at
# 320x192 by <= 0.001 (0.003 at chi = 0.3); continuum unchanged to 1e-4, so the continuum curves stay at 160x96.
# Kerr line grid at 320x192: production spins + fills (2 Dec 2026), spacing <= 0.02 from 0.04 (count printed in the data table).
F320 = pickle.load(open(os.path.join(DT, 'fit_320x192_i27.5.pkl'), 'rb')); L320 = sorted(F320['rows'], key=lambda r: r['chi'])
NK = len(F320['kerr_spins'])   # Kerr line grid (2 Dec 2026, 84 spins with the low-spin fill): dense enough that chi^2 is not interpolated across gaps
F640 = os.path.join(DT, 'fit_640x384_i27.5.pkl'); L640 = {round(r['chi'], 4): r for r in pickle.load(open(F640, 'rb'))['rows']} if os.path.exists(F640) else {}
# paper: the line curve comes from the 640x384 screen once every shell has a 640x384 image (3 Dec 2026), else from 320x192
LINE640 = PAPER and all(round(r['chi'], 4) in L640 for r in L320)
LL = sorted(L640.values(), key=lambda r: r['chi']) if LINE640 else L320
NKL = len(pickle.load(open(F640, 'rb'))['kerr_spins']) if LINE640 else NK
# the line is drawn at every shell with a 320x192 image (more than the continuum shells, 2 Dec 2026), not only at those of T
for r in T['27.5']:
    q = min(LL, key=lambda x: abs(x['chi'] - r['chi'])); assert abs(q['chi'] - r['chi']) < 1e-4
    r['a_fe'], r['peg_fe'] = q['a_fe'], q['peg_fe']

S.setup()
if PAPER:   # 3 Dec 2026 (user): only the offset chi - a*, on a log axis; (1 - a*)/(1 - chi) carried the same information
    fig, B = plt.subplots(figsize=(S.COL, 2.2)); A = plt.figure().add_subplot()   # A: scratch axis, not saved
    fig.subplots_adjust(left=0.15, right=0.97, top=0.975, bottom=0.17)
else:
    fig, (A, B) = plt.subplots(2, 1, figsize=(S.COL, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1]))
    fig.subplots_adjust(left=0.16, right=0.86, top=0.985, bottom=0.09, hspace=0.06)
LMIN = 0.235   # paper: line drawn from here; below, its offset (< 0.002) is no larger than the fit's accuracy (table has all)
# paper: (b) is the offset chi - a* (always positive for the black shell) on a log axis
dB = (lambda a, c: (1 - a) / (1 - c)) if PAPER else (lambda a, c: a - c)   # 3 Dec 2026 (user): ratio on a linear axis instead of the log offset
MS, LWC = (1.7, 0.8) if PAPER else (2.0, 1.2)   # paper: small dots, thin lines
XL = 0.07 if PAPER else 0.28
xx = np.linspace(XL, 1.0, 100)
# paper: (a) is (1 - a*)/(1 - chi), how much farther from extremality the Kerr fit places the source (1 = exact); on 1 - a*
# itself every curve hugs 1 - chi and they all lie on top of each other
fA = (lambda a, c: (1 - a) / (1 - c)) if PAPER else (lambda a, c: 1 - a)
A.plot(xx, np.ones_like(xx) if PAPER else 1 - xx, ':', c=S.INK2, lw=0.8)
if not PAPER:
    A.text(0.62, (1 - 0.62) * 1.25, r'$a_*=\chi$', color=S.INK2, fontsize=7, rotation=-12); B.axhline(0, c=S.INK2, lw=0.6, ls=':')
for inc, col in INC.items():
    for br, rows, kw in ((() if PAPER else (('pure', P[inc], dict(alpha=0.3, lw=0.9)),)) + (('thermal', T[inc], dict(lw=1.2)),)):
        for edge in ('isco', 'surface'):
            q = [r for r in rows if r['edge'] == edge]
            if not q: continue
            c = np.array([r['chi'] for r in q]); a = np.array([r['a_th'] for r in q]); pg = np.array([r['peg_th'] for r in q])
            A.plot(c[~pg], fA(a[~pg], c[~pg]), '-o', c=col, ms=2.0, mew=0, **kw); B.plot(c[~pg], dB(a[~pg], c[~pg]), '-o', c=col, ms=MS, mew=0, **({**kw, 'lw': LWC} if PAPER else kw))
            if pg.any():
                A.plot(c[pg], fA(a[pg], c[pg]), 'v', c=col, ms=3.5, mfc='white', mew=0.8, **{k: v for k, v in kw.items() if k == 'alpha'})
    if inc == '27.5':
        for br, rows, kw in ((() if PAPER else (('pure', P[inc], dict(alpha=0.3, lw=0.8)),)) + (('thermal', T[inc], dict(lw=1.0)),)):
            for edge in ('isco', 'surface'):
                q = [r for r in rows if r['edge'] == edge]
                if not q: continue
                c = np.array([r['chi'] for r in q]); a = np.array([r['a_fe'] for r in q])
                if PAPER and br == 'thermal' and edge == 'isco':   # all line shells (all have the ISCO as inner edge)
                    c = np.array([r['chi'] for r in LL]); a = np.array([r['a_fe'] for r in LL])
                if PAPER:
                    c, a = c[c >= LMIN], a[c >= LMIN]
                FE = dict(ls='-', lw=0.8, marker='o', ms=2.2, mfc='white', mec=col, mew=0.6) if PAPER else dict(ls='--')   # paper: solid with small open circles   # paper: open circles, thin line
                A.plot(c, fA(a, c), c=col, **{**kw, **FE}); B.plot(c, dB(a, c), c=col, **{**kw, **FE})
A.set_xlim(XL, 1.0); B.set_xlim(XL, 1.0)
if PAPER:
    A.set_ylim(0.97, 1.42); A.set_ylabel(r'$(1-a_*)/(1-\chi)$')
else:
    A.set_yscale('log'); A.set_ylim(3e-4, 1)
    A.set_ylabel(r'$1-a_*$ inferred by a Kerr fit')
    t = A.twinx(); t.set_yscale('log'); t.set_ylim(A.get_ylim()); t.set_yticks([1e-1, 1e-2, 1e-3]); t.set_yticklabels(['0.9', '0.99', '0.999'])
    t.minorticks_off(); t.tick_params(axis='y', labelsize=7, colors=S.INK2); t.set_ylabel(r'$a_*$', color=S.INK2, labelpad=1)
    A.tick_params(axis='y', which='both', right=False)
h = [L([], [], c=col, lw=LWC, marker='o', ms=MS, mew=0, label=rf'continuum, $i={inc}^\circ$') for inc, col in INC.items()]
h += [L([], [], c=INC['27.5'], **(dict(ls='-', lw=0.8, marker='o', ms=2.2, mfc='white', mec=INC['27.5'], mew=0.6) if PAPER else dict(lw=1.0, ls='--')), label=r'iron line, $i=27.5^\circ$')] + ([] if PAPER else
     [L([], [], c=S.INK2, lw=0.9, alpha=0.3, label='pure AdS (paper)')])
(B if PAPER else A).legend(handles=h, loc='upper left' if PAPER else 'upper left', fontsize=6.5, frameon=False)
if not PAPER: S.panel_label(A, '(a)', x=0.93)
B.set_ylabel(r'$(1-a_*)/(1-\chi)$' if PAPER else r'$a_*-\chi$'); B.set_xlabel(r'shell spin $\chi$', labelpad=1)
lo = min(min(r['a_th'] - r['chi'] for r in T[i]) for i in INC); lo = min(lo, min(r['a_fe'] - r['chi'] for r in T['27.5']))
hi = max(max(r['a_th'] - r['chi'] for r in T[i]) for i in INC); hi = max(hi, max(r['a_fe'] - r['chi'] for r in T['27.5'] if not PAPER or r['chi'] >= LMIN))   # line drawn only from LMIN
if PAPER:
    assert hi < 0, 'a* - chi must be negative (offset chi - a* > 0)'
    B.set_ylim(0.99, 1.37); B.axhline(1, c=S.INK2, lw=0.6, ls=':')   # 3 Dec 2026 (user): ratio, linear axis (log offset before)
else:
    B.set_ylim(min(-0.01, 1.3 * lo), 0.105)
if not PAPER: S.panel_label(B, '(b)', x=0.03, y=0.95)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'{BASE}.{ext}'), dpi=220 if ext == 'png' else None)
print('wrote', os.path.join(OUT, BASE + '.pdf'))

# ---- full data table (both branches, all four inclinations)
hd = ['branch', 'chi', 'edge', 'r_in', 'eta'] + sum([[f'a_cont_{i}', f'pegged_{i}', f'rms_ln_{i}'] for i in ALL], []) + ['a_Fe_27.5', 'a_Fe_pegged_27.5']
lines = []
for br, D in ((('black shell', T),) if PAPER else (('thermal', T), ('pure', P))):
    for k, r in enumerate(D['27.5']):
        rr = {i: min(D[i], key=lambda q: abs(q['chi'] - r['chi'])) for i in ALL if i in D}
        v = [br, f"{r['chi']:.4f}", r['edge'], f"{r['r_in']:.5f}", f"{r['eta']:.5f}"]
        for i in ALL: v += [f"{rr[i]['a_th']:.5f}", str(bool(rr[i]['peg_th'])), f"{rr[i]['rms_th']:.2e}"] if i in rr else ['', '', '']
        v += [f"{r['a_fe']:.5f}", str(bool(r['peg_fe']))]; lines.append(v)
open(os.path.join(OUT, BASE + '_data.csv'), 'w').write(','.join(hd) + '\n' + '\n'.join(','.join(l) for l in lines) + '\n')
md = ([f'# Data of electromagnetic/{BASE}.pdf (black shell with tides; Kerr fits)', '',
       'Kerr spin a* returned by a continuum fit (band 0.25-6 x spectral peak, fixed color correction) and by an iron-line fit',
       f'(emissivity r^-3, i = 27.5 deg) of ray-traced thin-disk spectra of the black shell: continuum from the 160x96 screen, iron line',
       f'from the {"640x384" if LINE640 else "320x192"} screen (line profiles with quadratic bin deposit; Kerr line grid of {NKL} spins, spacing <= 0.02 from 0.04); continuum Kerr grid of {NKC} spins',
       'to 0.9999 (pegged = fit at the grid edge). rms_ln = rms of ln(shell/Kerr) over the band (noise-free misfit). The figure draws',
       'i = 27.5, 47, 60 deg (continuum) and 27.5 deg (iron line); 36.4 deg is tabulated only. Rows from',
       'tidal_ads/nonpert/results/thermal_combined_pre26nov.pkl (56x32x25 to 0.95, 80x56x33 above); edge = inner edge of the disk (ISCO or',
       'surface). Continuum fits read from tidal_ads/results/disk_fig15/fit_160x96_i<inc>.pkl (production images plus fill shells and',
       'Kerr spins, tidal_ads/raytracing/fig15_continuum_fill.sh); figure by `tidal_ads/figures/fig_fit27_thermal.py --paper`.', ''] if PAPER else
      ['# Data of fit27_thermal.pdf (thermal-branch analog of paper Fig. fig:fit27)', '',
      'Kerr spin a* returned by a continuum fit (band 0.25-6 x spectral peak, fixed color correction) and by an iron-line fit',
      '(emissivity r^-3, i = 27.5 deg) of ray-traced thin-disk spectra (160x96 screen), for the thermal branch and the paper pure-AdS',
      'family (no pure-AdS fit at 36.4 deg in the paper: empty); Kerr grid of 27 spins to 0.9999 (pegged = fit at the grid edge). rms_ln = rms of ln(shell/Kerr) over the band (noise-free',
      'misfit). Thermal rows from tidal_ads/nonpert/results/thermal_combined.pkl (56x32x25 to 0.95, 80x56x33 above); edge = inner',
      'edge of the disk (ISCO or surface). Produced by tidal_ads/raytracing/{run_grid_thermal.py,fits_thermal.sh} and',
      '`tidal_ads/figures/fig_fit27_thermal.py`.', '']) + [
      '| ' + ' | '.join(hd) + ' |', '|' + '---|' * len(hd)] + ['| ' + ' | '.join(l) + ' |' for l in lines]
if PAPER:   # the iron line at every shell with a 320x192 image (the line curve of the figure), and 640x384 where computed
    md += ['', f'## Iron line at every shell, both screens (the figure draws the {"640x384" if LINE640 else "320x192"} values for chi < 0.99)', '',
           '| chi | a_Fe 320x192 | chi - a_Fe 320x192 | a_Fe 640x384 | chi - a_Fe 640x384 |', '|---|---|---|---|---|']
    for r in L320:
        q = L640.get(round(r['chi'], 4))
        md.append(f"| {r['chi']:.4f} | {r['a_fe']:.5f} | {r['chi'] - r['a_fe']:.5f} | " + (f"{q['a_fe']:.5f} | {r['chi'] - q['a_fe']:.5f} |" if q else ' |  |'))
    open(os.path.join(OUT, BASE + '_line_data.csv'), 'w').write('chi,a_Fe_320x192,a_Fe_640x384\n' + ''.join(
        f"{r['chi']:.4f},{r['a_fe']:.5f},{L640[round(r['chi'], 4)]['a_fe']:.5f}\n" if round(r['chi'], 4) in L640 else f"{r['chi']:.4f},{r['a_fe']:.5f},\n" for r in L320))
open(os.path.join(OUT, BASE + '_data.md'), 'w').write('\n'.join(md) + '\n')
for i in ALL:
    print(i, 'thermal a*-chi:', ' '.join(f"{r['chi']:.3f}:{r['a_th'] - r['chi']:+.4f}" for r in T[i]))
print('Fe 27.5 thermal a*-chi:', ' '.join(f"{r['chi']:.3f}:{r['a_fe'] - r['chi']:+.4f}" for r in T['27.5']))
