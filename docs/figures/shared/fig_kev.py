"""paper Fig. fig:kev: black shells fitted as Kerr with the parameters of Cyg X-1 (M = 21.2 Msun, 0.03 L_Edd, f_col = 1.7,
40 log bins 0.8-10 keV, 38 dof). (a) probability that an observation rejects the Kerr fit at 95% confidence, 1% and 2% errors;
(b) E Phi of the black shell at chi_max and of the best Kerr fit, with residuals. chi^2 here is the goodness-of-fit statistic.

Data: (a) raytracing/results/disk/fit_kev_160x96_i<inc>.txt (raytracing/fit_disk_kev.py); (b) the spectra are refitted from the
disk pickles exactly as raytracing/plot_disk_kev.py panel (c) does (a few seconds; cached in docs/figures/shared/kev_spectra.npz).
The spin a Kerr fit reports is in fig_fit27.py (band 0.25-6 x peak; the keV fits agree with it to <= 0.001 in a*).
    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/fig_kev.py [--refit]   -> docs/figures/shared/kev.pdf
"""
import os, sys, re, glob, pickle
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D as L
from scipy.stats import ncx2, chi2 as chi2dist
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plotstyle as S

D = os.path.join(S.REPO, 'raytracing', 'results', 'disk')
INC = {'27.5': S.BLUE, '47': S.GREEN, '60': S.PURPLE}
CHI_SHOW = 0.938


def read_table(f):                              # = plot_disk_kev.read_table
    rows = []
    for l in open(f):
        m = re.match(r"\s*(0\.\d+)\s+(\w+)\s+([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*(>?)([\d.]+)\s+([\deE.+-]+)\s*\|\s*(>?)([\d.]+)\s+([\deE.+-]+)", l)
        if m:
            rows.append(dict(chi=float(m[1]), edge=m[2], a=float(m[6]), peg=m[5] == '>', c2=float(m[7])))
    return rows


CACHE = os.path.join(HERE, 'kev_spectra.npz')
if '--refit' in sys.argv or not os.path.exists(CACHE):
    sys.path.insert(0, os.path.join(S.REPO, 'raytracing'))
    import fit_disk as F
    from fit_disk_kev import kT_unit
    out = {}
    for inc in INC:
        row = min(pickle.load(open(os.path.join(D, f'fit_160x96_i{inc}.pkl'), 'rb'))['rows'], key=lambda q: abs(q['chi'] - CHI_SHOW))
        ks = sorted(glob.glob(os.path.join(D, f'kerr_*_i{inc}_160x96.pkl')))
        KT = sorted([(c['meta']['spin'], F.thermal(c)) for c in (pickle.load(open(k, 'rb')) for k in ks)])
        kT = kT_unit(21.2, row['eta'], 0.03, 1.7)
        eb = np.geomspace(0.8, 10, 41); ec = np.sqrt(eb[1:] * eb[:-1]) / kT
        fit = F.thermal_fit(row['S'], KT, ebins=ec)
        lnd = np.interp(np.log(ec), np.log(F.E), np.log(np.maximum(row['S'], 1e-300)))
        Ek = F.E * kT; Sd = row['S'] * F.E
        out[f'{inc}_Ek'] = Ek; out[f'{inc}_Sd'] = Sd; out[f'{inc}_Ef'] = ec * kT
        out[f'{inc}_Mf'] = np.exp(lnd - fit['resid']) * ec; out[f'{inc}_res'] = fit['resid']
        out[f'{inc}_a'] = fit['a']; out[f'{inc}_peg'] = fit['pegged']
    np.savez(CACHE, **out)
Z = np.load(CACHE)

S.setup()
fig = plt.figure(figsize=(S.COL, 4.0))
gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.72, 0.55], hspace=0.0, left=0.15, right=0.97, top=0.985, bottom=0.085)
A = fig.add_subplot(gs[0]); C = fig.add_subplot(gs[1]); Cr = fig.add_subplot(gs[2], sharex=C)
fig.subplots_adjust()
pos = A.get_position(); A.set_position([pos.x0, pos.y0 + 0.07, pos.width, pos.height - 0.07])

# (a) rejection probability
crit = chi2dist.isf(0.05, 38)
A.axvspan(S.CHI_2, S.CHI_MAX, color=S.BAND, lw=0, zorder=0)
A.axhline(5, c=S.INK2, lw=0.6, ls=':')
A.text(0.802, 7, 'chance rate, 5%', fontsize=6.5, color=S.INK2, va='bottom')
for inc, col in INC.items():
    r = read_table(os.path.join(D, f'fit_kev_160x96_i{inc}.txt'))
    ch = np.array([q['chi'] for q in r]); lam = 38 * np.array([q['c2'] for q in r]); isc = np.array([q['edge'] == 'isco' for q in r])
    for m in (isc, ~isc):
        A.plot(ch[m], 100 * ncx2.sf(crit, 38, lam[m]), '-o', c=col, lw=1.1, ms=2.2, mew=0)
        A.plot(ch[m], 100 * ncx2.sf(crit, 38, lam[m] / 4), '--', c=col, lw=0.9)
A.axvline(S.CHI_MAX, c=S.INK2, lw=0.6)
A.text(S.CHI_2 - 0.002, 60, r'$\chi_2$', ha='right', fontsize=7, color=S.INK2)
A.set_xlim(0.80, 0.945); A.set_ylim(0, 103)
A.set_xlabel(('pure-AdS-shell' if S.PURE else 'black-shell') + r' spin $\chi$', labelpad=1); A.set_ylabel('Kerr fit rejected [%]')
h = [L([], [], c=col, lw=1.1, label=rf'$i={inc}^\circ$') for inc, col in INC.items()]
h += [L([], [], c=S.INK2, lw=1.1, label='1% errors'), L([], [], c=S.INK2, lw=0.9, ls='--', label='2% errors')]
A.legend(handles=h, loc='upper left', fontsize=6.5, ncol=1, bbox_to_anchor=(0.0, 0.93), handlelength=1.6)
S.panel_label(A, '(a)', x=0.015)

# (b) spectra at chi_max and best Kerr fits; residuals below
C.axvspan(0.8, 10, color=S.BAND, lw=0, zorder=0); Cr.axvspan(0.8, 10, color=S.BAND, lw=0, zorder=0)
for inc, col in INC.items():
    Ek, Sd = Z[f'{inc}_Ek'], Z[f'{inc}_Sd']; sel = (Ek > 0.3) & (Ek < 15); norm = Sd[sel].max()
    C.loglog(Ek[sel], Sd[sel] / norm, '-', c=col, lw=1.2)
    C.loglog(Z[f'{inc}_Ef'], Z[f'{inc}_Mf'] / norm, '--', c=col, lw=0.9)
    Cr.semilogx(Z[f'{inc}_Ef'], 100 * Z[f'{inc}_res'], '-', c=col, lw=1.1)
    a = float(Z[f'{inc}_a']); peg = bool(Z[f'{inc}_peg'])
    print(inc, 'best Kerr a* =', '>0.9999' if peg else f'{a:.4f}')
C.set_ylim(1e-2, 2.5)
C.text(3.0, 1.6, 'fit band', fontsize=6.5, color=S.INK2, ha='center', va='center'); C.set_ylabel(r'$E\,\Phi$ (peak $=1$)')
plt.setp(C.get_xticklabels(), visible=False)
C.legend(handles=[L([], [], c=S.INK2, lw=1.2, label=S.SHELL + r', $\chi_{\max}$'), L([], [], c=S.INK2, lw=0.9, ls='--', label='best Kerr fit')],
         loc='lower left', fontsize=6.5, bbox_to_anchor=(0.0, -0.02))
S.panel_label(C, '(b)', x=0.015)
Cr.axhline(0, c=S.INK2, lw=0.6); Cr.set_ylabel('resid. [%]'); Cr.set_xlabel('photon energy [keV]', labelpad=1)
Cr.set_xlim(0.3, 15); Cr.set_ylim(-6, 12)
S.save(fig, 'kev')
