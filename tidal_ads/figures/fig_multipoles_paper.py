"""Thermal-family analog of paper Fig. fig:multipoles (docs/figures/shared/fig_multipoles.py), same layout and style:
(a) multipole ratios to Kerr: nonperturbative thermal family (solid; tidal_ads/nonpert/results/thermal_combined.pkl: 56x32x25 to
    chi = 0.95, then extremal continuation rows at 72x48x31 passing the thermal-quality cut) and the thermal series of the highest order
    available (dashed, Pade in chi^2 where neighbouring approximants agree to 0.5 %; the alternating series is not summed);
(b) lapse on the shell at the equator (solid) and the pole (dashed), N = At R e^T, and 2 Omega J/M with Omega the shell's
    equatorial angular velocity (the thermal shell rotates differentially, at Omega + W(y), W(equator) = 0).
The thermal family is computed to the last row of thermal_combined.pkl; its own maximum spin is not known (its matter satisfies all energy conditions).
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_multipoles_paper.py
Writes tidal_ads/figures/multipoles_paper.{pdf,png} and _data.{csv,md}."""
import os, sys, glob, re, pickle, warnings
import numpy as np
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

R = pickle.load(open(os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined.pkl'), 'rb'))
CMAX = max(float(r['chi']) for r in R)
c = np.array([r['chi'] for r in R]); g = lambda k: np.array([float(r[k]) for r in R])
MP = os.path.join(REPO, 'tidal_ads', 'results', 'mp_thermal')
NTH = max(int(re.search(r'N(\d+)\.pkl', f).group(1)) for f in glob.glob(os.path.join(MP, 'multipoles_N*.pkl')))
TH = pickle.load(open(os.path.join(MP, f'multipoles_N{NTH}.pkl'), 'rb'))


def pade(cf, Lp, Mp):
    A = np.array([[cf[Lp + 1 + i - 1 - j] if 0 <= Lp + 1 + i - 1 - j < len(cf) else 0 for j in range(Mp)] for i in range(Mp)])
    b = np.array([-cf[Lp + 1 + i] for i in range(Mp)])
    q = [1] + list(np.linalg.solve(A, b)); p = [sum(cf[k - j] * q[j] for j in range(0, min(k, Mp) + 1)) for k in range(Lp + 1)]
    return lambda t: np.polyval(p[::-1], t) / np.polyval(q[::-1], t)


def series_curve(cf, cc, tol=0.005):
    K = len(cf) - 1; t = cc**2; Lm = K // 2; main = pade(cf, Lm, K - Lm)(t)
    others = [pade(cf, Lp, Mp)(t) for Lp, Mp in ((K - 1, 1), (Lm, K - 1 - Lm), (K - 1 - Lm, Lm)) if Mp >= 1 and Lp + Mp <= K]
    spread = np.max([np.abs(o / main - 1) for o in others], axis=0)
    return main, np.cumprod(spread < tol).astype(bool)


S.setup()
fig, (a1, a2) = plt.subplots(2, 1, figsize=(S.COL, 3.9), sharex=True, gridspec_kw=dict(hspace=0.08))
for ax in (a1, a2):
    ax.axvspan(CMAX, 1, color=S.BAND, lw=0, zorder=0)
    ax.set_xlim(0, 1)
cc = np.linspace(0.0, 0.95, 300)
cols = [S.BLUE, S.RED, S.ORANGE]         # blue, magenta, orange: the palette of the other figures (colour-blind checked 28 Nov)
lab = {'M2': (r'$M_2/M_2^{\rm Kerr}$', 0.30), 'J3': (r'$J_3/J_3^{\rm Kerr}$', 0.25), 'M4': (r'$M_4/M_4^{\rm Kerr}$', 0.25)}
LOFF = {'M2': (-0.024, 'top'), 'J3': (0.032, 'bottom'), 'M4': (0.036, 'bottom')}   # M2 below its curve, others above: no label touches a neighbour
tab = {}
for (k, (txt, xl)), col in zip(lab.items(), cols):
    ok = c > (0.1 if k == 'M4' else 0.0)
    a1.plot(c[ok], g(k + '_ratio')[ok], color=col, lw=1.4)
    sv, sok = series_curve(TH[k], cc)
    xm = np.arange(0.0, 0.951, 0.1); vm, okm = series_curve(TH[k], xm)   # series as open markers, visible on top of the solid curves
    a1.plot(xm[okm], vm[okm], 'o', ms=3.2, mfc='white', mec=col, mew=0.9, zorder=5)
    yl = np.interp(xl, c[ok], g(k + '_ratio')[ok])
    a1.text(xl, yl + LOFF[k][0], txt, color=col, ha='center', va=LOFF[k][1], fontsize=8)
    tab[k] = (sv, sok)
a1.axhline(1, color=S.KERR, lw=0.8, ls='--')
a1.text(0.5, 1.005, 'Kerr', color=S.KERR, va='bottom', ha='center', fontsize=7)
a1.set_ylim(0.96, 1.62); a1.set_ylabel('ratio to Kerr (same $M$, $J$)')
from matplotlib.lines import Line2D
a1.legend([Line2D([], [], color=S.INK2, lw=1.4), Line2D([], [], ls='none', marker='o', ms=3.2, mfc='white', mec=S.INK2, mew=0.9)],
          ['nonperturbative', rf'series ($\chi^{{{NTH}}}$, Padé)'], loc='upper right', bbox_to_anchor=(0.93, 0.98), fontsize=6.5,
          frameon=False, handlelength=2.2)
# grey band: chi above the last computed row (stated in the caption)
S.panel_label(a1, '(a)', x=0.03, y=0.90)

a2.plot(c, g('N_eq'), color=S.BLUE, lw=1.3)
a2.plot(c, g('N_pole'), color=S.BLUE, lw=1.3, ls='--')
a2.plot(c, g('smarr'), color=S.RED, lw=1.3)
a2.text(0.12, 0.38, 'lapse on the shell: pole (dashed)', color=S.BLUE, fontsize=7, va='bottom')
a2.text(0.12, 0.30, 'equator', color=S.BLUE, fontsize=7, va='top')
a2.text(0.83, 0.47, r'$2\Omega_{\rm eq}J/M$', color=S.RED, fontsize=8, ha='right')
a2.axhline(1, color=S.KERR, lw=0.8, ls='--')
a2.text(0.5, 0.985, 'extremal Kerr', color=S.KERR, va='top', ha='center', fontsize=7)
a2.set_ylim(0, 1.05); a2.set_xlabel(r'$\chi=J/M^2$')
S.panel_label(a2, '(b)', x=0.03, y=0.93)
fig.subplots_adjust(left=0.14, right=0.97, top=0.985, bottom=0.095)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, f'multipoles_paper.{ext}'), dpi=200 if ext == 'png' else None)

# companion data: every nonperturbative row, and the series Pade where drawn
hdr = ['chi', 'M2_ratio', 'J3_ratio', 'M4_ratio', 'N_eq', 'N_pole', 'smarr_eq', 'M2_series', 'J3_series', 'M4_series']
rows_out = []
for i, x in enumerate(c):
    sv = []
    for k in ('M2', 'J3', 'M4'):
        v, okk = series_curve(TH[k], np.array([x])); sv.append(float(v[0]) if okk[0] else np.nan)
    rows_out.append([x] + [float(g(k)[i]) for k in ('M2_ratio', 'J3_ratio', 'M4_ratio', 'N_eq', 'N_pole', 'smarr')] + sv)
with open(os.path.join(HERE, 'multipoles_paper_data.csv'), 'w') as fh:
    fh.write(','.join(hdr) + '\n')
    for r in rows_out: fh.write(','.join('' if np.isnan(v) else f'{v:.6f}' for v in r) + '\n')
with open(os.path.join(HERE, 'multipoles_paper_data.md'), 'w') as fh:
    fh.write(f'# Thermal analog of paper fig:multipoles: nonperturbative 56x32x25, series a^{NTH} (Pade; blank where unreliable)\n\n')
    for k in ('M2', 'J3', 'M4'): fh.write(f'- {k} series in chi^2: ' + ', '.join(f'{v:+.6f}' for v in TH[k]) + '\n')
    fh.write('\n| ' + ' | '.join(hdr) + ' |\n|' + '---|' * len(hdr) + '\n')
    for r in rows_out: fh.write('| ' + ' | '.join('' if np.isnan(v) else f'{v:.5f}' for v in r) + ' |\n')
print(f'series order a^{NTH}; written', HERE)
