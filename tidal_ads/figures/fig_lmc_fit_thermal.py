"""Figure of the electromagnetic paper: the direct fit of LMC X-1 with the black-shell disk model, against the Kerr fit of the same data.

Data (nothing is fitted here): tidal_ads/results/xspec/lmcx1/fit_real_LMCX-1_U_thermal_all4.txt, written by
tidal_ads/xspec/fit_lmc_thermal.sh (NICER 1-10 keV + NuSTAR A/B 3-30 keV, thcomp, lines; i 36.38, M 10.91, D 48.1 kpc,
f_col 1.7; 652 channels, 638 dof), with chi^2 spin profiles of krdisk (Kerr) and thdisk (black shell). Map chi -> a*:
tidal_ads/results/disk/fit_kev_160x96_i36.4_LMCX-1.txt (ray-traced shell spectra fitted with Kerr, 0.8-10 keV).
(a) chi^2 profiles: Kerr against a*, black shell against chi. (b) The black-shell profile minus the Kerr profile read at the
Kerr spin a*(chi) that the shell mimics (cubic spline through the Kerr profile). chi^2 is the goodness of fit, chi the spin.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_lmc_fit_thermal.py
Writes tidal_ads/figures/electromagnetic/lmc_fit.{pdf,png} and lmc_fit_data.{csv,md}."""
import os, sys, re
import numpy as np
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.path.join(HERE, 'electromagnetic')
FIT = os.path.join(REPO, 'tidal_ads', 'results', 'xspec', 'lmcx1', 'fit_real_LMCX-1_U_thermal_all4.txt')
MAP = os.path.join(REPO, 'tidal_ads', 'results', 'disk', 'fit_kev_160x96_i36.4_LMCX-1.txt')

txt = open(FIT).read()
prof = {m: np.array([[float(x) for x in p.split(':')] for p in re.search(rf'^profile {m}: (.*)$', txt, re.M).group(1).split()])
        for m in ('krdisk', 'thdisk')}
best = {m: re.search(rf'^{m}\s+(?:a|chi)\s+=\s+([\d.]+).*?([\d.]+)/(\d+)', txt, re.M).groups() for m in ('krdisk', 'thdisk')}
mp = np.array([[float(l.split()[0]), float(l.split('|')[2].split()[0])] for l in open(MAP) if re.match(r'\s*0\.\d+\s+isco', l)])
a_of_chi = CubicSpline(mp[:, 0], mp[:, 1])
K, T = prof['krdisk'], prof['thdisk']
kspl = CubicSpline(K[:, 0], K[:, 1])
inK = (T[:, 0] >= mp[0, 0]) & (a_of_chi(T[:, 0]) >= K[0, 0]) & (a_of_chi(T[:, 0]) <= K[-1, 0])
pred = np.where(inK, kspl(a_of_chi(T[:, 0])), np.nan)


def pmin(P):                                   # profile minimum, parabola through the lowest three points
    k = int(np.argmin(P[:, 1])); x, y = P[k - 1:k + 2, 0], P[k - 1:k + 2, 1]; c = np.polyfit(x, y, 2)
    return -c[1] / (2 * c[0]), np.polyval(c, -c[1] / (2 * c[0]))


(ak, ck), (xt, ct) = pmin(K), pmin(T)

S.setup()
fig, (A, B) = plt.subplots(2, 1, figsize=(S.COL, 3.3), sharex=True, gridspec_kw=dict(height_ratios=[1, 0.45]))
fig.subplots_adjust(left=0.15, right=0.97, top=0.985, bottom=0.12, hspace=0.07)
X0, X1 = 0.80, 0.95
mk = (K[:, 0] >= X0 - 1e-9) & (K[:, 0] <= X1 + 1e-9); mt = (T[:, 0] >= X0 - 1e-9) & (T[:, 0] <= X1 + 1e-9)
xs = np.linspace(K[mk, 0].min(), K[mk, 0].max(), 300)
A.plot(xs, kspl(xs), '--', color=S.INK2, lw=0.9, dashes=(3, 2)); A.plot(K[mk, 0], K[mk, 1], 'o', color=S.INK2, ms=2.6, mfc='white', mew=0.7)
# the Kerr profile moved to the shell spin it mimics: K(a*(chi)) plotted against chi (what panel b subtracts)
xc = np.linspace(max(X0, T[mt & inK, 0].min()), min(X1, T[mt & inK, 0].max()), 300)
A.plot(xc, kspl(a_of_chi(xc)), color=S.ORANGE, lw=0.9, zorder=1)
A.plot(T[mt, 0], T[mt, 1], '-o', color=S.BLUE, lw=1.2, ms=2.6, mew=0, zorder=3)
A.annotate('', xy=(xt, ck - 4), xytext=(ak, ck - 4), arrowprops=dict(arrowstyle='->', color=S.INK, lw=0.7, shrinkA=0, shrinkB=0))
A.text(0.5 * (ak + xt), ck - 6, r'shift $\chi-a_*$', ha='center', va='top', fontsize=6.5)
A.set_ylim(596, 700); A.set_xlim(X0, X1)
A.set_ylabel(r'$\chi^2_{\rm fit}$ (638 dof)')
from matplotlib.lines import Line2D as L
A.legend([L([], [], color=S.INK2, lw=0.9, ls='--', dashes=(3, 2), marker='o', ms=2.6, mfc='white', mew=0.7),
          L([], [], color=S.BLUE, lw=1.2, marker='o', ms=2.6, mew=0), L([], [], color=S.ORANGE, lw=0.9)],
         [rf'Kerr disk, against $a_*$ (min. {ck:.1f} at {ak:.3f})', rf'black shell, against $\chi$ (min. {ct:.1f} at {xt:.3f})',
          r'Kerr, shifted to the $\chi$ it mimics'],
         loc='upper center', fontsize=6.5, handlelength=2.0)
S.panel_label(A, '(a)', x=0.03)
B.axhline(0, color=S.MUTED, lw=0.5, ls=':')
B.plot(T[mt & inK, 0], (T[:, 1] - pred)[mt & inK], '-o', color=S.INK, lw=1.0, ms=2.4, mew=0)
B.set_ylim(-2.5, 2.5); B.set_xlabel(r'spin: $a_*$ for Kerr, $\chi$ for the black shell', labelpad=1)
B.set_ylabel(r'$\Delta\chi^2_{\rm fit}$', fontsize=7.5)
from matplotlib.offsetbox import TextArea, HPacker, AnchoredOffsetbox   # label in the colours of the two curves of (a)
_t = lambda txt, c: TextArea(txt, textprops=dict(color=c, fontsize=8))
B.add_artist(AnchoredOffsetbox(loc='upper left', child=HPacker(children=[_t('(b) ', S.INK), _t('black shell', S.BLUE), _t(' $-$ ', S.INK),
                                 _t('shifted Kerr', S.ORANGE)], align='baseline', pad=0, sep=0), pad=0.2, frameon=False,
                               bbox_to_anchor=(0.02, 0.98), bbox_transform=B.transAxes, borderpad=0))
for ax in (A, B): ax.grid(True, color=S.GRID, lw=0.5); ax.set_axisbelow(True)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'lmc_fit.{ext}'), dpi=200 if ext == 'png' else None)

# companion data: every point
with open(os.path.join(OUT, 'lmc_fit_data.csv'), 'w') as fh:
    fh.write('model,spin,chi2,dof,a_star_of_chi,kerr_chi2_at_a_star,shell_minus_kerr\n')
    for s, c in K: fh.write(f'krdisk,{s},{c},638,,,\n')
    for (s, c), p in zip(T, pred):
        fh.write(f'thdisk,{s},{c},638,' + (f'{float(a_of_chi(s)):.5f},{p:.2f},{c - p:+.2f}\n' if np.isfinite(p) else ',,\n'))
with open(os.path.join(OUT, 'lmc_fit_data.md'), 'w') as fh:
    fh.write('# Data of electromagnetic/lmc_fit.pdf: LMC X-1 fitted with the Kerr disk and with the black-shell disk\n\n'
             'Spectra: NICER 5100070106 (1-10 keV) + NuSTAR 90801324002 FPMA/FPMB (3-30 keV), 652 channels; model '
             'constant*tbabs*smedge*(thcomp*DISK + gaussian), i 36.38 deg, M 10.91 Msun, D 48.1 kpc, f_col 1.7; 638 dof for both '
             'models. chi^2 = goodness of fit (absolute); chi = black-shell spin, a* = Kerr spin. Source: '
             '`tidal_ads/results/xspec/lmcx1/fit_real_LMCX-1_U_thermal_all4.txt` (run `MODELS=kerrbb,krdisk,bsdisk,thdisk TAG=U_thermal_all4 tidal_ads/xspec/fit_lmc_thermal.sh`). '
             'a*(chi): ray-traced map `tidal_ads/results/disk/fit_kev_160x96_i36.4_LMCX-1.txt` (0.8-10 keV). Kerr chi^2 at a*(chi): '
             'cubic spline through the Kerr profile. Generated by `tidal_ads/figures/fig_lmc_fit_thermal.py`.\n\n'
             f'Free fits: Kerr a* = {best["krdisk"][0]}, chi^2 = {best["krdisk"][1]}/{best["krdisk"][2]}; black shell chi = '
             f'{best["thdisk"][0]}, chi^2 = {best["thdisk"][1]}/{best["thdisk"][2]}. Profile minima (parabola through the lowest '
             f'three points): Kerr {ck:.2f} at a* = {ak:.4f}; black shell {ct:.2f} at chi = {xt:.4f}; Delta chi^2 = {ct - ck:+.2f}.\n\n'
             '| model | spin | chi^2 | a*(chi) | Kerr chi^2 at a*(chi) | shell - Kerr |\n|---|---|---|---|---|---|\n')
    for s, c in K: fh.write(f'| Kerr | {s} | {c} | | | |\n')
    for (s, c), p in zip(T, pred):
        fh.write(f'| black shell | {s} | {c} | ' + (f'{float(a_of_chi(s)):.4f} | {p:.1f} | {c - p:+.1f} |\n' if np.isfinite(p) else '| | |\n'))
print(f'Kerr min {ck:.2f} at {ak:.4f}; shell min {ct:.2f} at {xt:.4f}; Delta {ct - ck:+.2f}')
print('shell - Kerr at a*(chi):', ' '.join(f'{s}:{c - p:+.2f}' for (s, c), p in zip(T, pred) if np.isfinite(p) and X0 <= s <= X1))
