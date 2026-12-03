"""Thermal-family version of paper Fig. fig:lightrings (copy of docs/figures/shared/fig_lightrings.py): equatorial Boyer-Lindquist
radii against spin of the prograde/retrograde light rings and ISCOs, the shell surface, and Kerr (same M, J, dashed).
Thermal family (solid, chi = 0.02..0.988): tidal_ads/figures/data/lightrings_thermal_combined.pkl (lightrings_thermal_data.py
combined, on tidal_ads/nonpert/results/thermal_combined.pkl: 56x32 to 0.95, extremal continuations at 72x48 above, each row on
its own grid; copies of raytracing/light_rings.py, isco.py and the thresholds of plot_isco_branching.py). Drawn: the 56x32 and
72x48 rows; the two off-grid rows (48x28 at 0.9569, 64x40 at 0.9836) are tabulated only, as resolution checks against the
72x48 curve; data/lightrings_thermal_48_28.pkl gives the resolution column up to 0.95.
Pure-AdS black shell (faint): the production data raytracing/results/light_rings.pkl/.txt, isco_branching.txt, isco.pkl
(read only), drawn exactly as in the paper figure. No chi > chi_max shading (0.938 is the pure-AdS limit; reference line only).
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_lightrings_thermal.py
 -> tidal_ads/figures/lightrings_thermal.{pdf,png}, lightrings_thermal_data.{csv,md}
With --paper: the new paper's version, electromagnetic/lightrings.{pdf,png} + lightrings_data.{csv,md}: reads the family to
chi ~ 0.999 directly (fine/data/lightrings_thermal_combined.pkl, from thermal_combined_fine.pkl), no pure-AdS curves, no
pure-AdS chi_max / chi_crit marks, legend 'black shell'."""
import os, sys, pickle, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S

RES = os.path.join(REPO, 'raytracing', 'results')
PAPER = '--paper' in sys.argv
OUT, BASE = (os.path.join(HERE, 'electromagnetic'), 'lightrings') if PAPER else (HERE, 'lightrings_thermal')
r_bl = lambda rho, chi: 1.0 + np.sqrt((1.0 - chi**2) + rho**2)
rho_shell = lambda x, m: np.sqrt(np.asarray(x, float)**2 - 1.0) / m

# ---------------------------------------------------------------- pure AdS (production data, as fig_lightrings.py)
D = pickle.load(open(os.path.join(RES, 'light_rings.pkl'), 'rb'))
CHI_TOP = 0.997
E = sorted([e for e in D[('family', 56, 32)] + D[('limit', 88, 44)] if e['chi'] <= CHI_TOP], key=lambda e: e['chi'])
CHI_CRIT = None
for line in open(os.path.join(RES, 'light_rings.txt')):
    if 'chi_crit' in line and '56, 32' in line:
        CHI_CRIT = float(line.split('chi_crit = ')[1].split()[0])
chi = np.array([e['chi'] for e in E])
surf = np.array([r_bl(rho_shell(e['x_surf'], e['M']), e['chi']) for e in E])
pro = np.array([(e['chi'], r_bl(rho_shell(e['x_pro'][-1], e['M']), e['chi'])) for e in E if len(e['x_pro'])])
ret = np.array([(e['chi'], r_bl(rho_shell(e['x_retro'][-1], e['M']), e['chi'])) for e in E if len(e['x_retro'])])
r_crit = np.interp(CHI_CRIT, chi, surf); pro = np.vstack([pro, [CHI_CRIT, r_crit]])
rows = []
for ln in open(os.path.join(RES, 'isco_branching.txt')):
    p = ln.split()
    if len(p) >= 6 and p[0][0].isdigit():
        rows.append((float(p[0]), float(p[1]), float(p[2]), float(p[3]), p[4]))
ch = np.array([r[0] for r in rows]); isurf = np.array([r[1] for r in rows]); rmx = np.array([r[2] for r in rows])
rin = np.array([r[3] for r in rows]); isc = np.array([r[4] == 'isco' for r in rows])
hdr = open(os.path.join(RES, 'isco_branching.txt')).read()
chi2 = float(hdr.split('chi_2')[1].split('=')[1].split()[0])
b = np.isfinite(rmx); kb = np.where(b)[0][-1]; r_fold = 0.5 * (rin[kb] + rmx[kb])
c_isco = np.concatenate([ch[isc], [chi2]]); r_isco = np.concatenate([rin[isc], [r_fold]])
s2 = np.interp(chi2, ch, isurf); c_sur = np.concatenate([[chi2], ch[~isc]]); r_sur = np.concatenate([[s2], isurf[~isc]])
R = pickle.load(open(os.path.join(RES, 'isco.pkl'), 'rb'))
R = [e for e in R if e['chi'] <= CHI_TOP and e['retro']['kind'] == 'isco']
cr = np.array([e['chi'] for e in R]); rr = np.array([e['retro']['r_bl'] for e in R])

# ---------------------------------------------------------------- thermal
def load_th(tag, keep=None):
    fn = os.path.join(HERE, 'fine', 'data', f'lightrings_thermal_{tag}.pkl') if (PAPER and tag == 'combined') else \
         os.path.join(HERE, 'data', f'lightrings_thermal_{tag}.pkl')
    T = pickle.load(open(fn, 'rb'))
    T = sorted([e for e in T if keep is None or keep(e)], key=lambda e: e['chi'])
    q = lambda e, x: r_bl(rho_shell(x, e['M']), e['chi'])
    out = dict(chi=np.array([e['chi'] for e in T]), surf=np.array([q(e, e['x_surf']) for e in T]),
               lr_pro=np.array([q(e, e['x_pro'][-1]) if len(e['x_pro']) else np.nan for e in T]),
               lr_ret=np.array([q(e, e['x_retro'][-1]) if len(e['x_retro']) else np.nan for e in T]),
               isco_pro=np.array([e['isco']['pro'].get('r_bl', np.nan) for e in T]),
               isco_ret=np.array([e['isco']['retro'].get('r_bl', np.nan) for e in T]),
               kind_pro=[e['isco']['pro']['kind'] for e in T], dOm=np.array([e['dOm_surface_pro'] for e in T]),
               grid=[e.get('grid', None) for e in T])
    return out
MAIN = lambda e: e['grid'] == (56, 32, 25) or tuple(e['grid']) == (96, 72, 57) or (e['chi'] > 0.95 and e['grid'] == (80, 56, 33)) or tuple(e['grid']) == (80, 112, 71)   # last: fine rows (thermal_combined_fine.pkl only)
TH, TX, T48 = load_th('combined', MAIN), load_th('combined', lambda e: not MAIN(e)), load_th('48_28')
assert all(k == 'isco' for k in TH['kind_pro'] + TX['kind_pro'])
tc = TH['chi']; CHI_TOP_TH = tc[-1]

# ---------------------------------------------------------------- Kerr
def kerr_isco(c, s=+1):
    Z1 = 1 + (1 - c**2)**(1 / 3) * ((1 + c)**(1 / 3) + (1 - c)**(1 / 3)); Z2 = np.sqrt(3 * c**2 + Z1**2)
    return 3 + Z2 - s * np.sqrt((3 - Z1) * (3 + Z1 + 2 * Z2))
x = np.linspace(0.0, 1.0, 1001)
kpro = 2 * (1 + np.cos(2 / 3 * np.arccos(-x))); kret = 2 * (1 + np.cos(2 / 3 * np.arccos(x))); khor = 1 + np.sqrt(1 - x**2)
kip, kir = kerr_isco(x, +1), kerr_isco(x, -1)

S.setup()
fig, a = plt.subplots(figsize=(S.COL, 3.3))
fig.subplots_adjust(left=0.115, right=0.975, bottom=0.115, top=0.985)
LW, DSH = 1.2, (3.5, 2)
F = dict(alpha=0.28, lw=1.0)
# Kerr (dashed)
a.plot(x, kir, '--', color=S.RED, lw=LW, dashes=DSH); a.plot(x, kip, '--', color=S.BLUE, lw=LW, dashes=DSH)
a.plot(x, kret, '--', color=S.RED, lw=LW, dashes=DSH); a.plot(x, kpro, '--', color=S.BLUE, lw=LW, dashes=DSH)
a.plot(x, khor, ':', color=S.INK2, lw=LW)
# pure AdS (faint)
if not PAPER:
 a.plot(cr, rr, '-', color=S.RED, **F); a.plot(c_isco, r_isco, '-', color=S.BLUE, **F)
 a.plot(c_sur, r_sur, '-', color=S.ORANGE, solid_capstyle='butt', **F)
 a.plot(ret[:, 0], ret[:, 1], '-', color=S.RED, **F); a.plot(pro[:, 0], pro[:, 1], '-', color=S.BLUE, **F)
 a.plot(chi, surf, '-', color=S.INK, **F)
 a.plot([CHI_CRIT], [r_crit], 'o', color=S.BLUE, mfc='white', ms=3.0, mew=0.8, alpha=0.4)
# thermal (solid)
a.plot(tc, TH['isco_ret'], '-', color=S.RED, lw=LW); a.plot(tc, TH['isco_pro'], '-', color=S.BLUE, lw=LW)
a.plot(tc, TH['lr_ret'], '-', color=S.RED, lw=LW); a.plot(tc, TH['lr_pro'], '-', color=S.BLUE, lw=LW)
a.plot(tc, TH['surf'], '-', color=S.INK, lw=LW, zorder=4)
if not PAPER: a.axvline(S.CHI_MAX, color=S.MUTED, ls=':', lw=0.6, zorder=1)

a.set_xlim(0, 1); a.set_ylim(0.9, 9.4)
a.set_xlabel(r'$\chi=J/M^2$', labelpad=1); a.set_ylabel(r'equatorial radius $r_{\rm BL}/M$')
a.text(0.40, 7.62, 'retrograde ISCO', color=S.RED, fontsize=7, ha='center', va='bottom', rotation=7)
a.text(0.33, 4.86, 'prograde ISCO', color=S.BLUE, fontsize=7, ha='center', va='bottom', rotation=-16)
a.text(0.25, 3.40, 'retrograde light ring', color=S.RED, fontsize=7, ha='center', va='bottom', rotation=4)
a.text(0.47, 2.62, 'prograde light ring', color=S.BLUE, fontsize=7, ha='center', va='bottom', rotation=-5)
a.text(0.05, 2.30, 'shell surface', color=S.INK, fontsize=7, ha='left', va='bottom')
a.text(0.05, 1.86, r'Kerr horizon $r_+$', color=S.INK2, fontsize=7, ha='left', va='top')
if not PAPER: a.annotate(r'pure-AdS $\chi_{\rm crit}$', xy=(CHI_CRIT, r_crit - 0.06), xytext=(0.6, 1.3), fontsize=6.5, color=S.BLUE, alpha=0.7,
           ha='center', va='center', arrowprops=dict(arrowstyle='-', color=S.BLUE, alpha=0.5, lw=0.6, shrinkA=1, shrinkB=1))
if PAPER: a.text(0.66, 6.1, f'the prograde light ring and\nISCO stay outside the\nsurface up to $\\chi={CHI_TOP_TH:.5f}$', fontsize=6.5, color=S.INK2, ha='center', va='center', linespacing=1.0)
else: a.text(0.66, 6.1, 'thermal shell: the prograde\nlight ring and ISCO stay\noutside the surface up\nto $\\chi=0.988$', fontsize=6.5, color=S.INK2, ha='center', va='center', linespacing=1.0)
if not PAPER: a.text(S.CHI_MAX - 0.012, 9.25, r'pure-AdS $\chi_{\max}$', fontsize=6.5, color=S.MUTED, ha='right', va='top')
from matplotlib.lines import Line2D as L
a.legend(handles=[L([], [], color=S.INK2, lw=LW, label='black shell' if PAPER else 'thermal shell')] + ([] if PAPER else
                  [L([], [], color=S.INK2, lw=1.0, alpha=0.35, label='pure-AdS shell')]) +
                  [L([], [], color=S.INK2, lw=LW, ls='--', dashes=DSH, label='Kerr, same $M$, $J$')],
         loc='upper left', bbox_to_anchor=(0.0, 1.0), fontsize=7)
fig.savefig(os.path.join(OUT, BASE + '.pdf')); fig.savefig(os.path.join(OUT, BASE + '.png'), dpi=200)

# ---------------------------------------------------------------- companion data
cols = ['chi', 'grid', 'r_surf', 'r_LR_pro', 'r_LR_retro', 'r_ISCO_pro', 'r_ISCO_retro', 'dOmega+_dx_surf', 'max_abs_diff_check',
        'Kerr_r_plus', 'Kerr_LR_pro', 'Kerr_LR_retro', 'Kerr_ISCO_pro', 'Kerr_ISCO_retro']
KEYS = ('surf', 'lr_pro', 'lr_ret', 'isco_pro', 'isco_ret')
tab = []
for src, main in ((TH, True), (TX, False)):
    for i, c in enumerate(src['chi']):
        if main and c <= 0.95 + 1e-9:
            j = int(np.argmin(abs(T48['chi'] - c))); d = max(abs(src[k][i] - T48[k][j]) for k in KEYS)   # vs 48x28, same chi
        elif main:
            d = np.nan                                                                                 # 72x48: no second resolution
        else:
            d = max(abs(src[k][i] - np.interp(c, TH['chi'], TH[k])) for k in KEYS)                     # vs the 72x48 curve
        g = src['grid'][i]
        tab.append([c, 'x'.join(map(str, g)) + ('' if main else '*'), src['surf'][i], src['lr_pro'][i], src['lr_ret'][i],
                    src['isco_pro'][i], src['isco_ret'][i], src['dOm'][i], d,
                    1 + np.sqrt(1 - c * c), 2 * (1 + np.cos(2 / 3 * np.arccos(-c))), 2 * (1 + np.cos(2 / 3 * np.arccos(c))),
                    kerr_isco(c, 1), kerr_isco(c, -1)])
tab.sort(key=lambda r: (r[0], r[1]))
with open(os.path.join(OUT, BASE + '_data.csv'), 'w') as fh:
    fh.write(','.join(cols) + '\n')
    for r in tab: fh.write(','.join([f'{r[0]:.6g}', r[1]] + [f'{v:.6g}' for v in r[2:]]) + '\n')
p2 = np.polyfit(tc[-6:], TH['dOm'][-6:], 2); ext = [r.real for r in np.roots(p2) if abs(r.imag) < 1e-9 and r.real > 0.9]
with open(os.path.join(OUT, BASE + '_data.md'), 'w') as fh:
    if PAPER: fh.write(
             f'# Data of electromagnetic/{BASE}.pdf (black shell with tides and Kerr)\n\n'
             'Produced by `tidal_ads/figures/fig_lightrings_thermal.py --paper` from '
             '`tidal_ads/figures/fine/data/lightrings_thermal_combined.pkl` (lightrings_thermal_data.py combined, on '
             '`tidal_ads/nonpert/results/thermal_combined_fine.pkl`; see fine/README.md) and data/lightrings_thermal_48_28.pkl '
             '(resolution check). All radii are equatorial Boyer-Lindquist radii r_BL/M = 1 + sqrt(1 - chi^2 + rho^2/M^2), chi = J/M^2. '
             'Drawn (solid): the rows on 56x32x25 (chi <= 0.95), 80x56x33 (0.95 < chi < 0.9912) and 80x112x71 (0.9912 to 0.99897); '
             'rows marked * are not drawn (resolution checks). Kerr (dashed, same M and J) and the Kerr horizon r_+ (dotted) are analytic. '
             '`dOmega+_dx_surf` = dOmega_+/dx at the shell surface (the prograde light ring lies outside the surface while it is > 0). '
             '`max_abs_diff_check` = largest difference of the five radii: chi <= 0.95 against the 48x28 solution at the same chi; '
             '* rows against the drawn curve interpolated to their chi; nan where no second resolution is stored here '
             '(the 80x112x71 rows agree with 72x96x61 to < 1e-6, nonpert/results/fine_rows.md).\n\n'
             f'Thresholds (chi <= {CHI_TOP_TH:.5f}): chi_crit - none (dOmega_+/dx at the surface stays > 0, {TH["dOm"][-1]:.4e} at {CHI_TOP_TH:.5f}; '
             f'a quadratic extrapolation of the last six rows reaches zero at chi = {ext[0] if ext else float("nan"):.5f}); chi_1, chi_2 - none '
             '(the prograde ISCO is an ISCO at every row, no unstable band, no jump to the surface).\n\n')
    else: fh.write('# Data of lightrings_thermal.pdf (thermal-family version of paper Fig. fig:lightrings)\n\n'
             'Produced by `tidal_ads/figures/lightrings_thermal_data.py` (56x32 and 48x28 thermal rows) and '
             '`fig_lightrings_thermal.py`. All radii are equatorial Boyer-Lindquist radii r_BL/M = 1 + sqrt(1 - chi^2 + rho^2/M^2). '
             '`dOmega+_dx_surf` = dOmega_+/dx at the shell surface (the prograde light ring lies outside the surface while it is > 0); '
             '`grid` = (Ns x Ny x Nu) of the row (thermal_combined.pkl: 56x32x25 up to 0.95, extremal continuations at 72x48x31 '
             'above; rows marked * (48x28x21 at 0.9569, 64x40x29 at 0.9836) are not drawn, they are resolution checks). '
             '`max_abs_diff_check` = largest difference of the five thermal radii: chi <= 0.95 against the 48x28 solution at the '
             'same chi; * rows against the drawn 72x48 curve interpolated to their chi; nan for the 72x48 rows.\n\n'
             f'Thresholds (thermal, chi <= {CHI_TOP_TH:.3f}): chi_crit - none (dOmega_+/dx at the surface stays > 0, {TH["dOm"][-1]:.4f} at {CHI_TOP_TH:.3f}; '
             f'a quadratic extrapolation of the last six rows reaches zero at chi = {ext[0] if ext else float("nan"):.3f}); chi_1, chi_2 - none '
             '(the prograde ISCO is an ISCO at every row, no unstable band, no jump to the surface; no timelike circular orbits at '
             'the surface since the light ring is outside it). Pure AdS (production): chi_crit = 0.6987, chi_1 = 0.8233, chi_2 = 0.8822.\n\n'
             'The faint pure-AdS curves are the production data (raytracing/results/light_rings.pkl, isco_branching.txt, isco.pkl) and '
             'are tabulated in raytracing/results/light_rings.txt, isco_branching.txt and isco.txt.\n\n')
    fh.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
    for r in tab:
        fh.write('| ' + ' | '.join([f'{r[0]:.4f}', r[1]] + [f'{v:.5f}' for v in r[2:7]] + [f'{r[7]:.4e}', f'{r[8]:.1e}'] +
                                   [f'{v:.5f}' for v in r[9:]]) + ' |\n')
for c in (0.5, 0.7, 0.9, 0.95, 0.97, 0.988):
    i = int(np.argmin(abs(tc - c)))
    print(f'chi={c}: thermal surf {TH["surf"][i]:.4f} LRpro {TH["lr_pro"][i]:.4f} ISCOpro {TH["isco_pro"][i]:.4f} (Kerr {kerr_isco(c):.4f}); '
          f'pure surf {np.interp(c, chi, surf):.4f} LRpro {np.interp(c, pro[:-1, 0], pro[:-1, 1]) if c < CHI_CRIT else float("nan"):.4f} '
          f'ISCOpro {np.interp(c, c_isco, r_isco) if c < chi2 else float("nan"):.4f}')
print('extrapolated thermal chi_crit', ext)
for i in range(len(tc) - 4, len(tc)):
    print(f"chi={tc[i]:.4f} {TH['grid'][i]}: r_surf {TH['surf'][i]:.5f} r_LRpro {TH['lr_pro'][i]:.5f} gap {TH['lr_pro'][i]-TH['surf'][i]:.5f} "
          f"dOm+ {TH['dOm'][i]:.4e} ISCOpro {TH['isco_pro'][i]:.5f} gap {TH['isco_pro'][i]-TH['surf'][i]:.5f}")
for i in range(len(TX['chi'])):
    print('check row', TX['chi'][i], TX['grid'][i], {k: round(float(TX[k][i] - np.interp(TX['chi'][i], tc, TH[k])), 6) for k in KEYS})
