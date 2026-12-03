"""paper Fig. fig:lightrings (merges the former fig:lightrings and panel (a) of fig:isco): equatorial radii against spin.

Prograde and retrograde light rings and ISCOs of the black shell (solid) and of Kerr with the same M, J (dashed), with the
surface of the shell and the Kerr horizon, all as Boyer-Lindquist radii on the equator.
Colour = direction (blue prograde, rose retrograde); line weight = kind (thick ISCO, thin light ring); every curve is labelled.
Data (no recomputation): raytracing/results/light_rings.pkl (light_rings.py), raytracing/results/isco_branching.txt
(prograde ISCO / surface branch, plot_isco_branching.py) and raytracing/results/isco.pkl (retrograde ISCO, isco.py);
Kerr analytic. The old single-purpose versions are fig_lightrings_old.py and fig_isco_old.py.
    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/fig_lightrings.py
"""
import os, sys, pickle, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plotstyle as S

RES = os.path.join(S.REPO, 'raytracing', 'results')

# ---------------------------------------------------------------- light rings (as fig_lightrings_old.py)
D = pickle.load(open(os.path.join(RES, 'light_rings.pkl'), 'rb'))
CHI_TOP = 0.997                                    # last chi where the solutions are accurate (vacuum residual ~5e-4)
E = sorted([e for e in D[('family', 56, 32)] + D[('limit', 88, 44)] if e['chi'] <= CHI_TOP], key=lambda e: e['chi'])
CHI_CRIT = None
for line in open(os.path.join(RES, 'light_rings.txt')):
    if 'chi_crit' in line and '56, 32' in line:
        CHI_CRIT = float(line.split('chi_crit = ')[1].split()[0])
r_bl = lambda rho, chi: 1.0 + np.sqrt((1.0 - chi**2) + rho**2)
rho_shell = lambda x, m: np.sqrt(np.asarray(x, float)**2 - 1.0) / m
chi = np.array([e['chi'] for e in E])
surf = np.array([r_bl(rho_shell(e['x_surf'], e['M']), e['chi']) for e in E])
pro = np.array([(e['chi'], r_bl(rho_shell(e['x_pro'][-1], e['M']), e['chi'])) for e in E if len(e['x_pro'])])
ret = np.array([(e['chi'], r_bl(rho_shell(e['x_retro'][-1], e['M']), e['chi'])) for e in E if len(e['x_retro'])])
r_crit = np.interp(CHI_CRIT, chi, surf); pro = np.vstack([pro, [CHI_CRIT, r_crit]])

# ---------------------------------------------------------------- ISCOs (as fig_isco_old.py, panel a)
def kerr_isco(c, s=+1):
    Z1 = 1 + (1 - c**2)**(1 / 3) * ((1 + c)**(1 / 3) + (1 - c)**(1 / 3)); Z2 = np.sqrt(3 * c**2 + Z1**2)
    return 3 + Z2 - s * np.sqrt((3 - Z1) * (3 + Z1 + 2 * Z2))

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

# ---------------------------------------------------------------- Kerr
x = np.linspace(0.0, 1.0, 1001)
kpro = 2 * (1 + np.cos(2 / 3 * np.arccos(-x))); kret = 2 * (1 + np.cos(2 / 3 * np.arccos(x))); khor = 1 + np.sqrt(1 - x**2)
kip, kir = kerr_isco(x, +1), kerr_isco(x, -1)

S.setup()
fig, ax = plt.subplots(figsize=(S.COL, 3.3))
fig.subplots_adjust(left=0.115, right=0.975, bottom=0.115, top=0.985)
a = ax
LWI, LWL, DSH = 1.5, 0.9, (3.5, 2)
LW = 1.2
a.axvspan(S.CHI_MAX, 1, color=S.BAND, lw=0, zorder=0)
# Kerr (dashed)
a.plot(x, kir, '--', color=S.RED, lw=LW, dashes=DSH); a.plot(x, kip, '--', color=S.BLUE, lw=LW, dashes=DSH)
a.plot(x, kret, '--', color=S.RED, lw=LW, dashes=DSH); a.plot(x, kpro, '--', color=S.BLUE, lw=LW, dashes=DSH)
a.plot(x, khor, ':', color=S.INK2, lw=LW)
# black shell (solid): ISCOs thick, light rings thin
a.plot(cr, rr, '-', color=S.RED, lw=LW)
a.plot(c_isco, r_isco, '-', color=S.BLUE, lw=LW)
a.plot([chi2, chi2], [r_fold, s2], ':', color=S.ORANGE, lw=LW)
a.plot(c_sur, r_sur, '-', color=S.ORANGE, lw=LW, solid_capstyle='butt', zorder=5)
a.plot(ret[:, 0], ret[:, 1], '-', color=S.RED, lw=LW)
a.plot(pro[:, 0], pro[:, 1], '-', color=S.BLUE, lw=LW)
a.plot(chi, surf, '-', color=S.INK, lw=LW, zorder=4)
a.axvline(CHI_CRIT, color=S.MUTED, ls=':', lw=0.7, zorder=1)
a.plot([CHI_CRIT], [r_crit], 'o', color=S.BLUE, mfc='white', ms=3.5, mew=1, zorder=5)

a.set_xlim(0, 1); a.set_ylim(0.9, 9.4)
a.set_xlabel(r'$\chi=J/M^2$', labelpad=1); a.set_ylabel(r'equatorial radius $r_{\rm BL}/M$')
# direct labels
a.text(0.40, 7.62, 'retrograde ISCO', color=S.RED, fontsize=7, ha='center', va='bottom', rotation=7)
a.text(0.24, 5.12, 'prograde ISCO', color=S.BLUE, fontsize=7, ha='center', va='bottom', rotation=-16)
a.text(0.25, 3.40, 'retrograde light ring', color=S.RED, fontsize=7, ha='center', va='bottom', rotation=4)
a.text(0.47, 2.62, 'prograde light ring', color=S.BLUE, fontsize=7, ha='center', va='bottom', rotation=-5)
a.text(0.05, 2.30, 'shell surface', color=S.INK, fontsize=7, ha='left', va='bottom')
a.text(0.05, 1.86, r'Kerr horizon $r_+$', color=S.INK2, fontsize=7, ha='left', va='top')
a.annotate('disk to the surface', xy=(0.905, 1.62), xytext=(0.76, 1.12), fontsize=6.5, color='#8f3a0e', ha='center',
           va='center', arrowprops=dict(arrowstyle='-', color='#8f3a0e', lw=0.6, shrinkA=1, shrinkB=1))
a.text(CHI_CRIT - 0.012, 9.25, r'$\chi_{\rm crit}$', fontsize=7, color=S.BLUE, ha='right', va='top')
a.text(S.CHI_MAX + 0.031, 7.3, r'$\chi>\chi_{\max}$', fontsize=6.5, color=S.INK2, ha='center', va='top', rotation=90)
from matplotlib.lines import Line2D as L
a.legend(handles=[L([], [], color=S.INK2, lw=LW, label=S.SHELL),
                  L([], [], color=S.INK2, lw=LW, ls='--', dashes=DSH, label='Kerr, same $M$, $J$')],
         loc='upper left', bbox_to_anchor=(0.0, 1.0), fontsize=7)

# ---------------------------------------------------------------- inset (App. G of the electromagnetic paper only, PURE_ADS=1):
# the light ring meeting the surface at chi_crit and the inner edge of a disk jumping to the surface (the former panel (a)
# of fig_isco.py), in one zoom.
if S.PURE:
    from matplotlib.patches import Rectangle
    X0, X1, Y0, Y1 = 0.60, 0.95, 1.30, 2.55
    chi1 = float(hdr.split('chi_1')[1].split('=')[1].split()[0])
    rmx_b = np.concatenate([[np.interp(chi1, ch, isurf)], rmx[b], [r_fold]])
    rin_b = np.concatenate([[np.interp(chi1, ch, rin)], rin[b], [r_fold]])
    cb = np.concatenate([[chi1], ch[b], [chi2]]); surf_b = np.interp(cb, ch, isurf)
    a.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fill=False, ec=S.INK2, lw=0.5, zorder=6))
    ins = a.inset_axes([0.425, 0.455, 0.505, 0.33])
    ins.axvspan(S.CHI_MAX, 1, color=S.BAND, lw=0, zorder=0)
    ins.fill_between(cb, surf_b, rmx_b, color=S.LIGHTBLUE, lw=0, zorder=1)
    ins.fill_between(cb, rmx_b, rin_b, facecolor=S.LIGHTORANGE, edgecolor=S.ORANGE, hatch='////', lw=0, zorder=1)
    ins.plot(cb, rmx_b, '-', c=S.ORANGE, lw=0.6, zorder=2)
    ins.plot(x, kip, '--', color=S.BLUE, lw=0.9, dashes=DSH); ins.plot(x, kpro, '--', color=S.BLUE, lw=0.9, dashes=DSH)
    ins.plot(x, khor, ':', color=S.INK2, lw=0.9)
    ins.plot(c_isco, r_isco, '-', color=S.BLUE, lw=1.1, zorder=3)
    ins.plot(pro[:, 0], pro[:, 1], '-', color=S.BLUE, lw=1.1, zorder=3)
    ins.plot([chi2, chi2], [r_fold, s2], ':', color=S.ORANGE, lw=1.0)
    ins.plot(c_sur, r_sur, '-', color=S.ORANGE, lw=2.0, solid_capstyle='butt', zorder=5)
    ins.plot(chi, surf, '-', color=S.INK, lw=0.9, zorder=4)
    ins.plot([CHI_CRIT], [r_crit], 'o', color=S.BLUE, mfc='white', ms=3.2, mew=0.9, zorder=6)
    for v, lab in ((CHI_CRIT, r'$\chi_{\rm crit}$'), (chi1, r'$\chi_1$'), (chi2, r'$\chi_2$')):
        ins.axvline(v, c=S.MUTED, lw=0.5, ls='--', zorder=0)
        ins.text(v, Y1 + 0.03, lab, ha='center', va='bottom', fontsize=6.5, color=S.INK)
    ins.text(0.79, 2.27, 'ISCO', fontsize=6, color='#174a7c', ha='center', va='bottom', rotation=-22)
    xl = 0.635; yl = np.interp(xl, pro[:, 0], pro[:, 1])
    ins.annotate('light ring', xy=(xl, yl), xytext=(0.655, 2.40), fontsize=6, color='#174a7c', ha='center', va='center',
                 arrowprops=dict(arrowstyle='-', color='#174a7c', lw=0.5, shrinkA=1, shrinkB=0))
    ins.annotate('surface', xy=(0.75, np.interp(0.75, chi, surf)), xytext=(0.72, 1.50), fontsize=6, color=S.INK,
                 ha='center', va='center', arrowprops=dict(arrowstyle='-', color=S.INK, lw=0.5, shrinkA=1, shrinkB=0))
    ins.set_xlim(X0, X1); ins.set_ylim(Y0, Y1)
    ins.set_xticks([0.7, 0.8, 0.9]); ins.set_yticks([1.5, 2.0, 2.5])
    ins.tick_params(labelsize=6, length=2, pad=1.5)
    for sp in ins.spines.values():
        sp.set_linewidth(0.6)
    a.annotate('', xy=(0.425, 0.455), xytext=(X0, Y1), xycoords='axes fraction', textcoords='data',
               arrowprops=dict(arrowstyle='-', color=S.INK2, lw=0.4, shrinkA=0, shrinkB=0))
S.save(fig, 'fig_lightrings')
