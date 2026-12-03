"""Analog of paper fig:isco (docs/figures/shared/fig_isco.py) for the thermal branch: inner edge of a thin disk against spin.
(a) Zoom: surface of the thermal shell (black), prograde light ring (thin blue; timelike circular orbits exist only outside
    it, so between surface and light ring there are none: grey), prograde ISCO (thick blue), Kerr ISCO (dashed), Kerr horizon
    (dotted). Pure AdS faint: its ISCO, its unstable and inner stable bands between chi_1 and chi_2, its surface as inner edge.
    The thermal branch has no surface branch and no jump: the light ring stays outside the surface, so no circular orbit
    reaches the surface, and E_c(r) has a single minimum (the ISCO) at every row.
(b) Binding energy 1 - E at the inner edge (thin-disk efficiency): thermal prograde (blue) and retrograde (red), Kerr
    (dashed), pure AdS prograde faint (with its jump to the surface at chi_2).
Data: tidal_ads/figures/data/isco_thermal.pkl (isco_thermal_data.py), data/lightrings_thermal_combined.txt (light ring);
pure AdS: raytracing/results/isco_branching.txt (read-only). Writes isco_thermal.{pdf,png} and isco_thermal_data.{csv,md}.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_isco_thermal.py"""
import os, sys, pickle
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S


def kerr_isco(chi, s=+1):
    Z1 = 1 + (1 - chi**2)**(1 / 3) * ((1 + chi)**(1 / 3) + (1 - chi)**(1 / 3)); Z2 = np.sqrt(3 * chi**2 + Z1**2)
    r = 3 + Z2 - s * np.sqrt((3 - Z1) * (3 + Z1 + 2 * Z2))
    E = (r**1.5 - 2 * np.sqrt(r) + s * chi) / (r**0.75 * np.sqrt(r**1.5 - 3 * np.sqrt(r) + 2 * s * chi))
    return r, 1 - E


# thermal
I = pickle.load(open(os.path.join(HERE, 'data', 'isco_thermal.pkl'), 'rb'))
tc = np.array([e['chi'] for e in I]); ts = np.array([e['r_surf'] for e in I])
tip = np.array([e['pro'].get('r_bl', np.nan) for e in I]); tep = np.array([e['pro'].get('eff', np.nan) for e in I])
tir = np.array([e['retro'].get('r_bl', np.nan) for e in I]); ter = np.array([e['retro'].get('eff', np.nan) for e in I])
assert all(e['pro']['kind'] == 'isco' and len(e['pro']['turning']) == 1 for e in I), 'a thermal row has a surface branch'
lr = np.loadtxt(os.path.join(HERE, 'data', 'lightrings_thermal_combined.txt'), skiprows=2, usecols=(0, 2), comments=('c', 'k'))
lc, llr = lr[:, 0], lr[:, 1]
# pure AdS (production table)
P = []
for ln in open(os.path.join(REPO, 'raytracing', 'results', 'isco_branching.txt')):
    p = ln.split()
    if len(p) >= 6 and p[0][0].isdigit():
        P.append((float(p[0]), float(p[1]), float(p[2]), float(p[3]), p[4], float(p[5])))
pc = np.array([r[0] for r in P]); psurf = np.array([r[1] for r in P]); prmx = np.array([r[2] for r in P])
prin = np.array([r[3] for r in P]); pisc = np.array([r[4] == 'isco' for r in P]); peff = np.array([r[5] for r in P])
hdr = open(os.path.join(REPO, 'raytracing', 'results', 'isco_branching.txt')).read()
chi1 = float(hdr.split('chi_1')[1].split('=')[1].split()[0]); chi2 = float(hdr.split('chi_2')[1].split('=')[1].split()[0])

xk = np.linspace(0, 0.9995, 800); rkp, ekp = kerr_isco(xk, +1); rkr, ekr = kerr_isco(xk, -1); rh = 1 + np.sqrt(1 - xk**2)
FAINT = dict(alpha=0.35)
S.setup()
fig = plt.figure(figsize=(S.COL, 3.9))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.95], hspace=0.30, left=0.135, right=0.97, top=0.945, bottom=0.10)
a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

# (a) zoom
m = (tc >= 0.78)
lri = np.interp(tc, lc, llr)
a.fill_between(tc[m], ts[m], lri[m], facecolor='#ececec', edgecolor=S.MUTED, hatch='\\\\\\\\', lw=0, zorder=1)
a.plot(tc[m], lri[m], '-', c=S.BLUE, lw=0.8, zorder=2)
a.plot(tc[m], tip[m], '-', c=S.BLUE, lw=1.5, zorder=3)
a.plot(tc[m], ts[m], '-', c=S.INK, lw=0.9, zorder=4)
a.plot(xk, rkp, '--', c=S.BLUE, lw=1.0)
a.plot(xk, rh, ':', c=S.INK2, lw=0.9)
pm = (pc >= 0.78)
a.plot(pc[pm & pisc], prin[pm & pisc], '-', c=S.BLUE, lw=1.2, **FAINT)
a.plot(pc[pm & ~pisc], psurf[pm & ~pisc], '-', c=S.ORANGE, lw=2.2, solid_capstyle='butt', **FAINT)
bnd = np.isfinite(prmx) & pm
a.fill_between(pc[bnd], prmx[bnd], prin[bnd], color=S.LIGHTORANGE, lw=0, alpha=0.45, zorder=0)
DKBLUE = '#174a7c'
a.text(0.905, 2.52, 'ISCO', fontsize=8, color=DKBLUE, ha='left', va='bottom', rotation=-22)
a.text(0.975, 2.05, 'Kerr ISCO', fontsize=7, color=DKBLUE, ha='right', va='bottom', rotation=-35)
a.annotate('no circular orbits\n(inside the light ring)', xy=(0.80, 1.80), xytext=(0.845, 1.30), fontsize=7, color=S.INK2,
           ha='center', va='center', linespacing=0.95, arrowprops=dict(arrowstyle='-', color=S.INK2, lw=0.6))
a.text(0.802, 2.70, 'pure AdS (faint)', fontsize=6.5, color=S.INK2, ha='left', va='center')
a.set_xlim(0.78, 1.0); a.set_ylim(1.1, 3.3); a.set_ylabel(r'$r_{\rm BL}/M$ (equator)')
a.tick_params(labelsize=7.5); a.set_xticks([0.80, 0.85, 0.90, 0.95, 1.00])
S.panel_label(a, '(a)')

# (b) efficiency
b.axhline(1 - 1 / np.sqrt(3), c=S.MUTED, lw=0.6, ls=':')
b.text(0.40, 1 - 1 / np.sqrt(3) + 0.008, r'extremal Kerr, $1-1/\sqrt{3}$', fontsize=6.5, color=S.INK2, va='bottom')
b.plot(xk, ekr, '--', c=S.RED, lw=0.9); b.plot(tc, ter, '-', c=S.RED, lw=1.3)
b.plot(xk, ekp, '--', c=S.BLUE, lw=0.9); b.plot(tc, tep, '-', c=S.BLUE, lw=1.3)
b.plot(pc[pisc], peff[pisc], '-', c=S.BLUE, lw=1.1, **FAINT)
b.plot(pc[~pisc], peff[~pisc], '-', c=S.ORANGE, lw=1.4, **FAINT)
b.text(0.30, 0.088, 'prograde', fontsize=7, color=S.BLUE, va='bottom')
b.text(0.30, -0.012, 'retrograde', fontsize=7, color=S.RED, va='bottom')
b.set_xlim(0, 1.0); b.set_ylim(-0.02, 0.5); b.set_ylabel(r'$1-E$ at the inner edge')
S.panel_label(b, '(b)')
for x in (a, b):
    x.set_xlabel(r'$\chi=J/M^2$', labelpad=1)
from matplotlib.lines import Line2D as L
b.legend(handles=[L([], [], c=S.INK2, lw=1.3, label='thermal shell'), L([], [], c=S.INK2, lw=0.9, ls='--', label='Kerr'),
                  L([], [], c=S.INK2, lw=1.1, alpha=0.35, label='pure AdS')], loc='upper left', bbox_to_anchor=(0.0, 0.86), fontsize=7)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(HERE, f'isco_thermal.{ext}'), dpi=220 if ext == 'png' else None)

# data
hdrs = ['chi', 'grid', 'r_surf', 'r_LR_pro', 'r_isco_pro', 'eff_pro', 'r_isco_retro', 'eff_retro', 'Kerr_r_isco_pro', 'Kerr_eff_pro']
lines = []
for i, e in enumerate(I):
    rk, ek = kerr_isco(e['chi'], +1)
    lines.append([f"{e['chi']:.6f}", 'x'.join(map(str, e['grid'])), f"{ts[i]:.5f}", f"{lri[i]:.5f}", f"{tip[i]:.5f}", f"{tep[i]:.5f}",
                  f"{tir[i]:.5f}", f"{ter[i]:.5f}", f"{rk:.5f}", f"{ek:.5f}"])
open(os.path.join(HERE, 'isco_thermal_data.csv'), 'w').write(','.join(hdrs) + '\n' + '\n'.join(','.join(l) for l in lines) + '\n')
md = ['# Inner edge of a thin disk, thermal branch (isco_thermal.pdf)', '',
      'Every row: prograde kind = isco with a single turning point of E_c(r) (no surface branch, no unstable band, no jump);',
      'no timelike circular orbits at the surface (D_surf < 0), because the prograde light ring lies outside it.',
      f'Pure AdS for comparison: chi_1 = {chi1}, chi_2 = {chi2} (raytracing/results/isco_branching.txt).', '',
      '| ' + ' | '.join(hdrs) + ' |', '|' + '---|' * len(hdrs)] + ['| ' + ' | '.join(l) + ' |' for l in lines]
open(os.path.join(HERE, 'isco_thermal_data.md'), 'w').write('\n'.join(md) + '\n')
for c0 in (0.5, 0.7, 0.9, 0.95, 0.99):
    i = int(np.argmin(np.abs(tc - c0))); rk, ek = kerr_isco(tc[i], +1)
    print(f"chi={tc[i]:.4f}: ISCO {tip[i]:.4f} (Kerr {rk:.4f}), eff {tep[i]:.4f} (Kerr {ek:.4f}), LR {lri[i]:.4f}, surf {ts[i]:.4f}")

# ---- panel (a) alone, thermal only (no pure AdS): isco_thermal_a.{pdf,png}
fig2, a2 = plt.subplots(1, 1, figsize=(S.COL, 2.25))
a2.fill_between(tc[m], ts[m], lri[m], facecolor='#ececec', edgecolor=S.MUTED, hatch='\\\\\\\\', lw=0, zorder=1)
a2.plot(tc[m], lri[m], '-', c=S.BLUE, lw=0.8, zorder=2)
a2.plot(tc[m], tip[m], '-', c=S.BLUE, lw=1.5, zorder=3)
a2.plot(tc[m], ts[m], '-', c=S.INK, lw=0.9, zorder=4)
a2.plot(xk, rkp, '--', c=S.BLUE, lw=1.0)
a2.plot(xk, rh, ':', c=S.INK2, lw=0.9)
a2.text(0.905, 2.52, 'ISCO', fontsize=8, color=DKBLUE, ha='left', va='bottom', rotation=-22)
a2.text(0.975, 2.05, 'Kerr ISCO', fontsize=7, color=DKBLUE, ha='right', va='bottom', rotation=-35)
a2.text(0.80, 1.935, 'prograde light ring', fontsize=7, color=DKBLUE, ha='left', va='bottom', rotation=-7)
a2.text(0.80, 1.712, 'surface', fontsize=7, color=S.INK, ha='left', va='top', rotation=-6)
a2.text(0.845, 1.42, r'Kerr horizon $r_+$', fontsize=7, color=S.INK2, ha='left', va='top', rotation=-8)
a2.annotate('no circular orbits', xy=(0.885, 1.64), xytext=(0.900, 1.98), fontsize=7, color=S.INK2, ha='center', va='center',
            arrowprops=dict(arrowstyle='-', color=S.INK2, lw=0.6))
a2.set_xlim(0.78, 1.0); a2.set_ylim(1.1, 3.3); a2.set_xticks([0.80, 0.85, 0.90, 0.95, 1.00])
a2.set_ylabel(r'$r_{\rm BL}/M$ (equator)'); a2.set_xlabel(r'$\chi=J/M^2$', labelpad=1)
from matplotlib.lines import Line2D as L2
a2.legend(handles=[L2([], [], c=S.INK2, lw=1.3, label='thermal shell'), L2([], [], c=S.INK2, lw=0.9, ls='--', label='Kerr')],
          loc='upper right', fontsize=7)
fig2.subplots_adjust(left=0.135, right=0.97, top=0.97, bottom=0.18)
for ext in ('pdf', 'png'): fig2.savefig(os.path.join(HERE, f'isco_thermal_a.{ext}'), dpi=220 if ext == 'png' else None)
