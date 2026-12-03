"""THERMAL-family version of paper Fig. fig:gasspin (adapted copy of docs/figures/shared/fig_gasspin.py; same design).
(a) rest-frame pressures of the traceless matter over its energy density at the equator against chi, along the meridian
(p_y, solid) and the azimuth (p_phi, dashed). In the thermal family the matter is an isotropic 2D radiation fluid, so both
stay at 1/2 (to 1e-6 up to chi = 0.9, 8e-5 at 0.95, 2e-5 on the 72x48x31 rows to 0.988); the paper's split into a thermal gas and a cold string-brane component
(Eq. thermcold) is dropped: the cold part sigma = p_y - p_phi vanishes identically, the matter is all thermal.
(b) minimum null energy over the shell, M min_l S_ll, of the traceless matter, the brane correction and the total finite
stress (null l = e_t + n normalised in the frame e_t ~ d_t - Om d_phi, Om the rigid part of the gluing, as production).
The total obeys the NEC up to chi_NEC = 0.924 (dotted; total min crosses zero between the rows 0.92 and 0.93; continuous-y
minimum, both resolutions 56x32x25 and 48x28x21 agree to 1e-4), where it first fails at exterior latitude +-47.6 deg, NOT at the
equator: on null vectors the delta^a_b tr K_ref part of S_ref drops out, so S_total,ll = -K_out(l,l)/8pi depends on the
exterior alone; in pure AdS the violation starts at the equator when the prograde light ring enters the shell (0.6987),
while for the thermal shell the equatorial prograde light ring stays outside up to chi = 0.988
(data/lightrings_thermal_combined.txt) and the first null direction with K_out(l,l) > 0 is off the equator.
No grey band: the pure-AdS limit chi_max = 0.938 (loss of the rest frame) does not occur, the matter is type I to 0.988.
Data: tidal_ads/figures/data/gas_thermal_combined.pkl (gas_data_thermal.py combined: thermal_combined.pkl, chi = 0.02..0.988,
56x32x25 to 0.95 and extremal continuations at 72x48x31 above, drawn; the off-grid rows 48x28x21 at 0.9569 and 64x40x29 at
0.9836 are tabulated only, as resolution checks). Writes tidal_ads/figures/gasspin_thermal.{pdf,png}
and gasspin_thermal_data.{csv,md}.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_gasspin_thermal.py
With --paper: the new paper's version, electromagnetic/gasspin.{pdf,png} + gasspin_data.{csv,md}, read directly from the family to
chi ~ 0.999 (fine/data/gas_thermal_combined.pkl, from thermal_combined_fine.pkl); the bound on |p/eps - 1/2| quoted in panel (a)
is computed from the drawn rows instead of the fixed 1e-4."""
import os, sys, pickle
import numpy as np
from numpy.polynomial import chebyshev as Cb
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S                                                    # style only (S.save is not used: it writes there)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
PAPER = '--paper' in sys.argv
OUT, BASE = (os.path.join(HERE, 'electromagnetic'), 'gasspin') if PAPER else (HERE, 'gasspin_thermal')
GAS = os.path.join(HERE, 'fine', 'data', 'gas_thermal_combined.pkl') if PAPER else os.path.join(HERE, 'data', 'gas_thermal_combined.pkl')

RALL = sorted(pickle.load(open(GAS, 'rb')), key=lambda d: d['chi'])
MAIN = lambda d: tuple(d['grid']) == (56, 32, 25) or tuple(d['grid']) == (96, 72, 57) or (d['chi'] > 0.95 and tuple(d['grid']) == (80, 56, 33)) or tuple(d['grid']) == (80, 112, 71)   # last: fine rows (thermal_combined_fine.pkl only)
R = [d for d in RALL if MAIN(d)] + [d for d in RALL if not MAIN(d)]      # drawn rows first, then the two check rows
NM = sum(MAIN(d) for d in RALL)
c = np.array([d['chi'] for d in R])
JE = [int(np.argmin(np.abs(d['y']))) for d in R]
e = np.array([d['eps'][j] for d, j in zip(R, JE)]); py = np.array([d['p_y'][j] for d, j in zip(R, JE)]) / e
pf = np.array([d['p_phi'][j] for d, j in zip(R, JE)]) / e
ep = np.array([d['eps'][int(np.argmax(np.abs(d['y'])))] for d in R])
nec = {k: np.array([d[f'nec_{k}_rig'].min() for d in R]) for k in ('gas', 'ref', 'total')}
necb = {k: np.array([d[f'nec_{k}_bub'].min() for d in R]) for k in ('gas', 'ref', 'total')}
necq = {k: np.array([d[f'nec_{k}_rig'][j] for d, j in zip(R, JE)]) for k in ('gas', 'ref', 'total')}
YY = np.linspace(-0.99, 0.99, 4001)


def cont_min(d):                                                         # minimum of the total between the nodes
    v = Cb.Chebyshev.fit(d['y'], d['nec_total_rig'], len(d['y']) - 1)(YY); k = np.argmin(v)
    return v[k], np.degrees(np.arcsin(abs(YY[k])))


cm_ = np.array([cont_min(d) for d in R]); m = (c > 0.85) & (np.arange(len(c)) < NM)
CHI_NEC = [x for x in CubicSpline(c[m], cm_[m, 0]).roots() if 0.85 < x < 0.95][0]
LAT_NEC = np.interp(CHI_NEC, c[:NM], cm_[:NM, 1])
print(f'total NEC first fails at chi = {CHI_NEC:.4f}, exterior latitude +-{LAT_NEC:.1f} deg')

S.setup()
if PAPER:                                                                # paper: panel (a) dropped (isotropy is stated in the text)
    fig, a2 = plt.subplots(1, 1, figsize=(S.COL, 2.0)); a1 = None; AXES = (a2,)
else:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(S.COL, 3.5), sharex=True, gridspec_kw=dict(hspace=0.08)); AXES = (a1, a2)
X1 = 1.0
for ax in AXES:
    ax.axvline(CHI_NEC, color=S.MUTED, lw=0.6, ls=':', zorder=1)
    ax.axhline(0, color=S.MUTED, lw=0.5, zorder=1)
    ax.set_xlim(0, X1)

D = slice(0, NM)                                                         # drawn rows
if PAPER:
    dev = float(max(np.abs(py[D] - 0.5).max(), np.abs(pf[D] - 0.5).max())); ex = int(np.floor(np.log10(dev))); mant = int(np.ceil(dev / 10**ex))
    BOUND = rf'{mant}\times10^{{{ex}}}' if mant > 1 else rf'10^{{{ex}}}'
    if mant == 10: BOUND = rf'10^{{{ex + 1}}}'
    print(f'max |p/eps - 1/2| over the drawn rows: {dev:.3e} -> bound {BOUND}')
else:
    BOUND = '10^{-4}'
    a1.plot(c[D], py[D], color=S.INK2, lw=1.3, zorder=2)
    a1.plot(c[D], pf[D], color=S.RED, lw=1.3, ls='--', zorder=3)
    a1.text(0.30, 0.60, r'$p_y=p_\phi=\varepsilon/2$: isotropic 2D radiation', color=S.INK2, fontsize=7, va='bottom')
    a1.text(0.30, 0.40, r'$p_y$ solid, $p_\phi$ dashed; $|p/\varepsilon-1/2|<' + BOUND + '$', color=S.INK2, fontsize=6.5, va='top')
    a1.set_ylim(-0.15, 1.05); a1.set_ylabel('rest-frame pressure / $\\varepsilon$\n(equator)', fontsize=8)
    S.panel_label(a1, '(a)', x=0.025, y=0.96)

MATTER, BRANE = '#2962FF', '#FF6F00'                                    # the matter and brane colours of Figs. art and stack
for k, col, lab, xy, va in (('gas', MATTER, 'matter', (0.30, 0.0345), 'bottom'),
                            ('total', S.INK, 'total stress', (0.05, 0.0185), 'bottom'),
                            ('ref', BRANE, r'finite brane stress $S_{\rm ref}$', (0.30, -0.030), 'top')):
    a2.plot(c[D], nec[k][D], color=col, lw=1.3)
    a2.text(*xy, lab, color=col, fontsize=7.5, va=va)
a2.set_ylabel(r'$M\,\min_\ell S_{\ell\ell}$ on the shell')
a2.set_xlabel(r'$\chi=J/M^2$')
a2.set_ylim(-0.095, 0.046)
a2.text(CHI_NEC - 0.006, 0.043, r'$\chi_{\rm NEC}$', fontsize=7, color=S.INK2, ha='right', va='top')
if not PAPER: S.panel_label(a2, '(b)', x=0.025, y=0.12)
if PAPER: fig.subplots_adjust(left=0.17, right=0.97, top=0.975, bottom=0.19)
else: fig.subplots_adjust(left=0.17, right=0.97, top=0.985, bottom=0.105)
for ext, kw in (('pdf', {}), ('png', dict(dpi=200))): fig.savefig(os.path.join(OUT, BASE + '.' + ext), **kw)
print('wrote', os.path.join(OUT, BASE + '.pdf'))

# full data
hdr = ['chi', 'grid', 'eps_M_equator', 'eps_M_pole', 'p_y_over_eps_equator', 'p_phi_over_eps_equator',
       'M_minNEC_matter', 'M_minNEC_brane_correction', 'M_minNEC_total', 'M_NEC_total_equator', 'M_minNEC_total_between_nodes',
       'abs_lat_deg_of_total_min', 'M_minNEC_matter_bubble_frame', 'M_minNEC_brane_bubble_frame', 'M_minNEC_total_bubble_frame']
gs = ['x'.join(map(str, d['grid'])) + ('' if i < NM else '*') for i, d in enumerate(R)]
rows = [(c[i], gs[i], e[i], ep[i], py[i], pf[i], nec['gas'][i], nec['ref'][i], nec['total'][i], necq['total'][i], cm_[i, 0], cm_[i, 1],
         necb['gas'][i], necb['ref'][i], necb['total'][i]) for i in range(len(c))]
rows.sort(key=lambda r: (r[0], r[1]))
f8 = lambda x: x if isinstance(x, str) else f'{x:.8g}'
with open(os.path.join(OUT, BASE + '_data.csv'), 'w') as f:
    f.write(','.join(hdr) + '\n'); f.writelines(','.join(f8(x) for x in r) + '\n' for r in rows)
with open(os.path.join(OUT, BASE + '_data.md'), 'w') as f:
    if PAPER: f.write(
            f'# Data of electromagnetic/{BASE}.pdf: the traceless matter of the black shell with tides against spin (full data)\n\n'
            'Produced by `tidal_ads/figures/fig_gasspin_thermal.py --paper` from `tidal_ads/figures/fine/data/gas_thermal_combined.pkl` '
            '(`gas_data_thermal.py combined` on `tidal_ads/nonpert/results/thermal_combined_fine.pkl`; see fine/README.md). `grid` = Ns x Ny x Nu '
            'of the row: drawn rows 56x32x25 (chi <= 0.95), 80x56x33 (0.95 < chi < 0.9912) and 80x112x71 (0.9912 to 0.99897); rows marked * '
            '(48x28x21 at 0.9569, 64x40x29 at 0.9836) are not drawn, they are resolution checks. Minima over nodes are over the interior y '
            'nodes of each row\'s own grid. eps M at the equator and the pole node; rest-frame (Landau) pressures over eps at the equator '
            f'(not drawn: the paper states isotropy in the text; largest |p/eps - 1/2| over the drawn rows {dev:.2e}, quoted as < {BOUND.replace(chr(92) + "times", " x ")}). '
            'M min_l S_ll over unit null l = e_t + n tangent to the shell and over the interior y nodes (the drawn panel), for the traceless matter, '
            'the brane (Brown-York reference) correction and their sum, with e_t along d_t - Om d_phi (Om: rigid part of the gluing); the '
            'last three columns use instead the local static frames of the tidal bubble, d_t - (Om + W(y)) d_phi. Total equator: the '
            'total at the equator node. Between nodes: minimum of a Chebyshev interpolant of the total in y, and the |exterior latitude| '
            f'where it sits. The total NEC first fails at chi_NEC = {CHI_NEC:.4f}, at exterior latitude +-{LAT_NEC:.1f} deg (dotted line). '
            'chi here is the spin J/M^2, not a goodness-of-fit statistic.\n\n'
            '| ' + ' | '.join(hdr) + ' |\n|' + '---|' * len(hdr) + '\n')
    else: f.write('# gasspin_thermal: the traceless matter of the thermal family against spin (full data)\n\n'
            'Data behind `gasspin_thermal.pdf` (thermal-family version of paper Fig. fig:gasspin), nonperturbative rows of\n'
            '`tidal_ads/nonpert/results/thermal_combined.pkl` (chi = 0.02..0.988; `grid` = Ns x Ny x Nu of the row: 56x32x25 up to 0.95,\n'
            'extremal continuations at 72x48x31 above; rows marked * (48x28x21 at 0.9569, 64x40x29 at 0.9836) are not drawn, they\n'
            'are resolution checks), from `data/gas_thermal_combined.pkl` (`gas_data_thermal.py combined`). Minima over nodes are\n'
            'over the interior y nodes of each row\'s own grid. eps M at the equator and the pole node; rest-frame (Landau)\n'
            'pressures over eps at the equator (panel a). M min_l S_ll over unit null l = e_t + n tangent to the shell and over the\n'
            'interior y nodes (panel b), for the traceless matter, the brane (Brown-York reference) correction and their sum, with\n'
            'e_t along d_t - Om d_phi (Om: rigid part of the gluing, the production frame); the last three columns use instead the\n'
            'local static frames of the tidal bubble, d_t - (Om + W(y)) d_phi (same signs, other normalisation). Total equator: the\n'
            'total at the equator node. Between nodes: minimum of a Chebyshev interpolant of the total in y, and the |exterior\n'
            f'latitude| where it sits. The total NEC first fails at chi_NEC = {CHI_NEC:.4f}, at exterior latitude +-{LAT_NEC:.1f} deg\n'
            '(pure AdS: 0.6987, at the equator). chi here is the spin J/M^2, not a goodness-of-fit statistic.\n\n'
            '| ' + ' | '.join(hdr) + ' |\n|' + '---|' * len(hdr) + '\n')
    f.writelines('| ' + ' | '.join(x if isinstance(x, str) else f'{x:.6g}' for x in r) + ' |\n' for r in rows)
for i in list(range(NM - 4, NM)) + list(range(NM, len(R))):
    print(f"chi={c[i]:.4f} {gs[i]}: min NEC matter {nec['gas'][i]:+.5f} brane {nec['ref'][i]:+.5f} total {nec['total'][i]:+.5f} "
          f"(between nodes {cm_[i, 0]:+.5f} at |lat| {cm_[i, 1]:.1f} deg; equator {necq['total'][i]:+.5f}); p_y/eps {py[i]:.6f} p_phi/eps {pf[i]:.6f}")
print('matter NEC min over all drawn rows', nec['gas'][:NM].min(), '; total monotone above 0.9:',
      bool(np.all(np.diff(nec['total'][:NM][c[:NM] > 0.9]) < 0)), bool(np.all(np.diff(cm_[:NM, 0][c[:NM] > 0.9]) < 0)))
