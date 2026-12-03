"""Convergence tests of the thermal branch, analogs of paper fig:famconv and fig:pertconv (docs/figures/shared/fig_famconv.py,
fig_pertconv.py) and of nonperturbative/checks/check_convergence.py.
Nonperturbative families: tidal_ads/nonpert/results/family_thermal_<Ns>_<Ny>_<Nu>[_K<K>].txt, chi = 0.02..0.95 (same chi grid).
  The thermal solver has four resolutions: Ns (exterior radial), Ny (angular; also sets the default number of tide modes
  K = Ny/4), Nu (interior grid of the rotating reference) and K. Reference grid of the one-at-a-time tests: (80, 64, 49, K 16).
  conv_thermal.{pdf,png} (full width): (a) change of R_eq along diagonal steps (all four raised; LAD, ending with
  80x56x33 K14 -> 96x64x49 K16 and 80x64x49 K16 -> 96x72x57 K18); (b) one resolution refined at a time from 80x64x49 K16;
  (c) fine grids 72x96x61 K30 -> 80x112x71 K34, chi 0.953 .. 0.999 (limit_fine_<grid>{_low,}.pkl). Legends: (Ns,Ny,Nu)_K.
Series: tidal_ads/results/areal_thermal/areal_N{N}.pkl (R_eq coefficients in chi^2) and results/mp_thermal/multipoles_N{N}.pkl
  (M2/M2^Kerr), N = 8..14, truncated sums. pertconv_thermal.{pdf,png}: error of each order against the finest nonperturbative
  grid (96, 72, 57) K18; dotted: its resolution estimate |96x72x57 K18 - 80x64x49 K16|.
conv_thermal_data.md: max |change| per observable in chi bands for every refinement step (as check_convergence.py).
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_convergence_thermal.py
With --paper: the new paper's versions, electromagnetic/conv.{pdf,png} and pertconv.{pdf,png} (same figures), with full plotted
data in electromagnetic/conv_data.{csv,md} (plus the band table) and pertconv_data.{csv,md}; nothing written outside electromagnetic/."""
import os, sys, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
PAPER = '--paper' in sys.argv
OUT = os.path.join(HERE, 'electromagnetic') if PAPER else HERE
CONVB, PERTB = ('conv', 'pertconv') if PAPER else ('conv_thermal', 'pertconv_thermal')
CROWS, PROWS = [], []   # plotted data (panel, curve, chi, value)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S.setup()
NP = os.path.join(REPO, 'tidal_ads', 'nonpert', 'results'); TR = os.path.join(REPO, 'tidal_ads', 'results')
FLOOR = 1e-13
COLS = ['M2_ratio', 'J3_ratio', 'M4_ratio', 'Ceq', 'Cpol', 'Area', 'N_eq', 'N_pole', 'OmM', 'chi_axis', 'tau2']
BANDS = [(0.1, 0.6), (0.6, 0.85), (0.85, 0.9), (0.9, 0.93), (0.93, 0.95)]


def fam(tag):
    """full-precision rows from the .pkl (the .txt tables keep 10 decimals only)"""
    f = os.path.join(NP, f'family_thermal_{tag}.pkl')
    if not os.path.exists(f): return None
    out = {}
    for r in pickle.load(open(f, 'rb')):
        d = {k: float(r[k]) for k in COLS if k in r}; d['tau2'] = float(r['tm'][0]) if 'tm' in r else np.nan
        out[round(float(r['chi']), 4)] = d
    return out


def dif(A, B, col):
    ks = sorted(k for k in A if k in B); return np.array(ks), np.array([abs(A[k][col] - B[k][col]) for k in ks])


# panel (a): diagonal steps (every resolution raised); pairs, since the last two do not chain end to end
LAD = [('64_40_29', '72_48_31'), ('72_48_31', '80_56_33'),   # (user, 26 Nov) the two coarsest steps 48x28x21 -> 56x32x25 -> 64x40x29 left out
       ('80_56_33', '96_64_49_K16'), ('80_64_49_K16', '96_72_57_K18')]
R = '80_64_49_K16'   # panel (b): every resolution refined once from this reference
ONE_T = [('80_72_49_K16', r'$N_y$', 'GREEN'), ('80_64_49_K18', r'$K$', 'BLUE'), ('80_64_57_K16', r'$N_u$', 'RED'),
         ('96_64_49_K16', r'$N_s$', 'INK2')]
# dashed: the previous refinement of the same direction (from a coarser grid; one resolution changed), to show the drop
PREV = {'GREEN': ('80_56_49_K16', '80_64_49_K16'), 'BLUE': ('56_32_25', '56_32_25_K12'), 'RED': ('56_32_25', '56_32_33'),
        'INK2': ('56_32_25', '72_32_25')}
ONE = [(R, t, f"{l.strip('$')} refined") for t, l, _ in ONE_T] + [(a, b, 'previous step') for a, b in PREV.values()]
FINE = ('72_96_61_K30', '80_112_71_K34')   # panel (c): limit_fine_<grid>{_low,}.pkl, chi 0.953 .. 0.998969
# not plotted, quoted in App. C, in the band table of conv_data.md: the two coarsest diagonal steps and intermediate one-at-a-time steps
EXTRA = [('48_28_21', '56_32_25', 'diagonal'), ('56_32_25', '64_40_29', 'diagonal'), ('56_32_17', '56_32_25', 'N_u 17->25'),
         ('80_56_33', '80_56_41_K14', 'N_u 33->41'), ('80_56_49_K16', '80_56_57_K16', 'N_u 49->57 at Ny 56'), ('80_56_33', '80_56_33_K16', 'K 14->16'),
         ('80_56_49_K16', '80_56_49_K18', 'K 16->18 at Ny 56'), ('80_56_33', '80_64_33_K14', 'N_y 56->64 at Nu 33'), ('80_56_49_K16', '96_56_49_K16', 'N_s 80->96 at Ny 56')]
F = {t: fam(t) for t in {x for p in LAD for x in p} | {R} | {t for t, _, _ in ONE_T} | {x for p in PREV.values() for x in p}
     | {x for p in EXTRA for x in p[:2]}}
missing = [t for t, v in F.items() if v is None]
if missing: print('missing families (skipped):', missing)
pairs = [(a, b) for a, b in LAD if F[a] and F[b]]


def glab(t):   # '(Ns,Ny,Nu)_K' with K = Ny/4 unless the tag carries _K<K>
    p = t.split('_'); K = int(p[3][1:]) if len(p) > 3 else int(p[1]) // 4
    return f'$({p[0]},{p[1]},{p[2]})_{{{K}}}$'


def nyl(a, b):   # short label of a refinement step: the angular resolution before and after
    return rf'$N_y={a.split("_")[1]}\to{b.split("_")[1]}$'


def fine(g):   # rows below the start of the original fine run from the _low run (night 25-26 Nov), then the original run
    lo = pickle.load(open(os.path.join(NP, f'limit_fine_{g}_low.pkl'), 'rb')); hi = pickle.load(open(os.path.join(NP, f'limit_fine_{g}.pkl'), 'rb'))
    return [r for r in lo if r['chi'] < hi[0]['chi'] - 1e-6] + hi


fa, fb = fine(FINE[0]), fine(FINE[1]); G = lambda L, k: np.array([float(r[k]) for r in L])
assert np.max(np.abs(G(fa, 'N_eq') - G(fb, 'N_eq'))) < 1e-14          # same N_eq row by row
cA, cB, eA, eB = G(fa, 'chi'), G(fb, 'chi'), G(fa, 'Ceq'), G(fb, 'Ceq')
dF = np.abs((eB - eA) - np.gradient(eB, cB) * (cB - cA))               # |change of R_eq/M| at fixed chi (first order in chi_B - chi_A)
kf = cB <= 0.998969 + 1e-9                                              # clean on both grids and converged (fine_rows.md)
cF, dF = cB[kf], dF[kf]
# third, coarser grid C (26 Nov; landed on B's N_eq values): change C -> A at fixed chi, where C is clean (aniso, Tolman, Omega_L < 1e-3)
COARSE = '64_80_51_K26'
nB = G(fb, 'N_eq')
fc = [r for r in pickle.load(open(os.path.join(NP, f'limit_fine_{COARSE}.pkl'), 'rb'))   # only rows on B's N_eq (the
      if np.min(np.abs(nB - r['N_eq'])) < 1e-14]                                          # rest are sub-steps)
iC = [int(np.argmin(np.abs(nB - r['N_eq']))) for r in fc]
okC = np.array([max(r['aniso'], r['tolman_flat'], r['OmL_flat']) < 1e-3 for r in fc]) & (cA[iC] <= 0.998969 + 1e-9)
dAdc = np.gradient(eA, cA)
dC = np.abs((eA[iC] - G(fc, 'Ceq')) - dAdc[iC] * (cA[iC] - G(fc, 'chi')))   # |change of R_eq/M| C -> A at fixed chi
cC, dC = cA[iC][okC], dC[okC]

# ---- resolution figure (full width)
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(S.WIDE, 2.15), sharey=True, gridspec_kw=dict(wspace=0.06))
fig.subplots_adjust(left=0.075, right=0.99, bottom=0.19, top=0.97)
for (a, b), col in zip(pairs, S.blues(len(pairs))):
    c, d = dif(F[a], F[b], 'Ceq'); ax.semilogy(c, np.maximum(d, FLOOR), '-', color=col, lw=0.8, label=nyl(a, b))
    CROWS += [('a', f'{a} -> {b}', ci, di) for ci, di in zip(c, d)]
for t, l, cn in ONE_T:
    a0, b0 = PREV[cn]; c, d = dif(F[a0], F[b0], 'Ceq')
    bx.semilogy(c, np.maximum(d, FLOOR), '--', color=getattr(S, cn), lw=0.7, alpha=0.75)
    CROWS += [('b', f"{a0} -> {b0} ({l.strip('$')}, previous step, dashed)", ci, di) for ci, di in zip(c, d)]
    c, d = dif(F[R], F[t], 'Ceq'); bx.semilogy(c, np.maximum(d, FLOOR), '-', color=getattr(S, cn), lw=0.9, label=l)
    CROWS += [('b', f"{R} -> {t} ({l.strip('$')} refined)", ci, di) for ci, di in zip(c, d)]
cx.semilogy(cC, np.maximum(dC, FLOOR), 's--', ms=1.6, lw=0.8, color=S.ORANGE, mfc='none', label=nyl(COARSE, FINE[0]))
CROWS += [('c', f'{COARSE} -> {FINE[0]}', ci, di) for ci, di in zip(cC, dC)]
cx.semilogy(cF, np.maximum(dF, FLOOR), 'o-', ms=1.6, lw=0.8, color=S.BLUE, label=nyl(FINE[0], FINE[1]))
CROWS += [('c', f'{FINE[0]} -> {FINE[1]}', ci, di) for ci, di in zip(cF, dF)]
for a in (ax, bx, cx):
    a.axhspan(FLOOR / 2, 3e-12, color=S.BAND, zorder=0); a.set_ylim(FLOOR / 2, 1e-3)
    a.set_xlabel(r'$\chi=J/M^2$'); a.grid(True, which='major', color=S.GRID, lw=0.5); a.set_axisbelow(True)
ax.set_xlim(0, 0.96); bx.set_xlim(0, 0.96); cx.set_xlim(0.95, 1.0); cx.set_xticks([0.95, 0.96, 0.97, 0.98, 0.99])
ax.set_ylabel(r'change of $R_{\rm eq}/M$'); ax.set_yticks([1e-12, 1e-9, 1e-6, 1e-3])
# short labels (user, 26 Nov: legends were crowded): each step named by N_y (a, c) or by the one resolution raised (b);
# the full grids (Ns,Ny,Nu)_K are in the caption and in conv_data.md
kw = dict(fontsize=6.5, handlelength=1.4, labelspacing=0.2, borderaxespad=0.4, alignment='left', title_fontsize=6.5, frameon=False)
ax.legend(loc='upper left', title='all resolutions raised', **kw)
h, l = bx.get_legend_handles_labels()
from matplotlib.lines import Line2D
h.append(Line2D([], [], color=S.INK2, lw=0.7, ls='--')); l.append('previous step')
bx.legend(h, l, loc='upper left', title=r'one raised from $(80,64,49)_{16}$', ncol=2, columnspacing=1.0, **kw)
cx.legend(loc='upper left', title='all resolutions raised', **kw)
for a, t in zip((ax, bx, cx), ('(a)', '(b)', '(c)')): S.panel_label(a, t, x=0.9)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'{CONVB}.{ext}'), dpi=220 if ext == 'png' else None)

# ---- series against nonperturbative
REF, CRS = F['96_72_57_K18'], F['80_64_49_K16']   # best grid; resolution = its last diagonal step
cr = np.array(sorted(k for k in REF if k in CRS)); val = lambda Fm, k: np.array([Fm[c][k] for c in cr])
ser = lambda c, x: sum(float(cc) * x**(2 * k) for k, cc in enumerate(c))
areal = {N: pickle.load(open(os.path.join(TR, 'areal_thermal', f'areal_N{N}.pkl'), 'rb'))['coef']['eq'] for N in (8, 10, 12, 14)
         if os.path.exists(os.path.join(TR, 'areal_thermal', f'areal_N{N}.pkl'))}
mult = {N: pickle.load(open(os.path.join(TR, 'mp_thermal', f'multipoles_N{N}.pkl'), 'rb'))['M2'] for N in (8, 10, 12, 14)
        if os.path.exists(os.path.join(TR, 'mp_thermal', f'multipoles_N{N}.pkl'))}
colsN = dict(zip((8, 10, 12, 14), S.blues(4)))
fig, axs = plt.subplots(1, 2, figsize=(S.COL, 2.0), sharey=True, gridspec_kw=dict(wspace=0.08))
fig.subplots_adjust(left=0.15, right=0.98, bottom=0.21, top=0.88)
for a, dat, key, tag in ((axs[0], areal, 'Ceq', r'(a) $R_{\rm eq}/M$'), (axs[1], mult, 'M2_ratio', r'(b) $M_2/M_2^{\rm Kerr}$')):
    v, res = val(REF, key), np.abs(val(REF, key) - val(CRS, key))
    for N in sorted(dat):
        a.semilogy(cr, np.abs(ser(dat[N], cr) - v), '-', color=colsN[N], lw=1.0, label=fr'$a^{{{N}}}$')
        PROWS += [(tag[:3], f'series a^{N}', ci, vi) for ci, vi in zip(cr, np.abs(ser(dat[N], cr) - v))]
    a.semilogy(cr, np.maximum(res, 1e-30), ':', color=S.INK2, lw=0.9, label='resolution')
    PROWS += [(tag[:3], 'resolution |96x72x57 K18 - 80x64x49 K16|', ci, vi) for ci, vi in zip(cr, res)]
    a.set_ylim(1e-13, 1e-1); a.set_xlim(0, 0.95); a.set_xlabel(r'$\chi=J/M^2$')
    a.text(0.04, 0.95, tag, transform=a.transAxes, va='top', fontsize=7.5)
    a.grid(True, which='major', color=S.GRID, lw=0.5); a.set_axisbelow(True)
axs[0].set_ylabel('error of the series'); axs[0].set_yticks([1e-12, 1e-9, 1e-6, 1e-3])
axs[0].legend(loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=5, fontsize=7, handlelength=1.4, columnspacing=0.9, borderaxespad=0.1)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'{PERTB}.{ext}'), dpi=220 if ext == 'png' else None)

# ---- table
md = ['# Convergence of the thermal branch (conv_thermal.pdf, pertconv_thermal.pdf)', '',
      'Max |change| of each observable in bands of chi, for each refinement step (estimates the error of the coarser grid).', '']
steps = [(a, b, f'{a} -> {b}') for a, b in pairs] + [(a, b, f'{a} -> {b} ({t}, not plotted)') for a, b, t in EXTRA] + [(a, b, f"{a} -> {b} ({lab.replace('$', '').replace(chr(92) + 'to', '->')})") for a, b, lab in ONE]
for a, b, lab in steps:
    if not (F.get(a) and F.get(b)): continue
    md += [f'## {lab}', '', '| observable | ' + ' | '.join(f'{lo}-{hi}' for lo, hi in BANDS) + ' |', '|---|' + '---|' * len(BANDS)]
    for col in COLS:
        if col not in F[a][next(iter(F[a]))]: continue
        c, d = dif(F[a], F[b], col)
        md.append(f'| {col} | ' + ' | '.join(f'{np.max(d[(c >= lo - 1e-9) & (c <= hi + 1e-9)]):.1e}' for lo, hi in BANDS) + ' |')
    md.append('')
md += ['## Series against nonperturbative (96x72x57 K18)', '', '| chi | ' + ' | '.join(f'R_eq a^{N}' for N in sorted(areal)) + ' | '
       + ' | '.join(f'M2r a^{N}' for N in sorted(mult)) + ' | resolution R_eq | resolution M2r |', '|---|' + '---|' * (len(areal) + len(mult) + 2)]
for c0 in (0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    i = int(np.argmin(np.abs(cr - c0)))
    e1 = [abs(ser(areal[N], cr[i]) - REF[cr[i]]['Ceq']) for N in sorted(areal)]
    e2 = [abs(ser(mult[N], cr[i]) - REF[cr[i]]['M2_ratio']) for N in sorted(mult)]
    md.append(f'| {cr[i]:.2f} | ' + ' | '.join(f'{v:.1e}' for v in e1 + e2) + f" | {abs(REF[cr[i]]['Ceq'] - CRS[cr[i]]['Ceq']):.1e} | "
              f"{abs(REF[cr[i]]['M2_ratio'] - CRS[cr[i]]['M2_ratio']):.1e} |")
# order of convergence: error of each diagonal grid against the converged 96x72x57 K18, fitted by exp(-sigma Ny) and Ny^-p
LADG, NYS = ['48_28_21', '56_32_25', '64_40_29', '72_48_31', '80_56_33'], np.array([28, 32, 40, 48, 56.])
FL = {t: fam(t) for t in LADG}; RF = fam('96_72_57_K18')
md += ['## Order of convergence: error of the diagonal grids against 96x72x57 K18 (R_eq/M)', '',
       'Fits of log10(error) over the five grids: exponential exp(-sigma Ny) and algebraic Ny^-p; rms = rms residual in dex. '
       'Below chi ~ 0.9 the error is the truncation of the tide modes (equal to the change K -> K+4 on (56,32,25) and K 14 -> 16 on (80,56,33)).', '',
       '| chi | ' + ' | '.join(f'{t} (K={int(t.split("_")[1]) // 4})' for t in LADG) + ' | sigma | rms exp | p | rms alg |', '|---|' + '---|' * 9]
for c0 in (0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.93, 0.95):
    E = np.array([abs(FL[t][c0]['Ceq'] - RF[c0]['Ceq']) for t in LADG]); y = np.log10(E)
    pe = np.polyfit(NYS, y, 1); pa = np.polyfit(np.log10(NYS), y, 1)
    rms = lambda p_, x: np.sqrt(np.mean((np.polyval(p_, x) - y)**2))
    md.append(f'| {c0:.2f} | ' + ' | '.join(f'{e:.1e}' for e in E) + f' | {-pe[0] * np.log(10):.2f} | {rms(pe, NYS):.2f} | {-pa[0]:.0f} | {rms(pa, np.log10(NYS)):.2f} |')
md.append('')
if not PAPER: open(os.path.join(HERE, 'conv_thermal_data.md'), 'w').write('\n'.join(md) + '\n')
else:
    def dump(base, rows, title, expl, ylab):
        open(os.path.join(OUT, base + '_data.csv'), 'w').write(f'panel,curve,chi,{ylab}\n' + ''.join(
            f'{p},{c},{x:.4f},{y:.6e}\n' for p, c, x, y in rows))
        return [f'# Data of electromagnetic/{base}.pdf: {title}', '', expl, '', f'| panel | curve | chi | {ylab} |', '|---|---|---|---|'] + \
               [f'| {p} | {c} | {x:.4f} | {y:.3e} |' for p, c, x, y in rows]
    src = ('Produced by `tidal_ads/figures/fig_convergence_thermal.py --paper` from tidal_ads/nonpert/results/family_thermal_<Ns>_<Ny>_<Nu>[_K<K>].pkl '
           '(chi = J/M^2 from 0.02 to 0.95) and, for the series, tidal_ads/results/areal_thermal/areal_N<N>.pkl and results/mp_thermal/multipoles_N<N>.pkl. '
           'Grids are Ns x Ny x Nu (exterior radial, angular, interior), K = number of tide modes (default Ny/4). '
           'The figure clips values below 1e-13 to 1e-13 (the grey band marks the roundoff level below 3e-12); the tables give the unclipped values.')
    cm = dump(CONVB, CROWS, 'convergence of the black shell with tides under grid refinement',
              src + ' Panel (a): |change of R_eq/M| under diagonal steps (all four resolutions raised together; K = Ny/4 up to 80x56x33), the last two 80x56x33 K = 14 -> 96x64x49 K = 16 and 80x64x49 K = 16 -> 96x72x57 K = 18; panel (b): one '
              'resolution at a time from the reference 80x64x49, K = 16; panel (c): fine grids 72x96x61 K = 30 -> 80x112x71 K = 34 from chi = 0.953 to 0.998969 '
              '(tidal_ads/nonpert/results/limit_fine_<grid>{_low,}.pkl; same N_eq row by row, change at fixed chi to first order in the spin offset). R_eq = equatorial circumference / (2 pi).', 'abs_change')
    open(os.path.join(OUT, CONVB + '_data.md'), 'w').write('\n'.join(cm + ['', '## Band summary (all observables)', ''] + md[2:]) + '\n')
    pm = dump(PERTB, PROWS, 'error of the small-spin series of the black shell with tides', src +
              ' Error = |truncated series of order a^N - nonperturbative 96x72x57 K18 value|; panel (a) R_eq/M, panel (b) M2/M2^Kerr (same M, J). '
              'Resolution = |96x72x57 K18 - 80x64x49 K16| of the nonperturbative value.', 'abs_error')
    open(os.path.join(OUT, PERTB + '_data.md'), 'w').write('\n'.join(pm) + '\n')
print('\n'.join(md[-11:]))
