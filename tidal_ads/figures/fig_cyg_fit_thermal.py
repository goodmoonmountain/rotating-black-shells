"""Figure of the electromagnetic paper: the direct fit of Cyg X-1 (three 2023 epochs) with the black-shell disk model, against the Kerr
fit of the same data. Companion of fig_lmc_fit_thermal.py (same layout and conventions).

Data (nothing is fitted here): tidal_ads/results/xspec/cygx1/fit_real_CygX-1_<obsid>_U<pass>.txt (passes: see TAGS) for the epochs 6643010101,
6643010102, 6643010103, written by tidal_ads/xspec/fit_cyg_thermal_all4.sh (NICER 1-10 keV + NuSTAR A/B 3-79 keV, thcomp,
reflection, lines; i 27.51, M 21.2, D 2.22 kpc, f_col 1.7), with chi^2 spin profiles of krdisk (Kerr) and thdisk (black
shell). The common spin is the sum of the three profiles (every other parameter is free per epoch, so this equals a joint fit
with one linked spin). Map chi -> a*: tidal_ads/results/disk/fit_kev_160x96_i27.5_CygX-1_binary.txt (ray-traced shell
spectra fitted with Kerr in Cyg X-1 units, 0.8-10 keV).
(a) summed chi^2 profiles: Kerr against a*, black shell against chi, Kerr shifted to the chi it mimics.
(b) black-shell profile minus the Kerr profile read at a*(chi) (cubic spline), each epoch (thin) and the sum (bold).
chi^2 is the goodness of fit, chi the spin.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_cyg_fit_thermal.py
Writes tidal_ads/figures/electromagnetic/cyg_fit.{pdf,png} and cyg_fit_data.{csv,md}."""
import os, sys, re
import numpy as np
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.path.join(HERE, 'electromagnetic')
D = os.path.join(REPO, 'tidal_ads', 'results', 'xspec', 'cygx1')
EP = ['6643010101', '6643010102', '6643010103']
# every pass is a set of real fits, and at each spin the profile keeps the lowest chi^2 found by any of them:
#   _thermal          first pass, krdisk,thdisk, default grids (fit_cyg_thermal.sh)
#   _all4_lo, _all4_hi four-model runs (krdisk, bsdisk, thdisk), step 0.01 over 0.93-0.96 / 0.97-0.99 (fit_cyg_thermal_all4.sh)
#   _ep3_a, _ep3_b    epoch 3 only, krdisk,thdisk, 0.97/0.98/0.99 and 0.975/0.985/0.995 (fit_cyg_thermal_ep3.sh)
#   _top              epochs 1 and 2, krdisk,thdisk, 0.97/0.98/0.99 (fit_cyg_thermal_top12.sh)
TAGS = ('_thermal', '_all4_lo', '_all4_hi', '_ep3_a', '_ep3_b', '_top')
MAP = os.path.join(REPO, 'tidal_ads', 'results', 'disk', 'fit_kev_160x96_i27.5_CygX-1_binary.txt')


def parse(path):
    txt = open(path).read()
    prof = {m: {float(p.split(':')[0]): float(p.split(':')[1]) for p in re.search(rf'^profile {m}: (.*)$', txt, re.M).group(1).split()}
            for m in ('krdisk', 'thdisk')}
    best = {m: re.search(rf'^{m}\s+(?:a|chi)\s+=\s+([\d.]+).*?([\d.]+)/(\d+)', txt, re.M).groups() for m in ('krdisk', 'thdisk')}
    return prof, best, int(best['krdisk'][2])


def read(n):
    """profiles of all passes merged: every spin of any grid, the lowest chi^2 where several have it (all are real fits);
    the free best fits of the pass whose Kerr + shell chi^2 is lowest"""
    runs = [parse(os.path.join(D, f'fit_real_CygX-1_{n}_U{t}.txt')) for t in TAGS
            if os.path.exists(os.path.join(D, f'fit_real_CygX-1_{n}_U{t}.txt'))]
    prof = {}
    for m in ('krdisk', 'thdisk'):
        pts = {}
        for pr, _, _ in runs:
            for k, v in pr[m].items():
                if m == 'thdisk' and k > 0.99421: continue     # beyond the fastest tabulated shell (0.9942): no template
                pts[round(k, 5)] = min(v, pts.get(round(k, 5), np.inf))
        P = np.array(sorted(pts.items()))
        # a spin closer than 0.001 to a point of the regular grid (the template row 0.9796 of the first pass next to 0.98)
        # is dropped in favour of the grid point, the same in every epoch, so the epochs share their spins and the profile
        # has no two nearly coincident points fitted from different starting values
        on = lambda x: abs(x * 200 - round(x * 200)) < 1e-6            # on the 0.005 grid
        drop = [k for k in range(len(P)) if not on(P[k, 0]) and any(on(y) and abs(y - P[k, 0]) < 1e-3 for y in P[:, 0])]
        prof[m] = np.delete(P, drop, axis=0)
    best = min((r[1] for r in runs), key=lambda b: float(b['thdisk'][1]) + float(b['krdisk'][1]))
    return prof, best, runs[0][2], len(runs)


R = {n: read(n) for n in EP}
print('passes per epoch:', {n: R[n][3] for n in EP})
dof = {n: R[n][2] for n in EP}; DOF = sum(dof.values())
mp = np.array([[float(l.split()[0]), float(l.split('|')[2].split()[0])] for l in open(MAP) if re.match(r'\s*0\.\d+\s+isco', l)])
a_of_chi = CubicSpline(mp[:, 0], mp[:, 1])


def pmin(P):                                       # profile minimum, parabola through the lowest three points
    k = int(np.argmin(P[:, 1])); k = min(max(k, 1), len(P) - 2); x, y = P[k - 1:k + 2, 0], P[k - 1:k + 2, 1]
    c = np.polyfit(x, y, 2); xm = -c[1] / (2 * c[0]); return xm, np.polyval(c, xm), np.diff(x).max()


def compare(K, T):                                 # shell minus Kerr read at a*(chi)
    kspl = CubicSpline(K[:, 0], K[:, 1])
    ok = (T[:, 0] >= mp[0, 0]) & (T[:, 0] <= mp[-1, 0]) & (a_of_chi(T[:, 0]) >= K[0, 0]) & (a_of_chi(T[:, 0]) <= K[-1, 0])
    return kspl, ok, np.where(ok, kspl(a_of_chi(T[:, 0])), np.nan)


sets = {n: (R[n][0]['krdisk'], R[n][0]['thdisk']) for n in EP}
def ssum(m):                                       # summed profile on the spins every epoch has
    common = sorted(set.intersection(*[set(map(float, sets[n][m][:, 0])) for n in EP]))
    return np.array([[x, sum(float(sets[n][m][sets[n][m][:, 0] == x, 1][0]) for n in EP)] for x in common])
Ksum, Tsum = ssum(0), ssum(1)
sets['sum'] = (Ksum, Tsum)
res = {}
for k, (K, T) in sets.items():
    # the comparison (panel b) uses, for every epoch, only the spins common to all three epochs: the Kerr spline then has
    # the same knots in each epoch, so the three differences add up exactly to the difference of the sum (spline
    # interpolation is linear in the data), and no epoch extends beyond the others. Minima use each epoch's full profile.
    Kc = K[np.isin(np.round(K[:, 0], 6), np.round(Ksum[:, 0], 6))]
    kspl, ok, pred = compare(Kc, T)
    ok = ok & np.isin(np.round(T[:, 0], 6), np.round(Tsum[:, 0], 6))
    pred = np.where(ok, pred, np.nan)
    res[k] = dict(K=K, T=T, kspl=kspl, ok=ok, pred=pred, kmin=pmin(K), tmin=pmin(T))

S.setup()
fig, (A, B) = plt.subplots(2, 1, figsize=(S.COL, 3.3), sharex=True, gridspec_kw=dict(height_ratios=[1, 0.45]))
fig.subplots_adjust(left=0.15, right=0.97, top=0.985, bottom=0.12, hspace=0.07)
X0, X1 = 0.93, 0.985
r = res['sum']; K, T, kspl, ok = r['K'], r['T'], r['kspl'], r['ok']
(ak, ck, _), (xt, ct, _) = r['kmin'], r['tmin']
mk = (K[:, 0] >= X0 - 1e-9) & (K[:, 0] <= X1 + 1e-9); mt = (T[:, 0] >= X0 - 1e-9) & (T[:, 0] <= X1 + 1e-9)
xs = np.linspace(K[mk, 0].min(), K[mk, 0].max(), 300)
A.plot(xs, kspl(xs), '--', color=S.INK2, lw=0.9, dashes=(3, 2)); A.plot(K[mk, 0], K[mk, 1], 'o', color=S.INK2, ms=2.6, mfc='white', mew=0.7)
xc = np.linspace(max(X0, T[mt & ok, 0].min()), min(X1, T[mt & ok, 0].max()), 300)
A.plot(xc, kspl(a_of_chi(xc)), color=S.ORANGE, lw=0.9, zorder=1)
A.plot(T[mt, 0], T[mt, 1], '-o', color=S.BLUE, lw=1.2, ms=2.6, mew=0, zorder=3)
y0 = min(ck, ct); span = 400
A.annotate('', xy=(xt, y0 - 0.04 * span), xytext=(ak, y0 - 0.04 * span), arrowprops=dict(arrowstyle='->', color=S.INK, lw=0.7, shrinkA=0, shrinkB=0))
A.text(0.5 * (ak + xt), y0 - 0.06 * span, r'shift $\chi-a_*$', ha='center', va='top', fontsize=6.5)
A.set_ylim(y0 - 0.15 * span, y0 + span); A.set_xlim(X0, X1)
A.set_ylabel(rf'$\chi^2_{{\rm fit}}$, 3 epochs ({DOF} dof)')
from matplotlib.lines import Line2D as L
A.legend([L([], [], color=S.INK2, lw=0.9, ls='--', dashes=(3, 2), marker='o', ms=2.6, mfc='white', mew=0.7),
          L([], [], color=S.BLUE, lw=1.2, marker='o', ms=2.6, mew=0), L([], [], color=S.ORANGE, lw=0.9)],
         [rf'Kerr disk, against $a_*$ (min. {ck:.1f} at {ak:.3f})', rf'black shell, against $\chi$ (min. {ct:.1f} at {xt:.3f})',
          r'Kerr, shifted to the $\chi$ it mimics'],
         loc='upper center', fontsize=6.5, handlelength=2.0)
S.panel_label(A, '(a)', x=0.03)
B.axhline(0, color=S.MUTED, lw=0.5, ls=':')
for n, ls in zip(EP, ['-', '--', ':']):
    q = res[n]; m = (q['T'][:, 0] >= X0 - 1e-9) & (q['T'][:, 0] <= X1 + 1e-9) & q['ok']
    B.plot(q['T'][m, 0], (q['T'][:, 1] - q['pred'])[m], ls, color=S.INK2, lw=0.7, label=f'epoch {EP.index(n) + 1}')
B.plot(T[mt & ok, 0], (T[:, 1] - r['pred'])[mt & ok], '-o', color=S.INK, lw=1.1, ms=2.4, mew=0, label='sum')
dd = np.concatenate([(res[k]['T'][:, 1] - res[k]['pred'])[(res[k]['T'][:, 0] >= X0 - 1e-9) & (res[k]['T'][:, 0] <= X1 + 1e-9) & res[k]['ok']] for k in res])
lim = max(2.5, 1.15 * np.nanmax(np.abs(dd)))
B.set_ylim(-lim, lim); B.set_xlabel(r'spin: $a_*$ for Kerr, $\chi$ for the black shell', labelpad=1)
B.set_ylabel(r'$\Delta\chi^2_{\rm fit}$', fontsize=7.5)
B.legend(loc='lower left', fontsize=6, ncol=4, handlelength=1.8, columnspacing=0.8, frameon=False)
from matplotlib.offsetbox import TextArea, HPacker, AnchoredOffsetbox
_t = lambda txt, c: TextArea(txt, textprops=dict(color=c, fontsize=8))
B.add_artist(AnchoredOffsetbox(loc='upper left', child=HPacker(children=[_t('(b) ', S.INK), _t('black shell', S.BLUE), _t(' $-$ ', S.INK),
                                 _t('shifted Kerr', S.ORANGE)], align='baseline', pad=0, sep=0), pad=0.2, frameon=False,
                               bbox_to_anchor=(0.02, 0.98), bbox_transform=B.transAxes, borderpad=0))
for ax in (A, B): ax.grid(True, color=S.GRID, lw=0.5); ax.set_axisbelow(True)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'cyg_fit.{ext}'), dpi=200 if ext == 'png' else None)

# companion data: every point of every epoch and of the sum
lab = {n: f'epoch {i + 1} ({n})' for i, n in enumerate(EP)}; lab['sum'] = 'sum of 3 epochs'
dofs = dict(dof); dofs['sum'] = DOF
with open(os.path.join(OUT, 'cyg_fit_data.csv'), 'w') as fh:
    fh.write('set,model,spin,chi2,dof,a_star_of_chi,kerr_chi2_at_a_star,shell_minus_kerr\n')
    for k in res:
        q = res[k]
        for s, c in q['K']: fh.write(f'{k},krdisk,{s},{c:.2f},{dofs[k]},,,\n')
        for (s, c), p in zip(q['T'], q['pred']):
            fh.write(f'{k},thdisk,{s},{c:.2f},{dofs[k]},' + (f'{float(a_of_chi(s)):.5f},{p:.2f},{c - p:+.2f}\n' if np.isfinite(p) else ',,\n'))
with open(os.path.join(OUT, 'cyg_fit_data.md'), 'w') as fh:
    fh.write('# Data of electromagnetic/cyg_fit.pdf: Cyg X-1 fitted with the Kerr disk and with the black-shell disk\n\n'
             'Spectra: three 2023 soft-state epochs, NICER 6643010101/02/03 (1-10 keV) with NuSTAR 80902318002 (split in two '
             'halves) and 80902318006, FPMA/FPMB 3-79 keV; model constant*tbabs*smedge*(ireflect*thcomp*DISK + gaussian), '
             'i 27.51 deg, M 21.2 Msun, D 2.22 kpc, f_col 1.7; each epoch fitted alone (all parameters but the spin free per '
             'epoch), the common spin from the sum of the three profiles. chi^2 = goodness of fit (absolute); chi = black-shell '
             'spin, a* = Kerr spin. Source: `tidal_ads/results/xspec/cygx1/fit_real_CygX-1_<obsid>_U{_thermal,_all4_lo,_all4_hi,_ep3_a,_ep3_b,_top}.txt` (runs '
             '`tidal_ads/xspec/fit_cyg_thermal{,_all4,_ep3,_top12}.sh`; at each spin the lowest chi^2 of any pass; step 0.01 or finer over 0.93-0.99). a*(chi): ray-traced map `tidal_ads/results/disk/'
             'fit_kev_160x96_i27.5_CygX-1_binary.txt` (0.8-10 keV, Cyg X-1 units). Kerr chi^2 at a*(chi): cubic spline through '
             'the Kerr profile. Generated by `tidal_ads/figures/fig_cyg_fit_thermal.py`.\n\n'
             '| set | dof | Kerr free fit (a*, chi^2) | shell free fit (chi, chi^2) | Kerr profile min (a*, chi^2) | shell profile min (chi, chi^2) | Delta chi^2 (shell - Kerr) |\n|---|---|---|---|---|---|---|\n')
    for k in res:
        q = res[k]; (ak_, ck_, _), (xt_, ct_, _) = q['kmin'], q['tmin']
        fb = (f'{R[k][1]["krdisk"][0]}, {R[k][1]["krdisk"][1]} | {R[k][1]["thdisk"][0]}, {R[k][1]["thdisk"][1]}' if k in R else '- | -')
        fh.write(f'| {lab[k]} | {dofs[k]} | {fb} | {ak_:.4f}, {ck_:.2f} | {xt_:.4f}, {ct_:.2f} | {ct_ - ck_:+.2f} |\n')
    fh.write('\nProfile minima: parabola through the lowest three points of each profile.\n')
    for k in res:
        q = res[k]
        fh.write(f'\n## {lab[k]} ({dofs[k]} dof)\n\n| model | spin | chi^2 | a*(chi) | Kerr chi^2 at a*(chi) | shell - Kerr |\n|---|---|---|---|---|---|\n')
        for s, c in q['K']: fh.write(f'| Kerr | {s} | {c:.1f} | | | |\n')
        for (s, c), p in zip(q['T'], q['pred']):
            fh.write(f'| black shell | {s} | {c:.1f} | ' + (f'{float(a_of_chi(s)):.4f} | {p:.1f} | {c - p:+.1f} |\n' if np.isfinite(p) else '| | |\n'))
for k in res:
    q = res[k]; (ak_, ck_, sk), (xt_, ct_, st) = q['kmin'], q['tmin']
    near = (q['T'][:, 1] - q['T'][:, 1].min() <= 10) & q['ok']
    print(f'{lab[k]:24s} dof {dofs[k]}: Kerr {ck_:.2f} at {ak_:.4f} (step {sk:.3f}); shell {ct_:.2f} at {xt_:.4f} (step {st:.4f}); '
          f'Delta {ct_ - ck_:+.2f}; max |shell - shifted Kerr| within 10 of min: {np.nanmax(np.abs((q["T"][:, 1] - q["pred"])[near])) if near.any() else float("nan"):.2f}')
