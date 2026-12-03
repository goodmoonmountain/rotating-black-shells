"""Tides of the bubble of the black shell with tides (new paper, electromagnetic/tides.{pdf,png} + tides_data.{csv,md}).
The AdS side of the shell carries the stationary boundary metric (tidal_ads/nonpert/system_thermal.py)
    h = R^2 [ -e^{2T} At^2 dt^2 + dTheta^2 + sin^2 Theta (dphi + (Om + W) dt)^2 ],
T (mass-type tide) and W (current-type tide) expanded as sum_k c_k (P_2k(y) - P_2k(0)), k = 1..K, in the shell coordinate y
(equator gauge: T = W = 0 on the equator), cos Theta = y + y (1 - y^2) DA(y). Om is the rigid part of the rotation (OmM = Om M).
(a) e^{T(Theta)}: the bubble-boundary lapse factor, normalised to its equatorial value (= e^T, since T(equator) = 0).
(b) W(Theta)/Om: the differential rotation of the bubble's frame relative to the rigid part Om.
Rows: tidal_ads/nonpert/results/thermal_combined_fine.pkl, nearest to chi = 0.3, 0.7, 0.9, 0.99 (stored solutions, nothing
solved here): tm, wm and DA are read from U_thermal (unpacked by the layout of ThermalShell; checked against the stored T, W).
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_tides_thermal.py"""
import os, sys, csv, pickle
import numpy as np
from numpy.polynomial import legendre as NL, chebyshev as NC
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared')); sys.path.insert(0, os.path.join(REPO, 'nonperturbative'))
import plotstyle as S
from spectral import cheb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.path.join(HERE, 'electromagnetic'); SRC = os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined_fine.pkl')
ROWS = pickle.load(open(SRC, 'rb')); TARGET = (0.3, 0.7, 0.9, 0.99)
P = lambda l, x: NL.legval(x, [0] * l + [1])
# second order in the spin, closed form (the electromagnetic paper App. C, eq:tauT): T = tau P2(cos Theta), tau = 32(111L-460)/(729(135L-172)) chi^2,
# L = ln 3; normalised to the equator, T - T(90 deg) = (3/2) tau cos^2 Theta
L3 = np.log(3.0); TAU2 = 32 * (111 * L3 - 460) / (729 * (135 * L3 - 172))
T2 = lambda chi, Th: 1.5 * TAU2 * chi**2 * np.cos(np.radians(Th))**2


def tides(r, n=721):
    Ns, Ny, Nu = r['grid']; nh, nuh = Ny // 2 + 1, (Nu + 1) // 2
    U = np.asarray(r['U_thermal'], float); base = 2 * (Ns + 1) * nh + 5 * nh + 2 * nuh * nh + 3 + 2
    K = (len(U) - base) // 2; assert len(U) == base + 2 * K
    o = len(U) - 2 - 2 * K; tm, wm = U[o:o + K], U[o + K:o + 2 * K]; Om = U[o - 2]
    y = np.asarray(cheb(Ny)[0], float); B = np.stack([P(2 * k, y) - P(2 * k, 0.0) for k in range(1, K + 1)], 1)
    assert np.allclose(B @ tm, r['T'], atol=1e-12) and np.allclose(B @ wm, r['W'], atol=1e-12)
    assert abs(abs(Om) * r['M'] - r['OmM']) < 1e-10
    o2 = 2 * (Ns + 1) * nh + 2 * nh; DAh = U[o2:o2 + nh]; DA = np.concatenate([DAh, DAh[-2::-1]])   # nodes y = 1 .. -1
    cDA = NC.chebfit(y, DA, Ny)                                                                    # interpolant
    yy = np.linspace(0, 1, n); cosT = np.clip(yy + yy * (1 - yy**2) * NC.chebval(yy, cDA), -1, 1)
    Bf = np.stack([P(2 * k, yy) - P(2 * k, 0.0) for k in range(1, K + 1)], 1)
    return dict(chi=float(r['chi']), grid=tuple(r['grid']), K=K, Om=Om, M=float(r['M']), y=yy, Theta=np.degrees(np.arccos(cosT)),
                T=Bf @ tm, W=Bf @ wm, tail_t=float(np.abs(tm[-1]) / np.abs(tm).max()), tail_w=float(np.abs(wm[-1]) / np.abs(wm).max()))


D = [tides(min(ROWS, key=lambda r: abs(r['chi'] - c))) for c in TARGET]
S.setup()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(S.COL, 2.15), sharex=True)     # side by side: (a) e^T, (b) -W/Omega
fig.subplots_adjust(left=0.105, right=0.985, top=0.975, bottom=0.19, wspace=0.45)
cols = S.blues(len(D)); DSH = (3, 2)
for d, c in zip(D, cols):
    lab = rf'$\chi={d["chi"]:.3g}$' if abs(d['chi'] - round(d['chi'], 2)) < 5e-4 else rf'$\chi={d["chi"]:.4f}$'
    a1.plot(d['Theta'], np.exp(d['T']), color=c, lw=1.2, label=lab)
    a2.plot(d['Theta'], d['W'] / d['Om'], color=c, lw=1.2)
a1.set_xlim(0, 90); a1.set_xticks(range(0, 91, 30))
a1.set_ylim(1, 5.4); a2.set_ylim(-0.125, 0)
a1.set_ylabel(r'$e^{T}$ (equator $=1$)', labelpad=1); a2.set_ylabel(r'$W/\Omega$', labelpad=2)
for ax in (a1, a2):
    ax.set_xlabel(r'$\Theta$ (deg)', labelpad=1); ax.grid(True, color=S.GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(labelsize=7)
a1.legend(loc='upper right', fontsize=6.5, handlelength=1.4, borderaxespad=0.3)
S.panel_label(a1, '(a)', x=0.05, y=0.12); S.panel_label(a2, '(b)', x=0.05)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'tides.{ext}'), dpi=200 if ext == 'png' else None)

# second figure (App. C): the polar tide along the whole family against the closed form at second order in the spin
FAM = sorted(ROWS, key=lambda r: r['chi']); cf = np.array([r['chi'] for r in FAM]); Tp = np.array([np.asarray(r['T'])[0] for r in FAM])
xx = np.linspace(0, 1, 401)
fig2, a3 = plt.subplots(figsize=(S.COL, 2.3))
fig2.subplots_adjust(left=0.13, right=0.97, top=0.975, bottom=0.18)
a3.plot(cf, Tp, color=S.INK, lw=1.2, label='full solution')
a3.plot(xx, 1.5 * TAU2 * xx**2, color=S.BLUE, lw=1.0, ls='--', dashes=DSH, label='second order in the spin')
a3.set_xlim(0, 1); a3.set_ylim(0, 2.0); a3.set_xlabel(r'$\chi=J/M^2$', labelpad=1); a3.set_ylabel(r'$T$ at the pole (equator $=0$)')
a3.legend(loc='upper left', fontsize=7, handlelength=1.8)
a3.grid(True, color=S.GRID, lw=0.5); a3.set_axisbelow(True)
for ext in ('pdf', 'png'): fig2.savefig(os.path.join(OUT, f'tides_pole.{ext}'), dpi=200 if ext == 'png' else None)

# companion data: every plotted point
with open(os.path.join(OUT, 'tides_pole_data.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['chi', 'grid', 'T_pole', 'T_pole_order_chi2'])
    for r, c_, t_ in zip(FAM, cf, Tp): w.writerow([f"{c_:.8f}", 'x'.join(map(str, r['grid'])), f"{t_:.8e}", f"{1.5 * TAU2 * c_**2:.8e}"])
with open(os.path.join(OUT, 'tides_data.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['chi', 'grid', 'y', 'Theta_deg', 'T', 'exp_T', 'exp_T_order_chi2', 'W_times_M', 'W_over_Omega'])
    for d in D:
        for i in range(0, len(d['y'])):
            w.writerow([f"{d['chi']:.6f}", 'x'.join(map(str, d['grid'])), f"{d['y'][i]:.6f}", f"{d['Theta'][i]:.5f}", f"{d['T'][i]:.8e}",
                        f"{np.exp(d['T'][i]):.8e}", f"{np.exp(T2(d['chi'], d['Theta'][i])):.8e}", f"{d['W'][i] * d['M']:.8e}", f"{d['W'][i] / d['Om']:.8e}"])
with open(os.path.join(OUT, 'tides_data.md'), 'w') as fh:
    fh.write('# Data of electromagnetic/tides.pdf: the tides of the bubble of the black shell with tides\n\n'
             'Boundary metric of the AdS bubble h = R^2 [-e^{2T} At^2 dt^2 + dTheta^2 + sin^2 Theta (dphi + (Omega + W) dt)^2], with T = W = 0 '
             'on the equator (gauge), so e^T is the lapse factor normalised to its equatorial value; Omega = rigid part of the rotation '
             '(M Omega = OmM), W = differential part. Panel (a): e^{T(Theta)}; panel (b): W(Theta)/Omega (the csv also gives M W). chi = J/M^2. '
             'Rows of `tidal_ads/nonpert/results/thermal_combined_fine.pkl` nearest to chi = 0.3, 0.7, 0.9, 0.99; T, W are evaluated '
             'from their Legendre coefficients (K modes) on 721 points in y in [0, 1] (equator to pole; the figure is symmetric about '
             'the equator), Theta from cos Theta = y + y(1-y^2) DA(y) with DA interpolated from its Chebyshev nodes. '
             'Generated by `tidal_ads/figures/fig_tides_thermal.py`; nothing is solved.\n\n'
             '## Summary\n\n| chi | grid (Ns x Ny x Nu) | K | M Omega | e^T at the pole | M W at the pole | W/Omega at the pole | '
             'min W/Omega | last/largest |tm| | last/largest |wm| |\n|---|---|---|---|---|---|---|---|---|---|\n')
    for d in D:
        fh.write(f"| {d['chi']:.5f} | {'x'.join(map(str, d['grid']))} | {d['K']} | {d['Om'] * d['M']:.5f} | {np.exp(d['T'][-1]):.5f} | "
                 f"{d['W'][-1] * d['M']:.5f} | {d['W'][-1] / d['Om']:.5f} | {np.min(d['W'] / d['Om']):.5f} | {d['tail_t']:.1e} | {d['tail_w']:.1e} |\n")
    fh.write('\n## Figure tides_pole.pdf (App. C): the polar tide along the family, against second order in the spin\n\nClosed form of App. C, T = tau P2(cos Theta) with '
             f'tau = {TAU2:.6f} chi^2, normalised to the equator: e^T = exp(1.5 tau cos^2 Theta); csv column exp_T_order_chi2. '
             'Plotted: T at the pole (y = 1; T = 0 on the equator) for every row of the pkl (solid) and 1.5 tau (dashed). Every row (also in tides_pole_data.csv):\n\n| chi | grid | T pole | 1.5 tau (order chi^2) |\n|---|---|---|---|\n')
    for c_, g_, t_ in zip(cf, [r['grid'] for r in FAM], Tp):
        fh.write(f"| {c_:.5f} | {'x'.join(map(str, g_))} | {t_:.6f} | {1.5 * TAU2 * c_**2:.6f} |\n")
    fh.write('\n## Plotted curves (every 10th point; the csv has all 721 per spin)\n\n| chi | y | Theta (deg) | e^T | M W | W/Omega |\n|---|---|---|---|---|---|\n')
    for d in D:
        for i in range(0, len(d['y']), 10):
            fh.write(f"| {d['chi']:.5f} | {d['y'][i]:.4f} | {d['Theta'][i]:.3f} | {np.exp(d['T'][i]):.6f} | {d['W'][i] * d['M']:.6f} | {d['W'][i] / d['Om']:.6f} |\n")
for d in D:
    print(f"chi={d['chi']:.5f} {d['grid']} K={d['K']}: e^T pole {np.exp(d['T'][-1]):.4f} (order chi^2 {np.exp(T2(d['chi'], 0.0)):.4f}), W/Om pole {d['W'][-1] / d['Om']:.4f} "
          f"(min {np.min(d['W'] / d['Om']):.4f} at Theta {d['Theta'][np.argmin(d['W'] / d['Om'])]:.1f}), M W pole {d['W'][-1] * d['M']:.5f}; "
          f"Theta range {d['Theta'].min():.2f}..{d['Theta'].max():.2f}; mode tails {d['tail_t']:.1e} {d['tail_w']:.1e}")
