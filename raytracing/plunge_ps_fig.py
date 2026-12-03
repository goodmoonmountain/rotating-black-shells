"""Paper figure (point-source lensing version): light curve of a plunging hot spot, black shell chi = 0.8 against its
Kerr twin, i = 20 deg, bolometric, spot = stream of gas elements along the plunge geodesic (sigma = 0.15 M along the
orbit), converged down to ~1e-7 of the orbital flux (results/plunge/pointsource_check_chi0.py).

The twin: Kerr spin a* = 0.863 (the spin with the shell's ISCO frequency, best spin of the pixel-era plunge_twin_fit.py, not kept); its inspiral
rate (nudge delta), time shift and amplitude are fitted to the shell's light curve in linear flux over T = -60..60 M.

    python3 plunge_ps_fig.py [--chi 0.8 --twin 0.863]
Writes results/plunge/plunge_psfig_chi0.80.{pdf,png,csv,md,txt}.
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plunge_lightcurve as pl, plunge_pointsource as ps
from plunge_lightcurve import opt
from plunge_analysis import t_at_r

chi = opt('--chi', 0.8); twin = opt('--twin', 0.863); inc = 20.0; sigma = 0.15; DELTA_SHELL = 0.01
DELTAS = [float(v) for v in opt('--deltas', '0.003,0.004,0.005,0.006,0.008,0.01', str).split(',')]
FLOOR = opt('--floor', 1e-6); SGRA_MIN = 21.2 / 60
dT = 0.05


def model_curve(model, c, delta, C, r_al):
    """normalized, smoothed light curve on a wide observer-time grid (M), T = 0 when light from the spot passing r_al
    arrives (direct-path delay from the N = 400 screen)"""
    tr = pl.trajectory(C, delta=delta, n_orbits=3.0); u = C['unit']; P = tr['P'] / u
    ring = f"ring_{model}_chi{c:.3f}_i{inc:g}_n720x240"
    sheets = ps.load_sheets(model, c, inc, C, N=400, ring_tag=ring)
    d4 = np.load(os.path.join(pl.OUT, f"{model}_chi{c:.2f}_i{inc:g}_N400_fov16.npz"))
    c0 = d4['cr'][:, 0]; ok = np.isfinite(c0[:, 1]); near = ok.copy(); near[ok] = np.abs(C['rbl'](c0[ok, 1]) - r_al) < 0.2
    lag = -np.median(c0[near, 0]) / u; ta = t_at_r(C, tr, r_al) / u; t0 = tr['t'][0] / u
    edges = np.arange(t0 + lag - 20, tr['t'][-1] / u + lag + 250, dT); Tc = 0.5 * (edges[1:] + edges[:-1])
    ev = ps.point_events(C, tr, sheets, dt_e=0.01 * u)
    v = float(C['rbl'](C['x_isco'])) * tr['Om'] * u                          # orbital speed dX/dt (M per M)
    F = ps.smooth(ps.bin_events(ev, edges, u), dT, sigma / v)
    orders = {n: ps.smooth(ps.bin_events(ev, edges, u, orders=[n]), dT, sigma / v) for n in range(6)}
    win = (Tc > t0 + lag + P) & (Tc < t0 + lag + 2 * P); norm = F[win].mean()
    return dict(T=Tc - ta - lag, F=F / norm, orders={n: f / norm for n, f in orders.items()}, P=P,
                r_isco=float(C['rbl'](C['x_isco'])), r_end=float(C['rbl'](tr['x'][-1])), delta=delta)


Cs = pl.case('shell', chi); r_al = 0.5 * (float(Cs['rbl'](Cs['x_isco'])) + float(Cs['rbl'](Cs['x_end'])))
S = model_curve('shell', chi, DELTA_SHELL, Cs, r_al); print('shell done', flush=True)
Tr = np.arange(-60, 100 + 1e-9, dT); Fs = np.interp(Tr, S['T'], S['F'], left=0, right=0)
fitw = (Tr >= -60) & (Tr <= 60); norm = np.sqrt(np.mean(Fs[fitw]**2))
Ck = pl.case('kerr', twin); fits = []
for dl in DELTAS:
    K = model_curve('kerr', twin, dl, Ck, r_al); best = (np.inf, 0, 1)
    for s in np.arange(-40, 40 + 1e-9, 0.05):
        f = np.interp(Tr[fitw] - s, K['T'], K['F'], left=0, right=0); A = np.dot(f, Fs[fitw]) / max(np.dot(f, f), 1e-300)
        m = np.sqrt(np.mean((A * f - Fs[fitw])**2)) / norm
        if m < best[0]:
            best = (m, s, A)
    fits.append((best[0], dl, best[1], best[2], K)); print(f"Kerr a* = {twin}, delta = {dl}: linear mismatch {best[0]:.3f}, shift {best[1]:+.2f} M, amplitude {best[2]:.3f}", flush=True)
m, dl, s, A, K = min(fits, key=lambda f: f[0])
Fk = A * np.interp(Tr - s, K['T'], K['F'], left=0, right=0)
Fk_n = {n: A * np.interp(Tr - s, K['T'], K['orders'][n], left=0, right=0) for n in range(6)}
Fs_n = {n: np.interp(Tr, S['T'], S['orders'][n], left=0, right=0) for n in range(6)}

lines = [__doc__.strip().splitlines()[0],
         f"black shell chi = {chi}: ISCO r = {S['r_isco']:.3f}, period {S['P']:.2f} M, spot ends at the surface r = {S['r_end']:.3f}; nudge {DELTA_SHELL}",
         f"Kerr twin a* = {twin}: ISCO r = {K['r_isco']:.3f}, period {K['P']:.2f} M; best nudge {dl}, shift {s:+.2f} M, amplitude {A:.3f}, linear mismatch {m:.3f}",
         "T [M] | shell: total, direct (order 0), orders 1-5 | Kerr twin: total, direct, orders 1-5"]
for t in (-25, 0, 10, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90):
    j = np.argmin(np.abs(Tr - t))
    lines.append(f"{t:5d} | {Fs[j]:.2e} {Fs_n[0][j]:.1e} " + ' '.join(f'{Fs_n[n][j]:.1e}' for n in range(1, 6)) +
                 f" | {Fk[j]:.2e} {Fk_n[0][j]:.1e} " + ' '.join(f'{Fk_n[n][j]:.1e}' for n in range(1, 6)))
stem = os.path.join(pl.OUT, f'plunge_psfig_chi{chi:.2f}' + ('' if FLOOR == 1e-6 else f'_floor{FLOOR:g}'))
open(stem + '.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 8.5, 'legend.fontsize': 7.5})
PURPLE = '#A0005A'; KERRC = '#6CA6E0'                                    # dark magenta dashed (shell) over thick light blue (Kerr): hue AND lightness contrast                                                          # purple of paper Fig. 14
T_abs = Tr[np.where(Fs_n[0] > 0)[0][-1]]                                    # last direct light of the shell's spot
print(f"shell's spot seen reaching the surface at T = {T_abs:.2f} M")
fig, ax = plt.subplots(3, 1, figsize=(3.4, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 0.55, 1]))
cut = lambda F: np.where(F > FLOOR, F, np.nan)
ax[0].semilogy(Tr, cut(Fk), color=KERRC, lw=2.6, label=f'Kerr BH $a_*={twin:g}$ (twin), total')
ax[0].semilogy(Tr, cut(Fs), color=PURPLE, ls=(0, (4, 2.5)), lw=1.2, label=f'BSh $\\chi={chi:g}$, total')
ax[0].semilogy(Tr, cut(Fs_n[0]), color=PURPLE, ls=':', lw=1.1, label='BSh, direct image')
ax[0].semilogy(Tr, cut(Fk_n[0]), color=KERRC, ls=':', lw=1.6, label='Kerr BH, direct image')
for a in ax:
    a.axvline(T_abs, color=PURPLE, lw=0.7, alpha=0.6)
ax[0].text(T_abs + 1.5, 0.3, 'spot reaches\nthe surface', color=PURPLE, fontsize=7, va='top')
ax[0].set_ylim(FLOOR, 4); ax[0].set_ylabel('flux / ISCO-orbit mean'); ax[0].legend(loc='lower left', frameon=False, fontsize=6.5)
dF = Fk - Fs
ax[1].semilogy(Tr, np.where(dF > 0, dF, np.nan), color=KERRC, lw=1.2, label='Kerr BH $-$ BSh')
ax[1].semilogy(Tr, np.where(-dF > 0, -dF, np.nan), color=PURPLE, lw=1.0, alpha=0.8, label='BSh $-$ Kerr BH')
ax[1].set_ylim(max(FLOOR, 1e-9) / 10, 1); ax[1].set_ylabel('difference'); ax[1].legend(loc='upper right', frameon=False, fontsize=6.5)
ax[2].plot(Tr, Fk, color=KERRC, lw=2.6); ax[2].plot(Tr, Fs, color=PURPLE, ls=(0, (4, 2.5)), lw=1.2)
ax[2].set_ylabel('flux / ISCO-orbit mean'); ax[2].set_xlabel(r'observer time $T$ [$M$]'); ax[2].set_xlim(-60, 90)
sec = ax[0].secondary_xaxis('top', functions=(lambda t: t * SGRA_MIN, lambda q: q / SGRA_MIN)); sec.set_xlabel('minutes for Sgr A*')
fig.tight_layout(h_pad=0.4)
for ext in ('pdf', 'png'):
    fig.savefig(f'{stem}.{ext}', dpi=200)
cols = ['black shell chi=%g' % chi, 'Kerr twin a*=%g' % twin] + [f'shell order {n}' for n in range(6)] + [f'Kerr order {n}' for n in range(6)]
with open(stem + '.csv', 'w') as fh:
    fh.write(f'# {lines[0]}\n# {lines[1]}\n# {lines[2]}\n# flux in units of each model\'s mean flux over one ISCO orbit; T = 0 when light from the shell spot passing r = {r_al:.3f} M arrives\n')
    fh.write('T_M,' + ','.join(cols) + '\n')
    for j, t in enumerate(Tr):
        fh.write(f'{t:.2f},{Fs[j]:.6e},{Fk[j]:.6e},' + ','.join(f'{Fs_n[n][j]:.6e}' for n in range(6)) + ',' + ','.join(f'{Fk_n[n][j]:.6e}' for n in range(6)) + '\n')
with open(stem + '.md', 'w') as fh:
    fh.write(f'# Plunging hot spot, black shell chi = {chi:g} vs Kerr twin, i = {inc:g} deg: data of plunge_psfig_chi{chi:.2f}\n\n')
    fh.write('Point-source lensing (plunge_pointsource.py): orders 0-1 from the 400x400 screen, orders 2-5 from the 720x240 ring '
             'screen around the critical curve; spot = stream of gas elements, sigma = 0.15 M along the orbit; bolometric. '
             'Flux in units of each model\'s mean over one ISCO orbit. Converged to ~0.01 dex down to 1e-7 (chi = 0 test). '
             f'Full table (step {dT} M, also split by image order): plunge_psfig_chi{chi:.2f}.csv.\n\n')
    fh.write('\n'.join('    ' + l for l in lines[1:3]) + '\n\n| T [M] | black shell | Kerr twin |\n|---|---|---|\n')
    for j in range(0, len(Tr), 40):
        fh.write(f'| {Tr[j]:.0f} | {Fs[j]:.3e} | {Fk[j]:.3e} |\n')
print('wrote', stem + '.{pdf,png,csv,md,txt}')
