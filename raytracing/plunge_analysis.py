"""PIXEL-SUM ERA, SUPERSEDED by plunge_pointsource.py / plunge_ps_fig.py; kept because t_at_r is imported by them.
Light curves of a hot spot plunging from the ISCO, Kerr vs black shell, from the screens of plunge_lightcurve.py.

    python3 plunge_analysis.py [--sigma 0.3] [--N 400]

Writes results/plunge/plunge_lightcurves.{png,pdf}, plunge_summary.txt and plunge_lightcurves.csv.
Time axis: observer time in M, shifted so that T = 0 is when light (direct path delay of the camera) from the moment the hot
spot's centre passes r_align arrives; r_align is halfway between the shell's ISCO and its surface (the same r for
Kerr), so both curves are aligned on the same place in the plunge. Flux in units of the mean flux over the last ISCO orbit.
Sgr A*: 1 M = 21.2 s.
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from plunge_lightcurve import case, trajectory, lightcurve, OUT, R_CAM, opt

SGRA_S = 21.2


def load(model, chi, inc, N, fov=16.0):
    d = np.load(os.path.join(OUT, f"{model}_chi{chi:.2f}_i{inc:g}_N{N}_fov{fov:g}.npz"))
    return d['cr'], float(d['fov']) / int(d['N'])


def t_at_r(C, tr, r):
    rb = C['rbl'](tr['x']); i = np.where(np.diff(tr['x']) != 0)[0][0] + 1        # plunge part (x decreasing)
    return float(np.interp(r, rb[i:][::-1], tr['t'][i:][::-1]))


def run(chi, inc, N, sigma):
    out = {}
    if chi == 0.0:
        Ck = case('kerr', 0.0); trk = trajectory(Ck); cr, px = load('kerr', 0.0, inc, N)
        r_end = {'kerr': 2.0, 'shell': 2.25}; models = [('kerr', Ck, trk, cr, px, None), ('shell', Ck, trk, cr, px, 2.25)]
        r_al = 0.5 * (6.0 + 2.25)
    else:
        Ck = case('kerr', chi); trk = trajectory(Ck); crk, pxk = load('kerr', chi, inc, N)
        Cs = case('shell', chi); trs = trajectory(Cs); crs, pxs = load('shell', chi, inc, N)
        r_al = 0.5 * (float(Cs['rbl'](Cs['x_isco'])) + float(Cs['rbl'](Cs['x_end'])))
        models = [('kerr', Ck, trk, crk, pxk, None), ('shell', Cs, trs, crs, pxs, None)]
    for name, C, tr, cr, px, xstop in models:
        u = C['unit']; ta = t_at_r(C, tr, r_al) / u                          # alignment, M
        P = tr['P'] / u; t0 = tr['t'][0] / u; tend = (tr['t_end'] / u) if xstop is None else t_at_r(C, tr, xstop) / u
        tmin = np.nanmin(cr[:, :, 0]) / u; tmax = np.nanmax(cr[:, :, 0]) / u     # crossing times (negative)
        c0 = cr[:, 0]; okc = np.isfinite(c0[:, 1])
        near = okc.copy(); near[okc] = np.abs(C['rbl'](c0[okc, 1]) - r_al) < 0.2
        lag = -np.median(c0[near, 0]) / u                                     # direct delay from r_align to the camera
        T = np.unique(np.concatenate([np.arange(t0 + lag, ta + lag - 60, 1.0), np.arange(ta + lag - 60, ta + lag + 150, 0.05)]))
        F, Fn, Ca, Cb = lightcurve(cr, px, C, tr, sigma, T, x_stop=xstop)
        Tr = T - ta - lag
        orb = (Tr > t0 - ta + 5) & (Tr < t0 - ta + P - 5 + 5)                 # last ISCO orbit window (shifted by lag)
        Forb = F[(T >= t0 + lag + 20) & (T <= t0 + lag + 20 + P)].mean()
        out[name] = dict(T=Tr, F=F / Forb, Fn=Fn / Forb, Ca=Ca, Cb=Cb, P=P, t_end=tend - ta, Forb=Forb, r_al=r_al,
                         r_isco=float(C['rbl'](C['x_isco'])), r_end=float(C['rbl'](C['x_end'])) if xstop is None else 2.25,
                         E=tr['E'], lag=lag)
    return out


def last_time(T, F, level):
    """last time at which F exceeds level (nan if never)"""
    i = np.where(F > level)[0]
    return T[i[-1]] if len(i) else np.nan


if __name__ == '__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    sigma = opt('--sigma', 0.15); N = opt('--N', 400, int); inc = 20.0
    chis = [c for c in (0.0, 0.6, 0.8) if os.path.exists(os.path.join(OUT, f"{'kerr' if c == 0 else 'shell'}_chi{c:.2f}_i20_N{N}_fov16.npz"))]
    res = {c: run(c, inc, N, sigma) for c in chis}
    lines = [f"# hot spot plunging from the ISCO, i = {inc:g} deg, sigma = {sigma} M, screen N = {N}, fov 16 M; g from the gas velocity at each crossing",
             "# T: observer time (M) from the arrival of light emitted as the centre passes r_align; flux / mean flux on the ISCO orbit",
             "# Sgr A*: 1 M = 21.2 s"]
    fig, ax = plt.subplots(3, len(chis), figsize=(4.6 * len(chis), 10), squeeze=False)
    rows = []
    for j, c in enumerate(chis):
        R = res[c]; lab = {'kerr': 'Kerr' if c else 'Schwarzschild', 'shell': 'black shell'}
        lines.append(f"\nchi = {c}: r_align = {R['kerr']['r_al']:.3f} M")
        for name, col, ls in (('kerr', 'C0', '--'), ('shell', 'C3', '-')):
            d = R[name]
            ax[0, j].semilogy(d['T'], np.maximum(d['F'], 1e-14), color=col, ls=ls, lw=1.6, label=lab[name])
            ax[1, j].plot(d['T'], d['F'], color=col, ls=ls, lw=1.6, label=lab[name])
            vis = d['F'] > 1e-3                                       # centroid only where the spot is not negligibly faint
            ax[2, j].plot(d['T'], np.where(vis, d['Ca'], np.nan), color=col, ls=ls, lw=1.6, label=f"{lab[name]}: $\\alpha_c$")
            ax[2, j].plot(d['T'], np.where(vis, d['Cb'], np.nan), color=col, ls=ls, lw=0.9, alpha=0.6, label=f"{lab[name]}: $\\beta_c$")
            tl = {lv: last_time(d['T'], d['F'], lv) for lv in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6)}
            lines.append(f"  {lab[name]:14s} r_isco = {d['r_isco']:.3f}, plunge ends at r = {d['r_end']:.3f} (centre at T = {d['t_end']:+.1f} M emitted);"
                         + " last T with F > " + ", ".join(f"{lv:g}: {tl[lv]:+.1f}" for lv in tl))
            for T_, F_, a_, b_ in zip(d['T'][::4], d['F'][::4], d['Ca'][::4], d['Cb'][::4]):
                rows.append((c, name, T_, F_, a_, b_))
        # flux difference
        Tk, Fk = R['kerr']['T'], R['kerr']['F']; Ts, Fs = R['shell']['T'], R['shell']['F']
        ts_end = last_time(Ts, Fs, 1e-9)
        lines.append(f"  shell flux falls below 1e-9 for good at T = {ts_end:+.1f} M ({ts_end * SGRA_S / 60:+.1f} min for Sgr A*); "
                     f"just before that F = {np.interp(ts_end - 1, Ts, Fs):.2e}; Kerr at the same T: {np.interp(ts_end - 1, Tk, Fk):.2e}")
        ax[0, j].set_title(f"$\\chi={c}$, $i={inc:g}^\\circ$")
        ax[0, j].set_ylim(1e-8, 30); ax[0, j].set_xlim(-60, 120); ax[1, j].set_xlim(-40, 60)
        ax[2, j].set_xlim(-60, 60); ax[2, j].legend(fontsize=7, ncol=2)
        ax[2, j].set_xlabel('observer time $T$ [M]   (Sgr A*: 1 M = 21 s)')
        ax[0, j].legend(fontsize=8); ax[0, j].axhline(1, color='0.7', lw=0.6)
    ax[0, 0].set_ylabel('flux / mean flux on the ISCO orbit'); ax[1, 0].set_ylabel('flux / ISCO mean (linear)')
    ax[2, 0].set_ylabel('centroid on the screen [M]\n(shown while flux > $10^{-3}$)')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'plunge_lightcurves.{ext}'), dpi=140)
    open(os.path.join(OUT, 'plunge_summary.txt'), 'w').write('\n'.join(lines) + '\n')
    with open(os.path.join(OUT, 'plunge_lightcurves.csv'), 'w') as fh:
        fh.write('chi,model,T_M,flux_over_isco_mean,centroid_alpha_M,centroid_beta_M\n')
        fh.writelines(f"{a},{b},{t:.3f},{f:.6e},{ca:.4f},{cb:.4f}\n" for a, b, t, f, ca, cb in rows)
    print('\n'.join(lines))
