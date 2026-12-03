"""VLBI layer, stage 1: interferometric photon-ring observables from the critical curve alone (no emission model).

    python3 vlbi_ring.py                 (reads results/vlbi/ring_*.pkl from run_vlbi_ring.py; writes
                                          results/vlbi/vlbi_ring.txt and results/vlbi/*.png)

Background (Johnson et al. 2020, Gralla, Lupsasca & Marrone 2020): at long baselines u the visibility of a thin ring is
the sum of two contributions, from the two points of the ring where its tangent is perpendicular to the baseline
direction (the support points). The interference of the two gives |V| a periodicity in u set by the projected
diameter d(varphi) along the baseline angle varphi; the n-th subring dominates for u >~ 1/w_n (w_n its width). For a
black hole the subrings pile up at the critical curve without end, so d(varphi) of the critical curve is what
long-baseline VLBI measures, at every varphi.

Here, per black-shell solution (chi, inclination i):
 1. shape: d(varphi) of the shell's critical curve, against (a) Kerr with the same M, chi, i, camera at r = 1000 M
    (kerr.critical_curve), and (b) the best-fitting Kerr curve with M, a, i and the position angle all free (Bardeen
    curve at infinity). (b) is the question VLBI asks: can a Kerr ring mimic the shell? The same fit applied to the
    finite-distance Kerr curve of (a) gives the floor of the method (camera at 1000 M vs infinity, sampling).
 2. limb: the fraction of the ring (arc length) that is the image of the limb, and the fraction of baseline angles
    for which a support point lies on the limb arc. For those baselines one of the two interfering contributions has
    no subrings beyond order n_max = N_out - 1 (N_out = crossings just outside rho_c at the support point).
 3. scales: band widths w_n (n = 1, 2) from the existing lensing-band runs (results/shell_bands_*.pkl) and the
    baselines u_n = 1/(w_n theta_g) at which subring n takes over, for M87* and Sgr A*. The band width is the width of
    the image of the whole equatorial plane at order n, an upper bound on the subring width for any emission confined
    to the plane, so u_n is a lower bound on the baseline needed.
Shell curves are resampled with a periodic cubic spline (limb arcs have kinks at their ends, where an FFT
interpolation would ring); 180 samples at 2 deg.
"""
import os, sys, glob, pickle, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scipy.interpolate import CubicSpline

D = os.environ.get('VLBI_DIR', os.path.join(HERE, 'results', 'vlbi'))
NTH = 360                                           # baseline angles in [0, pi)
TH = np.linspace(0, np.pi, NTH, endpoint=False)
# angular gravitational radius GM/(c^2 D) in micro-arcseconds
THETA_G = {'M87*': 3.8, 'Sgr A*': 4.8}
UAS = np.pi / 180 / 3600 * 1e-6


def dense(phi, rho, m=4096):
    """periodic cubic spline of rho(phi) -> m points (alpha, beta, phi)"""
    p = np.append(phi, phi[0] + 2 * np.pi); r = np.append(rho, rho[0])
    s = CubicSpline(p, r, bc_type='periodic'); q = phi[0] + np.arange(m) * 2 * np.pi / m; rr = s(q)
    return rr * np.cos(q), rr * np.sin(q), np.mod(q, 2 * np.pi)


def support(alpha, beta, th=TH):
    """projected diameter d(th) and the indices of the two support points"""
    P = np.outer(np.cos(th), alpha) + np.outer(np.sin(th), beta)
    return P.max(1) - P.min(1), P.argmax(1), P.argmin(1)


def photon_r(a, th, n):
    """radii of the spherical photon orbits seen by an observer at polar angle th: the interval where
    Theta(r) >= 0, between its roots (found exactly, so the curve's ends on the beta = 0 line are included), sampled
    as r1 + (r2 - r1)(1 - cos s)/2 (beta ~ sqrt(r - r1) is then smooth in s)"""
    from scipy.optimize import brentq
    rm = 2 * (1 + np.cos(2 / 3 * np.arccos(a))); rp = 2 * (1 + np.cos(2 / 3 * np.arccos(-a)))
    def Th(r):
        xi = (r * r * (3 - r) - a * a * (r + 1)) / (a * (r - 1))
        eta = r**3 * (4 * a * a - r * (r - 3)**2) / (a * a * (r - 1)**2)
        return eta + a * a * np.cos(th)**2 - xi**2 / np.tan(th)**2
    g = np.linspace(rm, rp, 4001); T = Th(g); ok = np.where(T >= 0)[0]
    r1 = brentq(Th, g[ok[0] - 1], g[ok[0]], xtol=1e-15) if ok[0] > 0 else rm
    r2 = brentq(Th, g[ok[-1]], g[ok[-1] + 1], xtol=1e-15) if ok[-1] < len(g) - 1 else rp
    r = r1 + (r2 - r1) * 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    xi = (r * r * (3 - r) - a * a * (r + 1)) / (a * (r - 1))
    eta = r**3 * (4 * a * a - r * (r - 3)**2) / (a * a * (r - 1)**2)
    return r, xi, eta, np.maximum(Th(r), 0)


def bardeen(a, inc, n=1500):
    """Kerr critical curve at infinity (M = 1): screen points, both branches"""
    r, xi, eta, T = photon_r(a, inc, n)
    al = -xi / np.sin(inc); be = np.sqrt(T)
    return np.concatenate([al, al[::-1]]), np.concatenate([be, -be[::-1]])


def d_kerr(p):
    M, a, incd, th0 = p
    al, be = bardeen(np.clip(a, 1e-4, 0.99999), np.radians(np.clip(incd, 0.5, 89.5)))
    return M * support(al, be, TH - th0)[0]


NTF = 2880                                          # fine baseline-angle grid for the position-angle shift
THF = np.linspace(0, np.pi, NTF, endpoint=False)
_DK = {}


def d0_kerr(a, incd):
    """Kerr d(th) at infinity, M = 1, position angle 0, on the fine grid (cached)"""
    key = (round(float(a), 9), round(float(incd), 7))
    if key not in _DK:
        al, be = bardeen(np.clip(a, 1e-4, 0.99999), np.radians(np.clip(incd, 0.5, 89.5)), n=1200)
        _DK[key] = support(al, be, THF)[0]
    return _DK[key]


def _inner(d0, d_obs, mask, th0s=np.radians(np.linspace(-20, 20, 81))):
    """for a fixed Kerr shape d0: best position angle (scan + golden refinement) and mass (closed form)"""
    dm = np.mean(d_obs)
    def cost(t):
        dd = np.interp(np.mod(TH - t, np.pi), THF, d0, period=np.pi)[mask]; o = d_obs[mask]
        M = dd @ o / (dd @ dd); r = (M * dd - o) / dm
        return r @ r, M, r
    c = [cost(t)[0] for t in th0s]; k = int(np.argmin(c)); lo, hi = th0s[max(k - 1, 0)], th0s[min(k + 1, len(th0s) - 1)]
    g = (np.sqrt(5) - 1) / 2
    for _ in range(40):
        x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
        if cost(x1)[0] < cost(x2)[0]: hi = x2
        else: lo = x1
    t = 0.5 * (lo + hi); C, M, r = cost(t)
    return C, M, t, r


def fit_kerr(d_obs, mask, chi, incd):
    """best Kerr (M, a, i, position angle) to d_obs on the masked baseline angles; relative residuals.
    Profile fit: M in closed form and the position angle by a 1-D search for each (a, i); (a, i) from a grid scan
    (a 0.02-0.998, i 1-89 deg) refined by Nelder-Mead from the best grid points. The misfit has several narrow valleys
    in (a, i) (at low inclination one near a = 1, i of a few degrees), so the starts are the 4 best grid points overall
    plus the best grid point in each spin band (a < 0.5, 0.5-0.9, > 0.9); a single global top-4 can all sit in one
    valley and miss the deeper one."""
    from scipy.optimize import minimize
    f = lambda a, i: _inner(d0_kerr(a, i), d_obs, mask)[0]
    A = np.concatenate([np.linspace(0.02, 0.9, 23), np.linspace(0.92, 0.96, 3), [0.97, 0.98, 0.985, 0.99, 0.994, 0.998]])
    I = np.arange(1.0, 89.5, 2.0)
    G = np.array([[f(a, i) for i in I] for a in A])
    starts = list(np.argsort(G.ravel())[:4])
    for band in (A < 0.5, (A >= 0.5) & (A <= 0.9), A > 0.9):
        Gb = np.where(band[:, None], G, np.inf); starts.append(int(np.argmin(Gb)))
    best = None
    for idx in dict.fromkeys(starts):
        ja, ji = np.unravel_index(idx, G.shape)
        m = minimize(lambda p: f(np.clip(p[0], 1e-3, 0.99999), np.clip(p[1], 0.5, 89.5)), [A[ja], I[ji]], method='Nelder-Mead',
                     options=dict(xatol=1e-7, fatol=1e-16, maxiter=600))
        if best is None or m.fun < best.fun:
            best = m
    a, i = np.clip(best.x[0], 1e-3, 0.99999), np.clip(best.x[1], 0.5, 89.5)
    C, M, t, r = _inner(d0_kerr(a, i), d_obs, mask)
    _DK.clear()
    return dict(M=float(M), a=float(a), i=float(i), th0=float(np.degrees(t)), rms=float(np.sqrt(np.mean(r**2))),
                max=float(np.max(np.abs(r))))


def fit_mass_only(d_obs, a, incd):
    """Kerr with the true spin and inclination, M and position angle free"""
    C, M, t, r = _inner(d0_kerr(a, incd), d_obs, np.ones(NTH, bool)); _DK.clear()
    return dict(M=float(M), rms=float(np.sqrt(np.mean(r**2))), max=float(np.max(np.abs(r))))


def fit_spin_mass(d_obs, incd):
    """Kerr with the inclination known (e.g. from a jet), spin, M and position angle free"""
    from scipy.optimize import minimize_scalar
    m = np.ones(NTH, bool); f = lambda a: _inner(d0_kerr(a, incd), d_obs, m)[0]
    A = np.linspace(0.02, 0.999, 50); k = int(np.argmin([f(a) for a in A]))
    s = minimize_scalar(f, bounds=(A[max(k - 1, 0)], A[min(k + 1, len(A) - 1)]), method='bounded', options=dict(xatol=1e-8))
    C, M, t, r = _inner(d0_kerr(s.x, incd), d_obs, m); _DK.clear()
    return dict(a=float(s.x), M=float(M), rms=float(np.sqrt(np.mean(r**2))), max=float(np.max(np.abs(r))))


def kerr_same(chi, incd, r_cam, n=600):
    """Kerr with the same M, chi, i and camera (finite distance, as traced): d(th) and the curve. As
    kerr.critical_curve, but with the orbit radii from photon_r (curve ends included)."""
    import kerr, camera, jax.numpy as jnp
    st = kerr.spacetime(chi); xc = st.camera_point(r_cam, np.radians(incd)); a = chi
    r_o, th = float(xc[1]), float(xc[2]); Del = r_o**2 - 2 * r_o + a * a
    r, xi, eta, T = photon_r(a, th, n)
    out = []
    for sgn in (1, -1):
        out.append(np.array([[float(v) for v in camera.screen_of_momentum(
            st, xc, jnp.array([-1.0, np.sqrt(max(kerr._R(r_o, a, x_, e_), 0)) / Del, sgn * np.sqrt(T_), x_]), r_cam)]
            for x_, e_, T_ in zip(xi, eta, T)]))
    pts = np.vstack([out[0], out[1][::-1]])
    return support(pts[:, 0], pts[:, 1])[0], pts


def band_widths(chi, incd):
    """w_1, w_2 (shell and Kerr) vs phi from the lensing-band runs, if one exists for (chi, i)"""
    fs = sorted(glob.glob(os.path.join(HERE, 'results', f'shell_bands_chi{chi:g}_i{incd:g}_*.pkl')))
    fs = [f for f in fs if f.endswith('_56_32.pkl')] or fs
    if not fs:
        return None
    b = pickle.load(open(fs[0], 'rb'))
    w = {s: [b[s]['outer'][n] - b[s]['inner'][n] for n in (1, 2)] for s in ('shell', 'kerr')}
    return dict(phi=b['phi'], w=w, limb=b['shell'].get('limb', np.zeros(len(b['phi']), bool)),
                N_out=b['shell'].get('N_out'))


def analyse_case(c, kind, incd, R, r_cam, phi, cache=None):
    cache = {} if cache is None else cache
    rc, limb = R['rho_c'], R['limb']
    out = dict(chi=c, kind=kind, inc=incd)
    if not np.all(np.isfinite(rc)):
        out['note'] = f"{int(np.isnan(rc).sum())} nan in rho_c"; return out
    al, be, q = dense(phi, rc)
    ds, imax, imin = support(al, be)
    # limb flag of each dense point: that of the nearest sample
    k = np.round((q - phi[0]) / (phi[1] - phi[0])).astype(int) % len(phi); lp = limb[k]
    seg = np.hypot(np.diff(np.append(al, al[0])), np.diff(np.append(be, be[0])))
    out['f_arc'] = float(np.sum(seg[lp]) / np.sum(seg))
    on = lp[imax] | lp[imin]; out['f_base'] = float(np.mean(on))
    if on.any():
        Ns = np.concatenate([R['N_out'][k[imax[on & lp[imax]]]], R['N_out'][k[imin[on & lp[imin]]]]])
        out['n_max'] = (int(Ns.min()) - 1, int(Ns.max()) - 1)
        out['th_limb'] = np.degrees(TH[on])
    dk, pts = cache.setdefault(('kerr', c, incd), kerr_same(c, incd, r_cam))
    out['same'] = dict(rms=float(np.sqrt(np.mean(((ds - dk) / dk.mean())**2))), max=float(np.max(np.abs(ds - dk)) / dk.mean()),
                       mean=float(ds.mean() / dk.mean() - 1))
    out['fit_all'] = fit_kerr(ds, np.ones(NTH, bool), c, incd)
    if on.any() and (~on).sum() > 20:
        out['fit_ring'] = fit_kerr(ds, ~on, c, incd)
    out['fit_Monly'] = fit_mass_only(ds, c, incd)
    out['fit_ifixed'] = fit_spin_mass(ds, incd)
    out['floor'] = cache.setdefault(('floor', c, incd), fit_kerr(dk, np.ones(NTH, bool), c, incd))
    out['d'] = ds; out['dk'] = dk; out['on'] = on; out['curve'] = (al, be, lp); out['kcurve'] = pts
    out['bands'] = band_widths(c, incd)
    return out


def _job(args):
    f, incd = args
    res = pickle.load(open(f, 'rb'))
    r = analyse_case(res['chi'], res['kind'], incd, res['inc'][incd], res['r_cam'], res['phi'])
    print(f"chi {r['chi']:.4f} i {incd:g}: done", flush=True)
    return r


def main(nproc=6):
    """all cases in results/vlbi/ring_*.pkl, nproc processes; cases already in vlbi_ring.pkl are kept"""
    from multiprocessing import get_context
    out_f = os.path.join(D, 'vlbi_ring.pkl')
    done = pickle.load(open(out_f, 'rb')) if os.path.exists(out_f) else []
    have = {(round(r['chi'], 6), r['inc']) for r in done if 'note' not in r}
    done = [r for r in done if (round(r['chi'], 6), r['inc']) in have]
    jobs = []
    for f in sorted(glob.glob(os.path.join(D, 'ring_*.pkl'))):
        res = pickle.load(open(f, 'rb'))
        jobs += [(f, i) for i in sorted(res['inc']) if (round(res['chi'], 6), i) not in have]
    with get_context('spawn').Pool(nproc) as pool:
        new = pool.map(_job, jobs, chunksize=1)
    rows = sorted(done + new, key=lambda r: (r['chi'], r['inc']))
    pickle.dump(rows, open(out_f, 'wb'))
    report(rows)


def _refit_job(r):
    m = np.ones(NTH, bool)
    r['fit_all'] = fit_kerr(r['d'], m, r['chi'], r['inc'])
    if 'fit_ring' in r:
        r['fit_ring'] = fit_kerr(r['d'], ~r['on'], r['chi'], r['inc'])
    r['floor'] = fit_kerr(r['dk'], m, r['chi'], r['inc'])
    print(f"chi {r['chi']:.4f} i {r['inc']:g}: refit, rms {r['fit_all']['rms']:.2e}", flush=True)
    return r


def refit(nproc=6):
    """redo only the free-(a, i) Kerr fits (fit_all, fit_ring, floor) on the stored d of vlbi_ring.pkl"""
    from multiprocessing import get_context
    out_f = os.path.join(D, 'vlbi_ring.pkl')
    rows = pickle.load(open(out_f, 'rb'))
    keep = [r for r in rows if 'note' in r]
    with get_context('spawn').Pool(nproc) as pool:
        new = pool.map(_refit_job, [r for r in rows if 'note' not in r], chunksize=1)
    rows = sorted(keep + new, key=lambda r: (r['chi'], r['inc']))
    pickle.dump(rows, open(out_f, 'wb'))
    report(rows)


def report(rows):
    L = ["VLBI ring observables from the critical curve (vlbi_ring.py). d = projected diameter vs baseline angle;",
         "residuals relative to the mean diameter. 'same': Kerr with the same M, chi, i. 'fit': best Kerr with M, a, i,",
         "position angle free (Bardeen curve at infinity); 'floor': the same fit applied to the finite-distance Kerr curve",
         "of 'same' (method floor). f_arc: fraction of the ring (arc length) that is limb; f_base: fraction of baseline",
         "angles with a support point on the limb; n_max: highest subring order that exists at those support points.", "",
         f"{'chi':>7s} {'i':>4s} {'same<d>':>9s} {'same rms':>9s} {'same max':>9s} | {'fit rms':>9s} {'fit max':>9s} "
         f"{'M':>7s} {'a':>7s} {'i_fit':>6s} | {'floor':>8s} | {'f_arc':>6s} {'f_base':>6s} {'n_max':>6s} | "
         f"{'fit w/o limb':>12s}"]
    for r in rows:
        if 'note' in r:
            L.append(f"{r['chi']:7.4f} {r['inc']:4g}  {r['note']}"); continue
        s, f, fl = r['same'], r['fit_all'], r['floor']
        nm = f"{r['n_max'][0]}-{r['n_max'][1]}" if 'n_max' in r else '-'
        fr = f"{r['fit_ring']['rms']:.1e}/{r['fit_ring']['max']:.1e}" if 'fit_ring' in r else '-'
        L.append(f"{r['chi']:7.4f} {r['inc']:4g} {s['mean']:+9.2e} {s['rms']:9.2e} {s['max']:9.2e} | {f['rms']:9.2e} "
                 f"{f['max']:9.2e} {f['M']:7.4f} {f['a']:7.4f} {f['i']:6.1f} | {fl['rms']:8.1e} | {r['f_arc']:6.3f} "
                 f"{r['f_base']:6.3f} {nm:>6s} | {fr:>12s}")
    L += ["", "Partial Kerr fits: 'M only' = Kerr with the true spin and inclination (M, position angle free);",
          "'i known' = inclination fixed at the true value (as for M87* from its jet), spin, M, position angle free.",
          f"{'chi':>7s} {'i':>4s} | {'M only rms':>10s} {'max':>9s} {'M':>7s} | {'i known rms':>11s} {'max':>9s} {'a':>7s} {'M':>7s}"]
    for r in rows:
        if 'fit_Monly' not in r or 'fit_ifixed' not in r:
            continue
        a, b = r['fit_Monly'], r['fit_ifixed']
        L.append(f"{r['chi']:7.4f} {r['inc']:4g} | {a['rms']:10.2e} {a['max']:9.2e} {a['M']:7.4f} | {b['rms']:11.2e} {b['max']:9.2e} "
                 f"{b['a']:7.4f} {b['M']:7.4f}")
    L += ["", "Absolute sizes: the mean diameter is ~10.2 M = 39 uas for M87* (theta_g = 3.8 uas), 49 uas for Sgr A*",
          "(theta_g = 4.8 uas); a relative residual 1e-3 is 0.04 / 0.05 uas.", "",
          "Subring scales from the lensing-band runs: mean band width w_n (M) on the photon-ring part and on the limb arc,",
          "and u_n = 1/(w_n theta_g) in G-lambda (lower bound on the baseline where subring n dominates)."]
    L.append(f"{'chi':>7s} {'i':>4s} {'n':>2s} {'w Kerr':>8s} {'w shell':>8s} {'w limb':>8s} | "
             + ' '.join(f"{'u '+k+' Kerr':>14s} {'u '+k+' limb':>14s}" for k in THETA_G))
    for r in rows:
        b = r.get('bands')
        if not b:
            continue
        for n in (1, 2):
            wk = np.nanmean(b['w']['kerr'][n - 1]); ring = ~b['limb']
            ws = np.nanmean(b['w']['shell'][n - 1][ring])
            wl = np.nanmean(b['w']['shell'][n - 1][b['limb']]) if b['limb'].any() else np.nan
            u = lambda w, tg: 1 / (w * tg * UAS) / 1e9
            L.append(f"{r['chi']:7.4f} {r['inc']:4g} {n:2d} {wk:8.4f} {ws:8.4f} {wl:8.4f} | "
                     + ' '.join(f"{u(wk, tg):14.0f} {u(wl, tg):14.0f}" for tg in THETA_G.values()))
    s = '\n'.join(L); print(s)
    open(os.path.join(D, 'vlbi_ring.txt'), 'w').write(s + '\n')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'refit':
        refit()
    elif len(sys.argv) > 1 and sys.argv[1] == 'report':
        report(pickle.load(open(os.path.join(D, 'vlbi_ring.pkl'), 'rb')))
    else:
        main()
