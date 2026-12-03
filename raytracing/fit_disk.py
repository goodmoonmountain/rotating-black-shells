"""What spin would a Kerr analysis infer from a black shell?  python3 fit_disk.py [n_rho n_phi] [inc]

Reads results/disk/*.pkl (run_disk.py), builds the thermal spectrum and the line profile of every case, and fits each
black-shell case with the Kerr grid, as an observer who assumes Kerr would:

  continuum fitting: free spin a* and accretion rate (mass, distance and inclination known, as for Cyg X-1). The
      thermal spectrum scales as S(e; Mdot) = s^3 S(e/s; 1), s = Mdot^(1/4), so the fit is over (a*, s) with the shape and
      the absolute flux both used; least squares in ln S over the band [band_lo, band_hi] x (peak of e S(e)), uniform
      weights. The colour correction drops out (it rescales e and S the same way for templates and data).
  reflection: line profile with emissivity r^-q (q = 3), free spin and normalisation, inner edge at the ISCO (Kerr) or
      at the black shell's inner edge (data); chi^2 with weights sqrt(L + 1% of max), i.e. counting noise.

The inferred spin is the minimum of chi^2 over the Kerr grid, refined by a cubic spline in ln r_ISCO(a*); if the
minimum sits at the largest grid spin, the result is reported as a lower limit ("pegged").
Writes results/disk/fit_<res>_i<inc>.txt and .png.
"""
import os, sys, glob, pickle, warnings, numpy as np
warnings.filterwarnings("ignore")
from scipy.optimize import minimize_scalar
from scipy.interpolate import CubicSpline
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from isco import kerr_isco

D = os.environ.get('DISK_DIR') or os.path.join(HERE, 'results', 'disk')   # DISK_DIR: e.g. the thermal branch (tidal_ads/)
E = np.geomspace(1e-3, 20, 900)                      # thermal energy grid (units of the flux temperature)
EDGES = np.linspace(0.02, 1.6, 400); EC = 0.5 * (EDGES[1:] + EDGES[:-1])
band_lo, band_hi = 0.25, 6.0
LINE_DEPOSIT = os.environ.get('LINE_DEPOSIT', 'nearest')   # 'tsc' for the electromagnetic paper line fits (see line())


def thermal(c, limb=False):
    h = c['hit']; t = np.interp(c['x_e'][h], c['disk']['x'], np.maximum(c['disk']['F'], 0) ** 0.25)
    gt = c['g'][h] * t; w = c['dOmega'][h]
    if limb:                                       # optional limb darkening, as disk_spectrum.pixels(c, limb=True)
        from disk_spectrum import LIMB_NORM
        w = w * (1 + 2.06 * c['mu'][h]) / LIMB_NORM
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        return np.array([np.sum(w * e**3 / np.expm1(e / gt)) for e in E])


def line(c, q=3.0, ns=8):
    """line profile with ns x ns sub-samples per screen cell: g and r bilinear between the four corner pixels where all
    four hit the disk, else nearest corner (kept if that corner hits). Removes the pixel noise of a plain histogram."""
    nr, nphi = c['res']
    R = np.hypot(c['alpha'], c['beta']).reshape(nr, nphi); P = np.arctan2(c['beta'], c['alpha']).reshape(nr, nphi) % (2 * np.pi)
    rho = R[:, 0]; dphi = 2 * np.pi / nphi
    G = c['g'].reshape(nr, nphi); Rr = c['r_e'].reshape(nr, nphi); H = c['hit'].reshape(nr, nphi)
    s = (np.arange(ns) + 0.5) / ns
    i0 = np.arange(nr - 1)[:, None, None, None]; j0 = np.arange(nphi)[None, :, None, None]; j1 = (j0 + 1) % nphi
    u = s[None, None, :, None]; v = s[None, None, None, :]
    corners = [(i0, j0, (1 - u) * (1 - v)), (i0 + 1, j0, u * (1 - v)), (i0, j1, (1 - u) * v), (i0 + 1, j1, u * v)]
    allhit = H[i0, j0] & H[i0 + 1, j0] & H[i0, j1] & H[i0 + 1, j1]
    gb = sum(w * np.nan_to_num(G[a, b]) for a, b, w in corners); rb = sum(w * np.nan_to_num(Rr[a, b]) for a, b, w in corners)
    near = [(i0 + (u >= 0.5), np.where(v >= 0.5, j1, j0))]
    ia, ja = near[0]; ia = np.broadcast_to(ia, gb.shape); ja = np.broadcast_to(ja, gb.shape)
    gn, rn, hn = G[ia, ja], Rr[ia, ja], H[ia, ja]
    allhit = np.broadcast_to(allhit, gb.shape)
    g = np.where(allhit, gb, gn); r = np.where(allhit, rb, rn); ok = allhit | hn
    rs = rho[i0] + (rho[i0 + 1] - rho[i0]) * u
    w = np.broadcast_to(rs * (rho[i0 + 1] - rho[i0]) / ns * dphi / ns, g.shape) / c.get('r_cam', 1000.0)**2
    g, r, w = g[ok], r[ok], w[ok]
    wt = w * g**4 * r**(-q)
    if LINE_DEPOSIT == 'tsc':                 # quadratic B-spline deposit onto the bin centres (uniform EDGES): the profile
        dg = EDGES[1] - EDGES[0]              # is then continuous in the rays' g, so it no longer jumps when the blue edge
        x = (g - EC[0]) / dg; i = np.rint(x).astype(int); f = x - i   # crosses a bin boundary (the electromagnetic paper, 2 Dec 2026)
        L = np.zeros(len(EC))
        for k, wk in ((i - 1, 0.5 * (0.5 - f)**2), (i, 0.75 - f**2), (i + 1, 0.5 * (0.5 + f)**2)):
            ok = (k >= 0) & (k < len(EC)); np.add.at(L, k[ok], (wt * wk)[ok])
    else:                                     # 'nearest': plain histogram (production default of the earlier draft)
        L, _ = np.histogram(g, bins=EDGES, weights=wt)
    return L / np.diff(EDGES)


def fit_thermal(Sd, K):
    ep = E[np.argmax(E * Sd)]; m = (E > band_lo * ep) & (E < band_hi * ep); lnd = np.log(Sd[m])
    out = []
    for a, SK in K:
        lk = lambda e: np.interp(np.log(e), np.log(E), np.log(np.maximum(SK, 1e-300)))
        f = lambda ls: np.sum((lnd - (3 * ls + lk(E[m] / np.exp(ls))))**2)
        r = minimize_scalar(f, bounds=(-1.5, 1.5), method='bounded', options=dict(xatol=1e-10))
        out.append((a, r.fun, 4 * r.x))                   # chi2, ln(Mdot_fit/Mdot_true)
    return out, ep


def thermal_fit(Sd, K, free_fcol=False, ebins=None):
    """continuous-spin continuum fit: the Kerr template between grid spins is interpolated linearly in ln S against
    u = ln r_ISCO(a*); free parameters: spin and s = Mdot^(1/4) (S -> s^3 S(e/s)); with free_fcol also an independent
    energy scale (S -> A S(e/B)), i.e. shape only. Returns dict(a, pegged, chi2, rms, dlnA, resid, band)."""
    from scipy.optimize import minimize
    ep = E[np.argmax(E * Sd)]; le = np.log(E)
    if ebins is None:                                    # default band: [band_lo, band_hi] x the peak of e S(e)
        m = (E > band_lo * ep) & (E < band_hi * ep); xe = le[m]; lnd = np.log(Sd[m])
    else:                                                # explicit energies (e.g. log bins of a band in keV, fit_disk_kev.py)
        xe = np.log(np.asarray(ebins)); lnd = np.interp(xe, le, np.log(np.maximum(Sd, 1e-300)))
    sp = np.array([a for a, _ in K]); u = np.log([kerr_isco(a)['r_bl'] for a in sp])
    lS = [np.log(np.maximum(S, 1e-300)) for _, S in K]
    def curve(w, i):
        return (1 - w) * lS[i] + w * lS[i + 1]

    def prof(w, i):
        """best scale(s) at interpolation weight w in interval i (1-D searches only). Fixed f_col: S -> s^3 S(e/s),
        one parameter ln s. Free f_col: S -> A S(e/B); ln A enters linearly and is solved for exactly, ln B by search."""
        T = curve(w, i)
        if free_fcol:
            def f(lb):
                d = lnd - np.interp(xe - lb, le, T); return np.sum((d - d.mean())**2)
            r = minimize_scalar(f, bounds=(-1.0, 1.0), method='bounded', options=dict(xatol=1e-10))
            d = lnd - np.interp(xe - r.x, le, T); return r.fun, (r.x, d.mean())
        f = lambda ls: np.sum((lnd - 3 * ls - np.interp(xe - ls, le, T))**2)
        r = minimize_scalar(f, bounds=(-1.0, 1.0), method='bounded', options=dict(xatol=1e-10))
        return r.fun, (r.x, 3 * r.x)

    # 1) the grid spins themselves; 2) refine only in the two intervals next to the best grid spin
    nodes = [prof(0.0, i)[0] for i in range(len(K) - 1)] + [prof(1.0, len(K) - 2)[0]]
    k = int(np.argmin(nodes)); best = None
    for i in {max(k - 1, 0), min(k, len(K) - 2)}:
        ws = np.linspace(0, 1, 21); v = [prof(w, i)[0] for w in ws]; j = int(np.argmin(v))
        lo, hi = ws[max(j - 1, 0)], ws[min(j + 1, 20)]
        for _ in range(40):                               # golden section in w
            m1 = lo + 0.382 * (hi - lo); m2 = lo + 0.618 * (hi - lo)
            if prof(m1, i)[0] < prof(m2, i)[0]: hi = m2
            else: lo = m1
        w = 0.5 * (lo + hi); v, sc = prof(w, i)
        if best is None or v < best[0]:
            best = (v, i, w, sc)
    c2, i, w, (lb, la) = best
    uu = (1 - w) * u[i] + w * u[i + 1]
    from scipy.optimize import brentq
    a = float(brentq(lambda v: np.log(kerr_isco(v)['r_bl']) - uu, 0.0, 1 - 1e-12, xtol=1e-14))
    peg = (i == len(K) - 2) and w >= 1 - 1e-6
    resid = lnd - la - np.interp(xe - lb, le, curve(w, i))
    return dict(a=a, pegged=peg, chi2=c2, rms=np.sqrt(c2 / len(xe)), resid=resid, band=np.exp(xe) / ep, dlnA=la)


def fit_line(Ld, K):
    sig = np.sqrt(Ld + 0.01 * Ld.max()); out = []
    for a, LK in K:
        A = np.sum(Ld * LK / sig**2) / np.sum(LK**2 / sig**2)
        out.append((a, np.sum(((Ld - A * LK) / sig)**2), A))
    return out


def best(res):
    a = np.array([r[0] for r in res]); c2 = np.array([r[1] for r in res]); i = int(np.argmin(c2))
    if i == len(a) - 1:
        return a[-1], True, c2[i]
    u = np.log([kerr_isco(v)['r_bl'] for v in a])
    lo, hi = max(i - 2, 0), min(i + 3, len(a))
    cs = CubicSpline(u[lo:hi][::-1], c2[lo:hi][::-1])
    uu = np.linspace(u[min(i + 1, len(a) - 1)], u[max(i - 1, 0)], 2001); k = np.argmin(cs(uu))
    rr = np.exp(uu[k]); ab = np.array([kerr_isco(v)['r_bl'] for v in np.linspace(0, 0.99999, 20001)])
    return float(np.interp(-rr, -ab, np.linspace(0, 0.99999, 20001))), False, float(c2[i])   # chi2: grid minimum


if __name__ == '__main__':
    res = sys.argv[1:3] if len(sys.argv) > 2 else ['160', '96']; inc = sys.argv[3] if len(sys.argv) > 3 else '27.5'
    sfx = f"_i{inc}_{res[0]}x{res[1]}.pkl"
    cases = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(os.path.join(D, '*' + sfx)))]
    kerr = sorted([c for c in cases if c['model'] == 'kerr'], key=lambda c: c['meta']['spin'])
    shell = sorted([c for c in cases if c['model'] == 'shell'], key=lambda c: c['meta']['spin'])
    KT = [(c['meta']['spin'], thermal(c)) for c in kerr]; KL = [(c['meta']['spin'], line(c)) for c in kerr]
    fout = open(os.path.join(D, f"fit_{res[0]}x{res[1]}_i{inc}.txt"), 'w')
    def say(s):
        print(s, flush=True); fout.write(s + '\n')
    say(f"Kerr grid: {len(kerr)} spins, max {kerr[-1]['meta']['spin'] if kerr else '-'}; inclination {inc} deg; screen {res[0]}x{res[1]}")
    say("self-test (Kerr fitted with the Kerr grid, leaving each one out):")
    for j, c in enumerate(kerr):
        if c['meta']['spin'] in (0.7, 0.9, 0.98, 0.998) and 0 < j < len(kerr) - 1:   # interior grid points only
            Kx = [k for i, k in enumerate(KT) if i != j]; Lx = [k for i, k in enumerate(KL) if i != j]
            at = thermal_fit(KT[j][1], Kx); al = best(fit_line(KL[j][1], Lx))
            say(f"  a={c['meta']['spin']}: thermal -> {at['a']:.5f} (rms {at['rms']:.1e}), line -> {al[0]:.4f}{' (pegged)' if al[1] else ''}")
    say("\n chi_BSh  edge     r_in   eta    BL/Mdot | a*(continuum) rms_ln  dlnMdot | free f_col: a*  rms_ln | a*(Fe line) | g_min")
    rows = []
    for c in shell:
        Sd, Ld = thermal(c), line(c)
        tf = thermal_fit(Sd, KT); tg = thermal_fit(Sd, KT, free_fcol=True)
        at = (tf['a'], tf['pegged']); dm = tf['dlnA'] * 4 / 3
        al = best(fit_line(Ld, KL))
        e = c['edge']; bl = e.get('boundary_layer', 0.0)
        rows.append(dict(chi=c['meta']['spin'], edge=e['kind'], r_in=e['r'], eta=c['disk']['eff'], bl=bl,
                         a_th=at[0], peg_th=at[1], rms_th=tf['rms'], a_free=tg['a'], rms_free=tg['rms'], resid=tf['resid'], band=tf['band'], a_fe=al[0], peg_fe=al[1], gmin=np.nanmin(c['g']), S=Sd, L=Ld))
        say(f" {c['meta']['spin']:.4f}  {e['kind']:8s} {e['r']:.4f} {c['disk']['eff']:.4f} {bl:6.3f} | "
            f"{('>' if at[1] else ' ')}{at[0]:.5f}  {tf['rms']:.1e}  {dm:+.3f} | {('>' if tg['pegged'] else ' ')}{tg['a']:.5f}  {tg['rms']:.1e} | "
            f"{('>' if al[1] else ' ')}{al[0]:.5f}   | {np.nanmin(c['g']):.4f}")
    fout.close()
    pickle.dump(dict(rows=rows, kerr_spins=[k[0] for k in KT]), open(os.path.join(D, f"fit_{res[0]}x{res[1]}_i{inc}.pkl"), 'wb'))
    # figure
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    ch = np.array([r['chi'] for r in rows])
    for k, lab, mk in (('a_th', 'continuum fitting', 'o-'), ('a_fe', 'Fe line (q = 3)', 's--')):
        v = np.array([r[k] for r in rows]); pg = np.array([r['peg_' + k[2:]] for r in rows])
        ax[0].plot(ch, 1 - v, mk, label=lab)
        ax[0].plot(ch[pg], 1 - v[pg], 'v', c='k', ms=9, mfc='none')
    xx = np.linspace(0.25, 0.94, 50); ax[0].plot(xx, 1 - xx, 'k:', lw=1, label='a* = chi')
    ax[0].axvline(0.938, c='C3', lw=1); ax[0].text(0.936, 0.3, 'max spin\n(gas NEC/DEC)', ha='right', color='C3', fontsize=8)
    ax[0].set_yscale('log'); ax[0].set_xlabel(r'black-shell spin $\chi$'); ax[0].set_ylabel(r'$1-a_*$ inferred assuming Kerr')
    ax[0].set_title(f'Kerr spin inferred from a black shell (i = {inc}°)', fontsize=10); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    for r in rows:
        if round(r['chi'], 3) in (0.7, 0.88, 0.9, 0.938):
            ax[1].loglog(E, E * r['S'], label=fr"BSh $\chi$={r['chi']:.3f}")
            ax[2].plot(EC, r['L'] / r['L'].max(), label=fr"BSh $\chi$={r['chi']:.3f}")
    for a, S in KT:
        if a in (0.7, 0.9, 0.998):
            ax[1].loglog(E, E * S, ':', lw=1, label=f'Kerr a={a}')
    for a, L in KL:
        if a in (0.7, 0.9, 0.998):
            ax[2].plot(EC, L / L.max(), ':', lw=1, label=f'Kerr a={a}')
    ax[1].set_ylim(1e-6 * max(np.max(E * r['S']) for r in rows), None); ax[1].set_xlabel('photon energy (flux-temperature units)')
    ax[1].set_ylabel(r'$E\,S(E)$'); ax[1].set_title('thermal disk spectrum', fontsize=10); ax[1].legend(fontsize=7)
    ax[2].set_xlabel(r'$E/E_{\rm line}$'); ax[2].set_ylabel('line flux (peak-normalised)'); ax[2].set_title('relativistic line, emissivity $r^{-3}$', fontsize=10)
    ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(D, f"fit_{res[0]}x{res[1]}_i{inc}.png"), dpi=130)
