"""Critical curve and lensing bands on the screen.

A screen ray is labelled by its number N of equatorial crossings (before absorption or escape). The n-th lensing
band is {N >= n+1} (n = 0: direct image); its inner boundary for n = 0 is the edge of the inner shadow. The critical
curve is the outermost boundary between absorbed (or trapped) and escaping rays.

Along each screen direction phi (alpha = rho cos phi, beta = rho sin phi):
  1. a coarse scan in rho brackets the critical curve and the n = 0 edges; all are refined by bisection;
  2. for n >= 1 the edges are nested: inner edge in [inner_{n-1}, rho_c - delta], outer edge in
     [rho_c + delta, outer_{n-1}] (N -> infinity at rho_c on both sides). The nesting is verified, not assumed:
     the predicate must be False / True at the two ends of every bracket, else the edge is returned as nan.
  3. limb-bounded arcs: if the absorbing surface lies outside the would-be photon orbits (e.g. the prograde
     equatorial light ring of a fast-spinning black shell), the absorbed/escaping boundary on part of the screen is
     the image of the surface limb, not a photon ring: N stays finite as rho -> rho_c. This is detected by
     `limb_test` (the escaping ray just outside rho_c touches the surface, from the tracer's 'gapmin'); there, band n
     with N_in < n+1 <= N_out (N_in, N_out = crossings just inside / outside rho_c) is bounded on the inside by the
     limb: inner[n] = rho_c and limb_inner[n] = True; bands with n+1 > N_out do not exist there (nan).
     With Spacetime.gap the grazing absorption is located to the interpolant accuracy, so limb arcs reach the same
     tolerance as photon-ring arcs (checks/check_limb.py).
All bisections of a stage are evaluated together, as one batch of rays per iteration.
"""
import numpy as np
import jax.numpy as jnp
import camera
from integrator import make_tracer, ESCAPED, ABSORBED


class Classifier:
    """screen (alpha, beta) -> tracer output, in fixed-size chunks (one compilation)"""

    def __init__(self, st, r_cam, inc, r_esc_factor=100.0, chunk=256, **tracer_opts):
        self.st, self.D = st, float(r_cam)
        self.xcam = st.camera_point(r_cam, inc)
        self.tracer = make_tracer(st, r_esc=r_esc_factor * r_cam, **tracer_opts)
        self.chunk = chunk; self.nrays = 0

    def at_inclination(self, inc):
        """move the camera to inclination inc (radians), keeping the compiled tracer"""
        self.xcam = self.st.camera_point(self.D, inc)
        return self

    def __call__(self, alpha, beta):
        alpha = np.atleast_1d(np.asarray(alpha, float)); beta = np.atleast_1d(np.asarray(beta, float))
        n = len(alpha); out = []
        for i in range(0, n, self.chunk):
            a = alpha[i:i + self.chunk]; b = beta[i:i + self.chunk]; m = len(a)
            pa = np.concatenate([a, np.full(self.chunk - m, a[-1])]); pb = np.concatenate([b, np.full(self.chunk - m, b[-1])])
            y0 = camera.screen_rays(self.st, self.xcam, jnp.array(pa), jnp.array(pb), self.D)
            o = self.tracer(y0)
            out.append({k: np.asarray(v)[:m] for k, v in o.items()})
        self.nrays += n
        return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def _pred(o, thr):
    """thr < 0: escaped; thr >= 0: at least thr crossings"""
    return np.where(thr < 0, o['status'] == ESCAPED, o['ncross'] >= thr)


def bisect(cls, phi, lo, hi, thr, tol):
    """vectorised bisection; pred(lo) = False, pred(hi) = True (lo may be > hi). Brackets with nan stay nan."""
    lo, hi = np.array(lo, float), np.array(hi, float)
    good = np.isfinite(lo) & np.isfinite(hi)
    if good.any():
        it = int(np.ceil(np.log2(np.max(np.abs(hi - lo)[good]) / tol))) + 1
        c, s = np.cos(phi[good]), np.sin(phi[good])
        L, H, T = lo[good], hi[good], thr[good]
        for _ in range(max(it, 1)):
            m = 0.5 * (L + H); p = _pred(cls(m * c, m * s), T)
            L, H = np.where(p, L, m), np.where(p, m, H)
        lo[good], hi[good] = L, H
    out = 0.5 * (lo + hi); out[~good] = np.nan
    return out


def check_ends(cls, phi, lo, hi, thr):
    """verify pred(lo) = False and pred(hi) = True; invalidate brackets that fail"""
    lo, hi = np.array(lo, float), np.array(hi, float)
    good = np.isfinite(lo) & np.isfinite(hi)
    if good.any():
        c, s = np.cos(phi[good]), np.sin(phi[good])
        pl = _pred(cls(lo[good] * c, lo[good] * s), thr[good]); ph = _pred(cls(hi[good] * c, hi[good] * s), thr[good])
        bad = np.zeros(len(lo), bool); bad[np.where(good)[0]] = pl | ~ph
        lo[bad] = np.nan; hi[bad] = np.nan
    return lo, hi


def limb_test(cls, phi, rho_c, d_probe=1e-8, gap_tol=1e-4, d_large=1e-3):
    """per screen angle: is the critical curve limb-bounded, and the crossing counts N_in (ray at rho_c - d_probe)
    and N_out (rho_c + d_probe).
    Criterion (classifier returns 'gapmin', i.e. the spacetime has a `gap` function): the escaping ray just outside
    rho_c comes within gap_tol (relative) of the surface, and the ray just inside is absorbed. On a photon-ring arc
    the escaping ray instead stays near the photon orbit, at a finite gap. Fallback without 'gapmin': N just outside
    rho_c does not grow between offsets d_large and d_probe (fails near the ends of limb arcs, where the photon orbit
    has just sunk below the surface and N saturates only very close to rho_c)."""
    phi = np.asarray(phi, float); c, s = np.cos(phi), np.sin(phi)
    rr = np.concatenate([rho_c - d_probe, rho_c + d_probe, rho_c + d_large])
    o = cls(rr * np.concatenate([c] * 3), rr * np.concatenate([s] * 3)); n = len(phi)
    N = np.asarray(o['ncross']); st = np.asarray(o['status'])
    N_in, N_out, N_far = N[:n], N[n:2 * n], N[2 * n:]
    ends = (st[:n] == ABSORBED) & (st[n:2 * n] == ESCAPED)
    gm = np.asarray(o.get('gapmin', np.full(3 * n, np.nan)), float)[n:2 * n]
    if np.all(np.isfinite(gm) | np.isinf(gm)) and not np.all(np.isnan(gm)):
        limb = ends & (gm < gap_tol)
    else:
        limb = ends & (N_out == N_far)
    return dict(limb=limb, N_in=N_in, N_out=N_out, N_far=N_far, gapmin=gm)


def apply_limb(res, lt):
    """fill limb-bounded inner edges in a find_bands result (in place) from a limb_test result"""
    res['limb'] = lt['limb']; res['N_in'] = lt['N_in']; res['N_out'] = lt['N_out']; res['limb_inner'] = []
    res['gapmin'] = lt.get('gapmin')
    for n in range(len(res['inner'])):
        f = lt['limb'] & (lt['N_in'] < n + 1) & (lt['N_out'] >= n + 1)
        res['inner'][n] = np.where(f, res['rho_c'], res['inner'][n]); res['limb_inner'].append(f)
    return res


def find_bands(cls, phi, rho_max, n_bands=3, ngrid=96, tol=1e-10, delta=1e-8, verbose=True):
    """returns dict: phi, rho_c, inner[n], outer[n] (arrays over phi; nan where an edge does not exist)"""
    phi = np.asarray(phi, float); nphi = len(phi)
    rho = np.linspace(0, rho_max, ngrid)
    A = np.outer(rho, np.cos(phi)).ravel(); B = np.outer(rho, np.sin(phi)).ravel()
    o = cls(A, B)
    esc = (o['status'] == ESCAPED).reshape(ngrid, nphi); N = o['ncross'].reshape(ngrid, nphi)
    if verbose:
        print(f"  coarse scan: {ngrid}x{nphi} rays, undetermined: {np.sum(o['status'] == 0)}", flush=True)
    # critical curve: last non-escaping grid point
    jc = np.array([np.max(np.where(~esc[:, k])[0]) if (~esc[:, k]).any() else -1 for k in range(nphi)])
    if np.any(jc < 0) or np.any(jc >= ngrid - 1):
        raise RuntimeError("critical curve not bracketed by the coarse scan: change rho_max")
    lo_c, hi_c = rho[jc], rho[jc + 1]
    # n = 0 edges from the coarse scan
    I0 = N >= 1
    lo_i = np.full(nphi, np.nan); hi_i = np.full(nphi, np.nan); lo_o = np.full(nphi, np.nan); hi_o = np.full(nphi, np.nan)
    for k in range(nphi):
        below = [j for j in range(jc[k]) if (not I0[j, k]) and I0[j + 1, k]]
        if below: lo_i[k], hi_i[k] = rho[below[-1]], rho[below[-1] + 1]
        above = [j for j in range(jc[k] + 1, ngrid - 1) if I0[j, k] and not I0[j + 1, k]]
        if above: hi_o[k], lo_o[k] = rho[above[0]], rho[above[0] + 1]
    T = lambda v: np.full(nphi, v)
    ph3 = np.concatenate([phi] * 3)
    r = bisect(cls, ph3, np.concatenate([lo_c, lo_i, lo_o]), np.concatenate([hi_c, hi_i, hi_o]),
               np.concatenate([T(-1), T(1), T(1)]), tol)
    rho_c = r[:nphi]; inner = [r[nphi:2 * nphi]]; outer = [r[2 * nphi:]]
    for n in range(1, n_bands):
        lo_i = inner[-1].copy(); hi_i = rho_c - delta
        lo_o = np.where(np.isfinite(outer[-1]), outer[-1], rho_max); hi_o = rho_c + delta
        lo_i, hi_i = check_ends(cls, phi, lo_i, hi_i, T(n + 1))
        lo_o, hi_o = check_ends(cls, phi, lo_o, hi_o, T(n + 1))
        r = bisect(cls, np.concatenate([phi] * 2), np.concatenate([lo_i, lo_o]), np.concatenate([hi_i, hi_o]),
                   np.full(2 * nphi, n + 1), tol)
        inner.append(r[:nphi]); outer.append(r[nphi:])
        if verbose:
            print(f"  band n={n}: {np.sum(np.isfinite(inner[-1]))}/{nphi} inner, "
                  f"{np.sum(np.isfinite(outer[-1]))}/{nphi} outer edges", flush=True)
    res = dict(phi=phi, rho_c=rho_c, inner=inner, outer=outer)
    apply_limb(res, limb_test(cls, phi, rho_c))
    if verbose and res['limb'].any():
        print(f"  limb-bounded critical curve at {res['limb'].sum()}/{nphi} angles", flush=True)
    res['rays'] = cls.nrays
    return res


def resample_periodic(phi, rho, m=4096):
    """trigonometric (FFT zero-padding) interpolation of a smooth closed curve rho(phi) sampled on a uniform
    phi grid (any offset) to m uniform points. Use before `projected`: max/min over a coarse sample set
    underestimates the projected diameter by ~rho*(dphi/2)^2/2 (1e-3 relative at 72 points); after resampling the
    error is <~6e-5 relative (tested on the analytic Kerr critical curve, a = 0.45, 0.9). Needs finite rho."""
    phi = np.asarray(phi, float); rho = np.asarray(rho, float); n = len(rho)
    c = np.fft.rfft(rho); C = np.zeros(m // 2 + 1, complex); C[:len(c)] = c
    if n % 2 == 0:
        C[n // 2] *= 0.5                      # split the Nyquist mode symmetrically
    return phi[0] + np.arange(m) * 2 * np.pi / m, np.fft.irfft(C, m) * m / n


def projected(alpha, beta, nproj=180):
    """projected diameter d(varphi) and centroid offset c(varphi) of a closed screen curve (Gralla-Lupsasca)"""
    vp = np.linspace(0, np.pi, nproj, endpoint=False)
    P = np.outer(np.cos(vp), alpha) + np.outer(np.sin(vp), beta)
    return vp, P.max(1) - P.min(1), 0.5 * (P.max(1) + P.min(1))
