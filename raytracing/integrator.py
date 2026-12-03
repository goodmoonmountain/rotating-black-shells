"""Adaptive DOP853 (Dormand-Prince 8(5,3), the scheme and error estimate of scipy's DOP853) for Hamilton's
equations of null geodesics, written in JAX and vmapped over rays.

Events, checked on every accepted step with the quintic Hermite interpolant of the step (O(h^6) accurate; it uses
y'' = (df/dy) f at both ends, one Jacobian-vector product per step):
  * equatorial crossings: sign changes of st.equator(x); located by bisection on the interpolant; the full
    state (x, p) at the first `nbuf` crossings is stored (for emission models);
  * absorption: if st.gap (signed distance-like function, < 0 inside) is given, it is sampled at `nsub` points of
    the step and its minimum is refined by golden-section search around the smallest sample, so a ray that grazes
    the surface between samples is caught down to the interpolant accuracy; the entry point is bisected. Without
    st.gap, st.inside(x) is sampled at the `nsub` points (shallow grazes between samples can be missed);
    a crossing after the absorption point is not counted;
  * escape: st.radius(x) > r_esc while increasing; if st.height is given, the ray is continued as a straight
    line and one more crossing is counted when its height and vertical velocity have opposite signs;
  * orbiting: more than `nstop` crossings (the ray is on the photon shell for practical purposes).
Output 'gapmin': the minimum of st.gap along the ray (nan without st.gap); for an escaping ray it measures how
close it came to the surface (used to recognise limb-bounded critical curves, bands.limb_test).
Status codes: 0 undetermined (max steps), 1 absorbed, 2 escaped, 3 stopped by the crossing limit.
"""
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
from scipy.integrate._ivp import dop853_coefficients as _c

NS = _c.N_STAGES
A = jnp.array(_c.A[:NS, :NS]); B = jnp.array(_c.B); E3 = jnp.array(_c.E3); E5 = jnp.array(_c.E5)

UNDETERMINED, ABSORBED, ESCAPED, ORBITING = 0, 1, 2, 3


def _hermite(y0, f0, y1, f1, h, s):
    s2, s3 = s * s, s * s * s
    return (2 * s3 - 3 * s2 + 1) * y0 + (s3 - 2 * s2 + s) * h * f0 + (-2 * s3 + 3 * s2) * y1 + (s3 - s2) * h * f1


def _hermite5(y0, f0, d0, y1, f1, d1, h, s):
    """quintic Hermite interpolant on [0, 1] from values, first and second derivatives (d/dlambda) at both ends"""
    s2 = s * s; s3 = s2 * s; s4 = s3 * s; s5 = s4 * s
    H0 = 1 - 10 * s3 + 15 * s4 - 6 * s5; H1 = s - 6 * s3 + 8 * s4 - 3 * s5; H2 = 0.5 * (s2 - 3 * s3 + 3 * s4 - s5)
    G0 = 10 * s3 - 15 * s4 + 6 * s5; G1 = -4 * s3 + 7 * s4 - 3 * s5; G2 = 0.5 * (s3 - 2 * s4 + s5)
    return H0 * y0 + H1 * h * f0 + H2 * h * h * d0 + G0 * y1 + G1 * h * f1 + G2 * h * h * d1


_GR = 0.5 * (3 - 5 ** 0.5)          # golden-section ratio


def make_tracer(st, r_esc, rtol=1e-10, atol=1e-12, max_steps=40000, hmax_frac=0.1, nstop=12, nbuf=4,
                nsub=8, nbis=40):
    """returns trace(y0) for a batch y0 of shape (n, 8); jitted"""
    f = st.rhs
    rad = st.radius
    acc = lambda y, fy: jax.jvp(f, (y,), (fy,))[1]            # y'' = (df/dy) f
    gap = st.gap

    def step(y, fy, h):
        K = [fy]
        for s in range(1, NS):
            dy = sum(A[s, j] * K[j] for j in range(s)) * h
            K.append(f(y + dy))
        y_new = y + h * sum(B[j] * K[j] for j in range(NS))
        f_new = f(y_new)
        K.append(f_new)
        Kst = jnp.stack(K)
        scale = atol + rtol * jnp.maximum(jnp.abs(y), jnp.abs(y_new))
        e5 = (Kst.T @ E5) / scale; e3 = (Kst.T @ E3) / scale
        n5, n3 = jnp.sum(e5**2), jnp.sum(e3**2)
        err = jnp.abs(h) * n5 / jnp.sqrt((n5 + 0.01 * n3) * y.size + 1e-300)
        return y_new, f_new, err

    def one(y0):
        def cond(c):
            return (c['status'] == UNDETERMINED) & (c['n'] < max_steps)

        def body(c):
            y, fy = c['y'], c['f']
            h = jnp.minimum(c['h'], hmax_frac * jnp.maximum(rad(y[:4]), 1.0))
            y1, f1, err = step(y, fy, h)
            ok = (err <= 1.0) & jnp.all(jnp.isfinite(y1))
            fac = jnp.where(err == 0, 10.0, jnp.clip(0.9 * err**(-1 / 8), 0.2, 10.0))
            fac = jnp.where(jnp.isfinite(fac), fac, 0.2)
            h_next = h * jnp.where(ok, fac, jnp.minimum(fac, 1.0))
            d0 = c['d']; d1 = acc(y1, f1)
            H = lambda s: _hermite5(y, fy, d0, y1, f1, d1, h, s)
            ss = jnp.arange(1, nsub + 1) / nsub
            if gap is None:
                # absorption: first sub-sample inside
                ins = jax.vmap(lambda s: st.inside(H(s)[:4]))(ss)
                absorbed = jnp.any(ins)
                s_lo, s_hi = ss[jnp.argmax(ins)] - 1.0 / nsub, ss[jnp.argmax(ins)]
                inside_at = lambda m: st.inside(H(m)[:4])
                g_step = jnp.nan
            else:
                G = lambda s: gap(H(s)[:4])
                gs = jax.vmap(G)(ss); neg = gs < 0
                # minimum of the gap between samples (golden section around the smallest sample)
                k = jnp.argmin(gs); lo0 = jnp.maximum(ss[k] - 1.0 / nsub, 0.0); hi0 = jnp.minimum(ss[k] + 1.0 / nsub, 1.0)

                def gold(_, ab):
                    a, b = ab; u = a + _GR * (b - a); v = b - _GR * (b - a); left = G(u) < G(v)
                    return jnp.where(left, a, u), jnp.where(left, v, b)
                ga, gb = jax.lax.fori_loop(0, 40, gold, (lo0, hi0)); s_min = 0.5 * (ga + gb)
                g_step = jnp.minimum(jnp.min(gs), G(s_min))
                graze = (~jnp.any(neg)) & (G(s_min) < 0)
                absorbed = jnp.any(neg) | graze
                j = jnp.argmax(neg)
                s_lo = jnp.where(graze, lo0, ss[j] - 1.0 / nsub); s_hi = jnp.where(graze, s_min, ss[j])
                inside_at = lambda m: G(m) < 0

            def bis_in(_, ab):
                a, b = ab; m = 0.5 * (a + b); i = inside_at(m)
                return jnp.where(i, a, m), jnp.where(i, m, b)
            sa, sb = jax.lax.fori_loop(0, nbis, bis_in, (s_lo, s_hi))
            s_in = jnp.where(absorbed, sb, 2.0)
            # equatorial crossing (at most one per step; steps are short compared to half-orbits)
            e0, e1 = st.equator(y[:4]), st.equator(y1[:4])
            crossed = (e0 > 0) != (e1 > 0)

            def bis(_, ab):
                a, b = ab; m = 0.5 * (a + b)
                same = (st.equator(H(m)[:4]) > 0) == (e0 > 0)
                return jnp.where(same, m, a), jnp.where(same, b, m)
            a, b = jax.lax.fori_loop(0, nbis, bis, (0.0, 1.0))
            s_x = 0.5 * (a + b)
            crossed = crossed & (s_x < s_in)
            nc = c['nc']; idx = jnp.minimum(nc, nbuf - 1)
            buf = c['buf'].at[idx].set(jnp.where(crossed & (nc < nbuf), H(s_x), c['buf'][idx]))
            nc = nc + crossed.astype(jnp.int32)
            escaped = (rad(y1[:4]) > r_esc) & (rad(y1[:4]) > rad(y[:4])) & ~absorbed
            if st.height is not None:
                z, zd = jax.jvp(st.height, (y1[:4],), (f1[:4],))
                tail = escaped & (z * zd < 0)
                nc = nc + tail.astype(jnp.int32)
            status = jnp.where(absorbed, ABSORBED, jnp.where(escaped, ESCAPED,
                                                             jnp.where(nc > nstop, ORBITING, UNDETERMINED)))
            yend = jnp.where(absorbed, H(jnp.minimum(s_in, 1.0)), y1)
            Hc = jnp.abs(st.hamiltonian(y1[:4], y1[4:]))
            new = dict(y=yend, f=f1, d=d1, h=h_next, n=c['n'] + 1, status=status, nc=nc, buf=buf,
                       gmin=jnp.minimum(c['gmin'], g_step),
                       lam=c['lam'] + h, Hmax=jnp.maximum(c['Hmax'], Hc))
            return jax.tree_util.tree_map(lambda u, v: jnp.where(ok, u, v), new,
                                          dict(c, h=h_next, n=c['n'] + 1))

        f0 = f(y0)
        c0 = dict(y=y0, f=f0, d=acc(y0, f0), h=jnp.asarray(1e-2 * rad(y0[:4]), float), n=jnp.int32(0),
                  gmin=jnp.asarray(jnp.inf if gap is not None else jnp.nan),
                  status=jnp.int32(UNDETERMINED), nc=jnp.int32(0), buf=jnp.full((nbuf, 8), jnp.nan),
                  lam=jnp.asarray(0.0), Hmax=jnp.asarray(0.0))
        c = jax.lax.while_loop(cond, body, c0)
        return dict(status=c['status'], ncross=c['nc'], gapmin=c['gmin'], crossings=c['buf'], y_end=c['y'], steps=c['n'],
                    lam=c['lam'], Hmax=c['Hmax'])

    return jax.jit(jax.vmap(one))
