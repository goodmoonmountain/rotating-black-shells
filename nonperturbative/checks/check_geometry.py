"""Extrinsic-curvature formulas (trK_ext, trK_int) against a direct Christoffel computation, with arbitrary
(non-solution) metric functions, and spheres in flat space. Run from the nonperturbative/ folder:
    python3 checks/check_geometry.py"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from geometry import trK_ext, trK_int
from spectral import cheb


def trK_direct(metric, curve, yv):
    """K = h^{ab} K_ab, K_ab = -n_mu (d_a e^mu_b + Gamma^mu_{nu rho} e^nu_a e^rho_b); coords (t, u1, u2, phi), outward = +u1"""
    emb = lambda yy: jnp.array([0., *curve(yy), 0.])
    q = emb(yv); g = metric(q); dg = jax.jacfwd(metric)(q); gi = jnp.linalg.inv(g)
    Gam = 0.5 * jnp.einsum('ml,lkn->mnk', gi, dg) + 0.5 * jnp.einsum('ml,lnk->mnk', gi, dg) - 0.5 * jnp.einsum('ml,nkl->mnk', gi, dg)
    ey = jax.jacfwd(emb)(yv); eyy = jax.jacfwd(jax.jacfwd(emb))(yv)
    E = [jnp.array([1., 0, 0, 0]), ey, jnp.array([0., 0, 0, 1.])]; dE = [[jnp.zeros(4)] * 3 for _ in range(3)]; dE[1][1] = eyy
    nl = jnp.array([0., ey[2], -ey[1], 0.]); nl = nl / jnp.sqrt(nl @ gi @ nl); nl = nl * jnp.sign((gi @ nl)[1])
    h = jnp.array([[E[a] @ g @ E[b] for b in range(3)] for a in range(3)])
    K = jnp.array([[-(nl @ (dE[a][b] + jnp.einsum('mnk,n,k->m', Gam, E[a], E[b]))) for b in range(3)] for a in range(3)])
    return float(jnp.trace(jnp.linalg.solve(h, K)))


def main():
    worst = 0.0
    nu = lambda x, y: -0.4 / x + 0.05 * y * y / x; om = lambda x, y: 0.3 / x**3; mt = lambda x, y: 0.1 * (1 - y * y) / x
    def gext(q):
        _, x, y, _ = q; N2 = jnp.exp(2 * nu(x, y)); rho2 = (x * x - 1) * (1 - y * y); w = om(x, y)
        e2m = jnp.exp(2 * mt(x, y)) / N2; G = e2m * (x * x - y * y)
        g = jnp.zeros((4, 4)).at[0, 0].set(-N2 + rho2 * w * w / N2).at[0, 3].set(-rho2 * w / N2).at[3, 0].set(-rho2 * w / N2)
        return g.at[3, 3].set(rho2 / N2).at[1, 1].set(G / (x * x - 1)).at[2, 2].set(G / (1 - y * y))
    Xf = lambda y: 1.6 + 0.3 * y * y - 0.1 * y**4
    for yv in (0.0, 0.37, -0.8):
        x = Xf(yv); X1 = jax.grad(Xf)(yv); X2 = jax.grad(jax.grad(Xf))(yv)
        qf = lambda x, y: jnp.exp(2 * nu(x, y)) / (jnp.exp(2 * mt(x, y)) * (x * x - y * y))
        K = float(trK_ext(x, yv, X1, X2, qf(x, yv), jax.grad(qf, 0)(x, yv) / qf(x, yv), jax.grad(qf, 1)(x, yv) / qf(x, yv)))
        worst = max(worst, abs(K - trK_direct(gext, lambda t: (Xf(t), t), yv)))
    Uf = lambda r, t: 0.1 * r * r * t * t - 0.05 * r * r; Gf = lambda r, t: 0.15 * r * r * (1 - t * t)
    def gint(q):
        _, r, t, _ = q; f = jnp.exp(2 * Uf(r, t)); R2 = r * r * (1 - t * t); e = jnp.exp(2 * Gf(r, t)) / f
        return jnp.zeros((4, 4)).at[0, 0].set(-f).at[3, 3].set(R2 / f).at[1, 1].set(e).at[2, 2].set(e * r * r / (1 - t * t))
    Sc = lambda t: 1.4 + 0.2 * t * t + 0.05 * t**4
    for tv in (0.0, 0.5, -0.9):
        r = Sc(tv); S1 = jax.grad(Sc)(tv); S2 = jax.grad(jax.grad(Sc))(tv)
        qf = lambda r, t: jnp.exp(2 * Uf(r, t) - 2 * Gf(r, t))
        K = float(trK_int(r, tv, S1, S2, qf(r, tv), jax.grad(qf, 0)(r, tv) / qf(r, tv), jax.grad(qf, 1)(r, tv) / qf(r, tv)))
        worst = max(worst, abs(K - trK_direct(gint, lambda t: (Sc(t), t), tv)))
    y, Dy = cheb(40); y, Dy = jnp.array(y), jnp.array(Dy)
    r0 = 1.7; X = jnp.sqrt(r0**2 + 1 - y**2); X1 = Dy @ X; X2 = Dy @ X1; q = 1 / (X**2 - y**2)
    e1 = float(jnp.max(jnp.abs(trK_ext(X, y, X1, X2, q, -2 * X / (X**2 - y**2), 2 * y / (X**2 - y**2)) * r0 / 2 - 1)))
    b, c = 1.3, 0.4; S = c * y + jnp.sqrt(b * b - c * c * (1 - y**2)); S1 = Dy @ S; S2 = Dy @ S1
    e2 = float(jnp.max(jnp.abs(trK_int(S, y, S1, S2, 1.0, 0 * S, 0 * S) * b / 2 - 1)))
    print(f"trace K vs Christoffel (arbitrary metrics): max error {worst:.1e}")
    print(f"spheres in flat space: relative error {max(e1, e2):.1e}")
    ok = worst < 1e-10 and max(e1, e2) < 1e-10; print("PASS" if ok else "FAIL"); return ok


if __name__ == "__main__": sys.exit(0 if main() else 1)
