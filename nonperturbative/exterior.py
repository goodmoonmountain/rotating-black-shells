"""Exterior: stationary axisymmetric vacuum in lapse/ZAMO variables on prolate coordinates (sigma = 1),
    ds^2 = -e^{2 nu} dt^2 + rho^2 e^{-2 nu} (dphi - omega dt)^2 + e^{2 mu} (x^2 - y^2)(dx^2/(x^2-1) + dy^2/(1-y^2)),
rho^2 = (x^2-1)(1-y^2). Computational coordinates (s, y): x = X(y)/s (shell at s = 1, infinity at s = 0), with
omega = s^3 psi so that the 1/r^3 fall-off is built in. mut = mu + nu vanishes on the axis."""
import jax.numpy as jnp
from geometry import trK_ext


def radial_map(beta, q, Dt):
    """two-scale radial map s = sinh(beta q)/sinh(beta) on Chebyshev points q in [0,1]; returns s and d/ds"""
    s = jnp.sinh(beta * q) / jnp.sinh(beta); sq = beta * jnp.cosh(beta * q) / jnp.sinh(beta)
    return s, (1 / sq)[:, None] * (2 * Dt)


def field_equations(g, nu, psi, X):
    """Residuals of the nu and (rescaled) twist equations on the (s, y) grid, and the fields on the shell.
    g: grid object with s, Ds, y, Dy. Returns res_nu, res_om, shell values (dict), d nu/ds."""
    s, y, Ds, Dy = g.s[:, None], g.y[None, :], g.Ds, g.Dy
    Xb = X[None, :]; X1b = (Dy @ X)[None, :]
    ss = jnp.where(s > 0, s, 1.0)
    def grads(F):
        Fs = Ds @ F
        return Fs, -(s**2 / Xb) * Fs, F @ Dy.T + (s * X1b / Xb) * Fs          # F_s, F_x, F_y (at fixed x)
    def dx_(G): return -(s**2 / Xb) * (Ds @ G)
    def dy_(G): return G @ Dy.T + (s * X1b / Xb) * (Ds @ G)
    nus, nux, nuy = grads(nu)
    psis = Ds @ psi
    om = s**3 * psi; oms = 3 * s**2 * psi + s**3 * psis
    omx = -(s**2 / Xb) * oms; omy = s**3 * (psi @ Dy.T) + (s * X1b / Xb) * oms
    A = jnp.exp(-4 * nu)
    xm1 = Xb - s**2 / Xb                                  # (x^2-1)/x, finite at s = 0
    # nu equation (flux form):  d_x[(x^2-1) nu_x] + d_y[(1-y^2) nu_y] = (1/2) A rho^2 [(x^2-1) om_x^2 + (1-y^2) om_y^2]
    Fx = -xm1 * nus; Fy = (1 - y**2) * nuy
    x2m1 = (Xb / ss)**2 - 1
    src = 0.5 * A * (1 - y**2) * ((xm1 * oms)**2 + x2m1 * (1 - y**2) * omy**2)
    res_nu = dx_(Fx) + dy_(Fy) - src
    # twist equation (x^2-1) d_x(A om_x) + 4x A om_x + (1-y^2) d_y(A om_y) - 4y A om_y = 0, divided analytically by s^3
    h = 3 * psi + s * psis; H = -A * h / Xb; k = psi @ Dy.T + (X1b / Xb) * h; Ak = A * k
    res_om = -xm1 * (4 * H + s * (Ds @ H)) - 4 * A * h \
        + (1 - y**2) * (Ak @ Dy.T + (X1b / Xb) * (3 * Ak + s * (Ds @ Ak))) - 4 * y * Ak
    res_om = res_om * jnp.exp(4 * nu)                     # row scaling by N^4 (same solutions, no N^-4 round-off)
    shell = dict(nu=nu[0], nux=nux[0], nuy=nuy[0], om=om[0], omx=omx[0], omy=omy[0])
    return res_nu, res_om, shell, nus


def shell_quantities(g, e, X):
    """Exterior side of the junction on x = X(y): regularised induced metric (h_tt, h_tphi/(1-y^2), h_phiphi/(1-y^2), Q,
    and the co-rotating norm), trace K, and the Komar-type flux J of the twist equation."""
    y, Dy, Iy = g.y, g.Dy, g.Iy
    X1 = Dy @ X; X2 = Dy @ X1
    nu, nx, ny, om, wx, wy = e['nu'], e['nux'], e['nuy'], e['om'], e['omx'], e['omy']
    N2 = jnp.exp(2 * nu); ex = jnp.exp(-4 * nu); rho2 = (X**2 - 1) * (1 - y**2); den = 4 * (X**2 - y**2)
    S_ = lambda ax, ay: X * (X**2 - 1) * ax * ax - 2 * y * (X**2 - 1) * ax * ay - X * (1 - y**2) * ay * ay
    T_ = lambda ax, ay: y * (X**2 - 1) * ax * ax + 2 * X * (1 - y**2) * ax * ay - y * (1 - y**2) * ay * ay
    mx = (1 - y**2) / den * (4 * S_(nx, ny) - ex * rho2 * S_(wx, wy))        # gradient of mut = mu + nu
    my = (X**2 - 1) / den * (4 * T_(nx, ny) - ex * rho2 * T_(wx, wy))
    dmu = mx * X1 + my; mut = Iy @ dmu                                        # line integral along the shell, mut = 0 on the axis
    e2m = jnp.exp(2 * mut); muhat = g.hat(e2m - 1, 2 * dmu)
    q = N2 / (e2m * (X**2 - y**2))
    K = trK_ext(X, y, X1, X2, q, 2 * nx - 2 * mx - 2 * X / (X**2 - y**2), 2 * ny - 2 * my + 2 * y / (X**2 - y**2))
    h = dict(tt=-N2 + rho2 * om**2 / N2, tp=-(X**2 - 1) * om / N2, pp=(X**2 - 1) / N2,
             corot=lambda Om_: -N2 + rho2 * (om + Om_)**2 / N2,
             Q=((X**2 - y**2) * muhat + 1 + e2m * (X**2 - y**2) * X1**2 / (X**2 - 1)) / N2)
    A = jnp.exp(-4 * nu)
    P = (X**2 - 1)**2 * (1 - y**2) * A * wx; Qf = (X**2 - 1) * (1 - y**2)**2 * A * wy
    Jflux = -jnp.dot(g.wcc, P - Qf * X1) / 8
    return h, K, dict(N2=N2, mut=mut, J=Jflux)
