"""The non-perturbative black-shell exterior (../nonperturbative) as a Spacetime for the tracer.

The solver stores, on its (s, y) Chebyshev grid (x = X(y)/s, s = 1 shell, s = 0 infinity, sigma = 1),
    ds^2 = -e^{2 nu} dt^2 + rho^2 e^{-2 nu} (dphi - omega dt)^2 + e^{2 mu} (x^2 - y^2)(dx^2/(x^2-1) + dy^2/(1-y^2)),
with nu, psi = omega/s^3 and the shell X(y); the conformal factor mut = mu + nu was only evaluated on the shell.
Here mut is computed on the whole grid from its gradient (the formulas of exterior.shell_quantities, eqs. (6)-(7)
of the methods document), by two independent paths:
    A: along y at fixed s from the north pole (mut = 0 on the axis),
    B: along s at fixed y from infinity (mut = 0 at s = 0).
They agree only if the vacuum equations hold (integrability), so |A - B| measures the solution's accuracy; the
tracer uses A. (A vanishing on the south pole axis as well is automatic from equatorial symmetry.)

The metric is then evaluated anywhere outside the shell from the Chebyshev coefficients of nu, psi, mut (in the
radial Chebyshev variable and y) and of X(y) — polynomials, so JAX differentiates them exactly.
Orientation: positive J has omega < 0 in the solver's variables; here phi -> -phi so that the spin points along
+phi as in Boyer-Lindquist Kerr (same screens). Units: the chart is the solver's (sigma = 1); radius(), the
camera radius and the screen are in units of the mass M (r = x + M is the Kerr-like radius, x = m (r/M - 1)).
"""
import os, sys, pickle
import numpy as np
import jax
import jax.numpy as jnp
from spacetime import Spacetime

NPDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'nonperturbative')


def _cheb_matrix(N):
    """T[j, k] = T_k(t_j) on the Chebyshev-Lobatto points t_j = cos(pi j / N)"""
    j = np.arange(N + 1)
    return np.cos(np.pi * np.outer(j, j) / N)


def cheb_T(t, N):
    """T_0..T_N at t by the three-term recurrence (polynomial: differentiable everywhere, including |t| = 1)"""
    T = [jnp.ones_like(t), t]
    for _ in range(N - 1):
        T.append(2 * t * T[-1] - T[-2])
    return jnp.stack(T[:N + 1])


def mut_gradient(x, y, nux, nuy, omx, omy, nu):
    """(d mut/dx, d mut/dy) from the gradients of nu and omega (exterior.shell_quantities, pointwise)"""
    ex = np.exp(-4 * nu); rho2 = (x**2 - 1) * (1 - y**2); den = 4 * (x**2 - y**2)
    S_ = lambda ax, ay: x * (x**2 - 1) * ax * ax - 2 * y * (x**2 - 1) * ax * ay - x * (1 - y**2) * ay * ay
    T_ = lambda ax, ay: y * (x**2 - 1) * ax * ax + 2 * x * (1 - y**2) * ax * ay - y * (1 - y**2) * ay * ay
    mx = (1 - y**2) / den * (4 * S_(nux, nuy) - ex * rho2 * S_(omx, omy))
    my = (x**2 - 1) / den * (4 * T_(nux, nuy) - ex * rho2 * T_(omx, omy))
    return mx, my


class GridExterior:
    """exterior data (nu, psi on the (s, y) grid, X(y), radial map beta) -> mut, Chebyshev coefficients, Spacetime"""

    def __init__(self, nu, psi, X, beta, M, chi=None, mut_exact=None):
        sys.path.insert(0, NPDIR)
        from spectral import cheb, integ_from_first
        from exterior import radial_map
        nu, psi, X = (np.asarray(v, float) for v in (nu, psi, X))
        Ns, Ny = nu.shape[0] - 1, nu.shape[1] - 1
        self.Ns, self.Ny, self.beta, self.M, self.chi = Ns, Ny, float(beta), float(M), chi
        t, Dt = cheb(Ns); q = (1 + t) / 2
        s, Ds = (np.array(v) for v in radial_map(self.beta, jnp.array(q), jnp.array(Dt)))
        yv, Dy = cheb(Ny); Iy = integ_from_first(Dy)
        S = s[:, None]; Y = yv[None, :]; Xb = X[None, :]; X1 = (Dy @ X)[None, :]
        nus = Ds @ nu; nux = -(S**2 / Xb) * nus; nuy = nu @ Dy.T + (S * X1 / Xb) * nus
        oms = 3 * S**2 * psi + S**3 * (Ds @ psi)
        omx = -(S**2 / Xb) * oms; omy = S**3 * (psi @ Dy.T) + (S * X1 / Xb) * oms
        pos = s > 0
        with np.errstate(divide='ignore', invalid='ignore'):
            x = np.where(S > 0, Xb / np.where(S > 0, S, 1), np.inf)
            mx, my = mut_gradient(x[pos], Y, nux[pos], nuy[pos], omx[pos], omy[pos], nu[pos])
        # path A: d mut/dy at fixed s = mx dx/dy|_s + my, from the north pole (j = 0)
        dA = mx * X1 / S[pos] + my
        mutA = np.zeros_like(nu); mutA[pos] = dA @ Iy.T
        # path B: d mut/dq at fixed y = s'(q) * mx * dx/ds, from infinity (q = 0, last point)
        sq = self.beta * np.cosh(self.beta * q) / np.sinh(self.beta)
        dB = np.zeros_like(nu); dB[pos] = sq[pos, None] * (-mx * Xb / S[pos]**2)
        P = np.eye(Ns + 1)[::-1]; Iq_last = P @ integ_from_first(P @ (2 * Dt) @ P) @ P
        mutB = Iq_last @ dB
        scale = max(np.max(np.abs(mutA)), 1e-300)
        self.check = dict(mut_max=float(scale), path_AB=float(np.max(np.abs(mutA - mutB))),
                          south_axis=float(np.max(np.abs(mutA[:, -1]))))
        if mut_exact is not None:
            self.check['vs_exact'] = float(np.max(np.abs(mutA - mut_exact)))
        self.mut = mutA; self.nu = nu; self.psi = psi; self.X = X
        Ts, Ty = _cheb_matrix(Ns), _cheb_matrix(Ny)
        co = lambda F: np.linalg.solve(Ts, np.linalg.solve(Ty, F.T).T)
        self.C = {k: jnp.array(co(F)) for k, F in (('nu', nu), ('psi', psi), ('mut', mutA))}
        self.CX = jnp.array(np.linalg.solve(Ty, X))

    @classmethod
    def from_row(cls, row, Ns, Ny):
        sys.path.insert(0, NPDIR)
        from system import BlackShell
        sh = BlackShell(Ns=Ns, Ny=Ny); sh.set_beta(row['beta'])
        d = sh.unpack(jnp.array(row['U']))
        return cls(d['nu'], d['om'], d['X'], row['beta'], row['M'], chi=row['chi'])

    # ---------------------------------------------------------------- pointwise evaluation (JAX)
    def fields(self, x, y):
        Ty = cheb_T(y, self.Ny); Xy = Ty @ self.CX; s = Xy / x
        tq = 2 * jnp.arcsinh(s * jnp.sinh(self.beta)) / self.beta - 1
        Ts = cheb_T(tq, self.Ns)
        ev = lambda C: Ts @ C @ Ty
        return ev(self.C['nu']), -s**3 * ev(self.C['psi']), ev(self.C['mut']), Xy

    def metric(self, xc):
        x, y = xc[1], xc[2]
        nu, om, mut, _ = self.fields(x, y)
        N2 = jnp.exp(2 * nu); rho2 = (x * x - 1) * (1 - y * y); G = jnp.exp(2 * (mut - nu)) * (x * x - y * y)
        z = jnp.zeros(())
        return jnp.array([[-N2 + rho2 * om * om / N2, z, z, -rho2 * om / N2], [z, G / (x * x - 1), z, z],
                          [z, z, G / (1 - y * y), z], [-rho2 * om / N2, z, z, rho2 / N2]])

    def inverse(self, xc):
        x, y = xc[1], xc[2]
        nu, om, mut, _ = self.fields(x, y)
        N2 = jnp.exp(2 * nu); rho2 = (x * x - 1) * (1 - y * y); G = jnp.exp(2 * (mut - nu)) * (x * x - y * y)
        z = jnp.zeros(())
        return jnp.array([[-1 / N2, z, z, -om / N2], [z, (x * x - 1) / G, z, z], [z, z, (1 - y * y) / G, z],
                          [-om / N2, z, z, N2 / rho2 - om * om / N2]])

    def shell_x(self, y):
        return cheb_T(y, self.Ny) @ self.CX

    def spacetime(self, surface_eps=1e-9):
        m = self.M
        return Spacetime(metric=self.metric, inverse=self.inverse,
                         radius=lambda X: X[1] / m + 1, equator=lambda X: X[2], height=lambda X: (X[1] / m + 1) * X[2],
                         inside=lambda X: X[1] < self.shell_x(X[2]) * (1 + surface_eps),
                         gap=lambda X: X[1] / (self.shell_x(X[2]) * (1 + surface_eps)) - 1,
                         camera_point=lambda r, inc: jnp.array([0.0, m * (r - 1), jnp.cos(inc), 0.0]),
                         north_sign=+1.0, name=f"blackshell_chi{self.chi}")


def load_rows(kind='family', Ns=56, Ny=32):
    return pickle.load(open(os.path.join(NPDIR, 'results', f'{kind}_{Ns}_{Ny}.pkl'), 'rb'))
