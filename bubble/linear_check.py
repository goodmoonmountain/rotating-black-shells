"""Check 1 of the bubble solver: the static l = 2 tide at small amplitude against the analytic linear interior
(stress/analytic/ads_tide_metric.py, Regge-Wheeler gauge, k = 1, x = r = tan rho):
    ds^2 = -F (1 + 2 eps H P2) dt^2 + (1 - 2 eps H P2) dr^2/F + r^2 (1 + 2 eps K P2) dOmega^2,  tau = 5 eps/3,
    H = (5/4) [(1+x^2) atan(x)/x^3 - (3+5x^2)/(3x^2(1+x^2))],  K = (5/12) [3(x^2-1) atan(x)/x^3 + 3/x^2 - 4].
Boundary data for the solver: T = tau (P2(cos theta) - P2(0)) (equator gauge; the constant is a rescaling of t).
Compared: the Weyl invariant C_abcd C^abcd, which is O(eps^2) and gauge invariant at that order (a coordinate change of
O(eps) moves the point, which changes C^2 only at O(eps^3)). Also: |xi|^2 (DeTurck vector) and convergence in the grid.
    python3 linear_check.py  -> results/linear_check.txt
"""
import os, numpy as np, jax, jax.numpy as jnp
from bubble import Bubble, jets, weyl_sq
HERE = os.path.dirname(os.path.abspath(__file__))


def rw_metric(X, q, eps):
    rho, th = X[0], X[1]; x = jnp.tan(rho); P2 = (3 * jnp.cos(th)**2 - 1) / 2
    H = 1.25 * ((1 + x**2) * jnp.arctan(x) / x**3 - (3 + 5 * x**2) / (3 * x**2 * (1 + x**2)))
    K = 5 / 12 * (3 * (x**2 - 1) * jnp.arctan(x) / x**3 + 3 / x**2 - 4)
    F = 1 + x**2; sec2 = 1 / jnp.cos(rho)**2; z = 0 * rho
    gtt = -F * (1 + 2 * eps * H * P2); grr = (1 - 2 * eps * H * P2) * sec2      # dr^2/F = sec^2 rho drho^2
    gthth = x**2 * (1 + 2 * eps * K * P2)
    return jnp.array([[gtt, z, z, z], [z, grr, z, z], [z, z, gthth, z], [z, z, z, gthth * jnp.sin(th)**2]])


def c2_rw(X, eps):
    z = jnp.zeros(1)
    g, dg, ddg = jets(lambda X, q: rw_metric(X, q, eps), X, z, z, z, z, z, z)
    return weyl_sq(g, dg, ddg)


lines = []
def out(s): print(s, flush=True); lines.append(s)

out('C^2 numerical / C^2 analytic (linear) at nodes with 0.25 < rho < 1.2 (near the boundary C^2 ~ cos^6 rho and an O(eps)')
out('shift of the point changes C^2 at relative order eps/cos rho); DeTurck |xi|^2. "lin": Richardson in tau (the ratio is')
out('1 + a tau + O(tau^2) + discretisation), i.e. the pure linear-order comparison; it must -> 1 as N -> oo.')
out(f"{'Nr':>3} {'Nt':>3} {'tau':>8} {'newton':>6} {'|F|':>9} {'max|xi^2|':>10} {'ratio min':>12} {'ratio max':>12} {'C2 max':>10}")
for Nr, Nt in ((12, 6), (16, 8), (20, 10), (24, 12)):
    b = Bubble(Nr, Nt, cT=[0.0, 0.0], cW=[0.0, 0.0]); rr = {}
    for tau in (1e-3, 1e-4):
        b.set_boundary([tau / 2, tau], [0.0, 0.0])
        U, nF, it = b.newton(jnp.zeros(b.n), verbose=False, tol=2e-11)
        d = b.diagnostics(U)
        X = np.array(b.X); sel = (X[:, 0] > 0.25) & (X[:, 0] < 1.2)
        c2a = np.array(jax.vmap(lambda X: c2_rw(X, 0.6 * tau))(b.X))
        ratio = np.array(d['C2'])[sel] / c2a[sel]; rr[tau] = ratio
        out(f"{Nr:3d} {Nt:3d} {tau:8.0e} {it:6d} {nF:9.1e} {float(jnp.max(jnp.abs(d['xi2']))):10.2e} "
            f"{ratio.min():12.8f} {ratio.max():12.8f} {np.max(np.array(d['C2'])):10.3e}")
    lin = (10 * rr[1e-4] - rr[1e-3]) / 9
    out(f"{Nr:3d} {Nt:3d} {'lin':>8} {'':6} {'':9} {'':10} {lin.min():12.8f} {lin.max():12.8f}   max|lin-1| {np.max(np.abs(lin - 1)):.1e}")
open(os.path.join(HERE, 'results', 'linear_check.txt'), 'w').write('\n'.join(lines) + '\n')

# three-tau extrapolation (removes the O(tau^2) remainder that limits the two-point Richardson above to ~3e-6)
b = Bubble(20, 10, cT=[0.0, 0.0], cW=[0.0, 0.0]); X = np.array(b.X); sel = (X[:, 0] > 0.25) & (X[:, 0] < 1.2)
taus = np.array([4e-4, 2e-4, 1e-4]); R = []
for tau in taus:
    b.set_boundary([tau / 2, tau], [0.0, 0.0]); U, nF, it = b.newton(jnp.zeros(b.n), verbose=False, tol=2e-11)
    c2a = np.array(jax.vmap(lambda X: c2_rw(X, 0.6 * tau))(b.X)); R.append(np.array(b.diagnostics(U)['C2'])[sel] / c2a[sel])
r0 = np.linalg.solve(np.stack([np.ones(3), taus, taus**2], 1), np.array(R))[0]
out(f'20x10, tau = 4e-4, 2e-4, 1e-4, quadratic extrapolation to tau = 0: max|ratio - 1| = {np.max(np.abs(r0 - 1)):.1e}')
open(os.path.join(HERE, 'results', 'linear_check.txt'), 'w').write('\n'.join(lines) + '\n')
