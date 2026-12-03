"""Check 1b of the bubble solver: linear_check.py with five amplitudes tau = 1.6e-3 ... 1e-4 and polynomial extrapolation
to tau = 0 of the ratio C^2 numerical / C^2 analytic (linear l = 2 tide of AdS), to separate the O(tau^2) remainder of the
two-point extrapolation from the discretization error.  python3 linear_check_tau.py Nr Nt   (25 Nov 2026)
-> results/linear_check_tau.txt collects the four grids 12x6 .. 24x12."""
import sys, os, numpy as np, jax, jax.numpy as jnp
_H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _H); os.chdir(_H)
jax.config.update('jax_enable_x64', True)
src = open('linear_check.py').read().split('lines = []')[0]   # imports + analytic metric only
exec(src)
Nr, Nt = int(sys.argv[1]), int(sys.argv[2])
b = Bubble(Nr, Nt, cT=[0.0, 0.0], cW=[0.0, 0.0]); X = np.array(b.X); sel = (X[:, 0] > 0.25) & (X[:, 0] < 1.2)
taus = np.array([1.6e-3, 8e-4, 4e-4, 2e-4, 1e-4]); R = []
for tau in taus:
    b.set_boundary([tau / 2, tau], [0.0, 0.0]); U, nF, it = b.newton(jnp.zeros(b.n), verbose=False, tol=2e-12)
    c2a = np.array(jax.vmap(lambda X: c2_rw(X, 0.6 * tau))(b.X)); r = np.array(b.diagnostics(U)['C2'])[sel] / c2a[sel]; R.append(r)
    print(f'{Nr}x{Nt} tau {tau:.1e} |F| {nF:.1e} max|ratio-1| {np.max(np.abs(r-1)):.2e}', flush=True)
R = np.array(R)
def ext(idx, deg):
    t = taus[idx]; A = np.stack([t**k for k in range(deg + 1)], 1)
    return np.linalg.lstsq(A, R[idx], rcond=None)[0][0]
for name, idx, deg in [('linear 2e-4,1e-4', [3, 4], 1), ('linear 8e-4,4e-4', [1, 2], 1),
                       ('quadratic 4,2,1e-4', [2, 3, 4], 2), ('quadratic 16,8,4e-4', [0, 1, 2], 2),
                       ('cubic 8,4,2,1e-4', [1, 2, 3, 4], 3), ('quartic all five', [0, 1, 2, 3, 4], 4)]:
    print(f'{Nr}x{Nt} {name:22s} max|r0-1| {np.max(np.abs(ext(idx, deg) - 1)):.2e}', flush=True)
