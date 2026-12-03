"""Direct test of the circular-orbit structure (isco.py) by integrating timelike geodesics in the full shell metric.

For a stored solution and a list of equatorial Boyer-Lindquist radii:
  1. circular orbit at x0: E, L, Omega from the equatorial formulas of isco.py;
  2. control: unperturbed, integrated with Hamilton's equations H = 1/2 g^{mu nu} p_mu p_nu = -1/2 in the full 4D metric
     (spacetime.rhs, mu-tilde included); it must stay circular;
  3. perturbed: a small radial kick (proper radial velocity EPS), E re-solved from H = -1/2 at fixed L;
  4. prediction: radial epicyclic frequency from the effective potential V(x) = g^tt E^2 - 2 g^tphi E L + g^phiphi L^2
     (fixed E, L): kappa_tau^2 = (1/2) g^xx V''(x0) per proper time, kappa_t = kappa_tau / u^t per coordinate time;
     kappa^2 > 0: stable (oscillation at kappa_t), kappa^2 < 0: unstable (growth rate sqrt(-kappa^2));
  5. measured: from the perturbed orbit, the oscillation frequency (zero crossings of x - x0 in coordinate time) or the
     e-folding rate of |x - x0| (fit in t), compared with the prediction.
Units: M = 1 (times and frequencies converted from the solver's sigma = 1 units).

    python3 checks/check_orbits.py [kind Ns Ny chi r,r,..]   default: family 56 32 0.85 1.64,1.95,2.6
"""
import os, sys, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
import jax, jax.numpy as jnp
from scipy.integrate import solve_ivp
from shell_metric import GridExterior, load_rows

a = sys.argv[1:]
kind, Ns, Ny, chi = (a[0], int(a[1]), int(a[2]), float(a[3])) if len(a) >= 4 else ('family', 56, 32, 0.85)
radii = [float(v) for v in a[4].split(',')] if len(a) >= 5 else [1.64, 1.95, 2.6]
EPS = 1e-5
row = min(load_rows(kind, Ns, Ny), key=lambda q: abs(q['chi'] - chi)); ge = GridExterior.from_row(row, Ns, Ny)
st = ge.spacetime(); m = ge.M; chi = ge.chi; X0s = float(ge.shell_x(jnp.array(0.0)))
rhs = jax.jit(st.rhs); g = jax.jit(st.metric); gi = jax.jit(st.ginv)
x_of_r = lambda r: np.sqrt(1 + m**2 * ((r - 1)**2 - (1 - chi**2)))
r_of_x = lambda x: 1 + np.sqrt(1 - chi**2 + (x * x - 1) / m**2)
print(f"{kind} {Ns}x{Ny} chi = {chi:.4f}: surface at r_BL = {r_of_x(X0s):.4f} M (M = {m:.4f} in solver units)")


def circular(x0, sg=1.0):
    X = jnp.array([0.0, x0, 0.0, 0.0])
    G = np.asarray(g(X)); dG = np.asarray(jax.jacfwd(lambda xx: g(jnp.array([0.0, xx, 0.0, 0.0])))(x0))
    gtt, gtp, gpp = G[0, 0], G[0, 3], G[3, 3]; dtt, dtp, dpp = dG[0, 0], dG[0, 3], dG[3, 3]
    Om = (-dtp + sg * np.sqrt(dtp**2 - dtt * dpp)) / dpp; D = -(gtt + 2 * gtp * Om + gpp * Om**2)
    return -(gtt + gtp * Om) / np.sqrt(D), (gtp + gpp * Om) / np.sqrt(D), Om


def V(x, E, L):
    I = gi(jnp.array([0.0, x, 0.0, 0.0]))
    return I[0, 0] * E**2 - 2 * I[0, 3] * E * L + I[3, 3] * L**2


for r0 in radii:
    x0 = x_of_r(r0); E, L, Om = circular(x0)
    I0 = np.asarray(gi(jnp.array([0.0, x0, 0.0, 0.0]))); ut = -I0[0, 0] * E + I0[0, 3] * L
    Vp = float(jax.grad(V)(x0, E, L)); Vpp = float(jax.grad(jax.grad(V))(x0, E, L))
    k2_tau = 0.5 * I0[1, 1] * Vpp; k2_t = k2_tau / ut**2                     # per (solver time)^2
    pred = np.sqrt(abs(k2_t)) * m                                             # per M
    kind_pred = 'stable' if k2_t > 0 else 'unstable'
    print(f"\nr = {r0} M (x = {x0:.6f}): E = {E:.6f}, L = {L/m:.6f} M, M Omega = {Om*m:.6f}; V(x0) = {float(V(x0, E, L)):.12f} "
          f"(-1 expected), V'(x0) = {Vp:.1e}; predicted {kind_pred}, |kappa_t| M = {pred:.6f}")
    for kick in (0.0, EPS if kind_pred == 'stable' else 1e-10):        # tiny kick when unstable: long exponential window
        px = kick * np.sqrt(np.asarray(g(jnp.array([0.0, x0, 0.0, 0.0])))[1, 1])
        # re-solve E from H = -1/2 at fixed L:  I_tt E^2 - 2 I_tp E L + I_pp L^2 + I_xx px^2 = -1
        A_, B_, C_ = I0[0, 0], -2 * I0[0, 3] * L, I0[3, 3] * L**2 + I0[1, 1] * px**2 + 1
        Es = np.roots([A_, B_, C_]); Ek = Es[np.argmin(abs(Es - E))].real
        y0 = np.array([0.0, x0, 0.0, 0.0, -Ek, px, 0.0, L])
        T_end = 40 * 2 * np.pi / max(pred, 1e-3) * m if kind_pred == 'stable' else 30 / max(pred, 1e-3) * m
        def f(tau, y): return np.asarray(rhs(jnp.asarray(y)))
        def hit(tau, y): return abs(y[1] - x0) - 0.05 * x0                  # stop once the orbit has clearly left
        hit.terminal = True
        sol = solve_ivp(f, (0, T_end), y0, method='DOP853', rtol=1e-11, atol=1e-13, events=hit, max_step=T_end / 4000,
                        dense_output=False)
        t, x = sol.y[0], sol.y[1]; dx = x - x0
        H = 0.5 * np.einsum('i,ij,j', y0[4:], I0, y0[4:])
        if kick == 0.0:
            print(f"   control (no kick): max |x - x0|/x0 = {np.max(abs(dx))/x0:.1e} over {t[-1]/m:.0f} M, H(0) = {H:.12f}, "
                  f"y stays {np.max(abs(sol.y[2])):.1e}")
            continue
        if kind_pred == 'stable':
            zc = t[1:][np.sign(dx[1:]) != np.sign(dx[:-1])]               # zero crossings of x - x0 in coordinate time
            meas = np.pi / np.mean(np.diff(zc)) * m if len(zc) > 3 else np.nan
            print(f"   kick {kick:g}: stays within |x - x0|/x0 <= {np.max(abs(dx))/x0:.1e} over {t[-1]/m:.0f} M "
                  f"({len(zc)//2} radial oscillations); measured kappa_t M = {meas:.6f} vs predicted {pred:.6f} "
                  f"(rel. diff {abs(meas - pred)/pred:.1e})")
        else:
            sel = (abs(dx) > 1e-6 * x0) & (abs(dx) < 1e-2 * x0)          # clean exponential window
            sl = np.polyfit(t[sel], np.log(abs(dx[sel])), 1)[0] * m if sel.sum() > 10 else np.nan
            fate = 'left the orbit' if sol.status == 1 else 'still there'
            where = 'inward' if x[-1] < x0 else 'outward'
            print(f"   kick {kick:g}: {fate} ({where}) after {t[-1]/m:.0f} M; measured e-folding rate M = {sl:.6f} vs "
                  f"predicted {pred:.6f} (rel. diff {abs(sl - pred)/pred:.1e})")
