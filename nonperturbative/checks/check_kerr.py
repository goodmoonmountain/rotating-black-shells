"""Exact Kerr data on the solver's grids: field equations, mut gradient and shell quantities, Komar flux, axis
potential and multipoles. Run from nonperturbative/:  python3 checks/check_kerr.py"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, jax, jax.numpy as jnp
from system import BlackShell
import exterior, observables as ob
from check_geometry import trK_direct


def kerr_zamo(m, a):
    """nu, omega_Z, mut of Kerr in sigma = 1 prolate coordinates (m^2 - a^2 = 1); positive J <-> omega_Z < 0 here"""
    def F(x, y):
        f = (x * x + a * a * y * y - m * m) / ((x + m)**2 + a * a * y * y); wt = 2 * a * m * (x + m) * (1 - y * y) / (x * x + a * a * y * y - m * m)
        e2g = (x * x + a * a * y * y - m * m) / (x * x - y * y); rho2 = (x * x - 1) * (1 - y * y); gpp = rho2 / f - f * wt * wt
        N2 = rho2 / gpp; return 0.5 * jnp.log(N2), -f * wt / gpp, 0.5 * jnp.log(e2g / f) + 0.5 * jnp.log(N2)
    return F


def main(Ns=48, Ny=24):
    ok = True
    for Mrat in (1.5, 6.5, 20.0):
        m = Mrat; a = np.sqrt(m * m - 1); K = kerr_zamo(m, a)
        sh = BlackShell(Ns=Ns, Ny=Ny, mode='chi'); b = float(np.log(2 * m / 1.25) + 0.5); sh.set_beta(b)
        y = np.array(sh.y); yy = np.clip(y, -1 + 1e-13, 1 - 1e-13); s = np.array(sh.s)
        Xf = lambda t: 2.0 + 0.3 * t * t - 0.1 * t**4; X = Xf(y)
        nu = np.zeros((Ns + 1, Ny + 1)); psi = np.zeros_like(nu)
        for i, si in enumerate(s):
            if si > 0:
                n_, w_, _ = K(X / si, yy); nu[i] = n_; psi[i] = w_ / si**3
        psi[-1] = 2 * (-m * a) / X**3
        rn, ro, e0, nus = exterior.field_equations(sh, jnp.array(nu), jnp.array(psi), jnp.array(X))
        res = max(float(jnp.max(jnp.abs(rn[1:-1]))), float(jnp.max(jnp.abs(ro[1:-1]))) / float(np.abs(psi).max()))
        h, Kt, aux = exterior.shell_quantities(sh, e0, jnp.array(X))
        Jerr = abs(-float(aux['J']) - m * a) / (m * a)
        # shell quantities vs direct geometry at two points
        def g4(q):
            _, x, y_, _ = q; n_, w_, mt = K(x, y_); N2 = jnp.exp(2 * n_); rho2 = (x * x - 1) * (1 - y_ * y_); e2m = jnp.exp(2 * mt) / N2
            G = e2m * (x * x - y_ * y_)
            g = jnp.zeros((4, 4)).at[0, 0].set(-N2 + rho2 * w_ * w_ / N2).at[0, 3].set(-rho2 * w_ / N2).at[3, 0].set(-rho2 * w_ / N2)
            return g.at[3, 3].set(rho2 / N2).at[1, 1].set(G / (x * x - 1)).at[2, 2].set(G / (1 - y_ * y_))
        kerr_err = 0.0
        for j in (3, Ny // 2):
            kd = trK_direct(g4, lambda t: (Xf(t), t), float(y[j])); kerr_err = max(kerr_err, abs(float(Kt[j]) - kd))
        # multipoles from the axis
        d = dict(nu=jnp.array(nu), om=jnp.array(psi), X=jnp.array(X), R=jnp.ones(Ny + 1), DA=jnp.zeros(Ny + 1), S=jnp.ones(Ny + 1),
                 DF=jnp.zeros(Ny + 1), cl=jnp.zeros(len(sh.ls)), c=jnp.zeros(3))
        mp = ob.multipoles(sh, sh.pack(d))
        mperr = max(abs(mp['chi'] - a / m), abs(mp['M2_ratio'] - 1), abs(mp['J3_ratio'] - 1), abs(mp['M4_ratio'] - 1))
        print(f"Kerr M/sigma={Mrat:5.1f}: field eqs {res:.1e}  K_out vs Christoffel {kerr_err:.1e}  Komar J {Jerr:.1e}  multipoles {mperr:.1e}")
        ok &= res < 1e-6 and kerr_err < 1e-8 and Jerr < 1e-9 and mperr < 1e-6
    print("PASS" if ok else "FAIL"); return ok


if __name__ == "__main__": sys.exit(0 if main() else 1)
