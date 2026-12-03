"""Non-perturbative results (../nonperturbative/results): family and limit tables, and an evaluator of the exterior metric."""
import os, sys, pickle, numpy as np
NP = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'nonperturbative')
sys.path.insert(0, NP)


def rows(kind, Ns, Ny):
    """kind 'family' or 'limit' -> list of row dicts"""
    return pickle.load(open(os.path.join(NP, 'results', f'{kind}_{Ns}_{Ny}.pkl'), 'rb'))


def column(R, key):
    return np.array([r[key] for r in R])


def weyl_to_prolate(rho, z):
    """Weyl (rho, z) -> prolate (x, y), sigma = 1"""
    rp = np.sqrt(rho**2 + (z + 1)**2); rm = np.sqrt(rho**2 + (z - 1)**2)
    return (rp + rm) / 2, np.clip((rp - rm) / 2, -1, 1)


class NPExterior:
    """metric functions of a stored non-perturbative solution at arbitrary exterior points"""
    def __init__(self, row, Ns, Ny):
        import jax.numpy as jnp
        from system import BlackShell; from spectral import bary_row
        self.sh = BlackShell(Ns=Ns, Ny=Ny); self.sh.set_beta(row['beta']); self.bary_row = bary_row
        d = self.sh.unpack(jnp.array(row['U']))
        self.nu, self.psi, self.X = np.array(d['nu']), np.array(d['om']), np.array(d['X']); self.M = row['M']
        self.ty = np.array(self.sh.y); self.tq = 2 * self.sh.q - 1
    def f(self, rho_hat, z_hat):
        """f = -g_tt at Weyl coordinates in units of M (nan inside the shell)"""
        x, y = weyl_to_prolate(rho_hat * self.M, z_hat * self.M)
        wy = self.bary_row(self.ty, y); s = (wy @ self.X) / x
        if s > 1: return np.nan
        ws = self.bary_row(self.tq, float(self.sh.s_to_t(s)))
        nu = ws @ self.nu @ wy; om = s**3 * (ws @ self.psi @ wy); N2 = np.exp(2 * nu)
        return N2 - (x * x - 1) * (1 - y * y) * om**2 / N2
    def shell_weyl_radius(self):
        y = self.ty; rho = np.sqrt((self.X**2 - 1) * (1 - y**2)); z = self.X * y
        return float(np.max(np.sqrt(rho**2 + z**2))) / self.M
