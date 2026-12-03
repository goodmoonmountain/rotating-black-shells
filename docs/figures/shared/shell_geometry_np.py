"""Geometry of the shell from the stored nonperturbative solutions (nonperturbative/results/family_80_72.pkl, limit_96_64.pkl),
for the paper figures fig:shape and fig:areal.

Exterior (chart sigma = 1):  ds^2 = -N^2 dt^2 + rho^2/N^2 (dphi - omega dt)^2 + e^{2(mut-nu)} (x^2-y^2) (dx^2/(x^2-1) + dy^2/(1-y^2)),
N = e^nu, rho^2 = (x^2-1)(1-y^2); shell at x = X(y); Kerr-like radius r = x + M (Boyer-Lindquist for Kerr), cos(theta) = y.
Shell 2-metric: dl^2 = G (X'^2/(x^2-1) + 1/(1-y^2)) dy^2 + rho^2/N^2 dphi^2 at x = X(y).  All lengths returned in units of M.
"""
import os, sys, warnings
import numpy as np
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plotstyle as S
sys.path.insert(0, os.path.join(S.REPO, 'raytracing'))
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from shell_metric import load_rows, GridExterior

GRIDS = {'family': (80, 72), 'limit': (96, 64)}


def all_rows():
    F = [dict(r, _kind='family') for r in load_rows('family', 80, 72)]
    L = [dict(r, _kind='limit') for r in load_rows('limit', 96, 64) if r['chi'] > 0.95]
    return sorted(F + L, key=lambda r: r['chi'])


def row_at(chi):
    R = all_rows()
    return min(R, key=lambda r: abs(r['chi'] - chi))


class Shell:
    def __init__(self, row):
        self.row = row; self.chi = float(row['chi']); self.M = float(row['M'])
        Ns, Ny = GRIDS[row['_kind']]
        self.ex = GridExterior.from_row(row, Ns, Ny)
        self._fields = jax.jit(jax.vmap(self.ex.fields))
        self._X = jax.jit(jax.vmap(self.ex.shell_x))
        self._dX = jax.jit(jax.vmap(jax.grad(self.ex.shell_x)))

    def fields(self, x, y):
        nu, om, mut, _ = self._fields(jnp.asarray(x, float), jnp.asarray(y, float))
        return np.asarray(nu), np.asarray(om), np.asarray(mut)

    def on_shell(self, y):
        """X, N, omega, sqrt(g_yy), circumferential radius sqrt(g_phiphi) at the shell (lengths / M)"""
        y = np.asarray(y, float); X = np.asarray(self._X(jnp.asarray(y))); dX = np.asarray(self._dX(jnp.asarray(y)))
        nu, om, mut = self.fields(X * (1 + 1e-12), y)
        G = np.exp(2 * (mut - nu)) * (X**2 - y**2)
        gyy = G * (dX**2 / (X**2 - 1) + 1 / (1 - y**2))
        Rc = np.sqrt((X**2 - 1) * (1 - y**2)) / np.exp(nu)
        return dict(X=X, N=np.exp(nu), om=om, sgyy=np.sqrt(gyy) / self.M, Rc=Rc / self.M)

    def gtt(self, x, y):
        nu, om, mut = self.fields(x, y)
        rho2 = (np.asarray(x)**2 - 1) * (1 - np.asarray(y)**2)
        return -np.exp(2 * nu) + rho2 * om**2 / np.exp(2 * nu)

    def embedding(self, n=400):
        """flat-space isometric embedding of the shell, equator (z = 0) to north pole: rho_emb, z, y (units of M)"""
        u = np.linspace(0, 1, n); y = np.sin(0.5 * np.pi * u) * (1 - 1e-9)        # cluster toward the pole
        q = self.on_shell(y)
        dy = np.diff(y); ds = 0.5 * (q['sgyy'][1:] + q['sgyy'][:-1]) * dy; dr = np.diff(q['Rc'])
        dz = np.sqrt(np.clip(ds**2 - dr**2, 0, None))
        return q['Rc'], np.concatenate([[0], np.cumsum(dz)]), y, bool(np.all(ds**2 >= dr**2 - 1e-12))

    def ergo_edge_on_shell(self):
        """y_e > 0 where g_tt changes sign on the shell (None if the shell is outside the ergoregion)"""
        ys = np.linspace(0, 0.9999, 2001); q = self.on_shell(ys)
        rho2 = (q['X']**2 - 1) * (1 - ys**2); g = -q['N']**2 + rho2 * q['om']**2 / q['N']**2
        if g[0] <= 0: return None
        k = np.argmax(g <= 0)
        if g[k] > 0: return 1.0
        return float(np.interp(0, [-g[k - 1], -g[k]], [ys[k - 1], ys[k]]))

    def ergo_fraction(self):
        ye = self.ergo_edge_on_shell()
        if ye is None: return 0.0
        ys = np.linspace(0, 1 - 1e-9, 4001); q = self.on_shell(ys)
        dA = q['sgyy'] * q['Rc']
        I = np.concatenate([[0], np.cumsum(0.5 * (dA[1:] + dA[:-1]) * np.diff(ys))])
        return float(np.interp(ye, ys, I) / I[-1])

    def ergo_equator_radius(self):
        """circumferential radius sqrt(g_phiphi)/M of the exterior ergosurface on the equator (None if there is none)"""
        Xs = float(self._X(jnp.array([0.0]))[0])
        xs = Xs * np.exp(np.linspace(0, np.log(50.0), 8000)); g = self.gtt(xs, np.zeros_like(xs))
        if g[0] <= 0: return None
        if not np.any(g <= 0): raise RuntimeError(f'chi={self.chi}: no ergosurface within 50 X_shell on the equator')
        k = int(np.argmax(g <= 0))
        x0 = float(np.interp(0, [-g[k - 1], -g[k]], [xs[k - 1], xs[k]]))
        nu, _, _ = self.fields(np.array([x0]), np.array([0.0]))
        return float(np.sqrt(x0**2 - 1) / np.exp(nu[0]) / self.M)

    def ergosurface(self, ny=60):
        """meridian of the exterior ergosurface, (r/M, y) for 0 <= y <= y_e (r = x + M); empty if none"""
        ye = self.ergo_edge_on_shell()
        if ye is None: return np.zeros((0, 2))
        out = []
        for y in np.sin(np.linspace(0, np.arcsin(ye), ny)):
            Xs = float(self._X(jnp.array([y]))[0])
            xs = Xs * np.exp(np.linspace(0, np.log(4.0), 400)); g = self.gtt(xs, np.full_like(xs, y))
            if g[0] <= 0: out.append(((Xs + self.M) / self.M, y)); continue
            k = np.argmax(g <= 0)
            x0 = np.interp(0, [-g[k - 1], -g[k]], [xs[k - 1], xs[k]])
            out.append(((x0 + self.M) / self.M, y))
        return np.array(out)

    def meridian(self, ny=200):
        """shell meridian in the Kerr-like chart: (r/M, y), y from 0 to 1"""
        y = np.sin(np.linspace(0, 0.5 * np.pi, ny)); X = np.asarray(self._X(jnp.asarray(y)))
        return (X + self.M) / self.M, y


def kerr_horizon_embedding(chi, n=600):
    rp = 1 + np.sqrt(1 - chi**2); th = np.linspace(np.pi / 2, 0, n)
    rho = (rp**2 + chi**2) * np.sin(th) / np.sqrt(rp**2 + chi**2 * np.cos(th)**2)
    ds = np.sqrt(rp**2 + chi**2 * np.cos(th)**2)
    drho = np.gradient(rho, th); dz2 = ds**2 - drho**2; ok = dz2 >= 0
    z = np.concatenate([[0], np.cumsum(np.sqrt(np.clip(dz2[1:], 0, None)) * np.abs(np.diff(th)))])
    return rho, z, ok


def kerr_polar_radius(chi):
    rp = 1 + np.sqrt(1 - chi**2); th = np.linspace(0, np.pi, 2001)
    return np.trapezoid(np.sqrt(rp**2 + chi**2 * np.cos(th)**2), th) / np.pi


if __name__ == '__main__':
    for chi in (0.5, 0.7, 0.9, 0.938):
        sh = Shell(row_at(chi)); r = sh.row
        rho, z, y, ok = sh.embedding()
        print(f"chi={sh.chi:.4f}: Ceq {rho[0]:.4f} (row {r['Ceq']:.4f}), polar circ radius {2*(z[-1] + 0)/np.pi:.3f}?, "
              f"embeddable {ok}, ergo edge y {sh.ergo_edge_on_shell()}, frac {sh.ergo_fraction():.3f}, fmin {r['fmin']:.3f}")
