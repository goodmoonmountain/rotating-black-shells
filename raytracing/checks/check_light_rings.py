"""Validation of light_rings.equatorial on exact Kerr placed on the solver grid (as in nonperturbative/checks/
check_kerr.py): an absorbing surface X = 1.1 (inside both light rings, outside the horizon x = 1) and Kerr nu, omega
on the (s, y) grid; the light rings found must be the Boyer-Lindquist ones, and the circumferential radii exact.
Run from raytracing/:  python3 checks/check_light_rings.py"""
import os, sys, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); RT = os.path.join(HERE, '..'); sys.path.insert(0, RT)
from shell_metric import GridExterior, NPDIR
sys.path.insert(0, NPDIR); sys.path.insert(0, os.path.join(NPDIR, 'checks'))
from system import BlackShell
from check_kerr import kerr_zamo
from light_rings import equatorial, kerr_equatorial
Ns, Ny = 56, 32
for chi in (0.3, 0.6, 0.8, 0.95):
    m = 1 / np.sqrt(1 - chi * chi); a = chi * m; K = kerr_zamo(m, a)
    sh = BlackShell(Ns=Ns, Ny=Ny, mode='chi'); b = float(np.log(2 * m / 1.25) + 0.5); sh.set_beta(b)
    y = np.array(sh.y); yy = np.clip(y, -1 + 1e-13, 1 - 1e-13); s = np.array(sh.s); X = np.full(Ny + 1, 1.1)
    nu = np.zeros((Ns + 1, Ny + 1)); psi = np.zeros_like(nu)
    for i, si in enumerate(s):
        if si > 0:
            n_, w_, _ = K(X / si, yy); nu[i] = np.array(n_); psi[i] = np.array(w_) / si**3
    psi[-1] = 2 * (-m * a) / X**3
    e = equatorial(GridExterior(nu, psi, X, b, m, chi=chi)); k = kerr_equatorial(chi)
    rs = 1.1 / m + 1; Rs = np.sqrt(rs**2 + chi**2 + 2 * chi**2 / rs)
    print(f"chi={chi}: pro r {e['r_pro']} vs {k['r_pro']:.10f}, retro r {e['r_retro']} vs {k['r_retro']:.10f}; "
          f"R_pro err {abs(e['R_pro'][-1] - k['R_pro']):.1e}, R_retro err {abs(e['R_retro'][-1] - k['R_retro']):.1e}, "
          f"R_surf err {abs(e['R_surf'] - Rs):.1e}", flush=True)
