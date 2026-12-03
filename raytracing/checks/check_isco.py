"""Validation of isco.isco on exact Kerr placed on the solver grid (absorbing surface X = 1.1, inside every ISCO):
ISCO radius, M*Omega and 1 - E vs Bardeen-Press-Teukolsky.   Run from raytracing/:  python3 checks/check_isco.py"""
import os, sys, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
from shell_metric import GridExterior, NPDIR
sys.path.insert(0, NPDIR); sys.path.insert(0, os.path.join(NPDIR, 'checks'))
from system import BlackShell
from check_kerr import kerr_zamo
from isco import isco, kerr_isco
Ns, Ny = 56, 32
for chi in (0.0001, 0.3, 0.6, 0.8, 0.95):
    m = 1 / np.sqrt(1 - chi * chi); a = chi * m; K = kerr_zamo(m, a)
    sh = BlackShell(Ns=Ns, Ny=Ny, mode='chi'); b = float(np.log(2 * m / 1.25) + 0.5); sh.set_beta(b)
    y = np.array(sh.y); yy = np.clip(y, -1 + 1e-13, 1 - 1e-13); s = np.array(sh.s); X = np.full(Ny + 1, 1.1)
    nu = np.zeros((Ns + 1, Ny + 1)); psi = np.zeros_like(nu)
    for i, si in enumerate(s):
        if si > 0:
            n_, w_, _ = K(X / si, yy); nu[i] = np.array(n_); psi[i] = np.array(w_) / si**3
    psi[-1] = 2 * (-m * a) / X**3
    e = isco(GridExterior(nu, psi, X, b, m, chi=chi), r_max=60.0)
    for name, sg in (('pro', 1), ('retro', -1)):
        k = kerr_isco(chi, sg); d = e[name]
        print(f"chi={chi:<6} {name:5s} [{d['kind']}]: r {d['r_bl']:.8f} vs {k['r_bl']:.8f} (diff {d['r_bl'] - k['r_bl']:.1e}); "
              f"MOmega {d['MOmega']:+.8f} vs {k['MOmega']:+.8f}; 1-E {d['eff']:.8f} vs {k['eff']:.8f}", flush=True)
