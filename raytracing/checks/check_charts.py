"""Chart independence: Kerr in Boyer-Lindquist (analytic inverse) vs Kerr in the prolate chart of the black shell
(x, y = cos theta, north_sign = +1, numerical inverse). Same camera, same screen: band edges must agree.
Writes ../results/check_charts.txt.   Run:  python3 checks/check_charts.py"""
import os, sys, time, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
import kerr
from bands import Classifier, find_bands
OUT = os.path.join(HERE, '..', 'results'); os.makedirs(OUT, exist_ok=True)
log = open(os.path.join(OUT, 'check_charts.txt'), 'w')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
D = 100.0; phi = np.linspace(0, 2 * np.pi, 24, endpoint=False) + 0.01
for a, incd in [(0.45, 17.0), (0.94, 60.0)]:
    inc = np.radians(incd); say(f"=== Kerr a = {a}, i = {incd} deg ===")
    R = {}
    for name, st in (('BL', kerr.spacetime(a)), ('prolate', kerr.spacetime_prolate(a))):
        t = time.time(); R[name] = find_bands(Classifier(st, D, inc), phi, 9.0, n_bands=3, tol=1e-10, verbose=False)
        say(f"  {name}: {time.time() - t:.0f} s")
    d = lambda u, v: np.nanmax(np.abs(u - v)) if np.isfinite(u - v).any() else np.nan
    say(f"  rho_c: max diff {d(R['BL']['rho_c'], R['prolate']['rho_c']):.1e} M")
    for n in range(3):
        say(f"  n={n}: inner {d(R['BL']['inner'][n], R['prolate']['inner'][n]):.1e}, "
            f"outer {d(R['BL']['outer'][n], R['prolate']['outer'][n]):.1e} M")
log.close()
