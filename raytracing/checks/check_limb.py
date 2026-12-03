"""Limb-bounded critical curves: Kerr with an absorbing sphere r = r_s (Boyer-Lindquist) placed between its prograde
and retrograde light rings, so that part of the critical curve is the limb of the sphere (rays with a radial
turning point exactly at r_s) instead of a photon ring. The analytic Mino-time classifier (kerr.AnalyticClassifier,
absorbing at r_in = r_s) is exact there, so it is an independent reference for:
  [1] rho_c and the band edges n = 0, 1, 2 (tracer vs analytic, same driver bands.find_bands), split into limb and
      photon-ring arcs;
  [2] the limb flags of bands.limb_test (tracer vs analytic) and against the geometric criterion: the largest radial
      turning point of the escaping ray just outside rho_c equals r_s (limb) or sits at a photon orbit above r_s.
Cases as  a,inc,r_s  arguments (default below); appends to ../results/check_limb.txt.
    python3 checks/check_limb.py [a,inc,r_s ...]
"""
import os, sys, time, dataclasses, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
import kerr
from bands import Classifier, find_bands

OUT = os.path.join(HERE, '..', 'results'); os.makedirs(OUT, exist_ok=True)
log = open(os.path.join(OUT, 'check_limb.txt'), 'a')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()

D = 100.0; NPHI = 24; TOL = 1e-10
cases = [tuple(float(v) for v in c.split(',')) for c in sys.argv[1:]] or [(0.9, 60.0, 2.0), (0.5, 80.0, 2.6)]
phi = np.linspace(0, 2 * np.pi, NPHI, endpoint=False) + 0.01

for a, incd, rs in cases:
    st = kerr.spacetime(a, horizon_eps=rs / kerr.r_plus(a) - 1)       # absorbing at r < r_s (tracer and reference)
    inc = np.radians(incd); rp, rr = (2 * (1 + np.cos(2 / 3 * np.arccos(s * a))) for s in (-1, 1))
    say(f"\n=== Kerr a = {a}, i = {incd} deg, absorbing sphere r_s = {rs} M (light rings: prograde {rp:.4f}, "
        f"retrograde {rr:.4f}), camera r = {D:g} M, {NPHI} angles ===")
    rho_max = 9.0 if incd < 45 else 12.0
    t = time.time(); T = find_bands(Classifier(st, D, inc), phi, rho_max, n_bands=3, tol=TOL, verbose=False); tt = time.time() - t
    t = time.time(); acls = kerr.AnalyticClassifier(st, D, inc)
    A = find_bands(acls, phi, rho_max, n_bands=3, tol=TOL, verbose=False); ta = time.time() - t
    say(f"  tracer {tt:.0f} s, analytic {ta:.0f} s")
    # geometric limb criterion at the analytic rho_c (ray just outside: escaping, turning point r4)
    geo = np.zeros(NPHI, bool); r4s = np.zeros(NPHI)
    for k in range(NPHI):
        rho = A['rho_c'][k] + 1e-7
        xi, eta, sr, _ = kerr.constants(st, acls.xcam, rho * np.cos(phi[k]), rho * np.sin(phi[k]), D)
        ro = np.roots([1.0, 0.0, a * a - xi * xi - eta, 2 * (eta + (xi - a)**2), -a * a * eta])
        re = np.sort(ro[np.abs(ro.imag) < 1e-6].real); re = re[(re > rs - 1e-3) & (re < D)]
        r4s[k] = re.max() if len(re) else np.nan; geo[k] = abs(r4s[k] - rs) < 1e-3
    say(f"  [2] limb arcs: geometric {int(geo.sum())}/{NPHI}, analytic limb_test {int(A['limb'].sum())}, "
        f"tracer limb_test {int(T['limb'].sum())}; mismatches tracer-geometric {int(np.sum(T['limb'] != geo))}, "
        f"analytic-geometric {int(np.sum(A['limb'] != geo))}")
    if geo.any():
        say(f"      limb at phi = {np.degrees(phi[geo]).min():.0f}-{np.degrees(phi[geo]).max():.0f} deg; "
            f"turning points there |r4 - r_s| <= {np.nanmax(np.abs(r4s[geo] - rs)):.1e}; elsewhere r4 - r_s >= "
            f"{np.nanmin(r4s[~geo] - rs) if (~geo).any() else np.nan:.3f}")
    d = lambda u, v, m: np.nanmax(np.abs(u - v)[m]) if np.isfinite((u - v)[m]).any() else np.nan
    for lab, m in (('limb arcs', geo), ('photon-ring arcs', ~geo)):
        if not m.any():
            continue
        say(f"  [1] {lab} ({int(m.sum())} angles): rho_c max|tracer - analytic| = {d(T['rho_c'], A['rho_c'], m):.1e} M")
        for n in range(3):
            say(f"      n={n}: inner {d(T['inner'][n], A['inner'][n], m):.1e}, outer {d(T['outer'][n], A['outer'][n], m):.1e} M; "
                f"nan inner (tracer/analytic) {int(np.isnan(T['inner'][n][m]).sum())}/{int(np.isnan(A['inner'][n][m]).sum())}")
log.close()
