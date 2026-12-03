"""Validation of the tracer on Kerr (Boyer-Lindquist), against analytic results at the same finite camera:
  1. fate and number of equatorial crossings, ray by ray, vs the Mino-time count (kerr.crossings);
  2. critical curve vs spherical photon orbits mapped through the camera (kerr.critical_curve);
  3. lensing-band edges n = 0, 1, 2 from the same bisection driver run on the analytic classifier;
  4. sensitivity of the edges to the integrator tolerance.
Writes ../results/check_kerr.txt and check_kerr_<case>.png.   Run:  python3 checks/check_kerr.py [a,inc ...]  (minutes per case)"""
import os, sys, time, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import kerr
from bands import Classifier, find_bands, bisect

OUT = os.path.join(HERE, '..', 'results'); os.makedirs(OUT, exist_ok=True)
# cases from the command line as a,inc pairs (e.g. 0.94,17); default: all four; the log is appended to
CASES = [tuple(float(v) for v in c.split(',')) for c in sys.argv[1:]] or [(0.45, 17.0), (0.45, 60.0), (0.94, 17.0), (0.94, 80.0)]
log = open(os.path.join(OUT, 'check_kerr.txt'), 'a' if sys.argv[1:] else 'w')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()

D = 100.0
NPHI = 36
for a, incd in CASES:
    inc = np.radians(incd); st = kerr.spacetime(a); tag = f"a{a}_i{incd:g}"
    say(f"\n=== Kerr a = {a}, inclination {incd} deg, camera at r = {D} M ===")
    cls = Classifier(st, D, inc)
    # 1. random rays
    rng = np.random.default_rng(0); n = 1024
    al = rng.uniform(-9, 9, n); be = rng.uniform(-9, 9, n)
    t = time.time(); o = cls(al, be); tt = time.time() - t
    an = [kerr.crossings(st, cls.xcam, x, y, D, np.inf) for x, y in zip(al, be)]
    Na = np.array([v[0] for v in an]); Ea = np.array([v[1] for v in an])
    say(f"[1] {n} random rays ({tt:.1f} s): undetermined {np.sum(o['status'] == 0)}, "
        f"fate mismatches {np.sum(Ea != (o['status'] == 2))}, crossing-count mismatches {np.sum(Na != o['ncross'])}; "
        f"max |H|: escaping {o['Hmax'][o['status'] == 2].max():.1e}, absorbed {o['Hmax'][o['status'] == 1].max():.1e}")
    # 2. critical curve at analytic points
    cc = kerr.critical_curve(st, cls.xcam, D, n=721)
    sel = cc[::20]; ph = np.arctan2(sel[:, 1], sel[:, 0]); rr = np.hypot(sel[:, 0], sel[:, 1])
    rc = bisect(cls, ph, rr - 0.02, rr + 0.02, np.full(len(ph), -1), 1e-12)
    say(f"[2] critical curve, {len(ph)} points: max |rho_c - analytic| = {np.max(np.abs(rc - rr)):.2e} M")
    # 3. bands, numerical vs analytic classifier
    phi = np.linspace(0, 2 * np.pi, NPHI, endpoint=False) + 0.01
    t = time.time(); num = find_bands(cls, phi, rho_max=9.0, n_bands=3, tol=1e-9, verbose=False); tn = time.time() - t
    acl = kerr.AnalyticClassifier(st, D, inc)
    t = time.time(); ana = find_bands(acl, phi, rho_max=9.0, n_bands=3, tol=1e-9, verbose=False); ta = time.time() - t
    say(f"[3] bands at {NPHI} angles: tracer {tn:.0f} s ({num['rays']} rays incl. the checks), analytic {ta:.0f} s")
    for nb in range(3):
        for kind in ('inner', 'outer'):
            dn, da = num[kind][nb], ana[kind][nb]
            both = np.isfinite(dn) & np.isfinite(da)
            msg = f"max |diff| = {np.max(np.abs(dn - da)[both]):.1e} M" if both.any() else "-"
            say(f"    n={nb} {kind}: defined {np.sum(np.isfinite(dn))}/{NPHI} (analytic {np.sum(np.isfinite(da))}), {msg}, "
                f"range [{np.nanmin(dn) if np.isfinite(dn).any() else np.nan:.4f}, {np.nanmax(dn) if np.isfinite(dn).any() else np.nan:.4f}]")
    say(f"    rho_c: max |diff| = {np.max(np.abs(num['rho_c'] - ana['rho_c'])):.1e} M")
    # 4. tolerance sensitivity (edges of n = 1)
    c2 = Classifier(st, D, inc, rtol=1e-8, atol=1e-10)
    lo = num['inner'][1] - 1e-3; hi = num['inner'][1] + 1e-3
    e8 = bisect(c2, phi, lo, hi, np.full(NPHI, 2), 1e-11)
    say(f"[4] n=1 inner edge with rtol 1e-8 vs 1e-10: max |diff| = {np.max(np.abs(e8 - num['inner'][1])):.1e} M")
    # figure
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    cols = ['tab:orange', 'tab:green', 'tab:purple']
    for nb in range(3):
        for kind, ls in (('inner', '-'), ('outer', '--')):
            r = np.append(num[kind][nb], num[kind][nb][0]); p = np.append(phi, phi[0])
            ax.plot(r * np.cos(p), r * np.sin(p), ls, color=cols[nb], lw=1, label=f"n={nb} {kind}" if True else None)
            r = ana[kind][nb]; ax.plot(r * np.cos(phi), r * np.sin(phi), 'k.', ms=2)
    ax.plot(cc[:, 0], cc[:, 1], 'b-', lw=0.8, label='critical curve (analytic)')
    ax.set_aspect('equal'); ax.set_xlabel(r'$\alpha/M$'); ax.set_ylabel(r'$\beta/M$')
    ax.set_title(f"Kerr a={a}, i={incd:g}°: tracer (lines) vs analytic (dots)", fontsize=9)
    ax.legend(fontsize=6, loc='upper right'); fig.tight_layout(); fig.savefig(os.path.join(OUT, f'check_kerr_{tag}.png'), dpi=150)
    plt.close(fig)
log.close()
