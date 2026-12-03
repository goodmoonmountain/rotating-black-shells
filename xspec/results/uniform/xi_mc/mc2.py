"""Exploratory xi Monte Carlo, version 2: adds the black-shell spin chi and keeps every input (GRS: M, D, f_col, i) for all
draws. LMC/Cyg: Kerr a* from the r_ISCO(a*) ~ xi^s collapse of the edge fits and the
corner fits (CORNERS=0: edge fits only); chi from the ray-traced Kerr-a* <-> chi mapping at
the source inclination (gap_mapping_data.csv): ISCO branch below the gap, surface branch above, branch end (0.882 / 0.883)
for a Kerr spin inside the gap (no black shell mimics it there), 0.938 where the Kerr spin exceeds what chi_max gives.
GRS: Kerr a*, chi and both chi^2 (fit statistic) interpolated along xi_p = D f^2/(M cos^1.3 i) through the edge fits.
-> mc2.npz.   python3 mc2.py   (venv blackshell)
Env: FCOL (see below), CORNERS=0|1, MC2_OUT=<file> (default mc2.npz; relative names go next to this script)."""
import os, csv, math, numpy as np
from mc2_load import HERE, U, MAP, risco, INC, load, corner_points
rng = np.random.default_rng(1); N = 200000
def split(c, lo, hi, n): z = rng.standard_normal(n); return np.where(z < 0, c + z*lo, c + z*hi)
P = {'lmcx1': dict(M=(10.91, 1.41, 1.41), D=(48.1, 2.2, 2.2)), 'cygx1': dict(M=(21.2, 2.2, 2.2), D=(2.22, 0.17, 0.18)),
     'grs1915': dict(M=(12.4, 1.8, 2.0), D=(8.6, 1.6, 2.0), i=(60, 5, 5))}
FC = os.environ.get('FCOL', 'n0.1')   # color-correction convention: n0.1 (1.7+-0.1, default), n0.05, u (uniform 1.6-1.8), fix (1.7)
def fcol(n):
    if FC == 'u': return rng.uniform(1.6, 1.8, n)
    if FC == 'fix': return np.full(n, 1.7)
    return rng.normal(1.7, float(FC[1:]), n)
MAPINC = {'lmcx1': '36.4', 'cygx1': '27.5'}
ra = np.linspace(0, 0.9999, 4000); rr = np.array([risco(a) for a in ra]); a_of_r = lambda r: np.interp(-r, -rr, ra, left=0.9999, right=0.0)
out = {}
for src in ('lmcx1', 'cygx1'):
    R = load(src); n = [r for r in R if r['run'] == 'nominal'][0]; xin = n['D']*n['f']**2/n['M']
    F = R + (corner_points(src) if os.environ.get('CORNERS', '1') == '1' else [])   # slope from edge fits + corner fits
    lx = np.log([r['D']*r['f']**2/r['M']/xin for r in F]); ly = np.log([risco(r['a'])/risco(n['a']) for r in F]); s = np.polyfit(lx, ly, 1)
    print(f"  {src}: slope s = {s[0]:.3f} over {len(F)} fits")
    M = split(*P[src]['M'], N); D = split(*P[src]['D'], N); f = fcol(N)
    ok = (M > 0) & (D > 0) & (f > 1.3); M, D, f = M[ok], D[ok], f[ok]
    a = a_of_r(risco(n['a'])*np.exp(np.polyval(s, np.log(D*f**2/M/xin))))
    mp = [r for r in csv.DictReader(open(MAP)) if r['inclination_deg'] == MAPINC[src]]
    iso = sorted((float(r['Kerr_a_inferred']), float(r['chi'])) for r in mp if r['disk_edge'] == 'isco')
    sur = sorted((float(r['Kerr_a_inferred']), float(r['chi'])) for r in mp if r['disk_edge'] == 'surface' and r['at_grid_edge'] == '')
    lo, hi = iso[-1][0], sur[0][0]
    chi = np.where(a <= lo, np.interp(a, *zip(*iso)), np.where(a >= hi, np.interp(a, *zip(*sur)), np.where(a - lo < hi - a, 0.882, 0.883)))
    dmax = 0.0
    for r in R:   # check: mapping applied to the fitted Kerr spins against the fitted chi (paper: agree to 0.002 at all 14 edge fits)
        c = np.interp(r['a'], *zip(*iso)) if r['a'] <= lo else (np.interp(r['a'], *zip(*sur)) if r['a'] >= hi else (0.882 if r['a'] - lo < hi - r['a'] else 0.883))
        dmax = max(dmax, abs(c - r['chi']))
        print(f"  {src} {r['run']:8s} Kerr {r['a']:.4f}: mapped chi {c:.4f}, fitted chi {r['chi']:.4f}, diff {c - r['chi']:+.4f}" + ('  (in the gap: branch end)' if lo < r['a'] < hi else ''))
    print(f"  {src}: largest |mapped - fitted chi| over the {len(R)} edge fits {dmax:.4f}")
    out[src] = dict(M=M, D=D, f=f, a=a, chi=chi, gap=np.array([lo, hi]))
src = 'grs1915'; R = load(src); n = [r for r in R if r['run'] == 'nominal'][0]; p = 1.3
xp = lambda M, D, f, i: D*f**2/(M*np.cos(np.radians(i))**p); x0 = xp(n['M'], n['D'], n['f'], n['i'])
X = np.log([xp(r['M'], r['D'], r['f'], r['i'])/x0 for r in R]); o = np.argsort(X); X = X[o]
col = lambda k: np.array([R[j][k] for j in o])
M = split(*P[src]['M'], N); D = split(*P[src]['D'], N); f = rng.normal(1.7, 0.1, N); inc = split(*P[src]['i'], N)
ok = (M > 0) & (D > 0) & (f > 1.3) & (inc > 0) & (inc < 89); M, D, f, inc = M[ok], D[ok], f[ok], inc[ok]
x = np.log(xp(M, D, f, inc)/x0)
cK = np.exp(np.interp(x, X, np.log(col('cK')))); cS = np.exp(np.interp(x, X, np.log(col('cS'))))
LOW = min(min(r['cK'], r['cS']) for r in R)
out[src] = dict(M=M, D=D, f=f, i=inc, a=np.interp(x, X, col('a')), chi=np.interp(x, X, col('chi')), d=cS - cK,
                bad=np.minimum(cK, cS) > 2*LOW, outside=(x < X.min()) | (x > X.max()))
OUTF = os.environ.get('MC2_OUT', 'mc2.npz')   # variant runs (FCOL, CORNERS) write elsewhere, e.g. MC2_OUT=mc2_fcol_u.npz
np.savez(OUTF if os.path.isabs(OUTF) else os.path.join(HERE, OUTF), **{f'{k}_{q}': v for k, dd in out.items() for q, v in dd.items()})
print(f'wrote {OUTF}')
