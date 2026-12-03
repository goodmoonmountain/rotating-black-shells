"""Ernst-equation residual order by order (for the methods document).   python3 ernst_residual_orders.py N [npts] [dps]
Run from inside results/ (needs ernst_N{N}.pkl, and nummp_N{N}.pkl for the mode values). Same test as
convergence_tests.py ernst, but keeps the relative residual of every a^k coefficient, k = 0..N+1, at each point.
Writes ernst_residual_N{N}.pkl = {"points": [(x, y)], "rel": [[log10 rel_k for k in 0..N+1] per point], "dps": dps}."""
import sys, os, pickle, time, random
import mpmath, sympy as sp
from mpmath import mpf, mpc

N = int(sys.argv[1]); npts = int(sys.argv[2]) if len(sys.argv) > 2 else 4; dps = int(sys.argv[3]) if len(sys.argv) > 3 else 60
mpmath.mp.dps = dps
x, y, Q = sp.symbols("x y Q")
_, _, modes, Ue, Ve = pickle.load(open(f"ernst_N{N}.pkl", "rb"))
vals = pickle.load(open(f"nummp_N{N}.pkl", "rb")) if os.path.exists(f"nummp_N{N}.pkl") else {}
syms = set()
for e in list(Ue.values()) + list(Ve.values()): syms |= sp.sympify(e).free_symbols
syms -= {x, y, Q}
random.seed(1)
sub = {s: (sp.Float(vals[str(s)], dps) if str(s) in vals else sp.Rational(random.randint(-9, 9), random.randint(1, 9))) for s in syms}
T = time.time()
lam = lambda e: sp.lambdify((x, y, Q), sp.sympify(e).xreplace(sub), "mpmath")
FU = {n: lam(e) for n, e in Ue.items()}; FV = {n: lam(e) for n, e in Ve.items()}
print(f"lambdified ({time.time()-T:.0f}s)", flush=True)

def xi_n(n, xx, yy):
    q = mpmath.atanh(1 / xx); v = mpc(0)
    if n in FU: v += FU[n](xx, yy, q)
    if n in FV: v += 1j * FV[n](xx, yy, q)
    return v

K = N + 1
def mul(A, B): return [sum(A[i] * B[k - i] for i in range(k + 1)) for k in range(K + 1)]
random.seed(2); out = {"points": [], "rel": [], "dps": dps, "N": N}
for p in range(npts):
    xx = mpf(1.15) + mpf(random.random()) * 2; yy = mpf(random.random()) * mpf(1.8) - mpf(0.9)
    X = [xi_n(n, xx, yy) for n in range(K + 1)]
    d = lambda n, i, j: mpmath.diff(lambda u, v: xi_n(n, u, v), (xx, yy), (i, j)) if (n in FU or n in FV) else mpc(0)
    Xx = [d(n, 1, 0) for n in range(K + 1)]; Xy = [d(n, 0, 1) for n in range(K + 1)]
    Xxx = [d(n, 2, 0) for n in range(K + 1)]; Xyy = [d(n, 0, 2) for n in range(K + 1)]
    Xc = [mpmath.conj(c) for c in X]
    lap = [2 * xx * Xx[n] + (xx**2 - 1) * Xxx[n] - 2 * yy * Xy[n] + (1 - yy**2) * Xyy[n] for n in range(K + 1)]
    mod = mul(X, Xc); mod[0] -= 1
    g = [a + b for a, b in zip([(xx**2 - 1) * c for c in mul(Xx, Xx)], [(1 - yy**2) * c for c in mul(Xy, Xy)])]
    t1 = mul(mod, lap); t2 = mul(Xc, g)
    res = [t1[k] - 2 * t2[k] for k in range(K + 1)]
    scale = [abs(t1[k]) + abs(2 * t2[k]) + mpf(10)**(-dps) for k in range(K + 1)]
    rel = [float(mpmath.log10(abs(r) / s + mpf(10)**(-2 * dps))) for r, s in zip(res, scale)]
    out["points"].append((float(xx), float(yy))); out["rel"].append(rel)
    pickle.dump(out, open(f"ernst_residual_N{N}.pkl", "wb"))
    print(f"point {p+1}: x={float(xx):.3f} y={float(yy):.3f}  log10 rel = {[round(r, 1) for r in rel]}  ({time.time()-T:.0f}s)", flush=True)
print("done", flush=True)
