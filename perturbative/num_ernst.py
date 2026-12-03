"""
LEGACY CROSS-CHECK, not used in production. The production exterior is the exact one of ernst2 / general.exterior_fw;
this float-coefficient version is used only by the legacy driver num_junction.System (via num_junction.Exterior) and by
its own self-test,  python3 num_ernst.py [N<=8],  against results/ernst_N8.pkl. It is accurate for x below about 3.

Numerical perturbative Ernst solver about Schwarzschild (prolate coords, sigma = 1).
Functions of (x, y) are sparse dicts  {(j, k, i, s): coeff}  meaning  coeff * y^j Q^k x^i (x^2-1)^s,
Q = (1/2) ln((x+1)/(x-1)).  Coefficients are floats.
A "linear function" (LinF) is  {name: sparse}  with the special key "" for the numeric part; this carries
the current stage's unknown amplitudes linearly (products of two unknown parts are dropped, which is exact
for the truncation used: stage-m unknowns multiply only at order >= 4m > 2m+1).
"""
import numpy as np, math, itertools, time
from collections import defaultdict

LN3 = math.log(3.0)

# ------------------------------------------------------------------ sparse polynomial ops
def padd(A, B, cb=1.0):
    out = defaultdict(float, A)
    for k, v in B.items(): out[k] += cb * v
    return {k: v for k, v in out.items() if abs(v) > 1e-300}

def pscale(A, c): return {k: c * v for k, v in A.items()}

def pmul(A, B):
    out = defaultdict(float)
    for (j1, k1, i1, s1), v1 in A.items():
        for (j2, k2, i2, s2), v2 in B.items():
            out[(j1 + j2, k1 + k2, i1 + i2, s1 + s2)] += v1 * v2
    return dict(out)

def Dx(A):
    out = defaultdict(float)
    for (j, k, i, s), v in A.items():
        if i: out[(j, k, i - 1, s)] += i * v
        if k: out[(j, k - 1, i, s - 1)] -= k * v          # dQ/dx = -(x^2-1)^-1
        if s: out[(j, k, i + 1, s - 1)] += 2 * s * v      # d(x^2-1)^s/dx = 2 s x (x^2-1)^(s-1)
    return dict(out)

def Dy(A):
    return {(j - 1, k, i, s): j * v for (j, k, i, s), v in A.items() if j}

X2M1 = {(0, 0, 0, 1): 1.0}
ONE = {(0, 0, 0, 0): 1.0}
ONEMY2 = {(0, 0, 0, 0): 1.0, (2, 0, 0, 0): -1.0}          # 1 - y^2
def lap(A): return padd(Dx(pmul(X2M1, Dx(A))), Dy(pmul(ONEMY2, Dy(A))))
def dot(A, B): return padd(pmul(X2M1, pmul(Dx(A), Dx(B))), pmul(ONEMY2, pmul(Dy(A), Dy(B))))

def normalize(A):
    """multiply by (x^2-1)^(-smin) and expand (x^2-1)^n -> pure monomials y^j Q^k x^i (s = 0)."""
    if not A: return {}, 0
    smin = min(k[3] for k in A)
    out = defaultdict(float)
    for (j, k, i, s), v in A.items():
        n = s - smin
        for t in range(n + 1):
            out[(j, k, i + 2 * t, 0)] += v * math.comb(n, t) * (-1) ** (n - t)
    return dict(out), -smin

# ------------------------------------------------------------------ linear functions
class LinF:
    def __init__(self, d=None): self.d = d or {}
    @staticmethod
    def const(A): return LinF({"": dict(A)})
    def __add__(self, o):
        out = dict(self.d)
        for n, A in o.d.items(): out[n] = padd(out.get(n, {}), A)
        return LinF(out)
    def __sub__(self, o): return self + o.scale(-1.0)
    def scale(self, c): return LinF({n: pscale(A, c) for n, A in self.d.items()})
    def __mul__(self, o):
        out = {}
        A0, B0 = self.d.get("", {}), o.d.get("", {})
        out[""] = pmul(A0, B0)
        for n, A in self.d.items():
            if n: out[n] = padd(out.get(n, {}), pmul(A, B0))
        for n, B in o.d.items():
            if n: out[n] = padd(out.get(n, {}), pmul(A0, B))
        return LinF(out)
    def apply(self, op): return LinF({n: op(A) for n, A in self.d.items()})
    def names(self): return [n for n in self.d if n]

# ------------------------------------------------------------------ Ernst solver
def decays(D, v, tol=1e-8):
    """The growing coefficients D @ v vanish: below tol absolutely, or relative to the terms that cancel in them,
    |D| @ |v|. The relative test is needed because the residual of the cancellation grows with the mode values (to q^8:
    up to 1e-1 for values of order ten and 1e3 for order one hundred, while staying below 2e-9 relative); the absolute one
    covers columns that are themselves at the rounding level. It detects an added growing solution once that reaches
    about 1e-8 to 1e-7 of |v|; it is not a tight bound on the function."""
    r = np.linalg.norm(D @ v)
    return r < tol or r < tol * np.linalg.norm(np.abs(D) @ np.abs(v))

class ErnstNum:
    def __init__(self, N):
        self.N = N
        self.U = {0: LinF.const({(0, 0, -1, 0): 1.0})}      # 1/x
        self.V = {}
        self.T0 = time.time()

    def source(self, n):
        """a^n coefficient of E = (xi xi* - 1) lap xi - 2 xi* (grad xi)^2, as (real, imag) LinF."""
        U = {k: self.U.get(k, LinF()) for k in range(n)}; V = {k: self.V.get(k, LinF()) for k in range(n)}
        def conv(A, B):
            out = {}
            for i, ai in A.items():
                for j, bj in B.items():
                    if i + j <= n: out[i + j] = out.get(i + j, LinF()) + ai * bj
            return out
        mod = conv(U, U); mod2 = conv(V, V)
        for k in mod2: mod[k] = mod.get(k, LinF()) + mod2[k]
        mod[0] = mod.get(0, LinF()) - LinF.const(ONE)
        lapU = {k: v.apply(lap) for k, v in U.items()}; lapV = {k: v.apply(lap) for k, v in V.items()}
        gR = {}; gI = {}
        # (grad xi)^2 with the linear layer: do it via explicit LinF arithmetic on gradients
        def dotL(P, Q_):
            out = {}
            P0, Q0 = P.d.get("", {}), Q_.d.get("", {})
            out[""] = dot(P0, Q0)
            for a, A in P.d.items():
                if a: out[a] = padd(out.get(a, {}), dot(A, Q0))
            for b, B in Q_.d.items():
                if b: out[b] = padd(out.get(b, {}), dot(P0, B))
            return LinF(out)
        for i in range(n):
            for j in range(n):
                if i + j <= n:
                    gR[i + j] = gR.get(i + j, LinF()) + dotL(U[i], U[j]) - dotL(V[i], V[j])
                    gI[i + j] = gI.get(i + j, LinF()) + dotL(U[i], V[j]).scale(2.0)
        t1R = conv(mod, lapU); t1I = conv(mod, lapV)
        Vm = {k: v.scale(-1.0) for k, v in V.items()}
        t2R = conv(U, gR); t2Ra = conv(Vm, gI); t2I = conv(U, gI); t2Ib = conv(Vm, gR)
        ER = t1R.get(n, LinF()) - (t2R.get(n, LinF()) - t2Ra.get(n, LinF())).scale(2.0)
        EI = t1I.get(n, LinF()) - (t2I.get(n, LinF()) + t2Ib.get(n, LinF())).scale(2.0)
        return ER, EI

    def L_op(self, h, l, part):
        xi0 = {(0, 0, -1, 0): 1.0}
        lap0 = lap(xi0); g0 = pmul(X2M1, pmul(Dx(xi0), Dx(xi0)))
        sgn = -1.0 if part == "re" else 1.0
        xi02m1 = padd(pmul(xi0, xi0), ONE, -1.0)
        t = pmul(xi02m1, padd(Dx(pmul(X2M1, Dx(h))), pscale(h, -l * (l + 1))))
        t = padd(t, pscale(pmul(xi0, pmul(X2M1, pmul(Dx(xi0), Dx(h)))), -4.0))
        t = padd(t, pscale(pmul(h, g0), 2.0 * sgn))
        if part == "re": t = padd(t, pscale(pmul(xi0, pmul(h, lap0)), 2.0))
        return t

    @staticmethod
    def legendre_project(A):
        """sparse in y -> {l: sparse (j=0)}  using y^j = sum_l b_{jl} P_l."""
        from numpy.polynomial import legendre as L
        out = {}
        byj = defaultdict(dict)
        for (j, k, i, s), v in A.items(): byj[j][(0, k, i, s)] = v
        for j, A_ in byj.items():
            c = L.poly2leg([0.0] * j + [1.0])
            for l, b in enumerate(c):
                if abs(b) > 1e-14: out[l] = padd(out.get(l, {}), pscale(A_, float(b)))
        return out

    def decaying_rows(self, basis, nz=12):
        """matrix of asymptotic coefficients (powers x^s, s >= 0) for each basis element Q^k x^i."""
        rows = {}
        qs = np.zeros(2 * nz + 3); 
        for kk in range(nz): qs[2 * kk + 1] = 1.0 / (2 * kk + 1)     # Q = sum z^(2k+1)/(2k+1), z = 1/x
        for col, (k, i) in enumerate(basis):
            # Q^k as series in z
            ser = np.zeros(2 * nz + 3); ser[0] = 1.0
            for _ in range(k): ser = np.convolve(ser, qs)[:2 * nz + 3]
            # times x^i = z^-i : power of z = p - i ; need coefficients with p - i <= 0
            for p, c in enumerate(ser):
                if abs(c) < 1e-300: continue
                zp = p - i
                if zp <= 0: rows.setdefault(zp, {})[col] = c
        return rows

    def solve_l(self, n, l, part, src):
        def tosparse_(vec, basis): return {(0, k, i, 0): float(v) for (k, i), v in zip(basis, vec) if abs(v) > 1e-14}
        """src: LinF (sparse with s exponents).  Returns LinF h(x) (y-independent) with possibly one new amplitude."""
        K = n; imin = -(2 * n + 4); imax = 2 * n + 3
        basis = [(k, i) for k in range(K + 1) for i in range(imin, imax + 1)]
        # operator columns
        cols = []
        for (k, i) in basis:
            A, _ = normalize(self.L_op({(0, k, i, 0): 1.0}, l, part))
            cols.append(A)
        # common (x^2-1) power: normalize each column/rhs separately then align by multiplying... simpler: all L_op
        # outputs have the same minimal s (-2) structurally; verify and use normalize with fixed power.
        def norm_fixed(A, p):
            out = defaultdict(float)
            for (j, k_, i_, s), v in A.items():
                nn = s + p; assert nn >= 0
                for t in range(nn + 1): out[(j, k_, i_ + 2 * t, 0)] += v * math.comb(nn, t) * (-1) ** (nn - t)
            return dict(out)
        P = 3
        cols = [norm_fixed(self.L_op({(0, k, i, 0): 1.0}, l, part), P) for (k, i) in basis]
        rhs = {nm: norm_fixed(A, P) for nm, A in src.d.items()}
        monos = sorted(set(itertools.chain(*[c.keys() for c in cols], *[r.keys() for r in rhs.values()])))
        midx = {m: r for r, m in enumerate(monos)}
        A = np.zeros((len(monos), len(basis)))
        for c_, col in enumerate(cols):
            for m, v in col.items(): A[midx[m], c_] = v
        # least squares with nullspace: SVD
        Um, S, Vt = np.linalg.svd(A, full_matrices=True)
        tol = S.max() * 1e-11; rank = int((S > tol).sum())
        null = Vt[rank:].T                                      # homogeneous solutions
        pinv = Vt[:rank].T @ np.diag(1.0 / S[:rank]) @ Um[:, :rank].T
        out = {}
        for nm, r in rhs.items():
            b = np.zeros(len(monos))
            for m, v in r.items(): b[midx[m]] = -v
            xsol = pinv @ b
            res = np.linalg.norm(A @ xsol - b)
            assert res < 1e-7 * max(1.0, np.linalg.norm(b)), f"order {n} {part} l={l} [{nm}]: residual {res}"
            out[nm] = xsol
        # decaying: restrict null space to decaying directions and make particular solutions decaying
        drows = self.decaying_rows(basis)
        D = np.zeros((len(drows), len(basis)))
        for r_, (zp, cols_) in enumerate(sorted(drows.items())):
            for c_, v in cols_.items(): D[r_, c_] = v
        amp_name = None; mode = None
        if null.shape[1]:
            Dn = D @ null
            # null directions with D Dn = 0 : decaying modes
            u2, s2, vt2 = np.linalg.svd(Dn, full_matrices=True)
            r2 = int((s2 > (s2.max() if s2.size else 0) * 1e-9).sum()) if s2.size else 0
            dec = null @ vt2[r2:].T                               # decaying null directions
            for nm in out:
                # add null-space combination to kill growing parts of the particular solution
                g = D @ out[nm]
                if np.linalg.norm(g) > 1e-10:
                    # cutoff as in the count r2 above: Dn has numerically zero singular values along the decaying
                    # directions, and without it lstsq would divide by them and add a rounding-sized multiple of the
                    # decaying solution (from q^5 on; at q^7, l=1 that redefines q)
                    coef, *_ = np.linalg.lstsq(Dn, -g, rcond=1e-9)
                    out[nm] = out[nm] + null @ coef
                    assert decays(D, out[nm]), f"order {n} {part} l={l}: cannot make decaying"
            if dec.shape[1] == 1:
                mode = dec[:, 0]
                mode = mode / self.asym_coeff(tosparse_(mode, basis), l + 1)      # canonical: coefficient of x^-(l+1) = 1
                amp_name = f"{'mq' if part=='re' else 'jc'}{n}_{l}"
            elif dec.shape[1] > 1:
                raise RuntimeError(f"order {n} {part} l={l}: {dec.shape[1]} decaying modes")
        else:
            for nm in out: assert decays(D, out[nm]), f"order {n} {part} l={l}: not decaying"
        def tosparse(vec): return {(0, k, i, 0): float(v) for (k, i), v in zip(basis, vec) if abs(v) > 1e-14}
        h = LinF({nm: tosparse(v) for nm, v in out.items()})
        if amp_name:
            if part == "im" and l == 1 and n == 1:
                h = h + LinF.const(pscale(tosparse(mode), -1.0))   # jc1_1 = -1 convention (v1 ~ -y/x^2)
            else:
                h = h + LinF({amp_name: tosparse(mode)})
        return h

    @staticmethod
    def asym_coeff(A, p, nz=14):
        """coefficient of x^-p at large x of a y-independent sparse A (s = 0)."""
        qs = np.zeros(2 * nz + 3)
        for kk in range(nz): qs[2 * kk + 1] = 1.0 / (2 * kk + 1)
        tot = 0.0
        for (j, k, i, s), v in A.items():
            assert s == 0
            ser = np.zeros(2 * nz + 3); ser[0] = 1.0
            for _ in range(k): ser = np.convolve(ser, qs)[:2 * nz + 3]
            zp = p + i
            if 0 <= zp < len(ser): tot += v * ser[zp]
        return tot

    def run(self, upto=None, values=None):
        """Solve orders 1..upto.  values: dict amplitude->float to substitute (from solved stages)."""
        upto = upto or self.N
        values = values or {}
        for n in range(1, upto + 1):
            ER, EI = self.source(n)
            def legP(l):
                from numpy.polynomial import legendre as L
                return {(j, 0, 0, 0): float(c) for j, c in enumerate(L.leg2poly([0.0] * l + [1.0])) if abs(c) > 1e-14}
            if n % 2 == 0:
                proj = {nm: self.legendre_project(A) for nm, A in ER.d.items()}
                tot = LinF()
                for l in range(0, n + 2, 2):
                    src = LinF({nm: p.get(l, {}) for nm, p in proj.items()})
                    h = self.solve_l(n, l, "re", src)
                    tot = tot + h * LinF.const(legP(l))
                self.U[n] = tot
            else:
                proj = {nm: self.legendre_project(A) for nm, A in EI.d.items()}
                tot = LinF()
                for l in range(1, n + 2, 2):
                    src = LinF({nm: p.get(l, {}) for nm, p in proj.items()})
                    h = self.solve_l(n, l, "im", src)
                    tot = tot + h * LinF.const(legP(l))
                self.V[n] = tot
            self.substitute(values)
            print(f"  ernst order {n} ({time.time()-self.T0:.1f}s): unknowns {sorted(set(itertools.chain(*[f.names() for f in list(self.U.values())+list(self.V.values())])))}", flush=True)

    def substitute(self, values):
        for d in (self.U, self.V):
            for k, f in d.items():
                for nm, val in values.items():
                    if nm in f.d:
                        f.d[""] = padd(f.d.get("", {}), pscale(f.d.pop(nm), val))

    def evaluate(self, n, x, y, which="U"):
        f = (self.U if which == "U" else self.V).get(n, LinF())
        Qv = 0.5 * math.log((x + 1) / (x - 1))
        out = {}
        for nm, A in f.d.items():
            out[nm] = sum(v * y**j * Qv**k * x**i * (x * x - 1)**s for (j, k, i, s), v in A.items())
        return out

if __name__ == "__main__":
    # Self-test against the stored exact exterior to q^8 (results/ernst_N8.pkl, from ernst2 / general.exterior_fw):
    #  Points are drawn in 1.2 <= x <= 3.2; the float coefficients lose accuracy at larger x (1e-2 at q^7 for 3.2<x<6).
    #  1. Kerr limit: with every free mode zero both codes give the Kerr series; compared directly, no fit.
    #  2. Reproduction: order by order we fit this module's own modes so that it reproduces the exact exterior with the
    #     junction's mode values (results/nummp_N8.pkl). The two codes fix the particular solution of each order
    #     differently (it is defined only up to the decaying homogeneous solutions), so the fitted values differ from the
    #     exact ones for l >= 2. The current dipoles jc{2m+1}_1 must come out zero: both codes impose jc{2m+1}_1 = 0,
    #     which defines q, and a nonzero fitted dipole would mean the two codes expand in different parameters.
    import io, os, sys, pickle, contextlib, sympy as sp
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    if N > 8: sys.exit("self-test compares with the stored q^8 exterior: N <= 8")
    RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    sol = {k: float(sp.Float(v)) for k, v in pickle.load(open(os.path.join(RES, 'nummp_N8.pkl'), 'rb')).items()}
    fe, we, modes, Ue, Ve = pickle.load(open(os.path.join(RES, 'ernst_N8.pkl'), 'rb'))
    xs, ys, Qs = sp.symbols('x y Q')
    def Qf(x): return 0.5*math.log((x + 1)/(x - 1))
    rng = np.random.default_rng(3)
    pts = [(1.2 + 2.0*rng.random(), -0.95 + 1.9*rng.random()) for _ in range(30)]
    def solve(n, vals):
        with contextlib.redirect_stdout(io.StringIO()):
            E = ErnstNum(n); E.run(values=vals)
        return E
    def exact(n, values):
        part, D = ("U", Ue) if n % 2 == 0 else ("V", Ve)
        return part, sp.lambdify((xs, ys, Qs), sp.sympify(D.get(n, 0)).subs({sp.Symbol(m): values.get(m, 0) for m in modes}), "math")
    ok = True
    E = solve(N, {m: 0.0 for m in modes})
    print("1. Kerr limit, max |float - exact| / max |exact| (pass: < 1e-6)")
    for n in range(1, N + 1):
        part, f = exact(n, {})
        d = max(abs(E.evaluate(n, x, y, part).get("", 0.0) - f(x, y, Qf(x))) for x, y in pts)
        rel = d / (max(abs(f(x, y, Qf(x))) for x, y in pts) or 1.0); ok &= rel < 1e-6
        print(f"   q^{n}: {rel:.1e}")
    print("2. reproduction of the exact exterior: misfit, and fitted current dipole (pass: |jc_1| < 1e-5)")
    vals = {}
    for n in range(1, N + 1):
        part, f = exact(n, sol)
        E = solve(n, vals); own = [m for m in modes if int(m[2:].split('_')[0]) == n]
        A, b, sc = [], [], []
        for x, y in pts:
            ev = E.evaluate(n, x, y, part); r = f(x, y, Qf(x))
            A.append([ev.get(m, 0.0) for m in own]); b.append(r - ev.get("", 0.0)); sc.append(abs(r))
        A, b = np.array(A).reshape(len(pts), len(own)), np.array(b)
        c = np.linalg.lstsq(A, b, rcond=None)[0] if own else np.zeros(0)
        vals.update(dict(zip(own, c)))
        dip = vals.get(f"jc{n}_1", 0.0) if n % 2 and n > 1 else None
        if dip is not None: ok &= abs(dip) < 1e-5
        print(f"   q^{n}: misfit {np.max(np.abs(A @ c - b))/max(sc):.1e}" + (f", jc{n}_1 = {dip:+.1e}" if dip is not None else ""))
    print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
