"""
Numerical perturbation theory for the rotating black shell.
Functions of y live on a Gauss-Legendre grid; (a, eps)-series with x = 5/4 + eps carry the exterior;
stage unknowns enter as a linear layer.  Sources: numeric tidal interior, AdS interior, and an exterior.

Production (run_order.py -> num_mp.SystemMP) uses from this module only the series and linear-layer classes LF and TS, the
constant YMAX_EQ, the tidal interiors TidalNum and TidalMP, and the System base class, of which SystemMP replaces __init__,
unknown_poly, stage and run; its exterior is the exact one of ernst2 / general.exterior_fw (num_mp.ExteriorSym).
LEGACY, not used in production: Exterior and System.__init__/stage/run, the earlier double-precision driver with the
float-coefficient exterior of num_ernst.ErnstNum (run as  python3 num_junction.py N). num_ernst is imported only there,
so production does not need it.
"""
import numpy as np, math, time, itertools, sys
import mpmath
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as sp
from numpy.polynomial import legendre as NL
import blackshell as B

LN3 = math.log(3.0)
EXTRA_EPS = 8
YMAX_EQ = 0.8

# ------------------------------------------------------------------ grid
class Grid:
    def __init__(self, D=24):
        self.D = D
        self.y, self.wq = NL.leggauss(D)
        # Vandermonde in Legendre basis for exact interpolation of polynomials of degree < D
        self.Vm = NL.legvander(self.y, D - 1)
        self.Vinv = np.linalg.inv(self.Vm)
    def coeffs(self, vals): return self.Vinv @ vals
    def deriv(self, vals): return NL.legval(self.y, NL.legder(self.coeffs(vals)))
    def integ_from_1(self, vals):
        c = NL.legint(self.coeffs(vals)); F = NL.legval(self.y, c); return F - NL.legval(1.0, c)
    def eval_at(self, vals, y0): return NL.legval(y0, self.coeffs(vals))

# ------------------------------------------------------------------ linear functions on the grid
class LF:
    __slots__ = ("c", "lin", "G")
    def __init__(self, G, c=None, lin=None):
        self.G = G; self.c = np.zeros(G.D) if c is None else np.asarray(c, float) * np.ones(G.D); self.lin = lin or {}
    def copy(self): return LF(self.G, self.c.copy(), {k: v.copy() for k, v in self.lin.items()})
    def __add__(self, o):
        if not isinstance(o, LF): return LF(self.G, self.c + o, dict(self.lin))
        lin = dict(self.lin)
        for k, v in o.lin.items(): lin[k] = lin[k] + v if k in lin else v.copy()
        return LF(self.G, self.c + o.c, lin)
    __radd__ = __add__
    def __neg__(self): return LF(self.G, -self.c, {k: -v for k, v in self.lin.items()})
    def __sub__(self, o): return self + (-o if isinstance(o, LF) else -o)
    def __rsub__(self, o): return (-self) + o
    def __mul__(self, o):
        if not isinstance(o, LF): return LF(self.G, self.c * o, {k: v * o for k, v in self.lin.items()})
        lin = {k: v * o.c for k, v in self.lin.items()}
        for k, v in o.lin.items(): lin[k] = lin[k] + self.c * v if k in lin else self.c * v
        return LF(self.G, self.c * o.c, lin)
    __rmul__ = __mul__
    def inv(self):
        ic = 1.0 / self.c
        return LF(self.G, ic, {k: -v * ic * ic for k, v in self.lin.items()})
    def __truediv__(self, o): return self * (o.inv() if isinstance(o, LF) else 1.0 / o)
    def __rtruediv__(self, o): return self.inv() * o
    def func(self, f, fp):
        """apply scalar function f with derivative fp (linear layer propagated)."""
        return LF(self.G, f(self.c), {k: v * fp(self.c) for k, v in self.lin.items()})
    def __pow__(self, r):
        if isinstance(r, int) and r >= 0:
            out = LF(self.G, 1.0); b = self
            for _ in range(r): out = out * b
            return out
        return self.func(lambda c: c**r, lambda c: r * c**(r - 1))
    def d_y(self):
        return LF(self.G, self.G.deriv(self.c), {k: self.G.deriv(v) for k, v in self.lin.items()})
    def integ_from_1(self):
        return LF(self.G, self.G.integ_from_1(self.c), {k: self.G.integ_from_1(v) for k, v in self.lin.items()})
    def is_zero(self): return not self.lin and not np.any(self.c)
    def subs(self, vals):
        c = self.c.copy(); lin = {}
        for k, v in self.lin.items():
            if k in vals: c = c + v * vals[k]
            else: lin[k] = v
        return LF(self.G, c, lin)

# ------------------------------------------------------------------ truncated (a, eps) series with LF coefficients
class TS:
    __slots__ = ("N", "t", "G")
    def __init__(self, G, N, t=None):
        self.G, self.N = G, N; self.t = {}
        if t:
            for k, v in t.items():
                if k[0] + 2 * k[1] <= N and not v.is_zero(): self.t[k] = v
    @classmethod
    def const(cls, G, N, c): return cls(G, N, {(0, 0): c if isinstance(c, LF) else LF(G, c)})
    @classmethod
    def var_a(cls, G, N): return cls(G, N, {(1, 0): LF(G, 1.0)})
    @classmethod
    def var_eps(cls, G, N): return cls(G, N, {(0, 1): LF(G, 1.0)})
    def coeff(self, i, j=0): return self.t.get((i, j), LF(self.G))
    def _lift(self, o): return o if isinstance(o, TS) else TS.const(self.G, self.N, o)
    def minweight(self): return min((i + 2 * j for (i, j) in self.t), default=self.N + 1)
    def __add__(self, o):
        o = self._lift(o); t = dict(self.t)
        for k, v in o.t.items(): t[k] = t[k] + v if k in t else v
        return TS(self.G, self.N, t)
    __radd__ = __add__
    def __neg__(self): return TS(self.G, self.N, {k: -v for k, v in self.t.items()})
    def __sub__(self, o): return self + (-self._lift(o))
    def __rsub__(self, o): return self._lift(o) + (-self)
    def __mul__(self, o):
        if not isinstance(o, TS): return TS(self.G, self.N, {k: v * o for k, v in self.t.items()})
        t = {}
        for (i1, j1), v1 in self.t.items():
            for (i2, j2), v2 in o.t.items():
                if i1 + i2 + 2 * (j1 + j2) <= self.N:
                    k = (i1 + i2, j1 + j2); p = v1 * v2
                    t[k] = t[k] + p if k in t else p
        return TS(self.G, self.N, t)
    __rmul__ = __mul__
    def __truediv__(self, o): return self * (o.inv() if isinstance(o, TS) else 1.0 / o)
    def __rtruediv__(self, o): return self.inv() * o
    def __pow__(self, r):
        if isinstance(r, int):
            if r < 0: return self.inv() ** (-r)
            out = TS.const(self.G, self.N, 1.0); b = self; n = r
            while n:
                if n & 1: out = out * b
                n >>= 1
                if n: b = b * b
            return out
        return self.powr(float(r))
    def _split(self):
        c0 = self.coeff(0, 0); rest = TS(self.G, self.N, {k: v for k, v in self.t.items() if k != (0, 0)}); return c0, rest
    def inv(self):
        c0, rest = self._split(); ic0 = c0.inv(); u = -(rest * ic0)
        res = TS.const(self.G, self.N, 1.0); term = TS.const(self.G, self.N, 1.0); w = u.minweight()
        for _ in range(self.N // max(w, 1) if u.t else 0):
            term = term * u
            if not term.t: break
            res = res + term
        return res * ic0
    def powr(self, r):
        c0, rest = self._split(); u = rest * c0.inv()
        res = TS.const(self.G, self.N, 1.0); term = TS.const(self.G, self.N, 1.0); w = u.minweight()
        for n in range(1, (self.N // max(w, 1) if u.t else 0) + 1):
            term = term * u * ((r - n + 1) / n)
            if not term.t: break
            res = res + term
        return res * (c0 ** r)
    def sqrt(self): return self.powr(0.5)
    def exp(self):
        c0, rest = self._split(); e0 = c0.func(np.exp, np.exp)
        res = TS.const(self.G, self.N, 1.0); term = TS.const(self.G, self.N, 1.0); w = rest.minweight()
        for n in range(1, (self.N // max(w, 1) if rest.t else 0) + 1):
            term = term * rest * (1.0 / n)
            if not term.t: break
            res = res + term
        return res * e0
    def log1p_series(self):
        """log of a series with constant term 1 (constant may be LF ~ 1)."""
        c0, rest = self._split(); l0 = c0.func(np.log, lambda c: 1.0 / c); u = rest * c0.inv()
        res = TS(self.G, self.N); term = TS.const(self.G, self.N, 1.0); w = u.minweight()
        for n in range(1, (self.N // max(w, 1) if u.t else 0) + 1):
            term = term * u
            if not term.t: break
            res = res + term * ((-1.0) ** (n + 1) / n)
        return res + TS.const(self.G, self.N, l0)
    def d_eps(self): return TS(self.G, self.N, {(i, j - 1): v * j for (i, j), v in self.t.items() if j > 0})
    def d_y(self): return TS(self.G, self.N, {k: v.d_y() for k, v in self.t.items()})
    def integ_from_1(self): return TS(self.G, self.N, {k: v.integ_from_1() for k, v in self.t.items()})
    def subs_eps(self, E):
        jmax = max((j for (_, j) in self.t), default=0); Ep = [TS.const(self.G, self.N, 1.0)]
        for _ in range(jmax): Ep.append(Ep[-1] * E)
        res = TS(self.G, self.N)
        for (i, j), v in self.t.items(): res = res + Ep[j] * TS(self.G, self.N, {(i, 0): v})
        return res
    def truncate(self, N): return TS(self.G, N, {k: v for k, v in self.t.items() if k[0] + 2 * k[1] <= N})
    def subs(self, vals): return TS(self.G, self.N, {k: v.subs(vals) for k, v in self.t.items()})

def ts_sqrt(x): return x.sqrt() if isinstance(x, TS) else np.sqrt(x)
LAMBDIFY_MODULES = [{"sqrt": ts_sqrt}, "numpy"]

# ------------------------------------------------------------------ exterior metric on the shell
def eps_series_monomial(k, i, s, Ne):
    """eps-series (array length Ne+1) of Q^k x^i (x^2-1)^s at x = 5/4 + eps, Q = ln3 + (1/2)(ln(1+4eps/9) - ln(1+4eps))."""
    def ln1p(c):  # series of ln(1 + c eps)
        return np.array([0.0] + [(-1) ** (n + 1) * c**n / n for n in range(1, Ne + 1)])
    def mul(p, q): return np.convolve(p, q)[:Ne + 1]
    def powi(p, n):
        out = np.zeros(Ne + 1); out[0] = 1.0
        for _ in range(n): out = mul(out, p)
        return out
    def inv(p):
        out = np.zeros(Ne + 1); out[0] = 1.0 / p[0]
        for m in range(1, Ne + 1): out[m] = -sum(p[j] * out[m - j] for j in range(1, m + 1)) / p[0]
        return out
    Q = 0.5 * (ln1p(4.0 / 9.0) - ln1p(4.0)); Q[0] += LN3
    x = np.zeros(Ne + 1); x[0] = 1.25; x[1] = 1.0
    x2m1 = np.zeros(Ne + 1); x2m1[0] = 9.0 / 16.0; x2m1[1] = 2.5; x2m1[2] = 1.0
    res = powi(Q, k)
    res = mul(res, powi(x, i) if i >= 0 else powi(inv(x), -i))
    res = mul(res, powi(x2m1, s) if s >= 0 else powi(inv(x2m1), -s))
    return res

def linf_to_ts(G, N, Nm, f, order):
    """LinF (sparse in y,Q,x,(x^2-1)) at a-order `order` -> TS (a, eps) with Ne = (Nm - order)//2 eps terms."""
    Ne = (Nm - order) // 2
    out = TS(G, Nm)
    cache = {}
    for nm, A in f.d.items():
        acc = np.zeros((Ne + 1, G.D))
        for (j, k, i, s), v in A.items():
            key = (k, i, s)
            if key not in cache: cache[key] = eps_series_monomial(k, i, s, Ne)
            acc += v * np.outer(cache[key], G.y ** j)
        for je in range(Ne + 1):
            if np.any(acc[je]):
                lf = LF(G, acc[je]) if nm == "" else LF(G, 0.0, {nm: acc[je]})
                out = out + TS(G, Nm, {(order, je): lf})
    return out

class Exterior:
    """LEGACY cross-check, not used in production: the exterior from the float-coefficient solver num_ernst.ErnstNum."""
    def __init__(self, G, N):
        from num_ernst import ErnstNum                         # imported here so that production does not depend on it
        self.G, self.N = G, N; self.Nm = N + 4
        self.E = ErnstNum(N)
    def build(self, upto):
        """metric functions f, omega, G=e^{2gamma}(x^2-y^2) as TS (a,eps) to a-order `upto`."""
        G = self.G; Nm = self.N + EXTRA_EPS                   # extra eps orders: omega needs one eps-derivative, gamma two
        U = TS(G, Nm); V = TS(G, Nm)
        for n in range(0, upto + 1):
            if n in self.E.U: U = U + linf_to_ts(G, self.N, Nm, self.E.U[n], n)
            if n in self.E.V: V = V + linf_to_ts(G, self.N, Nm, self.E.V[n], n)
        one = TS.const(G, Nm, 1.0)
        den = ((one + U) * (one + U) + V * V).inv()
        f = ((one - U) * (one + U) - V * V) * den
        Om = (V * (-2.0)) * den
        eps = TS.var_eps(G, Nm); x = eps + 1.25
        f2i = (f * f).inv()
        wy = (x * x - 1.0) * Om.d_eps() * f2i
        w = wy.integ_from_1()
        Nm = self.Nm; f = f.truncate(Nm); w = w.truncate(Nm); x = x.truncate(Nm)
        # gamma_y from the Weyl equations (sympy formula from blackshell), evaluated on TS objects
        gy = B.BlackShell._gamma_y_formula()
        fn = sp.lambdify([sp.Symbol(n) for n in ("f", "fx", "fy", "w", "wx", "wy", "x", "Y", "sg")], gy, modules=LAMBDIFY_MODULES)
        yts = TS.const(G, Nm, LF(G, G.y)); sg = TS.const(G, Nm, 1.0)
        gamma_y = fn(f, f.d_eps(), f.d_y(), w, w.d_eps(), w.d_y(), x, yts, sg)
        Nm2 = self.N + 2
        gamma_y = gamma_y.truncate(Nm2); x = x.truncate(Nm2); f = f.truncate(Nm2); w = w.truncate(Nm2); yts = yts.truncate(Nm2)
        P = gamma_y - yts * (x * x - yts * yts).inv()            # smooth on the grid
        Gam = P.integ_from_1()
        Gxy = (x * x - 1.0) * (Gam * 2.0).exp()
        return f, w, Gxy, x, sg.truncate(Nm2)

# ------------------------------------------------------------------ interiors
class TidalNum:
    """regular flat interior with tidal multipoles: polynomials in (R, z) with linear amplitude layer (sympy-free)."""
    def __init__(self, N):
        self.N = N; self.f = {0: {"": {(0, 0): 1.0}}}; self.w = {}; self.T0 = time.time(); self.ranks = {}
    # polynomials in (R, z): dict {(i, j): coeff}; linear layer: dict name -> poly
    @staticmethod
    def padd(A, B, cb=1.0):
        out = dict(A)
        for k, v in B.items(): out[k] = out.get(k, 0.0) + cb * v
        return {k: v for k, v in out.items() if abs(v) > 1e-300}
    @staticmethod
    def pmul(A, B):
        out = {}
        for (i1, j1), v1 in A.items():
            for (i2, j2), v2 in B.items(): out[(i1 + i2, j1 + j2)] = out.get((i1 + i2, j1 + j2), 0.0) + v1 * v2
        return out
    @staticmethod
    def dR(A): return {(i - 1, j): i * v for (i, j), v in A.items() if i}
    @staticmethod
    def dz(A): return {(i, j - 1): j * v for (i, j), v in A.items() if j}
    def lmul(self, A, B):   # linear layers
        out = {"": self.pmul(A.get("", {}), B.get("", {}))}
        for n, P in A.items():
            if n: out[n] = self.padd(out.get(n, {}), self.pmul(P, B.get("", {})))
        for n, P in B.items():
            if n: out[n] = self.padd(out.get(n, {}), self.pmul(A.get("", {}), P))
        return out
    def ladd(self, A, B, cb=1.0):
        out = dict(A)
        for n, P in B.items(): out[n] = self.padd(out.get(n, {}), P, cb)
        return out
    def lapply(self, A, op): return {n: op(P) for n, P in A.items()}
    def harmonic(self, deg, op, kind):
        """the regular homogeneous solution of degree deg (null vector of op on the degree-deg monomials), double precision"""
        monos = [(i, deg - 2 * i) for i in range(deg // 2 + 1)]
        cols = [op({m: 1.0}) for m in monos]
        keys = sorted(set(itertools.chain(*[c.keys() for c in cols])))
        A = np.array([[c.get(k, 0.0) for c in cols] for k in keys]) if keys else np.zeros((0, len(monos)))
        if keys:
            u, s, vt = np.linalg.svd(A); null = vt[int((s > 1e-9 * s.max()).sum()):]
            v = null[0]
        else: v = np.array([1.0])
        v = v / v[0] if abs(v[0]) > 1e-12 else v / np.abs(v).max()
        return {m: float(c) for m, c in zip(monos, v) if abs(c) > 1e-14}
    def particular(self, n, A, src, keys, monos):
        """minimum-norm particular solutions op[P] = -src (numpy pseudo-inverse, cut-offs 1e-11 / 1e-14); records the rank"""
        A = np.array(A)
        u, s, vt = np.linalg.svd(A, full_matrices=True); rank = int((s > 1e-11 * s.max()).sum()); self.ranks[n] = (rank, A.shape)
        pinv = vt[:rank].T @ np.diag(1 / s[:rank]) @ u[:, :rank].T
        sol = {}
        for nm, P in src.items():
            b = np.array([-P.get(k, 0.0) for k in keys]); xsol = pinv @ b
            assert np.linalg.norm(A @ xsol - b) < 1e-8 * max(1, np.linalg.norm(b)), f"tidal order {n}: no particular solution"
            sol[nm] = {m: float(c) for m, c in zip(monos, xsol) if abs(c) > 1e-14}
        return sol
    def run(self, upto, values=None):
        values = values or {}
        R = {(1, 0): 1.0}
        lap = lambda P: self.padd(self.padd(self.pmul({(1, 0): 4.0}, self.dR(self.dR(P))), {k: 4 * v for k, v in self.dR(P).items()}), self.dz(self.dz(P)))
        lap5 = lambda P: self.padd(self.padd(self.pmul({(1, 0): 4.0}, self.dR(self.dR(P))), {k: 8 * v for k, v in self.dR(P).items()}), self.dz(self.dz(P)))
        for n in range(len(self.f) + len(self.w), upto + 1):
            dmax = 2 * n + 2
            monos = [(i, j) for i in range(dmax // 2 + 1) for j in range(0, dmax - 2 * i + 1, 2)]
            fs = {k: self.f[k] for k in self.f}; ws = {k: self.w[k] for k in self.w}
            def conv(A, B, deg):
                out = {}
                for i, ai in A.items():
                    for j, bj in B.items():
                        if i + j <= deg: out[i + j] = self.ladd(out.get(i + j, {}), self.lmul(ai, bj))
                return out
            if n % 2 == 1:
                F2 = conv(fs, fs, n)
                T = {k: self.ladd(wv, self.lapply(wv, lambda P: self.pmul(R, self.dR(P)))) for k, wv in ws.items()}
                src = {}
                for i_, fi in F2.items():
                    for j_ in ws:
                        if i_ + j_ == n:
                            t1 = self.lapply(self.lmul(fi, T[j_]), lambda P: {k: 4 * v for k, v in self.dR(P).items()})
                            t2 = self.lapply(self.lmul(fi, self.lapply(ws[j_], self.dz)), self.dz)
                            src = self.ladd(src, self.ladd(t1, t2))
                op = lambda P: self.padd({k: 4 * v for k, v in self.dR(self.padd(P, self.pmul(R, self.dR(P)))).items()}, self.dz(self.dz(P)))
                hom_op = lap5; hkind = "lap5"; tag = "w"; Lh = (n - 1) // 2
            else:
                fR = {k: self.lapply(fv, self.dR) for k, fv in fs.items()}; fz = {k: self.lapply(fv, self.dz) for k, fv in fs.items()}
                T = {k: self.ladd(wv, self.lapply(wv, lambda P: self.pmul(R, self.dR(P)))) for k, wv in ws.items()}
                wz = {k: self.lapply(wv, self.dz) for k, wv in ws.items()}
                gw = {}
                for i_ in ws:
                    for j_ in ws:
                        if i_ + j_ <= n:
                            g = self.ladd(self.lapply(self.lmul(T[i_], T[j_]), lambda P: {k: 4 * v for k, v in P.items()}), self.lapply(self.lmul(wz[i_], wz[j_]), lambda P: self.pmul(R, P)))
                            gw[i_ + j_] = self.ladd(gw.get(i_ + j_, {}), g)
                f2 = conv(fs, fs, n); f4 = conv(f2, f2, n)
                src = {}
                for i_ in fs:
                    for j_ in fs:
                        if i_ + j_ == n and i_ >= 1 and j_ >= 1:
                            src = self.ladd(src, self.lmul(fs[i_], self.lapply(fs[j_], lap)))
                            src = self.ladd(src, self.ladd(self.lapply(self.lmul(fR[i_], fR[j_]), lambda P: self.pmul({(1, 0): 4.0}, P)), self.lmul(fz[i_], fz[j_])), -1.0)
                for i_, g4 in f4.items():
                    for j_, gg in gw.items():
                        if i_ + j_ == n: src = self.ladd(src, self.lmul(g4, gg))
                op = lap; hom_op = lap; hkind = "lap"; tag = "c"; Lh = n // 2
            # solve op[P] = -src for each layer
            cols = [op({m: 1.0}) for m in monos]
            keys = sorted(set(itertools.chain(*[c.keys() for c in cols], *[P.keys() for P in src.values()])))
            sol = self.particular(n, [[c.get(k, 0.0) for c in cols] for k in keys], src, keys, monos)
            if n % 2 == 0:
                for nm in sol: sol[nm].pop((0, 0), None)
            hom = {}
            for l in range(1, Lh + 1): hom[f"{tag}{n}_{2*l}"] = self.harmonic(2 * l, hom_op, hkind)
            res = self.ladd(sol, hom)
            # substitute known values
            for nm, val in values.items():
                if nm in res: res[""] = self.padd(res.get("", {}), res.pop(nm), val)
            (self.w if n % 2 == 1 else self.f)[n] = res
    num = staticmethod(float)     # number type of substituted amplitude values (TidalMP: mpf, full precision)
    def substitute(self, values):
        for d in (self.f, self.w):
            for n in d:
                for nm, val in values.items():
                    if nm in d[n]: d[n][""] = self.padd(d[n].get("", {}), d[n].pop(nm), self.num(val))
    def gamma(self, upto):
        """gamma_R = (4R f_R^2 - f_z^2)/(8 f^2) - f^2 (4R om_R^2 - om_z^2)/(8R);  returns dict order -> layered poly."""
        R = {(1, 0): 1.0}
        fd = {k: v for k, v in self.f.items() if k <= upto}; od = {k: self.lapply(v, lambda P: self.pmul(R, P)) for k, v in self.w.items() if k <= upto}
        def conv(A, B):
            out = {}
            for i, ai in A.items():
                for j, bj in B.items():
                    if i + j <= upto: out[i + j] = self.ladd(out.get(i + j, {}), self.lmul(ai, bj))
            return out
        f2 = conv(fd, fd)
        # 1/f^2 as series: f2 = 1 + ...; inverse by recursion
        if2 = {0: {"": {(0, 0): 1.0}}}
        for k in range(1, upto + 1):
            acc = {}
            for j in range(1, k + 1):
                if j in f2: acc = self.ladd(acc, self.lmul(f2[j], if2[k - j]))
            if2[k] = {n: {m: -v for m, v in P.items()} for n, P in acc.items()}
        fR = {k: self.lapply(v, self.dR) for k, v in fd.items()}; fz = {k: self.lapply(v, self.dz) for k, v in fd.items()}
        oR = {k: self.lapply(v, self.dR) for k, v in od.items()}; oz = {k: self.lapply(v, self.dz) for k, v in od.items()}
        t1 = conv({k: self.lapply(v, lambda P: self.pmul({(1, 0): 4.0}, P)) for k, v in conv(fR, fR).items()}, {0: {"": {(0, 0): 1.0}}})
        t1 = {k: self.ladd(t1.get(k, {}), conv(fz, fz).get(k, {}), -1.0) for k in set(t1) | set(conv(fz, fz))}
        t2 = conv({k: self.lapply(v, lambda P: self.pmul({(1, 0): 4.0}, P)) for k, v in conv(oR, oR).items()}, {0: {"": {(0, 0): 1.0}}})
        t2 = {k: self.ladd(t2.get(k, {}), conv(oz, oz).get(k, {}), -1.0) for k in set(t2) | set(conv(oz, oz))}
        A1 = conv(t1, if2); A2 = conv(f2, t2)
        gR = {}
        for k in set(A1) | set(A2):
            e2 = {n: {(i - 1, j): v / 8.0 for (i, j), v in P.items() if i >= 1} for n, P in A2.get(k, {}).items()}
            for n, P in A2.get(k, {}).items():
                assert all(i >= 1 for (i, j) in P), "omega term not divisible by R"
            gR[k] = self.ladd({n: {m: v / 8.0 for m, v in P.items()} for n, P in A1.get(k, {}).items()}, e2, -1.0)
        gam = {k: {n: {(i + 1, j): v / (i + 1) for (i, j), v in P.items()} for n, P in L.items()} for k, L in gR.items()}
        return gam

class TidalMP(TidalNum):
    """TidalNum at working precision (mpmath, mp.dps digits): exact rational harmonic polynomials, minimum-norm particular
    solutions from an mpmath SVD (the same choice as TidalNum's numpy pseudo-inverse), substituted amplitudes kept at full
    precision.  cut: coefficients of the particular solutions with |c| <= 10^(-dps+cut) are dropped (None: keep all)."""
    num = staticmethod(mpmath.mpf)
    def __init__(self, N, cut=8):
        super().__init__(N); self.f = {0: {"": {(0, 0): mpmath.mpf(1)}}}; self.cut = cut
        self._pinv = {}; self._harm = {}; self.solve_res = []
    def harmonic(self, deg, op, kind):
        if (deg, kind) in self._harm: return self._harm[(deg, kind)]
        monos = [(i, deg - 2 * i) for i in range(deg // 2 + 1)]
        cols = [op({m: 1.0}) for m in monos]
        keys = sorted(set(itertools.chain(*[c.keys() for c in cols])))
        if not keys: out = {monos[0]: mpmath.mpf(1)}
        else:
            assert all(float(c.get(k, 0)) == round(float(c.get(k, 0))) for c in cols for k in keys)   # integer operator
            A = sp.Matrix([[sp.Integer(int(round(float(c.get(k, 0))))) for c in cols] for k in keys])
            ns = A.nullspace(); assert len(ns) == 1, f"harmonic deg {deg}: null space dim {len(ns)}"
            v = ns[0]; v = v / v[0] if v[0] != 0 else v / max(abs(x) for x in v)
            out = {m: mpmath.mpf(int(sp.Rational(c).p)) / int(sp.Rational(c).q) for m, c in zip(monos, v) if c != 0}
        self._harm[(deg, kind)] = out; return out
    def particular(self, n, A, src, keys, monos):
        mpf = mpmath.mpf; key = (n, tuple(keys))
        Am = mpmath.matrix([[mpf(x) for x in row] for row in A])
        if key not in self._pinv:
            U, S, V = mpmath.svd_r(Am)
            cut = max(S) * mpf(10)**(-mpmath.mp.dps + 10); r = sum(1 for s_ in S if s_ > cut)
            P = mpmath.matrix(Am.cols, Am.rows)
            for k in range(r):
                for i in range(Am.cols):
                    vik = V[k, i] / S[k]
                    for j in range(Am.rows): P[i, j] += vik * U[j, k]
            self._pinv[key] = P; self.ranks[n] = (r, (Am.rows, Am.cols))
        P = self._pinv[key]; tiny = mpf(10)**(-mpmath.mp.dps + self.cut) if self.cut is not None else mpf(0)
        sol = {}
        for nm, Q in src.items():
            b = mpmath.matrix([-mpf(Q.get(k, 0)) for k in keys]); xsol = P * b
            res = mpmath.norm(Am * xsol - b) / max(mpf(1), mpmath.norm(b)); self.solve_res.append((n, nm, res))
            assert res < mpf(10)**(-mpmath.mp.dps + 15), f"tidal order {n}: no particular solution ({res})"
            sol[nm] = {m: xsol[q] for q, m in enumerate(monos) if abs(xsol[q]) > tiny}
        return sol

def poly_eval_ts(G, N, layered, r, yt, order):
    """layered poly in (R, z) at order `order` -> TS, with R = r^2(1-yt^2), z = r yt (r, yt TS objects)."""
    Rts = r * r * (1.0 - yt * yt); zts = r * yt
    out = TS(G, N)
    Rp = {0: TS.const(G, N, 1.0)}; zp = {0: TS.const(G, N, 1.0)}
    for nm, P in layered.items():
        for (i, j), v in P.items():
            for q in range(1, i + 1):
                if q not in Rp: Rp[q] = Rp[q - 1] * Rts
            for q in range(1, j + 1):
                if q not in zp: zp[q] = zp[q - 1] * zts
            term = Rp[i] * zp[j]
            coef = LF(G, v) if nm == "" else LF(G, 0.0, {nm: v * np.ones(G.D)})
            out = out + term * TS.const(G, N, coef) * TS(G, N, {(order, 0): LF(G, 1.0)})
    return out

# ------------------------------------------------------------------ the junction system
class System:
    """Base class of the production solver num_mp.SystemMP, which replaces __init__, stage and run. Used directly, with
    the float exterior of Exterior, it is the LEGACY double-precision driver (python3 num_junction.py N), not used in
    production."""
    def __init__(self, N, D=24, kval=1e6):
        self.N, self.G, self.kval = N, Grid(D), kval
        self.ext = Exterior(self.G, N); self.tid = TidalNum(N)
        self.values = {}
        self.T0 = time.time()
        Kf, hf, S = B.exterior_formulas()
        self.KoutF = [[sp.lambdify([S[n] for n in ("f", "fx", "fy", "w", "wx", "wy", "G", "Gx", "Gy", "x", "Y", "sg", "Xp", "Xpp")], Kf[i, j], modules=LAMBDIFY_MODULES) for j in range(3)] for i in range(3)]
        self.houtF = [[sp.lambdify([S[n] for n in ("f", "fx", "fy", "w", "wx", "wy", "G", "Gx", "Gy", "x", "Y", "sg", "Xp", "Xpp")], hf[i, j], modules=LAMBDIFY_MODULES) for j in range(3)] for i in range(3)]
        Ki, hi, S2 = B.interior_formulas()
        self.KadsF = [[sp.lambdify([S2[n] for n in ("r", "yt", "kk", "A", "Om", "Rp", "Rpp", "Yp", "Ypp")], Ki[i, j], modules=LAMBDIFY_MODULES) for j in range(3)] for i in range(3)]
        self.hadsF = [[sp.lambdify([S2[n] for n in ("r", "yt", "kk", "A", "Om", "Rp", "Rpp", "Yp", "Ypp")], hi[i, j], modules=LAMBDIFY_MODULES) for j in range(3)] for i in range(3)]
        from tidal import interior_weyl_formulas
        Kt, ht, S3 = interior_weyl_formulas()
        names3 = ("f", "fr", "fy", "w", "wr", "wy", "G", "Gr", "Gy", "r", "yt", "A", "Om", "Rp", "Rpp", "Yp", "Ypp")
        self.KtidF = [[sp.lambdify([S3[n] for n in names3], Kt[i, j], modules=LAMBDIFY_MODULES) for j in range(3)] for i in range(3)]
        self.htidF = [[sp.lambdify([S3[n] for n in names3], ht[i, j], modules=LAMBDIFY_MODULES) for j in range(3)] for i in range(3)]

    def unknown_poly(self, prefix, m, count, even=True, factor=None):
        """sum_n u_{m,n} y^{2n}  (or y(1-y^2) y^{2n}) as LF with linear layer."""
        G = self.G; lin = {}
        for n in range(count):
            base = G.y ** (2 * n)
            if factor is not None: base = base * factor
            lin[f"{prefix}{m}_{n}"] = base
        return LF(G, 0.0, lin)

    def stage(self, m):
        G, N = self.G, self.N
        Nst = min(2 * m + 1, N)                   # orders available at this stage
        Nser = Nst
        # --- exterior to order Nst with stage unknowns linear
        self.ext.E.run(upto=Nst, values=self.values)
        f, w, Gxy, x, sg = self.ext.build(Nst)
        f = f.subs(self.values); w = w.subs(self.values); Gxy = Gxy.subs(self.values)
        # --- shell shape
        X = TS(G, Nser)
        for mm in range(1, m + 1):
            lf = self.unknown_poly("xs", mm, mm + 1).subs(self.values)
            X = X + TS(G, Nser, {(2 * mm, 0): lf})
        yts = TS.const(G, Nser, LF(G, G.y))
        Xm = X.truncate(N + 2)
        on = lambda s: s.subs_eps(Xm).truncate(Nser)
        args = (on(f), on(f.d_eps()), on(f.d_y()), on(w), on(w.d_eps()), on(w.d_y()), on(Gxy), on(Gxy.d_eps()), on(Gxy.d_y()), on(x), yts, TS.const(G, Nser, 1.0), X.d_y(), X.d_y().d_y())
        Kout = [[self.KoutF[i][j](*args) for j in range(3)] for i in range(3)]
        hout = [[self.houtF[i][j](*args) for j in range(3)] for i in range(3)]
        # --- AdS interior embedding
        def embedding(pr, pd, pA, pO, A0):
            Rs = TS.const(G, Nser, 2.25); Ys = yts; As = TS.const(G, Nser, A0); Om = TS(G, Nser)
            for mm in range(1, m + 1):
                Rs = Rs + TS(G, Nser, {(2 * mm, 0): self.unknown_poly(pr, mm, mm + 1).subs(self.values)})
                Ys = Ys + TS(G, Nser, {(2 * mm, 0): self.unknown_poly(pd, mm, mm, factor=G.y * (1 - G.y**2)).subs(self.values)})
                As = As + TS(G, Nser, {(2 * mm, 0): LF(G, 0.0, {f"{pA}{mm}": np.ones(G.D)}).subs(self.values)})
            for mm in range(0, m + 1):
                Om = Om + TS(G, Nser, {(2 * mm + 1, 0): LF(G, 0.0, {f"{pO}{2*mm+1}": np.ones(G.D)}).subs(self.values)})
            return Rs, Ys, As, Om
        # AdS interior in the k -> infinity limit: A = At/k with At finite;  h_tt = -At^2 R^2 + Om^2 R^2 (1-Y^2),
        # h_tphi = Om R^2 (1-Y^2), h_phiphi = R^2 (1-Y^2), h_yy = R^2 Y'^2/(1-Y^2)   (K_AdS -> k h, not needed)
        Rs, Ys, As, Om = embedding("rA", "dA", "AA", "OmA", 4.0 / 27.0)
        R2 = Rs * Rs; s2 = 1.0 - Ys * Ys; Yp = Ys.d_y()
        hads = [[None] * 3 for _ in range(3)]
        hads[0][0] = -(As * As) * R2 + Om * Om * R2 * s2
        hads[0][2] = hads[2][0] = Om * R2 * s2
        hads[2][2] = R2 * s2
        hads[1][1] = R2 * Yp * Yp * s2.inv()
        # --- tidal flat interior
        self.tid.run(Nst, values=self.values)
        Rs2, Ys2, As2, Om2 = embedding("rF", "dF", "AF", "OmF", 1.0 / 3)
        gam = self.tid.gamma(Nst)
        fi = TS(G, Nser); wi = TS(G, Nser); gi = TS(G, Nser)
        for n in range(0, Nst + 1):
            if n in self.tid.f: fi = fi + poly_eval_ts(G, Nser, self.tid.f[n], Rs2, Ys2, n)
            if n in self.tid.w: wi = wi + poly_eval_ts(G, Nser, {nm: self.tid.pmul({(1, 0): 1.0}, P) for nm, P in self.tid.w[n].items()}, Rs2, Ys2, n)
            if n in gam: gi = gi + poly_eval_ts(G, Nser, gam[n], Rs2, Ys2, n)
        # derivatives w.r.t. r and yt: build from the polynomials' derivatives
        def dpoly(layered, which):
            return {nm: (self.tid.dR(P) if which == "R" else self.tid.dz(P)) for nm, P in layered.items()}
        def eval_derivs(polys_by_order, factorR=False):
            fr_ = TS(G, Nser); fy_ = TS(G, Nser)
            for n, L in polys_by_order.items():
                if factorR: L = {nm: self.tid.pmul({(1, 0): 1.0}, P) for nm, P in L.items()}
                PR = dpoly(L, "R"); Pz = dpoly(L, "z")
                # dF/dr = F_R * 2 r (1-yt^2) + F_z * yt ;  dF/dyt = F_R * (-2 r^2 yt) + F_z * r
                tR = poly_eval_ts(G, Nser, PR, Rs2, Ys2, n); tz = poly_eval_ts(G, Nser, Pz, Rs2, Ys2, n)
                fr_ = fr_ + tR * (Rs2 * (1.0 - Ys2 * Ys2) * 2.0) + tz * Ys2
                fy_ = fy_ + tR * (Rs2 * Rs2 * Ys2 * (-2.0)) + tz * Rs2
            return fr_, fy_
        fir, fiy = eval_derivs({n: self.tid.f[n] for n in self.tid.f if n <= Nst})
        wir, wiy = eval_derivs({n: self.tid.w[n] for n in self.tid.w if n <= Nst}, factorR=True)
        gir, giy = eval_derivs({n: gam[n] for n in gam})
        Gi = (gi * 2.0).exp(); Gir = Gi * gir * 2.0; Giy = Gi * giy * 2.0
        argsT = (fi, fir, fiy, wi, wir, wiy, Gi, Gir, Giy, Rs2, Ys2, As2, Om2, Rs2.d_y(), Rs2.d_y().d_y(), Ys2.d_y(), Ys2.d_y().d_y())
        Ktid = [[self.KtidF[i][j](*argsT) for j in range(3)] for i in range(3)]
        htid = [[self.htidF[i][j](*argsT) for j in range(3)] for i in range(3)]
        # --- equations
        h = hout; det = h[0][0] * h[2][2] - h[0][2] * h[0][2]; idet = det.inv()
        hinv = {(0, 0): h[2][2] * idet, (2, 2): h[0][0] * idet, (0, 2): -h[0][2] * idet, (1, 1): h[1][1].inv()}
        hinv[(2, 0)] = hinv[(0, 2)]
        trd = TS(G, Nser)
        for (i, j), v in hinv.items(): trd = trd + v * (Kout[i][j] - Ktid[i][j])
        eqs = []
        for (i, j) in ((0, 0), (0, 2), (2, 2), (1, 1)):
            eqs.append((f"ads_h{i}{j}", hout[i][j] - hads[i][j])); eqs.append((f"tid_h{i}{j}", hout[i][j] - htid[i][j]))
        eqs.append(("trK", trd))
        rows = []; names = set(); self._rows = []
        for lab, e in eqs:
            for order in (2 * m, 2 * m + 1):
                if order > N: continue
                lf = e.coeff(order, 0)
                if lf.is_zero(): continue
                rows.append(lf); names |= set(lf.lin); self._rows.append((lab, order, lf))
        names = sorted(names)
        # spin convention: jc{2m+1}_1 = 0
        A = []; b = []
        sel = np.abs(G.y) <= YMAX_EQ                      # rows near the poles are polluted by (1-y^2)^-k factors
        for lf in rows:
            scale = max(np.abs(lf.c[sel]).max(), max((np.abs(v[sel]).max() for v in lf.lin.values()), default=0.0))
            if scale < 1e-9: continue                      # identically satisfied up to round-off
            A.append(np.array([lf.lin.get(nm, np.zeros(G.D))[sel] / scale for nm in names]).T); b.append(-lf.c[sel] / scale)
        A = np.vstack(A); b = np.concatenate(b)
        conv = f"jc{2*m+1}_1"
        if conv in names:
            row = np.zeros(len(names)); row[names.index(conv)] = 1.0; A = np.vstack([A, row]); b = np.append(b, 0.0)
        cs_ = np.linalg.norm(A, axis=0); cs_[cs_ == 0] = 1.0; A = A / cs_          # column scaling
        u, s, vt = np.linalg.svd(A, full_matrices=False); rank = int((s > 1e-10 * s.max()).sum())
        xsol = (vt[:rank].T @ ((u[:, :rank].T @ b) / s[:rank])) / cs_
        res = np.linalg.norm(A @ (xsol * cs_) - b) / max(np.linalg.norm(b), 1e-300)
        free = [names[i] for i in range(len(names)) if np.abs(vt[rank:, i]).max() > 1e-6] if rank < len(names) else []
        print(f"stage {m}: {A.shape[0]} eqs, {len(names)} unknowns, rank {rank}, cond {s[0]/s[rank-1]:.1e}, rel. residual {res:.1e}  free: {free}  ({time.time()-self.T0:.1f}s)", flush=True)
        vals = {nm: float(v) for nm, v in zip(names, xsol)}
        self.values.update(vals)
        self.ext.E.substitute(vals); self.tid.substitute(vals)
        return res

    def residuals(self, vals):
        out = {}
        for lab, order, lf in self._rows:
            r = lf.subs(vals)
            assert not r.lin, f"unsubstituted {list(r.lin)}"
            sel = np.abs(self.G.y) <= YMAX_EQ
            scale = max(np.abs(lf.c[sel]).max(), max((np.abs(v[sel]).max() for v in lf.lin.values()), default=0.0), 1e-300)
            out[(lab, order)] = np.abs(r.c[sel]).max() / scale
        return out

    def run(self):
        for m in range(0, self.N // 2 + 1): self.stage(m)
        return self.values

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    S = System(N)
    vals = S.run()
    for k in sorted(vals):
        if k.startswith(("xs", "mq", "jc", "c", "w")): print(f"  {k:8s} = {vals[k]:+.8f}")
