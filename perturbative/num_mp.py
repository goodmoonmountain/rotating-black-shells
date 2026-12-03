"""
High-precision version of num_junction: mpmath arithmetic (dps digits) on the grid,
exterior taken from the exact symbolic Ernst solution (ernst2 / general.exterior_fw pickles).
"""
import sys, os, math, time, pickle, itertools
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mpmath, sympy as sp
from numpy.polynomial import legendre as NL
import num_junction as NJ
import blackshell as B

mp = mpmath.mp
def set_prec(d): mp.dps = d
set_prec(30)
MPF = lambda v: mpmath.mpf(v)

# ------------------------------------------------------------------ grid (mp)
class GridMP:
    def __init__(self, D=24):
        self.D = D
        y64, _ = NL.leggauss(D)
        self.y = np.array([MPF(v) for v in y64], dtype=object)
        V = mpmath.matrix(D, D)
        for i in range(D):
            p0, p1 = MPF(1), self.y[i]
            V[i, 0] = p0
            if D > 1: V[i, 1] = p1
            for n in range(1, D - 1):
                p2 = ((2 * n + 1) * self.y[i] * p1 - n * p0) / (n + 1); V[i, n + 1] = p2; p0, p1 = p1, p2
        self.Vinv = V**-1
        # derivative and integration matrices: d/dy and int_1^y applied to Legendre coefficients
        self.Dm = self._dmat(); self.Im = self._imat()
    def _legvals(self, y0):
        vals = [MPF(1), y0]
        for n in range(1, self.D - 1): vals.append(((2 * n + 1) * y0 * vals[-1] - n * vals[-2]) / (n + 1))
        return vals[:self.D]
    def _dmat(self):
        # derivative of Legendre series: P_n' = sum_{k=n-1, n-3,...} (2k+1) P_k
        D = self.D; M = mpmath.matrix(D, D)
        for n in range(D):
            for k in range(n - 1, -1, -2): M[k, n] = 2 * k + 1
        # values at nodes of derivative = V * M * coeffs ; combine: nodes -> coeffs (Vinv) -> M -> V
        V = self.Vinv**-1
        return V * M * self.Vinv
    def _imat(self):
        # integral: int P_n = (P_{n+1} - P_{n-1})/(2n+1); handle n=0 separately (P_1); constant fixed by F(1)=0
        D = self.D; M = mpmath.matrix(D + 1, D)
        for n in range(D):
            if n == 0: M[1, 0] += 1
            else:
                if n + 1 <= D: M[n + 1, n] += MPF(1) / (2 * n + 1)
                M[n - 1, n] -= MPF(1) / (2 * n + 1)
        # evaluate at nodes and at y = 1 (P_n(1) = 1)
        Vext = mpmath.matrix(D, D + 1)
        for i in range(D):
            vals = self._legvals(self.y[i]) + [self._legvals(self.y[i])[-1]]  # placeholder for P_D
            # compute P_D properly
            p0, p1 = MPF(1), self.y[i]; seq = [p0, p1]
            for n in range(1, D): seq.append(((2 * n + 1) * self.y[i] * seq[-1] - n * seq[-2]) / (n + 1))
            for n in range(D + 1): Vext[i, n] = seq[n]
        one = mpmath.matrix(1, D + 1)
        for n in range(D + 1): one[0, n] = 1
        Fnodes = Vext * M * self.Vinv
        F1 = one * M * self.Vinv
        out = mpmath.matrix(D, D)
        for i in range(D):
            for j in range(D): out[i, j] = Fnodes[i, j] - F1[0, j]
        return out
    def deriv(self, vals): return self._apply(self.Dm, vals)
    def integ_from_1(self, vals): return self._apply(self.Im, vals)
    def _apply(self, M, vals):
        v = mpmath.matrix([vals[i] for i in range(self.D)]); r = M * v
        return np.array([r[i] for i in range(self.D)], dtype=object)
    def coeffs(self, vals):
        v = mpmath.matrix([vals[i] for i in range(self.D)]); c = self.Vinv * v
        return np.array([c[i] for i in range(self.D)], dtype=object)

# ------------------------------------------------------------------ patch LF / TS to be mp-aware
class LFmp(NJ.LF):
    __slots__ = ()
    def __init__(self, G, c=None, lin=None):
        self.G = G
        if c is None: self.c = np.array([MPF(0)] * G.D, dtype=object)
        elif np.ndim(c) == 0: self.c = np.array([MPF(c)] * G.D, dtype=object)
        else: self.c = np.array([MPF(v) if not isinstance(v, mpmath.mpf) else v for v in c], dtype=object)
        self.lin = lin or {}
    def copy(self): return LFmp(self.G, self.c.copy(), {k: v.copy() for k, v in self.lin.items()})
    def __add__(self, o):
        if not isinstance(o, NJ.LF): return LFmp(self.G, self.c + MPF(o), dict(self.lin))
        lin = dict(self.lin)
        for k, v in o.lin.items(): lin[k] = lin[k] + v if k in lin else v.copy()
        return LFmp(self.G, self.c + o.c, lin)
    __radd__ = __add__
    def __neg__(self): return LFmp(self.G, -self.c, {k: -v for k, v in self.lin.items()})
    def __mul__(self, o):
        if not isinstance(o, NJ.LF):
            o = MPF(o); return LFmp(self.G, self.c * o, {k: v * o for k, v in self.lin.items()})
        lin = {k: v * o.c for k, v in self.lin.items()}
        for k, v in o.lin.items(): lin[k] = lin[k] + self.c * v if k in lin else self.c * v
        return LFmp(self.G, self.c * o.c, lin)
    __rmul__ = __mul__
    def inv(self):
        ic = np.array([1 / v for v in self.c], dtype=object)
        return LFmp(self.G, ic, {k: -v * ic * ic for k, v in self.lin.items()})
    def func(self, f, fp):
        return LFmp(self.G, np.array([f(v) for v in self.c], dtype=object), {k: v * np.array([fp(c) for c in self.c], dtype=object) for k, v in self.lin.items()})
    def __pow__(self, r):
        if isinstance(r, int) and r >= 0:
            out = LFmp(self.G, 1); b = self
            for _ in range(r): out = out * b
            return out
        r = MPF(r); return self.func(lambda c: c**r, lambda c: r * c**(r - 1))
    def d_y(self): return LFmp(self.G, self.G.deriv(self.c), {k: self.G.deriv(v) for k, v in self.lin.items()})
    def integ_from_1(self): return LFmp(self.G, self.G.integ_from_1(self.c), {k: self.G.integ_from_1(v) for k, v in self.lin.items()})
    def is_zero(self): return not self.lin and all(v == 0 for v in self.c)
    def subs(self, vals):
        c = self.c.copy(); lin = {}
        for k, v in self.lin.items():
            if k in vals: c = c + v * MPF(vals[k])
            else: lin[k] = v
        return LFmp(self.G, c, lin)

class TSmp(NJ.TS):
    __slots__ = ()
    @classmethod
    def const(cls, G, N, c): return cls(G, N, {(0, 0): c if isinstance(c, NJ.LF) else LFmp(G, c)})
    @classmethod
    def var_a(cls, G, N): return cls(G, N, {(1, 0): LFmp(G, 1)})
    @classmethod
    def var_eps(cls, G, N): return cls(G, N, {(0, 1): LFmp(G, 1)})
    def coeff(self, i, j=0): return self.t.get((i, j), LFmp(self.G))
    def _lift(self, o): return o if isinstance(o, NJ.TS) else TSmp.const(self.G, self.N, o)
    def __add__(self, o):
        o = self._lift(o); t = dict(self.t)
        for k, v in o.t.items(): t[k] = t[k] + v if k in t else v
        return TSmp(self.G, self.N, t)
    __radd__ = __add__
    def __neg__(self): return TSmp(self.G, self.N, {k: -v for k, v in self.t.items()})
    def __sub__(self, o): return self + (-self._lift(o))
    def __rsub__(self, o): return self._lift(o) + (-self)
    def __mul__(self, o):
        if not isinstance(o, NJ.TS): return TSmp(self.G, self.N, {k: v * o for k, v in self.t.items()})
        t = {}
        for (i1, j1), v1 in self.t.items():
            for (i2, j2), v2 in o.t.items():
                if i1 + i2 + 2 * (j1 + j2) <= self.N:
                    k = (i1 + i2, j1 + j2); p = v1 * v2
                    t[k] = t[k] + p if k in t else p
        return TSmp(self.G, self.N, t)
    __rmul__ = __mul__
    def __truediv__(self, o): return self * (o.inv() if isinstance(o, NJ.TS) else MPF(1) / MPF(o))
    def __rtruediv__(self, o): return self.inv() * o
    def __pow__(self, r):
        if isinstance(r, int):
            if r < 0: return self.inv() ** (-r)
            out = TSmp.const(self.G, self.N, 1); b = self; n = r
            while n:
                if n & 1: out = out * b
                n >>= 1
                if n: b = b * b
            return out
        return self.powr(MPF(r))
    def _split(self):
        c0 = self.coeff(0, 0); rest = TSmp(self.G, self.N, {k: v for k, v in self.t.items() if k != (0, 0)}); return c0, rest
    def inv(self):
        c0, rest = self._split(); ic0 = c0.inv(); u = -(rest * ic0)
        res = TSmp.const(self.G, self.N, 1); term = TSmp.const(self.G, self.N, 1); w = u.minweight()
        for _ in range(self.N // max(w, 1) if u.t else 0):
            term = term * u
            if not term.t: break
            res = res + term
        return res * ic0
    def powr(self, r):
        c0, rest = self._split(); u = rest * c0.inv()
        res = TSmp.const(self.G, self.N, 1); term = TSmp.const(self.G, self.N, 1); w = u.minweight()
        for n in range(1, (self.N // max(w, 1) if u.t else 0) + 1):
            term = term * u * ((r - n + 1) / n)
            if not term.t: break
            res = res + term
        return res * (c0 ** r)
    def sqrt(self): return self.powr(MPF(1) / 2)
    def exp(self):
        c0, rest = self._split(); e0 = c0.func(mpmath.exp, mpmath.exp)
        res = TSmp.const(self.G, self.N, 1); term = TSmp.const(self.G, self.N, 1); w = rest.minweight()
        for n in range(1, (self.N // max(w, 1) if rest.t else 0) + 1):
            term = term * rest * (MPF(1) / n)
            if not term.t: break
            res = res + term
        return res * e0
    def d_eps(self): return TSmp(self.G, self.N, {(i, j - 1): v * j for (i, j), v in self.t.items() if j > 0})
    def d_y(self): return TSmp(self.G, self.N, {k: v.d_y() for k, v in self.t.items()})
    def integ_from_1(self): return TSmp(self.G, self.N, {k: v.integ_from_1() for k, v in self.t.items()})
    def subs_eps(self, E):
        jmax = max((j for (_, j) in self.t), default=0); Ep = [TSmp.const(self.G, self.N, 1)]
        for _ in range(jmax): Ep.append(Ep[-1] * E)
        res = TSmp(self.G, self.N)
        for (i, j), v in self.t.items(): res = res + Ep[j] * TSmp(self.G, self.N, {(i, 0): v})
        return res
    def truncate(self, N): return TSmp(self.G, N, {k: v for k, v in self.t.items() if k[0] + 2 * k[1] <= N})
    def subs(self, vals): return TSmp(self.G, self.N, {k: v.subs(vals) for k, v in self.t.items()})

def ts_sqrt(x): return x.sqrt() if isinstance(x, NJ.TS) else mpmath.sqrt(x)
MODS = [{"sqrt": ts_sqrt}, "mpmath"]

# ------------------------------------------------------------------ exterior from the exact symbolic solution
def eps_series_monomial_mp(k, i, s, Ne):
    def ln1p(c):
        return [MPF(0)] + [(-1) ** (n + 1) * MPF(c)**n / n for n in range(1, Ne + 1)]
    def mul(p, q): return [sum(p[a] * q[m - a] for a in range(m + 1)) for m in range(Ne + 1)]
    def powi(p, n):
        out = [MPF(1)] + [MPF(0)] * Ne
        for _ in range(n): out = mul(out, p)
        return out
    def inv(p):
        out = [MPF(1) / p[0]] + [MPF(0)] * Ne
        for m in range(1, Ne + 1): out[m] = -sum(p[j] * out[m - j] for j in range(1, m + 1)) / p[0]
        return out
    Q = [MPF(1) / 2 * (a - b) for a, b in zip(ln1p(MPF(4) / 9), ln1p(4))]; Q[0] += mpmath.log(3)
    x = [MPF(5) / 4, MPF(1)] + [MPF(0)] * (Ne - 1)
    x2 = [MPF(9) / 16, MPF(5) / 2, MPF(1)] + [MPF(0)] * (Ne - 2)
    res = powi(Q, k); res = mul(res, powi(x, i) if i >= 0 else powi(inv(x), -i)); res = mul(res, powi(x2, s) if s >= 0 else powi(inv(x2), -s))
    return res

class ExteriorSym:
    """exact symbolic xi_n (with mode symbols) -> sparse dicts with mp coefficients and linear layers."""
    def __init__(self, N):
        self.N = N
        fe, we, modes, Ue, Ve = pickle.load(open(f'./ernst_N{N}.pkl', 'rb'))
        self.modes = modes; self.Ue, self.Ve = Ue, Ve
        self.values = {}; self.cache = {}
    def layers(self, n, which):
        """sparse layers for order n with known mode values substituted (exact decimal rationals)."""
        key = (which, n, tuple(sorted(self.values.items())))
        if key in self.cache: return self.cache[key]
        e = (self.Ue if which == "U" else self.Ve).get(n, 0)
        if e == 0: self.cache[key] = {}; return {}
        sub = {sp.Symbol(k): sp.Rational(mpmath.nstr(MPF(v), mp.dps + 5)) for k, v in self.values.items() if sp.Symbol(k) in e.free_symbols}
        e = sp.expand(e.subs(sub))
        msyms = [sp.Symbol(m) for m in self.modes if e.has(sp.Symbol(m))]
        layers = {}; rest = e
        for ms in msyms:
            cm = sp.expand(rest.coeff(ms)); rest = sp.expand(rest - cm * ms)
            assert not any(cm.has(sp.Symbol(m2)) for m2 in self.modes), "nonlinear in current modes"
            layers[str(ms)] = self._tosparse(cm)
        layers[""] = self._tosparse(rest)
        self.cache[key] = layers
        return layers
    @staticmethod
    def _tosparse(e):
        xs, ys, Qs = sp.symbols('x y Q')
        out = {}
        if e == 0: return out
        P = sp.Poly(sp.expand(e * xs**40), xs, ys, Qs)
        for (ix, jy, kq), c in P.terms():
            c = sp.Rational(c); out[(jy, kq, ix - 40, 0)] = mpmath.mpf(c.p) / mpmath.mpf(c.q)
        return out
    def substitute(self, values):
        self.values.update(values)
    def to_ts(self, G, Nm, n, which):
        layers = self.layers(n, which)
        if not layers: return TSmp(G, Nm)
        Ne = (Nm - n) // 2
        out = TSmp(G, Nm); cache = {}
        ypow = {}
        for nm, A in layers.items():
            scale = MPF(1); target = nm
            acc = [np.array([MPF(0)] * G.D, dtype=object) for _ in range(Ne + 1)]
            for (j, k, i, s), v in A.items():
                key = (k, i, s)
                if key not in cache: cache[key] = eps_series_monomial_mp(k, i, s, Ne)
                if j not in ypow: ypow[j] = np.array([yy**j for yy in G.y], dtype=object)
                for je in range(Ne + 1):
                    if cache[key][je] != 0: acc[je] = acc[je] + (v * scale * cache[key][je]) * ypow[j]
            for je in range(Ne + 1):
                if any(v != 0 for v in acc[je]):
                    lf = LFmp(G, acc[je]) if target == "" else LFmp(G, 0, {target: acc[je]})
                    out = out + TSmp(G, Nm, {(n, je): lf})
        return out
    def asym(self, n, p, which, values):
        """coefficient of x^-p on the axis (y=1) with mode values substituted"""
        self.substitute(values); layers = self.layers(n, which); tot = MPF(0)
        for nm, A in layers.items():
            sc = MPF(1) if nm == "" else MPF(values.get(nm, 0))
            for (j, k, i, s), v in A.items():
                ser = [MPF(0)] * 40; ser[0] = MPF(1)
                qs = [MPF(0)] * 40
                for kk in range(20): qs[2 * kk + 1] = MPF(1) / (2 * kk + 1)
                for _ in range(k): ser = [sum(ser[a] * qs[m - a] for a in range(m + 1)) for m in range(40)]
                zp = p + i
                if 0 <= zp < 40: tot += sc * v * ser[zp]
        return tot

# ------------------------------------------------------------------ system (mp)
class SystemMP(NJ.System):
    """tidal = "mp" (default): tidal interior NJ.TidalMP at the working precision dps;
       tidal = "num": the double-precision NJ.TidalNum (production before 11 Nov 2026)"""
    def __init__(self, N, D=24, dps=30, tidal="mp"):
        set_prec(dps)
        self.N, self.G = N, GridMP(D)
        self.extS = ExteriorSym(N)
        self.tid = {"mp": NJ.TidalMP, "num": NJ.TidalNum}[tidal](N)
        self.values = {}; self.T0 = time.time()
        Kf, hf, S = B.exterior_formulas()
        argsE = [S[n] for n in ("f", "fx", "fy", "w", "wx", "wy", "G", "Gx", "Gy", "x", "Y", "sg", "Xp", "Xpp")]
        self.KoutF = [[sp.lambdify(argsE, Kf[i, j], modules=MODS) for j in range(3)] for i in range(3)]
        self.houtF = [[sp.lambdify(argsE, hf[i, j], modules=MODS) for j in range(3)] for i in range(3)]
        from tidal import interior_weyl_formulas
        Kt, ht, S3 = interior_weyl_formulas()
        names3 = ("f", "fr", "fy", "w", "wr", "wy", "G", "Gr", "Gy", "r", "yt", "A", "Om", "Rp", "Rpp", "Yp", "Ypp")
        self.KtidF = [[sp.lambdify([S3[n] for n in names3], Kt[i, j], modules=MODS) for j in range(3)] for i in range(3)]
        self.htidF = [[sp.lambdify([S3[n] for n in names3], ht[i, j], modules=MODS) for j in range(3)] for i in range(3)]
        self.gyF = sp.lambdify([sp.Symbol(n) for n in ("f", "fx", "fy", "w", "wx", "wy", "x", "Y", "sg")], B.BlackShell._gamma_y_formula(), modules=MODS)

    def build_exterior(self, upto):
        G = self.G; Nm = self.N + 8
        U = TSmp(G, Nm); V = TSmp(G, Nm)
        for n in range(0, upto + 1):
            U = U + self.extS.to_ts(G, Nm, n, "U"); V = V + self.extS.to_ts(G, Nm, n, "V")
        one = TSmp.const(G, Nm, 1)
        den = ((one + U) * (one + U) + V * V).inv()
        f = ((one - U) * (one + U) - V * V) * den; Om = (V * MPF(-2)) * den
        eps = TSmp.var_eps(G, Nm); x = eps + MPF(5) / 4
        wy = (x * x - 1) * Om.d_eps() * (f * f).inv(); w = wy.integ_from_1()
        Nm = self.N + 4; f = f.truncate(Nm); w = w.truncate(Nm); x = x.truncate(Nm)
        yts = TSmp.const(G, Nm, LFmp(G, G.y)); sg = TSmp.const(G, Nm, 1)
        gamma_y = self.gyF(f, f.d_eps(), f.d_y(), w, w.d_eps(), w.d_y(), x, yts, sg)
        Nm2 = self.N + 2
        gamma_y = gamma_y.truncate(Nm2); x = x.truncate(Nm2); f = f.truncate(Nm2); w = w.truncate(Nm2); yts = yts.truncate(Nm2)
        P = gamma_y - yts * (x * x - yts * yts).inv()
        Gxy = (x * x - 1) * (P.integ_from_1() * 2).exp()
        return f, w, Gxy, x

    def unknown_poly(self, prefix, m, count, even=True, factor=None):
        G = self.G; lin = {}
        for n in range(count):
            base = np.array([yy**(2 * n) for yy in G.y], dtype=object)
            if factor is not None: base = base * factor
            lin[f"{prefix}{m}_{n}"] = base
        return LFmp(G, 0, lin)

    def system(self, m):
        """build the stage-m linear system (column-scaled): returns Am, bm, names, cs"""
        G, N = self.G, self.N
        Nst = min(2 * m + 1, N); Nser = Nst
        self.extS.substitute(self.values)
        f, w, Gxy, x = self.build_exterior(Nst)
        f = f.subs(self.values); w = w.subs(self.values); Gxy = Gxy.subs(self.values)
        X = TSmp(G, Nser)
        for mm in range(1, m + 1): X = X + TSmp(G, Nser, {(2 * mm, 0): self.unknown_poly("xs", mm, mm + 1).subs(self.values)})
        yts = TSmp.const(G, Nser, LFmp(G, G.y)); Xm = X.truncate(N + 2)
        on = lambda s: s.subs_eps(Xm).truncate(Nser)
        args = (on(f), on(f.d_eps()), on(f.d_y()), on(w), on(w.d_eps()), on(w.d_y()), on(Gxy), on(Gxy.d_eps()), on(Gxy.d_y()), on(x), yts, TSmp.const(G, Nser, 1), X.d_y(), X.d_y().d_y())
        Kout = [[self.KoutF[i][j](*args) for j in range(3)] for i in range(3)]
        hout = [[self.houtF[i][j](*args) for j in range(3)] for i in range(3)]
        def embedding(pr, pd, pA, pO, A0):
            Rs = TSmp.const(G, Nser, MPF(9) / 4); Ys = yts; As = TSmp.const(G, Nser, A0); Om = TSmp(G, Nser)
            ones = np.array([MPF(1)] * G.D, dtype=object)
            for mm in range(1, m + 1):
                Rs = Rs + TSmp(G, Nser, {(2 * mm, 0): self.unknown_poly(pr, mm, mm + 1).subs(self.values)})
                Ys = Ys + TSmp(G, Nser, {(2 * mm, 0): self.unknown_poly(pd, mm, mm, factor=G.y * (1 - G.y**2)).subs(self.values)})
                As = As + TSmp(G, Nser, {(2 * mm, 0): LFmp(G, 0, {f"{pA}{mm}": ones}).subs(self.values)})
            for mm in range(0, m + 1): Om = Om + TSmp(G, Nser, {(2 * mm + 1, 0): LFmp(G, 0, {f"{pO}{2*mm+1}": ones}).subs(self.values)})
            return Rs, Ys, As, Om
        Rs, Ys, As, Om = embedding("rA", "dA", "AA", "OmA", MPF(4) / 27)
        R2 = Rs * Rs; s2 = 1 - Ys * Ys; Yp = Ys.d_y()
        hads = [[None] * 3 for _ in range(3)]
        hads[0][0] = -(As * As) * R2 + Om * Om * R2 * s2; hads[0][2] = hads[2][0] = Om * R2 * s2
        hads[2][2] = R2 * s2; hads[1][1] = R2 * Yp * Yp * s2.inv()
        # tidal interior (polynomials in R, z; TidalMP: mp coefficients, TidalNum: double)
        self.tid.run(Nst, values=self.values)
        Rs2, Ys2, As2, Om2 = embedding("rF", "dF", "AF", "OmF", MPF(1) / 3)
        gam = self.tid.gamma(Nst)
        def pev(layered, r, yt, order):
            Rts = r * r * (1 - yt * yt); zts = r * yt
            out = TSmp(G, Nser); Rp = {0: TSmp.const(G, Nser, 1)}; zp = {0: TSmp.const(G, Nser, 1)}
            ones = np.array([MPF(1)] * G.D, dtype=object)
            for nm, P in layered.items():
                for (i, j), v in P.items():
                    for q in range(1, i + 1):
                        if q not in Rp: Rp[q] = Rp[q - 1] * Rts
                    for q in range(1, j + 1):
                        if q not in zp: zp[q] = zp[q - 1] * zts
                    coef = LFmp(G, MPF(v)) if nm == "" else LFmp(G, 0, {nm: MPF(v) * ones})
                    out = out + Rp[i] * zp[j] * TSmp.const(G, Nser, coef) * TSmp(G, Nser, {(order, 0): LFmp(G, 1)})
            return out
        fi = TSmp(G, Nser); wi = TSmp(G, Nser); gi = TSmp(G, Nser)
        for n in range(0, Nst + 1):
            if n in self.tid.f: fi = fi + pev(self.tid.f[n], Rs2, Ys2, n)
            if n in self.tid.w: wi = wi + pev({nm: self.tid.pmul({(1, 0): 1.0}, P) for nm, P in self.tid.w[n].items()}, Rs2, Ys2, n)
            if n in gam: gi = gi + pev(gam[n], Rs2, Ys2, n)
        def dpoly(L, which): return {nm: (self.tid.dR(P) if which == "R" else self.tid.dz(P)) for nm, P in L.items()}
        def eval_derivs(polys, factorR=False):
            fr_ = TSmp(G, Nser); fy_ = TSmp(G, Nser)
            for n, L in polys.items():
                if factorR: L = {nm: self.tid.pmul({(1, 0): 1.0}, P) for nm, P in L.items()}
                tR = pev(dpoly(L, "R"), Rs2, Ys2, n); tz = pev(dpoly(L, "z"), Rs2, Ys2, n)
                fr_ = fr_ + tR * (Rs2 * (1 - Ys2 * Ys2) * 2) + tz * Ys2
                fy_ = fy_ + tR * (Rs2 * Rs2 * Ys2 * (-2)) + tz * Rs2
            return fr_, fy_
        fir, fiy = eval_derivs({n: self.tid.f[n] for n in self.tid.f if n <= Nst})
        wir, wiy = eval_derivs({n: self.tid.w[n] for n in self.tid.w if n <= Nst}, factorR=True)
        gir, giy = eval_derivs({n: gam[n] for n in gam})
        Gi = (gi * 2).exp(); Gir = Gi * gir * 2; Giy = Gi * giy * 2
        argsT = (fi, fir, fiy, wi, wir, wiy, Gi, Gir, Giy, Rs2, Ys2, As2, Om2, Rs2.d_y(), Rs2.d_y().d_y(), Ys2.d_y(), Ys2.d_y().d_y())
        Ktid = [[self.KtidF[i][j](*argsT) for j in range(3)] for i in range(3)]
        htid = [[self.htidF[i][j](*argsT) for j in range(3)] for i in range(3)]
        h = hout; det = h[0][0] * h[2][2] - h[0][2] * h[0][2]; idet = det.inv()
        hinv = {(0, 0): h[2][2] * idet, (2, 2): h[0][0] * idet, (0, 2): -h[0][2] * idet, (1, 1): h[1][1].inv()}
        hinv[(2, 0)] = hinv[(0, 2)]
        trd = TSmp(G, Nser)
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
        sel = [i for i in range(G.D) if abs(G.y[i]) <= NJ.YMAX_EQ]
        A = []; b = []
        for lf in rows:
            scale = max([abs(lf.c[i]) for i in sel] + [abs(v[i]) for v in lf.lin.values() for i in sel])
            if scale < MPF(10)**(-mp.dps + 8): continue
            for i in sel:
                A.append([lf.lin[nm][i] / scale if nm in lf.lin else MPF(0) for nm in names]); b.append(-lf.c[i] / scale)
        conv = f"jc{2*m+1}_1"
        if conv in names:
            A.append([MPF(1) if nm == conv else MPF(0) for nm in names]); b.append(MPF(0))
        Am = mpmath.matrix(A); bm = mpmath.matrix(b)
        cs = [max(abs(Am[i, j]) for i in range(Am.rows)) or MPF(1) for j in range(Am.cols)]
        for j in range(Am.cols):
            for i in range(Am.rows): Am[i, j] /= cs[j]
        return Am, bm, names, cs

    def stage(self, m):
        Am, bm, names, cs = self.system(m)
        U_, S_, V_ = mpmath.svd_r(Am)
        smax = max(S_); rank = sum(1 for s in S_ if s > smax * MPF(10)**(-mp.dps + 6))
        Utb = U_.T * bm; xl = mpmath.matrix(Am.cols, 1)
        for i in range(len(S_)):
            if S_[i] > smax * MPF(10)**(-mp.dps + 6):
                c = Utb[i] / S_[i]
                for j in range(Am.cols): xl[j] += V_[i, j] * c
        resn = mpmath.norm(Am * xl - bm) / mpmath.norm(bm)
        vals = {nm: xl[j] / cs[j] for j, nm in enumerate(names)}
        print(f"stage {m}: {Am.rows} eqs, {len(names)} unknowns, rank {rank}, cond {mpmath.nstr(smax/S_[rank-1],3)}, rel. residual {mpmath.nstr(resn,3)}  ({time.time()-self.T0:.1f}s)", flush=True)
        self.values.update(vals); self.tid.substitute(vals)
        return resn

    def run(self):
        for m in range(0, self.N // 2 + 1): self.stage(m)
        return self.values

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    D = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    S = SystemMP(N, D=D); v = S.run()
    for k in sorted(v):
        if k.startswith(("xs", "mq", "jc", "c", "w")): print(f"  {k:8s} = {mpmath.nstr(v[k], 12)}")
    vf = {k: float(x) for k, x in v.items()}
    M = [S.extS.asym(n, 1, "U", vf) for n in range(2, N + 1, 2)]; J = [-S.extS.asym(n, 2, "V", vf) for n in range(1, N + 1, 2)]; M2 = [S.extS.asym(n, 3, "U", vf) for n in range(2, N + 1, 2)]
    print("M  = 1 +", " + ".join(f"{mpmath.nstr(c,10)} a^{2*k+2}" for k, c in enumerate(M)))
    print("J  =", " + ".join(f"{mpmath.nstr(c,10)} a^{2*k+1}" for k, c in enumerate(J)))
    print("M2 =", " + ".join(f"{mpmath.nstr(c,10)} a^{2*k+2}" for k, c in enumerate(M2)))
    pickle.dump({k: str(x) for k, x in v.items()}, open(f"./nummp_N{N}.pkl", "wb"))
