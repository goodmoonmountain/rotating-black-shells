"""
blackshell.py  --  spin expansion of the rotating black shell of
Danielsson & Giri, arXiv:2310.12148, to arbitrary order in a.

Everything is a truncated bivariate series in (a, eps) with weights (1, 2),
where x = 5/4 + eps is the prolate-spheroidal radial coordinate (m = 1).
Coefficients live in the sparse rational-function field
    QQ(y, ln2, ln3, <unknown parameters>)
so all manipulations are exact.

Pipeline
  1. QM metric functions f, omega (Quevedo-Mashhoon, in the form of
     Bini-Geralico-Luongo-Quevedo 0909.4150), with q_{2k} = sum_i q_{2k,2i} a^{2(k+i)}
     and delta^{-1} = 1 + sum q_{2k}.  The log terms in lambda^{+-} cancel exactly
     under that constraint and are dropped.
  2. gamma from the Weyl field equations: gamma_y integrated from the axis.
  3. Exterior extrinsic curvature K_out on x = X(y) = 5/4 + sum a^{2m} X_{2m}(y).
  4. Interior (Minkowski) extrinsic curvature K_in on the same shell, glued by
     t~ = A t, phi~ = phi + Omega t, y~ = Y(y), r~ = R(y).
  5. Equations: induced metrics agree (first junction) and tr K_out = tr K_in
     (tracelessness of the subtracted stress tensor).  Solved order by order.
"""
import sympy as sp
from sympy import QQ, Rational as Qr
from sympy.polys.fields import field
from functools import reduce
import itertools, time

# ----------------------------------------------------------------------------
# unknown-parameter bookkeeping
# ----------------------------------------------------------------------------
GEN = {"qK": None, "D": 0, "extra": [], "logs": False}   # logs: embedding coefficients may carry powers of L0
NUMLOG = None   # set to (ln2, ln3) as sympy Rationals to use numeric logs   # qK: all q_{2k}, k<=qK, start at O(a^2);  D: extra polynomial degree of the shell

def _deg(m):
    return m + GEN["D"]

def _qnames(m):
    if GEN["qK"] is None:
        return [f"q{2*k}_{2*(m-k)}" for k in range(1, m + 1)]
    return [f"q{2*k}_{2*(m-1)}" for k in range(1, GEN["qK"] + 1)]   # q_{2k} = sum_i q_{2k,2i} a^{2(i+1)}

def _lognames(base, m, count):
    """names for coefficients of y^{2n} L0^k, k = 1..m (only when GEN['logs'])."""
    if not GEN["logs"]: return []
    return [f"{base}{2*m}_{2*n}L{k}" for k in range(1, m + 1) for n in range(count)]

def unknown_names(N):
    """All unknown symbols needed to work to order a^N (N even)."""
    M = N // 2
    names = []
    for m in range(1, M + 1):
        names += [f"x{2*m}_{2*n}" for n in range(_deg(m) + 1)] + _lognames("x", m, _deg(m) + 1)   # outer shell shape
        names += [f"r{2*m}_{2*n}" for n in range(_deg(m) + 1)] + _lognames("r", m, _deg(m) + 1)   # inner shell radius
        names += [f"d{2*m}_{j}" for j in range(_deg(m))] + _lognames("d", m, _deg(m))             # y-map
        names += [f"A{2*m}"]                                  # time rescaling
        names += _qnames(m)                                   # multipole parameters
    names += [f"Om{2*m+1}" for m in range(0, M + 1)]          # frame-dragging of the gluing
    names += [f"Om{2*m+1}_{2*n}" for m in range(1, M + 1) for n in range(1, m + 1)]  # y-dependent part (authors' scheme)
    names += GEN["extra"]
    return names

def stage_unknowns(m):
    """Unknowns that are solved at stage m (order a^{2m} and a^{2m+1})."""
    if m == 0:
        return ["Om1"]
    names = [f"x{2*m}_{2*n}" for n in range(_deg(m) + 1)] + _lognames("x", m, _deg(m) + 1)
    names += [f"r{2*m}_{2*n}" for n in range(_deg(m) + 1)] + _lognames("r", m, _deg(m) + 1)
    names += [f"d{2*m}_{j}" for j in range(_deg(m))] + _lognames("d", m, _deg(m))
    names += [f"A{2*m}"]
    names += _qnames(m)
    names += [f"Om{2*m+1}"] + [f"Om{2*m+1}_{2*n}" for n in range(1, m + 1)]
    return names

# ----------------------------------------------------------------------------
# truncated bivariate series  sum c_{ij} a^i eps^j ,  i + 2j <= N
# ----------------------------------------------------------------------------
def _tofield(F, c):
    from sympy.polys.fields import FracElement
    from sympy.polys.rings import PolyElement
    if isinstance(c, (FracElement, PolyElement)):
        return F(c)
    return F(Qr(c))

class TS:
    __slots__ = ("N", "t", "F")

    def __init__(self, F, N, terms=None):
        self.F, self.N = F, N
        self.t = {}
        if terms:
            for k, v in terms.items():
                if v and k[0] + 2 * k[1] <= N:
                    self.t[k] = v

    # --- constructors ---
    @classmethod
    def const(cls, F, N, c):
        return cls(F, N, {(0, 0): _tofield(F, c)})

    @classmethod
    def var_a(cls, F, N):
        return cls(F, N, {(1, 0): F.one})

    @classmethod
    def var_eps(cls, F, N):
        return cls(F, N, {(0, 1): F.one})

    def copy(self):
        return TS(self.F, self.N, dict(self.t))

    def truncate(self, N):
        return TS(self.F, N, {k: v for k, v in self.t.items() if k[0] + 2 * k[1] <= N})

    def lift(self, N):
        return TS(self.F, N, dict(self.t))

    def coeff(self, i, j=0):
        return self.t.get((i, j), self.F.zero)

    # --- helpers ---
    def _lift(self, other):
        if isinstance(other, TS):
            return other
        return TS.const(self.F, self.N, other)

    def minweight(self):
        return min((i + 2 * j for (i, j) in self.t), default=self.N + 1)

    def is_zero(self):
        return not self.t

    # --- arithmetic ---
    def __add__(self, other):
        o = self._lift(other)
        t = dict(self.t)
        for k, v in o.t.items():
            t[k] = t.get(k, self.F.zero) + v
        return TS(self.F, self.N, {k: v for k, v in t.items() if v})
    __radd__ = __add__

    def __neg__(self):
        return TS(self.F, self.N, {k: -v for k, v in self.t.items()})

    def __sub__(self, other):
        return self + (-self._lift(other))

    def __rsub__(self, other):
        return self._lift(other) + (-self)

    def __mul__(self, other):
        if not isinstance(other, TS):
            c = _tofield(self.F, other)
            return TS(self.F, self.N, {k: v * c for k, v in self.t.items()})
        N = self.N
        t = {}
        for (i1, j1), v1 in self.t.items():
            w1 = i1 + 2 * j1
            for (i2, j2), v2 in other.t.items():
                if w1 + i2 + 2 * j2 <= N:
                    k = (i1 + i2, j1 + j2)
                    t[k] = t.get(k, self.F.zero) + v1 * v2
        return TS(self.F, N, {k: v for k, v in t.items() if v})
    __rmul__ = __mul__

    def __truediv__(self, other):
        if not isinstance(other, TS):
            c = _tofield(self.F, other)
            return self * (self.F.one / c)
        return self * other.inv()

    def __rtruediv__(self, other):
        return self._lift(other) * self.inv()

    def __pow__(self, n):
        if isinstance(n, int):
            if n < 0:
                return self.inv() ** (-n)
            r = TS.const(self.F, self.N, 1)
            b = self
            while n:
                if n & 1:
                    r = r * b
                n >>= 1
                if n:
                    b = b * b
            return r
        raise ValueError("use sqrt()/powr() for non-integer exponents")

    # --- analytic functions ---
    def _split(self):
        c0 = self.coeff(0, 0)
        rest = TS(self.F, self.N, {k: v for k, v in self.t.items() if k != (0, 0)})
        return c0, rest

    def inv(self):
        c0, rest = self._split()
        if not c0:
            raise ZeroDivisionError("series has no constant term")
        ic0 = self.F.one / c0
        u = -rest * ic0
        res = TS.const(self.F, self.N, 1)
        term = TS.const(self.F, self.N, 1)
        w = u.minweight()
        nmax = self.N // max(w, 1) if not u.is_zero() else 0
        for _ in range(nmax):
            term = term * u
            if term.is_zero():
                break
            res = res + term
        return res * ic0

    def exp(self):
        c0, rest = self._split()
        if c0:
            raise ValueError("exp(): constant term must vanish (got %s)" % c0)
        res = TS.const(self.F, self.N, 1)
        term = TS.const(self.F, self.N, 1)
        w = rest.minweight()
        nmax = self.N // max(w, 1) if not rest.is_zero() else 0
        for n in range(1, nmax + 1):
            term = term * rest * Qr(1, n)
            if term.is_zero():
                break
            res = res + term
        return res

    def log(self):
        """log of a series whose constant term is 1."""
        c0, rest = self._split()
        if c0 != self.F.one:
            raise ValueError("log(): constant term must be 1")
        res = TS(self.F, self.N)
        term = TS.const(self.F, self.N, 1)
        w = rest.minweight()
        nmax = self.N // max(w, 1) if not rest.is_zero() else 0
        for n in range(1, nmax + 1):
            term = term * rest
            if term.is_zero():
                break
            res = res + term * Qr((-1) ** (n + 1), n)
        return res

    def powr(self, r, root0=None):
        """self**r for rational r; constant term must be a rational number whose
        r-th power is rational (supply root0 = c0**r if sympy can't find it)."""
        c0, rest = self._split()
        r = Qr(r)
        if root0 is None:
            c0e = c0.as_expr()
            root0 = sp.powsimp(sp.powdenest(c0e ** r, force=True), force=True)
            root0 = sp.nsimplify(root0)
            if root0.is_Rational:
                root0 = self.F(root0)
            else:
                try:
                    root0 = self.F.from_expr(root0)
                except Exception:
                    raise ValueError("powr(): c0**r not in the field: %s" % root0)
        else:
            root0 = _tofield(self.F, root0)
        u = rest * (self.F.one / c0)
        res = TS.const(self.F, self.N, 1)
        term = TS.const(self.F, self.N, 1)
        w = u.minweight()
        nmax = self.N // max(w, 1) if not u.is_zero() else 0
        for n in range(1, nmax + 1):
            term = term * u * ((r - n + 1) / n)
            if term.is_zero():
                break
            res = res + term
        return res * root0

    def sqrt(self):
        return self.powr(Qr(1, 2))

    # --- calculus ---
    def d_eps(self):
        return TS(self.F, self.N, {(i, j - 1): v * j for (i, j), v in self.t.items() if j > 0})

    def d_y(self):
        yg = self.F.gens[0]
        out = {k: v.diff(yg) for k, v in self.t.items()}
        if len(self.F.gens) > 4 and str(self.F.gens[4]) == "L0":
            L0 = self.F.gens[4]
            dL = -2 * yg / (Qr(25, 16) - yg**2)
            for k, v in self.t.items():
                dv = v.diff(L0)
                if dv: out[k] = out[k] + dv * dL
        return TS(self.F, self.N, {k: v for k, v in out.items() if v})

    def subs_eps(self, E):
        """substitute eps -> E (a TS with no eps dependence, min weight >= 1)."""
        jmax = max((j for (_, j) in self.t), default=0)
        Epow = [TS.const(self.F, self.N, 1)]
        for _ in range(jmax):
            Epow.append(Epow[-1] * E)
        res = TS(self.F, self.N)
        for (i, j), v in self.t.items():
            res = res + Epow[j] * TS(self.F, self.N, {(i, 0): v})
        return res

    def integrate_y_from(self, y0):
        """int_{y0}^{y} of a series; coefficients polynomial in y, or rational with (25/16-y^2) denominators
        (then logs appear as the generator L0 = ln(25/16 - y^2))."""
        F = self.F
        yg = F.ring.gens[0]
        out = {}
        for k, v in self.t.items():
            if v.denom.degree(yg) > 0:
                ys, u, t = sp.symbols('y u t')
                e = v.as_expr()
                assert sp.simplify(e.subs(ys, -ys) + e) == 0, "integrand not odd in y"
                g = sp.cancel(sp.expand(e / ys)).subs(ys, sp.sqrt(t)).subs(t, Qr(25, 16) - u)
                g = sp.cancel(g)
                terms = sp.Add.make_args(sp.apart(g, u))
                L0s = sp.Symbol('L0'); val = 0
                for tm in terms:
                    c, rest = tm.as_independent(u)
                    n = rest.as_powers_dict().get(u, 0)
                    if n == -1:
                        val += -Qr(1, 2) * c * L0s
                    else:
                        val += -Qr(1, 2) * c * u**(n + 1) / (n + 1)
                val = sp.expand(val.subs(u, Qr(25, 16) - ys**2))
                l2, l3 = (sp.Symbol('ln2'), sp.Symbol('ln3')) if NUMLOG is None else NUMLOG
                val0 = val.subs(ys, y0).subs(L0s, 2 * l3 - 4 * l2)
                out[k] = F.from_expr(sp.expand(val - val0))
                continue
            p = v.numer
            res = F.ring.zero
            for mon, c in p.terms():
                e = list(mon)
                e[0] += 1
                res += F.ring({tuple(e): c / (e[0])})
            val = res - res.subs(yg, QQ(y0))
            out[k] = F(val) / F(v.denom)
        return TS(F, self.N, out)

    def __repr__(self):
        return "TS(" + ", ".join(f"a^{i}eps^{j}:{v}" for (i, j), v in sorted(self.t.items())) + ")"


# ----------------------------------------------------------------------------
# evaluate a sympy expression on series
# ----------------------------------------------------------------------------
def eval_series(expr, env, F, N, cache=None):
    """Evaluate a sympy expression whose symbols are in env (TS or field elems)."""
    if cache is None:
        cache = {}
    key = expr
    if key in cache:
        return cache[key]
    if expr.is_Number:
        r = TS.const(F, N, Qr(expr))
    elif expr.is_Symbol:
        v = env[expr]
        r = v if isinstance(v, TS) else TS.const(F, N, v)
    elif expr.is_Add:
        r = reduce(lambda u, v: u + v, (eval_series(t, env, F, N, cache) for t in expr.args))
    elif expr.is_Mul:
        r = reduce(lambda u, v: u * v, (eval_series(t, env, F, N, cache) for t in expr.args))
    elif expr.is_Pow:
        b = eval_series(expr.base, env, F, N, cache)
        e = expr.exp
        if e.is_Integer:
            r = b ** int(e)
        elif e.is_Rational:
            r = b.powr(e)
        else:
            raise ValueError("unsupported exponent %s" % e)
    else:
        raise ValueError("unsupported node %s" % expr.func)
    cache[key] = r
    return r


# ----------------------------------------------------------------------------
# symbolic derivation of K_ab and h_ab for both sides (done once, generic)
# ----------------------------------------------------------------------------
def _christoffel(g, ginv, dg):
    """dg[mu] = matrix of d_mu g.  Returns Gamma[l][m][n]."""
    n = g.shape[0]
    G = [[[0] * n for _ in range(n)] for _ in range(n)]
    for l in range(n):
        for m_ in range(n):
            for nn in range(n):
                s = 0
                for k in range(n):
                    s += ginv[l, k] * (dg[m_][k, nn] + dg[nn][k, m_] - dg[k][m_, nn])
                G[l][m_][nn] = s / 2
    return G

def _K_and_h(g, dg, ginv, E, dE, nlow):
    """E[a] = tangent 4-vectors (list of 3 lists), dE[a][b] = d_a E_b (4-vectors).
    nlow = covector normal (unnormalised OK if nlow already normalised).
    K_ab = -n_mu (d_a e^mu_b + Gamma^mu_{nu rho} e^nu_a e^rho_b)."""
    G = _christoffel(g, ginv, dg)
    K = sp.zeros(3, 3)
    h = sp.zeros(3, 3)
    for a_ in range(3):
        for b_ in range(3):
            s = 0
            for mu in range(4):
                s2 = dE[a_][b_][mu]
                for nu in range(4):
                    if E[a_][nu] == 0:
                        continue
                    for rho in range(4):
                        if E[b_][rho] == 0:
                            continue
                        s2 += G[mu][nu][rho] * E[a_][nu] * E[b_][rho]
                s += nlow[mu] * s2
            K[a_, b_] = -s
            hh = 0
            for mu in range(4):
                for nu in range(4):
                    hh += g[mu, nu] * E[a_][mu] * E[b_][nu]
            h[a_, b_] = hh
    return K, h

def exterior_formulas():
    """K_out and h_out in terms of symbols
    f,fx,fy,w,wx,wy,G,Gx,Gy (G = e^{2 gamma}(x^2-y^2)), x, Y (=y), sg (=sigma), Xp, Xpp.
    Coordinates (t,x,y,phi); shell x = X(y), tangents e_t, e_y = d_y + X' d_x, e_phi."""
    f, fx, fy, w, wx, wy, G, Gx, Gy, x, Y, sg, Xp, Xpp = sp.symbols(
        "f fx fy w wx wy G Gx Gy x Y sg Xp Xpp")
    g = sp.zeros(4, 4)
    g[0, 0] = -f
    g[0, 3] = g[3, 0] = f * w
    g[3, 3] = -f * w**2 + sg**2 * (x**2 - 1) * (1 - Y**2) / f
    g[1, 1] = sg**2 * G / (f * (x**2 - 1))
    g[2, 2] = sg**2 * G / (f * (1 - Y**2))
    # derivatives via chain rule on (f,w,G) plus explicit x,Y dependence
    def D(expr, which):
        if which == 1:   # d/dx
            return sp.diff(expr, f) * fx + sp.diff(expr, w) * wx + sp.diff(expr, G) * Gx + sp.diff(expr, x)
        else:            # d/dy
            return sp.diff(expr, f) * fy + sp.diff(expr, w) * wy + sp.diff(expr, G) * Gy + sp.diff(expr, Y)
    dg = [sp.zeros(4, 4) for _ in range(4)]
    for mu in (1, 2):
        for i in range(4):
            for j in range(4):
                dg[mu][i, j] = D(g[i, j], mu)
    # inverse (block structure)
    ginv = sp.zeros(4, 4)
    det = g[0, 0] * g[3, 3] - g[0, 3]**2
    ginv[0, 0] = g[3, 3] / det
    ginv[3, 3] = g[0, 0] / det
    ginv[0, 3] = ginv[3, 0] = -g[0, 3] / det
    ginv[1, 1] = 1 / g[1, 1]
    ginv[2, 2] = 1 / g[2, 2]
    E = [[1, 0, 0, 0], [0, Xp, 1, 0], [0, 0, 0, 1]]
    dE = [[[0] * 4 for _ in range(3)] for _ in range(3)]
    dE[1][1] = [0, Xpp, 0, 0]
    nn = ginv[1, 1] + ginv[2, 2] * Xp**2
    nlow = [0, 1 / sp.sqrt(nn), -Xp / sp.sqrt(nn), 0]
    K, h = _K_and_h(g, dg, ginv, E, dE, nlow)
    syms = dict(f=f, fx=fx, fy=fy, w=w, wx=wx, wy=wy, G=G, Gx=Gx, Gy=Gy, x=x, Y=Y, sg=sg, Xp=Xp, Xpp=Xpp)
    return K, h, syms

def interior_formulas():
    """Interior metric -F dt^2 + dr^2/F + r^2(dy^2/(1-y^2) + (1-y^2)dphi^2), F = 1 + kk*r^2
    (kk = k^2; kk=0 gives Minkowski).  Shell: t~ = A t, r = R(y), y~ = Yt(y), phi~ = phi + Om t."""
    r, yt, kk, A, Om, Rp, Rpp, Yp, Ypp = sp.symbols("r yt kk A Om Rp Rpp Yp Ypp")
    Fr = 1 + kk * r**2
    g = sp.diag(-Fr, 1 / Fr, r**2 / (1 - yt**2), r**2 * (1 - yt**2))
    ginv = sp.diag(-1 / Fr, Fr, (1 - yt**2) / r**2, 1 / (r**2 * (1 - yt**2)))
    dg = [sp.zeros(4, 4) for _ in range(4)]
    for i in range(4):
        dg[1][i, i] = sp.diff(g[i, i], r)
        dg[2][i, i] = sp.diff(g[i, i], yt)
    E = [[A, 0, 0, Om], [0, Rp, Yp, 0], [0, 0, 0, 1]]
    dE = [[[0] * 4 for _ in range(3)] for _ in range(3)]
    dE[1][1] = [0, Rpp, Ypp, 0]
    nn = ginv[1, 1] * Yp**2 + ginv[2, 2] * Rp**2
    nlow = [0, Yp / sp.sqrt(nn), -Rp / sp.sqrt(nn), 0]
    K, h = _K_and_h(g, dg, ginv, E, dE, nlow)
    syms = dict(r=r, yt=yt, kk=kk, A=A, Om=Om, Rp=Rp, Rpp=Rpp, Yp=Yp, Ypp=Ypp)
    return K, h, syms


# ----------------------------------------------------------------------------
# the model
# ----------------------------------------------------------------------------
class BlackShell:
    def __init__(self, N, verbose=True, interior="mink", omega_y=False, sK_value=None):
        assert N % 2 == 0
        self.N = N
        self.omega_y = omega_y   # True: gluing angular velocity Omega(y) = sum a^{2m+1} sum_n Om_{2m+1,2n} y^{2n}
                                 # (as in the authors' notebook; its y-derivative is never used)
        self.verbose = verbose
        self.interior = interior
        self.pnames = unknown_names(N)
        gens = ["y", "ln2", "ln3", "sK", "L0"] + self.pnames      # L0 = ln(25/16 - y^2)
        self.F, *g = field(",".join(gens), QQ)
        self.y, self.ln2, self.ln3, self.sK, self.L0 = g[0], g[1], g[2], g[3], g[4]
        if NUMLOG is not None:
            self.ln2, self.ln3 = self.F(NUMLOG[0]), self.F(NUMLOG[1])
        if sK_value is not None:            # numeric sK (e.g. 10**6 ~ large k), exact rational arithmetic
            self.sK = self.F(Qr(sK_value))
        # sK = sqrt(1 + k^2 (9/4)^2);  kk = k^2 = 16 (sK^2 - 1)/81 ;  Minkowski: sK = 1
        self.kk = 16 * (self.sK**2 - 1) / 81 if interior == "ads" else self.F.zero
        self.P = dict(zip(self.pnames, g[5:]))
        self.Pexpr = {n: sp.Symbol(n) for n in self.pnames}
        self.solution = {}      # name -> sympy expr
        self.timing = {}

    def log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    # ---------------- building blocks ----------------
    def c(self, v):
        return TS.const(self.F, self.N, v)

    def build_metric(self):
        F, y = self.F, self.y
        N = self.N + 4          # f, omega need two extra eps orders (gamma_y uses f_x, then G_x)
        self.Nm = self.N + 2
        T0 = time.time()
        c = lambda v: TS.const(F, N, v)
        a = TS.var_a(F, N)
        eps = TS.var_eps(F, N)
        x = eps + Qr(5, 4)
        # logs:  ln(x+1) = 2ln3 - 2ln2 + ln(1+4eps/9),  ln(x-1) = -2ln2 + ln(1+4eps)
        lnxp1 = (eps * Qr(4, 9) + 1).log() + c(2 * self.ln3 - 2 * self.ln2)
        lnxm1 = (eps * 4 + 1).log() + c(-2 * self.ln2)
        # Legendre
        M = self.N // 2
        nmax = 2 * max(M, GEN["qK"] or 0) + 1
        Q = [None] * (nmax + 2)
        Q[0] = (lnxp1 - lnxm1) * Qr(1, 2)
        Q[1] = x * Q[0] - 1
        for n in range(1, nmax + 1):
            Q[n + 1] = (x * Q[n] * (2 * n + 1) - Q[n - 1] * n) * Qr(1, n + 1)
        Pl = [F.one, y]
        for n in range(1, nmax + 1):
            Pl.append((y * Pl[n] * (2 * n + 1) - Pl[n - 1] * n) / (n + 1))
        Pl = [c(p) for p in Pl]
        # spin parameters
        sig = (1 - a * a).sqrt()
        # alpha = (sigma-1)/a = -a/(1+sigma)
        alpha = -a * (1 + sig).inv()
        # q_{2k} series and delta
        qser = {}
        if GEN["qK"] is None:
            for k in range(1, M + 1):
                s = TS(F, N)
                for i in range(0, M - k + 1):
                    s = s + TS(F, N, {(2 * (k + i), 0): self.P[f"q{2*k}_{2*i}"]})
                qser[2 * k] = s
        else:
            for k in range(1, GEN["qK"] + 1):
                s = TS(F, N)
                for i in range(0, M):
                    s = s + TS(F, N, {(2 * (i + 1), 0): self.P[f"q{2*k}_{2*i}"]})
                qser[2 * k] = s
        sumq = reduce(lambda u, v: u + v, qser.values(), TS(F, N))
        delta = (1 + sumq).inv()
        dm1 = delta - 1
        # psi-hat = sum_{n>=1} q_n Q_n P_n  (even n only)
        psi = TS(F, N)
        for n, qs in qser.items():
            psi = psi + qs * Q[n] * Pl[n]
        # lambda^{+-}: exponent 2 delta sum_n (-1)^n q_n beta~_n^{+-}, logs dropped (cancel under (19))
        def beta_tilde(n, s):   # s = +1 or -1 for lambda^{+-}
            b = -Q[1] * (s ** n) + Pl[n] * Q[n - 1]
            for k in range(1, n):
                b = b - Pl[n - k] * (Q[n - k + 1] - Q[n - k - 1]) * (s ** k)
            return b
        ex = {}
        for s in (+1, -1):
            e = TS(F, N)
            for n, qs in qser.items():
                e = e + qs * beta_tilde(n, s) * ((-1) ** n)
            ex[s] = (delta * e * 2).exp()
        lam_p = alpha * ex[+1]
        lam_m = alpha * ex[-1]
        xp1_dm1 = (dm1 * lnxp1).exp()      # (x+1)^{delta-1}
        xm1_dm1 = (dm1 * lnxm1).exp()      # (x-1)^{delta-1}
        lpm = lam_p * lam_m
        a_p = xp1_dm1 * (x * (1 - lpm) + (1 + lpm))
        a_m = xm1_dm1 * (x * (1 - lpm) - (1 + lpm))
        b_p = xp1_dm1 * (y * (lam_p + lam_m) + (lam_p - lam_m))
        b_m = xm1_dm1 * (y * (lam_p + lam_m) - (lam_p - lam_m))
        R = a_p * a_m + b_p * b_m
        L = a_p * a_p + b_p * b_p
        Mm = xp1_dm1 * (x * (1 - y * y) * (lam_p + lam_m) * a_p + y * (x * x - 1) * (1 - lpm) * b_p)
        epsi = (delta * psi * (-2)).exp()
        f = R * L.inv() * epsi
        w = -2 * a - 2 * sig * Mm * R.inv() * epsi.inv()
        self.log(f"  f, omega built  ({time.time()-T0:.1f}s)")
        # gamma_y from the Weyl equations (prolate coordinates), derived symbolically once
        gy = self._gamma_y_formula()
        env = dict(f=f, fx=f.d_eps(), fy=f.d_y(), w=w, wx=w.d_eps(), wy=w.d_y(), x=x, Y=c(y), sg=sig)
        env = {sp.Symbol(k): v for k, v in env.items()}
        gamma_y = eval_series(gy, env, F, N).truncate(self.Nm)
        N = self.Nm
        c = lambda v: TS.const(F, N, v)
        x = x.truncate(N); a = a.truncate(N); sig = sig.truncate(N); f = f.truncate(N); w = w.truncate(N)
        # remove the pole y/(x^2-y^2):  P = gamma_y - y/(x^2-y^2) must be polynomial in y
        x2my2 = x * x - y * y
        Ppoly = gamma_y - c(y) * x2my2.inv()
        for k, v in Ppoly.t.items():
            if v.denom.degree(F.ring.gens[0]) > 0:
                raise RuntimeError("gamma_y - y/(x^2-y^2) is not polynomial at %s: %s" % (k, v))
        Gam = Ppoly.integrate_y_from(1)            # gamma - (1/2)ln((x^2-1)/(x^2-y^2))
        G = (x * x - 1) * (Gam * 2).exp()          # e^{2 gamma} (x^2 - y^2)
        self.log(f"  gamma built  ({time.time()-T0:.1f}s)")
        self.f, self.w, self.G, self.x, self.sig, self.a = f, w, G, x, sig, a
        self.timing["metric"] = time.time() - T0
        return f, w, G

    @staticmethod
    def _gamma_y_formula():
        x, Y, sg = sp.symbols("x Y sg")
        f, fx, fy, w, wx, wy = sp.symbols("f fx fy w wx wy")
        s = sp.Symbol("s")   # s = sqrt((x^2-1)(1-y^2))
        rho = sg * s
        # Jacobian d(rho,z)/d(x,y) with rho = sg*s, z = sg*x*y
        rho_x = sg * x * (1 - Y**2) / s
        rho_y = -sg * Y * (x**2 - 1) / s
        z_x, z_y = sg * Y, sg * x
        J = sp.Matrix([[rho_x, rho_y], [z_x, z_y]])
        Jinv = J.inv()
        def grads(Fx, Fy):
            v = Jinv.T * sp.Matrix([Fx, Fy])
            return v[0], v[1]
        fr, fz = grads(fx, fy)
        wr, wz = grads(wx, wy)
        g_rho = rho / (4 * f**2) * (fr**2 - fz**2) - f**2 / (4 * rho) * (wr**2 - wz**2)
        g_z = rho / (2 * f**2) * fr * fz - f**2 / (2 * rho) * wr * wz
        gy = g_rho * rho_y + g_z * z_y
        gy = sp.together(sp.expand(gy))
        gy = gy.subs(s**2, (x**2 - 1) * (1 - Y**2))
        gy = sp.cancel(sp.expand(gy))
        gy = gy.subs(s**2, (x**2 - 1) * (1 - Y**2))
        gy = sp.cancel(gy)
        assert not gy.has(s), "sqrt did not cancel in gamma_y"
        return gy

    # ---------------- shell embeddings ----------------
    def build_shell(self):
        F, N, y, P = self.F, self.N, self.y, self.P
        M = N // 2
        X = TS(F, N)     # eps on the shell
        Rr = TS(F, N)    # inner radius - 9/4
        Yt = TS(F, N)    # inner y - y
        L0 = self.L0
        def poly(base, m, count, prefactor=1):
            e = sum(P[f"{base}{2*m}_{2*n}"] * y**(2 * n) for n in range(count))
            if GEN["logs"]:
                e += sum(P[f"{base}{2*m}_{2*n}L{k}"] * y**(2 * n) * L0**k for k in range(1, m + 1) for n in range(count))
            return prefactor * e
        for m in range(1, M + 1):
            X = X + TS(F, N, {(2 * m, 0): poly("x", m, _deg(m) + 1)})
            Rr = Rr + TS(F, N, {(2 * m, 0): poly("r", m, _deg(m) + 1)})
            Yt = Yt + TS(F, N, {(2 * m, 0): y * (1 - y**2) * sum(P[f"d{2*m}_{j}"] * y**(2 * j) for j in range(_deg(m)))
                                + (y * (1 - y**2) * sum(P[f"d{2*m}_{2*j}L{k}"] * y**(2 * j) * L0**k for k in range(1, m + 1) for j in range(_deg(m))) if GEN["logs"] else 0)})
        A0 = Qr(1, 3) / self.sK if self.interior == "ads" else F(Qr(1, 3))
        A = TS(F, N, {(0, 0): F(A0)})
        for m in range(1, M + 1):
            A = A + TS(F, N, {(2 * m, 0): P[f"A{2*m}"]})
        Om = TS(F, N)
        for m in range(0, M + 1):
            c_ = P[f"Om{2*m+1}"]
            if self.omega_y:
                c_ = c_ + sum(P[f"Om{2*m+1}_{2*n}"] * y**(2 * n) for n in range(1, m + 1))
            Om = Om + TS(F, N, {(2 * m + 1, 0): c_})
        self.X, self.Rr, self.Yt, self.A, self.Om = X, Rr, Yt, A, Om
        return X, Rr, Yt, A, Om

    # ---------------- junction quantities ----------------
    def build_junction(self):
        F, N, y = self.F, self.N, self.y
        T0 = time.time()
        Kf, hf, S = exterior_formulas()
        X = self.X
        Xm = X.lift(self.Nm)
        on = lambda s: s.subs_eps(Xm).truncate(N)     # restrict a (a,eps)-series to the shell
        env = {S["f"]: on(self.f), S["fx"]: on(self.f.d_eps()), S["fy"]: on(self.f.d_y()),
               S["w"]: on(self.w), S["wx"]: on(self.w.d_eps()), S["wy"]: on(self.w.d_y()),
               S["G"]: on(self.G), S["Gx"]: on(self.G.d_eps()), S["Gy"]: on(self.G.d_y()),
               S["x"]: on(self.x), S["Y"]: y, S["sg"]: self.sig.truncate(N),
               S["Xp"]: X.d_y(), S["Xpp"]: X.d_y().d_y()}
        cache = {}
        Kout = [[eval_series(Kf[i, j], env, F, N, cache) for j in range(3)] for i in range(3)]
        hout = [[eval_series(hf[i, j], env, F, N, cache) for j in range(3)] for i in range(3)]
        self.log(f"  exterior K, h  ({time.time()-T0:.1f}s)")
        Ki, hi, S2 = interior_formulas()
        Rs = self.Rr + Qr(9, 4)
        Ys = self.Yt + self.c(y)
        env2 = {S2["r"]: Rs, S2["yt"]: Ys, S2["kk"]: self.kk, S2["A"]: self.A, S2["Om"]: self.Om,
                S2["Rp"]: Rs.d_y(), S2["Rpp"]: Rs.d_y().d_y(), S2["Yp"]: Ys.d_y(), S2["Ypp"]: Ys.d_y().d_y()}
        cache = {}
        Kin = [[eval_series(Ki[i, j], env2, F, N, cache) for j in range(3)] for i in range(3)]
        hin = [[eval_series(hi[i, j], env2, F, N, cache) for j in range(3)] for i in range(3)]
        self.log(f"  interior K, h  ({time.time()-T0:.1f}s)")
        # inverse of induced metric (outer), block (t,phi) + yy
        h = hout
        det = h[0][0] * h[2][2] - h[0][2] * h[0][2]
        idet = det.inv()
        hinv = [[None] * 3 for _ in range(3)]
        hinv[0][0] = h[2][2] * idet
        hinv[2][2] = h[0][0] * idet
        hinv[0][2] = hinv[2][0] = -h[0][2] * idet
        hinv[1][1] = h[1][1].inv()
        trace_diff = TS(F, N)
        for i in range(3):
            for j in range(3):
                if hinv[i][j] is not None:
                    trace_diff = trace_diff + hinv[i][j] * (Kout[i][j] - Kin[i][j])
        self.Kout, self.Kin, self.hout, self.hin, self.hinv = Kout, Kin, hout, hin, hinv
        self.eqs = {
            "h_tt": hout[0][0] - hin[0][0],
            "h_tphi": hout[0][2] - hin[0][2],
            "h_phiphi": hout[2][2] - hin[2][2],
            "h_yy": hout[1][1] - hin[1][1],
            "trK": trace_diff,
        }
        self.timing["junction"] = time.time() - T0
        return self.eqs

    # ---------------- solving ----------------
    def _coeff_equations(self, ser, order):
        """coefficient equations (sympy exprs) of the a^order term, split by powers of y and of L0 = ln(25/16-y^2)."""
        v = ser.coeff(order, 0)
        if not v:
            return []
        num = v.numer
        gens = self.F.ring.gens
        iy = 0; iL = 4 if len(gens) > 4 and str(gens[4]) == "L0" else None
        out = {}
        for mon, c in num.terms():
            rest = list(mon); rest[iy] = 0
            key = (mon[iy], mon[iL] if iL is not None else 0)
            if iL is not None: rest[iL] = 0
            out.setdefault(key, self.F.ring.zero)
            out[key] += self.F.ring({tuple(rest): c})
        return [sp.expand(e.as_expr()) for e in out.values() if e]

    def solve(self):
        N = self.N
        M = N // 2
        sol = {}
        T0 = time.time()
        for m in range(0, M + 1):
            unk = [sp.Symbol(n) for n in stage_unknowns(m) if n in self.pnames and (self.omega_y or "_" not in n or not n.startswith("Om"))]
            eqs = []
            for name, ser in self.eqs.items():
                for order in (2 * m, 2 * m + 1):
                    if order > N:
                        continue
                    for e in self._coeff_equations(ser, order):
                        e = sp.expand(e.subs(sol))
                        if e != 0:
                            eqs.append(e)
            # linear system in unk
            if not unk:
                assert all(sp.simplify(e) == 0 for e in eqs), "stage %d inconsistent" % m
                continue
            Amat, bvec = sp.linear_eq_to_matrix(eqs, unk)
            rank = Amat.rank()
            self.log(f"stage {m}: {len(eqs)} equations, {len(unk)} unknowns, rank {rank}")
            res = sp.linsolve((Amat, bvec), unk)
            if res == sp.EmptySet:
                self.log(f"   stage {m}: INCONSISTENT ({len(eqs)} eqs, rank {rank}, {len(unk)} unknowns)")
                self.solution = {str(k): v for k, v in sol.items()}
                return self.solution
            (vals,) = list(res)
            for u, v in zip(unk, vals):
                v = sp.simplify(v)
                if v.free_symbols & set(unk):
                    self.log(f"   {u} left free")
                sol[u] = v
            # substitute solved into pending dict
            sol = {k: sp.simplify(v.subs(sol)) for k, v in sol.items()}
            self.log(f"   done ({time.time()-T0:.1f}s)")
        self.solution = {str(k): v for k, v in sol.items()}
        return self.solution

    # ---------------- results ----------------
    def shell_shape(self):
        """x(y) = 5/4 + sum a^{2m} (...) with solved coefficients, as sympy expr."""
        a, y = sp.symbols("a y")
        expr = Qr(5, 4)
        for m in range(1, self.N // 2 + 1):
            for n in range(m + 1):
                expr += a**(2 * m) * y**(2 * n) * self.solution[f"x{2*m}_{2*n}"]
        return expr

    def run(self):
        self.log(f"=== black shell to order a^{self.N}  (interior = {self.interior}) ===")
        self.build_metric()
        self.build_shell()
        self.build_junction()
        return self.solve()

    def radii(self):
        """polar and equatorial Boyer-Lindquist radii r = m + sigma x(y), m = 1, as sympy series in a."""
        a, y = sp.symbols("a y")
        xs = self.shell_shape()
        # sigma = sqrt(1 - a^2) as a truncated polynomial
        sig = sum(sp.binomial(sp.Rational(1, 2), n) * (-a**2)**n for n in range(self.N // 2 + 1))
        def trunc(e):
            e = sp.expand(e)
            return sum(e.coeff(a, i) * a**i for i in range(self.N + 1))
        r = 1 + sig * xs
        return trunc(r.subs(y, 1)), trunc(r.subs(y, 0))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("-N", type=int, default=2, help="order in a (even)")
    ap.add_argument("--interior", default="mink", choices=["mink", "ads"])
    ap.add_argument("--omega_y", action="store_true", help="latitude-dependent gluing angular velocity (authors' scheme)")
    args = ap.parse_args()
    bs = BlackShell(args.N, interior=args.interior, omega_y=args.omega_y)
    sol = bs.run()
    ln3, ln2 = sp.Symbol("ln3"), sp.Symbol("ln2")
    num = {ln3: sp.log(3), ln2: sp.log(2)}
    print("\n--- solution (m = 1) ---")
    for k, v in sol.items():
        print(f"{k:8s} = {sp.N(v.subs(num), 10)}")
    print("\nshell x(y) =", sp.N(bs.shell_shape().subs(num), 6))
    rp, re = bs.radii()
    print("r_polar      =", sp.N(rp.subs(num), 6))
    print("r_equatorial =", sp.N(re.subs(num), 6))
