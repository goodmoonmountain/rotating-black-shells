"""
Perturbative Ernst solver about Schwarzschild (prolate coords, sigma = 1, m = 1), field-based.
xi = 1/x + sum_n a^n (u_n + i v_n),  u_n even in y, v_n odd in y, in span{ y^j x^i Q^k } (i may be < 0).
Free decaying modes: mq{n}_{l} (even n, even l) and jc{n}_{l} (odd n, odd l).
Conventions: jc1_1 = -1 (Kerr normalisation, set here).  The mass and spin shifts mq{n}_0 and jc{n>=3}_1 stay symbolic
(normalisation symbols); solvability conditions at later orders may fix some of them (self.fixed). mq{n}_0 is not set
to zero: it is determined by the junction (M(a) is an output); jc{n>=3}_1 = 0 is imposed there by convention (A8).
"""
import sympy as sp, time, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sympy import QQ
from sympy.polys.fields import field

class Ernst:
    def __init__(self, N, keep_monopole=False):
        self.N = N
        self.modes = []
        for n in range(2, N + 1, 2):
            self.modes += [f"mq{n}_{l}" for l in range(2, n + 2, 2)]
        for n in range(3, N + 1, 2):
            self.modes += [f"jc{n}_{l}" for l in range(3, n + 2, 2)]
        for n in range(2, N + 1, 2): self.modes.append(f"mq{n}_0")
        for n in range(3, N + 1, 2): self.modes.append(f"jc{n}_1")
        gens = ["x", "y", "Q"] + self.modes
        self.F, self.x, self.y, self.Q, *ms = field(",".join(gens), QQ)
        self.M = dict(zip(self.modes, ms))
        self.x2m1 = self.x**2 - 1
        self.T0 = time.time()
        self.norm_syms = []; self.fixed = {}

    # calculus on field elements (Q = (1/2) ln((x+1)/(x-1)),  dQ/dx = -1/(x^2-1))
    def Dx(self, e): return e.diff(self.x) - e.diff(self.Q) / self.x2m1
    def Dy(self, e): return e.diff(self.y)
    def lap(self, e): return self.Dx(self.x2m1 * self.Dx(e)) + self.Dy((1 - self.y**2) * self.Dy(e))
    def dot(self, e, g): return self.x2m1 * self.Dx(e) * self.Dx(g) + (1 - self.y**2) * self.Dy(e) * self.Dy(g)

    # ---------------------------------------------------------------- GCD-free source construction
    # Every intermediate quantity has the form num / (c x^p (x^2-1)^q); we keep (num, p, q) and never cancel.
    class _PD:
        __slots__ = ("n", "p", "q")
        def __init__(s, n, p, q): s.n, s.p, s.q = n, p, q

    def _pd_setup(self):
        R = self.F.ring; self._R = R
        self._xg, self._yg, self._Qg = R.gens[0], R.gens[1], R.gens[2]
        self._s = self._xg**2 - 1
        self._xp = {0: R.one}; self._sp = {0: R.one}
    def _xpow(self, k):
        if k not in self._xp: self._xp[k] = self._xg**k
        return self._xp[k]
    def _spow(self, k):
        if k not in self._sp: self._sp[k] = self._s**k
        return self._sp[k]
    def _to_pd(self, fe):
        P = self._PD
        num, den = fe.numer, fe.denom
        if not num: return P(self._R.zero, 0, 0)
        p = min(m[0] for m in den.monoms()); q = den.degree(self._xg) - p
        assert q % 2 == 0; q //= 2
        c = den.exquo(self._xpow(p) * self._spow(q))
        assert c.is_ground, f"unexpected denominator {den}"
        return P(num.quo_ground(c.LC), p, q)
    def _from_pd(self, e):
        n, p, q = e.n, e.p, e.q
        if not n: return self.F.zero
        while p > 0 and min(m[0] for m in n.monoms()) > 0: n = n.exquo(self._xg); p -= 1
        while q > 0:
            qq, r = n.div(self._s)
            if r: break
            n = qq; q -= 1
        return self.F.new(n, self._xpow(p) * self._spow(q))
    def _norm(self, n, p, q):
        if p < 0: n = n * self._xpow(-p); p = 0
        if q < 0: n = n * self._spow(-q); q = 0
        return self._PD(n, p, q)
    def _add(self, a, b, sign=1):
        if not b.n: return a
        if not a.n: return self._PD(b.n if sign > 0 else -b.n, b.p, b.q)
        p, q = max(a.p, b.p), max(a.q, b.q)
        na = a.n * self._xpow(p - a.p) * self._spow(q - a.q)
        nb = b.n * self._xpow(p - b.p) * self._spow(q - b.q)
        return self._PD(na + nb if sign > 0 else na - nb, p, q)
    def _mul(self, a, b):
        if not a.n or not b.n: return self._PD(self._R.zero, 0, 0)
        return self._PD(a.n * b.n, a.p + b.p, a.q + b.q)
    def _scal(self, a, c): return self._PD(a.n * c, a.p, a.q)
    def _Dx(self, e):
        n, p, q = e.n, e.p, e.q
        if not n: return e
        x, s = self._xg, self._s
        top = (s * n.diff(x) - n.diff(self._Qg)) * x - p * s * n - 2 * q * x**2 * n
        return self._PD(top, p + 1, q + 1)
    def _Dy(self, e): return self._PD(e.n.diff(self._yg), e.p, e.q)
    def _lap(self, e):
        oy = 1 - self._yg**2
        t1 = self._Dx(self._norm(self._Dx(e).n, self._Dx(e).p, self._Dx(e).q - 1))
        dy = self._Dy(e); t2 = self._Dy(self._PD(oy * dy.n, dy.p, dy.q))
        return self._add(t1, t2)
    def _dot(self, e, g):
        oy = 1 - self._yg**2
        ex, gx = self._Dx(e), self._Dx(g)
        t1 = self._norm(ex.n * gx.n, ex.p + gx.p, ex.q + gx.q - 1)
        ey, gy = self._Dy(e), self._Dy(g)
        t2 = self._PD(oy * ey.n * gy.n, ey.p + gy.p, ey.q + gy.q)
        return self._add(t1, t2)

    def ernst_coeff(self, U, V, n):
        """a^n coefficient of E = (xi xi* - 1) lap xi - 2 xi* (grad xi)^2 with xi = sum a^k (U_k + i V_k), k < n.
        Returns (real, imag) field elements. Intermediate algebra is GCD-free (denominators x^p (x^2-1)^q tracked)."""
        if not hasattr(self, "_R"): self._pd_setup()
        A, M = self._add, self._mul
        R_ = {k: self._to_pd(v) for k, v in U.items() if k < n and v}
        I_ = {k: self._to_pd(v) for k, v in V.items() if k < n and v}
        zero = self._PD(self._R.zero, 0, 0)
        def conv(X, Y, deg):
            out = {}
            for i, a in X.items():
                for j, b in Y.items():
                    if i + j <= deg: out[i + j] = A(out[i + j], M(a, b)) if i + j in out else M(a, b)
            return out
        def coef(X, Y, deg):
            tot = zero
            for i, a in X.items():
                if deg - i in Y: tot = A(tot, M(a, Y[deg - i]))
            return tot
        mod = conv(R_, R_, n)
        for k, v in conv(I_, I_, n).items(): mod[k] = A(mod[k], v) if k in mod else v
        mod[0] = A(mod.get(0, zero), self._PD(self._R.one, 0, 0), sign=-1)
        lapR = {k: self._lap(v) for k, v in R_.items()}; lapI = {k: self._lap(v) for k, v in I_.items()}
        gR = {}; gI = {}
        for i in range(n):
            for j in range(n):
                if i + j <= n:
                    k = i + j
                    if i in R_ and j in R_: gR[k] = A(gR.get(k, zero), self._dot(R_[i], R_[j]))
                    if i in I_ and j in I_: gR[k] = A(gR.get(k, zero), self._dot(I_[i], I_[j]), sign=-1)
                    if i in R_ and j in I_: gI[k] = A(gI.get(k, zero), self._scal(self._dot(R_[i], I_[j]), 2))
        xiIm = {k: self._scal(v, -1) for k, v in I_.items()}
        ER = A(coef(mod, lapR, n), self._scal(A(coef(R_, gR, n), coef(xiIm, gI, n), sign=-1), 2), sign=-1)
        EI = A(coef(mod, lapI, n), self._scal(A(coef(R_, gI, n), coef(xiIm, gR, n)), 2), sign=-1)
        return self._from_pd(ER), self._from_pd(EI)

    def legendre_project(self, e):
        """field element polynomial in y -> dict l -> coefficient of P_l(y) (field elements)."""
        y = self.y
        num, den = e.numer, e.denom
        yg = self.F.ring.gens[1]
        deg = num.degree(yg)
        cs = {}
        for mon, c in num.terms():
            rest = list(mon); rest[1] = 0
            cs.setdefault(mon[1], self.F.ring.zero)
            cs[mon[1]] += self.F.ring({tuple(rest): c})
        # y^j = sum_l A_{jl} P_l ; invert via sympy
        ys = sp.Symbol('ys')
        out = {}
        coeffs = {j: self.F(cs[j]) / self.F(den) for j in cs}
        for j, cj in coeffs.items():
            # expand ys^j in Legendre: ys^j = sum_l b_l P_l(ys)
            cl = sp.symbols(f'lb0:{j + 1}')
            comb = sum(cl[l] * sp.legendre(l, ys) for l in range(j + 1))
            sol = sp.solve(sp.Poly(sp.expand(comb - ys**j), ys).coeffs(), cl, dict=True)[0]
            for l in range(j + 1):
                b = sol.get(cl[l], 0)
                if b != 0:
                    out[l] = out.get(l, self.F.zero) + cj * self.F(sp.Rational(b))
        return {l: v for l, v in out.items() if v}

    def L_op(self, h, l, part):
        x, Q = self.x, self.Q
        xi0 = 1 / x
        lap0 = self.Dx(self.x2m1 * self.Dx(xi0)); g0 = self.x2m1 * self.Dx(xi0)**2
        sgn = -1 if part == "re" else 1
        t = (xi0**2 - 1) * (self.Dx(self.x2m1 * self.Dx(h)) - l * (l + 1) * h) - 4 * xi0 * self.x2m1 * self.Dx(xi0) * self.Dx(h) + sgn * 2 * h * g0
        if part == "re": t = t + 2 * xi0 * h * lap0
        return t

    # ------------------------------------------------------------------ fast exact operator columns
    @staticmethod
    def _col(k, i, l, part, P):
        """x^P (x^2-1)^3 * L_l[Q^k x^i] as dict (xpow, Qpow) -> QQ, from the closed form of the linearised
        operator about xi0 = 1/x (lap0 = -2/x^3, (grad xi0)^2 = (x^2-1)/x^4):
        L = (x^-2 - 1)(D(sDh) - l(l+1)h) + 4 x^-3 s Dh + sgn 2 s x^-4 h  [- 4 x^-4 h if re],  s = x^2-1, sgn = -1 (re), +1 (im).
        Terms are kept as (Qpow, xpow, spow) with spow the power of s (may be negative)."""
        def add(d, key, c):
            if c:
                v = d.get(key, QQ(0)) + c
                if v: d[key] = v
                else: d.pop(key, None)
        def D(h):                       # d/dx with dQ/dx = -1/s
            out = {}
            for (q, xp, sp_), c in h.items():
                if q: add(out, (q - 1, xp, sp_ - 1), -q * c)
                if xp: add(out, (q, xp - 1, sp_), xp * c)
                if sp_: add(out, (q, xp + 1, sp_ - 1), 2 * sp_ * c)
            return out
        def mul(h, dx, ds, f=1):
            return {(q, xp + dx, sp_ + ds): f * c for (q, xp, sp_), c in h.items()}
        def plus(*hs):
            out = {}
            for h in hs:
                for key, c in h.items(): add(out, key, c)
            return out
        h = {(k, i, 0): QQ(1)}
        Dh = D(h); inner = plus(D(mul(Dh, 0, 1)), mul(h, 0, 0, -l * (l + 1)))
        sgn = -1 if part == "re" else 1
        t = plus(mul(inner, -2, 0), mul(inner, 0, 0, -1), mul(Dh, -3, 1, 4), mul(h, -4, 1, 2 * sgn))
        if part == "re": t = plus(t, mul(h, -4, 0, -4))
        # multiply by x^P s^3 and expand s^m (m >= 0) binomially: s^m = sum_j C(m,j) x^{2j} (-1)^{m-j}
        out = {}
        from math import comb
        for (q, xp, sp_), c in t.items():
            m = sp_ + 3
            assert m >= 0, "denominator left"
            for j in range(m + 1):
                key = (xp + P + 2 * j, q)
                assert key[0] >= 0, "negative x power left"
                v = out.get(key, QQ(0)) + c * comb(m, j) * (-1)**(m - j)
                if v: out[key] = v
                else: out.pop(key, None)
        return out


    def fast_from_expr(self, e):
        """sympy expression -> field element without sympy's term-by-term rebuilding (which cancels the fraction after
        every single addition and is quadratic in the number of terms).  Handles sums of monomials
        c * x^i * y^j * Q^k * prod(mode^e) with integer i (possibly negative); anything else falls back to from_expr."""
        F = self.F; R = F.ring
        gsyms = [sp.Symbol(str(g)) for g in R.gens]; idx = {s_: i for i, s_ in enumerate(gsyms)}
        e = sp.expand(e)
        if e == 0: return F.zero
        terms = []; xmin = 0
        for t in sp.Add.make_args(e):
            c, rest = t.as_coeff_Mul()
            if not c.is_Rational: return F.from_expr(e)
            ex = [0] * len(gsyms)
            for b, p in rest.as_powers_dict().items():
                if b == 1: continue
                if b not in idx or not p.is_Integer: return F.from_expr(e)
                p = int(p)
                if p < 0 and idx[b] != 0: return F.from_expr(e)
                ex[idx[b]] += p
            xmin = min(xmin, ex[0]); terms.append((ex, c))
        d = {}
        for ex, c in terms:
            ex = tuple([ex[0] - xmin] + ex[1:])
            d[ex] = d.get(ex, 0) + c
        num = R.from_dict({k: R.domain.convert(v) for k, v in d.items() if v != 0})
        if not num: return F.zero
        p = -xmin
        while p > 0 and min(m[0] for m in num.monoms()) > 0:     # strip common powers of x
            num = num.exquo(R.gens[0]); p -= 1
        return F.new(num, R.gens[0]**p) if p else F.new(num, R.one)

    def solve_l(self, n, l, part, src_l):
        """solve L_l[h] = -src_l with ansatz h = sum c_{k,i} Q^k x^i; return field element with one named mode (if any).
        Same algorithm as before; operator columns from the closed form, linear solve by exact RREF over QQ
        (RREF is unique, so pivots/free variables and hence the solution are identical to sympy.linsolve)."""
        from sympy.polys.matrices import DomainMatrix
        x, Q, F = self.x, self.Q, self.F
        K = n; imin = -(2 * n + 4); imax = 2 * n + 3
        basis = [(k, i) for k in range(K + 1) for i in range(imin, imax + 1)]
        P = 2 * n + 10
        scale = x**P * self.x2m1**3
        if not hasattr(self, "_colcache"): self._colcache = {}
        colm = []
        for (k, i) in basis:
            key = (k, i, l, part, P)
            if key not in self._colcache: self._colcache[key] = self._col(k, i, l, part, P)
            colm.append(self._colcache[key])
        def tomono(e):     # rhs only: field element -> dict (xpow, Qpow) -> sympy expr in mode symbols
            e = e * scale
            yg = F.ring.gens
            assert all(e.denom.degree(g) == 0 for g in yg), f"denominator left: {e.denom}"
            dconst = sp.Rational(e.denom.as_expr())
            out = {}
            gsyms = [sp.Symbol(str(g)) for g in F.ring.gens]
            for mon, c in e.numer.terms():
                assert mon[1] == 0, "y left in projected source"
                key = (mon[0], mon[2])
                coef = sp.Rational(int(c.numerator), int(c.denominator)) / dconst
                for gsym, ex in zip(gsyms[3:], mon[3:]):
                    if ex: coef *= gsym**ex
                out[key] = out.get(key, 0) + coef
            return out
        rhs = tomono(-src_l) if src_l is not None and src_l != 0 else {}
        cs = sp.symbols(f'c0:{len(basis)}')
        nb = len(basis)

        def rref_solve(rhs):
            monos = set()
            for d in colm: monos |= set(d.keys())
            monos |= set(rhs.keys())
            midx = {m: r for r, m in enumerate(sorted(monos))}
            # decompose rhs into monomials in the mode symbols -> extra columns
            msyms = sorted(set().union(*[sp.sympify(c).free_symbols for c in rhs.values()]) if rhs else set(), key=str)
            bpolys = {mon: sp.Poly(c, *msyms) if msyms else sp.Poly(c, sp.Symbol('_dummy')) for mon, c in rhs.items()}
            bmons = sorted({m for p in bpolys.values() for m in p.as_dict()})
            bidx = {m: nb + j for j, m in enumerate(bmons)}
            rows = {}
            for j, d in enumerate(colm):
                for mon, c in d.items(): rows.setdefault(midx[mon], {})[j] = c
            for mon, p in bpolys.items():
                for m, c in p.as_dict().items(): rows.setdefault(midx[mon], {})[bidx[m]] = QQ(int(sp.numer(c)), int(sp.denom(c)))
            M = DomainMatrix(rows, (len(midx), nb + len(bmons)), QQ)
            R, piv = M.rref(); Rd = R.to_sdm()
            def bexpr(rowd):
                e = 0
                for col, c in rowd.items():
                    if col >= nb:
                        mon = bmons[col - nb]
                        term = sp.Rational(int(c.numerator), int(c.denominator))
                        for s_, ex in zip(msyms, mon): term *= s_**ex
                        e += term
                return e
            incons = [sp.expand(bexpr(Rd.get(r, {}))) for r, p in enumerate(piv) if p >= nb]
            if incons: return None, incons
            pivset = set(piv)
            vals = list(cs)
            for r, p in enumerate(piv):
                rowd = Rd.get(r, {})
                e = bexpr(rowd)
                for col, c in rowd.items():
                    if col < nb and col != p: e -= sp.Rational(int(c.numerator), int(c.denominator)) * cs[col]
                vals[p] = e
            return vals, None

        vals, conds = rref_solve(rhs)
        if vals is None:
            # solvability conditions -> equations for normalisation symbols
            conds = [c for c in conds if c != 0]
            unk = [u for u in self.norm_syms if any(c.has(u) for c in conds)]
            assert unk, f"order {n} {part} l={l}: inconsistent with no normalisation freedom: {conds[:2]}"
            fix = sp.solve(conds, unk, dict=True)
            assert fix, f"order {n} {part} l={l}: cannot satisfy solvability conditions"
            fix = fix[0]
            print(f"   solvability at order {n} l={l} fixes {fix}", flush=True)
            self.fixed.update(fix)
            rhs = {k: sp.expand(sp.sympify(v).subs(fix)) for k, v in rhs.items()}
            rhs = {k: v for k, v in rhs.items() if v != 0}
            vals, conds = rref_solve(rhs)
            assert vals is not None
        hexpr = sum(v * sp.Symbol('Q')**k * sp.Symbol('x')**i for v, (k, i) in zip(vals, basis))
        hexpr = sp.expand(hexpr)
        free = sorted(hexpr.free_symbols & set(cs), key=str)
        # decaying condition
        conds = self.decaying(hexpr)
        if conds and free:
            A2, b2 = sp.linear_eq_to_matrix(conds, free)
            s2 = sp.linsolve((A2, b2), free)
            assert s2 != sp.EmptySet, f"order {n} {part} l={l}: cannot make decaying"
            hexpr = sp.expand(hexpr.subs(dict(zip(free, list(s2)[0]))))
            free = sorted(hexpr.free_symbols & set(cs), key=str)
        elif conds:
            raise RuntimeError(f"order {n} {part} l={l}: particular solution not decaying: {conds}")
        name = None
        if free:
            assert len(free) == 1, f"order {n} {part} l={l}: {len(free)} free modes"
            name = f"{'mq' if part=='re' else 'jc'}{n}_{l}"
            if part == "im" and l == 1 and n == 1:
                hexpr = sp.expand(hexpr.subs(free[0], -1))
            elif (part == "re" and l == 0) or (part == "im" and l == 1):
                hexpr = hexpr.subs(free[0], sp.Symbol(name)); self.norm_syms.append(sp.Symbol(name))
            else:
                hexpr = hexpr.subs(free[0], sp.Symbol(name))
        return self.fast_from_expr(hexpr)

    def asym_coeff(self, hexpr, p, nmax=12):
        """coefficient of x^-p in the large-x expansion of hexpr (Q expanded)."""
        z = sp.Symbol('z'); xs, Qs = sp.Symbol('x'), sp.Symbol('Q')
        Qser = sum(z**(2 * k + 1) / (2 * k + 1) for k in range(nmax))
        e = sp.expand(hexpr.subs(Qs, Qser).subs(xs, 1 / z))
        return sp.expand(e.coeff(z, p))

    def decaying(self, hexpr, nmax=None):
        """conditions for decay at large x: coefficients of z^p, p <= 0, of hexpr(x = 1/z, Q = artanh z).
        Exact (the former version truncated Q at z^19, which is inexact once the ansatz reaches Q^k x^i with i - k >= 20,
        i.e. from order 10 on)."""
        from decay_check import growing
        return list(growing(hexpr).values())

    def run(self, resume=True):
        F = self.F
        U = {0: 1 / self.x}; V = {}
        start = 1
        import os, pickle
        ck = f"./ernst_ckpt_N{self.N}.pkl"
        if resume and os.path.exists(ck):
            Ue, Ve, _ = pickle.load(open(ck, "rb"))
            U = {k: self.fast_from_expr(v) for k, v in Ue.items()}; V = {k: self.fast_from_expr(v) for k, v in Ve.items()}
            start = max(list(U) + list(V)) + 1
            print(f"resuming from checkpoint at order {start-1}", flush=True)
        for n in range(start, self.N + 1):
            ER, EI = self.ernst_coeff(U, V, n)
            if n % 2 == 0:
                proj = self.legendre_project(ER)
                tot = F.zero
                for l in range(0, n + 2, 2):
                    h = self.solve_l(n, l, "re", proj.get(l))
                    tot = tot + h * F.from_expr(sp.legendre(l, sp.Symbol('y')))
                U[n] = tot
                assert not self.legendre_project(EI), "odd part at even order"
            else:
                proj = self.legendre_project(EI)
                tot = F.zero
                for l in range(1, n + 2, 2):
                    h = self.solve_l(n, l, "im", proj.get(l))
                    tot = tot + h * F.from_expr(sp.legendre(l, sp.Symbol('y')))
                V[n] = tot
            if self.fixed:
                sub = {sp.Symbol(str(k)): v for k, v in self.fixed.items()}
                for d in (U, V):
                    for k in d:
                        d[k] = self.fast_from_expr(sp.expand(d[k].as_expr().subs(sub)))
            print(f"order {n} done ({time.time()-self.T0:.0f}s)", flush=True)
            try:
                import pickle
                pickle.dump(({k: v.as_expr() for k, v in U.items()}, {k: v.as_expr() for k, v in V.items()}, self.modes), open(f"./ernst_ckpt_N{self.N}.pkl", "wb"))
            except Exception as e:
                print("checkpoint failed:", e)
        self.U, self.V = U, V
        return U, V

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    E = Ernst(N); E.run()
    for n in range(1, N + 1):
        print(n, "u:", E.U.get(n, 0), " v:", E.V.get(n, 0))
