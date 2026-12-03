"""Perturbative results (../perturbative/results): chi-series of observables, and an evaluator of the exterior metric.
The a^n terms of the Ernst potential are converted once into numeric monomial tables y^j Q^k x^i (Q = artanh 1/x) with the
mode amplitudes substituted (cached in results/pert_sparse_N{N}.pkl), then re-expanded in chi exactly as areal.py does."""
import os, pickle, numpy as np, mpmath
PERT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'perturbative', 'results')
HERE = os.path.dirname(os.path.abspath(__file__))


def series(N=14):
    """observable chi-series (coefficients in chi^2): multipole ratios to Kerr, invariant radii, ergo onset"""
    mp = pickle.load(open(os.path.join(PERT, f'multipoles_N{N}.pkl'), 'rb'))
    ar = pickle.load(open(os.path.join(PERT, f'areal_N{N}.pkl'), 'rb'))
    return dict(M2_ratio=mp['M2'], J3_ratio=mp['J3'], M4_ratio=mp['M4'], J5_ratio=mp.get('J5'),
                Ceq=[float(c) for c in ar['coef']['eq']], Cpol=[float(c) for c in ar['coef']['pol']],
                R_area=[float(c) for c in ar['coef']['area']], chi_ergo=ar['chi_ergo'])


def evaluate(coefs, chi):
    return sum(float(c) * chi**(2 * k) for k, c in enumerate(coefs))


def _build_tables(N):
    import sympy as sp
    x, y, Q = sp.symbols("x y Q")
    vals = {sp.Symbol(k): float(mpmath.mpf(s)) for k, s in pickle.load(open(os.path.join(PERT, f"nummp_N{N}.pkl"), "rb")).items()}
    _, _, modes, Ue, Ve = pickle.load(open(os.path.join(PERT, f"ernst_N{N}.pkl"), "rb"))
    out = {}
    for n in range(N + 1):
        for part, D in (("U", Ue), ("V", Ve)):
            if n not in D: continue
            num, den = sp.fraction(D[n]); dpw = den.as_powers_dict(); den_x = int(dpw.get(x, 0)); dc = float(den / x**den_x)
            table = {}
            for term in sp.Add.make_args(num):
                c, rest = term.as_independent(x, y, Q); pw = rest.as_powers_dict()
                key = (int(pw.get(y, 0)), int(pw.get(Q, 0)), int(pw.get(x, 0)) - den_x)
                table[key] = table.get(key, 0.0) + float(c.xreplace(vals)) / dc
            out[(part, n)] = table
    return out


class PertExterior:
    """xi(x, y) as a truncated chi-series, x, y prolate coordinates with sigma = 1 (m = 1 at a = 0)"""
    def __init__(self, N=14):
        cache = os.path.join(HERE, 'results', f'pert_sparse_N{N}.pkl')
        if not os.path.exists(cache):
            print("building monomial tables from ernst/nummp (once, a few minutes) ...", flush=True)
            pickle.dump(_build_tables(N), open(cache, 'wb'))
        T = pickle.load(open(cache, 'rb')); self.N = N; self.orders = sorted({n for (_, n) in T})
        self.tab = {k: (np.array(list(v.keys()), int), np.array(list(v.values()))) for k, v in T.items()}
        K = N // 2; Mt = [1.0] + [self._axis('U', 2 * k, 1) for k in range(1, K + 1)]
        Jt = [-self._axis('V', 2 * k + 1, 2) for k in range(K)] + [0.0]
        mul = lambda A, B, n: [sum(A[i] * B[k - i] for i in range(k + 1) if i < len(A) and k - i < len(B)) for k in range(n)]
        def inv(A, n):
            o = [0.0] * n; o[0] = 1 / A[0]
            for k in range(1, n): o[k] = -sum(A[j] * o[k - j] for j in range(1, k + 1) if j < len(A)) / A[0]
            return o
        def comp(A, B, n):
            out = [0.0] * n; P = [1.0] + [0.0] * (n - 1)
            for k in range(min(len(A), n)): out = [o + A[k] * p for o, p in zip(out, P)]; P = mul(P, B, n)
            return out
        phi = mul(Jt, inv(mul(Mt, Mt, K + 1), K + 1), K + 1); psi = [1.0] + [0.0] * K
        for _ in range(K + 3): psi = inv(comp(phi, [0.0] + mul(psi, psi, K + 1)[:K], K + 1), K + 1)
        a_chi = [0.0] * (N + 1)
        for k, c in enumerate(psi):
            if 2 * k + 1 <= N: a_chi[2 * k + 1] = c
        self.apow = {0: [1.0] + [0.0] * N}
        for n in range(1, N + 1): self.apow[n] = mul(self.apow[n - 1], a_chi, N + 1)
        self.M_s = comp(Mt, [0.0] + mul(psi, psi, K + 1)[:K], K + 1)
    def _axis(self, part, n, p):
        if (part, n) not in self.tab: return 0.0
        keys, c = self.tab[(part, n)]; tot = 0.0
        for (j, k, i), cc in zip(keys, c):
            tm = p - k + i
            if tm < 0 or tm % 2: continue
            base = [1.0 / (2 * m + 1) for m in range(tm // 2 + 1)]; out = [1.0] + [0.0] * (tm // 2)
            for _ in range(k): out = [sum(out[a] * base[m - a] for a in range(m + 1)) for m in range(tm // 2 + 1)]
            tot += cc * out[tm // 2]
        return tot
    def M(self, chi):
        """mass in units of sigma at this chi (truncated series)"""
        return sum(c * chi**(2 * k) for k, c in enumerate(self.M_s))
    def f(self, chi, x, y, dps=40):
        """f = -g_tt as a chi-series truncated at chi^N, at one point (extended precision: the monomial form cancels
        strongly at large x; reliable out to Weyl radius ~4M)"""
        mpmath.mp.dps = dps; X = mpmath.mpf(x); Yv = mpmath.mpf(y); q = mpmath.atanh(1 / X)
        T = {}
        for n in self.orders:
            v = mpmath.mpc(0)
            for part, fac in (("U", 1), ("V", 1j)):
                if (part, n) not in self.tab: continue
                keys, c = self.tab[(part, n)]
                v += fac * mpmath.fsum(mpmath.mpf(cc) * Yv**int(j) * q**int(k) * X**int(i) for (j, k, i), cc in zip(keys, c))
            T[n] = v
        Xs = [mpmath.mpc(0)] * (self.N + 1)
        for n, Tn in T.items():
            for p, cc in enumerate(self.apow[n]):
                if cc: Xs[p] += mpmath.mpf(cc) * Tn
        n = self.N + 1; num = [1 - Xs[0]] + [-v for v in Xs[1:]]; den = [1 + Xs[0]] + Xs[1:]
        inv = [None] * n; inv[0] = 1 / den[0]
        for k in range(1, n): inv[k] = -mpmath.fsum(den[j] * inv[k - j] for j in range(1, k + 1)) / den[0]
        E = [mpmath.fsum(num[i] * inv[k - i] for i in range(k + 1)) for k in range(n)]
        return float(mpmath.re(mpmath.fsum(mpmath.mpf(chi)**p * Ep for p, Ep in enumerate(E))))
