import sympy as sp, pickle, sys
from fractions import Fraction
from math import comb
x, Q = sp.symbols('x Q')
def qpow(k, M):
    """coefficients of (Q/z)^k = (artanh z / z)^k in powers z^{2m}, m = 0..M (exact)"""
    base = [Fraction(1, 2 * m + 1) for m in range(M + 1)]; out = [Fraction(1)] + [Fraction(0)] * M
    for _ in range(k): out = [sum(out[a] * base[m - a] for a in range(m + 1)) for m in range(M + 1)]
    return out
def growing(e):
    """exact coefficients of z^p, p <= 0, in e(x = 1/z, Q = artanh z)"""
    d = {}; cache = {}
    for t in sp.Add.make_args(sp.expand(e)):
        c, rest = t.as_independent(x, Q); pw = rest.as_powers_dict(); k = int(pw.get(Q, 0)); i = int(pw.get(x, 0))
        if i - k < 0: continue
        M = (i - k) // 2
        if (k, M) not in cache: cache[(k, M)] = qpow(k, M)
        for m, s in enumerate(cache[(k, M)]):
            p = k - i + 2 * m
            if p <= 0 and s: d[p] = d.get(p, 0) + c * sp.Rational(s.numerator, s.denominator)
    return {p: sp.expand(v) for p, v in d.items() if sp.expand(v) != 0}
if __name__ == "__main__":
    U, V, _ = pickle.load(open(sys.argv[1], "rb"))
    for name, D in (("U", U), ("V", V)):
        for n, e in sorted(D.items()):
            g = growing(e); print(name, n, "OK" if not g else {p: str(v)[:80] for p, v in g.items()}, flush=True)
