"""Exact large-x decay test of a stored exterior, fast enough for orders 13-14 (~1-3 min per order).

    python3 decay_test.py N [orders...]        e.g.  python3 decay_test.py 14 13 14   (default: all orders)
Each order of xi = sum a^n (U_n + i V_n) must vanish as x -> infinity: with z = 1/x and Q = artanh z, every
coefficient of z^p, p <= 0, must be exactly zero. Works on the integer exponent tuples of the polynomial representation
(the term-by-term sympy version in decay_check.py is equivalent but much slower at high order).
"""
import sys, os, pickle, time
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as sp
import ernst2
N = int(sys.argv[1]); want = [int(a) for a in sys.argv[2:]]
_, _, _, U, V = pickle.load(open(f"ernst_N{N}.pkl", "rb"))
E = ernst2.Ernst(N); R = E.F.ring; iQ = [str(g) for g in R.gens].index("Q")
def qpow(k, M):
    base = [Fraction(1, 2 * m + 1) for m in range(M + 1)]; out = [Fraction(1)] + [Fraction(0)] * M
    for _ in range(k): out = [sum(out[a] * base[m - a] for a in range(m + 1)) for m in range(M + 1)]
    return out
ok_all = True
for name, D in (("U", U), ("V", V)):
    for n in sorted(D):
        if want and n not in want: continue
        t = time.time(); fe = E.fast_from_expr(sp.expand(D[n]))
        num, den = fe.numer, fe.denom
        assert len(den.terms()) == 1, "denominator is not a pure power of x"
        p = den.degree(R.gens[0]); cden = Fraction(int(den.LC.numerator), int(den.LC.denominator))
        cache, acc = {}, {}
        for mon, c in num.terms():
            i = mon[0] - p; k = mon[iQ]
            if i - k < 0: continue
            M = (i - k) // 2
            if (k, M) not in cache: cache[(k, M)] = qpow(k, M)
            rest = mon[1:iQ] + mon[iQ + 1:]; cf = Fraction(int(c.numerator), int(c.denominator)) / cden
            for m, s in enumerate(cache[(k, M)]):
                pz = k - i + 2 * m
                if pz <= 0 and s: acc[(pz, rest)] = acc.get((pz, rest), 0) + cf * s
        bad = sum(1 for v in acc.values() if v != 0); ok_all &= bad == 0
        print(f"{name} {n}: {'OK' if bad == 0 else f'FAIL ({bad} non-zero growing coefficients)'}"
              f"  ({len(acc)} coefficients checked, {time.time()-t:.0f}s)", flush=True)
print("ALL ORDERS DECAY" if ok_all else "DECAY TEST FAILED")
