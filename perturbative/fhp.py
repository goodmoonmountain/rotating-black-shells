"""Geroch-Hansen multipoles from the axis expansion xi(rho=0, z) = sum_j m_j z^-(j+1)  (Fodor-Hoenselaers-Perjes 1989).
P_n = M_n + i J_n.  Works on numbers or on series objects supporting +, -, * and .conjugate()."""
def M_(m, i, j): return m[i] * m[j] - m[i - 1] * m[j + 1]
def fhp(m, conj=lambda z: z.conjugate()):
    P = {0: m[0], 1: m[1], 2: m[2], 3: m[3]}
    if len(m) > 4: P[4] = m[4] - conj(m[0]) * M_(m, 2, 0) * (1 / 7.0 if not hasattr(m[0], "free_symbols") else __import__("sympy").Rational(1, 7))
    if len(m) > 5:
        R = (lambda p, q: __import__("sympy").Rational(p, q)) if hasattr(m[0], "free_symbols") else (lambda p, q: p / q)
        P[5] = m[5] - R(1, 3) * conj(m[0]) * M_(m, 3, 0) - R(1, 21) * conj(m[1]) * M_(m, 2, 0)
    return P
