"""Copy of perturbative/fhp.py extended to n = 6 (used for J5 and M6 in the paper, Sec. multipoles; tests: qm_multipoles6.py).
Geroch-Hansen multipoles from the axis expansion xi(rho=0, z) = sum_j m_j z^-(j+1)  (Fodor-Hoenselaers-Perjes 1989).
P_n = M_n + i J_n.  Works on numbers or on series objects supporting +, -, * and .conjugate().
P6 was derived here independently from Hansen's definition (hansen.py, fit_p6.py; exact rationals, residual 4e-15):
  P6 = m6 - 6/11 m0* M40 - 8/33 m0* M31 - 4/33 m1* M30 - 5/231 m2* M20 + 1/33 m0*^2 m0 M20,  M_ij = m_i m_j - m_{i-1} m_{j+1}."""
def M_(m, i, j): return m[i] * m[j] - m[i - 1] * m[j + 1]
def fhp(m, conj=lambda z: z.conjugate()):
    R = (lambda p, q: __import__("sympy").Rational(p, q)) if hasattr(m[0], "free_symbols") else (lambda p, q: p / q)
    P = {0: m[0], 1: m[1], 2: m[2], 3: m[3]}
    if len(m) > 4: P[4] = m[4] - conj(m[0]) * M_(m, 2, 0) * R(1, 7)
    if len(m) > 5:
        P[5] = m[5] - R(1, 3) * conj(m[0]) * M_(m, 3, 0) - R(1, 21) * conj(m[1]) * M_(m, 2, 0)
    if len(m) > 6:
        c0 = conj(m[0])
        P[6] = (m[6] - R(6, 11) * c0 * M_(m, 4, 0) - R(8, 33) * c0 * M_(m, 3, 1) - R(4, 33) * conj(m[1]) * M_(m, 3, 0)
                - R(5, 231) * conj(m[2]) * M_(m, 2, 0) + R(1, 33) * c0 * c0 * m[0] * M_(m, 2, 0))
    return P
