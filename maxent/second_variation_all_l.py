"""All-l sign of the second variation of the entropy at the static shell (chi = 0): a proof, with the finite part checked.

    python3 second_variation_all_l.py        -> results/second_variation_all_l.txt

Mass-type tides T = tau P_l, l = 2, 4, ...  (second_variation_static.py, same conventions, M = 1, R0 = 9/4, x = r - 1).
Solving its four junction conditions in closed form (sympy, 24 Nov 2026; reproduced here against that script's table) gives,
with  eta = H'(R0)/H(R0)  (H = Q_l^2(r - 1), the decaying static even-parity exterior) and  kappa = K(R0)/H(R0),
    a_l = -(l-1)(l+2) N_a / (6 D),   b_l = -N_b / (3 D),   S''/S0 = -a_l b_l / (2l+1),
    D   = 9 eta + 4(l^2 + 2l + 6) + kappa (20 l^2 + 4l - 8),
    N_a = 9 eta + 12 l + 16 + 24 kappa (l - 2),
    N_b = 9 eta (l^2 + l + 4) + 12 l^3 + 52 l^2 + 40 l + 112 + 24 kappa (l^3 + 4 l^2 - 3 l + 2).
If D, N_a, N_b are all negative, then a_l < 0 and b_l < 0, so S'' < 0 (and D != 0: the junction problem has a unique solution).
All three are increasing in eta and in kappa (positive coefficients for l >= 2), so upper bounds on eta and kappa suffice.

Lemma 1 (eta). w = H'/H obeys the Riccati form of the associated Legendre equation (m = 2, lam = l(l+1)),
    R[w] = (x^2 - 1)(w' + w^2) + 2 x w - lam - 4/(x^2 - 1) = 0.
For v = -(l+1)/x:  R[v] = -(l+1)(l+2)/x^2 - 4/(x^2 - 1) < 0.  d = w - v satisfies d' + p d = g with
g = -R[v]/(x^2 - 1) > 0 and p = w + v + 2x/(x^2 - 1). Since Q_l^2(x) = c x^{-l-1} (1 + O(x^-2)), d = O(x^-3) and
exp(int p) ~ x^{-2l}, so d(x) = -int_x^oo g(t) exp(int_x^t p) dt < 0:  w(x) < -(l+1)/x for all x > 1.
(Q_l^2 has no zero for x > 1, so w is finite.)  Hence eta < -(l+1)/x0 = -4(l+1)/5.
Lemma 2 (kappa). K = -H + int_r^oo 2H/(r(r-2)) dr (static vacuum equation, K -> 0). By Lemma 1, H(x)/H(x0) <= (x0/x)^{l+1},
and 1/(x^2 - 1) <= 16/9 for x >= x0 = 5/4, so  kappa <= -1 + 2 (16/9) x0/l = -1 + 40/(9 l).
With eta_up = -4(l+1)/5 and kappa_up = -1 + 40/(9l) the three quantities become rational functions of l; we find the l from
which all three are negative (exact polynomial roots). Below that, eta and kappa are evaluated (mpmath, 30 digits).

Current-type tides W = w P_l'(cos Theta), l = 3, 5, ... (second_variation_static.py):
    S''/S0 = -9 R0^2 om (1 + om) l(l+1)/(2l+1),  om = 9 Lam/16 - 2/3  (= (2/(3 eps0))(Lam/(16 pi) - eps0), eps0 = 2/(27 pi)),
    Lam = (1/3) h0'/h0 - (l+1)/R0,  h0'' = V h0,  V = (l(l+1) r - 4)/(r^2 (r - 2)) > 0 for r > 2, l >= 1.
The decaying h0 is positive and convex where positive and tends to 0, hence decreasing: h0'/h0 < 0 on r > 2. So
Lam < -(l+1)/R0 <= -16/9 (l >= 3), om < -5/3, om (1 + om) > 0 and S'' < 0 for every odd l >= 3. No numerics needed.
"""
import os
import sympy as sp
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
mp.mp.dps = 30
R0 = mp.mpf(9) / 4; x0 = R0 - 1
lines = []
def out(m): print(m, flush=True); lines.append(m)

l, e, k = sp.symbols('l eta kappa', positive=True)
D = 9 * e + 4 * (l**2 + 2 * l + 6) + k * (20 * l**2 + 4 * l - 8)
Na = 9 * e + 12 * l + 16 + 24 * k * (l - 2)
Nb = 9 * e * (l**2 + l + 4) + 12 * l**3 + 52 * l**2 + 40 * l + 112 + 24 * k * (l**3 + 4 * l**2 - 3 * l + 2)
a_l = -(l - 1) * (l + 2) * Na / (6 * D); b_l = -Nb / (3 * D)

# ---------------------------------------------------------------- the bounds -> polynomial conditions in l
eu = -sp.Rational(4, 5) * (l + 1); ku = -1 + sp.Rational(40, 9) / l
L0 = 0
out("Upper bounds eta < -4(l+1)/5 (Lemma 1), kappa <= -1 + 40/(9l) (Lemma 2) inserted (times l > 0):")
for name, Q in (('D', D), ('N_a', Na), ('N_b', Nb)):
    P = sp.Poly(sp.expand(Q.subs({e: eu, k: ku}) * l * 45), l)
    roots = [complex(r_) for r_ in sp.Poly(P, l).nroots()]
    big = max([r_.real for r_ in roots if abs(r_.imag) < 1e-12] + [0])
    lead = P.LC()
    out(f"  {name}: 45 l x bound = {P.as_expr()};  leading coefficient {lead} (< 0), largest real root {big:.4f}")
    assert lead < 0
    L0 = max(L0, int(mp.floor(big)) + 1)
L0 += L0 % 2                                                    # even l only
out(f"=> D, N_a, N_b < 0, hence a_l < 0, b_l < 0 and S'' < 0, for every even l >= {L0}  (analytic).")


# ---------------------------------------------------------------- exact eta, kappa for l < L0 (and beyond, as a check)
def eta_kappa(lv):
    Q = lambda z: mp.legenq(lv, 2, z, type=3).real
    H0 = Q(x0); eta = mp.diff(Q, x0) / H0
    kap = -1 + mp.quad(lambda rr: 2 * Q(rr - 1) / (rr * (rr - 2)), [R0, 10, 100, mp.inf]) / H0
    return eta, kap

table = {}                                                      # second_variation_static.py's results (S''/S0)
ref = os.path.join(HERE, 'results', 'second_variation_static.txt')
for ln in open(ref):
    p = ln.split()
    if len(p) == 9 and p[0].isdigit(): table[int(p[0])] = float(p[-1])

out(f"\n  l    eta          bound       kappa        bound      D            N_a          N_b          S''/S0      (static script)")
ok = True
LMAX = max(L0 + 10, 40)
for lv in range(2, LMAX + 1, 2):
    et, ka = eta_kappa(lv)
    sub = {l: lv, e: sp.Float(et, 25), k: sp.Float(ka, 25)}
    d, na, nb = (float(Q.subs(sub)) for Q in (D, Na, Nb))
    S2 = float((-a_l * b_l / (2 * l + 1)).subs(sub))
    eb = -0.8 * (lv + 1); kb = -1 + 40 / (9 * lv)
    ok &= d < 0 and na < 0 and nb < 0 and float(et) < eb and float(ka) <= kb
    chk = f"{table[lv]:+.5e}" if lv in table else ""
    if lv in table: assert abs(S2 / table[lv] - 1) < 1e-5, (lv, S2, table[lv])
    out(f"{lv:3d} {float(et):+11.5f} {eb:+11.5f} {float(ka):+11.6f} {kb:+11.6f} {d:+12.4e} {na:+12.4e} {nb:+12.4e} {S2:+12.5e} {chk}")
out(f"evaluated l = 2..{LMAX}: D, N_a, N_b < 0 and both bounds hold: {ok}")
out(f"closed form reproduces second_variation_static.py to < 1e-5 for l = {min(table)}..{max(table)}")
out(f"\nRESULT: S''/S0 < 0 for every mass-type tide l = 2, 4, ... (evaluated l < {L0}, analytic l >= {L0}),")
out("and for every current-type tide l = 3, 5, ... (analytic: h0'/h0 < 0 gives om < -5/3). The static shell is a strict local")
out("maximum of the entropy in every tidal direction. (Not covered: the radial direction, an entropy minimum.)")
open(os.path.join(HERE, 'results', 'second_variation_all_l.txt'), 'w').write('\n'.join(lines) + '\n')
