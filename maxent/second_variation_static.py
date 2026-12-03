"""Second variation of the matter entropy at the STATIC black shell (chi = 0), mode by mode, analytically.

    python3 second_variation_static.py [lmax]     -> results/second_variation_static.txt

Setting (M = 1): the static shell at R0 = 9/4, Schwarzschild outside, the flat reference ("flat with tides") inside,
2D radiation on the shell (s = (3/2) eps^{2/3}/alpha, local temperature calT = alpha eps^{1/3}), the AdS bubble at k -> oo
entering only through the conformal class of the induced metric. A static tide T = tau P_l(cos theta), l = 2, 4, ...
deforms the shell at first order:
  exterior   ds^2 = -f(1 + 2 tau H P_l) dt^2 + (1 - 2 tau H P_l) dr^2/f + r^2 (1 + 2 tau K P_l) dOmega^2   (Regge-Wheeler,
             static even parity, decaying: H = A Q_l^2(r - 1)), shell at r = R0 + tau xi P_l;
  reference  ds^2 = -B^2(1 + 2U) dt^2 + (1 - 2U)(dr^2 + r^2 dOmega^2),  U = tau u r^l P_l (linearized vacuum, regular),
             shell at r = R0 + tau s P_l;
  conditions (coefficients of P_l): AdS conformal class  dln N^2 - dln h_thth = 2 tau;  reference lapse and 2-geometry equal
             to the exterior ones;  traceless matter  tr K_ext = tr K_ref.   4 equations for A, xi, s, u.
The induced 2-metric stays conformally round in theta, so theta is the round-sphere angle Theta and y = cos Theta.

The second variation. The local first law (App. D of the electromagnetic paper) holds exactly along any family of stationary shells. At fixed M and
J = 0, static (Omega = j = 0), differentiate  0 = dM/dtau = int calT N dsigma/dtau + int (anisotropy work)  once more at
tau = 0, where calT N = T0 is constant and Pi = 0:
    T0 S'' = - int (calT N)' sigma' - (1/2) int Pi'^{ab} h'_ab sqrt(-h).
The last term vanishes: h' is conformal to h (dh_thth/h_thth = dh_phph/h_phph) and Pi' is traceless with Pi^t_t = 0. With
(calT N)' = T0 a_l P_l and sigma' = sigma0 b_l P_l sin(theta) (sigma0 sin(theta) = background density per dtheta dphi):
    S''/S0 = - a_l b_l / (2l + 1),   a_l = (1/3) deps/eps0 + dln N,   b_l = (2/3) deps/eps0 + dln h_thth   (per unit tau).
The numerical code's tide coordinates are t_k = tau for l = 2k (T = sum t_k [P_2k(y) - P_2k(0)]; the constant is a time
rescaling), and its Hessian is that of s = X/M^{4/3}, X = (2 alpha/3) S, divided by s: the same number S''/S0.

The radial direction (blackshells-0b, 24 Nov): on time-symmetric data at fixed M (flat inside, Schwarzschild outside, all of the
shell's energy in 2D radiation), S(R) ~ R^{4/3} (1 - sqrt(1 - 2M/R))^{2/3}; stationary at R = 9M/4, and the sign of S''(R) there
says whether the static shell is an entropy maximum or minimum in that direction.
"""
import os, sys
import sympy as sp
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
LMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 16
mp.mp.dps = 30
r, th, ep = sp.symbols('r theta epsilon', positive=True)
R0 = sp.Rational(9, 4); f = 1 - 2 / r
lines = []
def out(m): print(m, flush=True); lines.append(m)


def K_mixed(g, Z):
    """mixed extrinsic curvature K^t_t, K^th_th, K^ph_ph to first order in ep of r = R0 + ep Z(theta) in a static diagonal
    metric g = diag(-A, B, C, C sin^2 theta) (outward unit normal, K_ab = -n_mu(d_a d_b x^mu + Gamma^mu_nu rho ...)).
    To first order: n_r = sqrt(B), n_theta = -ep Z' sqrt(B); terms with n_theta times theta-derivatives of the metric, and
    Gamma^r_{r theta} ep Z', are second order. Hence
        K^t_t = d_r ln sqrt(A) / sqrt(B),   K^th_th = d_r C / (2 C sqrt(B)) - ep Z'' sqrt(B)/C,
        K^ph_ph = d_r C / (2 C sqrt(B)) - ep Z' cot(theta) sqrt(B)/C,
    all evaluated at r = R0 + ep Z(theta). Also h_tt = -A and h_thth = C there (to first order)."""
    A, Bm, C = -g[0, 0], g[1, 1], g[2, 2]
    Kt = sp.diff(A, r) / (2 * A * sp.sqrt(Bm))
    Kth = sp.diff(C, r) / (2 * C * sp.sqrt(Bm)) - ep * sp.diff(Z, th, 2) * sp.sqrt(Bm) / C
    Kph = sp.diff(C, r) / (2 * C * sp.sqrt(Bm)) - ep * sp.diff(Z, th) * sp.cos(th) / sp.sin(th) * sp.sqrt(Bm) / C
    emb = {r: R0 + ep * Z}
    def ser(e):
        e = e.subs(emb)
        return sp.simplify(e.subs(ep, 0)), sp.diff(e, ep).subs(ep, 0)
    return [ser(Kt), ser(Kth), ser(Kph)], ser(-A), ser(C)


# ------------------------------------------------------------------ background checks
P = sp.Function('P')(th)
H, Kf, Hp, Kp = sp.symbols('H K Hp Kp')                       # exterior amplitudes and their r-derivatives at R0
xi, s, u, B = sp.symbols('xi s u B')
Hr, Kr = sp.Function('Hr')(r), sp.Function('Kr')(r)
gE = sp.diag(-f * (1 + 2 * ep * Hr * P), (1 - 2 * ep * Hr * P) / f, r**2 * (1 + 2 * ep * Kr * P), r**2 * sp.sin(th)**2 * (1 + 2 * ep * Kr * P))
lsym = sp.Symbol('l', positive=True, integer=True)
legendre = {sp.Derivative(P, (th, 2)): -sp.cos(th) / sp.sin(th) * sp.Derivative(P, th) - lsym * (lsym + 1) * P}


def first_order(gm, Z, subsfun):
    (Kt, Kth, Kph), htt, hth = K_mixed(gm, Z)
    sub = lambda e: sp.expand(subsfun(sp.expand(e)).subs(legendre))
    return [(k0, sub(k1)) for k0, k1 in (Kt, Kth, Kph)], (htt[0], sub(htt[1])), (hth[0], sub(hth[1]))


def ext_subs(e):
    e = e.doit()
    e = e.subs({sp.Subs(sp.Derivative(Hr, r), r, R0): Hp, sp.Subs(sp.Derivative(Kr, r), r, R0): Kp})
    e = e.subs({sp.Derivative(Hr, r): Hp, sp.Derivative(Kr, r): Kp}).subs({Hr: H, Kr: Kf})
    e = e.subs({Hr.subs(r, R0): H, Kr.subs(r, R0): Kf}).subs(r, R0)
    assert not e.has(Hr.func) and not e.has(Kr.func), e
    return e


print('exterior extrinsic curvature ...', flush=True)
Ke, htte, hthe = first_order(gE, xi * P, ext_subs)
U = ep * u * r**lsym * P
gR = sp.diag(-B**2 * (1 + 2 * U), 1 - 2 * U, (1 - 2 * U) * r**2, (1 - 2 * U) * r**2 * sp.sin(th)**2)
print('reference extrinsic curvature ...', flush=True)
Kr_, httr, hthr = first_order(gR, s * P, lambda e: e.doit().subs(r, R0))
eps0 = sp.simplify((Ke[0][0] - Kr_[0][0]) / (8 * sp.pi))       # eps = -S^t_t = (1/8pi)([K^t_t] - [K]) ; [K] = 0
trace0 = sp.simplify(sum(k[0] for k in Ke) - sum(k[0] for k in Kr_))
out(f"background: eps0 = {eps0} (expected 2/(27 pi)), tr K_ext - tr K_ref = {trace0} (traceless: 0), N0 = {sp.sqrt(-htte[0])}")


def coef(e):
    """coefficient of P (after the Legendre substitution, the first-order isotropic quantities are multiples of P)"""
    e = sp.expand(e); c = sp.simplify(e.coeff(P)); rest = e - c * P
    for lv in (2, 3, 4, 7):                                      # symbolic powers in l do not always simplify
        assert sp.simplify(sp.expand(rest.subs(lsym, lv))) == 0, ('not proportional to P_l', lv, rest)
    return c


dlnN2_E = coef(-htte[1] / -htte[0] if False else htte[1] / htte[0]); dlnh_E = coef(hthe[1] / hthe[0])
dlnN2_R = coef(httr[1] / httr[0]); dlnh_R = coef(hthr[1] / hthr[0])
dtr_E = coef(sum(k[1] for k in Ke)); dtr_R = coef(sum(k[1] for k in Kr_))
dKt_E = coef(Ke[0][1]); dKt_R = coef(Kr_[0][1])
aniso_E = sp.simplify(Ke[1][1] - Ke[2][1]); aniso_R = sp.simplify(Kr_[1][1] - Kr_[2][1])
out(f"first order (per tau, coefficients of P_l):  dlnN^2_ext = {dlnN2_E},  dln h_thth,ext = {dlnh_E}")
out(f"   dlnN^2_ref = {dlnN2_R},  dln h_thth,ref = {dlnh_R},  dtrK_ext = {dtr_E},  dtrK_ref = {dtr_R}")

# ------------------------------------------------------------------ exterior radial functions: Regge-Wheeler static, decaying
x = sp.Symbol('x', positive=True)
def Q_l(l):
    Pl = sp.legendre(l, x)
    Wl = sum(sp.legendre(k - 1, x) * sp.legendre(l - k, x) / k for k in range(1, l + 1))
    return sp.expand(Pl) * sp.atanh(1 / x) - sp.expand(Wl)
def H_l(l):                                                     # Q_l^2(x) up to normalisation, x = r - 1
    return sp.simplify((x**2 - 1) * sp.diff(Q_l(l), x, 2))
# K from the static vacuum equations: K' = -H' - 2 Phi' H with Phi' = 1/(r (r - 2)) (M = 1; the form ads_tide_metric.py derives
# for AdS with Phi' = k^2 r/F), K -> 0 at infinity.
# Checked below for l = 2 against the Hartle-Thorne exterior of ht.py: K_RW = v2 - h2 with h2 ~ Q22(r-1), v2 ~ 2 Q21/sqrt(r(r-2)).
def K_at(l, Hx):
    Hn = sp.lambdify(x, Hx, 'mpmath')
    integrand = lambda rr: 2 * Hn(rr - 1) / (rr * (rr - 2))
    return -Hn(R0 - 1) + mp.quad(integrand, [mp.mpf(9) / 4, 10, 100, mp.inf])


# check of the K relation at l = 2 with the Hartle-Thorne functions
z = x
Lg = sp.log((z + 1) / (z - 1))
Q22 = sp.Rational(3, 2) * (z**2 - 1) * Lg - (3 * z**3 - 5 * z) / (z**2 - 1)
Q21 = sp.sqrt(z**2 - 1) * ((3 * z**2 - 2) / (z**2 - 1) - sp.Rational(3, 2) * z * Lg)
rr_ = z + 1
K_HT = 2 / sp.sqrt(rr_ * (rr_ - 2)) * Q21 - Q22
H2 = H_l(2)
ratio = sp.N((Q22 / H2).subs(x, 2.3)); ratio2 = sp.N((Q22 / H2).subs(x, 5.1))
Kmine = K_at(2, H2) * ratio
out(f"check l = 2: Q_2^2 here / Hartle-Thorne Q22 = {1/ratio:.12f} (and {1/ratio2:.12f} at another r: constant);  "
    f"K(R0) from the integral {mp.nstr(Kmine, 14)} vs Hartle-Thorne v2 - h2 {sp.N(K_HT.subs(x, R0 - 1), 14)}")

# ------------------------------------------------------------------ per l: solve the 4 junction equations, then a_l, b_l
tau = 1
f0 = f.subs(r, R0); fp = sp.diff(f, r).subs(r, R0)
out("\n  l      xi           A Q(R0)=H(R0)   deps/eps0      dln N       dln h_thth     a_l          b_l          S''/S0 = -a b/(2l+1)")
results = []
for l in range(2, LMAX + 1, 2):
    # H = Q_l^2(r - 1) via mpmath (checked against the closed form and the ODE for l = 2, 4, 6; the lambdified closed form
    # loses all precision for l >= 4 through cancellation between P_l atanh(1/x) and the polynomial part)
    Q = lambda z: mp.legenq(l, 2, z, type=3).real
    Hn = sp.Float(Q(R0 - 1), 30); Hpn = sp.Float(mp.diff(Q, mp.mpf(R0 - 1)), 30)
    Kn = sp.Float(-Q(R0 - 1) + mp.quad(lambda rr: 2 * Q(rr - 1) / (rr * (rr - 2)), [mp.mpf(9) / 4, 10, 100, mp.inf]), 30)
    Kpn = -Hpn - 2 * Hn / (R0 * (R0 - 2))
    A = sp.Symbol('A')
    rep = {H: A * Hn, Hp: A * Hpn, Kf: A * Kn, Kp: A * Kpn, lsym: l, B: sp.Rational(1, 3)}
    eqs = [(dlnN2_E - dlnh_E).subs(rep) - 2 * tau,
           (dlnN2_R - dlnN2_E).subs(rep),
           (dlnh_R - dlnh_E).subs(rep),
           (dtr_E - dtr_R).subs(rep)]
    sol = sp.solve(eqs, [A, xi, s, u], dict=True)
    assert len(sol) == 1, sol
    sol = sol[0]
    deps = ((dKt_E - dKt_R) / (8 * sp.pi)).subs(rep).subs(sol)
    de = sp.N(deps / eps0, 20)
    dlnN = sp.N(dlnN2_E.subs(rep).subs(sol) / 2, 20); dlnh = sp.N(dlnh_E.subs(rep).subs(sol), 20)
    al = de / 3 + dlnN; bl = 2 * de / 3 + dlnh
    S2 = -al * bl / (2 * l + 1)
    # anisotropy (traceless part of S, first order): coefficient of (P'' - cot P') in p_th - p_ph
    results.append((l, S2))
    out(f"{l:3d} {float(sol[xi]):+12.5e} {float(sol[A] * Hn):+14.5e} {float(de):+12.5e} {float(dlnN):+12.5e} {float(dlnh):+12.5e}"
        f" {float(al):+12.5e} {float(bl):+12.5e}   {float(S2):+12.5e}")

out("\nall tidal modes negative (strict maximum among static tides at chi = 0): " + str(all(v < 0 for _, v in results)))

# ------------------------------------------------------------------ the radial direction (time-symmetric data, fixed M)
Rs = sp.Symbol('R', positive=True)
SR = Rs**sp.Rational(4, 3) * (1 - sp.sqrt(1 - 2 / Rs))**sp.Rational(2, 3)
d1 = sp.simplify(sp.diff(SR, Rs).subs(Rs, R0)); d2 = sp.N(sp.diff(SR, Rs, 2).subs(Rs, R0) / SR.subs(Rs, R0), 15)
out(f"\nradial direction (time-symmetric data at fixed M, 0b's functional): dS/dR at 9M/4 = {d1};  "
    f"S''/S (per M^2) = {d2}  -> {'MINIMUM' if d2 > 0 else 'maximum'} in R")

# ================================================================== the current-type tides W at chi = 0 (odd parity)
# Boundary class -dt^2 + dTheta^2 + sin^2 Theta (dphi + W dt)^2 with W = w P_l'(cos Theta), l odd (l = 1 is a rigid rotation,
# absorbed in the constant Om: gauge). At first order the shell does not move and only g_tphi is perturbed:
#   exterior  g_tphi = -h0(r) sin^2(th) P_l',  h0'' = (l(l+1) r - 4) / (r^2 (r - 2)) h0  (M = 1; l = 1: h0 = c/r), decaying;
#   reference g~_tphi = -h0~(r) sin^2 P_l', h0~ = b r^(l+1) (flat, regular), rigid gluing t~ = B t: B h0~(R0) = h0(R0);
#   AdS:      h_tphi / h_phph = W  ->  h0(R0) = -R0^2 w.
# Matter: S_tphi = -(1/8pi)[K_tphi], K_tphi = (1/2) n^r d_r g_tphi. A perfect fluid with angular velocity Omega(th) has
#   S_tphi = -eps h_tphi - (eps + p) Omega h_phph,  j = S^t_phi sqrt(-h) = (eps + p)(h_tphi + Omega h_phph) R0^2 sin(th) / N,
# so the stress fixes Omega; calT N, the entropy density and the anisotropy do not change at first order. Differentiating
# Eq. (local) twice at fixed M, J: T0 S'' = - int Omega' j'.  With Omega = w P_l' omh and T0 S0 = 2 pi R0^2 eps0:
#   S''/S0 = - 9 R0^2 omh (1 + omh) l(l+1)/(2l+1),   omh = (2/(3 eps0)) (Lam/(16 pi) - eps0),  Lam = (1/3) h0'/h0 - (l+1)/R0.
from scipy.integrate import solve_ivp
import numpy as np
eps0n = 2 / (27 * np.pi); R0n = 2.25
def h0_logderiv(l):
    rhs = lambda rr, y: [y[1], (l * (l + 1) * rr - 4) / (rr**2 * (rr - 2)) * y[0]]
    r1 = 2000.0
    sol_ = solve_ivp(rhs, [r1, R0n], [r1**(-l), -l * r1**(-l - 1)], rtol=1e-12, atol=1e-300, method='DOP853')
    return sol_.y[1, -1] / sol_.y[0, -1]
out("\nCurrent-type tides W = w P_l'(cos Theta) at chi = 0 (odd l; l = 1 = rigid rotation, gauge):")
out(f"  check l = 1: h0'/h0 at R0 = {h0_logderiv(1):+.12f} (exact -1/R0 = {-1/R0n:+.12f})")
out("  l     h0'/h0(R0)    Omega/(w P_l')   S''/S0")
Dw = {}
for l in range(3, 2 * 8 + 2, 2):
    Lam = h0_logderiv(l) / 3 - (l + 1) / R0n
    omh = 2 / (3 * eps0n) * (Lam / (16 * np.pi) - eps0n)
    Dw[l] = -9 * R0n**2 * omh * (1 + omh) * l * (l + 1) / (2 * l + 1)
    out(f"{l:3d}  {h0_logderiv(l):+12.6f}  {omh:+12.6f}  {Dw[l]:+12.5f}")
out("all current-type modes negative: " + str(all(v < 0 for v in Dw.values())))
# the code's basis: W(y) = sum_k t_k [P_2k(y) - P_2k(0)], k = 1..8 = sum over odd l of C_lk P_l'(y) (+ gauge l = 1)
from numpy.polynomial import legendre as NLg
yq, wq = NLg.leggauss(80)
Pl = lambda l, x: NLg.legval(x, [0] * l + [1]); dPl = lambda l, x: NLg.legval(x, NLg.legder([0] * l + [1]))
ls = sorted(Dw); C = np.zeros((len(ls), 8))
for i, l in enumerate(ls):
    for k in range(1, 9):
        C[i, k - 1] = np.sum(wq * (1 - yq**2) * Pl(2 * k, yq) * dPl(l, yq)) / (2 * l * (l + 1) / (2 * l + 1))
Hw = C.T @ np.diag([Dw[l] for l in ls]) @ C
evw = np.sort(np.linalg.eigvalsh(Hw))[::-1]
num_w = [-2.11343598, -5.74091647, -10.99981824, -17.89249625, -26.71165545, -38.05788038, -52.89734454, -73.65174172]
out("  predicted Hessian eigenvalues in the code's 8 W modes vs the numerical chi = 0 W eigenvalues (56x32x25, K = 8):")
for a_, b_ in zip(evw, num_w): out(f"     {a_:+10.4f}   {b_:+10.4f}   rel diff {abs(a_ / b_ - 1):.1e}")

open(os.path.join(HERE, 'results', 'second_variation_static.txt'), 'w').write('\n'.join(lines) + '\n')
