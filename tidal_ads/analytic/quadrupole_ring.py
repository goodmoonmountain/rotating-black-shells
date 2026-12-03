"""Critical curve of a static l = 2 vacuum perturbation of Schwarzschild (Erez-Rosen, linear order), any inclination.
At O(chi^2) a stationary exterior = Kerr(M, J) + this perturbation with amplitude dM2 = M2 - M2_Kerr, so the critical-curve
shift relative to same-(M, J) Kerr is db(i, alpha) = dM2 * D(i, alpha). Rule tested here (orbit-average of P2 over the
great circle seen at screen angle alpha): D = K (1/4 - (3/4) cos^2(alpha) sin^2(i)), K = -2 * db_eq/dM2.
Weyl prolate coordinates, M = 1: psi = psi_S + q P2(y) Q2(x), gamma = gamma_S + q gamma1, dM2 = -2q/15.
Null rays = geodesics of the optical metric h = g_ij / (-g_tt); exact Hamiltonian integration, bisection on capture.
Usage: python3 quadrupole_ring.py INC_DEG ALPHA_DEG   (alpha = screen angle from the horizontal, i.e. from the equator side)
"""
import sys, numpy as np, sympy as sp
from scipy.integrate import solve_ivp

x, y, t, q, yy = sp.symbols('x y theta q yy')
P2 = lambda u: (3*u**2 - 1)/2
Q2 = (3*x**2 - 1)/4*sp.log((x + 1)/(x - 1)) - sp.Rational(3, 2)*x
dpsi = P2(y)*Q2
# linearised Weyl equations in prolate coordinates; gamma1 = 0 on the axis y = 1
g1y = 2*((x**2 - 1)*y*sp.diff(dpsi, x) + x*(1 - y**2)*sp.diff(dpsi, y))/(x**2 - y**2)
gamma1 = sp.integrate(g1y.subs(y, yy), (yy, 1, y))
gamma1 = sp.simplify(gamma1)
L = sp.log((x + 1)/(x - 1))
gamma1_closed = -sp.Rational(3, 2)*x*L + sp.Rational(3, 2)*(x*L - 2)*y**2 + sp.log((x**2 - y**2)/(x**2 - 1)) + 3
print('closed form vs sympy integral:', [complex(sp.N((gamma1 - gamma1_closed).subs({x: a, y: b}))) for a, b in [(1.7, 0.3), (4.0, -0.8)]])
gamma1 = gamma1_closed
g1x_formula = (1 - y**2)/(x**2 - y**2)*(2*x*sp.diff(dpsi, x) - 2*y*sp.diff(dpsi, y))
chk = sp.lambdify((x, y), sp.diff(gamma1, x) - g1x_formula)
print('integrability check (should be ~0):', [float(chk(a, b)) for a, b in [(1.7, 0.3), (3.0, -0.6), (6.0, 0.9)]])
chk2 = sp.lambdify(x, gamma1.subs(y, -1))
print('gamma1 on lower axis (should be 0):', float(chk2(3.0)), ' at large x eq:', float(sp.lambdify(x, gamma1.subs(y, 0))(1e3)))

# Far zone: Q2 and gamma1 are O(x^-3), O(x^-2) differences of O(x) terms -> catastrophic cancellation in floating
# point (noise ~1e-12 at x = 2e4 makes the integrator crawl). For x > XF use the exact 1/x series of L = log((x+1)/(x-1)),
# with the cancellation done symbolically.
Ls = sp.Symbol('Ls')
XF = 30.0
def build(Lexpr):
    Q2L = (3*x**2 - 1)/4*Ls - sp.Rational(3, 2)*x
    g1L = -sp.Rational(3, 2)*x*Ls + sp.Rational(3, 2)*(x*Ls - 2)*y**2 + sp.log(1 + (1 - y**2)/(x**2 - 1)) + 3
    if Lexpr is None:
        Q2e, g1e = Q2L.subs(Ls, sp.log((x + 1)/(x - 1))), g1L.subs(Ls, sp.log((x + 1)/(x - 1)))
    else:
        Q2e, g1e = sp.expand(Q2L.subs(Ls, Lexpr)), sp.expand(g1L.subs(Ls, Lexpr))
    psi = sp.log((x - 1)/(x + 1))/2 + q*P2(y)*Q2e
    gam = sp.log((x**2 - 1)/(x**2 - y**2))/2 + q*g1e
    A = sp.exp(-4*psi + 2*gam)*(x**2 - y**2)          # optical: A (dx^2/(x^2-1) + dth^2) + C dphi^2
    C = sp.exp(-4*psi)*(x**2 - 1)*(1 - y**2)
    H = ((x**2 - 1)*px**2/A + pt**2/A + pf**2/C)/2
    H = H.subs(y, sp.cos(t))
    rhs = sp.lambdify((x, t, px, pt, pf, q), [sp.diff(H, px), sp.diff(H, pt), -sp.diff(H, x), -sp.diff(H, t)], 'numpy')
    hfun = sp.lambdify((x, t, q), [A.subs(y, sp.cos(t)), C.subs(y, sp.cos(t))], 'numpy')
    return rhs, hfun
px, pt, pf = sp.symbols('px pt pf')
Lser = 2*sum(x**(-(2*k + 1))/(2*k + 1) for k in range(12))
rhs_near, hfun_near = build(None)
rhs_far, hfun_far = build(Lser)
rhs = lambda X, T, PX, PT, PF, QQ: (rhs_far if X > XF else rhs_near)(X, T, PX, PT, PF, QQ)
hfun = lambda X, T, QQ: (hfun_far if X > XF else hfun_near)(X, T, QQ)
print('near/far match at x = 30:', np.array(rhs_near(30.0, 1.0, -1.0, 3.0, 0.5, 2e-3)) - np.array(rhs_far(30.0, 1.0, -1.0, 3.0, 0.5, 2e-3)))

R0 = 2.0e4
def to_prolate(P):
    X, Y, Z = P
    rho = np.hypot(X, Y)
    r1, r2 = np.hypot(rho, Z + 1), np.hypot(rho, Z - 1)
    return np.array([(r1 + r2)/2, np.arccos(np.clip((r1 - r2)/2, -1, 1)), np.arctan2(Y, X)])

def trace(b, inc, al, qq):
    n = np.array([np.sin(inc), 0, np.cos(inc)])
    e1 = np.array([0, 1.0, 0]); e2 = np.array([-np.cos(inc), 0, np.sin(inc)])   # e2 = projection of spin axis
    P = R0*n + b*(np.cos(al)*e1 + np.sin(al)*e2)
    v = -n
    if inc == 0:  # keep the ray in the meridional plane phi = 0 (passes through the axis)
        P = R0*n + b*np.array([1.0, 0, 0])
    eps = 1e-3
    s0 = to_prolate(P)
    J = np.array([(to_prolate(P + eps*v) - to_prolate(P - eps*v))/(2*eps)]).ravel()   # dq/ds
    Av, Cv = hfun(s0[0], s0[1], qq)
    p = np.array([Av/(s0[0]**2 - 1)*J[0], Av*J[1], Cv*J[2]])
    if inc == 0:   # arccos loses the tiny d(theta)/ds near the axis: flat-space values instead (p_theta = b)
        p = np.array([-Av/(s0[0]**2 - 1), Av*b/s0[0]**2, 0.0])
    Hv = ((s0[0]**2 - 1)*p[0]**2/Av + p[1]**2/Av + (p[2]**2/Cv if p[2] != 0 else 0))
    p = p/np.sqrt(Hv)
    pf0 = p[2]
    f = lambda s, Y: rhs(Y[0], Y[1], Y[2], Y[3], pf0, qq)
    cap = lambda s, Y: Y[0] - 1.5; cap.terminal = True
    esc = lambda s, Y: Y[0] - (R0 + 10); esc.terminal = True; esc.direction = 1
    sol = solve_ivp(f, (0, 1e6), [s0[0], s0[1], p[0], p[1]], method='DOP853', rtol=1e-12, atol=1e-12,
                    events=[cap, esc])
    return len(sol.t_events[0]) > 0

import time
NSTEP = [0]; T0 = time.time()
NTOT = 2*(2 + int(np.ceil(np.log2(1.3/1e-10))))     # traces per run: 2 signs of q x (2 brackets + bisection)
def tr(b, inc, al, qq):
    r = trace(b, inc, al, qq); NSTEP[0] += 1
    print(f'PROGRESS {NSTEP[0]} {NTOT} {time.time() - T0:.1f}', flush=True)
    return r

def bcrit(inc, al, qq, lo=4.6, hi=5.9, tol=1e-10):
    assert tr(lo, inc, al, qq) and not tr(hi, inc, al, qq)
    while hi - lo > tol:
        m = (lo + hi)/2
        lo, hi = (m, hi) if tr(m, inc, al, qq) else (lo, m)
    return (lo + hi)/2

if __name__ == '__main__':
    inc, al = np.radians(float(sys.argv[1])), np.radians(float(sys.argv[2]))
    qq = 2e-3
    bp, bm = bcrit(inc, al, qq), bcrit(inc, al, -qq)
    b0 = (bp + bm)/2
    D = (bp - bm)/(2*qq)/(-2/15)      # db/d(dM2)
    rule = 2*0.82555666*(0.25 - 0.75*np.cos(al)**2*np.sin(inc)**2)
    print(f'RESULT inc {sys.argv[1]:>5s} alpha {sys.argv[2]:>5s}  b0 {b0:.7f}  db/dM2 {D:+.5f}  rule {rule:+.5f}')
