"""Critical curve of Schwarzschild + static l = 2 vacuum perturbation (Erez-Rosen, linear in q), any inclination.
Same physics as quadrupole_ring.py, but rays are traced in Cartesian Weyl coordinates (X, Y, Z), where the optical metric
h_ij = e^{-4 psi} [delta_ij + (e^{2 gamma} - 1)(rhohat_i rhohat_j + zhat_i zhat_j)] is regular on the axis (gamma = O(rho^2)).
Inverse: h^ij = e^{4 psi} [delta - (1 - e^{-2 gamma})(rhohat rhohat + zhat zhat)]. M = 1, dM2 = -2q/15.
Usage: python3 quadrupole_ring3d.py INC_DEG ALPHA_DEG     (alpha = screen angle measured from the equator direction)
"""
import sys, time, numpy as np, jax, jax.numpy as jnp
from scipy.integrate import solve_ivp
jax.config.update('jax_enable_x64', True)

XF = 30.0
def Lfun(x):          # log((x+1)/(x-1)) and the combinations that cancel at large x
    return jnp.log1p(2/(x - 1))
def Q2(x):
    xs = jnp.where(x > XF, x, XF + 1.0); xn = jnp.where(x > XF, XF - 1.0, x)
    return jnp.where(x > XF, Q2far(xs), (3*xn**2 - 1)/4*Lfun(xn) - 1.5*xn)
def Q2far(x):
    u = 1/x; s = 0.0
    # (3x^2-1)/4 * L - 3x/2 = sum_{k>=1} [3/(2(2k+3)) - 1/(2(2k+1))] x^{-(2k+1)}   (k = 0 term cancels)
    for k in range(1, 14):
        s = s + (1.5/(2*k + 3) - 0.5/(2*k + 1))*u**(2*k + 1)
    return s
def xLm2(x):          # x L - 2 = sum_{k>=1} 2 x^{-2k}/(2k+1)
    xs = jnp.where(x > XF, x, XF + 1.0); xn = jnp.where(x > XF, XF - 1.0, x)
    u = 1/xs; s = 0.0
    for k in range(1, 14):
        s = s + 2*u**(2*k)/(2*k + 1)
    return jnp.where(x > XF, s, xn*Lfun(xn) - 2)

def fields(P, q):
    X, Y, Z = P
    rho2 = X**2 + Y**2
    r1, r2 = jnp.sqrt(rho2 + (Z + 1)**2), jnp.sqrt(rho2 + (Z - 1)**2)
    x, y = (r1 + r2)/2, (r1 - r2)/2
    P2 = (3*y**2 - 1)/2
    psi = -0.5*jnp.log1p(2/(x - 1)) + q*P2*Q2(x)
    # gamma1 = -3/2 x L + 3/2 (xL - 2) y^2 + log(1 + (1-y^2)/(x^2-1)) + 3 = -3/2 (xL - 2)(1 - y^2) + log1p((1-y^2)/(x^2-1))
    om = 1 - y**2
    g1 = -1.5*xLm2(x)*om + jnp.log1p(om/(x**2 - 1))
    gam = -0.5*jnp.log1p(om/(x**2 - 1)) + q*g1
    return psi, gam, rho2

def Ham(P, p, q):
    psi, gam, rho2 = fields(P, q)
    X, Y, Z = P
    k = -jnp.expm1(-2*gam)                       # 1 - e^{-2 gamma} = O(rho^2)
    kr = k/jnp.maximum(rho2, 1e-300)
    pr2 = (p[0]*X + p[1]*Y)**2
    return 0.5*jnp.exp(4*psi)*(p @ p - kr*pr2 - k*p[2]**2)

dHdP = jax.jit(jax.grad(Ham, 0)); dHdp = jax.jit(jax.grad(Ham, 1)); Hj = jax.jit(Ham)

R0 = 2.0e4
def trace(b, inc, al, qq):
    n = np.array([np.sin(inc), 0, np.cos(inc)])
    e1 = np.array([0, 1.0, 0]); e2 = np.array([-np.cos(inc), 0, np.sin(inc)])
    P = R0*n + b*(np.cos(al)*e1 + np.sin(al)*e2)
    p = -n.copy()
    def f(s, Yv):
        P, p = jnp.asarray(Yv[:3]), jnp.asarray(Yv[3:])
        return np.concatenate([np.asarray(dHdp(P, p, qq)), -np.asarray(dHdP(P, p, qq))])
    def xof(Yv):
        rho2 = Yv[0]**2 + Yv[1]**2
        return (np.sqrt(rho2 + (Yv[2] + 1)**2) + np.sqrt(rho2 + (Yv[2] - 1)**2))/2
    cap = lambda s, Yv: xof(Yv) - 1.5; cap.terminal = True
    esc = lambda s, Yv: np.dot(Yv[:3], Yv[:3]) - (R0 + 10)**2; esc.terminal = True; esc.direction = 1
    sol = solve_ivp(f, (0, 1e6), np.concatenate([P, p]), method='DOP853', rtol=1e-12, atol=1e-12, events=[cap, esc])
    if len(sol.t_events[0]) == 0 and len(sol.t_events[1]) == 0:
        raise RuntimeError(f'ray ended without capture or escape: {sol.message}')
    return len(sol.t_events[0]) > 0

NSTEP = [0]; T0 = time.time()
NTOT = 2*(2 + int(np.ceil(np.log2(1.3/1e-10))))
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
    D = (bp - bm)/(2*qq)/(-2/15)
    rule = 2*0.82555666*(0.25 - 0.75*np.cos(al)**2*np.sin(inc)**2)
    print(f'RESULT inc {sys.argv[1]:>5s} alpha {sys.argv[2]:>5s}  b0 {(bp + bm)/2:.7f}  db/dM2 {D:+.5f}  rule {rule:+.5f}', flush=True)
