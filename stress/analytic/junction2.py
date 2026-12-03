"""The black-shell junction at O(a^2), analytically, with the Hartle-Thorne exterior (ht.py).

Shell r = R0 + eps^2 xi(theta), xi = xi0 + xi2 P2, R0 = 9/4 (M = 1 bare), shell coordinates (t, theta, phi) = exterior's.
  AdS (k -> oo, rigid gluing): the induced metric must be (N^2/At^2) x [round sphere] in the co-rotating frame. On the
  shell N^2 = f(1+2h) and the spatial 2-metric is r^2(1+2k)(dth^2 + sin^2 dph^2), already conformally round in theta;
  equatorial/axial symmetry forbid a reparametrisation, so  r^2(1+2k) = N^2/At^2  pointwise.
  Reference (static, linearised tide U = eps^2 u2 r~^2 P2, rigid gluing t~ = B t, phi~ = phi + Om t, Om = -w(R0)):
  same argument, theta~ = theta, and  B^2 e^{2U} = N^2,  e^{-2U} S^2 = r^2(1+2k)  on the shell, S = R0 + eps^2(s0 + s2 P2).
  Traceless gas: tr K_out = tr K_ref.
l = 2 sector: unknowns xi2, K, s2, u2; l = 0: xi0, dM, s0, B2, dlnAt (one gauge freedom: the bare-mass split).
Checks: M2/M2^Kerr = 1 + (8/5) K/j^2 (HT) vs 0.7725 (both codes); shell area vs 81/16 - (16/9) chi^2.
Outputs: the gas anisotropy and momentum at O(a^2)/O(a), the orbit-population quadrupole zeta, the Tolman violation.
"""
import sympy as sp
from ht import metric, r, th, eps, j, Kq, dM

R0 = sp.Rational(9, 4)
L3 = sp.Symbol('L3', positive=True)             # ln 3 (the only transcendental: Q_2 at r/M - 1 = 5/4)
def _L(e):
    e = sp.sympify(e)
    return sp.expand(e.subs({sp.log(9): 2 * L3, sp.log(3): L3}))
xi0, xi2, s0, s2, u2, B2, dA = sp.symbols('xi0 xi2 s0 s2 u2 B2 dlnA', real=True)
c = sp.symbols('c', real=True)                     # c = cos(theta)
P2 = (3 * c**2 - 1) / 2


class S3:
    """truncated series a0 + a1 eps + a2 eps^2 with sympy coefficients"""
    def __init__(self, a0, a1=0, a2=0): self.c = [sp.sympify(a0), sp.sympify(a1), sp.sympify(a2)]
    @staticmethod
    def of(expr):
        expr = sp.sympify(expr)
        if not expr.has(eps): return S3(_L(expr))
        return S3(*[_L(v) for v in taylor2(expr)])
    def __add__(s, o): o = o if isinstance(o, S3) else S3(o); return S3(*[s.c[k] + o.c[k] for k in range(3)])
    __radd__ = __add__
    def __neg__(s): return S3(*[-v for v in s.c])
    def __sub__(s, o): return s + (-(o if isinstance(o, S3) else S3(o)))
    def __rsub__(s, o): return (o if isinstance(o, S3) else S3(o)) - s
    def __mul__(s, o):
        o = o if isinstance(o, S3) else S3(o); a, b = s.c, o.c
        return S3(a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[0] * b[2] + a[1] * b[1] + a[2] * b[0])
    __rmul__ = __mul__
    def inv(s):
        a0, a1, a2 = s.c
        return S3(1 / a0, -a1 / a0**2, -a2 / a0**2 + a1**2 / a0**3)
    def __truediv__(s, o): return s * (o if isinstance(o, S3) else S3(o)).inv()
    def sqrt(s):
        a0, a1, a2 = s.c; r0 = sp.sqrt(a0)
        return S3(r0, a1 / (2 * r0), a2 / (2 * r0) - a1**2 / (8 * r0**3))
    def simp(s): return S3(*[_L(v) for v in s.c])


def taylor2(expr):
    """coefficients of eps^0, eps^1, eps^2"""
    e0 = expr.subs(eps, 0)
    e1 = sp.diff(expr, eps).subs(eps, 0)
    e2 = sp.diff(expr, eps, 2).subs(eps, 0) / 2
    return e0, e1, e2


def inv4(gs):
    """inverse of a 4x4 S3 matrix with structure (0,3) block + diagonal (1,1), (2,2)"""
    gi = [[S3(0) for _ in range(4)] for _ in range(4)]
    det = gs[0][0] * gs[3][3] - gs[0][3] * gs[0][3]
    idet = det.inv()
    gi[0][0] = gs[3][3] * idet; gi[3][3] = gs[0][0] * idet; gi[0][3] = gi[3][0] = -(gs[0][3] * idet)
    gi[1][1] = gs[1][1].inv(); gi[2][2] = gs[2][2].inv()
    return gi


def shell_quantities(gfun, rsym, embed, tangents, second, normal_cov, pts):
    """K_ab, h_ab (3x3 lists of S3) at the shell points (cos theta values)."""
    dgr = gfun.diff(rsym); dgt = gfun.diff(th)
    out = []
    for cv in pts:
        pos = {rsym: embed.subs(c, cv), th: sp.acos(cv)}
        gs = [[S3.of(sp.sympify(gfun[a, b]).subs(pos)) for b in range(4)] for a in range(4)]
        dgs = {1: [[S3.of(sp.sympify(dgr[a, b]).subs(pos)) for b in range(4)] for a in range(4)],
               2: [[S3.of(sp.sympify(dgt[a, b]).subs(pos)) for b in range(4)] for a in range(4)]}
        zero = [[S3(0)] * 4 for _ in range(4)]
        dg = [zero, dgs[1], dgs[2], zero]
        gi = inv4(gs)
        G = [[[sum((gi[l][k] * (dg[m][k][q] + dg[q][k][m] - dg[k][m][q]) for k in range(4)), S3(0)) * sp.Rational(1, 2)
               for q in range(4)] for m in range(4)] for l in range(4)]
        E = [[S3.of(sp.sympify(v).subs(c, cv)) for v in row] for row in tangents]
        E2 = {k: [S3.of(sp.sympify(v).subs(c, cv)) for v in vec] for k, vec in second.items()}
        nl = [S3.of(sp.sympify(v).subs(c, cv)) for v in normal_cov]
        nn = sum((gi[a][b] * nl[a] * nl[b] for a in range(4) for b in range(4)), S3(0))
        inrm = nn.sqrt().inv()
        n = [v * inrm for v in nl]
        K = [[None] * 3 for _ in range(3)]; h = [[None] * 3 for _ in range(3)]
        for a in range(3):
            for b in range(3):
                acc = [E2.get((a, b), [S3(0)] * 4)[m] + sum((G[m][p][q] * E[a][p] * E[b][q] for p in range(4) for q in range(4)), S3(0))
                       for m in range(4)]
                K[a][b] = (-sum((n[m] * acc[m] for m in range(4)), S3(0))).simp()
                h[a][b] = sum((gs[p][q] * E[a][p] * E[b][q] for p in range(4) for q in range(4)), S3(0)).simp()
        out.append((K, h))
    return out


def series_matrix(M):
    return [[taylor2(sp.expand(M[a, b])) if M[a, b] != 0 else (0, 0, 0) for b in range(3)] for a in range(3)]


if __name__ == '__main__':
    import time
    t0 = time.time()
    # ---------------- exterior
    g = metric()
    xi = xi0 + xi2 * P2
    sth = sp.sqrt(1 - c**2)
    # d/dtheta of P2(cos theta) = -3 c s ;  d2/dtheta2 = -3 (c^2 - s^2)
    xi_t = -3 * xi2 * c * sth; xi_tt = -3 * xi2 * (2 * c**2 - 1)
    embed = R0 + eps**2 * xi
    tang = [[1, 0, 0, 0], [0, eps**2 * xi_t, 1, 0], [0, 0, 0, 1]]
    second = {(1, 1): [0, eps**2 * xi_tt, 0, 0]}
    ncov = [0, 1, -eps**2 * xi_t, 0]
    pts = [sp.Integer(0), 1 / sp.sqrt(3)]           # equator (P2 = -1/2), P2 = 0
    print('exterior K ...', flush=True)
    ext = shell_quantities(g, r, embed, tang, second, ncov, pts)
    print(f'  done ({time.time()-t0:.0f} s)', flush=True)

    # ---------------- reference: static, linearised tide, rigid gluing
    B = sp.Rational(1, 3) + eps**2 * B2; Om = -2 * eps * j / R0**3
    P2t = (3 * sp.cos(th)**2 - 1) / 2
    U = eps**2 * u2 * r**2 * P2t
    gr = sp.diag(-sp.exp(2 * U), sp.exp(-2 * U), sp.exp(-2 * U) * r**2, sp.exp(-2 * U) * r**2 * sp.sin(th)**2)
    S = R0 + eps**2 * (s0 + s2 * P2)
    S_t = -3 * s2 * c * sth; S_tt = -3 * s2 * (2 * c**2 - 1)
    tang_r = [[B, 0, 0, Om], [0, eps**2 * S_t, 1, 0], [0, 0, 0, 1]]
    second_r = {(1, 1): [0, eps**2 * S_tt, 0, 0]}
    ref = shell_quantities(gr, r, S, tang_r, second_r, [0, 1, -eps**2 * S_t, 0], pts)
    print(f'  reference done ({time.time()-t0:.0f} s)', flush=True)

    def inv3(h):   # block (0,2) + (1,1)
        det = h[0][0] * h[2][2] - h[0][2] * h[0][2]; idt = det.inv()
        hi = [[S3(0)] * 3 for _ in range(3)]
        hi[0][0] = h[2][2] * idt; hi[2][2] = h[0][0] * idt; hi[0][2] = hi[2][0] = -(h[0][2] * idt); hi[1][1] = h[1][1].inv()
        return hi
    def lapse2(h): return -h[0][0] + h[0][2] * h[0][2] / h[2][2]
    def trace(K, h):
        hi = inv3(h); return sum((hi[a][b] * K[b][a] for a in range(3) for b in range(3)), S3(0))
    At2 = sp.Rational(4, 27)**2 * (1 + 2 * eps**2 * dA)
    eqs = []; chk = []
    for (Ke, he), (Kr, hr) in zip(ext, ref):
        N2 = lapse2(he)
        for expr in (he[1][1] * S3.of(At2) - N2,          # AdS: r^2(1+2k) At^2 = N^2
                     lapse2(hr) - N2,                     # reference lapse
                     hr[1][1] - he[1][1],                 # reference spatial geometry
                     trace(Ke, he) - trace(Kr, hr)):      # traceless gas
            for order in (0, 1):
                assert sp.simplify(expr.c[order]) == 0, ('lower order not satisfied', order, expr.c[order])
            eqs.append(sp.expand(expr.c[2]))
        # also check h_phiphi and h_tphi agree (they must, automatically)
        chk.append(((hr[2][2] - he[2][2]).c[2], (hr[0][2] - he[0][2]).c[1]))
    unknowns = [xi0, xi2, Kq, s0, s2, u2, B2, dA]          # dM kept free (bare-mass gauge)
    sol = sp.solve(eqs, unknowns, dict=True)
    print('solutions:', len(sol)); sol = sol[0]
    sol = {k_: sp.factor(sp.together(v)) for k_, v in sol.items()}
    for k_, v in sol.items(): print('  ', k_, '=', v, ' ~', sp.N(v.subs({j: 1, dM: 0, L3: sp.log(3)}), 12))
    for a_, b_ in chk: print('   automatic conditions after solving (h_phph, h_tphi):', sp.simplify(a_.subs(sol)), sp.simplify(b_))
    import pickle
    pickle.dump(dict(sol=sol, eqs=eqs), open('sol2.pkl', 'wb'))
    # checks
    M2ratio = 1 + sp.Rational(8, 5) * sol[Kq] / j**2
    print('M2/M2Kerr =', sp.factor(sp.together(M2ratio)), '=', sp.N(M2ratio.subs({j: 1, L3: sp.log(3)}), 15), '(both codes: 0.7725)')
    # area: A/4pi = l=0 part of h_thth; l=0 part = value at P2 = 0 point (pts[1]); in units of M_tot = 1 + eps^2 dM
    C_l0 = ext[1][1][1][1].c[2].subs(sol)
    area2 = sp.simplify(C_l0 - 2 * R0**2 * dM)
    print('area coefficient (A/4pi M^2 = 81/16 + a2 chi^2): a2 =', sp.factor(area2 / j**2), '(expected -16/9)')
    # ---------------- gas quantities at the two points
    res = {}
    for name, (Ke, he), (Kr, hr) in zip(('eq', 'P2=0'), ext, ref):
        hi = inv3(he)
        Sm = [[(-(sum((hi[a][d] * (Ke[d][b] - Kr[d][b]) for d in range(3)), S3(0)))) * sp.Rational(1, 1) * (1 / (8 * sp.pi)) for b in range(3)] for a in range(3)]
        Sl = [[sum((he[a][d] * Sm[d][b] for d in range(3)), S3(0)) for b in range(3)] for a in range(3)]
        N = lapse2(he).sqrt(); w0 = -he[0][2] / he[2][2]          # ZAMO angular velocity on the shell
        et = [S3(1) / N, S3(0), w0 / N]; ey = [S3(0), he[1][1].sqrt().inv(), S3(0)]; ep = [S3(0), S3(0), he[2][2].sqrt().inv()]
        comp = lambda u, v: sum((u[a] * Sl[a][b] * v[b] for a in range(3) for b in range(3)), S3(0))
        E, pth, pph, jm = comp(et, et), comp(ey, ey), comp(ep, ep), -comp(et, ep)
        v = jm / (E + pph)
        # Landau boost along phi with v = j/(E + p_phi): T'^{phiphi} = gamma^2 (p_phi - 2 v j + v^2 E), gamma^2 = 1 + v^2,
        # so to O(v^2): p_phi,rest = p_phi - v j, E_rest = E - v j
        Er = E - v * jm; pphr = pph - v * jm
        # Tolman combination ln(T|xi|) = (1/3) ln E_rest + ln N - v^2/2  (order eps^2 part)
        f2 = (sp.Rational(1, 3) * Er.c[2] / Er.c[0] + sp.Rational(1, 2) * lapse2(he).c[2] / lapse2(he).c[0]
              - (v.c[1])**2 / 2)
        hiR = inv3(hr)
        def aniso(Kx, hx):        # (K_thth/h_thth - K_phph/h_phph) at O(eps^2)
            return (Kx[1][1] / hx[1][1] - Kx[2][2] / hx[2][2]).c[2].subs(sol)
        res[name] = dict(E0=Er.c[0], aniso2=(pth - pphr).c[2].subs(sol), j1=jm.c[1], f2=f2.subs(sol), Er2=Er.c[2].subs(sol),
                         a_out=-aniso(Ke, he) / (8 * sp.pi), a_ref=aniso(Kr, hr) / (8 * sp.pi),
                         a_boost=(pphr - pph).c[2].subs(sol) * -1,
                         f_eps=(sp.Rational(1, 3) * Er.c[2] / Er.c[0]).subs(sol), f_N=(sp.Rational(1, 2) * lapse2(he).c[2] / lapse2(he).c[0]).subs(sol),
                         f_v=-(v.c[1])**2 / 2)
    E0 = res['eq']['E0']
    zeta_aniso = sp.simplify(-4 * res['eq']['aniso2'] / E0)
    print('eps0 =', sp.simplify(E0), '=', sp.N(E0, 12))
    zeta_aniso = sp.factor(sp.together(zeta_aniso / j**2))
    print('zeta/chi^2 (from anisotropy) =', zeta_aniso, '=', sp.N(zeta_aniso.subs({dM: 0, L3: sp.log(3)}), 15), '; dM-dependence:', sp.simplify(sp.diff(zeta_aniso, dM)))
    Bf = sp.simplify(-(res['eq']['f2'] - res['P2=0']['f2']) * 2)      # f = A + B P2: f(eq) - f(P2=0) = -B/2
    zT = sp.factor(sp.together(-9 * Bf / j**2))
    print('zeta/chi^2 (from the Tolman violation, -9B) =', zT, '=', sp.N(zT.subs({dM: 0, L3: sp.log(3)}), 15))
    print('momentum density at O(a), equator (per j):', sp.N(res['eq']['j1'], 12))
    pickle.dump(dict(sol=sol, res=res, zeta=zeta_aniso), open('sol2.pkl', 'wb'))
    num = lambda e: float(sp.N(sp.sympify(e).subs({j: 1, dM: 0, L3: sp.log(3)})))
    q = res['eq']
    print('decomposition of zeta/chi^2 = -4 (p_th - p_ph)_rest / eps0 at the equator:')
    for k_ in ('a_out', 'a_ref', 'a_boost'):
        print(f"   {k_:8s}: {-4 * num(q[k_]) / num(E0):+.6f}")
    print(f"   sum     : {-4 * (num(q['a_out']) + num(q['a_ref']) + num(q['a_boost'])) / num(E0):+.6f}")
    print('decomposition of the Tolman violation ln(T|xi|) = A + B P2, -9B = zeta/chi^2 (pieces: energy density, lapse, rotation):')
    for k_ in ('f_eps', 'f_N', 'f_v'):
        print(f"   {k_:6s}: {-9 * (-2) * (num(res['eq'][k_]) - num(res['P2=0'][k_])):+.6f}")
    print(f'total {time.time()-t0:.0f} s')
