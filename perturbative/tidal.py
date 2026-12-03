"""Exterior fixed by the AdS junction (rigid gluing, large k); subtraction interior = regular stationary
axisymmetric vacuum (Minkowski + tidal mass/current multipoles), glued rigidly; traceless subtracted matter."""
import sys, time; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blackshell as B
from blackshell import *
import sympy as sp
from sympy import Rational as Qr

# ---------------------------------------------------------------- interior perturbative vacuum solution
def interior_tidal(N, Lf=lambda n: n // 2, Lw=lambda n: (n - 1) // 2):
    """f, omega, gamma to O(a^N) as sympy polynomials in (r, yt) with free tidal amplitudes.
    Solved in Weyl coords: R = rho^2, z.  f = 1 + sum a^n f_n (n even), omega = sum a^n omega_n (n odd),
    omega_n = R * w_n.  Tidal freedom: f_n += sum_l c_{n,2l} H_{2l}(3D harmonic), w_n += sum_l w_{n,2l} K_{2l}(5D harmonic)."""
    a, R, z, r, yt = sp.symbols('a R z r yt')
    lap = lambda F: 4 * R * sp.diff(F, R, 2) + 4 * sp.diff(F, R) + sp.diff(F, z, 2)
    dot = lambda F, G: 4 * R * sp.diff(F, R) * sp.diff(G, R) + sp.diff(F, z) * sp.diff(G, z)
    def harmonic(deg, lap_op):
        # even-in-z polynomial of total degree deg (R counts 2) annihilated by lap_op; returns basis element (one, up to normalisation)
        cs = sp.symbols(f'h0:{deg + 1}')
        monos = [R**i * z**(deg - 2 * i) for i in range(deg // 2 + 1)]
        P = sum(c * mn for c, mn in zip(cs, monos))
        eqs = sp.Poly(sp.expand(lap_op(P)), R, z).coeffs()
        sol = sp.solve(eqs, cs[1:], dict=True)[0]
        P = P.subs(sol).subs(cs[0], 1)
        return sp.expand(P)
    def particular(lin, P, cs):
        lin = sp.expand(lin)
        if lin == 0: return sp.Integer(0)
        coeffs = sp.Poly(lin, R, z).coeffs()
        Am, bv = sp.linear_eq_to_matrix(coeffs, cs)
        res = sp.linsolve((Am, bv), cs)
        assert res != sp.EmptySet, "no particular solution"
        vals = list(res)[0]
        Pn = P.subs(dict(zip(cs, vals)))
        return sp.expand(Pn.subs({c: 0 for c in cs}))
    lap5 = lambda F: 4 * R * sp.diff(F, R, 2) + 8 * sp.diff(F, R) + sp.diff(F, z, 2)   # 5D axisymmetric Laplacian (omega = R w)
    f = {0: sp.Integer(1)}; w = {}; tidal = []
    fser = lambda n: sum(a**k * f.get(k, 0) for k in range(n + 1))
    wser = lambda n: sum(a**k * w.get(k, 0) for k in range(n + 1))
    for n in range(1, N + 1):
        if n % 2 == 1:   # omega equation at order n:  div(f^2 grad(R w)/R) = 0  ->  linear in w_n with sources
            F2 = sp.expand(fser(n) ** 2)
            dmax = 2 * n + 2
            cs = []; P = 0
            for i in range(dmax // 2 + 1):
                for j in range(0, dmax - 2 * i + 1, 2):
                    c = sp.Symbol(f'p{i}_{j}'); cs.append(c); P += c * R**i * z**j
            W = wser(n - 2) + a**n * P
            # div( F2 grad(R W)/R ) in (R,z):  d_rho(.)+ ./rho + d_z(.)  with  grad_rho = 2 rho d_R
            om = R * W
            Vr = F2 * 2 * sp.sqrt(R) * sp.diff(om, R) / R   # rho-component /rho^2 -> careful: use A = F2*om_rho/R, divergence = A_rho + A/rho + (F2 om_z/R)_z
            # write everything in R: A = F2 * 2 sqrt(R) om_R / R ;  A_rho + A/rho = 2 sqrt(R) A_R + A/sqrt(R)
            Arho = F2 * 2 * sp.sqrt(R) * sp.diff(om, R) / R
            div = 2 * sp.sqrt(R) * sp.diff(Arho, R) + Arho / sp.sqrt(R) + sp.diff(F2 * sp.diff(om, z) / R, z)
            eq = sp.expand(sp.series(sp.expand(div), a, 0, n + 1).removeO().coeff(a, n))
            Pn = particular(eq, P, cs)
            # remaining free symbols = homogeneous (5D harmonic) freedom; replace by named tidal amplitudes
            free = sorted(Pn.free_symbols & set(cs), key=str)
            Pn = Pn.subs({c: 0 for c in free})
            hom = 0
            for l in range(1, Lw(n) + 1):
                wsym = sp.Symbol(f'w{n}_{2*l}'); tidal.append(wsym)
                hom += wsym * harmonic(2 * l, lap5)
            w[n] = sp.expand(Pn + hom)
        else:            # f equation: f lap f = (grad f)^2 - f^4 (grad om)^2 / R
            dmax = 2 * n + 2
            cs = []; P = 0
            for i in range(dmax // 2 + 1):
                for j in range(0, dmax - 2 * i + 1, 2):
                    c = sp.Symbol(f'p{i}_{j}'); cs.append(c); P += c * R**i * z**j
            Fs = fser(n - 2) + a**n * P; Ws = wser(n - 1)
            om = R * Ws
            gradom2 = 4 * R * sp.diff(om, R)**2 + sp.diff(om, z)**2
            eq = Fs * lap(Fs) - dot(Fs, Fs) + Fs**4 * gradom2 / R
            eq = sp.expand(sp.series(sp.expand(eq), a, 0, n + 1).removeO().coeff(a, n))
            Pn = particular(eq, P, cs)
            free = sorted(Pn.free_symbols & set(cs), key=str)
            Pn = Pn.subs({c: 0 for c in free})
            Pn = Pn - Pn.subs({R: 0, z: 0})       # drop constant (time rescaling)
            hom = 0
            for l in range(1, Lf(n) + 1):
                csym = sp.Symbol(f'c{n}_{2*l}'); tidal.append(csym)
                hom += csym * harmonic(2 * l, lap)
            f[n] = sp.expand(Pn + hom)
    fT = fser(N); wT = wser(N); omT = sp.expand(R * wT)
    # gamma from quadrature: gamma_R = (1/(8 f^2))(4R f_R^2 - f_z^2) - (f^2/(8R))(4R om_R^2 - om_z^2)
    gR = (4 * R * sp.diff(fT, R)**2 - sp.diff(fT, z)**2) / (8 * fT**2) - fT**2 * (4 * R * sp.diff(omT, R)**2 - sp.diff(omT, z)**2) / (8 * R)
    gR = sp.expand(sp.series(sp.cancel(sp.expand(gR)), a, 0, N + 1).removeO())
    gam = sp.integrate(gR, (R, 0, R))
    gz = (R / fT**2) * sp.diff(fT, R) * sp.diff(fT, z) - fT**2 * sp.diff(omT, R) * sp.diff(omT, z)
    gz = sp.expand(sp.series(sp.cancel(sp.expand(gz)), a, 0, N + 1).removeO())
    chk = sp.expand(sp.series(sp.diff(gam, z) - gz, a, 0, N + 1).removeO())
    assert chk == 0, f"gamma integrability violated: {chk}"
    conv = {R: r**2 * (1 - yt**2), z: r * yt}
    return sp.expand(fT.subs(conv)), sp.expand(omT.subs(conv)), sp.expand(gam.subs(conv)), tidal

def interior_weyl_formulas():
    """Weyl-form interior  -f(dt-w dphi)^2 + f^-1[e^{2g}(dr^2 + r^2 dyt^2/(1-yt^2)) + r^2(1-yt^2) dphi^2],
    shell r = R(y), yt = Y(y), t~ = A t, phi~ = phi + Om t."""
    f, fr, fy, w, wr, wy, G, Gr, Gy, r, yt, A, Om, Rp, Rpp, Yp, Ypp = sp.symbols(
        "fi fir fiy wi wir wiy Gi Gir Giy r yt A Om Rp Rpp Yp Ypp")
    g = sp.zeros(4, 4)
    g[0, 0] = -f; g[0, 3] = g[3, 0] = f * w
    g[3, 3] = -f * w**2 + r**2 * (1 - yt**2) / f
    g[1, 1] = G / f; g[2, 2] = G * r**2 / (f * (1 - yt**2))
    def D(e, which):
        if which == 1: return sp.diff(e, f) * fr + sp.diff(e, w) * wr + sp.diff(e, G) * Gr + sp.diff(e, r)
        return sp.diff(e, f) * fy + sp.diff(e, w) * wy + sp.diff(e, G) * Gy + sp.diff(e, yt)
    dg = [sp.zeros(4, 4) for _ in range(4)]
    for mu in (1, 2):
        for i in range(4):
            for j in range(4):
                dg[mu][i, j] = D(g[i, j], mu)
    ginv = sp.zeros(4, 4); det = g[0, 0] * g[3, 3] - g[0, 3]**2
    ginv[0, 0] = g[3, 3] / det; ginv[3, 3] = g[0, 0] / det; ginv[0, 3] = ginv[3, 0] = -g[0, 3] / det
    ginv[1, 1] = 1 / g[1, 1]; ginv[2, 2] = 1 / g[2, 2]
    E = [[A, 0, 0, Om], [0, Rp, Yp, 0], [0, 0, 0, 1]]
    dE = [[[0] * 4 for _ in range(3)] for _ in range(3)]; dE[1][1] = [0, Rpp, Ypp, 0]
    nn = ginv[1, 1] * Yp**2 + ginv[2, 2] * Rp**2
    nlow = [0, Yp / sp.sqrt(nn), -Rp / sp.sqrt(nn), 0]
    K, h = B._K_and_h(g, dg, ginv, E, dE, nlow)
    syms = dict(f=f, fr=fr, fy=fy, w=w, wr=wr, wy=wy, G=G, Gr=Gr, Gy=Gy, r=r, yt=yt, A=A, Om=Om, Rp=Rp, Rpp=Rpp, Yp=Yp, Ypp=Ypp)
    return K, h, syms

# ---------------------------------------------------------------- driver
def run(N, sK_value=10**6, verbose=True, Lf=lambda n: n // 2, Lw=lambda n: (n - 1) // 2):
    import pickle, os
    T0 = time.time()
    M = N // 2
    key = f"./tidal_int_N{N}_{Lf(2)}{Lf(4)}_{Lw(3)}{Lw(5)}.pkl"
    if os.path.exists(key):
        fi, wi, gi, tidal = pickle.load(open(key, "rb"))
    else:
        fi, wi, gi, tidal = interior_tidal(N, Lf, Lw)
        pickle.dump((fi, wi, gi, tidal), open(key, "wb"))
    if verbose: print("interior tidal amplitudes:", tidal, f"({time.time()-T0:.0f}s)")
    # second-interior unknowns
    extra = [str(t) for t in tidal]
    for m in range(1, M + 1):
        extra += [f"R{2*m}_{2*n}" for n in range(m + 1)] + [f"D{2*m}_{j}" for j in range(m)] + [f"B{2*m}"]
    extra += [f"W{2*m+1}" for m in range(0, M + 1)]
    B.GEN["extra"] = extra
    bs = BlackShell(N, interior="ads", sK_value=sK_value, verbose=False)
    bs.build_metric(); bs.build_shell(); bs.build_junction()
    F, y, P = bs.F, bs.y, bs.P
    if verbose: print(f"exterior + AdS junction built ({time.time()-T0:.0f}s)")
    # tidal interior embedding
    Rs = TS(F, N, {(0, 0): F(Qr(9, 4))}); Ys = TS(F, N, {(0, 0): y}); As = TS(F, N, {(0, 0): F(Qr(1, 3))}); Ws = TS(F, N)
    for m in range(1, M + 1):
        Rs = Rs + TS(F, N, {(2 * m, 0): sum(P[f"R{2*m}_{2*n}"] * y**(2 * n) for n in range(m + 1))})
        Ys = Ys + TS(F, N, {(2 * m, 0): y * (1 - y**2) * sum(P[f"D{2*m}_{j}"] * y**(2 * j) for j in range(m))})
        As = As + TS(F, N, {(2 * m, 0): P[f"B{2*m}"]})
    for m in range(0, M + 1):
        Ws = Ws + TS(F, N, {(2 * m + 1, 0): P[f"W{2*m+1}"]})
    a, r, yt = sp.symbols('a r yt')
    def ser(expr):   # sympy poly in a, r, yt, tidal -> TS evaluated at r=Rs, yt=Ys
        env = {r: Rs, yt: Ys}
        env.update({t: P[str(t)] for t in tidal})
        out = TS(F, N)
        e = sp.expand(expr)
        for n in range(N + 1):
            cn = e.coeff(a, n)
            if cn == 0: continue
            out = out + eval_series(cn, env, F, N) * TS(F, N, {(n, 0): F.one})
        return out
    Gexp = sp.expand(sp.series(sp.exp(2 * gi), a, 0, N + 1).removeO())
    Ki, hi, S2 = interior_weyl_formulas()
    env2 = {S2["f"]: ser(fi), S2["fr"]: ser(sp.diff(fi, r)), S2["fy"]: ser(sp.diff(fi, yt)),
            S2["w"]: ser(wi), S2["wr"]: ser(sp.diff(wi, r)), S2["wy"]: ser(sp.diff(wi, yt)),
            S2["G"]: ser(Gexp), S2["Gr"]: ser(sp.diff(Gexp, r)), S2["Gy"]: ser(sp.diff(Gexp, yt)),
            S2["r"]: Rs, S2["yt"]: Ys, S2["A"]: As, S2["Om"]: Ws,
            S2["Rp"]: Rs.d_y(), S2["Rpp"]: Rs.d_y().d_y(), S2["Yp"]: Ys.d_y(), S2["Ypp"]: Ys.d_y().d_y()}
    cache = {}
    Kt = [[eval_series(Ki[i, j], env2, F, N, cache) for j in range(3)] for i in range(3)]
    ht = [[eval_series(hi[i, j], env2, F, N, cache) for j in range(3)] for i in range(3)]
    if verbose: print(f"tidal interior K, h built ({time.time()-T0:.0f}s)")
    trd = TS(F, N)
    for i in range(3):
        for j in range(3):
            if bs.hinv[i][j] is not None: trd = trd + bs.hinv[i][j] * (bs.Kout[i][j] - Kt[i][j])
    eqs = {"ads_" + k: v for k, v in bs.eqs.items() if k != "trK"}
    eqs.update({"mk_h_tt": bs.hout[0][0] - ht[0][0], "mk_h_tphi": bs.hout[0][2] - ht[0][2],
                "mk_h_phiphi": bs.hout[2][2] - ht[2][2], "mk_h_yy": bs.hout[1][1] - ht[1][1], "mk_trK": trd})
    # stage-wise solve
    sol = {}
    for m in range(0, M + 1):
        names = [n for n in stage_unknowns(m) if n in bs.pnames and not n.startswith("Om") or n == f"Om{2*m+1}"]
        names += [f"W{2*m+1}"]
        if m >= 1:
            names += [f"R{2*m}_{2*n}" for n in range(m + 1)] + [f"D{2*m}_{j}" for j in range(m)] + [f"B{2*m}"]
            names += [str(t) for t in tidal if str(t).startswith(f"c{2*m}_") or str(t).startswith(f"w{2*m+1}_")]
        unk = [sp.Symbol(n) for n in names]
        E = []
        for name, s_ in eqs.items():
            for order in (2 * m, 2 * m + 1):
                if order > N: continue
                for e in bs._coeff_equations(s_, order):
                    e = sp.expand(e.subs(sol))
                    if e != 0: E.append(e)
        Amat, b = sp.linear_eq_to_matrix(E, unk)
        rank = Amat.rank()
        res = sp.linsolve((Amat, b), unk)
        print(f"stage {m}: {len(E)} eqs, {len(unk)} unknowns, rank {rank} -> ", "INCONSISTENT" if res == sp.EmptySet else "ok")
        if res == sp.EmptySet: return sol
        vals = list(res)[0]
        free = set()
        for u, v in zip(unk, vals):
            v = sp.simplify(v); free |= (v.free_symbols & set(unk)); sol[u] = v
        if free: print("   free:", sorted(map(str, free)))
        sol = {k_: sp.simplify(v.subs(sol)) for k_, v in sol.items()}
    num = {sp.Symbol('ln3'): sp.log(3), sp.Symbol('ln2'): sp.log(2)}
    for k_, v in sol.items():
        if str(k_).startswith(('q', 'x', 'c', 'w')): print(f"  {str(k_):7s} = {sp.N(v.subs(num), 8)}")
    return sol

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    extra = int(sys.argv[2]) if len(sys.argv) > 2 else 0     # extra tidal multipoles per order
    run(N, Lf=lambda n: n // 2 + extra, Lw=lambda n: (n - 1) // 2 + extra)
