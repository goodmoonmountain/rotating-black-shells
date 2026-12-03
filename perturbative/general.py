"""General stationary axisymmetric vacuum exterior (perturbative Ernst solution, all mass and current
multipoles free) + interior (AdS or Minkowski), rigid gluing, pointwise tracelessness."""
import sys, time, pickle, os
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as sp
from sympy import Rational as Qr
import blackshell as B
from blackshell import TS, eval_series, BlackShell, stage_unknowns
from ernst2 import Ernst

def exterior_fw(N, reconstruct=False):
    """f, omega as dicts order -> sympy expr in (x, y, Q, modes), sigma = 1, m = 1 (modulo monopole modes).
    reconstruct=False (default): skip the slow symbolic f, omega reconstruction and pickle (None, None, modes, U, V),
    which is all num_mp / run_order need. Use reconstruct=True only for the old symbolic junction / fluid scripts."""
    cache = f"./ernst_N{N}.pkl"
    if os.path.exists(cache):
        out = pickle.load(open(cache, "rb"))
        if out[0] is not None or not reconstruct: return out
    E = Ernst(N); E.run()
    if not reconstruct:
        out = (None, None, E.modes, {k: v.as_expr() for k, v in E.U.items()}, {k: v.as_expr() for k, v in E.V.items()})
        pickle.dump(out, open(cache, "wb"))
        return out
    F = E.F; x, y = E.x, E.y
    U = {k: v for k, v in E.U.items()}; V = {k: v for k, v in E.V.items()}
    # a-series arithmetic with field coefficients
    def ser(d): return {k: d.get(k, F.zero) for k in range(N + 1)}
    def mul(A, Bd):
        out = {k: F.zero for k in range(N + 1)}
        for i, ai in A.items():
            for j, bj in Bd.items():
                if i + j <= N: out[i + j] += ai * bj
        return out
    def inv(A):
        a0 = A[0]; out = {0: 1 / a0}
        for k in range(1, N + 1):
            s = F.zero
            for j in range(1, k + 1): s += A.get(j, F.zero) * out[k - j]
            out[k] = -s / a0
        return out
    Us, Vs = ser(U), ser(V)
    one = {k: (F.one if k == 0 else F.zero) for k in range(N + 1)}
    # E = (1 - xi)(1 + xi*) / |1 + xi|^2 ;  xi = U + iV
    numR = mul({k: one[k] - Us[k] for k in range(N + 1)}, {k: one[k] + Us[k] for k in range(N + 1)})
    numR = {k: numR[k] - mul(Vs, Vs)[k] for k in range(N + 1)}            # (1-U)(1+U) - V^2 ... careful: (1-U-iV)(1+U-iV) = (1-U)(1+U) - V^2 - iV(1+U) - iV(1-U)
    numI = {k: -2 * Vs[k] for k in range(N + 1)}                          # -2V
    den = mul({k: one[k] + Us[k] for k in range(N + 1)}, {k: one[k] + Us[k] for k in range(N + 1)})
    den = {k: den[k] + mul(Vs, Vs)[k] for k in range(N + 1)}
    iden = inv(den)
    f = mul(numR, iden); Om = mul(numI, iden)
    # omega from the twist potential:  omega_y = (x^2-1) Om_x / f^2 ,  sigma = 1
    f2 = mul(f, f); if2 = inv(f2)
    Dx = E.Dx
    Omx = {k: Dx(v) for k, v in Om.items()}
    wy = mul({k: (x**2 - 1) * Omx[k] for k in range(N + 1)}, if2)
    yg = F.ring.gens[1]
    w = {}
    for k, v in wy.items():
        if not v: w[k] = F.zero; continue
        num, dn = v.numer, v.denom
        assert dn.degree(yg) == 0, "omega_y not polynomial in y"
        res = F.ring.zero
        for mon, c in num.terms():
            e = list(mon); e[1] += 1
            res += F.ring({tuple(e): c / e[1]})
        res = res - res.subs(yg, 1)
        w[k] = F(res) / F(dn)
    # consistency check with omega_x = -(1-y^2) Om_y / f^2
    wx = mul({k: -(1 - y**2) * Om[k].diff(y) for k in range(N + 1)}, if2)
    for k in range(N + 1):
        assert Dx(w[k]) - wx[k] == 0, f"twist integrability fails at order {k}"
    out = ({k: v.as_expr() for k, v in f.items()}, {k: v.as_expr() for k, v in w.items()}, E.modes, {k: v.as_expr() for k, v in U.items()}, {k: v.as_expr() for k, v in V.items()})
    pickle.dump(out, open(cache, "wb"))
    return out

def asymptotic_conditions(Uexpr, Vexpr, N):
    """M = 1 (no 1/x term in u_n, n>=2) and J = a (no y/x^2 term in v_n, n>=3)."""
    z = sp.Symbol('z'); xs, ys, Qs = sp.symbols('x y Q')
    Qser = sum(z**(2 * k + 1) / (2 * k + 1) for k in range(16))
    conds = []
    for n in range(2, N + 1, 2):
        e = sp.expand(Uexpr[n].subs(Qs, Qser).subs(xs, 1 / z))
        conds.append(sp.expand(e.coeff(z, 1)))
    for n in range(3, N + 1, 2):
        e = sp.expand(Vexpr[n].subs(Qs, Qser).subs(xs, 1 / z))
        conds.append(sp.expand(e.coeff(z, 2).coeff(ys, 1)))
    return [c for c in conds if c != 0]

USE_ASYM = False
def run(N, interior="ads", sK_value=10**6):
    T0 = time.time()
    fexpr, wexpr, modes, Uexpr, Vexpr = exterior_fw(N)
    print(f"exterior built ({time.time()-T0:.0f}s); modes: {modes}")
    B.GEN["extra"] = list(modes)
    bs = BlackShell(N, interior=interior, sK_value=sK_value, verbose=False)
    F, y = bs.F, bs.y
    Nm = N + 4
    a = TS.var_a(F, Nm); eps = TS.var_eps(F, Nm)
    x = eps + Qr(5, 4)
    Qts = ((eps * Qr(4, 9) + 1).log() - (eps * 4 + 1).log()) * Qr(1, 2) + TS.const(F, Nm, bs.ln3)
    env = {sp.Symbol('x'): x, sp.Symbol('Q'): Qts, sp.Symbol('y'): TS.const(F, Nm, y)}
    env.update({sp.Symbol(mname): TS.const(F, Nm, bs.P[mname]) for mname in modes})
    def tots(d):
        out = TS(F, Nm)
        for n, e in d.items():
            if e == 0: continue
            out = out + eval_series(sp.expand(e), env, F, Nm) * TS(F, Nm, {(n, 0): F.one})
        return out
    f = tots(fexpr); w = tots(wexpr)
    print(f"f, omega as series ({time.time()-T0:.0f}s)")
    # gamma via the existing machinery (sigma = 1)
    bs.Nm = N + 2
    gy = bs._gamma_y_formula()
    sig = TS.const(F, Nm, 1)
    env2 = {sp.Symbol(k): v for k, v in dict(f=f, fx=f.d_eps(), fy=f.d_y(), w=w, wx=w.d_eps(), wy=w.d_y(), x=x, Y=y, sg=sig).items()}
    gamma_y = eval_series(gy, env2, F, Nm).truncate(bs.Nm)
    Nm2 = bs.Nm
    x = x.truncate(Nm2); f = f.truncate(Nm2); w = w.truncate(Nm2)
    Ppoly = gamma_y - TS.const(F, Nm2, y) * (x * x - y * y).inv()
    Gam = Ppoly.integrate_y_from(1)
    G = (x * x - 1) * (Gam * 2).exp()
    bs.f, bs.w, bs.G, bs.x, bs.sig, bs.a = f, w, G, x, sig.truncate(Nm2), TS.var_a(F, Nm2)
    print(f"gamma built ({time.time()-T0:.0f}s)")
    bs.build_shell(); bs.build_junction()
    print(f"junction built ({time.time()-T0:.0f}s)")
    # asymptotic normalisation conditions
    asym = asymptotic_conditions(Uexpr, Vexpr, N)
    # stage-wise solve
    sol = {}
    M = N // 2
    for m in range(0, M + 1):
        names = [n for n in stage_unknowns(m) if n in bs.pnames and ("_" not in n or not n.startswith("Om"))]
        names += [mn for mn in modes if (mn.startswith("mq") and int(mn[2:].split("_")[0]) == 2 * m) or (mn.startswith("jc") and int(mn[2:].split("_")[0]) == 2 * m + 1)]
        unk = [sp.Symbol(n) for n in names]
        E_ = []
        for name, s_ in bs.eqs.items():
            for order in (2 * m, 2 * m + 1):
                if order > N: continue
                for e in bs._coeff_equations(s_, order):
                    e = sp.expand(e.subs(sol))
                    if e != 0: E_.append(e)
        for c in (asym if USE_ASYM else []):
            c2 = sp.expand(c.subs(sol))
            if c2 != 0 and c2.free_symbols & set(unk): E_.append(c2)
        A, b = sp.linear_eq_to_matrix(E_, unk)
        res = sp.linsolve((A, b), unk)
        print(f"stage {m}: {len(E_)} eqs, {len(unk)} unknowns, rank {A.rank()} ->", "INCONSISTENT" if res == sp.EmptySet else "ok", f"({time.time()-T0:.0f}s)")
        if res == sp.EmptySet: return sol
        vals = list(res)[0]; free = set()
        for u, v in zip(unk, vals):
            v = sp.simplify(v); free |= v.free_symbols & set(unk); sol[u] = v
        if free: print("   free:", sorted(map(str, free)))
        sol = {k: sp.simplify(v.subs(sol)) for k, v in sol.items()}
    num = {sp.Symbol('ln3'): sp.log(3), sp.Symbol('ln2'): sp.log(2)}
    for k, v in sol.items():
        if str(k).startswith(('x', 'mq', 'jc')): print(f"  {str(k):7s} = {sp.N(v.subs(num), 8)}")
    return sol

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    interior = sys.argv[2] if len(sys.argv) > 2 else "ads"
    if len(sys.argv) > 3: USE_ASYM = sys.argv[3] == "1"
    run(N, interior)
