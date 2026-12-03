"""
Series junction with a TIDAL AdS bubble, fixed by thermal equilibrium of the matter (branch tidal-ads).

Production solver: ../perturbative/num_mp.py (SystemMP), untouched. This file subclasses it and changes two things.

1. The bubble. At k -> oo the AdS side enters only through the conformal class of the induced metric. Pure AdS:
       h = R^2 [ -At^2 dt^2 + dTheta^2 + sin^2 Theta (dphi + Om dt)^2 ]                       (round R x S^2)
   Tidal AdS (the most general stationary, axi- and reflection-symmetric conformal class):
       h = R^2 [ -e^{2T} At^2 dt^2 + dTheta^2 + sin^2 Theta (dphi + (Om + W) dt)^2 ]
   T (mass-type tide): even orders a^{2m}, polynomial sum_{n=1..m} tT{2m}_n y^{2n} (no constant: absorbed in At).
   W (current-type tide, differential rotation): odd orders a^{2m+1}, sum_{n=1..m+1} tW{2m+1}_n y^{2n} (constant in Om).
   T = W = 0 is the production model (mode "pure", for regression).

2. The selection rule (mode "thermal"): the traceless matter, S^a_b = -(1/8pi)[(K_out - K_ref)^a_b - delta tr], is in
   thermal equilibrium:
     Tolman:  eps^{1/3} |xi_L| = C      (2D radiation, T ~ eps^{1/3}; C = sum_m CT{2m} a^{2m}, unknown constants)
     rigid:   Omega_L = OL              (OL = sum_m OL{2m+1} a^{2m+1}, unknown constants)
   eps and Omega_L are the timelike eigenvalue and eigenvector of the (t, phi) block of the stress (S^t_y = S^phi_y = 0),
   |xi_L|^2 = -(h_tt + 2 Omega_L h_tphi + Omega_L^2 h_phiphi). Two new functions (T, W), two new conditions.
   The rest-frame pressure anisotropy is NOT imposed; it is reported as a diagnostic.

Mode "tolman": T and the Tolman condition only (W = 0, matter rotation left free) -- the variant a static-reference
nonperturbative solver can do; compared with "thermal" to measure what the current tide W contributes.

Usage (run inside a data folder holding ernst_N{N}.pkl):  python3 ../num_mp_thermal.py N [D] [dps] [pure|thermal|tolman]
Writes nummp_N{N}_{mode}.pkl (all unknowns) and prints M, J, M2 series and the diagnostics.
"""
import sys, os, time, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "perturbative"))
import numpy as np, mpmath
import num_mp as P
from num_mp import TSmp, LFmp, MPF, mp
import num_junction as NJ


class ThermalSystem(P.SystemMP):
    def __init__(self, N, D=24, dps=30, mode="thermal", fixed=None):
        """mode 'fixed': tide coefficients (tT.., tW..) prescribed in `fixed` (dict name -> value), no equilibrium equations"""
        super().__init__(N, D=D, dps=dps)
        self.mode = mode
        self.diag = {}
        if fixed: self.values.update({k: MPF(v) for k, v in fixed.items()})

    # ---------------------------------------------------------------- helpers
    def _poly(self, prefix, order, nmin, nmax):
        """LF polynomial sum_{n=nmin..nmax} u_n y^{2n} with unknowns prefix{order}_n, known values substituted"""
        G = self.G; lin = {}
        for n in range(nmin, nmax + 1):
            lin[f"{prefix}{order}_{n}"] = np.array([yy**(2 * n) for yy in G.y], dtype=object)
        return LFmp(G, 0, lin).subs(self.values)

    def _const(self, name):
        ones = np.array([MPF(1)] * self.G.D, dtype=object)
        return LFmp(self.G, 0, {name: ones}).subs(self.values)

    def tides(self, m, Nser):
        G = self.G
        T = TSmp(G, Nser); W = TSmp(G, Nser)
        if self.mode == "pure": return T, W
        for mm in range(1, m + 1):
            T = T + TSmp(G, Nser, {(2 * mm, 0): self._poly("tT", 2 * mm, 1, mm)})
        if self.mode == "tolman": return T, W          # mass-type tide only, bubble rigid (W = 0)
        for mm in range(0, m + 1):
            W = W + TSmp(G, Nser, {(2 * mm + 1, 0): self._poly("tW", 2 * mm + 1, 1, mm + 1)})
        return T, W

    @staticmethod
    def matter(hout, Kout, Ktid):
        """mixed tensor M^a_b = h^{ac}(Kout - Ktid)_{cb} - delta^a_b tr  (S = -M/8pi); returns M (3x3 of TS), tr"""
        h = hout; det = h[0][0] * h[2][2] - h[0][2] * h[0][2]; idet = det.inv()
        hinv = {(0, 0): h[2][2] * idet, (2, 2): h[0][0] * idet, (0, 2): -(h[0][2] * idet), (1, 1): h[1][1].inv()}
        hinv[(2, 0)] = hinv[(0, 2)]
        dK = [[Kout[i][j] - Ktid[i][j] for j in range(3)] for i in range(3)]
        Mx = [[None] * 3 for _ in range(3)]
        for a in range(3):
            for b in range(3):
                acc = None
                for c in range(3):
                    if (a, c) in hinv:
                        t = hinv[(a, c)] * dK[c][b]; acc = t if acc is None else acc + t
                Mx[a][b] = acc
        tr = Mx[0][0] + Mx[1][1] + Mx[2][2]
        for a in range(3): Mx[a][a] = Mx[a][a] - tr
        return Mx, tr

    @staticmethod
    def rest_frame(Mx, hout):
        """timelike eigenvalue lam (= 8pi eps), spacelike one lam_s, Omega_L, |xi_L|^2 of the (t, phi) block"""
        a, b, c, d = Mx[0][0], Mx[0][2], Mx[2][0], Mx[2][2]       # M^t_t, M^t_phi, M^phi_t, M^phi_phi
        tr2 = a + d; disc = (a - d) * (a - d) + b * c * 4
        sq = disc.sqrt()
        lam = (tr2 + sq) * MPF(0.5); lam_s = (tr2 - sq) * MPF(0.5)
        OmL = c * (lam - d).inv()
        xi2 = -(hout[0][0] + OmL * hout[0][2] * 2 + OmL * OmL * hout[2][2])
        return lam, lam_s, OmL, xi2

    # ---------------------------------------------------------------- the stage system (copy of SystemMP.system + changes)
    def system(self, m):
        G, N = self.G, self.N
        Nst = min(2 * m + 1, N); Nser = Nst
        self.extS.substitute(self.values)
        f, w, Gxy, x = self.build_exterior(Nst)
        f = f.subs(self.values); w = w.subs(self.values); Gxy = Gxy.subs(self.values)
        X = TSmp(G, Nser)
        for mm in range(1, m + 1): X = X + TSmp(G, Nser, {(2 * mm, 0): self.unknown_poly("xs", mm, mm + 1).subs(self.values)})
        yts = TSmp.const(G, Nser, LFmp(G, G.y)); Xm = X.truncate(N + 2)
        on = lambda s: s.subs_eps(Xm).truncate(Nser)
        args = (on(f), on(f.d_eps()), on(f.d_y()), on(w), on(w.d_eps()), on(w.d_y()), on(Gxy), on(Gxy.d_eps()), on(Gxy.d_y()), on(x), yts, TSmp.const(G, Nser, 1), X.d_y(), X.d_y().d_y())
        Kout = [[self.KoutF[i][j](*args) for j in range(3)] for i in range(3)]
        hout = [[self.houtF[i][j](*args) for j in range(3)] for i in range(3)]

        def embedding(pr, pd, pA, pO, A0):
            Rs = TSmp.const(G, Nser, MPF(9) / 4); Ys = yts; As = TSmp.const(G, Nser, A0); Om = TSmp(G, Nser)
            ones = np.array([MPF(1)] * G.D, dtype=object)
            for mm in range(1, m + 1):
                Rs = Rs + TSmp(G, Nser, {(2 * mm, 0): self.unknown_poly(pr, mm, mm + 1).subs(self.values)})
                Ys = Ys + TSmp(G, Nser, {(2 * mm, 0): self.unknown_poly(pd, mm, mm, factor=G.y * (1 - G.y**2)).subs(self.values)})
                As = As + TSmp(G, Nser, {(2 * mm, 0): LFmp(G, 0, {f"{pA}{mm}": ones}).subs(self.values)})
            for mm in range(0, m + 1): Om = Om + TSmp(G, Nser, {(2 * mm + 1, 0): LFmp(G, 0, {f"{pO}{2*mm+1}": ones}).subs(self.values)})
            return Rs, Ys, As, Om

        # ---- AdS side, now with the tides T (mass type) and W (current type)
        Rs, Ys, As, Om = embedding("rA", "dA", "AA", "OmA", MPF(4) / 27)
        T, W = self.tides(m, Nser)
        R2 = Rs * Rs; s2 = 1 - Ys * Ys; Yp = Ys.d_y(); OmW = Om + W
        e2T = (T * 2).exp() if T.t else TSmp.const(G, Nser, 1)
        hads = [[None] * 3 for _ in range(3)]
        hads[0][0] = -(As * As) * R2 * e2T + OmW * OmW * R2 * s2; hads[0][2] = hads[2][0] = OmW * R2 * s2
        hads[2][2] = R2 * s2; hads[1][1] = R2 * Yp * Yp * s2.inv()

        # ---- reference (unchanged)
        self.tid.run(Nst, values=self.values)
        Rs2, Ys2, As2, Om2 = embedding("rF", "dF", "AF", "OmF", MPF(1) / 3)
        gam = self.tid.gamma(Nst)
        def pev(layered, r, yt, order):
            Rts = r * r * (1 - yt * yt); zts = r * yt
            out = TSmp(G, Nser); Rp = {0: TSmp.const(G, Nser, 1)}; zp = {0: TSmp.const(G, Nser, 1)}
            ones = np.array([MPF(1)] * G.D, dtype=object)
            for nm, Pl in layered.items():
                for (i, j), v in Pl.items():
                    for q in range(1, i + 1):
                        if q not in Rp: Rp[q] = Rp[q - 1] * Rts
                    for q in range(1, j + 1):
                        if q not in zp: zp[q] = zp[q - 1] * zts
                    coef = LFmp(G, MPF(v)) if nm == "" else LFmp(G, 0, {nm: MPF(v) * ones})
                    out = out + Rp[i] * zp[j] * TSmp.const(G, Nser, coef) * TSmp(G, Nser, {(order, 0): LFmp(G, 1)})
            return out
        fi = TSmp(G, Nser); wi = TSmp(G, Nser); gi = TSmp(G, Nser)
        for n in range(0, Nst + 1):
            if n in self.tid.f: fi = fi + pev(self.tid.f[n], Rs2, Ys2, n)
            if n in self.tid.w: wi = wi + pev({nm: self.tid.pmul({(1, 0): 1.0}, Pl) for nm, Pl in self.tid.w[n].items()}, Rs2, Ys2, n)
            if n in gam: gi = gi + pev(gam[n], Rs2, Ys2, n)
        def dpoly(L, which): return {nm: (self.tid.dR(Pl) if which == "R" else self.tid.dz(Pl)) for nm, Pl in L.items()}
        def eval_derivs(polys, factorR=False):
            fr_ = TSmp(G, Nser); fy_ = TSmp(G, Nser)
            for n, L in polys.items():
                if factorR: L = {nm: self.tid.pmul({(1, 0): 1.0}, Pl) for nm, Pl in L.items()}
                tR = pev(dpoly(L, "R"), Rs2, Ys2, n); tz = pev(dpoly(L, "z"), Rs2, Ys2, n)
                fr_ = fr_ + tR * (Rs2 * (1 - Ys2 * Ys2) * 2) + tz * Ys2
                fy_ = fy_ + tR * (Rs2 * Rs2 * Ys2 * (-2)) + tz * Rs2
            return fr_, fy_
        fir, fiy = eval_derivs({n: self.tid.f[n] for n in self.tid.f if n <= Nst})
        wir, wiy = eval_derivs({n: self.tid.w[n] for n in self.tid.w if n <= Nst}, factorR=True)
        gir, giy = eval_derivs({n: gam[n] for n in gam})
        Gi = (gi * 2).exp(); Gir = Gi * gir * 2; Giy = Gi * giy * 2
        argsT = (fi, fir, fiy, wi, wir, wiy, Gi, Gir, Giy, Rs2, Ys2, As2, Om2, Rs2.d_y(), Rs2.d_y().d_y(), Ys2.d_y(), Ys2.d_y().d_y())
        Ktid = [[self.KtidF[i][j](*argsT) for j in range(3)] for i in range(3)]
        htid = [[self.htidF[i][j](*argsT) for j in range(3)] for i in range(3)]

        # ---- matter
        Mx, trd = self.matter(hout, Kout, Ktid)
        eqs = []
        for (i, j) in ((0, 0), (0, 2), (2, 2), (1, 1)):
            eqs.append((f"ads_h{i}{j}", hout[i][j] - hads[i][j])); eqs.append((f"tid_h{i}{j}", hout[i][j] - htid[i][j]))
        eqs.append(("trK", trd))
        if self.mode in ("thermal", "tolman"):
            lam, lam_s, OmL, xi2 = self.rest_frame(Mx, hout)
            Cser = TSmp(G, Nser); OLser = TSmp(G, Nser)
            for mm in range(0, m + 1):
                Cser = Cser + TSmp(G, Nser, {(2 * mm, 0): self._const(f"CT{2*mm}")})
                OLser = OLser + TSmp(G, Nser, {(2 * mm + 1, 0): self._const(f"OL{2*mm+1}")})
            eqs.append(("tolman", lam.powr(MPF(1) / 3) * xi2.sqrt() - Cser))
            if self.mode == "thermal": eqs.append(("rigid", OmL - OLser))

        rows = []; names = set(); self._rows = []
        for lab, e in eqs:
            for order in (2 * m, 2 * m + 1):
                if order > N: continue
                lf = e.coeff(order, 0)
                if lf.is_zero(): continue
                rows.append(lf); names |= set(lf.lin); self._rows.append((lab, order, lf))
        names = sorted(names)
        sel = [i for i in range(G.D) if abs(G.y[i]) <= NJ.YMAX_EQ]
        A = []; b = []
        for lf in rows:
            scale = max([abs(lf.c[i]) for i in sel] + [abs(v[i]) for v in lf.lin.values() for i in sel])
            if scale < MPF(10)**(-mp.dps + 8): continue
            for i in sel:
                A.append([lf.lin[nm][i] / scale if nm in lf.lin else MPF(0) for nm in names]); b.append(-lf.c[i] / scale)
        conv = f"jc{2*m+1}_1"
        if conv in names:
            A.append([MPF(1) if nm == conv else MPF(0) for nm in names]); b.append(MPF(0))
        Am = mpmath.matrix(A); bm = mpmath.matrix(b)
        cs = [max(abs(Am[i, j]) for i in range(Am.rows)) or MPF(1) for j in range(Am.cols)]
        for j in range(Am.cols):
            for i in range(Am.rows): Am[i, j] /= cs[j]
        # keep what the diagnostics need (evaluated after the solve, with this stage's values substituted)
        self._last = dict(Mx=Mx, hout=hout, m=m)
        return Am, bm, names, cs

    def stage(self, m):
        resn = super().stage(m)
        # diagnostics at the orders of this stage: rest-frame anisotropy, Tolman combination, Omega_L
        sb = lambda v: v.subs(self.values) if hasattr(v, "subs") else v
        Mx = [[sb(v) for v in row] for row in self._last["Mx"]]
        hout = [[sb(v) for v in row] for row in self._last["hout"]]
        lam, lam_s, OmL, xi2 = self.rest_frame(Mx, hout)
        if m == self.N // 2: self._final = dict(Mx=Mx, hout=hout, lam=lam, xi2=xi2)   # full series, all values substituted
        aniso = (Mx[1][1] - lam_s) * lam.inv()          # (p_phi - p_y)_rest / eps   (S = -M/8pi)
        tol = lam.powr(MPF(1) / 3) * xi2.sqrt()
        for nm, ser in (("aniso", aniso), ("tolman", tol), ("OmL", OmL)):
            for order in (2 * m, 2 * m + 1):
                if order <= self.N:
                    lf = ser.coeff(order, 0)
                    self.diag[(nm, order)] = [lf.c[i] for i in range(self.G.D)]
        return resn


def gauss_weights(G):
    """Gauss-Legendre weights at the grid's nodes (mp precision): w = 2 / ((1 - y^2) P_D'(y)^2)"""
    D = G.D; w = []
    for y in G.y:
        p0, p1 = MPF(1), y
        for n in range(1, D): p0, p1 = p1, ((2 * n + 1) * y * p1 - n * p0) / (n + 1)
        dP = D * (y * p1 - p0) / (y * y - 1)
        w.append(2 / ((1 - y * y) * dP * dP))
    return w


def entropy_series(S):
    """coefficients X_n (a^n) of X = int eps^{2/3} |xi_L|^{-1} sqrt(-h) dy dphi on the shell (eps = lam / 8pi)"""
    F = S._final; h = F['hout']; G = S.G
    eps = F['lam'] * (MPF(1) / (8 * mpmath.pi))
    deth = -(h[1][1] * (h[0][0] * h[2][2] - h[0][2] * h[0][2]))
    f = eps.powr(MPF(2) / 3) * F['xi2'].powr(MPF(-1) / 2) * deth.sqrt()
    w = gauss_weights(G)
    return [2 * mpmath.pi * sum(w[i] * f.coeff(n, 0).c[i] for i in range(G.D)) for n in range(S.N + 1)]


def summary(S, N, tag):
    v = S.values; vf = {k: float(x) for k, x in v.items()}
    M = [S.extS.asym(n, 1, "U", vf) for n in range(2, N + 1, 2)]
    J = [-S.extS.asym(n, 2, "V", vf) for n in range(1, N + 1, 2)]
    M2 = [S.extS.asym(n, 3, "U", vf) for n in range(2, N + 1, 2)]
    print("M  = 1 +", " + ".join(f"{mpmath.nstr(c,10)} a^{2*k+2}" for k, c in enumerate(M)))
    print("J  =", " + ".join(f"{mpmath.nstr(c,10)} a^{2*k+1}" for k, c in enumerate(J)))
    print("M2 =", " + ".join(f"{mpmath.nstr(c,10)} a^{2*k+2}" for k, c in enumerate(M2)))
    # physical series in chi = J/M^2 (as run_order.py): M2/M2Kerr = M2 / (-M^3 chi^2)
    import sympy as sp
    a, chi = sp.symbols('a chi')
    Ms = 1 + sum(sp.Float(str(c), 25) * a**(2 * k + 2) for k, c in enumerate(M))
    Js = sum(sp.Float(str(c), 25) * a**(2 * k + 1) for k, c in enumerate(J))
    M2s = sum(sp.Float(str(c), 25) * a**(2 * k + 2) for k, c in enumerate(M2))
    chiA = sp.series(Js / Ms**2, a, 0, N + 1).removeO(); ainv = chi
    for _ in range(6): ainv = sp.expand(sp.series(chi - (chiA.subs(a, ainv) - ainv), chi, 0, N + 1).removeO())
    inchi = lambda e, o: sp.expand(sp.series(sp.series(e, a, 0, o + 1).removeO().subs(a, ainv), chi, 0, o + 1).removeO())
    ratio = inchi(M2s / (-Ms**3 * (Js / Ms**2)**2), N - 2)
    rc = [float(ratio.coeff(chi, k)) for k in range(0, N - 1, 2)]
    print("M2/M2Kerr coefficients in chi^2:", [round(c, 10) for c in rc])
    for cv in (0.3, 0.5, 0.7):
        print(f"   M2/M2Kerr(chi={cv}) partial sums:", [round(sum(rc[i] * cv**(2 * i) for i in range(k + 1)), 5) for k in range(len(rc))])
    for k in sorted(v):
        if k.startswith(("tT", "tW", "CT", "OL")): print(f"  {k:10s} = {mpmath.nstr(v[k], 12)}")
    G = S.G; sel = [i for i in range(G.D) if abs(G.y[i]) <= NJ.YMAX_EQ]
    print("diagnostics (max |coefficient| over |y| <= YMAX_EQ, and value at the equator-most node):")
    ieq = min(range(G.D), key=lambda i: abs(G.y[i]))
    for (nm, order), vals in sorted(S.diag.items(), key=lambda t: (t[0][0], t[0][1])):
        mx = max(abs(vals[i]) for i in sel)
        spread = max(vals[i] for i in sel) - min(vals[i] for i in sel)
        print(f"  {nm:7s} a^{order:<2d}: max {mpmath.nstr(mx, 6):>12s}   spread over shell {mpmath.nstr(spread, 6):>12s}   at y~0 {mpmath.nstr(vals[ieq], 8)}")
    pickle.dump({k: str(x) for k, x in v.items()}, open(f"nummp_N{N}_{tag}.pkl", "wb"))
    pickle.dump({f"{k[0]}_{k[1]}": [str(x) for x in vals] for k, vals in S.diag.items()}, open(f"diag_N{N}_{tag}.pkl", "wb"))


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    D = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    dps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    mode = sys.argv[4] if len(sys.argv) > 4 else "thermal"
    t0 = time.time()
    S = ThermalSystem(N, D=D, dps=dps, mode=mode)
    S.run()
    summary(S, N, f"{mode}_D{D}_p{dps}")
    print(f"total {time.time()-t0:.0f} s")
