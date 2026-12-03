"""Nonlinear AdS bubble: a regular stationary, axisymmetric, equatorially symmetric Einstein-Lambda (Lambda = -3) metric
filling global AdS4 with a prescribed conformal boundary
    -e^{2T(theta)} dt^2 + dtheta^2 + sin^2 theta (dphi + W(theta) dt)^2 ,
by the Einstein-DeTurck method (Headrick, Kitchen & Wiseman 2010; review Dias, Santos & Way 2016).

Coordinates (t, rho, theta, phi), rho in [0, pi/2) (rho = pi/2 is the conformal boundary), s = sin rho, c = cos rho.
Ansatz (circular; q = 0 is the reference metric):
    g = c^-2 [ -Ab (1 + q1) dt^2 + (1 + q2) drho^2 + 2 s q3 drho dtheta + s^2 (1 + q4) dtheta^2
               + s^2 sin^2 theta (1 + q4 + sin^2 theta q5) (dphi + (Wb + q6) dt)^2 ],
    Ab = exp(2 Tb),  Tb = sum_k cT_k s^{2k} P_2k(cos theta),  Wb = sum_k cW_k s^{2k} P_2k(cos theta)
(each s^{2k} P_2k is a harmonic polynomial r^{2k} P_2k times a smooth function of r^2, so Tb and Wb are smooth at the centre,
and equal to T, W on the boundary). The reference gbar (q = 0) has the same conformal boundary as the solution.
Regularity by construction: the axis condition g_phiphi / (sin^2 theta g_thth) -> 1 is built in (q5 multiplies sin^2 theta);
fields are cosine series cos(2 n theta) in theta (q3: sine series sin(2 n theta)), on Gauss nodes that exclude the axis and
the equator; in rho they are EVEN Chebyshev series on [-pi/2, pi/2] (no node at the centre), which is the smoothness
condition at the origin combined with equatorial symmetry. Boundary rho = pi/2: Dirichlet q = 0.
Equations: E_ab = c^2 [R_ab + 3 g_ab - nabla_(a xi_b)] = 0, xi^a = g^bc (Gamma^a_bc - Gammabar^a_bc), components
tt, tphi/(s^2 sin^2), phiphi/(s^2 sin^2), rhorho, rhotheta/s, thth/s^2 at every interior node. Derivatives of g are exact
(jvp of the pointwise metric with the spectral derivatives of q); Newton with a dense jacfwd Jacobian.
"""
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

NF = 6                                   # q1 tt, q2 rr, q3 r-theta, q4 thth, q5 phiphi (axis-regular), q6 rotation
SIN_TYPE = (False, False, True, False, False, False)


def cheb(N):
    j = np.arange(N + 1); t = np.cos(np.pi * j / N)
    c = np.ones(N + 1); c[0] = c[-1] = 2; c *= (-1) ** j
    T = np.tile(t, (N + 1, 1)).T; D = np.outer(c, 1 / c) / (T - T.T + np.eye(N + 1)); D -= np.diag(D.sum(1))
    return t, D


def even_cheb(Nr):
    """Nr nodes u_j = cos(pi j/(2Nr - 1)) in (0, 1] (u_0 = 1) and first/second derivative matrices for functions EVEN in u."""
    t, D = cheb(2 * Nr - 1); D2 = D @ D; n = 2 * Nr
    I, J = np.arange(Nr), n - 1 - np.arange(Nr)
    return t[:Nr], D[np.ix_(I, I)] + D[np.ix_(I, J)], D2[np.ix_(I, I)] + D2[np.ix_(I, J)]


def fourier_theta(Nt):
    """Gauss nodes theta_j = pi (2j + 1)/(4 Nt) in (0, pi/2); derivative matrices for cos(2n theta), n = 0..Nt-1 series and
    sin(2n theta), n = 1..Nt series."""
    th = np.pi * (2 * np.arange(Nt) + 1) / (4 * Nt)
    n = np.arange(Nt); m = n + 1
    C = np.cos(2 * np.outer(th, n)); Ci = np.linalg.inv(C)
    S = np.sin(2 * np.outer(th, m)); Si = np.linalg.inv(S)
    Dc = (-2 * n * np.sin(2 * np.outer(th, n))) @ Ci; Dcc = (-4 * n**2 * C) @ Ci
    Ds = (2 * m * np.cos(2 * np.outer(th, m))) @ Si; Dss = (-4 * m**2 * S) @ Si
    return th, (Dc, Dcc), (Ds, Dss), Ci, Si


def legendre_even(x, cs):
    """sum_k cs[k] P_2k(x); cs may already carry radial weights (any broadcastable shape)."""
    K = len(cs) - 1; Pm, P0 = jnp.ones_like(x), x; out = cs[0] * Pm
    for n in range(1, 2 * K):
        Pn = ((2 * n + 1) * x * P0 - n * Pm) / (n + 1); Pm, P0 = P0, Pn
        if (n + 1) % 2 == 0: out = out + cs[(n + 1) // 2] * Pn
    return out


# --------------------------------------------------------------------------- pointwise geometry
def christoffel(g, dg):
    """Gamma^a_bc from g_ab and dg[e, a, b] = d_e g_ab."""
    gi = jnp.linalg.inv(g)
    Gl = 0.5 * (jnp.transpose(dg, (1, 0, 2)) + jnp.transpose(dg, (1, 2, 0)) - dg)     # Gl[d, b, c]
    return jnp.einsum('ad,dbc->abc', gi, Gl)


def dchristoffel(g, dg, ddg):
    """dG[e, a, b, c] = d_e Gamma^a_bc (ddg[e, f, a, b] = d_e d_f g_ab)."""
    return jnp.stack([jax.jvp(christoffel, (g, dg), (dg[e], ddg[e]))[1] for e in range(4)])


def riemann(g, dg, ddg):
    """R^a_bcd = d_c G^a_db - d_d G^a_cb + G^a_ce G^e_db - G^a_de G^e_cb."""
    G = christoffel(g, dg); dG = dchristoffel(g, dg, ddg)
    return (jnp.einsum('cadb->abcd', dG) - jnp.einsum('dacb->abcd', dG)
            + jnp.einsum('ace,edb->abcd', G, G) - jnp.einsum('ade,ecb->abcd', G, G))


def ricci(g, dg, ddg):
    G = christoffel(g, dg); dG = dchristoffel(g, dg, ddg)
    return (jnp.einsum('aabd->bd', dG) - jnp.einsum('daba->bd', dG)
            + jnp.einsum('aae,ebd->bd', G, G) - jnp.einsum('ade,eba->bd', G, G))


def xi_lower(g, dg, gb, dgb):
    gi = jnp.linalg.inv(g)
    xi = jnp.einsum('bc,abc->a', gi, christoffel(g, dg) - christoffel(gb, dgb))
    return g @ xi


def weyl_sq(g, dg, ddg):
    """C_abcd C^abcd."""
    Rm = riemann(g, dg, ddg); gi = jnp.linalg.inv(g)
    Rl = jnp.einsum('ae,ebcd->abcd', g, Rm)                      # R_abcd
    Ric = jnp.einsum('abad->bd', Rm); Rs = jnp.einsum('bd,bd->', gi, Ric)
    gR = (jnp.einsum('ac,bd->abcd', g, Ric) - jnp.einsum('ad,bc->abcd', g, Ric)
          - jnp.einsum('bc,ad->abcd', g, Ric) + jnp.einsum('bd,ac->abcd', g, Ric))
    gg = jnp.einsum('ac,bd->abcd', g, g) - jnp.einsum('ad,bc->abcd', g, g)
    C = Rl - gR / 2 + Rs / 6 * gg
    Cu = jnp.einsum('ae,bf,cg,dh,efgh->abcd', gi, gi, gi, gi, C)
    return jnp.einsum('abcd,abcd->', C, Cu)


def jets(metric, X, q, qr, qt, qrr, qrt, qtt):
    """g, dg[e], ddg[e, f] at one point for g = metric(X, q) with X = (rho, theta) and field derivatives along rho, theta."""
    z = jnp.zeros_like(q); er, et = jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0])
    g = metric(X, q)
    fr = lambda X, q, qr: jax.jvp(metric, (X, q), (er, qr))[1]
    ft = lambda X, q, qt: jax.jvp(metric, (X, q), (et, qt))[1]
    gr, gt = fr(X, q, qr), ft(X, q, qt)
    grr = jax.jvp(fr, (X, q, qr), (er, qr, qrr))[1]
    grt = jax.jvp(fr, (X, q, qr), (et, qt, qrt))[1]
    gtt = jax.jvp(ft, (X, q, qt), (et, qt, qtt))[1]
    Z = jnp.zeros_like(g)
    dg = jnp.stack([Z, gr, gt, Z])
    ddg = jnp.stack([jnp.stack([Z, Z, Z, Z]), jnp.stack([Z, grr, grt, Z]), jnp.stack([Z, grt, gtt, Z]), jnp.stack([Z, Z, Z, Z])])
    return g, dg, ddg


class Bubble:
    def __init__(self, Nr=16, Nt=8, cT=(0.0,), cW=(0.0,)):
        self.Nr, self.Nt = Nr, Nt
        u, Du, Duu = even_cheb(Nr)
        self.u = u; self.rho = np.pi / 2 * u
        self.Dr = jnp.array(Du * 2 / np.pi); self.Drr = jnp.array(Duu * 4 / np.pi**2)
        self.th, (Dc, Dcc), (Ds, Dss), self.Ci, self.Si = fourier_theta(Nt)
        self.Dc, self.Dcc, self.Ds, self.Dss = map(jnp.array, (Dc, Dcc, Ds, Dss))
        R, Th = np.meshgrid(self.rho[1:], self.th, indexing='ij')          # interior nodes (rho < pi/2)
        self.X = jnp.array(np.stack([R.ravel(), Th.ravel()], 1))
        self.n = NF * (Nr - 1) * Nt
        self.set_boundary(cT, cW)
        self._res = jax.jit(self.residual)
        self._cols = jax.jit(lambda U, cT, cW, E: jax.vmap(
            lambda v: jax.jvp(lambda V: self.residual(V, cT, cW), (U,), (v,))[1])(E))

    def _jac(self, U, cT, cW, chunk=192):
        """Dense Jacobian by batched jvps, `chunk` columns at a time (a single jacfwd needs O(n^2 x work) memory)."""
        n = self.n; J = np.empty((n, n)); I = np.eye(n)
        for i in range(0, n, chunk):
            E = I[i:i + chunk]
            if len(E) < chunk: E = np.concatenate([E, np.zeros((chunk - len(E), n))])
            C = np.array(self._cols(U, cT, cW, jnp.array(E)))
            m = min(chunk, n - i); J[:, i:i + m] = C[:m].T
        return J

    def set_boundary(self, cT, cW):
        self.cT = jnp.array(np.asarray(cT, float)); self.cW = jnp.array(np.asarray(cW, float))

    # ------------------------------------------------------------------ the ansatz
    def metric(self, X, q, cT, cW):
        rho, th = X[0], X[1]
        s, c = jnp.sin(rho), jnp.cos(rho); st2 = jnp.sin(th)**2; ct = jnp.cos(th)
        w = s**(2 * jnp.arange(len(cT)))
        Tb = legendre_even(ct, cT * w); Wb = legendre_even(ct, cW * w)
        A = jnp.exp(2 * Tb) * (1 + q[0]); B = 1 + q[1]; F = s * q[2]; Cth = s**2 * (1 + q[3])
        D = s**2 * st2 * (1 + q[3] + st2 * q[4]); Om = Wb + q[5]; z = 0 * s
        gh = jnp.array([[-A + D * Om**2, z, z, D * Om], [z, B, F, z], [z, F, Cth, z], [D * Om, z, z, D]])
        return gh / c**2

    # ------------------------------------------------------------------ fields
    def fields(self, U):
        """U -> q on the full (Nr, Nt) grid (boundary row zero) and its spectral derivatives, each (NF, Nr-1, Nt)."""
        q = jnp.concatenate([jnp.zeros((NF, 1, self.Nt)), U.reshape(NF, self.Nr - 1, self.Nt)], axis=1)
        qr = jnp.einsum('ij,fjk->fik', self.Dr, q); qrr = jnp.einsum('ij,fjk->fik', self.Drr, q)
        out = []
        for f in range(NF):
            D1, D2 = (self.Ds, self.Dss) if SIN_TYPE[f] else (self.Dc, self.Dcc)
            out.append((q[f], qr[f], qrr[f], q[f] @ D1.T, qr[f] @ D1.T, q[f] @ D2.T))
        cut = lambda a: jnp.stack(a)[:, 1:, :].reshape(NF, -1).T            # interior rows, (npts, NF)
        q_, qr_, qrr_, qt_, qrt_, qtt_ = (cut([o[i] for o in out]) for i in range(6))
        return q_, qr_, qt_, qrr_, qrt_, qtt_

    def point_eqs(self, X, q, qr, qt, qrr, qrt, qtt, cT, cW):
        met = lambda X, q: self.metric(X, q, cT, cW)
        g, dg, ddg = jets(met, X, q, qr, qt, qrr, qrt, qtt)
        z = jnp.zeros_like(q)
        gb, dgb, ddgb = jets(met, X, z, z, z, z, z, z)
        Ric = ricci(g, dg, ddg)
        xi = xi_lower(g, dg, gb, dgb)
        dxi = jnp.stack([jax.jvp(xi_lower, (g, dg, gb, dgb), (dg[e], ddg[e], dgb[e], ddgb[e]))[1] for e in range(4)])
        Gam = christoffel(g, dg)
        nab = 0.5 * (dxi + dxi.T) - jnp.einsum('cab,c->ab', Gam, xi)
        E = jnp.cos(X[0])**2 * (Ric + 3 * g - nab)
        s = jnp.sin(X[0]); ss = s**2 * jnp.sin(X[1])**2
        return jnp.array([E[0, 0], E[0, 3] / ss, E[3, 3] / ss, E[1, 1], E[1, 2] / s, E[2, 2] / s**2])

    def residual(self, U, cT, cW):
        q, qr, qt, qrr, qrt, qtt = self.fields(U)
        E = jax.vmap(self.point_eqs, in_axes=(0, 0, 0, 0, 0, 0, 0, None, None))(self.X, q, qr, qt, qrr, qrt, qtt, cT, cW)
        return E.T.ravel()

    # ------------------------------------------------------------------ diagnostics
    def diagnostics(self, U, lam=1.0):
        q, qr, qt, qrr, qrt, qtt = self.fields(U)
        cT, cW = lam * self.cT, lam * self.cW
        met = lambda X, q: self.metric(X, q, cT, cW)
        def pt(X, q, qr, qt, qrr, qrt, qtt):
            g, dg, ddg = jets(met, X, q, qr, qt, qrr, qrt, qtt)
            z = jnp.zeros_like(q); gb, dgb, _ = jets(met, X, z, z, z, z, z, z)
            xi = xi_lower(g, dg, gb, dgb); xi2 = xi @ jnp.linalg.inv(g) @ xi
            c2 = jnp.cos(X[0])**2
            lapse2 = -(g[0, 0] - g[0, 3]**2 / g[3, 3]) * c2                 # N^2 of the conformally rescaled metric
            return jnp.array([xi2, weyl_sq(g, dg, ddg), lapse2, g[0, 0] * c2])
        D = jax.vmap(pt)(self.X, q, qr, qt, qrr, qrt, qtt)
        return dict(xi2=D[:, 0], C2=D[:, 1], lapse2=D[:, 2], gtt_hat=D[:, 3])

    def newton(self, U, lam=1.0, tol=1e-11, maxit=20, verbose=True):
        prev = np.inf
        for it in range(maxit):
            F = np.array(self._res(U, lam * self.cT, lam * self.cW)); nF = np.max(np.abs(F))
            if verbose: print(f'    newton {it}: |F| = {nF:.3e}', flush=True)
            if nF < tol: return U, nF, it
            # round-off floor (near-boundary cancellation grows with the grid): accept stagnation below 10 tol
            if nF < 10 * tol and nF > 0.5 * prev: return U, nF, it
            prev = nF
            J = np.array(self._jac(U, lam * self.cT, lam * self.cW))
            U = U - jnp.array(np.linalg.solve(J, F))
        F = np.array(self._res(U, lam * self.cT, lam * self.cW)); return U, np.max(np.abs(F)), maxit

    def spectrum(self, U):
        """|coefficients| of each field: Chebyshev (even, in u) x cos/sin(2 n theta) -> max over the other index."""
        q = np.concatenate([np.zeros((NF, 1, self.Nt)), np.array(U).reshape(NF, self.Nr - 1, self.Nt)], axis=1)
        out = []
        t = np.arccos(self.u)
        Tm = np.cos(np.outer(t, 2 * np.arange(self.Nr)))             # T_2j(u) on the nodes
        Ti = np.linalg.inv(Tm)
        for f in range(NF):
            a = Ti @ q[f] @ (self.Si if SIN_TYPE[f] else self.Ci).T
            out.append((np.max(np.abs(a), 1), np.max(np.abs(a), 0)))
        return out
