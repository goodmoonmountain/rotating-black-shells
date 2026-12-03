"""Non-perturbative black shell with a TIDAL AdS bubble and thermal matter (branch tidal-ads).

Production solver: ../../nonperturbative/system.py (BlackShell), untouched; this subclass changes three things.

1. Reference ("flat with tides") becomes STATIONARY: lapse/ZAMO form in flat Weyl coordinates (rho, z) = r(sqrt(1-Y^2), Y),
       ds^2 = -e^{2 nu} dt~^2 + rho^2 e^{-2 nu} (dphi~ - om dt~)^2 + e^{2(mut - nu)} (dr~^2 + r~^2 dY^2/(1-Y^2)),
   solved on an interior grid (u, y): r~ = u S(y), Y~ = Y(y) = y + y(1-y^2) DF(y), u in (0, 1] (Chebyshev, Nu odd, fields
   even in u and y: the center is not a node). Field equations (vacuum, A = e^{-4 nu}):
       Lap nu = (1/2) rho^2 A |grad om|^2,       div(rho^2 A grad om) = 0       (3D flat operators)
   mut = mu + nu by the line integral along the shell of the Weyl-coordinate gradient (as checks/derive_mu.py).
   Gauge: nu = 0 at the center (Weyl scaling); glued by t~ = B t, phi~ = phi + Om t (rigid part of the rotation).
   With om = 0 this is exactly the production static reference (U = nu, g = mut), on a grid instead of a harmonic basis.
2. AdS side (k -> oo) with the most general stationary conformal class:
       h = R^2 [ -e^{2T} At^2 dt^2 + dTheta^2 + sin^2 Theta (dphi + (Om + W) dt)^2 ]
   T (mass-type tide) and W (current-type tide) in the basis P_2k(y) - P_2k(0), k = 1..K (equator gauge; constants in At,
   Om). Nodal tides fail: grid-scale noise in the Tolman combination, to which high-l tides barely respond, drives them.
3. (mode 'thermal') the traceless matter S = -(K_out - K_ref)/8pi is in thermal equilibrium:
       Tolman  eps^{1/3} |xi_L| = C,     rigid  Omega_L = OL
   (timelike eigenvalue / eigenvector of the (t, phi) block of the mixed stress), from the full K_ab of both sides
   (autodiff Christoffels of local first-order models, exact at the node), at the interior y nodes, imposed as their
   even Legendre coefficients 0..2K (least squares).
Mode 'pure': T = W = 0, no equilibrium conditions (the production model with the grid reference: regression).
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'nonperturbative'))
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from spectral import cheb
from system import BlackShell
import exterior
from exterior import radial_map
from geometry import trK_int


def christoffel(metric, x):
    g = metric(x); gi = jnp.linalg.inv(g); dg = jax.jacfwd(metric)(x)
    Gl = 0.5 * (dg + jnp.transpose(dg, (0, 2, 1)) - jnp.transpose(dg, (2, 0, 1)))
    return jnp.einsum('ad,dbc->abc', gi, Gl)


def extrinsic(metric, x0, E, E2, dn):
    g = metric(x0); gi = jnp.linalg.inv(g); n = dn / jnp.sqrt(dn @ gi @ dn)
    G = christoffel(metric, x0)
    h = E @ g @ E.T
    K = -(jnp.einsum('m,abm->ab', n, E2) + jnp.einsum('m,mnr,an,br->ab', n, G, E, E))
    return h, K


def interp_weights(xn, x0):
    """Lagrange (barycentric) row: values at arbitrary nodes xn -> value at x0"""
    xn = np.asarray(xn, float); n = len(xn); w = np.ones(n)
    for j in range(n):
        for k in range(n):
            if k != j: w[j] /= (xn[j] - xn[k])
    c = w / (x0 - xn); return c / c.sum()


class ThermalShell(BlackShell):
    def __init__(self, Ns=56, Ny=28, mode='chi', beta=1.0, Nu=21, matter='thermal', K=None):
        assert Nu % 2 == 1 and matter in ('thermal', 'pure', 'fixed')   # 'fixed': tides prescribed via par[3:5], no equilibrium
        self.Nu, self.matter = Nu, matter
        self.K = K if K is not None else max(2, Ny // 4)          # number of tidal modes l = 2, 4, ..., 2K
        u, Du = cheb(Nu); self.nuh = (Nu + 1) // 2
        self.u = jnp.array(u); self.Du = jnp.array(Du); self.uh = jnp.array(u[:self.nuh])
        self._base_init(Ns, Ny, mode, beta)          # grids and our own unknowns (not BlackShell.__init__)
        self._res = jax.jit(self.residual); self._jac = jax.jit(jax.jacfwd(self.residual))

    def _base_init(self, Ns, Ny, mode, beta):
        from spectral import integ_from_first, clenshaw_curtis
        assert Ny % 2 == 0 and mode in ('chi', 'N')
        self.Ns, self.Ny, self.mode = Ns, Ny, mode
        y, Dy = cheb(Ny); self.y = jnp.array(y); self.Dy = jnp.array(Dy)
        self.Iy = jnp.array(integ_from_first(Dy)); self.wcc = jnp.array(clenshaw_curtis(y))
        self.nh = Ny // 2 + 1; self.jeq = Ny // 2
        t, Dt = cheb(Ns); self.q = (1 + t) / 2; self._q = jnp.array(self.q); self._Dt = jnp.array(Dt)
        self.set_beta(beta)
        nh, nuh = self.nh, self.nuh
        self.ls = []
        self.sizes = dict(nu=(Ns + 1, nh), om=(Ns + 1, nh), X=(nh,), R=(nh,), DA=(nh,), S=(nh,), DF=(nh,),
                          nuF=(nuh, nh), omF=(nuh, nh), c=(3,))
        if self.matter == 'thermal':
            self.sizes.update(tm=(self.K,), wm=(self.K,), cc=(2,))
        self.keys = list(self.sizes); self.n = sum(int(np.prod(v)) for v in self.sizes.values())
        # pole extrapolation from the interior y nodes (full grid, even functions)
        yy = np.array(y); inner = np.arange(1, Ny)
        self._pole_row = jnp.array(interp_weights(yy[inner], 1.0))
        # center value of a u-even field at the equator: interpolation of the full u column to u = 0
        self._center_row = jnp.array(interp_weights(np.array(self.u), 0.0))
        # tides in a Legendre basis P_2k(y) - P_2k(0), k = 1..K (equator gauge built in); the equilibrium conditions are
        # imposed as the Legendre coefficients 0..2K (even) of their residuals on the interior nodes (least squares):
        # a nodal representation lets grid-scale noise in the Tolman combination drive large high-l tides.
        from numpy.polynomial import legendre as NL
        P = lambda l, x: NL.legval(x, [0] * l + [1])
        self._tbasis = jnp.array(np.stack([P(2 * k, yy) - P(2 * k, 0.0) for k in range(1, self.K + 1)], 1))
        V = np.stack([P(2 * k, yy[inner]) for k in range(0, self.K + 1)], 1)
        self._proj = jnp.array(np.linalg.pinv(V))

    # ------------------------------------------------------------ packing (2D fields even in u and y)
    def unpack(self, U):
        out, i = {}, 0
        for k in self.keys:
            n = int(np.prod(self.sizes[k])); a = U[i:i + n].reshape(self.sizes[k]); i += n
            if k in ('c', 'cc', 'tm', 'wm'): out[k] = a; continue
            a = jnp.concatenate([a, a[..., -2::-1]], axis=-1)                    # y mirror
            if k in ('nuF', 'omF'): a = jnp.concatenate([a, a[::-1]], axis=0)    # u mirror (no node at u = 0)
            out[k] = a
        if 'tm' in out: out['T'] = self._tbasis @ out['tm']; out['W'] = self._tbasis @ out['wm']
        return out

    def pack(self, d):
        nh, nuh = self.nh, self.nuh; parts = []
        for k in self.keys:
            v = d[k]
            if k in ('c', 'cc', 'tm', 'wm'): parts.append(jnp.ravel(v)); continue
            if k in ('nuF', 'omF'): v = v[:nuh]
            parts.append(jnp.ravel(v[..., :nh]))
        return jnp.concatenate(parts)

    def static_guess(self):
        n1 = self.Ny + 1; sc = self.s[:, None] / 1.25; Nu1 = self.Nu + 1
        nu = 0.5 * jnp.log((1 - sc) / (1 + sc)) * jnp.ones((1, n1))
        d = dict(nu=nu, om=0 * nu, X=1.25 * jnp.ones(n1), R=2.25 * jnp.ones(n1), DA=jnp.zeros(n1),
                 S=2.25 * jnp.ones(n1), DF=jnp.zeros(n1), nuF=jnp.zeros((Nu1, n1)), omF=jnp.zeros((Nu1, n1)),
                 c=jnp.array([4 / 27, 0.0, 1 / 3]))
        if self.matter == 'thermal':
            d.update(tm=jnp.zeros(self.K), wm=jnp.zeros(self.K), cc=jnp.array([0.28, 0.0]))
        return self.pack(d)

    # tidal basis of the production code: not used (the reference is a grid now)
    def focal_pair(self, U): return jnp.array([1.0, 1.6])
    def refit(self, U, a_old, a_new): return U, 0.0

    # ------------------------------------------------------------ the stationary reference on its grid
    def reference(self, d, B, Om):
        y, Dy, Iy = self.y, self.Dy, self.Iy
        S, DF = d['S'], d['DF']; nuF, omF = d['nuF'], d['omF']
        Y = y + y * (1 - y**2) * DF; Y1 = 1 + (1 - 3 * y**2) * DF + y * (1 - y**2) * (Dy @ DF); S1 = Dy @ S
        u = self.u[:, None]; Sb = S[None, :]; S1b = S1[None, :]; Yb = Y[None, :]; Y1b = Y1[None, :]
        r = u * Sb
        Dr = lambda F: (self.Du @ F) / Sb
        Dt = lambda F: (F @ Dy.T - (u * S1b / Sb) * (self.Du @ F)) / Y1b
        w = 1 - Yb**2
        def lap(F, Fr, Ft): return Dr(r**2 * Fr) / r**2 + Dt(w * Ft) / r**2
        nr, nt = Dr(nuF), Dt(nuF); wr, wt = Dr(omF), Dt(omF)
        A = jnp.exp(-4 * nuF)
        res_nu = lap(nuF, nr, nt) - 0.5 * r**2 * w * A * (wr**2 + w * wt**2 / r**2)
        res_om = lap(omF, wr, wt) + (2 / r - 4 * nr) * wr - (2 * Yb / r**2) * wt - 4 * w * nt * wt / r**2
        res_nu = res_nu * r**2; res_om = res_om * r**2                           # row scaling (center)
        # shell values (row 0: u = 1) and the mut line integral (Weyl gradient, polynomial form)
        nv, ov = nuF[0], omF[0]; nr0, nt0, wr0, wt0 = nr[0], nt[0], wr[0], wt[0]
        Ash = jnp.exp(-4 * nv); W1 = 1 - Y**2
        a_n = nr0 - Y * nt0 / S; nz = Y * nr0 + W1 * nt0 / S
        a_w = wr0 - Y * wt0 / S; wz = Y * wr0 + W1 * wt0 / S
        Prho = W1 * a_n**2 - nz**2 - 0.25 * S**2 * W1 * Ash * (W1 * a_w**2 - wz**2)     # mut_rho / rho
        mz = 2 * S * W1 * a_n * nz - 0.5 * S**3 * W1**2 * Ash * a_w * wz                 # mut_z
        mr = S * W1 * Prho + Y * mz; mt = -S**2 * Y * Prho + S * mz                      # mut_r, mut_Y
        dmut = mr * S1 + mt * Y1; mut = Iy @ dmut
        f0 = jnp.exp(2 * nv); q = f0 * jnp.exp(-2 * mut)
        Sc1 = S1 / Y1; Sc2 = (Dy @ Sc1) / Y1
        KF = trK_int(S, Y, Sc1, Sc2, q, 2 * nr0 - 2 * mr, 2 * nt0 - 2 * mt)
        rF = 1 - y**2 * (2 * DF + (1 - y**2) * DF**2); P2 = S**2 * rF; DF1 = Dy @ DF
        pp = P2 / f0
        ghat = self.hat(jnp.exp(2 * mut) - 1, 2 * dmut)
        Q = S**2 / (rF * f0) * (ghat * Y1**2 + (Y1 + rF) * (DF + y * DF1 + y**2 * DF**2)) + jnp.exp(2 * mut) * S1**2 / f0
        hF = dict(pp=pp, Q=Q, tp=pp * (Om - B * ov), corot=-f0 * B**2 + pp * (1 - y**2) * B**2 * ov**2)
        loc = dict(Y=Y, Y1=Y1, Y2=Dy @ Y1, S1=S1, S2=Dy @ S1, nu=nv, om=ov, mut=mut,
                   nr=nr0, nt=nt0, wr=wr0, wt=wt0, mr=mr, mt=mt)
        return res_nu, res_om, KF, hF, loc

    # ------------------------------------------------------------ full K_ab on both sides (interior y nodes)
    def full_K(self, d, e0, eaux, loc, B, Om):
        y = self.y; X = d['X']; X1 = self.Dy @ X; X2 = self.Dy @ X1
        nu, nx, ny, om, wx, wy = e0['nu'], e0['nux'], e0['nuy'], e0['om'], e0['omx'], e0['omy']
        ex = jnp.exp(-4 * nu); rho2 = (X**2 - 1) * (1 - y**2); den = 4 * (X**2 - y**2)
        S_ = lambda ax, ay: X * (X**2 - 1) * ax * ax - 2 * y * (X**2 - 1) * ax * ay - X * (1 - y**2) * ay * ay
        T_ = lambda ax, ay: y * (X**2 - 1) * ax * ax + 2 * X * (1 - y**2) * ax * ay - y * (1 - y**2) * ay * ay
        mx = (1 - y**2) / den * (4 * S_(nx, ny) - ex * rho2 * S_(wx, wy))
        my = (X**2 - 1) / den * (4 * T_(nx, ny) - ex * rho2 * T_(wx, wy))
        mut = eaux['mut']

        def side_ext(x0, y0, n0, nx0, ny0, w0, wx0, wy0, m0, mx0, my0, X1v, X2v):
            def g(P):
                x, yy = P[1], P[2]
                nuv = n0 + nx0 * (x - x0) + ny0 * (yy - y0); omv = w0 + wx0 * (x - x0) + wy0 * (yy - y0)
                mv = m0 + mx0 * (x - x0) + my0 * (yy - y0)
                N2 = jnp.exp(2 * nuv); r2 = (x * x - 1) * (1 - yy * yy); G = jnp.exp(2 * (mv - nuv)) * (x * x - yy * yy)
                z = jnp.zeros(())
                return jnp.array([[-N2 + r2 * omv * omv / N2, z, z, -r2 * omv / N2], [z, G / (x * x - 1), z, z],
                                  [z, z, G / (1 - yy * yy), z], [-r2 * omv / N2, z, z, r2 / N2]])
            E = jnp.array([[1.0, 0, 0, 0], [0, X1v, 1.0, 0], [0, 0, 0, 1.0]])
            E2 = jnp.zeros((3, 3, 4)).at[1, 1, 1].set(X2v)
            return extrinsic(g, jnp.array([0.0, x0, y0, 0.0]), E, E2, jnp.array([0.0, 1.0, -X1v, 0.0]))

        def side_ref(r0, t0, n0, nr0, nt0, w0, wr0, wt0, m0, mr0, mt0, s1, s2, y1, y2):
            def g(P):
                r, t = P[1], P[2]
                nuv = n0 + nr0 * (r - r0) + nt0 * (t - t0); omv = w0 + wr0 * (r - r0) + wt0 * (t - t0)
                mv = m0 + mr0 * (r - r0) + mt0 * (t - t0)
                Pp = r * r * (1 - t * t) * jnp.exp(-2 * nuv); q = jnp.exp(2 * (mv - nuv)); z = jnp.zeros(())
                return jnp.array([[-jnp.exp(2 * nuv) + Pp * omv * omv, z, z, -Pp * omv], [z, q, z, z],
                                  [z, z, q * r * r / (1 - t * t), z], [-Pp * omv, z, z, Pp]])
            E = jnp.array([[B, 0, 0, Om], [0, s1, y1, 0], [0, 0, 0, 1.0]])
            E2 = jnp.zeros((3, 3, 4)).at[1, 1, 1].set(s2).at[1, 1, 2].set(y2)
            return extrinsic(g, jnp.array([0.0, r0, t0, 0.0]), E, E2, jnp.array([0.0, 1.0, -s1 / y1, 0.0]))

        J = jnp.arange(1, self.Ny)
        hE, KE = jax.vmap(side_ext)(X[J], y[J], nu[J], nx[J], ny[J], om[J], wx[J], wy[J], mut[J], mx[J], my[J], X1[J], X2[J])
        L = loc
        hR, KR = jax.vmap(side_ref)(d['S'][J], L['Y'][J], L['nu'][J], L['nr'][J], L['nt'][J], L['om'][J], L['wr'][J],
                                    L['wt'][J], L['mut'][J], L['mr'][J], L['mt'][J], L['S1'][J], L['S2'][J],
                                    L['Y1'][J], L['Y2'][J])
        return hE, KE, hR, KR

    def equilibrium(self, hE, KE, KR):
        """Tolman combination eps^{1/3}|xi_L| and Omega_L at the interior y nodes (up to the factor 8 pi in eps)"""
        hi = jnp.linalg.inv(hE)
        Mx = jnp.einsum('jac,jcb->jab', hi, KE - KR)
        tr = jnp.trace(Mx, axis1=1, axis2=2); Mx = Mx - tr[:, None, None] * jnp.eye(3)[None]
        a, b, c, dd = Mx[:, 0, 0], Mx[:, 0, 2], Mx[:, 2, 0], Mx[:, 2, 2]
        lam = 0.5 * (a + dd + jnp.sqrt((a - dd)**2 + 4 * b * c))
        OmL = c / (lam - dd)
        xi2 = -(hE[:, 0, 0] + 2 * OmL * hE[:, 0, 2] + OmL**2 * hE[:, 2, 2])
        return lam**(1.0 / 3) * jnp.sqrt(xi2), OmL, tr

    def to_half_with_pole(self, F_inner):
        """values at interior nodes y_1..y_{Ny-1} -> half grid (pole by spectral extrapolation)"""
        pole = self._pole_row @ F_inner
        return jnp.concatenate([pole[None], F_inner[:self.nh - 1]])

    # ------------------------------------------------------------ the system
    def junction(self, U, apair, tides=None):
        d = self.unpack(U); y = self.y
        X = d['X']; At, Om, B = d['c']
        res_nu, res_om, e0, nus = exterior.field_equations(self, d['nu'], d['om'], X)
        hE, KE, eaux = exterior.shell_quantities(self, e0, X)
        rnF, roF, KF, hF, loc = self.reference(d, B, Om)
        R, DA = d['R'], d['DA']; DA1 = self.Dy @ DA
        Y1 = 1 + (1 - 3 * y**2) * DA + y * (1 - y**2) * DA1; rY = 1 - y**2 * (2 * DA + (1 - y**2) * DA**2)
        if self.matter == 'thermal':
            T, W = d['T'], d['W']
        elif self.matter == 'fixed':
            T, W = self._tbasis @ tides[0], self._tbasis @ tides[1]
        else:
            T, W = 0 * y, 0 * y
        hA = dict(tp=(Om + W) * R**2 * rY, pp=R**2 * rY, Q=R**2 / rY * (Y1 + rY) * (DA + y * DA1 + y**2 * DA**2))
        corot_E = hE['corot'](Om)
        corot_A = -At**2 * R**2 * jnp.exp(2 * T) + W**2 * (1 - y**2) * R**2 * rY
        jun = [corot_E - corot_A] + [hE[k] - hA[k] for k in ('tp', 'pp', 'Q')] + \
              [corot_E - hF['corot']] + [hE[k] - hF[k] for k in ('tp', 'pp', 'Q')] + [KE - KF]
        extra = []
        if self.matter == 'thermal':
            hEf, KEf, hRf, KRf = self.full_K(d, e0, eaux, loc, B, Om)
            Th, OmL, _ = self.equilibrium(hEf, KEf, KRf)
            C, OL = d['cc']
            extra = [self._proj @ (Th - C), self._proj @ (OmL - OL)]
        return d, res_nu, res_om, nus, eaux, jun, rnF, roF, extra

    def residual(self, U, par):
        p, apair, beta = par[:3]; tides = (par[3], par[4]) if self.matter == 'fixed' else None
        s_num, Ds_num = self.s, self.Ds
        self.s, self.Ds = radial_map(beta, self._q, self._Dt)
        try:
            d, res_nu, res_om, nus, eaux, jun, rnF, roF, extra = self.junction(U, apair, tides)
        finally:
            self.s, self.Ds = s_num, Ds_num
        nh, nuh = self.nh, self.nuh; X = d['X']; At, Om, B = d['c']; R = d['R']
        Mv = -X[self.jeq] * nus[-1, self.jeq]; Jv = -eaux['J']
        gl = [X[0] - 1.25, (Jv / Mv**2 - p) if self.mode == 'chi' else (At * R[self.jeq] - p),
              self._center_row @ d['nuF'][:, self.jeq]]                          # gauge: nu_ref = 0 at the center
        parts = [res_nu[1:-1, :nh].ravel(), res_om[1:-1, :nh].ravel(), d['nu'][-1, :nh],
                 (d['om'][-1] * X**3)[:nh - 1] - (d['om'][-1] * X**3)[nh - 1],
                 jnp.array([(d['om'][-1] * X**3)[nh - 1] / 2 - eaux['J']]),
                 jnp.concatenate([j[:nh] for j in jun]),
                 rnF[1:nuh, :nh].ravel(), roF[1:nuh, :nh].ravel()]
        if self.matter == 'thermal':
            parts += [jnp.concatenate(extra)]
        parts.append(jnp.array(gl))
        return jnp.concatenate(parts)
