"""Full extrinsic curvatures and the gas stress tensor of the non-perturbative black shell, from a stored row.

Junction (methods document, Sec. 6): -8 pi S^a_b = [K^a_b] - [K] delta^a_b across the shell; splitting the jump
exterior -> AdS through the reference ("flat with tides") interior,
    S_total = S_gas + S_ref + S_tension,
    S_gas^a_b = -(1/8 pi) (K_out - K_ref)^a_b                          (traceless: K_out = K_ref is imposed)
    S_ref^a_b = -(1/8 pi) (K_ref^a_b - delta^a_b K_ref)               (finite)
    S_tension = -(k/4 pi) delta^a_b, k -> infinity                     (K_AdS = k h_ab, brane tension k/4 pi)
Shell coordinates (t, y, phi) are the exterior's; the reference is glued by t~ = B t, phi~ = phi + Omega t,
r~ = S(y), y~ = Y(y) = y + y(1-y^2) DF(y). Orientation: the solver's (positive J <-> omega < 0 on the shell, omega = -Omega).

Each side: K_ab = -n_mu (d_a d_b X^mu + Gamma^mu_{nu rho} d_a X^nu d_b X^rho), Gamma by autodiff of the 4-metric;
n outward unit normal. Exterior: nu, omega from the spectral interpolant (raytracing/shell_metric.GridExterior);
mut from the solver's shell value with its exact local gradient (first-order model at each node). Reference:
U in closed form (reference.U_function); the Weyl function g is known on the shell (line integral) with local
gradient from g_rho = rho (U_rho^2 - U_z^2), g_z = 2 rho U_rho U_z, so a first-order Taylor model of g at each
node gives the exact Christoffels there. Evaluated at the interior Chebyshev nodes in y (poles excluded).
Units: the solver's (sigma = 1); multiply S by M to get M S (dimensionless).
"""
import os, sys
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'nonperturbative')); sys.path.insert(0, os.path.join(HERE, '..', 'raytracing'))
from system import BlackShell
import exterior, reference
from shell_metric import GridExterior


def christoffel(metric, x):
    g = metric(x); gi = jnp.linalg.inv(g); dg = jax.jacfwd(metric)(x)      # dg[b,c,d] = d_d g_bc
    Gl = 0.5 * (dg + jnp.transpose(dg, (0, 2, 1)) - jnp.transpose(dg, (2, 0, 1)))
    return jnp.einsum('ad,dbc->abc', gi, Gl)


def extrinsic(metric, x0, E, E2, dn):
    """E[a, mu] = d_a X^mu (a = t, y, phi), E2[a, b, mu] = d_a d_b X^mu, dn = d_mu (level function), outward.
    Returns induced metric h_ab and K_ab."""
    g = metric(x0); gi = jnp.linalg.inv(g)
    n = dn / jnp.sqrt(dn @ gi @ dn)
    G = christoffel(metric, x0)
    h = E @ g @ E.T
    K = -(jnp.einsum('m,abm->ab', n, E2) + jnp.einsum('m,mnr,an,br->ab', n, G, E, E))
    return h, K


class ShellStress:
    def __init__(self, row, Ns=56, Ny=32):
        sh = BlackShell(Ns=Ns, Ny=Ny); sh.set_beta(row['beta']); self.sh = sh
        U = jnp.array(row['U']); d = sh.unpack(U); self.d = d
        self.M, self.chi = float(row['M']), float(row['chi'])
        At, Om, B = (float(v) for v in d['c']); self.At, self.Om, self.B = At, Om, B
        y = np.array(sh.y); Dy = np.array(sh.Dy); self.y_all = y
        J = np.arange(1, Ny)                                   # interior nodes
        self.J = J; self.y = y[J]
        # ---- exterior (solver orientation: omega = -(GridExterior's omega))
        ge = GridExterior.from_row(row, Ns, Ny); self.ge = ge

        # mut: the solver's own shell value (line integral) and the exact local gradient (6)-(7); nu, omega from the
        # spectral interpolant. K needs only first derivatives, so a first-order model of mut is exact at the node.
        res_nu, res_om, e0, nus = exterior.field_equations(sh, d['nu'], d['om'], d['X'])
        _, KE, eaux = exterior.shell_quantities(sh, e0, d['X'])
        mut_shell = np.array(eaux['mut'])

        def nu_om(x, yy):
            nu, om_flip, _, _ = ge.fields(x, yy)
            return jnp.array([nu, -om_flip])

        def g_ext_at(x0, y0, m0):
            (nu0, om0) = nu_om(x0, y0)
            Jn = jax.jacfwd(lambda v: nu_om(v[0], v[1]))(jnp.array([x0, y0]))
            ex = jnp.exp(-4 * nu0); rho2 = (x0**2 - 1) * (1 - y0**2); den = 4 * (x0**2 - y0**2)
            S_ = lambda ax, ay: x0 * (x0**2 - 1) * ax * ax - 2 * y0 * (x0**2 - 1) * ax * ay - x0 * (1 - y0**2) * ay * ay
            T_ = lambda ax, ay: y0 * (x0**2 - 1) * ax * ax + 2 * x0 * (1 - y0**2) * ax * ay - y0 * (1 - y0**2) * ay * ay
            nx, ny, wx, wy = Jn[0, 0], Jn[0, 1], Jn[1, 0], Jn[1, 1]
            mx = (1 - y0**2) / den * (4 * S_(nx, ny) - ex * rho2 * S_(wx, wy))
            my = (x0**2 - 1) / den * (4 * T_(nx, ny) - ex * rho2 * T_(wx, wy))

            def g_ext(X):
                x, yy = X[1], X[2]
                nu, om = nu_om(x, yy)
                mut = m0 + mx * (x - x0) + my * (yy - y0)
                N2 = jnp.exp(2 * nu); rho2 = (x * x - 1) * (1 - yy * yy); G = jnp.exp(2 * (mut - nu)) * (x * x - yy * yy)
                z = jnp.zeros(())
                return jnp.array([[-N2 + rho2 * om * om / N2, z, z, -rho2 * om / N2], [z, G / (x * x - 1), z, z],
                                  [z, z, G / (1 - yy * yy), z], [-rho2 * om / N2, z, z, rho2 / N2]])
            return g_ext
        Xf = ge.shell_x; X1f = jax.grad(Xf); X2f = jax.grad(X1f)

        def side_ext(yy, m0):
            Xv, X1, X2 = Xf(yy), X1f(yy), X2f(yy)
            x0 = jnp.array([0.0, Xv, yy, 0.0])
            E = jnp.array([[1.0, 0, 0, 0], [0, X1, 1.0, 0], [0, 0, 0, 1.0]])
            E2 = jnp.zeros((3, 3, 4)).at[1, 1, 1].set(X2)
            return extrinsic(g_ext_at(Xv, yy, m0), x0, E, E2, jnp.array([0.0, 1.0, -X1, 0.0]))
        self.h_out, self.K_out = (np.array(v) for v in jax.vmap(side_ext)(jnp.array(self.y), jnp.array(mut_shell[J])))
        # ---- reference
        ls = sh.ls; cl = d['cl']; a_, xin = float(row['a'][0]), float(row['a'][1])
        Uf = reference.U_function(ls, cl, a_, xin)
        KF, iq = reference.shell_quantities(sh, ls, cl, d['S'], d['DF'], jnp.array(row['a']))
        S = np.array(d['S']); DF = np.array(d['DF'])
        Y = y + y * (1 - y**2) * DF
        Y1 = 1 + (1 - 3 * y**2) * DF + y * (1 - y**2) * (Dy @ DF); Y2 = Dy @ Y1
        S1 = Dy @ S; S2 = Dy @ S1
        g0 = np.array(iq['g'])

        def gradg(r, t):
            Ur = jax.grad(Uf, 0)(r, t); Uy = jax.grad(Uf, 1)(r, t)
            A_ = Ur - t * Uy / r; Uz = t * Ur + (1 - t**2) * Uy / r
            ghr = r * ((1 - t**2) * A_**2 - Uz**2); gz = 2 * r * (1 - t**2) * A_ * Uz
            return (1 - t**2) * ghr + gz * t, -r * t * ghr + r * gz

        def side_ref(r0, t0, gv, s1, s2, y1, y2):
            gr, gy = gradg(r0, t0)

            def g_ref(Xr):
                r, t = Xr[1], Xr[2]
                Uv = Uf(r, t); gg = gv + gr * (r - r0) + gy * (t - t0)
                e2U = jnp.exp(2 * Uv); w = jnp.exp(2 * gg) / e2U; z = jnp.zeros(())
                return jnp.array([[-e2U, z, z, z], [z, w, z, z], [z, z, w * r * r / (1 - t * t), z],
                                  [z, z, z, r * r * (1 - t * t) / e2U]])
            x0 = jnp.array([0.0, r0, t0, 0.0])
            E = jnp.array([[B, 0, 0, Om], [0, s1, y1, 0], [0, 0, 0, 1.0]])
            E2 = jnp.zeros((3, 3, 4)).at[1, 1, 1].set(s2).at[1, 1, 2].set(y2)
            return extrinsic(g_ref, x0, E, E2, jnp.array([0.0, 1.0, -s1 / y1, 0.0]))
        args = [jnp.array(v[J]) for v in (S, Y, g0, S1, S2, Y1, Y2)]
        self.h_ref, self.K_ref = (np.array(v) for v in jax.vmap(side_ref)(*args))
        # ---- solver's own traces (checks)
        self.trK_solver = (np.array(KE)[J], np.array(KF)[J])
        # ---- stress tensors (mixed, S^a_b), using the exterior induced metric
        hi = np.linalg.inv(self.h_out)
        Kout_m = np.einsum('jac,jcb->jab', hi, self.K_out); Kref_m = np.einsum('jac,jcb->jab', np.linalg.inv(self.h_ref), self.K_ref)
        self.Kout_m, self.Kref_m = Kout_m, Kref_m
        I3 = np.eye(3)[None]
        tr = lambda K: np.trace(K, axis1=1, axis2=2)
        self.S_gas = -(Kout_m - Kref_m) / (8 * np.pi)
        self.S_ref = -(Kref_m - I3 * tr(Kref_m)[:, None, None]) / (8 * np.pi)

    # ------------------------------------------------------------ checks
    def checks(self):
        tr = lambda K: np.trace(K, axis1=1, axis2=2)
        KE, KF = self.trK_solver
        sc = np.max(np.abs(self.S_gas))
        dh = np.max(np.abs(self.h_out - self.h_ref) / (np.abs(self.h_out).max(axis=(1, 2))[:, None, None]))
        offd = max(np.max(np.abs(self.S_gas[:, 0, 1])), np.max(np.abs(self.S_gas[:, 2, 1])),
                   np.max(np.abs(self.S_gas[:, 1, 0])), np.max(np.abs(self.S_gas[:, 1, 2])))
        low = np.einsum('jac,jcb->jab', self.h_out, self.S_gas)
        sym = np.max(np.abs(low - low.transpose(0, 2, 1))) / np.max(np.abs(low)) * sc
        return dict(trK_out_vs_solver=float(np.max(np.abs(tr(self.Kout_m) - KE))),
                    trK_ref_vs_solver=float(np.max(np.abs(tr(self.Kref_m) - KF))),
                    induced_metric_rel=float(dh), gas_trace_rel=float(np.max(np.abs(tr(self.S_gas))) / sc),
                    gas_offdiag_ty_yphi_rel=float(offd / sc), lowered_symmetry_rel=float(sym / sc))

    def conservation(self, S=None):
        """y-component of D_a S^a_b (the t, phi components vanish identically): (1/sqrt|h|) d_y(sqrt|h| S^y_y)
        - (1/2) S^cd d_y h_cd, by Chebyshev fits on the interior nodes of pole-regular combinations
        (w = 1-y^2: h_yy w, h_tphi/w, h_phiphi/w, S^t_phi/w regular). Returns max|D_a S^a_y| / max|S| (the
        natural scale of each term is max|S| / (shell size ~ 1)) and its relative size w.r.t. the largest term."""
        S = self.S_gas if S is None else S
        y = self.y; w = 1 - y**2; n = len(y)
        fit = lambda f: np.polynomial.chebyshev.Chebyshev.fit(y, f, n - 1, domain=[-1, 1])
        h = self.h_out
        Hyy = fit(h[:, 1, 1] * w); Htt = fit(h[:, 0, 0]); Htp = fit(h[:, 0, 2] / w); Hpp = fit(h[:, 2, 2] / w)
        val = lambda F: F(y); der = lambda F: F.deriv()(y)
        dh = np.zeros((n, 3, 3))
        dh[:, 1, 1] = der(Hyy) / w + 2 * y * val(Hyy) / w**2
        dh[:, 0, 0] = der(Htt)
        dh[:, 0, 2] = dh[:, 2, 0] = -2 * y * val(Htp) + w * der(Htp)
        dh[:, 2, 2] = -2 * y * val(Hpp) + w * der(Hpp)
        sq = np.sqrt(val(Hyy) * (-val(Htt) * val(Hpp) + w * val(Htp)**2))
        Syy = fit(S[:, 1, 1])
        div = fit(sq * val(Syy)).deriv()(y) / sq
        Scd = np.einsum('jce,jed->jcd', S, np.linalg.inv(h))
        geo = 0.5 * np.einsum('jcd,jcd->j', Scd, dh)
        res = div - geo
        return float(np.max(np.abs(res)) / np.max(np.abs(S))), float(np.max(np.abs(res)) / np.max(np.abs(geo)))

    # ------------------------------------------------------------ frame-independent content
    def landau(self, S=None):
        """eigen-decomposition of S^a_b: (t, phi) block -> timelike eigenvector u ~ d_t + Omega_L d_phi
        (eigenvalue -eps) and the spacelike one (p_phi); p_y = S^y_y. Returns dict of arrays over y."""
        S = self.S_gas if S is None else S
        out = dict(y=self.y, eps=[], p_phi=[], p_y=S[:, 1, 1], Omega_L=[], typeI=[])
        for j in range(len(self.y)):
            Mt = S[j][np.ix_([0, 2], [0, 2])]
            w, V = np.linalg.eig(Mt)
            h2 = self.h_out[j][np.ix_([0, 2], [0, 2])]
            real = np.all(np.abs(w.imag) < 1e-12 * np.max(np.abs(w)))
            w = w.real; V = V.real
            norms = np.einsum('ak,ab,bk->k', V, h2, V)
            k = int(np.argmin(norms))
            ok = real and norms[k] < 0
            out['typeI'].append(ok)
            out['eps'].append(-w[k]); out['p_phi'].append(w[1 - k]); out['Omega_L'].append(V[1, k] / V[0, k])
        for k in ('eps', 'p_phi', 'Omega_L', 'typeI'):
            out[k] = np.array(out[k])
        return out
