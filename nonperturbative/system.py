"""The complete non-perturbative black-shell system (assumptions A1-A6 of the methods document).

Unknowns (all even in y, stored on the half grid y in [0,1]):
  nu, om  exterior lapse exponent and rescaled frame dragging psi = omega/s^3, on the (s, y) grid
  X       shell position x = X(y) in the exterior
  R, DA   AdS embedding r~ = R(y), y~ = y + y(1-y^2) DA(y)
  S, DF   reference embedding r~ = S(y), y~ = y + y(1-y^2) DF(y)
  cl      tidal amplitudes c_2, c_4, ..., c_{2(nh-1)} of the reference
  c       constants (At = k A, Omega, B)
Parameters par = (p, apair, beta): p = chi (mode 'chi') or the lapse on the shell's equator (mode 'N');
apair = (focal length, xi_n) of the tidal basis; beta of the radial map.
Equations: nu and twist equations in the exterior; nu = 0 and psi X^3 = 2 J at infinity; at every shell point the
AdS conditions (co-rotating norm, h_tphi, h_phiphi, Q), the reference conditions (co-rotating norm, h_phiphi, Q) and
tracelessness K_out = K_ref; scale gauge X(1) = 5/4; and the family parameter."""
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from spectral import cheb, integ_from_first, clenshaw_curtis
import exterior, reference
from exterior import radial_map
from newton import newton as _newton


class BlackShell:
    def __init__(self, Ns=56, Ny=28, mode='chi', beta=1.0):
        assert Ny % 2 == 0 and mode in ('chi', 'N')
        self.Ns, self.Ny, self.mode = Ns, Ny, mode
        y, Dy = cheb(Ny); self.y = jnp.array(y); self.Dy = jnp.array(Dy)
        self.Iy = jnp.array(integ_from_first(Dy)); self.wcc = jnp.array(clenshaw_curtis(y))
        self.nh = Ny // 2 + 1; self.jeq = Ny // 2
        t, Dt = cheb(Ns); self.q = (1 + t) / 2; self._q = jnp.array(self.q); self._Dt = jnp.array(Dt)
        self.set_beta(beta)
        nh = self.nh; self.ls = list(range(2, 2 * nh - 1, 2))
        self.sizes = dict(nu=(Ns + 1, nh), om=(Ns + 1, nh), X=(nh,), R=(nh,), DA=(nh,), S=(nh,), DF=(nh,),
                          cl=(len(self.ls),), c=(3,))
        self.keys = list(self.sizes); self.n = sum(int(np.prod(v)) for v in self.sizes.values())
        self._res = jax.jit(self.residual); self._jac = jax.jit(jax.jacfwd(self.residual))

    # ------------------------------------------------------------ grid and packing
    def set_beta(self, beta):
        """numerical radial grid at this beta (used by observables; the residual takes beta as a runtime parameter)"""
        self.beta = float(beta); s, Ds = radial_map(self.beta, self._q, self._Dt)
        self.s = jnp.array(np.array(s)); self.Ds = jnp.array(np.array(Ds))

    def s_to_t(self, s):
        """Chebyshev variable t in [-1,1] of a radial point s"""
        return 2 * np.arcsinh(np.asarray(s) * np.sinh(self.beta)) / self.beta - 1

    def hat(self, F, dF):
        """F/(1-y^2) for F vanishing at the poles; dF = dF/dy along the shell gives the pole limits"""
        y = self.y
        out = F / jnp.where(jnp.abs(y) < 1, 1 - y**2, 1.0)
        return out.at[0].set(-dF[0] / 2).at[-1].set(dF[-1] / 2)

    def unpack(self, U):
        out, i = {}, 0
        for k in self.keys:
            n = int(np.prod(self.sizes[k])); a = U[i:i + n].reshape(self.sizes[k]); i += n
            out[k] = a if k in ('c', 'cl') else jnp.concatenate([a, a[..., -2::-1]], axis=-1)
        return out

    def pack(self, d):
        nh = self.nh
        return jnp.concatenate([jnp.ravel(d[k] if k in ('c', 'cl') else d[k][..., :nh]) for k in self.keys])

    def static_guess(self):
        """exact a = 0 solution: Schwarzschild (M = 1, sigma = 1), shell at x = 5/4 (areal radius 9M/4)"""
        n1 = self.Ny + 1; sc = self.s[:, None] / 1.25
        nu = 0.5 * jnp.log((1 - sc) / (1 + sc)) * jnp.ones((1, n1))
        return self.pack(dict(nu=nu, om=0 * nu, X=1.25 * jnp.ones(n1), R=2.25 * jnp.ones(n1), DA=jnp.zeros(n1),
                              S=2.25 * jnp.ones(n1), DF=jnp.zeros(n1), cl=jnp.zeros(len(self.ls)),
                              c=jnp.array([4 / 27, 0.0, 1 / 3])))

    # ------------------------------------------------------------ tidal basis
    def focal_pair(self, U):
        """(focal length a, xi_n): a from the shell's reference shape, normalisation at the pole xi_n = r~_pole/a"""
        d = self.unpack(U); Sp = float(d['S'][0]); Se = float(d['S'][self.jeq])
        a = float(np.sqrt(max(Sp**2 - Se**2, 0.04 * Sp**2)))
        return jnp.array([a, Sp / a])

    def refit(self, U, a_old, a_new):
        """re-express the tidal amplitudes in the basis (a_new) by least squares on the shell (exact up to round-off)"""
        d = self.unpack(U); y = self.y; Y = y + y * (1 - y**2) * d['DF']; S = d['S']; nl = len(self.ls)
        Uold = jax.vmap(reference.U_function(self.ls, d['cl'], a_old[0], a_old[1]))(S, Y)
        A = jnp.stack([jax.vmap(reference.U_function(self.ls, jnp.eye(nl)[k], a_new[0], a_new[1]))(S, Y) for k in range(nl)], 1)
        cl = jnp.linalg.lstsq(A, Uold)[0]
        d2 = {k: d[k] for k in self.keys}; d2['cl'] = cl
        return self.pack(d2), float(jnp.max(jnp.abs(A @ cl - Uold)))

    # ------------------------------------------------------------ the system
    def junction(self, U, apair):
        d = self.unpack(U); y = self.y
        X = d['X']; At, Om, B = d['c']
        res_nu, res_om, e0, nus = exterior.field_equations(self, d['nu'], d['om'], X)
        hE, KE, eaux = exterior.shell_quantities(self, e0, X)
        KF, iq = reference.shell_quantities(self, self.ls, d['cl'], d['S'], d['DF'], apair)
        R, DA = d['R'], d['DA']; DA1 = self.Dy @ DA
        Y1 = 1 + (1 - 3 * y**2) * DA + y * (1 - y**2) * DA1; rY = 1 - y**2 * (2 * DA + (1 - y**2) * DA**2)
        hA = dict(tp=Om * R**2 * rY, pp=R**2 * rY, Q=R**2 / rY * (Y1 + rY) * (DA + y * DA1 + y**2 * DA**2))
        S, DF = d['S'], d['DF']; f0, g0, YF1 = iq['f'], iq['g'], iq['Y1']; DF1 = self.Dy @ DF
        rF = 1 - y**2 * (2 * DF + (1 - y**2) * DF**2); P2 = S**2 * rF
        hF = dict(pp=P2 / f0, Q=S**2 / (rF * f0) * (iq['ghat'] * YF1**2 + (YF1 + rF) * (DF + y * DF1 + y**2 * DF**2))
                  + jnp.exp(2 * g0) * iq['S1']**2 / f0)
        # co-rotating norm h_tt - 2 Om h_tphi + Om^2 h_phiphi, analytic on each side (no N^-4 cancellation)
        corot_E = hE['corot'](Om); corot_A = -At**2 * R**2; corot_F = -f0 * B**2
        jun = [corot_E - corot_A] + [hE[k] - hA[k] for k in ('tp', 'pp', 'Q')] + \
              [corot_E - corot_F] + [hE[k] - hF[k] for k in ('pp', 'Q')] + [KE - KF]
        return d, res_nu, res_om, nus, eaux, jun

    def residual(self, U, par):
        p, apair, beta = par
        s_num, Ds_num = self.s, self.Ds
        self.s, self.Ds = radial_map(beta, self._q, self._Dt)            # traced grid
        try:
            d, res_nu, res_om, nus, eaux, jun = self.junction(U, apair)
        finally:
            self.s, self.Ds = s_num, Ds_num
        nh = self.nh; X = d['X']; At, Om, B = d['c']; R = d['R']
        Mv = -X[self.jeq] * nus[-1, self.jeq]; Jv = -eaux['J']
        glob = jnp.array([X[0] - 1.25, (Jv / Mv**2 - p) if self.mode == 'chi' else (At * R[self.jeq] - p)])
        return jnp.concatenate([res_nu[1:-1, :nh].ravel(), res_om[1:-1, :nh].ravel(), d['nu'][-1, :nh],
                                (d['om'][-1] * X**3)[:nh - 1] - (d['om'][-1] * X**3)[nh - 1],
                                jnp.array([(d['om'][-1] * X**3)[nh - 1] / 2 - eaux['J']]),
                                jnp.concatenate([j[:nh] for j in jun]), glob])

    def newton(self, U, par, **kw):
        return _newton(self, U, par, **kw)
