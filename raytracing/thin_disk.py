"""Geometrically thin, optically thick accretion disks on any stationary, axisymmetric, equatorially symmetric metric,
and what a distant observer sees of them (continuum fitting and relativistic reflection lines).

Disk (Novikov & Thorne 1973; Page & Thorne 1974). On the equator x^1 = x (any radial chart), circular geodesics have
    Omega = [-g_tphi' + sqrt(g_tphi'^2 - g_tt' g_phiphi')] / g_phiphi'           (prograde root)
    u^t = 1/sqrt(-(g_tt + 2 g_tphi Omega + g_phiphi Omega^2)),  E = -(g_tt + g_tphi Omega) u^t,  L = (g_tphi + g_phiphi Omega) u^t
(prime = d/dx). Rest-mass, angular-momentum and energy conservation with a torque T(x) = 2 pi sqrt(-g) W^x_phi give,
using E' = Omega L' (true for circular geodesics),
    T(x)(E - Omega L) = Mdot int_{x_in}^x (E - Omega L) L' dx + T_in (E - Omega L)_in,
    F(x) = -Omega' T(x) / [4 pi sqrt(-g) (E - Omega L)],           sqrt(-g) = sqrt(-(g_tt g_phiphi - g_tphi^2) g_xx),
F the flux emitted from each face per unit proper area and proper time. T_in = 0 is the standard zero-torque
condition; a torque T_in > 0 adds Omega_in T_in to the luminosity at infinity (Agol & Krolik 2000), parametrised here by
deta = Omega_in T_in / Mdot. Check: the luminosity at infinity int 4 pi sqrt(-g) F E dx equals Mdot (1 - E_in + deta).

Inner edge. Kerr: the ISCO. Black shell: the ISCO if circular orbits are unstable just outside the surface, else the
surface itself (isco.py; the jump happens at chi_2 = 0.8822, results/isco_branching.txt). At the surface the orbiting gas (Omega_K) meets
the shell (rotating more slowly); the disk proper ends with zero torque where Omega peaks, i.e. at the surface, as for a
neutron star. The boundary-layer energy Mdot (E_K - E_shell) is absorbed by the shell's gas in the black-shell picture
(no surface emission); `boundary_layer` reports how much it would be if it were radiated instead.

Images. A pinhole ZAMO camera at r_cam (camera.py) traces each screen ray backwards (integrator.py); the emission point
is the first equatorial crossing at x >= x_in (the disk is opaque; the plunging region inside x_in is transparent). The
tracer normalises the photon energy at the camera to 1, so the redshift factor is exact,
    g = E_cam / E_emit = 1 / |u^t (k_t + Omega k_phi)|.
Spectra (arbitrary units, Mdot = 1, lengths in M; F in Mdot/M^2):
  thermal:  S(e) = sum_pix dOmega e^3 / (exp(e / (g t)) - 1),  t = F^(1/4)    (colour correction and Mdot only rescale
            e and S; they drop out of a fit that treats both alike, see fits.py);
  line:     L(e) = sum_pix dOmega g^4 eps(r) delta(e - g),  eps = r^-q (r: Boyer-Lindquist-like radius in M).
"""
import numpy as np
import jax
import jax.numpy as jnp
import camera
from integrator import make_tracer, ABSORBED, ESCAPED


class Equatorial:
    """circular geodesics and the Page-Thorne disk on the equator of a Spacetime.
    point(x): chart point on the equator at radial coordinate x; length: chart length unit in units of M
    (x in units of M is x * length); rbl(x): Boyer-Lindquist-like radius in M (emissivity, reporting)."""

    def __init__(self, st, point, length=1.0, rbl=None, sg=1.0):
        self.st, self.point, self.length, self.sg = st, point, float(length), float(sg)
        self.rbl = rbl if rbl is not None else (lambda x: x * self.length)

        def comps(x):
            g = st.metric(point(x))
            return jnp.stack([g[0, 0], g[0, 3], g[3, 3], g[1, 1]])

        def orbit(x):
            gtt, gtp, gpp, gxx = comps(x)
            d = jax.jacfwd(comps)(x); dtt, dtp, dpp = d[0], d[1], d[2]
            Om = (-dtp + self.sg * jnp.sqrt(jnp.maximum(dtp**2 - dtt * dpp, 0.0))) / dpp
            D = -(gtt + 2 * gtp * Om + gpp * Om**2)
            ut = 1 / jnp.sqrt(jnp.maximum(D, 1e-300))
            E = -(gtt + gtp * Om) * ut; L = (gtp + gpp * Om) * ut
            sqg = jnp.sqrt(-(gtt * gpp - gtp**2) * gxx)
            return jnp.stack([E, L, Om, ut, sqg, D])

        self._orbit = jax.jit(jax.vmap(orbit))
        self._dorb = jax.jit(jax.vmap(jax.jacfwd(orbit)))

    def orbits(self, x):
        o = np.asarray(self._orbit(jnp.asarray(np.atleast_1d(x), float)))
        return dict(E=o[:, 0], L=o[:, 1], Om=o[:, 2], ut=o[:, 3], sqg=o[:, 4], D=o[:, 5])

    def disk(self, x_in, x_out_M=1e5, n=6000, deta=0.0):
        """Page-Thorne flux on a log grid from x_in to x_out (= x_out_M in M). Returns a dict with x, r (BL-like, M),
        F (Mdot = 1, per M^2), the torque, L_inf/Mdot and the efficiency check."""
        x_out = x_out_M / self.length
        u = np.linspace(0, 1, n)
        x = x_in * (x_out / x_in) ** (u**1.5)              # dense near the inner edge
        o = self.orbits(x); d = np.asarray(self._dorb(jnp.asarray(x)))
        E, L, Om, ut, sqg = o['E'], o['L'], o['Om'], o['ut'], o['sqg']
        dL, dOm = d[:, 1], d[:, 2]
        w = E - Om * L
        integrand = w * dL
        I = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(x))])
        T_in = deta / Om[0]
        T = (I + T_in * w[0]) / w
        F = -dOm * T / (4 * np.pi * sqg * w)
        F_M = F / self.length**2                            # 1/(chart length)^2 -> per M^2
        dLinf = 4 * np.pi * sqg * F * E
        Linf = np.sum(0.5 * (dLinf[1:] + dLinf[:-1]) * np.diff(x))
        return dict(x=x, r=np.asarray(self.rbl(x)), F=F_M, F_chart=F,
                    E=E, L=L, Om=Om, ut=ut, T=T, Linf=Linf, eff=1 - E[0] + deta, E_in=E[0], Om_in=Om[0])


def boundary_layer(eq, x_s, N_shell):
    """energy per unit rest mass released if disk gas at the surface (Kepler) is brought to rest in the shell's
    co-rotating frame (the ZAMO frame at the surface, E = lapse N_shell)"""
    E_K = eq.orbits(x_s)['E'][0]
    return E_K - N_shell


class DiskImage:
    """ray-traced image of the equatorial disk on a polar screen grid"""

    def __init__(self, st, eq, x_in, inc, r_cam=1000.0, rho_max=60.0, n_rho=160, n_phi=96, chunk=256,
                 rtol=1e-8, atol=1e-10, max_steps=6000, nstop=5, **topts):
        self.st, self.eq, self.x_in = st, eq, float(x_in)
        u = (np.arange(n_rho) + 0.5) / n_rho
        rho = rho_max * u**2; drho = rho_max * 2 * u / n_rho
        phi = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
        R, P = np.meshgrid(rho, phi, indexing='ij'); dR = np.broadcast_to(drho[:, None], R.shape)
        self.alpha, self.beta = (R * np.cos(P)).ravel(), (R * np.sin(P)).ravel()
        self.dOmega = (R * dR * (2 * np.pi / n_phi)).ravel() / r_cam**2
        self.shape = R.shape; self.r_cam = r_cam
        xcam = st.camera_point(r_cam, inc)
        tracer = make_tracer(st, r_esc=100 * r_cam, nbuf=6, rtol=rtol, atol=atol, max_steps=max_steps, nstop=nstop, **topts)
        out = []
        n = len(self.alpha)
        for i in range(0, n, chunk):
            a = self.alpha[i:i + chunk]; b = self.beta[i:i + chunk]; m = len(a)
            pa = np.concatenate([a, np.full(chunk - m, a[-1])]); pb = np.concatenate([b, np.full(chunk - m, b[-1])])
            o = tracer(camera.screen_rays(st, xcam, jnp.array(pa), jnp.array(pb), r_cam))
            out.append({k: np.asarray(v)[:m] for k, v in o.items()})
        o = {k: np.concatenate([q[k] for q in out]) for k in out[0]}
        self.raw = o
        buf = o['crossings']                                  # (n, nbuf, 8): x^mu, k_mu at the crossings
        x1 = buf[:, :, 1]
        valid = np.isfinite(x1) & (x1 >= self.x_in * (1 - 1e-9))
        hit = valid.any(axis=1); j = np.argmax(valid, axis=1)
        sel = buf[np.arange(n), j]
        self.hit = hit
        self.x_e = np.where(hit, sel[:, 1], np.nan)
        orb = eq.orbits(np.where(hit, self.x_e, self.x_in))
        kt, kp = sel[:, 4], sel[:, 7]
        g = 1.0 / np.abs(orb['ut'] * (kt + orb['Om'] * kp))
        self.g = np.where(hit, g, np.nan)
        self.r_e = np.where(hit, np.asarray(eq.rbl(np.where(hit, self.x_e, self.x_in))), np.nan)
        # emission angle in the gas frame: mu = cos(angle to the disk normal) = g |k_y| / sqrt(g_yy) at the crossing
        # (the photon's energy in the gas frame is 1/g; k^(y-hat) = k_y / sqrt(g_yy) on the equator, where g_ty = g_xy = 0).
        # Used for limb darkening (I ~ 1 + 2.06 mu, as kerrbb lflag = 1).
        import jax
        gyy = jax.jit(jax.vmap(lambda x: st.metric(jnp.array([0.0, x, 0.0, 0.0]))[2, 2]))
        xs = np.where(hit, self.x_e, self.x_in)
        self.mu = np.where(hit, np.clip(self.g * np.abs(sel[:, 6]) / np.sqrt(np.asarray(gyy(jnp.array(xs)))), 0, 1), np.nan)

    def thermal(self, disk, e):
        """observed thermal spectrum S(e) on the energy grid e (units of the flux-temperature scale)"""
        t = np.interp(self.x_e[self.hit], disk['x'], np.maximum(disk['F'], 0.0) ** 0.25)
        gt = self.g[self.hit] * t; w = self.dOmega[self.hit]
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            S = np.array([np.sum(w * ei**3 / np.expm1(np.where(gt > 0, ei / gt, np.inf))) for ei in e])
        return S

    def line(self, edges, q=3.0, emissivity=None):
        """line profile (photons in energy bins, line energy = 1): weight dOmega g^4 eps(r)"""
        h = self.hit
        eps = self.r_e[h] ** (-q) if emissivity is None else emissivity(self.x_e[h])
        Lw, _ = np.histogram(self.g[h], bins=edges, weights=self.dOmega[h] * self.g[h]**4 * eps)
        return Lw / np.diff(edges)
