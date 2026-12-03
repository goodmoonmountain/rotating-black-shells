"""Kerr in Boyer-Lindquist coordinates (t, r, theta, phi), M = 1 by default, as a Spacetime, and analytic
references for validating the tracer:

  critical_curve(a, r_o, inc)   the critical curve seen by the ZAMO camera at finite r_o (spherical photon orbits
                                mapped through the same camera), parametrised by the photon-orbit radius;
  crossings(a, r_o, inc, alpha, beta, r_esc, r_in)
                                number of equatorial crossings of a screen ray, from the Mino-time integrals:
                                the radial integral by quadrature (turning point regularised), the polar motion
                                in closed form (u = cos theta = u_+ sin psi, crossings at psi = k pi, Mino time
                                F(psi|u_+^2/u_-^2) / (a sqrt(-u_-^2))).
"""
import numpy as np
import jax.numpy as jnp
from scipy import integrate, special
from spacetime import Spacetime
import camera


def r_plus(a, M=1.0):
    return M + np.sqrt(M * M - a * a)


def spacetime(a, M=1.0, horizon_eps=1e-4):
    rh = r_plus(a, M) * (1 + horizon_eps)

    def metric(x):
        r, th = x[1], x[2]; s2 = jnp.sin(th)**2; c2 = jnp.cos(th)**2
        Sig = r * r + a * a * c2; Del = r * r - 2 * M * r + a * a
        gtt = -(1 - 2 * M * r / Sig); gtp = -2 * M * a * r * s2 / Sig
        gpp = ((r * r + a * a)**2 - a * a * Del * s2) * s2 / Sig
        return jnp.array([[gtt, 0, 0, gtp], [0, Sig / Del, 0, 0], [0, 0, Sig, 0], [gtp, 0, 0, gpp]])

    def inverse(x):
        r, th = x[1], x[2]; s2 = jnp.sin(th)**2; c2 = jnp.cos(th)**2
        Sig = r * r + a * a * c2; Del = r * r - 2 * M * r + a * a; A_ = (r * r + a * a)**2 - a * a * Del * s2
        itt = -A_ / (Sig * Del); itp = -2 * M * a * r / (Sig * Del); ipp = (Del - a * a * s2) / (Sig * Del * s2)
        return jnp.array([[itt, 0, 0, itp], [0, Del / Sig, 0, 0], [0, 0, 1 / Sig, 0], [itp, 0, 0, ipp]])

    return Spacetime(metric=metric, inverse=inverse, radius=lambda x: x[1], equator=lambda x: jnp.cos(x[2]),
                     inside=lambda x: x[1] < rh, gap=lambda x: x[1] / rh - 1, height=lambda x: x[1] * jnp.cos(x[2]), camera_point=lambda r, inc: jnp.array([0.0, r, inc, 0.0]),
                     north_sign=-1.0, name=f"kerr_a{a}", params=(a, M, horizon_eps))


def _R(r, a, xi, eta):
    return (r * r + a * a - a * xi)**2 - (r * r - 2 * r + a * a) * (eta + (xi - a)**2)


def constants(st, xcam, alpha, beta, D):
    """(xi, eta) and the signs of k_r, k_theta of the past-directed ray (M = 1)"""
    y = np.array(camera.initial_state(st, xcam, alpha, beta, D))
    p = -y[4:]; E = -p[0]; th = float(xcam[2]); a = st.params[0]
    xi = p[3] / E
    eta = (p[2]**2 + np.cos(th)**2 * (-a * a * E * E + p[3]**2 / np.sin(th)**2)) / E**2
    return xi, eta, np.sign(y[5]), np.sign(y[6])


def mino_radial(a, xi, eta, r_o, r_esc, r_in, sr):
    """total Mino time from the camera (moving with sign sr) to absorption at r_in or escape to r_esc;
    returns (tau, escaped, gap) with gap = r_turn / r_in - 1 (the analogue of the tracer's 'gapmin')"""
    a2 = a * a
    coeffs = [1.0, 0.0, a2 - xi * xi - eta, 2 * (eta + (xi - a)**2), -a2 * eta]
    roots = np.roots(coeffs)
    real = np.sort(roots[np.abs(roots.imag) < 1e-10 * (1 + np.abs(roots))].real)
    rt = real[(real > r_in) & (real < r_o)]
    f = lambda r: 1.0 / np.sqrt(max(_R(r, a, xi, eta), 1e-300))
    q = lambda g, lo, hi: integrate.quad(g, lo, hi, limit=400, epsabs=0, epsrel=1e-12)[0]
    if sr > 0:
        return q(f, r_o, r_esc), True, np.inf
    if len(rt):
        r4 = rt.max()
        g = lambda w: 2 * w / np.sqrt(max(_R(r4 + w * w, a, xi, eta), 1e-300))
        return 2 * q(g, 0, np.sqrt(r_o - r4)) + q(f, r_o, r_esc), True, r4 / r_in - 1
    return q(f, r_in, r_o), False, -np.inf


def _F(psi, m):
    """incomplete elliptic F(psi|m), extended to all real psi by F(psi + k pi) = F(psi) + 2 k K"""
    k = np.round(psi / np.pi)
    return 2 * k * special.ellipk(m) + special.ellipkinc(psi - k * np.pi, m)


def theta_crossings(a, xi, eta, th_o, su, tau):
    """number of equatorial crossings in Mino time tau, starting at theta_o with du/dtau of sign su"""
    if eta <= 0:
        return 0
    a2 = a * a
    Dl = 0.5 * (1 - (eta + xi * xi) / a2)
    up2 = Dl + np.sqrt(Dl * Dl + eta / a2); um2 = Dl - np.sqrt(Dl * Dl + eta / a2)
    m = up2 / um2; c = a * np.sqrt(-um2); K2 = 2 * special.ellipk(m)
    u_o = np.cos(th_o); w = np.arcsin(np.clip(u_o / np.sqrt(up2), -1, 1))
    psi0 = w if su > 0 else np.pi - w
    F0 = _F(psi0, m); F1 = F0 + c * tau
    return int(np.floor(F1 / K2) - np.floor(F0 / K2))


def crossings(st, xcam, alpha, beta, D, r_esc):
    a = st.params[0]; r_in = r_plus(a) * (1 + st.params[2])
    xi, eta, sr, sth = constants(st, xcam, alpha, beta, D)
    tau, esc, gap = mino_radial(a, xi, eta, float(xcam[1]), r_esc, r_in, sr)
    return theta_crossings(a, xi, eta, float(xcam[2]), -sth, tau), esc, gap


def critical_curve(st, xcam, D, n=721):
    """screen points (alpha, beta) of the critical curve for the camera at xcam (both polar branches)"""
    a = st.params[0]; r_o, th = float(xcam[1]), float(xcam[2])
    rm = 2 * (1 + np.cos(2 / 3 * np.arccos(a))); rp = 2 * (1 + np.cos(2 / 3 * np.arccos(-a)))
    r = rm + (rp - rm) * 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    xi = (r * r * (3 - r) - a * a * (r + 1)) / (a * (r - 1))
    eta = r**3 * (4 * a * a - r * (r - 3)**2) / (a * a * (r - 1)**2)
    Th = eta + a * a * np.cos(th)**2 - xi**2 / np.tan(th)**2
    ok = Th >= 0
    Del = r_o**2 - 2 * r_o + a * a
    out = []
    for sgn in (1, -1):
        pts = []
        for x_, e_, T_ in zip(xi[ok], eta[ok], Th[ok]):
            p = jnp.array([-1.0, np.sqrt(max(_R(r_o, a, x_, e_), 0)) / Del, sgn * np.sqrt(T_), x_])
            pts.append([float(v) for v in camera.screen_of_momentum(st, xcam, p, D)])
        out.append(np.array(pts))
    return np.vstack([out[0], out[1][::-1]])


class AnalyticClassifier:
    """drop-in replacement for bands.Classifier using the Mino-time crossing count (no geodesic integration)"""

    def __init__(self, st, r_cam, inc, r_esc=np.inf):
        self.st, self.D = st, float(r_cam); self.xcam = st.camera_point(r_cam, inc)
        self.r_esc = r_esc; self.nrays = 0

    def __call__(self, alpha, beta):
        alpha = np.atleast_1d(alpha); beta = np.atleast_1d(beta)
        res = [crossings(self.st, self.xcam, float(a_), float(b_), self.D, self.r_esc) for a_, b_ in zip(alpha, beta)]
        self.nrays += len(res)
        return dict(ncross=np.array([r[0] for r in res]), status=np.array([2 if r[1] else 1 for r in res]),
                    gapmin=np.array([r[2] for r in res]))


def spacetime_prolate(a, M=1.0, horizon_eps=1e-4):
    """the same Kerr in prolate coordinates (t, x, y, phi), r = sigma x + M, y = cos theta (the chart of the
    black-shell exterior; y increases northwards), covariant metric only (inverse computed numerically)"""
    sig = np.sqrt(M * M - a * a); bl = spacetime(a, M)
    xh = (r_plus(a, M) * (1 + horizon_eps) - M) / sig

    def metric(X):
        x, y = X[1], X[2]
        g = bl.metric(jnp.array([X[0], sig * x + M, jnp.arccos(y), X[3]]))
        J = jnp.array([1.0, sig, -1 / jnp.sqrt(1 - y * y), 1.0])
        return g * J[:, None] * J[None, :]

    return Spacetime(metric=metric, radius=lambda X: sig * X[1] + M, equator=lambda X: X[2],
                     inside=lambda X: X[1] < xh, gap=lambda X: X[1] / xh - 1, height=lambda X: (sig * X[1] + M) * X[2],
                     camera_point=lambda r, inc: jnp.array([0.0, (r - M) / sig, jnp.cos(inc), 0.0]),
                     north_sign=+1.0, name=f"kerr_prolate_a{a}", params=(a, M, horizon_eps))
