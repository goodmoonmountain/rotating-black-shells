"""The gas in the Einstein frame, and its exact kinetic (orbit-population) representation.

1. Conformal structure. The AdS embedding (methods doc, eq. 16) makes the induced metric
       h = R(y)^2 ghat,   ghat = -At^2 dt^2 + dTheta^2 + sin^2 Theta (dphi + Omega dt)^2,   cos Theta = Y_A(y),
   i.e. conformal to the static unit Einstein universe R x S^2 (time tau = At t, azimuth phi' = phi + Omega t,
   the rest frame of the AdS interior, which is also the shell's co-rotating frame). For a traceless conserved
   tensor in 2+1 dimensions (no anomaly), Shat^a_b = R^3 S^a_b is traceless and conserved w.r.t. ghat.
2. Kinetic representation. Massless particles on the worldvolume follow null geodesics, conformally invariant:
   great circles of the unit S^2. A stationary axisymmetric distribution f(E, L) (Jeans) gives, in the static
   orthonormal frame (tau, Theta, phi) at polar angle Theta, with photon direction n = (cos a, sin a):
       T^{mn} = int_0^{2 pi} da  (1, n)^m (1, n)^n  H(sin Theta sin a),     H(b) = c int E^2 f(E, E b) dE,
   b = L/E in [-1, 1] the cosine of the orbit's inclination (+1: co-rotating equatorial orbit, 0: polar). Only H
   enters S (not the energy spectrum, nor any chemical potential). Local thermal equilibrium rigidly rotating at
   Omegahat (Killing): f = F((E - Omegahat L)/T0) -> H = C (1 - Omegahat b)^(-3)   [2+1: d^2k/k^0 k k ~ E^2 dE]; isotropic at rest: H = const.
   The map H -> S is linear and (Abel transform) invertible for data obeying conservation, so H is the gas's
   phase-space content, model-independent; a physical gas needs H >= 0.
Orientation: b > 0 along the black shell's spin.
"""
import numpy as np
from numpy.polynomial import legendre as Lg
from shell_stress import ShellStress


def einstein_frame(st):
    """Shat components in the static orthonormal Einstein frame at the interior nodes; checks of h = R^2 ghat"""
    d = st.d; J = st.J; y = st.y
    R = np.array(d['R'])[J]; DA = np.array(d['DA']); Dy = np.array(st.sh.Dy)
    yall = st.y_all
    YA = yall + yall * (1 - yall**2) * DA
    Y1 = (1 + (1 - 3 * yall**2) * DA + yall * (1 - yall**2) * (Dy @ DA))
    YA, Y1 = YA[J], Y1[J]
    At, Om = st.At, st.Om
    s2 = 1 - YA**2
    gh = np.zeros((len(y), 3, 3))
    gh[:, 0, 0] = -At**2 + Om**2 * s2; gh[:, 0, 2] = gh[:, 2, 0] = Om * s2; gh[:, 2, 2] = s2
    gh[:, 1, 1] = Y1**2 / s2
    h = st.h_out
    conf_err = float(np.max(np.abs(h - R[:, None, None]**2 * gh) / np.abs(h).max(axis=(1, 2))[:, None, None]))
    # orthonormal static frame of ghat: e_tau = (d_t - Om d_phi)/At, e_Theta ~ d_y, e_phi = d_phi / sin Theta
    n = len(y); E = np.zeros((n, 3, 3))
    E[:, 0] = np.array([1.0, 0, -Om]) / At
    E[:, 1, 1] = 1 / np.sqrt(gh[:, 1, 1])
    E[:, 2, 2] = 1 / np.sqrt(s2)
    orth = np.einsum('jam,jmn,jbn->jab', E, gh, E)
    orth_err = float(np.max(np.abs(orth - np.diag([-1.0, 1, 1])[None])))
    Sl = np.einsum('jac,jcb->jab', h, st.S_gas)                       # S_ab (physical, lowered)
    # Shat_ab = ghat_ac Shat^c_b = (h/R^2)(R^3 S) = R S_ab; E is ghat-orthonormal
    Sh = R[:, None, None] * np.einsum('jam,jmn,jbn->jab', E, Sl, E)
    spin = -np.sign(Om) if Om != 0 else 1.0                            # solver: positive J <-> rotation along -phi
    data = dict(eps=Sh[:, 0, 0], j=-Sh[:, 0, 2] * spin, pT=Sh[:, 1, 1], pP=Sh[:, 2, 2],
                tT=Sh[:, 0, 1], TP=Sh[:, 1, 2])
    return dict(y=y, s=np.sqrt(s2), Theta=np.arccos(YA), R=R, data=data, conf_err=conf_err, orth_err=orth_err,
                trace=float(np.max(np.abs(-data['eps'] + data['pT'] + data['pP'])) / np.max(data['eps'])))


def moment_matrix(s, K, na=400):
    """linear map from Legendre coefficients of H(b) (degree <= K) to (eps, j, pT, pP) at the points s"""
    a = (np.arange(na) + 0.5) * 2 * np.pi / na                    # periodic midpoint rule (spectral)
    w = 2 * np.pi / na
    rows = {k: np.zeros((len(s), K + 1)) for k in ('eps', 'j', 'pT', 'pP')}
    for i, si in enumerate(s):
        b = si * np.sin(a)
        P = Lg.legvander(b, K)                                     # (na, K+1)
        rows['eps'][i] = w * P.sum(0)
        rows['j'][i] = w * (np.sin(a)[:, None] * P).sum(0)
        rows['pT'][i] = w * (np.cos(a)[:, None]**2 * P).sum(0)
        rows['pP'][i] = w * (np.sin(a)[:, None]**2 * P).sum(0)
    return rows


def fit_H(ef, K=16):
    s = ef['s']; D = ef['data']; Mm = moment_matrix(s, K)
    sc = np.max(D['eps'])
    A = np.vstack([Mm[k] for k in ('eps', 'j', 'pT', 'pP')]) / sc
    rhs = np.concatenate([D[k] for k in ('eps', 'j', 'pT', 'pP')]) / sc
    c, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    res = A @ c - rhs
    return c, float(np.sqrt(np.mean(res**2))), float(np.max(np.abs(res)))


def H_of_b(c, b):
    return Lg.legval(b, c)


def fit_thermal(ef):
    """best rigidly rotating local-equilibrium gas, H = C (1 - Om b)^(-3), fitted to the same data"""
    from scipy.optimize import least_squares
    s = ef['s']; D = ef['data']; sc = np.max(D['eps'])
    na = 400; a = (np.arange(na) + 0.5) * 2 * np.pi / na; w = 2 * np.pi / na
    def model(p):
        C, Om = p
        out = []
        for k, wt in (('eps', lambda a: 1.0 + 0 * a), ('j', np.sin), ('pT', lambda a: np.cos(a)**2), ('pP', lambda a: np.sin(a)**2)):
            out.append(np.array([w * np.sum(wt(a) * C * (1 - Om * si * np.sin(a))**-3) for si in s]))
        return np.concatenate(out)
    rhs = np.concatenate([D[k] for k in ('eps', 'j', 'pT', 'pP')])
    r = least_squares(lambda p: (model(p) - rhs) / sc, [np.mean(D['eps']) / (2 * np.pi), 0.0])
    return r.x, float(np.sqrt(np.mean(r.fun**2))), float(np.max(np.abs(r.fun)))


# ---------------------------------------------------------------- mechanism: rigidly rotating emitters + free streaming
def orbit_factor(k):
    """<sin^{2k} psi> over a great circle: (2k-1)!!/(2k)!!"""
    from scipy.special import gamma
    return gamma(k + 0.5) / (np.sqrt(np.pi) * gamma(k + 1))


def emitter_test(c, nb=801, kmax=14):
    """Thermal emission in the frame of emitters rotating rigidly at Omegahat (latitude-dependent temperature and
    rate, free streaming): H(b) = (1 - Omegahat b)^(-3) G(b), G even in b, G(b) = orbit average of an emissivity
    w(Theta). Finds Omegahat minimising the odd part of H (1 - Omegahat b)^3; returns Omegahat, odd/even ratio,
    and w(Theta) from inverting the orbit average (w = sum a_k cos^{2k} Theta  ->  G = sum a_k c_k (1-b^2)^k)."""
    from scipy.optimize import minimize_scalar
    b = np.linspace(-1, 1, nb); Hb = H_of_b(c, b)
    def odd_ratio(Om):
        G = Hb * (1 - Om * b)**3; Go = 0.5 * (G - G[::-1]); Ge = 0.5 * (G + G[::-1])
        return np.sqrt(np.mean(Go**2) / np.mean(Ge**2))
    r = minimize_scalar(odd_ratio, bounds=(-0.9, 0.9), method='bounded', options=dict(xatol=1e-12))
    Om = r.x; G = Hb * (1 - Om * b)**3; Ge = 0.5 * (G + G[::-1])
    u = 1 - b**2
    A = np.stack([orbit_factor(k) * u**k for k in range(kmax + 1)], 1)
    ak, *_ = np.linalg.lstsq(A, Ge, rcond=None)
    fitres = float(np.max(np.abs(A @ ak - Ge)) / np.max(np.abs(Ge)))
    w = lambda cosT: sum(ak[k] * cosT**(2 * k) for k in range(kmax + 1))
    return dict(Omegahat=float(Om), odd_ratio=float(r.fun), w=w, ak=ak, G=Ge, b=b, inv_res=fitres,
                Gmin=float(Ge.min() / Ge.max()))
