"""Pulsar-timing forecast for the quadrupole of Sgr A* (or any black hole / black shell).

The pulsar is a test particle in the vacuum exterior of a body of mass m, spin J = chi m^2 (along z of the
"spin frame") and mass quadrupole M2 = q m^3, with q = -kappa chi^2 (kappa = M2/M2^Kerr; Kerr: kappa = 1).
Units G = c = 1, with the time unit T_M = G M_fid / c^3 of a fiducial mass M_fid.

Orbit (harmonic coordinates, test-mass limit):
  Newtonian monopole + 1PN + 2PN Schwarzschild (Blanchet, LRR 17, 2 (2014), Eq. 219 with nu = 0)
  + Lense-Thirring  a = (2/r^3) [ v x J - 3 (n.J) v x n ]            (geodesic of the linearised Kerr g_ti)
  + Newtonian quadrupole  a = grad( M2 P2(n.z) / r^3 ).
Timing (pulse number N <-> pulsar proper time tau):
  tau(N) = tau0(N) (1 + eps1) + eps2 tau0(N)^2       (spin frequency and spin-down, absorbed parameters)
  dtau/dt = 1 - U - v^2/2                             (Einstein delay, 1PN)
  t_arr = t_e + n_obs . x(t_e) - 2 m ln(r - n_obs . x) + t_off   (Roemer + leading Shapiro delay)
n_obs points from the observer through Sgr A*; the sky plane contains the spin-frame x axis, so
n_obs = (0, sin lam, cos lam), with lam the angle between the spin and the line of sight.

Orbit elements are osculating Newtonian elements at t = 0 in the spin frame:
  Pb (orbital period, time units), e, theta (orbit-to-equator inclination), Phi (node on the equator, measured from
  the sky-plane/equator intersection), psi (argument of pericentre from that node), M0 (mean anomaly at t = 0).
"""
import numpy as np
from scipy.integrate import solve_ivp

TSUN = 4.925490947e-6          # G Msun / c^3 [s]
YEAR = 365.25 * 86400.0

# parameter order of the full model
PNAMES = ["t_off", "eps1", "eps2", "m", "Pb", "e", "theta", "Phi", "psi", "M0", "chi", "kappa", "lam"]
# nuisance: an extra rotation of the orbit, linear and quadratic in time (rotation-vector components). They absorb
# every secular precession of the orbit (node, inclination, pericentre) and its first change, so that a fit with them
# uses only the within-orbit (periodic) signatures -- a stand-in for unmodelled external perturbations (Liu+ 2012).
# Only the two components perpendicular to the line of sight are observable (a rotation about it changes no delay),
# so the rotation vectors are expanded on e_a = x (sky plane, on the equator) and e_b = n_obs x e_a.
NUIS = ["w1a", "w1b", "w2a", "w2b"]
# PK-type nuisances: free amplitudes of the Einstein delay (gE) and of the Shapiro delay (gS), as in a theory-agnostic
# timing fit where these post-Keplerian amplitudes are fitted independently of the mass.
PK = ["gE", "gS"]
ORBIT_PARAMS = ["m", "Pb", "e", "theta", "Phi", "psi", "M0", "chi", "kappa"]   # need a new integration


def kepler_state(m, Pb, e, theta, Phi, psi, M0):
    """Newtonian osculating elements -> Cartesian state in the spin frame."""
    a = (m * (Pb / (2 * np.pi)) ** 2) ** (1.0 / 3.0)
    E = M0
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M0) / (1 - e * np.cos(E))
    f = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    p = a * (1 - e * e)
    r = p / (1 + e * np.cos(f))
    # perifocal frame
    xp = np.array([r * np.cos(f), r * np.sin(f), 0.0])
    vp = np.sqrt(m / p) * np.array([-np.sin(f), e + np.cos(f), 0.0])
    R = rot_z(Phi) @ rot_x(theta) @ rot_z(psi)
    return R @ xp, R @ vp, a


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])


def make_rhs(m, chi, q, terms=("N", "1PN", "2PN", "LT", "Q")):
    J = chi * m * m
    M2 = q * m ** 3
    useN, use1, use2, useLT, useQ = [t in terms for t in ("N", "1PN", "2PN", "LT", "Q")]

    def rhs(t, y):
        x, v = y[0:3], y[3:6]
        r2 = x @ x
        r = np.sqrt(r2)
        n = x / r
        v2 = v @ v
        rd = n @ v
        mr = m / r
        a = np.zeros(3)
        if useN:
            a -= (m / r2) * n
        if use1:
            a += (m / r2) * ((4 * mr - v2) * n + 4 * rd * v)
        if use2:
            a -= (m / r2) * ((9 * mr * mr - 2 * rd * rd * mr) * n + 2 * rd * mr * v)
        z = x[2]
        UQ = 0.0
        if useLT and J != 0.0:
            # J along z: v x J = J (v_y, -v_x, 0); v x n
            vxJ = J * np.array([v[1], -v[0], 0.0])
            vxn = np.cross(v, n)
            a += (2 / (r2 * r)) * (vxJ - 3 * (n[2] * J) * vxn)
        if useQ and M2 != 0.0:
            r5 = r2 * r2 * r
            r7 = r5 * r2
            a += 0.5 * M2 * (6 * z * np.array([0, 0, 1.0]) / r5 - 15 * z * z * x / r7 + 3 * x / r5)
            UQ = M2 * 0.5 * (3 * z * z / r5 - 1 / (r2 * r))
        dtau = -(mr + UQ + 0.5 * v2)      # d(tau - t)/dt
        return np.concatenate([v, a, [dtau]])

    return rhs


def integrate(par, t_end, rtol=1e-13, terms=("N", "1PN", "2PN", "LT", "Q")):
    m, Pb, e = par["m"], par["Pb"], par["e"]
    x0, v0, a = kepler_state(m, Pb, e, par["theta"], par["Phi"], par["psi"], par["M0"])
    q = -par["kappa"] * par["chi"] ** 2
    rhs = make_rhs(m, par["chi"], q, terms)
    y0 = np.concatenate([x0, v0, [0.0]])
    vs = np.sqrt(m / a)
    atol = rtol * np.array([a, a, a, vs, vs, vs, 1.0])
    sol = solve_ivp(rhs, (0.0, t_end), y0, method="DOP853", rtol=rtol, atol=atol, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


def emission_times(sol, tau, gE=0.0):
    """Coordinate emission times t_e with tau(t_e) = tau, where y[6] = tau - t (scaled by 1 + gE)."""
    t = tau.copy()
    for _ in range(8):
        t_new = tau - (1 + gE) * sol.sol(t)[6]
        if np.max(np.abs(t_new - t)) < 1e-12 * max(1.0, np.max(np.abs(t))):
            t = t_new
            break
        t = t_new
    return t


def arrival_times(par, tau0, sol=None, t_end=None):
    """Model arrival times (time units T_M) for pulses with fiducial proper times tau0."""
    tau = tau0 * (1 + par["eps1"]) + par["eps2"] * tau0 ** 2
    if sol is None:
        sol = integrate(par, t_end)
    te = emission_times(sol, tau, par.get("gE", 0.0))
    y = sol.sol(te)
    x = y[0:3]
    nobs = np.array([0.0, np.sin(par["lam"]), np.cos(par["lam"])])
    if "w1a" in par:
        s = te / te[-1]
        ea = np.array([1.0, 0.0, 0.0])
        eb = np.cross(nobs, ea)
        w1 = par["w1a"] * ea + par["w1b"] * eb
        w2 = par["w2a"] * ea + par["w2b"] * eb
        x = x + s * np.cross(w1, x.T).T + s * s * np.cross(w2, x.T).T
    proj = nobs @ x
    r = np.sqrt(np.sum(x * x, axis=0))
    shap = -2 * par["m"] * (1 + par.get("gS", 0.0)) * np.log(r - proj)
    return te + proj + shap + par["t_off"], sol


# finite-difference steps (absolute) per parameter
def default_steps(par):
    return {"t_off": 1.0, "eps1": 1e-9, "eps2": 1e-17, "m": 2e-7, "Pb": 2e-7 * par["Pb"], "e": 1e-6,
            "theta": 1e-5, "Phi": 1e-5, "psi": 1e-5, "M0": 1e-5, "chi": 1e-3, "kappa": 0.05, "lam": 1e-5,
            **{k: 1e-5 for k in NUIS}, "gE": 1e-5, "gS": 1e-5}


def jacobian(par, tau0, t_end, steps=None, scale=1.0, names=PNAMES):
    """d t_arr / d p for every parameter, central differences (orbit params) or exact/linear (others)."""
    steps = steps or default_steps(par)
    t_end_int = t_end * 1.02
    t0, sol0 = arrival_times(par, tau0, t_end=t_end_int)
    cols = []
    for nm in names:
        h = steps[nm] * scale
        pp, pm = dict(par), dict(par)
        pp[nm] += h
        pm[nm] -= h
        if nm in ORBIT_PARAMS:
            tp, _ = arrival_times(pp, tau0, t_end=t_end_int)
            tm, _ = arrival_times(pm, tau0, t_end=t_end_int)
        else:
            tp, _ = arrival_times(pp, tau0, sol=sol0)
            tm, _ = arrival_times(pm, tau0, sol=sol0)
        cols.append((tp - tm) / (2 * h))
    return t0, np.array(cols).T


def covariance(Jac, sigma):
    """Covariance from the Fisher matrix J^T J / sigma^2, with column scaling for conditioning."""
    s = np.sqrt(np.sum(Jac * Jac, axis=0))
    Js = Jac / s
    # QR of the scaled Jacobian: Cov = sigma^2 R^-1 R^-T, which squares the condition number only implicitly
    R = np.linalg.qr(Js, mode="r")
    Rinv = np.linalg.solve(R, np.eye(R.shape[0]))
    Ci = sigma ** 2 * Rinv @ Rinv.T
    return Ci / np.outer(s, s), np.linalg.cond(R) ** 2


def toa_grid(par, years, n_toa, sampling, T_M):
    """Fiducial pulsar proper times of the TOAs (time units)."""
    t_end = years * YEAR / T_M
    if sampling == "time":
        return np.linspace(0.02 * par["Pb"], t_end, n_toa), t_end
    # uniform in true anomaly of the fiducial Keplerian orbit, same total count
    e, Pb = par["e"], par["Pb"]
    norb = t_end / Pb
    per = int(np.round(n_toa / norb))
    f = (np.arange(per) + 0.5) / per * 2 * np.pi
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(f / 2), np.sqrt(1 + e) * np.cos(f / 2))
    Mmean = (E - e * np.sin(E)) % (2 * np.pi)
    tt = []
    k = 0
    while True:
        tk = (k * 2 * np.pi + Mmean - par["M0"]) / (2 * np.pi) * Pb
        tk = tk[(tk > 0) & (tk <= t_end)]
        tt.append(tk)
        k += 1
        if k * Pb > t_end + Pb:
            break
    return np.sort(np.concatenate(tt)), t_end
