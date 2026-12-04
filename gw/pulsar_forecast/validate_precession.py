"""Check the equations of motion of pulsar_timing.py against the standard secular rates.

Each force term is switched on alone on top of the Newtonian monopole (the 2PN check uses 1PN+2PN together), the
osculating node Phi and argument of pericentre psi are sampled at successive pericentres, and the fitted drift per
orbit is compared with
  1PN+2PN : d(varpi)/orbit = 6 pi m/p + (3 pi/2)(18 + e^2)(m/p)^2        (test mass, Schwarzschild)
  LT      : dPhi = 4 pi J / (m^(1/2) a^(3/2) ... ) -> Omega_dot = 2 J /(a^3 (1-e^2)^(3/2)),
            psi_dot = -6 J cos(theta) / (a^3 (1-e^2)^(3/2))
  Q       : Omega_dot = (3/2) n q m^2 cos(theta) / p^2,  psi_dot = -(3/4) n q m^2 (5 cos^2 theta - 1) / p^2
"""
import numpy as np
from scipy.integrate import solve_ivp
from pulsar_timing import kepler_state, make_rhs


def elements(x, v, m):
    h = np.cross(x, v)
    Phi = np.arctan2(h[0], -h[1])
    theta = np.arccos(h[2] / np.linalg.norm(h))
    evec = np.cross(v, h) / m - x / np.linalg.norm(x)
    node = np.array([np.cos(Phi), np.sin(Phi), 0.0])
    w = np.cross(h / np.linalg.norm(h), node)
    psi = np.arctan2(evec @ w, evec @ node)
    varpi = Phi + np.arctan2(evec @ w, evec @ node) if False else None
    return Phi, theta, psi, evec


def drift(terms, m=1.0, chi=0.0, q=0.0, a_target=300.0, e=0.5, theta=0.7, Phi=0.3, psi=0.9, norb=40):
    Pb = 2 * np.pi * np.sqrt(a_target ** 3 / m)
    x0, v0, a = kepler_state(m, Pb, e, theta, Phi, psi, 0.0)
    rhs = make_rhs(m, chi, q, terms)
    y0 = np.concatenate([x0, v0, [0.0]])
    vs = np.sqrt(m / a)
    sol = solve_ivp(rhs, (0, norb * Pb), y0, method="DOP853", rtol=1e-13,
                    atol=1e-13 * np.array([a, a, a, vs, vs, vs, 1.0]), dense_output=True)
    # sample once per orbit at the apocentre phase region; osculating elements oscillate within an orbit, so
    # fit a line to elements sampled densely and averaged per orbit
    t = np.linspace(0, norb * Pb, norb * 400, endpoint=False)
    Y = sol.sol(t)
    P, T, S = [], [], []
    evs = []
    for k in range(len(t)):
        p_, t_, s_, ev = elements(Y[0:3, k], Y[3:6, k], m)
        P.append(p_); T.append(t_); S.append(s_); evs.append(ev)
    P = np.unwrap(np.array(P)); S = np.unwrap(np.array(S))
    # orbit averages
    Pm = P.reshape(norb, 400).mean(1); Sm = S.reshape(norb, 400).mean(1)
    # longitude of pericentre in the orbital plane for the in-plane test: angle of e-vector
    ev = np.array(evs)
    varpi = np.unwrap(np.arctan2(ev[:, 1], ev[:, 0])).reshape(norb, 400).mean(1)
    k = np.arange(norb)
    return (np.polyfit(k, Pm, 1)[0], np.polyfit(k, Sm, 1)[0], np.polyfit(k, varpi, 1)[0], a, Pb)


if __name__ == "__main__":
    m, a0, e, th = 1.0, 300.0, 0.5, 0.7
    # 1PN + 2PN, equatorial orbit (theta = 0) so varpi is the in-plane angle
    dP, dS, dvar, a, Pb = drift(("N", "1PN", "2PN"), a_target=a0, e=e, theta=0.0)
    # osculating harmonic-coordinate a differs from the orbit-averaged semilatus at 1PN; use the gauge-invariant
    # comparison through p = a(1-e^2) of the initial osculating orbit (O(m/p)^2 ambiguity is the check's tolerance)
    p = a * (1 - e * e)
    pred1 = 6 * np.pi * m / p
    pred2 = pred1 + 1.5 * np.pi * (18 + e * e) * (m / p) ** 2
    print(f"1PN+2PN: dvarpi/orbit = {dvar:.6e}, 1PN pred {pred1:.6e}, 1PN+2PN pred {pred2:.6e}, "
          f"(num-1PN)/(2PN term) = {(dvar - pred1) / (pred2 - pred1):.3f}")
    # LT
    chi = 0.9
    dP, dS, _, a, Pb = drift(("N", "LT"), chi=chi, a_target=a0, e=e, theta=th)
    J = chi * m * m
    fac = 2 * J / (a ** 3 * (1 - e * e) ** 1.5) * Pb
    print(f"LT: dPhi/orbit = {dP:.6e} pred {fac:.6e} ratio {dP / fac:.5f}; "
          f"dpsi/orbit = {dS:.6e} pred {-3 * np.cos(th) * fac:.6e} ratio {dS / (-3 * np.cos(th) * fac):.5f}")
    # Q
    q = -chi ** 2
    dP, dS, _, a, Pb = drift(("N", "Q"), q=q, chi=chi, a_target=a0, e=e, theta=th)
    n = 2 * np.pi / Pb
    p = a * (1 - e * e)
    predP = 1.5 * n * q * m * m * np.cos(th) / p ** 2 * Pb
    predS = -0.75 * n * q * m * m * (5 * np.cos(th) ** 2 - 1) / p ** 2 * Pb
    print(f"Q : dPhi/orbit = {dP:.6e} pred {predP:.6e} ratio {dP / predP:.5f}; "
          f"dpsi/orbit = {dS:.6e} pred {predS:.6e} ratio {dS / predS:.5f}")
