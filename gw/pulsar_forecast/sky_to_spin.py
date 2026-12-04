"""Convert an orbit and spin given in the sky frame (as in Hu, Wang & Shao 2026) to the spin-frame elements of
pulsar_timing.py. Sky frame: I0 east, J0 north, K0 along the line of sight; orbit (i, omega, Omega, f0) with the
usual node/pericentre conventions; spin s = (sin lam cos eta, sin lam sin eta, cos lam).
`k_away` = +1 if K0 points from the observer to the source, -1 if it points to the observer."""
import numpy as np


def convert(i, om, Om, f0, e, lam, eta, k_away=+1):
    Rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    Rx = lambda a: np.array([[1.0, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    R = Rz(Om) @ Rx(i) @ Rz(om)
    P = R @ np.array([1.0, 0, 0])           # pericentre direction
    h = R @ np.array([0, 0, 1.0])           # orbit normal
    s = np.array([np.sin(lam) * np.cos(eta), np.sin(lam) * np.sin(eta), np.cos(lam)])
    n_away = k_away * np.array([0, 0, 1.0])
    # spin frame: z = s, x = unit(s x n_away) (perpendicular to both, i.e. on the equator and in the sky plane)
    ex = np.cross(s, n_away); ex /= np.linalg.norm(ex)
    ey = np.cross(s, ex)
    B = np.array([ex, ey, s])               # rows: spin-frame axes in sky coordinates
    hs, Ps, ns = B @ h, B @ P, B @ n_away
    theta = np.arccos(hs[2])
    node = np.cross([0, 0, 1.0], hs); node /= np.linalg.norm(node)
    Phi = np.arctan2(node[1], node[0])
    psi = np.arctan2(np.cross(node, Ps) @ hs, node @ Ps)
    lam_s = np.arctan2(ns[1], ns[2])        # n_obs = (0, sin lam_s, cos lam_s)
    assert abs(ns[0]) < 1e-12
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(f0 / 2), np.sqrt(1 + e) * np.cos(f0 / 2))
    M0 = E - e * np.sin(E)
    return dict(theta=np.degrees(theta), Phi=np.degrees(Phi), psi=np.degrees(psi), lam=np.degrees(lam_s),
                M0=np.degrees(M0))
