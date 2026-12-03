"""Evaluate an AdS-interior solution (bubble/results/bubble_*_rot.pkl, lambda = 1) on a fine (rho, theta) grid:
Weyl^2 (AdS units), rescaled lapse N_hat (= e^T on the boundary, 1 in pure AdS) and frame dragging Om = W_b + q6."""
import sys, os, pickle, numpy as np, jax, jax.numpy as jnp
from numpy.polynomial import chebyshev as Ch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../bubble'))
from bubble import Bubble, jets, weyl_sq, NF, SIN_TYPE

def load(path):
    d = pickle.load(open(path, 'rb'))
    lam = max(d['sols']); U = d['sols'][lam]
    b = Bubble(d['Nr'], d['Nt'], cT=d['cT'], cW=d['cW'])
    return b, np.asarray(U), d

def coeffs(b, U):
    q = np.concatenate([np.zeros((NF, 1, b.Nt)), U.reshape(NF, b.Nr - 1, b.Nt)], axis=1)
    Ti = np.linalg.inv(np.cos(np.outer(np.arccos(b.u), 2 * np.arange(b.Nr))))
    return [Ti @ q[f] @ (b.Si if SIN_TYPE[f] else b.Ci).T for f in range(NF)]   # (Nr, Nt) each

def evaluate(b, U, rho, th):
    """rho, th 1-D arrays -> dict of 2-D arrays (len(rho), len(th))."""
    A = coeffs(b, U); u = 2 * rho / np.pi
    n = np.arange(b.Nt)
    vals = np.zeros((6, NF, len(rho), len(th)))     # q, qr, qt, qrr, qrt, qtt
    for f in range(NF):
        full = np.zeros((2 * b.Nr, b.Nt)); full[0::2] = A[f]                 # T_2j in u
        R0 = Ch.chebval(u, full).T; R1 = Ch.chebval(u, Ch.chebder(full, 1)).T * (2 / np.pi)
        R2 = Ch.chebval(u, Ch.chebder(full, 2)).T * (2 / np.pi) ** 2              # (len(rho), Nt)
        if SIN_TYPE[f]:
            m = n + 1; S0 = np.sin(2 * np.outer(m, th)); S1 = 2 * m[:, None] * np.cos(2 * np.outer(m, th)); S2 = -4 * m[:, None]**2 * S0
        else:
            S0 = np.cos(2 * np.outer(n, th)); S1 = -2 * n[:, None] * np.sin(2 * np.outer(n, th)); S2 = -4 * n[:, None]**2 * S0
        vals[0, f], vals[1, f], vals[2, f] = R0 @ S0, R1 @ S0, R0 @ S1
        vals[3, f], vals[4, f], vals[5, f] = R2 @ S0, R1 @ S1, R0 @ S2
    RR, TT = np.meshgrid(rho, th, indexing='ij')
    X = jnp.array(np.stack([RR.ravel(), TT.ravel()], 1))
    q, qr, qt, qrr, qrt, qtt = (jnp.array(vals[k].reshape(NF, -1).T) for k in range(6))
    met = lambda X, q: b.metric(X, q, b.cT, b.cW)
    def pt(X, q, qr, qt, qrr, qrt, qtt):
        g, dg, ddg = jets(met, X, q, qr, qt, qrr, qrt, qtt)
        c2 = jnp.cos(X[0])**2
        lapse2 = -(g[0, 0] - g[0, 3]**2 / g[3, 3]) * c2
        om = -g[0, 3] / g[3, 3]
        return jnp.array([weyl_sq(g, dg, ddg), lapse2, om])
    D = np.array(jax.jit(jax.vmap(pt))(X, q, qr, qt, qrr, qrt, qtt)).reshape(len(rho), len(th), 3)
    return dict(C2=D[..., 0], N=np.sqrt(D[..., 1]), om=D[..., 2])
