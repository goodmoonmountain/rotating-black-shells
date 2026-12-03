"""Spectral tools: Chebyshev-Lobatto grids, differentiation and integration matrices, interpolation, quadrature,
Legendre polynomials."""
import numpy as np


def cheb(N):
    """Chebyshev-Lobatto points t_j = cos(pi j/N) (descending, j = 0..N) and the differentiation matrix (Trefethen)."""
    j = np.arange(N + 1)
    t = np.cos(np.pi * j / N)
    c = np.ones(N + 1); c[0] = c[-1] = 2; c *= (-1) ** j
    T = np.tile(t, (N + 1, 1)).T
    dT = T - T.T
    D = np.outer(c, 1 / c) / (dT + np.eye(N + 1))
    D -= np.diag(D.sum(1))
    return t, D


def integ_from_first(D):
    """Matrix I with (I g)_0 = 0 and D (I g) = g: indefinite integral starting at the first grid point."""
    n = D.shape[0]
    Dm = D.copy(); Dm[0, :] = 0; Dm[0, 0] = 1
    P = np.eye(n); P[0, 0] = 0
    return np.linalg.solve(Dm, P)


def clenshaw_curtis(t):
    """Quadrature weights on Chebyshev-Lobatto points t (descending) for integrals over [-1, 1]."""
    N = len(t) - 1
    T = np.cos(np.outer(np.arange(N + 1), np.arccos(t)))
    mom = np.array([2 / (1 - k * k) if k % 2 == 0 else 0.0 for k in range(N + 1)])
    return np.linalg.solve(T, mom)


def bary_weights(N):
    w = (-1.0) ** np.arange(N + 1); w[0] *= 0.5; w[-1] *= 0.5
    return w


def bary_row(t, t0):
    """Row r with r @ F = barycentric interpolant of nodal values F (Chebyshev-Lobatto points t) at t0."""
    w = bary_weights(len(t) - 1); d = t0 - t; j = int(np.argmin(np.abs(d)))
    if abs(d[j]) < 1e-14:
        r = np.zeros(len(t)); r[j] = 1.0; return r
    c = w / d
    return c / c.sum()


def legendre(L, x):
    """P_0..P_L at x (works for arrays and JAX tracers)."""
    P = [1.0 + 0 * x, x]
    for l in range(1, L):
        P.append(((2 * l + 1) * x * P[l] - l * P[l - 1]) / (l + 1))
    return P
