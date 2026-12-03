"""Tools for the thermal branch near extremality (diagnosis of the failing rows, regridding between resolutions).

node_profiles(sh, U)   per interior y node: anisotropy |p_y - p_phi|/eps, Tolman eps^{1/3}|xi_L|, Omega_L, eps
residual_blocks(sh, U, par)   max |F| per block of the residual (which equation is least satisfied)
spectra(sh, U)         Chebyshev coefficient tails of every field (which direction is under-resolved)
regrid(U, src, dst)    spectral interpolation of a solution from one ThermalShell grid to another (beta must agree);
                       tide coefficients are padded with zeros / truncated when K differs.
"""
import numpy as np, jax.numpy as jnp
import exterior
from numpy.polynomial import legendre as NL
from numpy.polynomial import chebyshev as NC


def node_profiles(sh, U):
    d = sh.unpack(jnp.array(U)); At, Om, B = d['c']
    _, _, e0, _ = exterior.field_equations(sh, d['nu'], d['om'], d['X'])
    _, _, eaux = exterior.shell_quantities(sh, e0, d['X'])
    _, _, _, _, loc = sh.reference(d, B, Om)
    hE, KE, hR, KR = (np.array(v) for v in sh.full_K(d, e0, eaux, loc, B, Om))
    Sg = -np.einsum('jac,jcb->jab', np.linalg.inv(hE), KE - KR) / (8 * np.pi)
    an, th, oml, eps = [], [], [], []
    for j in range(Sg.shape[0]):
        blk = Sg[j][np.ix_([0, 2], [0, 2])]; w, V = np.linalg.eig(blk); w = w.real; V = V.real
        h2 = hE[j][np.ix_([0, 2], [0, 2])]; nrm = np.einsum('ak,ab,bk->k', V, h2, V); k = int(np.argmin(nrm))
        e, pph, Ol = -w[k], w[1 - k], V[1, k] / V[0, k]; py = Sg[j, 1, 1]
        xi2 = -(hE[j, 0, 0] + 2 * Ol * hE[j, 0, 2] + Ol**2 * hE[j, 2, 2])
        an.append((py - pph) / e); th.append(e**(1 / 3) * np.sqrt(xi2)); oml.append(Ol); eps.append(e)
    y = np.array(sh.y)[1:sh.Ny]
    return dict(y=y, aniso=np.array(an), tolman=np.array(th), OmL=np.array(oml), eps=np.array(eps))


def residual_blocks(sh, U, par):
    F = np.array(sh._res(jnp.array(U), par))
    Ns, nh, nuh, K = sh.Ns, sh.nh, sh.nuh, sh.K
    names = [('ext nu eq', (Ns - 1) * nh), ('ext om eq', (Ns - 1) * nh), ('nu inf', nh), ('om inf', nh - 1), ('J', 1)]
    names += [(f'junction {i}', nh) for i in range(9)]
    names += [('ref nu eq', (nuh - 1) * nh), ('ref om eq', (nuh - 1) * nh)]
    if sh.matter == 'thermal': names += [('Tolman Leg', K + 1), ('OmL Leg', K + 1)]
    names += [('gauge/param', 3)]
    out, i = {}, 0
    for k, n in names: out[k] = float(np.max(np.abs(F[i:i + n]))); i += n
    assert i == len(F), (i, len(F))
    return out


def cheb_coeffs(v, axis=-1):
    """coefficients of the interpolant through values at the Chebyshev-Lobatto points cos(pi j/N), j = 0..N"""
    v = np.moveaxis(np.asarray(v, float), axis, -1); N = v.shape[-1] - 1
    j = np.arange(N + 1); C = np.cos(np.pi * np.outer(j, j) / N)
    w = np.ones(N + 1); w[0] = w[-1] = 0.5
    c = (2.0 / N) * (v * w) @ C; c[..., 0] *= 0.5; c[..., -1] *= 0.5
    return np.moveaxis(c, -1, axis)


def tail(c, axis=-1, frac=0.25):
    """max |coefficient| in the top `frac` of modes along axis (relative to the largest coefficient)"""
    c = np.moveaxis(np.abs(np.asarray(c)), axis, -1); n = c.shape[-1]; m = max(1, int(round(frac * n)))
    return float(np.max(c[..., -m:]) / max(np.max(c), 1e-300))


def spectra(sh, U):
    d = sh.unpack(jnp.array(U)); out = {}
    for k in ('X', 'R', 'DA', 'S', 'DF', 'T', 'W'):
        if k in d: out[f'{k} (y)'] = tail(cheb_coeffs(np.array(d[k])))
    for k in ('nu', 'om'):
        a = np.array(d[k]); out[f'{k} (y)'] = tail(cheb_coeffs(a, 1), 1); out[f'{k} (s)'] = tail(cheb_coeffs(a, 0), 0)
    for k in ('nuF', 'omF'):
        a = np.array(d[k]); out[f'{k} (y)'] = tail(cheb_coeffs(a, 1), 1); out[f'{k} (u)'] = tail(cheb_coeffs(a, 0), 0)
    if 'tm' in d:
        out['tm last/first'] = float(abs(d['tm'][-1]) / max(abs(d['tm'][0]), 1e-300))
        out['wm last/first'] = float(abs(d['wm'][-1]) / max(abs(d['wm'][0]), 1e-300))
    return out


def legendre_spectrum(y, f, lmax):
    """least-squares even Legendre coefficients 0, 2, .., lmax of nodal values f(y)"""
    V = np.stack([NL.legval(y, [0] * l + [1]) for l in range(0, lmax + 1, 2)], 1)
    return np.linalg.lstsq(V, f, rcond=None)[0]


def _cheb_interp_matrix(N_src, x_dst):
    """matrix mapping values at cos(pi j/N_src) to values of the interpolant at points x_dst"""
    x_src = np.cos(np.pi * np.arange(N_src + 1) / N_src)
    M = np.zeros((len(x_dst), N_src + 1))
    for i, x in enumerate(x_dst):
        hit = np.where(np.abs(x - x_src) < 1e-15)[0]
        if len(hit): M[i, hit[0]] = 1.0; continue
        w = np.ones(N_src + 1); w[0] = w[-1] = 0.5; w *= (-1.0) ** np.arange(N_src + 1)
        c = w / (x - x_src); M[i] = c / c.sum()
    return M


def regrid(U, src, dst):
    """solution U on ThermalShell src -> packed vector on dst (same beta; y via the shell's y coordinate)"""
    d = src.unpack(jnp.array(U)); out = {}
    # fields are functions of the physical y; src stores them at y = g_src(xi_j); interpolate in xi_src = g_src^{-1}(y_dst)
    xi_in_src = src.xi_of_y(np.array(dst.y)) if hasattr(src, 'xi_of_y') else np.array(dst.y)
    My = _cheb_interp_matrix(src.Ny, xi_in_src)
    Ms = _cheb_interp_matrix(src.Ns, 2 * dst.q - 1)
    Mu = _cheb_interp_matrix(src.Nu, np.array(dst.u))
    for k in ('X', 'R', 'DA', 'S', 'DF'): out[k] = My @ np.array(d[k])
    for k in ('nu', 'om'): out[k] = Ms @ np.array(d[k]) @ My.T
    for k in ('nuF', 'omF'): out[k] = Mu @ np.array(d[k]) @ My.T
    out['c'] = np.array(d['c'])
    if dst.matter == 'thermal':
        for k in ('tm', 'wm'):
            a = np.zeros(dst.K); n = min(dst.K, src.K); a[:n] = np.array(d[k])[:n]; out[k] = a
        out['cc'] = np.array(d['cc'])
    return np.array(dst.pack({k: jnp.array(v) for k, v in out.items()}))
