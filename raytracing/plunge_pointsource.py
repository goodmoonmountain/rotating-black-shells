"""Light curve of a plunging hot spot by point-source lensing: the stored screens give, for every image order n
(= index of the equatorial crossing along a ray), a map from the screen to the equatorial plane. Each sheet is cut into
triangles (pixel grid, or the ring screen around the critical curve for n >= 2); a point source at plane position P(t_e)
is imaged by every triangle that contains it (folds give several), with screen/plane area ratio as magnification, and
arrival time, redshift and image position interpolated linearly in the triangle.

Energy received per unit emission (chart) time from one image: g^p * I * A * (A_screen / A_plane), deposited at the
observer time T = t_e - t_c (t_c < 0 the delay to the camera). For a spot of coordinate area A this equals the pixel sum of
lightcurve() in the limit sigma -> 0 (retardation stretches the image by 1/(dT/dt_e), which cancels the time compression
of the deposit). Plane coordinates: (X, Y) = r_BL (cos phi, sin phi), the measure of lightcurve()'s Gaussian.

The spot: a stream of gas elements on the same geodesic, shifted in time (stationary spacetime: each element's light curve
is the centre's shifted by the same amount), so the spot's light curve is the point-source light curve convolved with a
Gaussian in time of width sigma_t = sigma / v_orbit. Each element ends at the horizon or the surface on its own; no rigid
halo.
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plunge_lightcurve as pl


# ------------------------------------------------------------------------------------------------ sheets -> triangles
def triangles(Xc, PH, TC, K, SA, SB, rbl, x_min, r_max, L_max, tau_max, wrap0=False, cut1=None):
    """triangles of one sheet from fields on a 2D index grid (I, J): chart radius Xc, azimuth PH, delay TC, momentum K
    (I, J, 3) = (k_t, k_x, k_phi), screen position (SA, SB). wrap0: axis 0 is periodic (ring screen, psi). cut1: no
    triangles between j = cut1 - 1 and cut1 (the two sides of the critical curve). Kept: all three corners valid with
    x >= x_min and r <= r_max, plane edges <= L_max and delay spread <= tau_max (else the triangle spans a jump between
    branches)."""
    I, J = Xc.shape
    R = np.full(Xc.shape, np.nan); ok = np.isfinite(Xc); R[ok] = rbl(Xc[ok])
    PX, PY = R * np.cos(PH), R * np.sin(PH)
    i0 = np.arange(I if wrap0 else I - 1); i1 = (i0 + 1) % I; j0 = np.arange(J - 1); j1 = j0 + 1
    if cut1 is not None:
        keep = j1 != cut1; j0, j1 = j0[keep], j1[keep]
    a, b = np.meshgrid(i0, j0, indexing='ij'); c, d = np.meshgrid(i1, j1, indexing='ij')
    a, b, c, d = (v.ravel() for v in (a, b, c, d))
    # two triangles per cell: (a,b)(c,b)(a,d) and (c,d)(a,d)(c,b)
    V = [np.stack([np.stack([a, b], 1), np.stack([c, b], 1), np.stack([a, d], 1)], 1),
         np.stack([np.stack([c, d], 1), np.stack([a, d], 1), np.stack([c, b], 1)], 1)]
    V = np.concatenate(V, 0)                                                  # (ntri, 3, 2) indices
    g = lambda F: F[V[:, :, 0], V[:, :, 1]]
    x, r, px_, py_, tc, sa, sb = g(Xc), g(R), g(PX), g(PY), g(TC), g(SA), g(SB)
    k = K[V[:, :, 0], V[:, :, 1]]                                             # (ntri, 3, 3)
    good = np.all(np.isfinite(x), 1) & np.all(x >= x_min, 1) & np.all(r <= r_max, 1)
    e = lambda u, v: np.hypot(px_[:, u] - px_[:, v], py_[:, u] - py_[:, v])
    with np.errstate(invalid='ignore'):
        good &= (np.maximum(np.maximum(e(0, 1), e(1, 2)), e(2, 0)) <= L_max)
        good &= (np.nanmax(tc, 1) - np.nanmin(tc, 1)) <= tau_max
    P = np.stack([px_, py_], 2)[good]; S = np.stack([sa, sb], 2)[good]
    cross = lambda Q: (Q[:, 1, 0] - Q[:, 0, 0]) * (Q[:, 2, 1] - Q[:, 0, 1]) - (Q[:, 2, 0] - Q[:, 0, 0]) * (Q[:, 1, 1] - Q[:, 0, 1])
    Apl = 0.5 * np.abs(cross(P)); Asc = 0.5 * np.abs(cross(S))
    nz = Apl > 0
    return dict(P=P[nz], S=S[nz], tc=tc[good][nz], k=k[good][nz], mag=(Asc / np.where(nz, Apl, 1))[nz])


def grid_sheet(cr, n, rbl, **kw):
    """triangles of order n from a regular N x N screen (run_trace)"""
    N = int(round(np.sqrt(cr.shape[0]))); fov = kw.pop('fov', 16.0); px = fov / N
    ax = (np.arange(N) + 0.5 - N / 2) * px; SA, SB = np.meshgrid(ax, ax[::-1])
    f = lambda j: cr[:, n, j].reshape(N, N)
    return triangles(f(1), f(2), f(0), np.stack([f(3), f(4), f(5)], -1), SA, SB, rbl, **kw)


def ring_sheet(ring, n, rbl, **kw):
    """triangles of order n from a ring screen (run_ring): axis 0 psi (periodic), axis 1 the offsets from rho_c"""
    cr = ring['cr']; nd = len(ring['deltas']) // 2
    R = ring['rho_c'][:, None] + ring['deltas'][None, :]
    SA, SB = R * np.cos(ring['psi'])[:, None], R * np.sin(ring['psi'])[:, None]
    f = lambda j: cr[:, :, n, j]
    return triangles(f(1), f(2), f(0), np.stack([f(3), f(4), f(5)], -1), SA, SB, rbl, wrap0=True, cut1=nd, **kw)


# ------------------------------------------------------------------------------------------------ point source
def _cells(P, h):
    ix = np.floor(P[..., 0] / h).astype(np.int64); iy = np.floor(P[..., 1] / h).astype(np.int64); return ix, iy


def image_events(tri, traj, C, t_e, p=4.0, x_stop=None, h=0.1):
    """for emission times t_e (chart) of the point source on traj: every image in this sheet. Returns arrays (index into
    t_e, arrival T (chart, relative to the camera's t = 0), weight g^p * magnification, g, screen alpha, beta)."""
    rbl = C['rbl']
    Xs = rbl(np.interp(t_e, traj['t'], traj['x'])); ph = np.interp(t_e, traj['t'], traj['phi'])
    Ps = np.stack([Xs * np.cos(ph), Xs * np.sin(ph)], 1)
    U = np.stack([np.interp(t_e, traj['t'], traj[k]) for k in ('ut', 'ux', 'up')], 1)
    P = tri['P']; nt = len(P)
    if nt == 0:
        return [np.zeros(0)] * 6
    # spatial hash of triangle bounding boxes
    lo = P.min(1); hi = P.max(1)
    ix0, iy0 = _cells(lo, h); ix1, iy1 = _cells(hi, h)
    nx = ix1 - ix0 + 1; ny = iy1 - iy0 + 1; ncell = nx * ny
    tid = np.repeat(np.arange(nt), ncell); off = np.arange(ncell.sum()) - np.repeat(np.cumsum(ncell) - ncell, ncell)
    cx = ix0[tid] + off % nx[tid]; cy = iy0[tid] + off // nx[tid]
    key = cx * 1_000_003 + cy; order = np.argsort(key, kind='stable'); key = key[order]; tid = tid[order]
    sx, sy = _cells(Ps, h); skey = sx * 1_000_003 + sy
    start = np.searchsorted(key, skey, 'left'); stop = np.searchsorted(key, skey, 'right'); cnt = stop - start
    sid = np.repeat(np.arange(len(t_e)), cnt); pos = np.repeat(start, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    cand = tid[pos]
    # barycentric test
    A0 = P[cand, 0]; e1 = P[cand, 1] - A0; e2 = P[cand, 2] - A0; q = Ps[sid] - A0
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    l1 = (q[:, 0] * e2[:, 1] - q[:, 1] * e2[:, 0]) / det; l2 = (e1[:, 0] * q[:, 1] - e1[:, 1] * q[:, 0]) / det
    l0 = 1 - l1 - l2; eps = -1e-12
    inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
    sid, cand, l0, l1, l2 = sid[inside], cand[inside], l0[inside], l1[inside], l2[inside]
    L = np.stack([l0, l1, l2], 1)
    k = tri['k'][cand]                                                            # (m, 3 corners, 3)
    dot = np.abs(np.einsum('mj,mcj->mc', U[sid], k)); gc = 1.0 / dot
    gv = np.sum(L * gc, 1); tcv = np.sum(L * tri['tc'][cand], 1)
    S = np.einsum('mc,mcj->mj', L, tri['S'][cand])
    w = gv**p * tri['mag'][cand]
    return sid, t_e[sid] - tcv, w, gv, S[:, 0], S[:, 1]


def point_events(C, traj, sheets, dt_e=0.01, p=4.0, x_stop=None):
    """all images of the point source over its whole trajectory: dict of arrays (order, t_e, T, w, g, alpha, beta),
    times in chart units; w is energy per unit emission time (multiply by dt_e for the deposit)"""
    t_last = traj['t'][-1] if x_stop is None else float(np.interp(x_stop, traj['x'][::-1], traj['t'][::-1]))
    t_e = np.arange(traj['t'][0], t_last, dt_e)
    out = {k: [] for k in ('order', 't_e', 'T', 'w', 'g', 'alpha', 'beta')}
    for n, tri in sheets:
        for i in range(0, len(t_e), 20000):
            sid, T, w, g, a, b = image_events(tri, traj, C, t_e[i:i + 20000], p=p)
            out['order'].append(np.full(len(T), n)); out['t_e'].append(t_e[i:i + 20000][sid] if len(sid) else np.zeros(0))
            out['T'].append(T); out['w'].append(w); out['g'].append(g); out['alpha'].append(a); out['beta'].append(b)
    ev = {k: np.concatenate(v) for k, v in out.items()}; ev['dt_e'] = dt_e; ev['t_last'] = t_last
    return ev


def bin_events(ev, T_edges, unit, orders=None):
    """flux on observer-time bins (M): sum of w dt_e deposited (cloud in cell) / bin width; per order if asked"""
    T = ev['T'] / unit; w = ev['w'] * ev['dt_e']
    sel = np.ones(len(T), bool) if orders is None else np.isin(ev['order'], orders)
    dT = T_edges[1] - T_edges[0]; nb = len(T_edges) - 1
    u = (T[sel] - T_edges[0]) / dT - 0.5; i = np.floor(u).astype(int); f = u - i
    F = np.zeros(nb + 2)
    np.add.at(F, np.clip(i + 1, 0, nb + 1), w[sel] * (1 - f)); np.add.at(F, np.clip(i + 2, 0, nb + 1), w[sel] * f)
    return F[1:-1] / dT


def smooth(F, dT, sigma_t):
    """convolution with a normalized Gaussian of width sigma_t (M): the stream of gas elements"""
    if sigma_t <= 0:
        return F
    x = np.arange(-int(5 * sigma_t / dT) - 1, int(5 * sigma_t / dT) + 2) * dT
    k = np.exp(-0.5 * (x / sigma_t)**2); k /= k.sum()
    return np.convolve(F, k, mode='same')


# ------------------------------------------------------------------------------------------------ one model
def load_sheets(model, chi, inc, C, N=400, ring_tag=None, x_min=0.0, r_pad=1.0, n_grid=(0, 1), n_ring=(2, 3, 4, 5),
                L_grid=1.2, L_ring=1.2, tau=8.0):
    """triangle sheets: orders n_grid from the N x N screen, orders n_ring from the ring screen (if present)"""
    r_max = float(C['rbl'](C['x_isco'])) + r_pad; u = C['unit']; sheets = []
    d = np.load(os.path.join(pl.OUT, f"{model}_chi{chi:.2f}_i{inc:g}_N{N}_fov16.npz"))
    for n in n_grid:
        sheets.append((n, grid_sheet(d['cr'], n, C['rbl'], x_min=x_min, r_max=r_max, L_max=L_grid, tau_max=tau * u)))
    if ring_tag is not None:
        ring = dict(np.load(os.path.join(pl.OUT, ring_tag + '.npz')))
        for n in n_ring:
            sheets.append((n, ring_sheet(ring, n, C['rbl'], x_min=x_min, r_max=r_max, L_max=L_ring, tau_max=tau * u)))
    return sheets
