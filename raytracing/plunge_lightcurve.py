"""Light curve of a hot spot that plunges from the ISCO: Kerr against the black shell.

    python3 plunge_lightcurve.py trace kerr <chi> <inc_deg> [--N 600 --fov 16 --nproc 6]
    python3 plunge_lightcurve.py trace shell <chi> <inc_deg> [same]          (family_56_32 rows)
    python3 plunge_lightcurve.py curves                                    (light curves + figures from the traces)

Method (a time-dependent transfer function). A ZAMO camera at 1000 M traces an N x N screen backwards once (stationary
spacetime). Every ray stores its first NBUF equatorial crossings: coordinate time t_c (< 0: the camera receives at t = 0),
position (x, phi) and covariant photon momentum k (normalised to unit energy at the camera). The hot spot is a Gaussian
patch in the equatorial plane, Gaussian in the Boyer-Lindquist-like radius r and in r*phi (width sigma, in M), whose
centre follows a geodesic: first the circular ISCO orbit, then, from x0 = x_isco (1 - delta), the equatorial geodesic with the ISCO
energy and angular momentum, down to the horizon (Kerr; we stop at r_+(1 + 1e-6)) or to the surface (black shell, where the
gas is absorbed and stops emitting). Light received at observer time T from a crossing was emitted at t_e = T + t_c; its
bolometric intensity is g^4 times the patch profile there, g = 1 / |u^mu k_mu| with u the four-velocity of the centre
at t_e. The flux is the sum over pixels (solid angle ~ pixel area / D^2) and crossings.

chi = 0: the static shell has the Schwarzschild exterior with its surface at r = 9M/4, so one Schwarzschild trace serves
both; for the shell, crossings below 9M/4 are dropped and the hot spot stops at 9M/4.
Units: times in M (Sgr A*: GM/c^3 = 21.2 s for 4.3e6 Msun).
"""
import os, sys, time, subprocess, warnings, numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.path.join(HERE, 'results', 'plunge'); os.makedirs(OUT, exist_ok=True)
NBUF = 6
R_CAM = 1000.0
COLS = (0, 1, 3, 4, 5, 7)          # t, x, phi, k_t, k_x, k_phi of the crossing state


def opt(name, default, typ=float):
    return typ(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def positional():
    a = sys.argv[1:]
    return [v for i, v in enumerate(a) if not v.startswith('--') and (i == 0 or not a[i - 1].startswith('--'))]


def case(model, chi):
    """Spacetime, Equatorial, x of the ISCO, x where the plunge ends, chart length of M, rbl(x)"""
    import jax.numpy as jnp
    from thin_disk import Equatorial
    if model == 'kerr':
        import kerr
        from isco import kerr_isco
        st = kerr.spacetime(chi, horizon_eps=1e-6)
        eq = Equatorial(st, lambda r: jnp.array([0.0, r, jnp.pi / 2, 0.0]))
        return dict(st=st, eq=eq, x_isco=kerr_isco(chi)['r_bl'], x_end=kerr.r_plus(chi) * (1 + 1e-6), unit=1.0,
                    rbl=lambda x: np.asarray(x), chi=chi, horizon=True)
    from shell_metric import GridExterior, load_rows
    from isco import isco
    row = min(load_rows('family', 56, 32), key=lambda r: abs(r['chi'] - chi))
    assert abs(row['chi'] - chi) < 1e-4, row['chi']
    ge = GridExterior.from_row(row, 56, 32); st = ge.spacetime(); m = ge.M; c = ge.chi
    rbl = lambda x: 1 + np.sqrt(1 - c * c + (np.asarray(x)**2 - 1) / m**2)
    eq = Equatorial(st, lambda x: jnp.array([0.0, x, 0.0, 0.0]), length=1 / m, rbl=rbl)
    e = isco(ge)['pro']; assert e['kind'] == 'isco', e
    return dict(st=st, eq=eq, x_isco=e['x'], x_end=float(ge.shell_x(jnp.array(0.0))), unit=m, rbl=rbl, chi=c)


# ------------------------------------------------------------------------------------------------ tracing
def trace(model, chi, inc, alpha, beta, chunk=256):
    import jax.numpy as jnp, camera
    from integrator import make_tracer
    C = case(model, chi); st = C['st']
    xcam = st.camera_point(R_CAM, np.radians(inc))
    tr = make_tracer(st, r_esc=100 * R_CAM, nbuf=NBUF, rtol=1e-9, atol=1e-11, max_steps=8000, nstop=NBUF)
    n = len(alpha); cr = np.full((n, NBUF, len(COLS)), np.nan); status = np.zeros(n, np.int8)
    for i in range(0, n, chunk):
        a = alpha[i:i + chunk]; b = beta[i:i + chunk]; m = len(a)
        pa = np.concatenate([a, np.full(chunk - m, a[-1])]); pb = np.concatenate([b, np.full(chunk - m, b[-1])])
        o = tr(camera.screen_rays(st, xcam, jnp.array(pa), jnp.array(pb), R_CAM))
        cr[i:i + m] = np.asarray(o['crossings'])[:m][:, :, COLS]; status[i:i + m] = np.asarray(o['status'])[:m]
    return cr, status


def worker():
    pos = positional(); job = opt('--job', None, str)
    d = np.load(job + '.in.npz')
    cr, status = trace(pos[1], float(pos[2]), float(pos[3]), d['alpha'], d['beta'])
    np.savez(job + '.out.npz', cr=cr, status=status)


def run_trace():
    pos = positional(); model, chi, inc = pos[1], float(pos[2]), float(pos[3])
    N, fov, nproc = opt('--N', 600, int), opt('--fov', 16.0), opt('--nproc', 6, int)
    tag = f"{model}_chi{chi:.2f}_i{inc:g}_N{N}_fov{fov:g}"; stem = os.path.join(OUT, tag)
    if os.path.exists(stem + '.npz'):
        print('exists', stem); return
    t0 = time.time(); px = fov / N
    ax = (np.arange(N) + 0.5 - N / 2) * px
    A, B = np.meshgrid(ax, ax[::-1]); A, B = A.ravel(), B.ravel(); n = len(A)
    blocks = np.arange(n) // 256; jobs = []
    for p in range(nproc):
        idx = np.where(blocks % nproc == p)[0]; job = f"{stem}_{p}"
        np.savez(job + '.in.npz', alpha=A[idx], beta=B[idx])
        cmd = [sys.executable, __file__, *pos, '--worker', '--job', job]
        jobs.append((idx, job, subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(job + '.log', 'w'))))
    cr = np.full((n, NBUF, len(COLS)), np.nan); status = np.zeros(n, np.int8)
    for idx, job, pr in jobs:
        if pr.wait() != 0:
            raise SystemExit(f"worker failed, see {job}.log")
        r = np.load(job + '.out.npz'); cr[idx] = r['cr']; status[idx] = r['status']
        for ext in ('.in.npz', '.out.npz', '.log'):
            os.path.exists(job + ext) and os.remove(job + ext)
    np.savez(stem + '.npz', cr=cr, status=status, N=N, fov=fov, inc=inc, chi=chi, model=model, seconds=time.time() - t0)
    print(f"wrote {stem}.npz  {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ ring screen
def ring_deltas(nd, dmin, dmax):
    """offsets from the critical curve: nd inside (negative, from -dmax to -dmin) then nd outside (dmin to dmax),
    logarithmically spaced, so that the thin higher-order images near the critical curve are resolved"""
    d = np.geomspace(dmin, dmax, nd); return np.concatenate([-d[::-1], d])


def ring_worker():
    """for the screen directions psi of this job: the critical radius rho_c(psi) by bisection on the ray's fate, then
    rays at rho_c + delta along each direction (screen point alpha = rho cos psi, beta = rho sin psi)"""
    import jax.numpy as jnp, camera
    from integrator import make_tracer
    pos = positional(); job = opt('--job', None, str); d = np.load(job + '.in.npz')
    psi, deltas, lo0, hi0 = d['psi'], d['deltas'], float(d['lo']), float(d['hi'])
    C = case(pos[1], float(pos[2])); st = C['st']; xcam = st.camera_point(R_CAM, np.radians(float(pos[3])))
    fate = make_tracer(st, r_esc=100 * R_CAM, nbuf=1, rtol=1e-9, atol=1e-11, max_steps=20000, nstop=80)
    tr = make_tracer(st, r_esc=100 * R_CAM, nbuf=NBUF, rtol=1e-9, atol=1e-11, max_steps=12000, nstop=NBUF)
    chunk = 128

    def run(tracer, a, b):
        out = []
        for i in range(0, len(a), chunk):
            aa = a[i:i + chunk]; bb = b[i:i + chunk]; m = len(aa)
            pa = np.concatenate([aa, np.full(chunk - m, aa[-1])]); pb = np.concatenate([bb, np.full(chunk - m, bb[-1])])
            o = tracer(camera.screen_rays(st, xcam, jnp.array(pa), jnp.array(pb), R_CAM))
            out.append({k: np.asarray(v)[:m] for k, v in o.items() if k in ('status', 'crossings')})
        return {k: np.concatenate([o[k] for o in out]) for k in out[0]}
    c, s = np.cos(psi), np.sin(psi)
    lo = np.full(len(psi), lo0); hi = np.full(len(psi), hi0)
    e = run(fate, lo * c, lo * s)['status']; f = run(fate, hi * c, hi * s)['status']
    if np.any(e == 2) or np.any(f != 2):
        raise SystemExit(f"bad bracket: inner escaped {np.sum(e == 2)}, outer not escaped {np.sum(f != 2)}")
    for _ in range(36):                                      # bracket width 4.5 M / 2^36 ~ 7e-11 M
        mid = 0.5 * (lo + hi); esc = run(fate, mid * c, mid * s)['status'] == 2
        hi = np.where(esc, mid, hi); lo = np.where(esc, lo, mid)
    rho_c = 0.5 * (lo + hi)
    R = rho_c[:, None] + deltas[None, :]
    o = run(tr, (R * c[:, None]).ravel(), (R * s[:, None]).ravel())
    np.savez(job + '.out.npz', rho_c=rho_c, cr=o['crossings'][:, :, COLS].reshape(len(psi), len(deltas), NBUF, len(COLS)),
             status=o['status'].reshape(len(psi), len(deltas)))


def run_ring():
    """python3 plunge_lightcurve.py ring <kerr|shell> <chi> <inc> [--nang 720 --nd 120 --dmin 1e-7 --dmax 0.15 --nproc 6]"""
    pos = positional(); model, chi, inc = pos[1], float(pos[2]), float(pos[3])
    nang, nd, nproc = opt('--nang', 720, int), opt('--nd', 120, int), opt('--nproc', 6, int)
    dmin, dmax, lo, hi = opt('--dmin', 1e-7), opt('--dmax', 0.15), opt('--lo', 3.0), opt('--hi', 7.5)
    tag = f"ring_{model}_chi{chi:.3f}_i{inc:g}_n{nang}x{2 * nd}"; stem = os.path.join(OUT, tag)
    if os.path.exists(stem + '.npz'):
        print('exists', stem); return
    t0 = time.time()
    # half-step offset: no direction exactly along alpha = 0 (rays over the pole stall on the shell chart's axis)
    psi = np.linspace(-np.pi, np.pi, nang, endpoint=False) + np.pi / nang; deltas = ring_deltas(nd, dmin, dmax); jobs = []
    for p in range(nproc):
        idx = np.arange(p, nang, nproc); job = f"{stem}_{p}"
        np.savez(job + '.in.npz', psi=psi[idx], deltas=deltas, lo=lo, hi=hi)
        cmd = [sys.executable, __file__, *pos, '--ringworker', '--job', job]
        jobs.append((idx, job, subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(job + '.log', 'w'))))
    cr = np.full((nang, len(deltas), NBUF, len(COLS)), np.nan); status = np.zeros((nang, len(deltas)), np.int8)
    rho_c = np.full(nang, np.nan)
    for idx, job, pr in jobs:
        if pr.wait() != 0:
            for _, _, q in jobs:                                         # do not leave the other workers running
                q.poll() is None and q.kill()
            raise SystemExit(f"worker failed, see {job}.log")
        r = np.load(job + '.out.npz'); cr[idx] = r['cr']; status[idx] = r['status']; rho_c[idx] = r['rho_c']
        for ext in ('.in.npz', '.out.npz', '.log'):
            os.path.exists(job + ext) and os.remove(job + ext)
    np.savez(stem + '.npz', cr=cr, status=status, rho_c=rho_c, psi=psi, deltas=deltas, inc=inc, chi=chi, model=model,
             seconds=time.time() - t0)
    print(f"wrote {stem}.npz  {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ hot spot
def trajectory(C, delta=0.01, n_orbits=1.5, npts=20000, dt_max=0.05):
    """centre of the hot spot: table of (t, x, phi, u^t, u^x, u^phi) in chart units, from n_orbits ISCO orbits before
    the plunge to the end (horizon or surface). Returns dict with arrays and t_end.
    Sampling: the union of a grid in x (logarithmic towards a horizon, dense for its divergence of t) and a grid uniform
    in t with step dt_max (M), from the dense output of the integration, so that linear interpolation in t never cuts
    across the orbit (fixed 19 Nov 2026: the x grid alone left up to 2.8 rad between samples in Kerr's slow early
    inspiral just inside the ISCO)."""
    import jax, jax.numpy as jnp
    from scipy.integrate import solve_ivp
    st, eq = C['st'], C['eq']
    o = eq.orbits(np.array([C['x_isco']])); E, L, Om, ut0 = (float(np.asarray(o[k])[0]) for k in ('E', 'L', 'Om', 'ut'))
    gi = jax.jit(lambda x: st.ginv(eq.point(x))); gg = jax.jit(lambda x: st.metric(eq.point(x)))

    def vel(x):
        G = np.asarray(gi(x)); g11 = float(np.asarray(gg(x))[1, 1])
        ut = -G[0, 0] * E + G[0, 3] * L; up = -G[3, 0] * E + G[3, 3] * L
        R = -1 - (G[0, 0] * E * E - 2 * G[0, 3] * E * L + G[3, 3] * L * L)
        return ut, -np.sqrt(max(R, 0.0) / g11), up

    def rhs(x, y):                                  # x is the independent variable: d(t, phi, tau)/dx
        ut, ux, up = vel(x)
        return [ut / ux, up / ux, 1 / ux]
    x0 = C['x_isco'] * (1 - delta); xe = C['x_end']
    # geometric spacing towards the end (log of the distance to x_end), dense for the near-horizon divergence of t
    s = np.linspace(0, 1, npts); xs = xe + (x0 - xe) * np.exp(np.log(1e-9) * s) if C.get('horizon') else xe + (x0 - xe) * (1 - s)
    sol = solve_ivp(rhs, (x0, xs[-1]), [0.0, 0.0, 0.0], rtol=1e-10, atol=1e-12, method='DOP853', dense_output=True)
    xf = np.unique(np.concatenate([xs, np.linspace(x0, xs[-1], 400001)]))[::-1]          # decreasing x, increasing t
    tf = sol.sol(xf)[0]
    tu = np.arange(0.0, tf[-1], dt_max * C['unit']); xu = np.interp(tu, tf, xf)
    xs = np.unique(np.concatenate([xs, xu]))[::-1]
    Y = sol.sol(xs); t, ph = Y[0], Y[1]; t[0] = 0.0; ph[0] = 0.0
    giv = jax.jit(jax.vmap(lambda x: st.ginv(eq.point(x)))); g11v = jax.jit(jax.vmap(lambda x: st.metric(eq.point(x))[1, 1]))
    G = np.asarray(giv(jnp.asarray(xs))); g11 = np.asarray(g11v(jnp.asarray(xs)))
    R = -1 - (G[:, 0, 0] * E * E - 2 * G[:, 0, 3] * E * L + G[:, 3, 3] * L * L)
    U = np.stack([-G[:, 0, 0] * E + G[:, 0, 3] * L, -np.sqrt(np.maximum(R, 0.0) / g11), -G[:, 3, 0] * E + G[:, 3, 3] * L], 1)
    # prepend the circular ISCO orbit (ending at t = 0, phi = 0)
    P = 2 * np.pi / Om; tc = np.linspace(-n_orbits * P, 0, 600)[:-1]
    T = np.concatenate([tc, t]); X = np.concatenate([np.full_like(tc, C['x_isco']), xs]); PH = np.concatenate([Om * tc, ph])
    UT = np.concatenate([np.full_like(tc, ut0), U[:, 0]]); UX = np.concatenate([np.zeros_like(tc), U[:, 1]])
    UP = np.concatenate([np.full_like(tc, Om * ut0), U[:, 2]])
    return dict(t=T, x=X, phi=PH, ut=UT, ux=UX, up=UP, E=E, L=L, Om=Om, P=P, t_end=t[-1], tau_plunge=float(Y[2][-1]))


def footprint_diffs(cr, rbl, N):
    """for every pixel and crossing order, the change of the crossing's (r, r*phi, t_c) to the neighbouring pixel along
    alpha and along beta, for crossings of the same order. Central differences where both neighbours continue the same
    image smoothly (in r, r*phi and t_c); one-sided where only one does (shadow edge, edge of an image, caustic); zero
    (point sampling) where neither does. Returns D of shape (2 axes, 3 components, n_pix, nb)."""
    n_pix, nb, _ = cr.shape
    X = cr[:, :, 1].reshape(N, N, nb); PH = cr[:, :, 2].reshape(N, N, nb); TC = cr[:, :, 0].reshape(N, N, nb)
    R = np.full(X.shape, np.nan); okx = np.isfinite(X); R[okx] = rbl(X[okx])
    D = np.zeros((2, 3, N, N, nb))
    for axis in (0, 1):
        def shift(A, k):                                                  # value at the neighbour k pixels along axis, nan off-grid
            B = np.roll(A, -k, axis=axis)
            edge = [slice(None)] * A.ndim; edge[axis] = slice(-k, None) if k > 0 else slice(None, -k)
            B[tuple(edge)] = np.nan
            return B
        side = []
        for k in (1, -1):
            side.append(np.stack([(shift(R, k) - R) * k, np.angle(np.exp(1j * (shift(PH, k) - PH))) * R * k,
                                  (shift(TC, k) - TC) * k]))
        f, b = side
        fn = np.sqrt(np.sum(f**2, 0)); bn = np.sqrt(np.sum(b**2, 0))
        fok = np.isfinite(fn); bok = np.isfinite(bn)
        agree = fok & bok & (np.sqrt(np.sum((f - b)**2, 0)) <= 0.5 * np.maximum(fn, bn))
        use_f = fok & (~bok | (~agree & (fn <= bn)))
        use_b = bok & (~fok | (~agree & (bn < fn)))
        D[axis] = np.nan_to_num(np.where(agree, 0.5 * (f + b), np.where(use_f, f, np.where(use_b, b, 0.0))))
    return D.reshape(2, 3, n_pix, nb)


def lightcurve(cr, px, C, traj, sigma, T, x_stop=None, r_max_pad=4.0, local=True, frames=None, p=4.0, footprint=False):
    """flux F(T) (arbitrary units), the share of each crossing order Fn(T) and the flux-weighted centroid (alpha, beta)(T)
    on the screen (M); x_stop: chart x below which the gas is absorbed (crossings there dropped, emission ends when
    the centre reaches it). frames: indices into T at which to also return the screen image (N x N, g^p I per pixel).
    p: redshift exponent of the observed intensity, 4 for bolometric, 3 + alpha at a fixed observed frequency for a
    spot with I_nu ~ nu^-alpha (K band, NIR flares of Sgr A*: alpha ~ 0.5, so p ~ 3.5).
    footprint: average the spot's Gaussian profile over each pixel instead of sampling it at the pixel's centre, so that
    images thinner than a pixel do not turn into shot noise. Across a pixel the offset d = X_crossing - X_spot(T + t_c)
    (in (r, r*phi)) changes by D_k = DX_k - v_spot Dt_c,k along each screen axis k (footprint_diffs; v_spot the spot's
    velocity per unit coordinate time), i.e. the pixel covers a patch of the plane AND a range of emission times.
    For a uniform pixel Sigma = sum_k D_k D_k^T / 12; with S = sigma^2 I + Sigma the averaged profile is
    sigma^2 / sqrt(det S) exp(-d^T S^-1 d / 2). TESTED, NOT RECOMMENDED (19 Nov 2026): it does not make the late tail (< ~1e-3 of the orbital flux) converge, and it amplifies an artifact of
    the rigid spot, whose Gaussian halo outside the horizon stays lit at fixed redshift while the centre creeps towards
    the horizon (flat plateaus until the trajectory table ends). Off by default."""
    unit = C['unit']; rbl = C['rbl']
    t_tab, x_tab = traj['t'], traj['x']
    if x_stop is not None:
        k = np.searchsorted(-x_tab, -x_stop); t_hit = np.interp(x_stop, x_tab[::-1], t_tab[::-1])
        keep = t_tab <= t_hit
        tab = {kk: traj[kk][keep] for kk in ('t', 'x', 'phi', 'ut', 'ux', 'up')}
        t_last = t_hit
    else:
        tab = {kk: traj[kk] for kk in ('t', 'x', 'phi', 'ut', 'ux', 'up')}; t_last = tab['t'][-1]
    rb_tab = rbl(tab['x'])
    # flatten the crossings near the hot spot's path
    n_pix, nb, _ = cr.shape
    order = np.broadcast_to(np.arange(nb), (n_pix, nb)).ravel()
    N = int(round(np.sqrt(n_pix))); ax = (np.arange(N) + 0.5 - N / 2) * px          # screen of run_trace (row 0 = top)
    A, B = np.meshgrid(ax, ax[::-1]); pa = np.repeat(A.ravel(), nb); pb_ = np.repeat(B.ravel(), nb)
    pix = np.repeat(np.arange(n_pix), nb); frames = set(frames or []); imgs = {}
    c = cr.reshape(-1, cr.shape[-1]); ok = np.isfinite(c[:, 1])
    rc = np.full(len(c), np.inf); rc[ok] = rbl(c[ok, 1])
    sel = ok & (rc < rbl(C['x_isco']) + r_max_pad * sigma)
    if x_stop is not None:
        sel &= c[:, 1] >= x_stop
    if footprint:
        Dfp = footprint_diffs(cr, rbl, N).reshape(2, 3, -1)
    c, rc, order, pa, pb_, pix = c[sel], rc[sel], order[sel], pa[sel], pb_[sel], pix[sel]
    if footprint:
        Dfp = Dfp[:, :, sel]; s2 = sigma**2
        # spot velocity per unit chart time in (r, r*phi): from the trajectory table
        vr_tab = np.gradient(rb_tab, tab['t']); vt_tab = rb_tab * np.gradient(tab['phi'], tab['t'])
    tc, ph_c, kt, kx, kp = c[:, 0], c[:, 2], c[:, 3], c[:, 4], c[:, 5]
    if local:
        # four-velocity of the gas AT the crossing point: circular orbit there (before the plunge starts, t_e < 0)
        # or the plunging geodesic with the ISCO's E, L there (t_e >= 0); g = 1/|u^mu k_mu| with both at the same point
        import jax, jax.numpy as jnp
        st, eq = C['st'], C['eq']; E, L = traj['E'], traj['L']
        o = eq.orbits(c[:, 1]); uc = (o['ut'], np.zeros_like(o['ut']), o['ut'] * o['Om'])
        G = np.asarray(jax.jit(jax.vmap(lambda x: st.ginv(eq.point(x))))(jnp.asarray(c[:, 1])))
        g11 = np.asarray(jax.jit(jax.vmap(lambda x: st.metric(eq.point(x))[1, 1]))(jnp.asarray(c[:, 1])))
        R = -1 - (G[:, 0, 0] * E * E - 2 * G[:, 0, 3] * E * L + G[:, 3, 3] * L * L)
        upl = (-G[:, 0, 0] * E + G[:, 0, 3] * L, -np.sqrt(np.maximum(R, 0) / g11), -G[:, 3, 0] * E + G[:, 3, 3] * L)
        dot_c = np.abs(uc[0] * kt + uc[2] * kp); dot_p = np.abs(upl[0] * kt + upl[1] * kx + upl[2] * kp)
    F = np.zeros(len(T)); Fn = np.zeros((len(T), nb)); Ca = np.full(len(T), np.nan); Cb = np.full(len(T), np.nan)
    for i, Ti in enumerate(T):
        te = Ti * unit + tc                                       # chart time of emission
        live = (te >= tab['t'][0]) & (te <= t_last)
        if not live.any():
            if i in frames:
                imgs[i] = np.zeros((N, N))
            continue
        tei = te[live]
        rb = np.interp(tei, tab['t'], rb_tab); pb = np.interp(tei, tab['t'], tab['phi'])
        dphi = np.angle(np.exp(1j * (ph_c[live] - pb)))
        if footprint:
            dr = rc[live] - rb; dt = 2 * np.sqrt(rc[live] * rb) * np.sin(0.5 * dphi)
            vr = np.interp(tei, tab['t'], vr_tab); vt = np.interp(tei, tab['t'], vt_tab)
            Axx = np.full(len(tei), s2); Axy = np.zeros(len(tei)); Ayy = np.full(len(tei), s2)
            for k in (0, 1):
                ar = Dfp[k, 0, live] - vr * Dfp[k, 2, live]; at = Dfp[k, 1, live] - vt * Dfp[k, 2, live]
                Axx += ar * ar / 12; Axy += ar * at / 12; Ayy += at * at / 12
            det = Axx * Ayy - Axy**2
            prof = s2 / np.sqrt(det) * np.exp(-0.5 * (Ayy * dr * dr - 2 * Axy * dr * dt + Axx * dt * dt) / det)
        else:
            d2 = (rc[live] - rb)**2 + 2 * rc[live] * rb * (1 - np.cos(dphi))
            prof = np.exp(-0.5 * d2 / sigma**2)
        if local:
            g = 1.0 / np.where(tei < 0, dot_c[live], dot_p[live])
        else:
            u = [np.interp(tei, tab['t'], tab[k]) for k in ('ut', 'ux', 'up')]
            g = 1.0 / np.abs(u[0] * kt[live] + u[1] * kx[live] + u[2] * kp[live])
        w = prof * g**p * px**2
        F[i] = w.sum(); Fn[i] = np.bincount(order[live], weights=w, minlength=nb)
        if i in frames:
            imgs[i] = np.bincount(pix[live], weights=prof * g**p, minlength=n_pix).reshape(N, N)
        if F[i] > 0:
            Ca[i] = (w * pa[live]).sum() / F[i]; Cb[i] = (w * pb_[live]).sum() / F[i]
    return (F, Fn, Ca, Cb, imgs) if frames else (F, Fn, Ca, Cb)


def image(cr, N, px, C, traj, sigma, Ti, x_stop=None):
    """screen image (N x N) at observer time Ti (M)"""
    unit = C['unit']; rbl = C['rbl']
    t_last = traj['t'][-1] if x_stop is None else np.interp(x_stop, traj['x'][::-1], traj['t'][::-1])
    img = np.zeros(cr.shape[0])
    for n in range(cr.shape[1]):
        c = cr[:, n]; ok = np.isfinite(c[:, 1])
        if x_stop is not None:
            ok &= c[:, 1] >= x_stop
        te = Ti * unit + c[:, 0]; ok &= (te >= traj['t'][0]) & (te <= t_last)
        if not ok.any():
            continue
        te = te[ok]; rc = rbl(c[ok, 1])
        rb = np.interp(te, traj['t'], rbl(traj['x'])); pb = np.interp(te, traj['t'], traj['phi'])
        dphi = np.angle(np.exp(1j * (c[ok, 2] - pb)))
        prof = np.exp(-0.5 * ((rc - rb)**2 + 2 * rc * rb * (1 - np.cos(dphi))) / sigma**2)
        u = [np.interp(te, traj['t'], traj[k]) for k in ('ut', 'ux', 'up')]
        g = 1.0 / np.abs(u[0] * c[ok, 3] + u[1] * c[ok, 4] + u[2] * c[ok, 5])
        img[np.where(ok)[0]] += prof * g**4
    return img.reshape(N, N)


if __name__ == '__main__':
    if '--worker' in sys.argv:
        worker(); sys.exit()
    if '--ringworker' in sys.argv:
        ring_worker(); sys.exit()
    if positional()[0] == 'trace':
        run_trace()
    elif positional()[0] == 'ring':
        run_ring()
