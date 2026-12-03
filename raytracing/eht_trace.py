"""Ray-trace a square screen around the ring for EHT-like images (eht_image.py): optically thin equatorial emission.

    python3 eht_trace.py kerr <a> <inc_deg> [--N 512 --fov 20 --ss 3 --nproc 6]
    python3 eht_trace.py shell <kind> <Ns> <Ny> <chi> <inc_deg> [same options]

Screen N x N pixels over --fov M (Bardeen alpha, beta), camera at 1000 M (as run_disk.py). Pass 2 traces ss x ss sub-rays
in pixels next to a change of ray fate or of the number of equatorial crossings (the edges of the lensed subrings).
Per ray: fate (1 absorbed by horizon / shell surface, 2 escaped, 3 still orbiting after nstop crossings) and every
equatorial crossing outside the horizon / surface (up to 6, in order): chart radius x, Boyer-Lindquist-like r, redshift g
of the emitting gas. The gas: circular prograde orbits outside the inner edge of the stable disk (ISCO, or the surface when
the disk reaches it); inside the ISCO it plunges on the geodesic with the ISCO's energy and angular momentum
(Cunningham 1975) down to the horizon (Kerr) or onto the shell's surface (absorbed there). Unlike render_trace.py, crossings
inside the ISCO are kept. g = 1 / |k_mu u^mu| with k normalised to unit energy at the camera.
Output: results/eht/<tag>.npz
"""
import os, sys, time, subprocess, warnings, numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.path.join(HERE, 'results', 'eht'); os.makedirs(OUT, exist_ok=True)
NBUF = 6
from render_trace import opt, positional, case


def trace(pos, alpha, beta, chunk=256, prog=None):
    import jax, jax.numpy as jnp, camera
    from integrator import make_tracer
    st, eq, edge, meta, inc, tag, _ = case(pos)
    x_in = float(edge['x']); r_cam = 1000.0
    xcam = st.camera_point(r_cam, np.radians(inc))
    tr = make_tracer(st, r_esc=100 * r_cam, nbuf=NBUF, rtol=1e-8, atol=1e-10, max_steps=6000, nstop=5)
    oin = eq.orbits(np.array([x_in * (1 + 1e-9)])); E0, L0 = float(oin['E'][0]), float(oin['L'][0])
    if pos[0] == 'kerr':
        pt = lambda x: jnp.array([0.0, x, jnp.pi / 2, 0.0])
    else:
        pt = lambda x: jnp.array([0.0, x, 0.0, 0.0])

    def plunge_g(x, k):
        """1 / |k.u| for the plunging geodesic u_mu = (-E0, u_x, 0, L0), u^x < 0"""
        gi = st.ginv(pt(x))
        rest = gi[0, 0] * E0**2 - 2 * gi[0, 3] * E0 * L0 + gi[3, 3] * L0**2
        ux_up = -jnp.sqrt(jnp.maximum(-1.0 - rest, 0.0) * gi[1, 1])     # u^x = g^xx u_x, inward
        ut = -gi[0, 0] * E0 + gi[0, 3] * L0; uph = -gi[0, 3] * E0 + gi[3, 3] * L0
        return 1.0 / jnp.abs(k[0] * ut + k[1] * ux_up + k[3] * uph)
    pg = jax.jit(jax.vmap(plunge_g))
    n = len(alpha)
    res = dict(status=np.zeros(n, np.int8), x=np.full((n, NBUF), np.nan), r=np.full((n, NBUF), np.nan),
               g=np.full((n, NBUF), np.nan))
    for i in range(0, n, chunk):
        a = alpha[i:i + chunk]; b = beta[i:i + chunk]; m = len(a)
        pa = np.concatenate([a, np.full(chunk - m, a[-1])]); pb = np.concatenate([b, np.full(chunk - m, b[-1])])
        o = {k: np.asarray(v)[:m] for k, v in tr(camera.screen_rays(st, xcam, jnp.array(pa), jnp.array(pb), r_cam)).items()}
        buf = o['crossings']; xs = buf[:, :, 1]; ok = np.isfinite(xs)
        xv = np.where(ok, xs, x_in * 2).ravel(); kk = buf[:, :, 4:8].reshape(-1, 4)
        outer = xv >= x_in
        orb = eq.orbits(np.where(outer, xv, x_in * (1 + 1e-9)))
        g_c = 1.0 / np.abs(orb['ut'] * (kk[:, 0] + orb['Om'] * kk[:, 3]))
        g_p = np.asarray(pg(jnp.array(xv), jnp.array(kk)))
        g = np.where(outer, g_c, g_p)
        sl = slice(i, i + m)
        res['status'][sl] = o['status']
        res['x'][sl] = np.where(ok, xs, np.nan)
        res['r'][sl] = np.where(ok, np.asarray(eq.rbl(xv)).reshape(m, NBUF), np.nan)
        res['g'][sl] = np.where(ok, g.reshape(m, NBUF), np.nan)
        if prog:
            with open(prog, 'w') as fh:
                fh.write(f"{i + m} {n}\n")
    return res


def worker():
    job = opt('--job', None, str); d = np.load(job + '.in.npz')
    np.savez(job + '.out.npz', **trace(positional(), d['alpha'], d['beta'], prog=job + '.prog'))


def run_parallel(alpha, beta, nproc, stem, label):
    n = len(alpha); blocks = np.arange(n) // 256; jobs = []
    for p in range(nproc):
        idx = np.where(blocks % nproc == p)[0]
        job = f"{stem}_{label}_{p}"; np.savez(job + '.in.npz', alpha=alpha[idx], beta=beta[idx])
        cmd = [sys.executable, __file__, *positional(), '--worker', '--job', job]
        jobs.append((idx, job, subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(job + '.log', 'w'))))
    out = None
    for idx, job, pr in jobs:
        if pr.wait() != 0:
            raise SystemExit(f"worker failed, see {job}.log")
        r = dict(np.load(job + '.out.npz'))
        if out is None:
            out = {k: np.empty((n,) + v.shape[1:], v.dtype) for k, v in r.items()}
        for k in r:
            out[k][idx] = r[k]
        for ext in ('.in.npz', '.out.npz', '.log', '.prog'):
            if os.path.exists(job + ext):
                os.remove(job + ext)
    return out


if __name__ == '__main__':
    if '--worker' in sys.argv:
        worker(); sys.exit()
    pos = positional()
    N, fov, ss, nproc = opt('--N', 512, int), opt('--fov', 20.0), opt('--ss', 3, int), opt('--nproc', 6, int)
    st, eq, edge, meta, inc, tag, _ = case(pos)
    tag = f"{tag}_{N}_fov{fov:g}"; stem = os.path.join(OUT, tag); t0 = time.time()
    # skip finished cases; a lock file (pid) keeps two queues from running the same case at once
    if os.path.exists(stem + '.npz'):
        print('exists', stem + '.npz'); sys.exit()
    lock = stem + '.lock'
    if os.path.exists(lock):
        try:
            os.kill(int(open(lock).read()), 0); print('running elsewhere', tag); sys.exit()
        except (OSError, ValueError):
            pass                                                  # stale lock
    open(lock, 'w').write(str(os.getpid()))
    import atexit; atexit.register(lambda: os.path.exists(lock) and os.remove(lock))
    px = fov / N; ax = (np.arange(N) + 0.5 - N / 2) * px
    A, B = np.meshgrid(ax, -ax)                                      # row 0 = top
    base = run_parallel(A.ravel(), B.ravel(), nproc, stem, 'base')
    print(f"{tag}: pass 1 ({N * N} rays) {time.time() - t0:.0f}s", flush=True)
    lab = (base['status'].astype(np.int64) * 10 + np.isfinite(base['x']).sum(1)).reshape(N, N)
    edge_px = np.zeros((N, N), bool)
    ys, xs = np.mgrid[0:N, 0:N]
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2, x2 = ys + dy, xs + dx; v = (y2 < N) & (x2 >= 0) & (x2 < N)
        d = lab[ys[v], xs[v]] != lab[y2[v], x2[v]]
        edge_px[ys[v][d], xs[v][d]] = True; edge_px[y2[v][d], x2[v][d]] = True
    iy, ix = np.nonzero(edge_px)
    off = ((np.arange(ss) + 0.5) / ss - 0.5) * px; oa, ob = np.meshgrid(off, -off)
    sa = (A[iy, ix][:, None] + oa.ravel()[None]).ravel(); sb = (B[iy, ix][:, None] + ob.ravel()[None]).ravel()
    sub = run_parallel(sa, sb, nproc, stem, 'sub')
    print(f"{tag}: pass 2 ({len(iy)} edge pixels, {len(sa)} rays) {time.time() - t0:.0f}s", flush=True)
    # critical curve on this screen (camera at 1000 M): Kerr from the exact photon-orbit roots (vlbi_ring.kerr_same),
    # shell from the VLBI stage-1 runs (results/vlbi/ring_<kind>_<Ns>x<Ny>_chi<chi>.pkl, alpha = rho cos phi) if this
    # inclination was run there. Inner boundary of the emission: horizon r_+ (Kerr) or the shell's equatorial surface.
    if pos[0] == 'kerr':
        import vlbi_ring
        cc = vlbi_ring.kerr_same(float(pos[1]), inc, 1000.0)[1]
        r_surf = 1 + np.sqrt(1 - float(pos[1])**2)
    else:
        import pickle
        from shell_metric import GridExterior, load_rows
        import jax.numpy as jnp
        fr = os.path.join(HERE, 'results', 'vlbi', f"ring_{pos[1]}_{pos[2]}x{pos[3]}_chi{float(pos[4]):.6f}.pkl")
        cc = np.zeros((0, 2))
        if os.path.exists(fr):
            rg = pickle.load(open(fr, 'rb'))
            if float(inc) in rg['inc']:
                rho = rg['inc'][float(inc)]['rho_c']; cc = np.stack([rho * np.cos(rg['phi']), rho * np.sin(rg['phi'])], 1)
        row = min(load_rows(pos[1], int(pos[2]), int(pos[3])), key=lambda r: abs(r['chi'] - float(pos[4])))
        ge = GridExterior.from_row(row, int(pos[2]), int(pos[3]))
        r_surf = float(eq.rbl(float(ge.shell_x(jnp.array(0.0)))))
    np.savez_compressed(stem + '.npz', N=N, fov=fov, inc=inc, ss=ss, model=pos[0], args=np.array(pos), spin=meta['spin'],
                        edge_kind=edge['kind'], x_in=edge['x'], r_in=edge['r'], r_surf=r_surf, crit=cc,
                        **{f"base_{k}": v for k, v in base.items()}, sub_iy=iy, sub_ix=ix,
                        **{f"sub_{k}": v for k, v in sub.items()}, seconds=time.time() - t0)
    print('wrote', stem + '.npz', flush=True)
