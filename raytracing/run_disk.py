"""Thin-disk flux and ray-traced disk image for one case; writes results/disk/<tag>.pkl (resumable: skips if present).

    python3 run_disk.py kerr <a> <inc_deg> [n_rho n_phi]
    python3 run_disk.py shell <kind> <Ns> <Ny> <chi> <inc_deg> [n_rho n_phi]     (kind: family, high, limit)

Stored: inner edge (kind, x, r), disk (x, F) on its log grid, and per screen pixel the emission radius (chart x and
Boyer-Lindquist-like r), the redshift g and the pixel solid angle. Spectra and fits: fit_disk.py.
"""
import os, sys, time, pickle, warnings, numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax.numpy as jnp
from thin_disk import Equatorial, DiskImage, boundary_layer

OUT = os.path.join(HERE, 'results', 'disk'); os.makedirs(OUT, exist_ok=True)


def kerr_case(a):
    import kerr
    from isco import kerr_isco
    st = kerr.spacetime(a)
    eq = Equatorial(st, lambda r: jnp.array([0.0, r, jnp.pi / 2, 0.0]), length=1.0, rbl=lambda r: r)
    k = kerr_isco(a)
    return st, eq, dict(kind='isco', x=k['r_bl'], r=k['r_bl'], eff=k['eff'], N_eq=np.nan), dict(spin=a)


def shell_case(kind, Ns, Ny, chi):
    from shell_metric import GridExterior, load_rows
    from isco import isco
    row = min(load_rows(kind, Ns, Ny), key=lambda r: abs(r['chi'] - chi))
    if abs(row['chi'] - chi) > 1e-4:
        raise SystemExit(f"no {kind}_{Ns}_{Ny} row at chi={chi} (nearest {row['chi']})")
    ge = GridExterior.from_row(row, Ns, Ny); st = ge.spacetime(); m = ge.M; c = ge.chi
    rbl = lambda x: 1 + np.sqrt(1 - c * c + (np.asarray(x)**2 - 1) / m**2)
    eq = Equatorial(st, lambda x: jnp.array([0.0, x, 0.0, 0.0]), length=1 / m, rbl=rbl)
    e = isco(ge)['pro']
    edge = dict(kind=e['kind'], x=e['x'], r=e['r_bl'], eff=e['eff'], N_eq=row['N_eq'])
    if e['kind'] == 'surface':
        edge['boundary_layer'] = float(boundary_layer(eq, e['x'], row['N_eq']))
    return st, eq, edge, dict(spin=c, OmM=row['OmM'], check=ge.check)


if __name__ == '__main__':
    outer = '--outer' in sys.argv
    a = [v for v in sys.argv[1:] if not v.startswith('--')]
    if a[0] == 'kerr':
        spin, inc = float(a[1]), float(a[2]); res = [int(v) for v in a[3:5]] or [160, 96]
        tag = f"kerr_a{spin:.5f}_i{inc:g}_{res[0]}x{res[1]}"
    else:
        kind, Ns, Ny, chi, inc = a[1], int(a[2]), int(a[3]), float(a[4]), float(a[5]); res = [int(v) for v in a[6:8]] or [160, 96]
        tag = f"shell_{kind}{Ns}x{Ny}_chi{chi:.4f}_i{inc:g}_{res[0]}x{res[1]}"
    fn = os.path.join(OUT, tag + '.pkl')
    have = pickle.load(open(fn, 'rb')) if os.path.exists(fn) else None
    if have is not None and (not outer or 'outer' in have):
        print('exists', fn); sys.exit()
    t0 = time.time()
    st, eq, edge, meta = kerr_case(spin) if a[0] == 'kerr' else shell_case(kind, Ns, Ny, chi)
    x_in = edge['x'] * (1 + 1e-9)
    if have is None:
        disk = eq.disk(x_in)
        im = DiskImage(st, eq, x_in, np.radians(inc), n_rho=res[0], n_phi=res[1])
        out = dict(tag=tag, model=a[0], inc=inc, res=res, edge=edge, meta=meta,
                   disk=dict(x=disk['x'], r=disk['r'], F=disk['F'], Linf=disk['Linf'], eff=disk['eff'], Om_in=disk['Om_in']),
                   x_e=im.x_e, r_e=im.r_e, g=im.g, mu=im.mu, hit=im.hit, dOmega=im.dOmega, alpha=im.alpha, beta=im.beta,
                   status=im.raw['status'], seconds=time.time() - t0)
    else:
        out = have; disk = out['disk']
    if outer:
        # wide, coarse image of the outer disk: camera at 2e4 M, screen to 800 M; used for screen radii >= 60 M
        # (the inner image covers rho < 60 M). Together they include the disk out to ~800 M (> 98% of the luminosity).
        wo = DiskImage(st, eq, x_in, np.radians(inc), r_cam=2.0e4, rho_max=800.0, n_rho=192, n_phi=48)
        out['outer'] = dict(x_e=wo.x_e, r_e=wo.r_e, g=wo.g, mu=wo.mu, hit=wo.hit, dOmega=wo.dOmega, alpha=wo.alpha,
                            beta=wo.beta, r_cam=2.0e4, rho_cut=60.0, res=[192, 48])
    pickle.dump(out, open(fn, 'wb'))
    print(f"{tag}: edge {edge['kind']} r={edge['r']:.4f} eff={disk['eff']:.5f} (L_inf {disk['Linf']:.5f}) "
          f"hit {out['hit'].mean():.3f} g_min {np.nanmin(out['g']):.4f}{' + outer' if outer else ''} ({time.time()-t0:.0f}s)", flush=True)
