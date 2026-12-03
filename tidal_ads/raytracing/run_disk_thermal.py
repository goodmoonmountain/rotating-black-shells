"""Thin-disk flux and ray-traced disk image for one thermal-branch shell (analog of raytracing/run_disk.py, paper Sec. X).

    python3 tidal_ads/raytracing/run_disk_thermal.py <chi> <inc_deg> [n_rho n_phi] [--outer]     (venv ~/.venvs/blackshell)

The row is taken from tidal_ads/nonpert/results/thermal_combined.pkl (each row on its own grid; exact exterior in the production
layout), so raytracing/shell_metric.GridExterior, raytracing/isco.isco and raytracing/thin_disk are used unchanged. Output has
the same layout as run_disk.py, model 'shell', in tidal_ads/results/disk/shell_thermal<Ns>x<Ny>_chi<chi>_i<inc>_<res>.pkl,
so raytracing/fit_disk.py and fit_disk_kev.py read it with DISK_DIR=tidal_ads/results/disk (Kerr pickles are symlinked there).
Resumable: skips a case already present.
"""
import os, sys, time, pickle, warnings, numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'raytracing'))
import jax.numpy as jnp
from thin_disk import Equatorial, DiskImage, boundary_layer
from shell_metric import GridExterior
from isco import isco

OUT = os.path.join(REPO, 'tidal_ads', 'results', 'disk'); os.makedirs(OUT, exist_ok=True)
# THERMAL_ROWS: another row file, e.g. thermal_combined_pre26nov.pkl, the rows the 23 Nov disk images were made from
ROWS = os.environ.get('THERMAL_ROWS') or os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined.pkl')


def thermal_case(chi):
    row = min(pickle.load(open(ROWS, 'rb')), key=lambda r: abs(r['chi'] - chi))
    if abs(row['chi'] - chi) > 1e-4:
        raise SystemExit(f"no thermal row at chi={chi} (nearest {row['chi']})")
    Ns, Ny = row['grid'][:2]
    ge = GridExterior.from_row(row, Ns, Ny); st = ge.spacetime(); m = ge.M; c = ge.chi
    rbl = lambda x: 1 + np.sqrt(1 - c * c + (np.asarray(x)**2 - 1) / m**2)
    eq = Equatorial(st, lambda x: jnp.array([0.0, x, 0.0, 0.0]), length=1 / m, rbl=rbl)
    e = isco(ge)['pro']
    edge = dict(kind=e['kind'], x=e['x'], r=e['r_bl'], eff=e['eff'], N_eq=row['N_eq'])
    if e['kind'] == 'surface':
        edge['boundary_layer'] = float(boundary_layer(eq, e['x'], row['N_eq']))
    return (Ns, Ny), st, eq, edge, dict(spin=c, OmM=row['OmM'], check=ge.check, grid=tuple(row['grid']), branch='thermal')


if __name__ == '__main__':
    outer = '--outer' in sys.argv
    a = [v for v in sys.argv[1:] if not v.startswith('--')]
    chi, inc = float(a[0]), float(a[1]); res = [int(v) for v in a[2:4]] or [160, 96]
    t0 = time.time()
    (Ns, Ny), st, eq, edge, meta = thermal_case(chi)
    tag = f"shell_thermal{Ns}x{Ny}_chi{chi:.4f}_i{inc:g}_{res[0]}x{res[1]}"
    fn = os.path.join(OUT, tag + '.pkl')
    have = pickle.load(open(fn, 'rb')) if os.path.exists(fn) else None
    if have is not None and (not outer or 'outer' in have):
        print('exists', fn); sys.exit()
    x_in = edge['x'] * (1 + 1e-9)
    if have is None:
        disk = eq.disk(x_in)
        im = DiskImage(st, eq, x_in, np.radians(inc), n_rho=res[0], n_phi=res[1])
        out = dict(tag=tag, model='shell', inc=inc, res=res, edge=edge, meta=meta,
                   disk=dict(x=disk['x'], r=disk['r'], F=disk['F'], Linf=disk['Linf'], eff=disk['eff'], Om_in=disk['Om_in']),
                   x_e=im.x_e, r_e=im.r_e, g=im.g, mu=im.mu, hit=im.hit, dOmega=im.dOmega, alpha=im.alpha, beta=im.beta,
                   status=im.raw['status'], seconds=time.time() - t0)
    else:
        out = have; disk = out['disk']
    if outer:
        wo = DiskImage(st, eq, x_in, np.radians(inc), r_cam=2.0e4, rho_max=800.0, n_rho=192, n_phi=48)
        out['outer'] = dict(x_e=wo.x_e, r_e=wo.r_e, g=wo.g, mu=wo.mu, hit=wo.hit, dOmega=wo.dOmega, alpha=wo.alpha,
                            beta=wo.beta, r_cam=2.0e4, rho_cut=60.0, res=[192, 48])
    pickle.dump(out, open(fn, 'wb'))
    print(f"{tag}: edge {edge['kind']} r={edge['r']:.4f} eff={disk['eff']:.5f} (L_inf {disk['Linf']:.5f}) "
          f"hit {out['hit'].mean():.3f} g_min {np.nanmin(out['g']):.4f}{' + outer' if outer else ''} ({time.time()-t0:.0f}s)", flush=True)
