"""Plunging hot spot for the thermal (tidal-AdS) branch: wrapper around raytracing/plunge_lightcurve.py (unchanged).
    python3 tidal_ads/raytracing/plunge_thermal.py trace thermal <chi> 20 --N 400 --nproc P     (screen, as paper fig:plunge)
    python3 tidal_ads/raytracing/plunge_thermal.py ring  thermal <chi> 20 --nproc P             (720 x 240 ring screen)
    python3 tidal_ads/raytracing/plunge_thermal.py trace|ring kerr <a> 20 ...                   (Kerr twin, same output dir)
    python3 tidal_ads/raytracing/plunge_thermal.py twin <chi>     (Kerr spin with the thermal shell's prograde ISCO frequency)
Model 'thermal' takes its row from tidal_ads/nonpert/results/thermal_combined.pkl (each row on its own grid, production layout:
GridExterior, isco and the tracer are used unchanged). Output: tidal_ads/results/plunge/ with the production file names
(thermal_chi0.60_i20_N400_fov16.npz, ring_thermal_chi0.600_i20_n720x240.npz, kerr_...). The workers re-run THIS file, so
the patched case() and output directory reach them too.
At chi = 0 the thermal and pure shells coincide (no rotation: no tides, Tolman trivially satisfied): use the production chi = 0
results (Schwarzschild trace, surface at 9M/4)."""
import os, sys, re, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'raytracing'))
import plunge_lightcurve as pl

ROWS = os.environ.get('THERMAL_ROWS') or os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined.pkl')  # THERMAL_ROWS: another row file
OUT = os.path.join(REPO, 'tidal_ads', 'results', 'plunge'); os.makedirs(OUT, exist_ok=True)
_case_prod = pl.case


ALIAS = False                     # True: model 'shell' means the thermal row (to run the production fig/movie scripts unchanged)


def case(model, chi):
    if model == 'shell' and ALIAS: model = 'thermal'
    if model != 'thermal':
        return _case_prod(model, chi)
    import jax.numpy as jnp
    from thin_disk import Equatorial
    from shell_metric import GridExterior
    from isco import isco
    row = min(pickle.load(open(ROWS, 'rb')), key=lambda r: abs(r['chi'] - chi))
    assert abs(row['chi'] - chi) < 1e-4, row['chi']
    Ns, Ny = row['grid'][:2]
    ge = GridExterior.from_row(row, Ns, Ny); st = ge.spacetime(); m = ge.M; c = ge.chi
    rbl = lambda x: 1 + np.sqrt(1 - c * c + (np.asarray(x)**2 - 1) / m**2)
    eq = Equatorial(st, lambda x: jnp.array([0.0, x, 0.0, 0.0]), length=1 / m, rbl=rbl)
    e = isco(ge)['pro']; assert e['kind'] == 'isco', e
    return dict(st=st, eq=eq, x_isco=e['x'], x_end=float(ge.shell_x(jnp.array(0.0))), unit=m, rbl=rbl, chi=c, isco=e)


def install(alias=False):
    global ALIAS
    ALIAS = alias; pl.case = case; pl.OUT = OUT; pl.__file__ = os.path.abspath(__file__)
    if alias:                     # production scripts build file names from 'shell': link them to the thermal files
        for f in os.listdir(OUT):
            if f.startswith(('thermal_', 'ring_thermal_')) and f.endswith('.npz') and not re.search(r'_\d+\.(in|out)\.npz$', f):
                dst = os.path.join(OUT, f.replace('thermal_', 'shell_', 1))
                if not os.path.lexists(dst): os.symlink(f, dst)


def twin(chi):
    """Kerr spin whose prograde ISCO has the shell's orbital frequency M Omega (Omega_K = 1/(r^1.5 + a) at the Kerr ISCO)"""
    from scipy.optimize import brentq
    from isco import kerr_isco
    C = case('thermal', chi); tr = pl.trajectory(C, delta=0.01, n_orbits=1.0)
    MOm = float(tr['Om']) * C['unit']                     # Omega per chart time -> M Omega
    f = lambda a: 1.0 / (kerr_isco(a)['r_bl']**1.5 + a) - MOm
    a = brentq(f, 0.0, 0.999)
    print(f"thermal chi = {chi}: ISCO r = {float(C['rbl'](C['x_isco'])):.5f}, M Omega_ISCO = {MOm:.6f} -> Kerr twin a* = {a:.4f} "
          f"(Kerr at a* = chi: M Omega = {1/(kerr_isco(chi)['r_bl']**1.5 + chi):.6f})")
    return a


if __name__ == '__main__':
    install()
    if '--worker' in sys.argv:
        pl.worker(); sys.exit()
    if '--ringworker' in sys.argv:
        pl.ring_worker(); sys.exit()
    cmd = pl.positional()[0]
    if cmd == 'trace': pl.run_trace()
    elif cmd == 'ring': pl.run_ring()
    elif cmd == 'twin': twin(float(pl.positional()[1]))
