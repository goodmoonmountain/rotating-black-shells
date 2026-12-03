"""Can the limb of the shell be seen from infinity? Direct test with light rays launched tangent to the shell.
    python3 tidal_ads/raytracing/grazing_rays.py thermal <chi>[,<chi>...]      (thermal_combined.pkl rows)
    python3 tidal_ads/raytracing/grazing_rays.py pure <chi>[,<chi>...]         (production family/high 56x32 rows; validation)
A point of the limb is seen by a distant observer iff some null geodesic touches the shell there tangentially and reaches
infinity in BOTH directions (to the observer, and back to the sky it came from). paper Sec. VII C: a tangent ray leaves the
shell to second order iff K^out_ll > 0, i.e. the total stress violates the NEC along l (necessary). Whether it then escapes
(and not falls back onto the shell under the photon-orbit barrier) is decided here by integration.
At every interior latitude node y_j (y >= 0; equatorial symmetry) and launch angle a (0 = along the shell's meridian
towards the pole, -90 = prograde azimuthal; 3601 for the K_ll map, NA traced), the null vector l = e_t + cos a e_s + sin a e_phi
(e_t: the zero-angular-momentum observer d_t + w d_phi, w = -g_tphi/g_phiphi, timelike also inside the ergoregion; any unit
timelike e_t gives the same set of tangent null directions, only the angle labels a differ) is launched from x = x_s(y)(1 + 1e-7) forward (p) and
backward (-p) with the production DOP853 tracer (raytracing/integrator.make_tracer; absorption by st.gap, escape at
r_BL-like radius 1000). Status: 1 absorbed, 2 escaped, 3 orbiting (> nstop equatorial crossings), 0 undetermined.
Writes tidal_ads/results/limb/grazing_<branch>_chi<chi>.pkl and prints, per latitude, the number of launch angles whose ray
leaves the shell (first step outward) and escapes both ways. Units M."""
import os, sys, time, pickle, warnings, numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'raytracing'))
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from shell_metric import GridExterior, load_rows
from integrator import make_tracer

NA = 36                                   # launch angles traced per latitude (every 10 deg)
EPS = 1e-7
OUT = os.path.join(REPO, 'tidal_ads', 'results', 'limb'); os.makedirs(OUT, exist_ok=True)


def rays_for(ge, st):
    """initial states (n, 8) for all latitude nodes y >= 0 and NA launch angles, forward and backward"""
    ys = np.cos(np.pi * np.arange(1, NYN) / NYN); ys = ys[ys >= -1e-12]
    al = np.radians(np.arange(NA) * 360.0 / NA - 180.0)
    dxs = jax.grad(lambda y: ge.shell_x(y))
    Y0, P = [], []
    for y in ys:
        xs = float(ge.shell_x(jnp.array(y))) * (1 + EPS); xp = float(dxs(jnp.array(y)))
        X = jnp.array([0.0, xs, y, 0.0]); g = np.asarray(st.metric(X))
        w = -g[0, 3] / g[3, 3]                                                         # ZAMO: timelike also in the ergoregion
        et = np.array([1.0, 0, 0, w]); et /= np.sqrt(-(et @ g @ et))                   # (any timelike e_t gives the same null cone)
        assert np.isfinite(et).all()
        es = np.array([0, xp, 1.0, 0]); es = es + (es @ g @ et) * et; es /= np.sqrt(es @ g @ es)
        ep = np.array([0, 0, 0, 1.0]); ep = ep + (ep @ g @ et) * et; ep = ep - (ep @ g @ es) * es; ep /= np.sqrt(ep @ g @ ep)
        for a in al:
            l = et + np.cos(a) * es + np.sin(a) * ep; p = g @ l
            Y0.append(np.concatenate([np.asarray(X), p])); Y0.append(np.concatenate([np.asarray(X), -p])); P.append((y, a))
    return np.array(Y0), P, ys, al


if __name__ == '__main__':
    branch = sys.argv[1]; chis = [float(v) for v in sys.argv[2].split(',')]
    if branch == 'thermal':
        rows = pickle.load(open(os.environ.get('THERMAL_ROWS') or os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined.pkl'), 'rb'))
    else:
        rows = load_rows('family', 56, 32) + load_rows('high', 56, 32)
    for chi in chis:
        row = min(rows, key=lambda r: abs(r['chi'] - chi)); c = float(row['chi'])
        fp = os.path.join(OUT, f'grazing_{branch}_chi{c:.4f}.pkl')
        if os.path.exists(fp):
            print('skip', fp); continue
        Ns, Ny = (int(v) for v in row['grid'][:2]) if 'grid' in row else (56, 32)
        NYN = Ny
        t0 = time.time(); ge = GridExterior.from_row(row, Ns, Ny); st = ge.spacetime()
        Y0, P, ys, al = rays_for(ge, st)
        trace = make_tracer(st, r_esc=1000.0, nstop=40, max_steps=20000)
        res = {k: [] for k in ('status', 'gapmin', 'steps')}
        for i in range(0, len(Y0), 128):
            o = trace(jnp.array(Y0[i:i + 128]))
            for k in res: res[k].append(np.asarray(o[k]))
            print(f"  rays {i + 128}/{len(Y0)} ({time.time() - t0:.0f} s)", flush=True)
        res = {k: np.concatenate(v) for k, v in res.items()}
        sf, sb = res['status'][0::2].reshape(len(ys), NA), res['status'][1::2].reshape(len(ys), NA)
        both = (sf == 2) & (sb == 2)
        print(f"=== {branch} chi = {c:.4f} ({Ns}x{Ny}), {len(Y0)} rays, {time.time() - t0:.0f} s")
        print("  lat[deg]  fwd escaped  bwd escaped  both  (angles of 'both', deg)   statuses fwd: absorbed/escaped/orbit/undet")
        for j, y in enumerate(ys):
            ang = np.degrees(al[both[j]])
            print(f"  {np.degrees(np.arcsin(y)):6.1f}   {np.sum(sf[j] == 2):4d}        {np.sum(sb[j] == 2):4d}      {both[j].sum():3d}  "
                  f"{(f'{ang.min():+.0f}..{ang.max():+.0f}' if both[j].any() else '-'):>12s}            "
                  f"{np.sum(sf[j] == 1)}/{np.sum(sf[j] == 2)}/{np.sum(sf[j] == 3)}/{np.sum(sf[j] == 0)}")
        pickle.dump(dict(branch=branch, chi=c, grid=(Ns, Ny), lat=np.degrees(np.arcsin(ys)), alpha=np.degrees(al),
                         status_fwd=sf, status_bwd=sb, both=both, gapmin=res['gapmin'], seconds=time.time() - t0), open(fp, 'wb'))
