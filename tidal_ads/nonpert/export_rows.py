"""Thermal rows in the PRODUCTION row layout, so that exterior-only pipelines (raytracing/shell_metric.GridExterior.from_row,
light rings, ISCOs, areal radii, ergoregion) can read them unchanged.
    python3 export_rows.py [Ns Ny Nu]   -> results/prodlayout_thermal_<Ns>_<Ny>.pkl
The production BlackShell(Ns, Ny) vector holds nu, om, X, R, DA, S, DF, cl, c. The exterior (nu, om, X), the AdS embedding
(R, DA), the reference embedding (S, DF) and the constants (At, Om, B) are copied; the production tidal amplitudes cl are
set to zero (the thermal reference is a grid field, not a harmonic expansion), so anything that rebuilds the REFERENCE from
these rows is meaningless; exterior quantities are exact. Each row also keeps the thermal extras: T, W (on the y grid),
tm, wm, C, OL, and the full thermal U under 'U_thermal'. N_eq / N_pole already carry the tide factor e^T (run_family_thermal)."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax.numpy as jnp
from system_thermal import ThermalShell
from system import BlackShell

Ns, Ny, Nu = (int(v) for v in sys.argv[1:4]) if len(sys.argv) > 3 else (56, 32, 25)
K = int(sys.argv[4]) if len(sys.argv) > 4 else None          # optional: family run with explicit K (file suffix _K<K>), 26 Nov
rows = pickle.load(open(os.path.join(HERE, 'results', f'family_thermal_{Ns}_{Ny}_{Nu}' + (f'_K{K}' if K else '') + '.pkl'), 'rb'))
th = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='thermal', K=K); pr = BlackShell(Ns=Ns, Ny=Ny)
out = []
for r in rows:
    d = th.unpack(jnp.array(r['U']))
    dp = {k: d[k] for k in ('nu', 'om', 'X', 'R', 'DA', 'S', 'DF', 'c')}; dp['cl'] = jnp.zeros(len(pr.ls))
    r2 = dict(r); r2['U_thermal'] = np.array(r['U']); r2['U'] = np.array(pr.pack(dp))
    r2['T'] = np.array(d['T']); r2['W'] = np.array(d['W'])
    out.append(r2)
fn = os.path.join(HERE, 'results', f'prodlayout_thermal_{Ns}_{Ny}.pkl'); pickle.dump(out, open(fn, 'wb'))
# check: the production unpack returns the same exterior
dchk = pr.unpack(jnp.array(out[-1]['U'])); dth = th.unpack(jnp.array(rows[-1]['U']))
print('exterior copy exact:', all(float(jnp.max(jnp.abs(dchk[k] - dth[k]))) == 0 for k in ('nu', 'om', 'X', 'R', 'S')), '->', fn, len(out), 'rows')
