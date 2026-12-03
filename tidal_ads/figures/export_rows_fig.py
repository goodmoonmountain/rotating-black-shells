"""Copy of tidal_ads/nonpert/export_rows.py whose output goes to tidal_ads/figures/data/ (used for the 48x28 resolution check
of the light-ring / ISCO / areal figures; the 56x32 export already exists in tidal_ads/nonpert/results/).
    python3 tidal_ads/figures/export_rows_fig.py 48 28 21  -> tidal_ads/figures/data/prodlayout_thermal_48_28.pkl"""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); NP = os.path.join(HERE, '..', 'nonpert'); sys.path.insert(0, NP)
import numpy as np, jax.numpy as jnp
from system_thermal import ThermalShell
from system import BlackShell

Ns, Ny, Nu = (int(v) for v in sys.argv[1:4])
rows = pickle.load(open(os.path.join(NP, 'results', f'family_thermal_{Ns}_{Ny}_{Nu}.pkl'), 'rb'))
th = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='thermal'); pr = BlackShell(Ns=Ns, Ny=Ny)
out = []
for r in rows:
    d = th.unpack(jnp.array(r['U']))
    dp = {k: d[k] for k in ('nu', 'om', 'X', 'R', 'DA', 'S', 'DF', 'c')}; dp['cl'] = jnp.zeros(len(pr.ls))
    r2 = dict(r); r2['U_thermal'] = np.array(r['U']); r2['U'] = np.array(pr.pack(dp))
    r2['T'] = np.array(d['T']); r2['W'] = np.array(d['W'])
    out.append(r2)
fn = os.path.join(HERE, 'data', f'prodlayout_thermal_{Ns}_{Ny}.pkl'); pickle.dump(out, open(fn, 'wb'))
dchk = pr.unpack(jnp.array(out[-1]['U'])); dth = th.unpack(jnp.array(rows[-1]['U']))
print('exterior copy exact:', all(float(jnp.max(jnp.abs(dchk[k] - dth[k]))) == 0 for k in ('nu', 'om', 'X', 'R', 'S')), '->', fn, len(out), 'rows')
