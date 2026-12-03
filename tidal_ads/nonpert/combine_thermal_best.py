"""Thermal family from the best-resolved, converged solutions (26 Nov 2026), in the layout of combine_thermal.py:
    python3 combine_thermal_best.py   -> results/thermal_combined_best.pkl (chi <= 0.9942, the coverage of thermal_combined.pkl)
                                         results/thermal_combined_fine_best.pkl (to chi = 0.998969, as thermal_combined_fine.pkl)
chi <= 0.95: family_thermal_96_72_57_K18 (converged to rounding, ~4e-12 in R_eq, up to chi 0.93; 2.4e-11 at 0.95).
chi > 0.95: the fine grid 80x112x71 K34 (limit_fine_80_112_71_K34_low.pkl from 0.953, then limit_fine_80_112_71_K34.pkl),
rows clean (aniso, Tolman, Omega_L flatness < 1e-3) on it and on 72x96x61 K30 and converged against it (table_fine.py): up to
chi = 0.998969. Each row: 'grid' (Ns, Ny, Nu), 'K', 'U' in the PRODUCTION layout of BlackShell(Ns, Ny), 'U_thermal', T, W.
Never overwrites the older files; swapping them in is a separate, explicit step."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax.numpy as jnp
from system_thermal import ThermalShell
from system import BlackShell
RES = os.path.join(HERE, 'results')
_c = {}
def convert(r, g, K):
    if (g, K) not in _c: _c[(g, K)] = (ThermalShell(Ns=g[0], Ny=g[1], Nu=g[2], K=K, matter='thermal'), BlackShell(Ns=g[0], Ny=g[1]))
    th, pr = _c[(g, K)]; d = th.unpack(jnp.array(r['U']))
    dp = {k: d[k] for k in ('nu', 'om', 'X', 'R', 'DA', 'S', 'DF', 'c')}; dp['cl'] = jnp.zeros(len(pr.ls))
    r2 = dict(r); r2['grid'] = g; r2['K'] = K; r2['U_thermal'] = np.array(r['U']); r2['U'] = np.array(pr.pack(dp))
    r2['T'] = np.array(d['T']); r2['W'] = np.array(d['W']); return r2

low = [convert(r, (96, 72, 57), 18) for r in pickle.load(open(os.path.join(RES, 'family_thermal_96_72_57_K18.pkl'), 'rb'))]
lo = pickle.load(open(os.path.join(RES, 'limit_fine_80_112_71_K34_low.pkl'), 'rb'))
hi = pickle.load(open(os.path.join(RES, 'limit_fine_80_112_71_K34.pkl'), 'rb'))
fine = [r for r in lo if r['chi'] < hi[0]['chi'] - 1e-6] + hi
fine = [convert(r, (80, 112, 71), 34) for r in fine if r['chi'] <= 0.998969 + 1e-9 and r['chi'] > 0.95 + 1e-9]
assert all(max(r['aniso'], r['tolman_flat'], r['OmL_flat']) < 1e-3 for r in fine)
rows = sorted(low + fine, key=lambda r: r['chi'])
keys = ['chi', 'N_eq', 'N_pole', 'M2_ratio', 'J3_ratio', 'M4_ratio', 'smarr', 'Ceq', 'Cpol', 'Area', 'M']
for name, sel in (('thermal_combined_best', [r for r in rows if r['chi'] <= 0.9942139 + 1e-6]), ('thermal_combined_fine_best', rows)):
    pickle.dump(sel, open(os.path.join(RES, name + '.pkl'), 'wb'))
    with open(os.path.join(RES, name + '.txt'), 'w') as fh:
        fh.write(' '.join(keys + ['Ns', 'Ny', 'Nu', 'K']) + '\n')
        for r in sel: fh.write(' '.join(f"{float(r[k]):.10g}" for k in keys) + ' ' + ' '.join(str(v) for v in r['grid']) + f" {r['K']}\n")
    print(name, len(sel), 'rows, chi', sel[0]['chi'], '..', sel[-1]['chi'])
