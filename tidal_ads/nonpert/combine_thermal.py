"""One thermal family from the chi runs and the lapse (extremal) runs, for figures.
    python3 combine_thermal.py [tol=1e-3]   -> results/thermal_combined.pkl (+ .txt summary)
Rows: the chi family family_thermal_56_32_25 (chi <= 0.95), then every limit_thermal_<Ns>_<Ny>_<Nu> row with chi > 0.95 that
still satisfies the thermal conditions at the nodes (tolman_flat < tol, OmL_flat < tol, aniso < tol); where several
resolutions cover a spin, the one with the largest Ny is kept. Each row carries 'grid' = (Ns, Ny, Nu), 'U' in the PRODUCTION
layout of BlackShell(Ns, Ny) (exact exterior; reference amplitudes zeroed, as export_rows.py), 'U_thermal', and T, W on its
y grid. Exterior-only figure scripts must build GridExterior / BlackShell with row['grid'][:2] per row."""
import os, sys, glob, re, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax.numpy as jnp
from system_thermal import ThermalShell
from system import BlackShell

tol = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3
RES = os.path.join(HERE, 'results')
_cache = {}
def shells(g):
    if g not in _cache:
        _cache[g] = (ThermalShell(Ns=g[0], Ny=g[1], Nu=g[2], matter='thermal'), BlackShell(Ns=g[0], Ny=g[1]))
    return _cache[g]

def convert(r, g):
    th, pr = shells(g); d = th.unpack(jnp.array(r['U']))
    dp = {k: d[k] for k in ('nu', 'om', 'X', 'R', 'DA', 'S', 'DF', 'c')}; dp['cl'] = jnp.zeros(len(pr.ls))
    r2 = dict(r); r2['grid'] = g; r2['U_thermal'] = np.array(r['U']); r2['U'] = np.array(pr.pack(dp))
    r2['T'] = np.array(d['T']); r2['W'] = np.array(d['W']); return r2

rows = [convert(r, (56, 32, 25)) for r in pickle.load(open(os.path.join(RES, 'family_thermal_56_32_25.pkl'), 'rb'))]
best = {}
for f in glob.glob(os.path.join(RES, 'limit_thermal_*_*_*.pkl')):
    g = tuple(int(v) for v in re.search(r'limit_thermal_(\d+)_(\d+)_(\d+)\.pkl', f).groups())
    for r in pickle.load(open(f, 'rb'))[2:]:
        if r['chi'] <= 0.95 + 1e-9: continue
        if not (r.get('tolman_flat', 1) < tol and r.get('OmL_flat', 1) < tol and r.get('aniso', 1) < tol): continue
        key = round(float(r['chi']), 4)
        if key not in best or g[1] > best[key][0][1]: best[key] = (g, r)
for key in sorted(best):
    g, r = best[key]; rows.append(convert(r, g))
rows.sort(key=lambda r: r['chi'])
pickle.dump(rows, open(os.path.join(RES, 'thermal_combined.pkl'), 'wb'))
keys = ['chi', 'N_eq', 'N_pole', 'M2_ratio', 'J3_ratio', 'M4_ratio', 'smarr', 'Ceq', 'Cpol', 'Area', 'M']
with open(os.path.join(RES, 'thermal_combined.txt'), 'w') as fh:
    fh.write(' '.join(keys + ['Ns', 'Ny', 'Nu']) + '\n')
    for r in rows: fh.write(' '.join(f"{float(r[k]):.10g}" for k in keys) + ' ' + ' '.join(str(v) for v in r['grid']) + '\n')
lim = [r for r in rows if r['chi'] > 0.95]
print(f"{len(rows)} rows; chi > 0.95: {len(lim)} rows", (f"up to chi = {lim[-1]['chi']:.6f} (N_eq = {lim[-1]['N_eq']:.5f}, grid {lim[-1]['grid']})" if lim else ''))
