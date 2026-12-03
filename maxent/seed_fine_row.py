"""A thermal row on a fine grid at a spin where only the 80x56x33 family exists (for resolution checks of hess_thermal.py).

    python3 seed_fine_row.py CHI Ns Ny Nu K      e.g.  0.983529 72 96 61 30
        -> results/fine_row_chi<CHI>_<Ns>_<Ny>_<Nu>_K<K>.pkl  (a one-row list in the layout of limit_fine_*.pkl)

Exactly the seeding of tidal_ads/nonpert/run_limit_fine.py (which started the fine runs at N_eq 0.049, chi 0.9912): the
80x56x33 thermal row nearest CHI (limit_thermal_80_56_33.pkl) is spectrally regridded (extremal_tools.regrid) onto the fine
grid and re-solved by Newton at the same N_eq (mode 'N', matter 'thermal', same beta and focal pair). Nothing is modified in
tidal_ads/; this writes only into maxent/results/.
"""
import os, sys, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); TA = os.path.join(HERE, '..', 'tidal_ads', 'nonpert'); sys.path.insert(0, TA)
import numpy as np, jax.numpy as jnp
from system_thermal import ThermalShell
import extremal_tools as et
from run_limit_helpers import invariants, matter

chi_req = float(sys.argv[1]); Ns, Ny, Nu, K = (int(v) for v in sys.argv[2:6]); src_g = (80, 56, 33)
t0 = time.time()
src_rows = pickle.load(open(os.path.join(TA, 'results', 'limit_thermal_%d_%d_%d.pkl' % src_g), 'rb'))
r = min(src_rows, key=lambda q: abs(q['chi'] - chi_req))
src = ThermalShell(Ns=src_g[0], Ny=src_g[1], Nu=src_g[2], matter='thermal', mode='N')
sh = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, K=K, matter='thermal', mode='N')
src.set_beta(r['beta']); sh.set_beta(r['beta'])
U0 = et.regrid(r['U'], src, sh); par = (float(r['param']), jnp.array(r['a']), float(r['beta']))
U, ok = sh.newton(jnp.array(U0), par, maxit=30)
if not ok: raise SystemExit(f"seed solve failed at N_eq = {r['N_eq']}")
row = invariants(sh, U); row.update(param=float(row['N_eq']), beta=float(r['beta']), a=np.array(r['a']), U=np.array(U),
                                    grid=(Ns, Ny, Nu), K=K)
row.update(matter(sh, U)); d = sh.unpack(U)
row['tm'] = np.array(d['tm']); row['wm'] = np.array(d['wm']); row['C'], row['OL'] = (float(v) for v in d['cc'])
print(f"source 80x56x33: chi {r['chi']:.7f} M2r {r['M2_ratio']:.8f} aniso {r['aniso']:.1e};  fine {Ns}x{Ny}x{Nu} K{K}: "
      f"chi {row['chi']:.7f} M2r {row['M2_ratio']:.8f} aniso {row['aniso']:.1e} tolman {row['tolman_flat']:.1e}  ({time.time()-t0:.0f} s)")
pickle.dump([row], open(os.path.join(HERE, 'results', f"fine_row_chi{chi_req:.6f}_{Ns}_{Ny}_{Nu}_K{K}.pkl"), 'wb'))
