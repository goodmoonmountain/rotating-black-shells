"""Re-solve one stored limit row on a different grid (one-at-a-time resolution study near extremality).
    python3 resolve_test.py SRC_Ns SRC_Ny SRC_Nu N_eq  Ns Ny Nu K [ymap_alpha=0]
The row of results/limit_thermal_<SRC>.pkl nearest to N_eq is interpolated spectrally onto ThermalShell(Ns, Ny, Nu, K)
(same beta, same N_eq) and Newton-solved there. Prints residual, cleanliness (max anisotropy, Tolman / Omega_L flatness at the
nodes) and invariants. Writes nothing."""
import os, sys, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax.numpy as jnp
from system_thermal import ThermalShell
import extremal_tools as et
import observables as ob

a = sys.argv[1:]; src_g = tuple(int(v) for v in a[0:3]); Nt = float(a[3]); Ns, Ny, Nu, K = (int(v) for v in a[4:8])
alpha = float(a[8]) if len(a) > 8 else 0.0
rows = pickle.load(open(os.path.join(HERE, 'results', 'limit_thermal_%d_%d_%d.pkl' % src_g), 'rb'))
r = min(rows[2:], key=lambda r: abs(np.log(r['N_eq'] / Nt)))
t0 = time.time()
src = ThermalShell(Ns=src_g[0], Ny=src_g[1], Nu=src_g[2], matter='thermal', mode='N')
kw = dict(ymap_alpha=alpha) if alpha else {}
dst = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, K=K, matter='thermal', mode='N', **kw)
src.set_beta(r['beta']); dst.set_beta(r['beta'])
U0 = et.regrid(r['U'], src, dst); par = (float(r['param']), jnp.array(r['a']), float(r['beta']))
print(f"src {src_g} K={src.K} chi={r['chi']:.6f} N_eq={r['N_eq']:.5f} aniso={r['aniso']:.2e}  -> dst {Ns}x{Ny}x{Nu} K={K} alpha={alpha}")
print(f"  |F| of interpolated start: {float(jnp.max(jnp.abs(dst._res(jnp.array(U0), par)))):.2e}  ({time.time()-t0:.0f}s)", flush=True)
U, ok = dst.newton(jnp.array(U0), par, maxit=30, verbose=True)
inv = ob.invariants(dst, U); m = et.node_profiles(dst, U)
th, om = m['tolman'], m['OmL']
print(f"  ok={ok}  chi={inv['chi']:.8f} M2r={inv['M2_ratio']:.8f} J3r={inv['J3_ratio']:.8f} M4r={inv['M4_ratio']:.8f}")
print(f"  aniso={np.max(np.abs(m['aniso'])):.2e} (y={m['y'][np.argmax(np.abs(m['aniso']))]:+.3f})  tolman_flat={np.ptp(th)/np.mean(th):.2e}  "
      f"OmL_flat={np.ptp(om)/np.mean(np.abs(om)):.2e}  ({time.time()-t0:.0f}s)")
print("  spectral tails:", {k: f"{v:.0e}" for k, v in et.spectra(dst, U).items()})
