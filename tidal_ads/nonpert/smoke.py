import sys, time, numpy as np, jax.numpy as jnp
sys.path.insert(0, '.')
from system_thermal import ThermalShell
import observables as ob
from newton import beta_target
matter = sys.argv[1] if len(sys.argv) > 1 else 'pure'
Ns, Ny, Nu = 32, 16, 13
sh = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter=matter, beta=beta_target(1.0))
U = sh.static_guess(); a = jnp.array([1.0, 1.6]); b = beta_target(1.0)
F = sh._res(U, (0.0, a, b)); print('n unknowns', sh.n, 'n residuals', F.shape[0], '|F0|', float(jnp.max(jnp.abs(F))))
t = time.time(); U, ok = sh.newton(U, (0.0, a, b), verbose=True); print('chi=0', ok, f'{time.time()-t:.0f}s')
for c in (0.1, 0.2, 0.3, 0.45):
    t = time.time(); U, ok = sh.newton(U, (c, a, b), maxit=25)
    r = ob.invariants(sh, U); d = sh.unpack(U)
    extra = f" C,OL={np.round(np.array(d['cc']),6)} tm={np.round(np.array(d['tm']),5)} wm={np.round(np.array(d['wm']),5)}" if matter == 'thermal' else ''
    print(f"chi={c} ok={ok} M2r={r['M2_ratio']:.6f} J3r={r['J3_ratio']:.5f} M4r={r['M4_ratio']:.4f} Neq={r['N_eq']:.6f}"
          f" max|omF|={float(jnp.max(jnp.abs(d['omF']))):.1e}{extra} ({time.time()-t:.0f}s)", flush=True)
