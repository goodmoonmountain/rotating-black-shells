"""Diagnosis of the thermal rows near extremality: where and why the thermal conditions fail.
    python3 diag_extremal.py Ns Ny Nu N_eq [N_eq ...]     (rows of results/limit_thermal_<Ns>_<Ny>_<Nu>.pkl nearest to N_eq)
Per row: residual max per block, spectral tails of every field, the nodal profiles of anisotropy / Tolman / Omega_L
(where on the shell), and the Legendre spectrum of the Tolman and Omega_L residuals beyond the imposed l <= 2K."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax.numpy as jnp
from system_thermal import ThermalShell
import extremal_tools as et

Ns, Ny, Nu = (int(v) for v in sys.argv[1:4]); targets = [float(v) for v in sys.argv[4:]]
rows = pickle.load(open(os.path.join(HERE, 'results', f'limit_thermal_{Ns}_{Ny}_{Nu}.pkl'), 'rb'))
sh = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='thermal', mode='N')
np.set_printoptions(precision=2, linewidth=200)
for t in targets:
    r = min(rows[2:], key=lambda r: abs(np.log(r['N_eq'] / t)))
    sh.set_beta(r['beta']); U = r['U']
    print(f"\n==== {Ns}x{Ny}x{Nu} K={sh.K}  chi={r['chi']:.5f} N_eq={r['N_eq']:.4f} beta={r['beta']:.2f} M/sig={r['M']:.2f}")
    rb = et.residual_blocks(sh, U, (float(r['param']), jnp.array(r['a']), float(r['beta'])))
    print("residual max per block:", {k: f"{v:.0e}" for k, v in rb.items()})
    print("spectral tails (top 25% of modes / max):", {k: f"{v:.0e}" for k, v in et.spectra(sh, U).items()})
    p = et.node_profiles(sh, U); y = p['y']; half = y >= -1e-12
    j = int(np.argmax(np.abs(p['aniso'])))
    print(f"max |aniso| = {abs(p['aniso'][j]):.1e} at y = {y[j]:+.3f} (theta = {np.degrees(np.arccos(y[j])):.1f} deg)")
    print("  y      :", y[half]); print("  aniso  :", p['aniso'][half])
    th = p['tolman'] / np.mean(p['tolman']) - 1; om = p['OmL'] / np.mean(p['OmL']) - 1
    print("  tolman :", th[half]); print("  Omega_L:", om[half]); print("  eps M  :", (p['eps'] * r['M'])[half])
    lmax = 2 * ((Ny - 2) // 2)
    print(f"  Legendre |coef| of Tolman rel. residual, l = 0..{lmax} (imposed l <= {2*sh.K}):", np.abs(et.legendre_spectrum(y, th, lmax)))
    print(f"  Legendre |coef| of Omega_L rel. residual:", np.abs(et.legendre_spectrum(y, om, lmax)))
    print(f"  Legendre |coef| of anisotropy:", np.abs(et.legendre_spectrum(y, p['aniso'], lmax)))
    d = sh.unpack(jnp.array(U)); print("  tide coefficients tm:", np.abs(np.array(d['tm']))); print("  wm:", np.abs(np.array(d['wm'])))
