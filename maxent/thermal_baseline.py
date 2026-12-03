"""The same entropy and diagnostics as maxent.py, evaluated ON the thermal branch (tides at their thermal values,
junction re-solved in matter='fixed'), to give the floor of the measured spreads at this grid.
    python3 thermal_baseline.py [Ns Ny Nu]  ->  results/thermal_baseline_<grid>.txt"""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.join(HERE, '..', 'tidal_ads', 'nonpert'); sys.path.insert(0, TA)
import numpy as np, jax.numpy as jnp
from system_thermal import ThermalShell
from entropy import s_of_U, diagnostics

Ns, Ny, Nu = (int(v) for v in sys.argv[1:4]) if len(sys.argv) > 3 else (56, 32, 25); gtag = f"{Ns}_{Ny}_{Nu}"
rows = pickle.load(open(os.path.join(TA, 'results', f'family_thermal_{gtag}.pkl'), 'rb'))
th = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='thermal'); fx = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='fixed')
out = open(os.path.join(HERE, 'results', f'thermal_baseline_{gtag}' + ('_hi' if 'CHIS' in os.environ else '') + '.txt'), 'w')
def log(m): print(m, flush=True); out.write(m + '\n')
log("chi  s  s_gas/s | tolman spread  rigidity spread  anisotropy | M2/M2K J3/J3K   (thermal branch, same diagnostics as maxent.py)")
for chi in [float(v) for v in os.environ.get("CHIS", "0.1 0.3 0.5 0.7 0.9").split()]:   # env CHIS overrides
    r = min(rows, key=lambda q: abs(q['chi'] - chi)); b = float(r['beta']); th.set_beta(b); fx.set_beta(b)
    d = th.unpack(jnp.array(r['U'])); U = fx.pack({k: d[k] for k in fx.keys})
    U, ok = fx.newton(U, (r['chi'], jnp.array(r['a']), b, jnp.array(d['tm']), jnp.array(d['wm'])), maxit=40, floor=1e-10)
    s = float(s_of_U(fx, U)); g = diagnostics(fx, U)
    log(f"{r['chi']:.4f} {s:.12f} {g['s_gas']/s:.8f} | {g['tolman']:.2e} {g['rigid']:.2e} {g['aniso']:.2e} | "
        f"{g['M2']:.8f} {g['J3']:.8f}" + ('' if ok else '  (Newton not converged)'))
out.close()
