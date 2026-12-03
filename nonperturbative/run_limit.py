"""Toward the extremal limit: python3 run_limit.py Ns Ny [N_end=0.003] [tmax_seconds=21600]
chi stage to 0.95, then continuation in ln N_eq. Checkpoints (resume automatically):
results/limit_<Ns>_<Ny>_stage1.pkl, results/limit_<Ns>_<Ny>.pkl (rows); log on stdout.
Typical ladder: (64,32), (72,36), (80,40), (88,44), see ladder.sh."""
import sys, os, pickle, jax.numpy as jnp
from continuation import chi_stage, lapse_stage
Ns, Ny = int(sys.argv[1]), int(sys.argv[2]); Nend = float(sys.argv[3]) if len(sys.argv) > 3 else 0.003
tmax = float(sys.argv[4]) if len(sys.argv) > 4 else 21600
os.makedirs('results', exist_ok=True); f1, f2 = f"results/limit_{Ns}_{Ny}_stage1.pkl", f"results/limit_{Ns}_{Ny}.pkl"
log = lambda s: print(s, flush=True)
if os.path.exists(f2):
    rows = pickle.load(open(f2, 'rb')); last = rows[-1]; U = jnp.array(last['U']); a = jnp.array(last['a']); b = last['beta']
    log(f"resuming lapse stage at N_eq={last['N_eq']:.5f}")
else:
    sh, U, a, b, _ = chi_stage(Ns, Ny, chi_end=0.95, checkpoint=f1, log=log); rows = []
lapse_stage(Ns, Ny, U, a, b, Nend, rows, checkpoint=f2, tmax=tmax, log=log)
