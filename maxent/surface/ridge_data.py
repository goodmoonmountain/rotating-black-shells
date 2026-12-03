"""Data for the 'entropy ridge' figure: the true entropy along the straight line in tide space from pure AdS
(all tides zero) through the entropy maximum of each spin and beyond, tides = lam * t_max(chi), lam in [0, 1.3].

    python3 ridge_data.py WORKER NWORKERS        (rows of results/branch_56_32_25_K8.pkl with index % NWORKERS == WORKER)

For every lam the junction is re-solved (continuation in lam from the maximum, lam = 1, down to 0 and up to 1.3) and we
record s = X/M^{4/3} and the measured equilibrium spreads (Tolman, rigidity, anisotropy). Nothing is imposed.
Writes surface/data/line_chi<chi>.npz."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); MX = os.path.join(HERE, '..')
sys.path.insert(0, MX); sys.path.insert(0, os.path.join(MX, '..', 'tidal_ads', 'nonpert'))
import numpy as np, jax, jax.numpy as jnp
from system_thermal import ThermalShell
import entropy

w, nw = int(sys.argv[1]), int(sys.argv[2])
rows = pickle.load(open(os.path.join(MX, 'results', 'branch_56_32_25_K8.pkl'), 'rb'))
K = 8; fx = ThermalShell(Ns=56, Ny=32, Nu=25, matter='fixed', K=K); a = jnp.array([1.0, 1.6])
os.makedirs(os.path.join(HERE, 'data'), exist_ok=True)
LAM = np.round(np.arange(0.0, 1.3001, 0.05), 4)

for i, r in enumerate(rows):
    c = float(r['chi'])
    out = os.path.join(HERE, 'data', f'line_chi{c:.4f}.npz')
    if i % nw != w or c == 0.0 or os.path.exists(out): continue
    b = float(r['beta']); fx.set_beta(b)
    s_jit = jax.jit(lambda U: entropy.s_of_U(fx, U))          # traced after set_beta: uses this row's radial grid
    tmax = jnp.array(r['tides']); res = {}
    for seq in (LAM[LAM <= 1.0][::-1], LAM[LAM >= 1.0]):       # from the maximum outward, both ways
        U = jnp.array(r['U'])
        for lam in seq:
            tt = lam * tmax
            U2, ok = fx.newton(U, (c, a, b, tt[:K], tt[K:]), maxit=40, floor=1e-10)
            if not ok: print(f"chi {c}: no convergence at lam {lam}", flush=True); break
            U = U2; d = entropy.diagnostics(fx, U)
            res[float(lam)] = (float(s_jit(U)), d['s_gas'], d['tolman'], d['rigid'], d['aniso'])
    lam = np.array(sorted(res)); v = np.array([res[l] for l in lam])
    np.savez(out, chi=c, lam=lam, T2max=float(tmax[0]), tides=np.array(tmax), s=v[:, 0], s_gas=v[:, 1], tolman=v[:, 2],
             rigid=v[:, 3], aniso=v[:, 4])
    print(f"chi {c:.4f}: {len(lam)} points, s(0) = {v[0, 0]:.8f}, s(1) = {res[1.0][0]:.8f}", flush=True)
