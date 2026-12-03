"""Second pass for the contour plane of contour_data.py: walk along b (column by column) instead of along a, to reach points
the first pass (rows along a) could not.

    python3 contour_fill.py CHI WORKER NWORKERS

Same plane and grid as contour_data.py (read from its output files). For each of this worker's a columns
(index % NWORKERS == WORKER): walk along b = 0 from the maximum (a = 1) to the column, then along b both ways from b = 0.
Each walk stops at the first Newton failure. Records s and the measured spreads everywhere it converges.
Writes surface/data/contourfill_chi<chi>_w<W>of<N>.npz (NaN where not reached)."""
import os, sys, glob, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__)); MX = os.path.join(HERE, '..')
sys.path.insert(0, MX); sys.path.insert(0, os.path.join(MX, '..', 'tidal_ads', 'nonpert'))
import numpy as np, jax, jax.numpy as jnp
from system_thermal import ThermalShell
import entropy

chi, w, nw = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
d0 = dict(np.load(sorted(glob.glob(os.path.join(HERE, 'data', f'contour_chi{chi:.4f}_w*of*.npz')))[0]))
A, Bv, e1, e2, n = d0['A'], d0['B'], d0['e1'], d0['e2'], float(d0['tnorm'])
rows = pickle.load(open(os.path.join(MX, 'results', 'branch_56_32_25_K8.pkl'), 'rb'))
r = [q for q in rows if abs(q['chi'] - chi) < 1e-9][0]
K = 8; fx = ThermalShell(Ns=56, Ny=32, Nu=25, matter='fixed', K=K); al = jnp.array([1.0, 1.6])
b_ = float(r['beta']); fx.set_beta(b_)
s_jit = jax.jit(lambda U: entropy.s_of_U(fx, U))
ia1 = int(np.where(np.isclose(A, 1.0))[0][0]); ib0 = int(np.argmin(np.abs(Bv)))
S = np.full((len(Bv), len(A)), np.nan); TOL = S.copy(); RIG = S.copy(); ANI = S.copy()
t0 = time.time(); nsolve = 0


def solve(U, a, b):
    global nsolve
    tt = n * (a * e1 + b * e2); nsolve += 1
    return fx.newton(U, (chi, al, b_, jnp.array(tt[:K]), jnp.array(tt[K:])), maxit=40, floor=1e-10)


def record(i, j, U):
    d = entropy.diagnostics(fx, U)
    S[i, j] = float(s_jit(U)); TOL[i, j] = d['tolman']; RIG[i, j] = d['rigid']; ANI[i, j] = d['aniso']


for j in [j for j in range(len(A)) if j % nw == w]:
    U = jnp.array(r['U']); ok = True
    step = 1 if j > ia1 else -1
    for jj in range(ia1 + step, j + step, step) if j != ia1 else []:
        U, ok = solve(U, A[jj], 0.0)
        if not ok: break
    if not ok: print(f"column a = {A[j]}: b = 0 not reached", flush=True); continue
    record(ib0, j, U); Uc = U
    for seq in (range(ib0 + 1, len(Bv)), range(ib0 - 1, -1, -1)):
        U = Uc
        for i in seq:
            U2, ok = solve(U, A[j], Bv[i])
            if not ok: break
            U = U2; record(i, j, U)
    print(f"column a = {A[j]:.4f} done, {nsolve} solves, {time.time() - t0:.0f} s", flush=True)

out = os.path.join(HERE, 'data', f'contourfill_chi{chi:.4f}_w{w}of{nw}.npz')
np.savez(out, chi=chi, A=A, B=Bv, S=S, tolman=TOL, rigid=RIG, aniso=ANI)
print(f"wrote {out}: {nsolve} solves in {time.time() - t0:.0f} s", flush=True)
