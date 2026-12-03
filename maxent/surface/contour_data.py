"""Data for the contour panels of fig:ridge: the true entropy s = X/M^{4/3} on a 2D plane through tide space at fixed spin.

    python3 contour_data.py CHI WORKER NWORKERS

Plane through pure AdS (origin) and the entropy maximum t* of the branch row at CHI (results/branch_56_32_25_K8.pkl):
    tides = |t*| (a e1 + b e2),  e1 = t*/|t*|,  e2 = softest Hessian eigenvector at t* (stored 'hess_ev_H'), made orthogonal to e1.
a = 0 is pure AdS, (a, b) = (1, 0) the maximum. b range: +-B with the quadratic model's deficit at B equal to 1.5 x the measured
deficit of pure AdS (surface/data/line_chi*.npz). The junction is re-solved at every point (matter='fixed', nothing imposed):
first along b at a = 1 (from the maximum outward), then for this worker's b values (index % NWORKERS == WORKER) along a, both
ways from a = 1. Points where Newton fails are NaN and the walk in that direction stops (edge of the configuration space).
Writes surface/data/contour_chi<chi>_w<W>of<N>.npz."""
import os, sys, pickle, time
HERE = os.path.dirname(os.path.abspath(__file__)); MX = os.path.join(HERE, '..')
sys.path.insert(0, MX); sys.path.insert(0, os.path.join(MX, '..', 'tidal_ads', 'nonpert'))
import numpy as np, jax, jax.numpy as jnp
from system_thermal import ThermalShell
import entropy

chi, w, nw = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rows = pickle.load(open(os.path.join(MX, 'results', 'branch_56_32_25_K8.pkl'), 'rb'))
r = [q for q in rows if abs(q['chi'] - chi) < 1e-9][0]
K = 8; fx = ThermalShell(Ns=56, Ny=32, Nu=25, matter='fixed', K=K); al = jnp.array([1.0, 1.6])
b_ = float(r['beta']); fx.set_beta(b_)
s_jit = jax.jit(lambda U: entropy.s_of_U(fx, U))

t = np.array(r['tides']); n = np.linalg.norm(t); e1 = t / n
H = np.array(r['hess_ev_H']); H = (H + H.T) / 2; wv, V = np.linalg.eigh(H)
e2 = V[:, -1] - (V[:, -1] @ e1) * e1; e2 /= np.linalg.norm(e2)
if e2[np.argmax(np.abs(e2))] < 0: e2 = -e2
q2 = float(e2 @ H @ e2)
dpure = 1 - float(np.load(os.path.join(HERE, 'data', f'line_chi{chi:.4f}.npz'))['s'][0]) / r['s']
B = np.sqrt(3 * dpure / abs(q2)) / n
A = np.round(np.arange(-0.25, 1.5001, 0.0625), 6); Bv = np.linspace(-B, B, 25)
ia1 = int(np.where(np.isclose(A, 1.0))[0][0]); ib0 = 12
S = np.full((len(Bv), len(A)), np.nan); TOL = S.copy(); RIG = S.copy(); ANI = S.copy()
t0 = time.time(); nsolve = 0


def solve(U, a, b):
    global nsolve
    tt = n * (a * e1 + b * e2); nsolve += 1
    U2, ok = fx.newton(U, (chi, al, b_, jnp.array(tt[:K]), jnp.array(tt[K:])), maxit=40, floor=1e-10)
    return U2, ok


def record(i, j, U):
    d = entropy.diagnostics(fx, U)
    S[i, j] = float(s_jit(U)); TOL[i, j] = d['tolman']; RIG[i, j] = d['rigid']; ANI[i, j] = d['aniso']


# 1) along b at a = 1
Ub = {ib0: jnp.array(r['U'])}
for seq in (range(ib0 + 1, len(Bv)), range(ib0 - 1, -1, -1)):
    U = Ub[ib0]
    for i in seq:
        U2, ok = solve(U, 1.0, Bv[i])
        if not ok: break
        U = U2; Ub[i] = U
# 2) this worker's b rows, along a both ways
mine = [i for i in range(len(Bv)) if i % nw == w and i in Ub]
for i in mine:
    record(i, ia1, Ub[i])
    for seq in (range(ia1 + 1, len(A)), range(ia1 - 1, -1, -1)):
        U = Ub[i]
        for j in seq:
            U2, ok = solve(U, A[j], Bv[i])
            if not ok: print(f"b[{i}]={Bv[i]:.4f}: no convergence at a = {A[j]}", flush=True); break
            U = U2; record(i, j, U)
    print(f"row b[{i}] done, {nsolve} solves, {time.time() - t0:.0f} s", flush=True)

out = os.path.join(HERE, 'data', f'contour_chi{chi:.4f}_w{w}of{nw}.npz')
np.savez(out, chi=chi, A=A, B=Bv, S=S, tolman=TOL, rigid=RIG, aniso=ANI, smax=r['s'], tnorm=n, e1=e1, e2=e2, q2=q2,
         hess_ev=wv, rows=np.array(mine))
print(f"wrote {out}: {nsolve} solves in {time.time() - t0:.0f} s", flush=True)
