"""Fill the chi gap between the chi-stage family (<= 0.9) and the limit stage (>= 0.9524).
    python3 gap_fill.py Ns Ny start_file direction   (direction up: from the 0.9 row of family_<Ns>_<Ny>; down: from the
    first row of limit_<Ns>_<Ny>) -> results/gap_<Ns>_<Ny>_<dir>.pkl (rows with U, chi, M, beta, a; resumable)"""
import sys, os, time, pickle, numpy as np, jax.numpy as jnp
from system import BlackShell
import exterior
from newton import refit_basis, update_beta
Ns, Ny, src, dirn = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
tmax = float(sys.argv[5]) if len(sys.argv) > 5 else 240
out = f'results/gap_{Ns}_{Ny}_{dirn}.pkl'
targets = [0.91, 0.92, 0.925, 0.93, 0.935, 0.94, 0.95] if dirn == 'up' else [0.95, 0.94, 0.935, 0.93, 0.925, 0.92, 0.91, 0.90]
sh = BlackShell(Ns=Ns, Ny=Ny, mode='chi')
def mass(U):
    d = sh.unpack(U); _, _, _, nus = exterior.field_equations(sh, d['nu'], d['om'], d['X'])
    return float(-d['X'][sh.jeq] * nus[-1, sh.jeq])
if os.path.exists(out):
    rows = pickle.load(open(out, 'rb'))
else:
    R = pickle.load(open(f'results/{src}', 'rb'))
    r0 = min(R, key=lambda r: abs(r['chi'] - 0.9)) if dirn == 'up' else R[0]
    rows = [dict(U=np.array(r0['U']), chi=float(r0['chi']), M=float(r0['M']), beta=float(r0['beta']), a=np.array(r0['a']), seed=True)]
t0 = time.time()
done = [round(r['chi'], 4) for r in rows]
for c in targets:
    if round(c, 4) in done or (dirn == 'up' and c <= rows[-1]['chi']) or (dirn == 'down' and c >= rows[-1]['chi']): continue
    if time.time() - t0 > tmax: print("time budget reached; rerun to resume"); break
    last = rows[-1]; sh.set_beta(last['beta']); a = jnp.array(last['a']); b = last['beta']; U = jnp.array(last['U'])
    Uprev = jnp.array(rows[-2]['U']) if len(rows) > 1 and rows[-2]['beta'] == b else None
    U, Uprev, a = refit_basis(sh, U, Uprev, a)
    Up = U if Uprev is None else U + (U - Uprev) * (c - last['chi']) / (last['chi'] - rows[-2]['chi'])
    Un, ok = sh.newton(Up, (c, a, b), maxit=25)
    if not ok: print(f"Newton failed at chi={c}"); break
    Un, b, _ = update_beta(sh, Un, a, b, c, mass(Un))
    F = float(jnp.max(jnp.abs(sh._res(Un, (c, a, b)))))
    rows.append(dict(U=np.array(Un), chi=c, M=mass(Un), beta=b, a=np.array(a), res=F))
    pickle.dump(rows, open(out, 'wb'))
    print(f"chi {c:.4f}  M/sig {rows[-1]['M']:.4f}  beta {b:.3f}  |F| {F:.1e}  [{time.time()-t0:.0f}s]", flush=True)
