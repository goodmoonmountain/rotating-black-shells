"""Thermal branch toward extremality on fine grids, seeded from a stored limit row (spectral regrid), with explicit K.
    python3 run_limit_fine.py SRC_Ns SRC_Ny SRC_Nu N_start  Ns Ny Nu K  [N_end=0.014] [tmax_s=28800]
Why: near N_eq ~ 0.03 the thermal conditions fail at the nodes unless Ny, K (Tolman imposed up to l = 2K) AND Nu (the interior
reference lapse in u) are raised together (diag_extremal.py, resolve_test.py). Same continuation in ln N_eq as
run_limit_thermal.py (copied, with K and the seed as arguments). The two source rows nearest N_start (and the next one) are
regridded and re-solved at their own N_eq to start the secant predictor.
Writes results/limit_fine_<Ns>_<Ny>_<Nu>_K<K>.{pkl,txt}; rows carry U (ThermalShell layout of this grid), beta, grid, K,
tm, wm, C, OL, invariants (chi, N_eq, multipoles, ...) and the cleanliness measures (aniso, tolman_flat, OmL_flat)."""
import os, sys, time, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax.numpy as jnp
from system_thermal import ThermalShell
from newton import update_beta
import observables as ob
import extremal_tools as et
from run_limit_helpers import invariants, matter

a = sys.argv[1:]; src_g = tuple(int(v) for v in a[0:3]); N_start = float(a[3]); Ns, Ny, Nu, K = (int(v) for v in a[4:8])
N_end = float(a[8]) if len(a) > 8 else 0.014
tmax = float(a[9]) if len(a) > 9 else 28800
tag = f"{Ns}_{Ny}_{Nu}_K{K}" + os.environ.get("FINE_SUFFIX", ""); RES = os.path.join(HERE, 'results')
out_pkl = os.path.join(RES, f'limit_fine_{tag}.pkl'); out_txt = os.path.join(RES, f'limit_fine_{tag}.txt')
log = lambda m: print(m, flush=True)
t0 = time.time()
sh = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, K=K, matter='thermal', mode='N')


def record(U, b, apair):
    r = invariants(sh, U); r.update(param=float(r['N_eq']), beta=b, a=np.array(apair), U=np.array(U), grid=(Ns, Ny, Nu), K=K)
    r.update(matter(sh, U)); d = sh.unpack(U)
    r['tm'] = np.array(d['tm']); r['wm'] = np.array(d['wm']); r['C'], r['OL'] = (float(v) for v in d['cc'])
    return r


def show(r, h):
    log(f"N_eq={r['N_eq']:.5f} chi={r['chi']:.7f} M2r={r['M2_ratio']:.8f} J3r={r['J3_ratio']:.8f} M4r={r['M4_ratio']:.8f} "
        f"aniso={r['aniso']:.1e} tolman={r['tolman_flat']:.1e} OmL={r['OmL_flat']:.1e} beta={r['beta']:.2f} h={h:.3f} "
        f"({time.time()-t0:.0f}s)")


if os.path.exists(out_pkl):
    rows = pickle.load(open(out_pkl, 'rb')); log(f"resume from {len(rows)} rows")
else:
    src_rows = pickle.load(open(os.path.join(RES, 'limit_thermal_%d_%d_%d.pkl' % src_g), 'rb'))[2:]
    i = int(np.argmin([abs(np.log(r['N_eq'] / N_start)) for r in src_rows]))
    src = ThermalShell(Ns=src_g[0], Ny=src_g[1], Nu=src_g[2], matter='thermal', mode='N'); rows = []
    for r in src_rows[i:i + 2]:                     # two consecutive rows (N_eq decreasing) for the secant predictor
        src.set_beta(r['beta']); sh.set_beta(r['beta'])
        U0 = et.regrid(r['U'], src, sh); par = (float(r['param']), jnp.array(r['a']), float(r['beta']))
        U, ok = sh.newton(jnp.array(U0), par, maxit=30)
        if not ok: raise SystemExit(f"seed solve failed at N_eq={r['N_eq']}")
        rows.append(record(U, float(r['beta']), r['a'])); show(rows[-1], 0)
        pickle.dump(rows, open(out_pkl, 'wb'))

b = rows[-1]['beta']; sh.set_beta(b); apair = jnp.array(rows[-1]['a']); U = jnp.array(rows[-1]['U'])
lnN = float(np.log(rows[-1]['N_eq'])); Uprev = jnp.array(rows[-2]['U'])
hp = float(np.log(rows[-2]['N_eq']) - lnN)
if rows[-2]['beta'] != b: Uprev = None
slope = (rows[-1]['chi'] - rows[-2]['chi']) / hp
h = min(0.03, hp * 1.3); hmax = 0.04; status = 'done'
# optional: land exactly on given N_eq values (env NEQ_TARGETS = .npy), so another grid's rows can be compared row by row
TGT = np.sort(np.load(os.environ['NEQ_TARGETS']))[::-1] if os.environ.get('NEQ_TARGETS') else None
while np.exp(lnN) > N_end:
    if time.time() - t0 > tmax: status = 'time limit'; break
    U, b, moved = update_beta(sh, U, apair, b, float(np.exp(lnN)), ob.mass(sh, U))
    if moved: Uprev = None
    if TGT is not None:
        nxt = TGT[TGT < np.exp(lnN) * (1 - 1e-9)]
        if len(nxt) == 0: break
        h = min(h, lnN - float(np.log(nxt[0])))
    L = lnN - h; Up = U if Uprev is None else U + (U - Uprev) * (h / hp)
    Un, ok = sh.newton(Up, (float(np.exp(L)), apair, b), maxit=25)
    if ok:
        r0, r1 = invariants(sh, U), invariants(sh, Un)
        rN = (r1['N_pole'] - r0['N_pole']) / (r1['N_eq'] - r0['N_eq']); dc = r1['chi'] - r0['chi']
        if not (0.2 < rN < 5.0) or dc < -3e-4: ok = False
        elif abs(dc - slope * h) > 2.0 * abs(slope * h) + 3e-4: ok = False
    if not ok or not bool(jnp.all(jnp.isfinite(Un))):
        h /= 2
        if h < 1e-4: status = f'stalled at N_eq={np.exp(lnN):.5f}'; break
        continue
    c_old = r0['chi']; Uprev, U, hp, lnN = U, Un, h, L
    r = record(U, b, apair); rows.append(r); slope = (r['chi'] - c_old) / hp
    pickle.dump(rows, open(out_pkl, 'wb')); show(r, h)
    h = min(h * 1.3, hmax)
log(status)
keys = ['chi', 'N_eq', 'N_pole', 'M2_ratio', 'J3_ratio', 'M4_ratio', 'chi_axis', 'Ceq', 'Cpol', 'Area', 'smarr', 'M', 'beta',
        'aniso', 'tolman_flat', 'OmL_flat', 'nec_matter', 'nec_total', 'C', 'OL']
with open(out_txt, 'w') as fh:
    fh.write(' '.join(keys) + '\n')
    for r in rows: fh.write(' '.join(f"{float(r[k]):.12g}" for k in keys) + '\n')
log(f'wrote {out_txt}')
