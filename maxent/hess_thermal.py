"""Is the thermal shell a local maximum of the entropy at high spin?  Gradient and Hessian of s ON a clean thermal row.

    python3 hess_thermal.py CHI [--src thermal_combined_fine.pkl] [--m 8] [--time]
        -> results/hess_thermal_chi<CHI>_<grid>_m<m>.{txt,pkl}

maxent_branch.py (56x32x25, K = 8) showed that the thermal shell is a strict local maximum of the matter entropy at every spin
up to 0.95, the last spin where that grid is clean. Above 0.95 the clean thermal rows live on finer grids (80x56x33 with K = 14
to ~0.99, 80x112x71 with K = 34 to 0.99897; tidal_ads/nonpert/results/thermal_combined_fine.pkl). Here we take such a row AS IS:
* the junction problem of ThermalShell(matter='fixed') on the row's own grid and K, at fixed chi, with the tides held at their
  thermal values (the row's fields, repacked, are re-solved by Newton; the residual before re-solving is logged);
* s = X / M^{4/3} (entropy.py, same as maxent.py); its exact gradient in all 2K tide coefficients by implicit differentiation
  (the first variation: it must vanish at a thermal point, up to the grid's accuracy);
* the Hessian of s by central differences of that gradient in the m lowest T modes and the m lowest W modes (default m = 8,
  the 16 modes of the earlier runs; higher modes held at their thermal values), and its eigenvalues. All negative = strict local
  maximum within those modes. The high modes have large negative curvature (at chi = 0.7 the 16 eigenvalues run from -0.15 to
  -193, the softest direction being mostly T2 and T4), so the softest direction lives in the low modes.
* --time: one solve and one gradient only, with timings (to estimate the cost of the Hessian).
"""
import os, sys, time, pickle, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.join(HERE, '..', 'tidal_ads', 'nonpert'); sys.path.insert(0, TA)
import numpy as np, jax, jax.numpy as jnp
from system_thermal import ThermalShell
import entropy

ap = argparse.ArgumentParser()
ap.add_argument('chi', type=float); ap.add_argument('--src', default='thermal_combined_fine.pkl')
ap.add_argument('--m', type=int, default=0, help='Hessian in the m lowest T and W modes (0 = all K)'); ap.add_argument('--time', action='store_true')
ap.add_argument('--grid', type=int, nargs=3, default=None, help='grid of rows without a grid key (limit_thermal_<grid>.pkl)')
ap.add_argument('--modes', type=int, nargs=2, default=None, metavar=('MT', 'MW'),
                help='Hessian in the MT lowest T and MW lowest W modes instead of m and m (29 Nov 2026)')
ap.add_argument('--hT', type=float, default=None, help='absolute finite-difference step for the T modes (default: the old rule '
                'max(1e-3|t|, 1e-5 chi^2), which gives ~1e-5 for the small modes and lets solve noise into the soft T block)')
ap.add_argument('--hW', type=float, default=None, help='absolute finite-difference step for the W modes (default: old rule)')
ap.add_argument('--floor', type=float, default=1e-6, help='Newton round-off floor, relative (1e-6 = what the fine runs used)')
A = ap.parse_args()
rows = pickle.load(open(A.src if os.path.exists(A.src) else os.path.join(TA, 'results', A.src), 'rb'))
r = min(rows, key=lambda q: abs(q['chi'] - A.chi)); chi = float(r['chi']); Ns, Ny, Nu = (int(v) for v in (r['grid'] if 'grid' in r else A.grid))
th = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='thermal')
K = int(r['K']) if r.get('K') else len(r['tm'])
th = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='thermal', K=K); fx = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='fixed', K=K)
b = float(r['beta']); th.set_beta(b); fx.set_beta(b); apair = jnp.array(r['a'])
d = th.unpack(jnp.array(r['U_thermal'] if 'U_thermal' in r else r['U'])); assert len(d['tm']) == K
t0 = jnp.concatenate([jnp.array(d['tm']), jnp.array(d['wm'])])
par = lambda tt: (chi, apair, b, tt[:K], tt[K:])
if A.m <= 0 or A.m > K: A.m = K
U = fx.pack({k: d[k] for k in fx.keys})
MT, MW = A.modes if A.modes else (A.m, A.m)
tag = f"chi{chi:.6f}_{Ns}_{Ny}_{Nu}_m{A.m}" if not A.modes else f"chi{chi:.6f}_{Ns}_{Ny}_{Nu}_T{MT}W{MW}"
tag += (f"_hT{A.hT:g}" if A.hT else '') + (f"_hW{A.hW:g}" if A.hW else '') + ('_time' if A.time else '')
out = open(os.path.join(HERE, 'results', f'hess_thermal_{tag}.txt'), 'w')
def log(m): print(m, flush=True); out.write(m + '\n'); out.flush()
T0 = time.time()
log(f"thermal row chi {chi:.6f} from {A.src}, grid {Ns}x{Ny}x{Nu}, K {K} ({2*K} tide modes), N_eq {r['N_eq']:.4f}, beta {b:.4f}")
F0 = float(jnp.max(jnp.abs(fx._res(U, par(t0)))))
U, ok = fx.newton(U, par(t0), maxit=40, floor=A.floor); assert ok, 'the thermal row does not re-solve in matter=fixed'
F1 = float(jnp.max(jnp.abs(fx._res(U, par(t0)))))
log(f"junction residual of the repacked row {F0:.1e}, after Newton {F1:.1e}  ({time.time() - T0:.0f} s incl. compile)")

s_of = jax.jit(lambda U: entropy.s_of_U(fx, U)); ds_dU = jax.jit(jax.grad(lambda U: entropy.s_of_U(fx, U)))
dF_dt = jax.jit(jax.jacfwd(lambda tt, U: fx.residual(U, par(tt)), argnums=0))
def grad(U, tt):
    return np.array(ds_dU(U) @ (-jnp.linalg.solve(fx._jac(U, par(tt)), dF_dt(tt, U))))
s0 = float(s_of(U)); t1 = time.time(); g0 = grad(U, t0); tg = time.time() - t1
dg = entropy.diagnostics(fx, U)
log(f"s {s0:.12f}  s_gas/s {dg['s_gas'] / s0:.8f}  anisotropy {dg['aniso']:.1e}  tolman spread {dg['tolman']:.1e}  "
    f"rigidity spread {dg['rigid']:.1e}")
lo = np.r_[0:4, K:K + 4]
log(f"first variation |grad s|/s = {np.linalg.norm(g0) / s0:.2e} (all {2*K} modes; largest component "
    f"{np.max(np.abs(g0)) / s0:.2e}); in the 4 lowest T and W modes max {np.max(np.abs(g0[lo])) / s0:.2e}  ({tg:.0f} s per gradient)")
gn = [f'T{2*(k+1)}' for k in range(K)] + [f'W{k+1}' for k in range(K)]
log("gradient components / s (T modes, then W modes):")
log('  T: ' + ' '.join(f'{v:+.1e}' for v in g0[:K] / s0)); log('  W: ' + ' '.join(f'{v:+.1e}' for v in g0[K:] / s0))
log('  thermal tides T: ' + ' '.join(f'{v:+.1e}' for v in np.array(t0[:K])))
if A.time:
    t1 = time.time(); U2, ok = fx.newton(U, par(t0.at[0].add(1e-4)), maxit=40, floor=A.floor)
    log(f"one perturbed re-solve: {time.time() - t1:.0f} s (ok {ok}); Hessian in {2*A.m} modes ~ {2*2*A.m} x (solve + gradient)")
    sys.exit()

idx = list(range(MT)) + list(range(K, K + MW)); names = [f'T{2*(k+1)}' for k in range(MT)] + [f'W{k+1}' for k in range(MW)]
h = np.maximum(1e-3 * np.abs(np.array(t0)), 1e-5 * max(chi**2, 0.01))
if A.hT: h[:K] = A.hT
if A.hW: h[K:] = A.hW
log('  thermal tides W: ' + ' '.join(f'{v:+.1e}' for v in np.array(t0[K:])))
log('finite-difference steps: ' + ' '.join(f'{n} {h[k]:.1e}' for n, k in zip(names, idx)))
H = np.zeros((len(idx), len(idx)))
for j, k in enumerate(idx):
    gp = []
    for sg in (1, -1):
        t2 = t0.at[k].add(sg * h[k]); U2, ok = fx.newton(U, par(t2), maxit=40, floor=A.floor); assert ok, f'probe {k} failed'
        gp.append(grad(U2, t2)[idx])
    H[:, j] = (gp[0] - gp[1]) / (2 * h[k])
    log(f"  column {j + 1}/{len(idx)} {names[j]:>4} done ({time.time() - T0:.0f} s)")
asym = np.max(np.abs(H - H.T)) / np.max(np.abs(H)); asymT = np.max(np.abs(H[:MT, :MT] - H[:MT, :MT].T)) / s0
H = 0.5 * (H + H.T) / s0
log(f'largest asymmetry inside the T block (absolute, /s): {asymT:.2e}  (noise level of the soft eigenvalues)')
ev, V = np.linalg.eigh(H); ev, V = ev[::-1], V[:, ::-1]
top = V[:, 0]; comp = ', '.join(f'{names[i]} {top[i]:+.2f}' for i in np.argsort(-np.abs(top))[:4])
log(f"Hessian of s/s in {len(idx)} modes (asymmetry {asym:.1e}); eigenvalues, least negative first:")
log('  ' + np.array2string(ev, precision=4, max_line_width=120))
log(f"strict local maximum in these modes: {bool(np.all(ev < 0))};  softest direction: {comp}")
# restricted to the m' lowest T and W modes: the top modes of a grid are not resolved (their first variation, zero in theory,
# grows to O(1) near chi ~ 0.98 on 80x56x33), so the meaningful number is the largest eigenvalue in the resolved low modes,
# checked to be stable as m' grows (24 Nov 2026)
for mm in range(2, MT + 1):
    sub = list(range(mm)); log(f"restricted to T2..T{2*mm}: largest eigenvalue {np.linalg.eigvalsh(H[np.ix_(sub, sub)]).max():+.5f}")
for mm in range(1, MW + 1):
    sub = list(range(MT)) + list(range(MT, MT + mm))
    log(f"all T modes + W1..W{mm}: largest eigenvalue {np.linalg.eigvalsh(H[np.ix_(sub, sub)]).max():+.5f}")
log("Hessian of s/s (symmetrised):"); [log('  ' + ' '.join(f'{v:+.2e}' for v in row)) for row in H]
log(f"done ({time.time() - T0:.0f} s)")
pickle.dump(dict(chi=chi, grid=(Ns, Ny, Nu), K=K, m=A.m, modes=(MT, MW), h=h[idx], s=s0, grad=g0, H=H, ev=ev, V=V, names=names, asym=asym,
                 diag=dg, src=A.src), open(os.path.join(HERE, 'results', f'hess_thermal_{tag}.pkl'), 'wb'))
out.close()
