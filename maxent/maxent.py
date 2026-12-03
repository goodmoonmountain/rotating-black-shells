"""Entropy maximization instead of thermal equilibrium.

The question: drop Tolman's law and rigid rotation altogether. Keep only the black-shell construction with a tidal bubble
(free tides T, W in the AdS conformal class) and ask for the configuration of MAXIMUM matter entropy at fixed M and J.
Where does it land?

    python3 maxent.py chi [--grid Ns Ny Nu] [--K K] [--start pure|kick] [--maxit N]

* Variables: the 2K tide coefficients t = (T modes l = 2..2K, W modes 1..K) of ThermalShell(matter='fixed')
  (tidal_ads/nonpert/system_thermal.py, imported, not modified). For every t the junction F(U; t) = 0 is solved at
  fixed chi; the scale is removed by measuring the entropy in units of M.
* Objective: s(t) = X / M^{4/3},  X = int eps^{2/3} u^t sqrt(-h) dy dphi  (S = 3X/(2 alpha) for 2D radiation in local
  equilibrium, T = alpha eps^{1/3}). eps is the rest-frame (Landau) energy density of the whole traceless matter.
  Off equilibrium the matter is anisotropic; in the paper's split only the thermal gas, eps_th = eps - |p_y - p_phi|/3 <= eps,
  carries entropy, so s_gas <= s with equality iff the matter is isotropic. Both are logged; the climb uses the smooth s.
* Start: 'pure' = all tides zero (pure AdS; fields from pure_start.py, no thermal input anywhere);
  'kick' = an arbitrary deformed start (T_2 = -chi^2/2, W_1 = +chi/50), reached from pure AdS by homotopy.
* Climb: damped Newton on grad s = 0. Exact gradient by implicit differentiation, ds/dt = -ds/dU (dF/dU)^{-1} dF/dt
  (JAX autodiff); Hessian by central differences of that gradient, regularized to be negative definite; backtracking
  on s; step capped (trust radius).
* What is NOT given to the climber: Tolman's law, rigid rotation, isotropy. They are only MEASURED along the path:
  spread of eps^{1/3}|xi_L| and of Omega_L over the shell, the anisotropy max|p_y - p_phi|/eps, and M2/M2Kerr.
* Only at the end the landing point is compared with the thermal branch of the same grid
  (tidal_ads/nonpert/results/family_thermal_<grid>.pkl), if present.
Writes results/maxent_chi<chi>_<start>_<grid>_K<K>.{txt,pkl}."""
import os, sys, pickle, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.join(HERE, '..', 'tidal_ads', 'nonpert'); sys.path.insert(0, TA)
import numpy as np, jax, jax.numpy as jnp
from system_thermal import ThermalShell
import entropy

ap = argparse.ArgumentParser()
ap.add_argument('chi', type=float)
ap.add_argument('--grid', type=int, nargs=3, default=[56, 32, 25])
ap.add_argument('--K', type=int, default=None)
ap.add_argument('--start', choices=['pure', 'kick'], default='pure')
ap.add_argument('--maxit', type=int, default=30)
A = ap.parse_args()
Ns, Ny, Nu = A.grid; K = A.K if A.K else max(2, Ny // 4); gtag = f"{Ns}_{Ny}_{Nu}"

rows = pickle.load(open(os.path.join(HERE, 'results', f'pure_{gtag}.pkl'), 'rb'))
row = min(rows, key=lambda q: abs(q['chi'] - A.chi)); chi = float(row['chi'])
fx = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='fixed', K=K)
b = float(row['beta']); fx.set_beta(b); a = jnp.array(row['a'])
tag = f"chi{chi:.4f}_{A.start}_{gtag}_K{K}"
out = open(os.path.join(HERE, 'results', f'maxent_{tag}.txt'), 'w')
def log(m): print(m, flush=True); out.write(m + '\n'); out.flush()
names = [f'T{2*(k+1)}' for k in range(K)] + [f'W{k+1}' for k in range(K)]
par = lambda tt: (chi, a, b, tt[:K], tt[K:])


def s_of_U(U): return entropy.s_of_U(fx, U)
def diagnostics(U): return entropy.diagnostics(fx, U)


s_jit = jax.jit(s_of_U); ds_dU = jax.jit(jax.grad(s_of_U))
dF_dt = jax.jit(jax.jacfwd(lambda tt, U: fx.residual(U, par(tt)), argnums=0))


def solve(U, tt):
    return fx.newton(U, par(tt), maxit=40, floor=1e-10)


def gradient(U, tt):
    dUdt = -jnp.linalg.solve(fx._jac(U, par(tt)), dF_dt(tt, U))
    return np.array(ds_dU(U) @ dUdt)


def hessian(U, tt, g0):
    h = np.maximum(1e-3 * np.abs(np.array(tt)), 1e-5 * max(chi**2, 0.01))
    H = np.zeros((2 * K, 2 * K))
    for k in range(2 * K):
        gp = []
        for sg in (+1, -1):
            t2 = tt.at[k].add(sg * h[k]); U2, ok = solve(U, t2); gp.append(gradient(U2, t2))
        H[:, k] = (gp[0] - gp[1]) / (2 * h[k])
    return 0.5 * (H + H.T)


# ---------------------------------------------------------------- start
t0 = time.time()
U = jnp.array(row['U']); tt = jnp.zeros(2 * K)
U, ok = solve(U, tt); assert ok, "pure-AdS start did not converge"
if A.start == 'kick':
    goal = jnp.zeros(2 * K).at[0].set(-0.5 * chi**2).at[K].set(chi / 50)
    for lam in np.linspace(0, 1, 11)[1:]:
        U, ok = solve(U, lam * goal); assert ok, f"homotopy to the kicked start failed at {lam}"
    tt = goal
log(f"entropy climb at chi = {chi:.4f}, grid {gtag}, K = {K} ({2*K} tide modes), start '{A.start}'")
log("columns: it  s=X/M^(4/3)  s_gas/s  |grad s|/s  step  | tolman spread  rigidity spread  anisotropy | M2/M2K J3/J3K | T2 T4 W1")


def report(it, U, tt, s, g, stepn):
    d = diagnostics(U); t = np.array(tt)
    log(f"{it:3d} {s:.12f} {d['s_gas']/s:.8f} {np.linalg.norm(g)/s:.2e} {stepn:.2e} | {d['tolman']:.2e} {d['rigid']:.2e} "
        f"{d['aniso']:.2e} | {d['M2']:.6f} {d['J3']:.6f} | {t[0]:+.5e} {t[1]:+.5e} {t[K]:+.5e}  ({time.time()-t0:.0f} s)")
    return d


s = float(s_jit(U)); g = gradient(U, tt); path = []
path.append(dict(it=0, s=s, t=np.array(tt), g=g, **report(0, U, tt, s, g, 0.0)))
radius = 0.5 * max(chi**2, 0.05)
for it in range(1, A.maxit + 1):
    H = hessian(U, tt, g) / s
    ev, V = np.linalg.eigh(H)
    evn = -np.maximum(np.abs(ev), 1e-6 * np.max(np.abs(ev)))           # negative definite (ascent direction)
    step = -V @ ((V.T @ (g / s)) / evn)
    if np.linalg.norm(step) > radius: step *= radius / np.linalg.norm(step)
    lam = 1.0
    while True:
        t2 = tt + lam * jnp.array(step); U2, ok = solve(U, t2)
        s2 = float(s_jit(U2)) if ok else -np.inf
        if ok and s2 >= s - 1e-14 * abs(s): break
        lam *= 0.5
        if lam < 1e-4: break
    if lam < 1e-4:
        log(f"line search failed at iteration {it}: stopping"); break
    gain = s2 - s; U, tt, s = U2, t2, s2; g = gradient(U, tt)
    path.append(dict(it=it, s=s, t=np.array(tt), g=g, hess_ev=ev, **report(it, U, tt, s, g, lam * np.linalg.norm(step))))
    if abs(gain) < 1e-13 * s and np.linalg.norm(step) * lam < 1e-7: log("converged (no further gain)"); break
log(f"Hessian eigenvalues (1/s) at the end: {np.array2string(ev, precision=3)}  (all negative: {bool(np.all(ev < 0))})")
log("final tides: " + ', '.join(f'{n} {v:+.6e}' for n, v in zip(names, np.array(tt))))

# ---------------------------------------------------------------- only now: compare with the thermal branch
th_file = os.path.join(TA, 'results', f'family_thermal_{gtag}.pkl')
cmp = None
if os.path.exists(th_file):
    th_rows = pickle.load(open(th_file, 'rb')); tr = min(th_rows, key=lambda q: abs(q['chi'] - chi))
    if abs(tr['chi'] - chi) < 1e-6 and len(tr['tm']) == K:
        tth = np.concatenate([tr['tm'], tr['wm']]); d = path[-1]
        cmp = dict(t_thermal=tth, M2=tr['M2_ratio'], J3=tr['J3_ratio'])
        log(f"thermal branch ({os.path.basename(th_file)}, same grid and K), for comparison only:")
        log("   tides max-entropy minus thermal: " + ', '.join(f'{n} {v:+.2e}' for n, v in zip(names, np.array(tt) - tth)))
        log(f"   M2/M2K {d['M2']:.8f} vs {tr['M2_ratio']:.8f};  J3/J3K {d['J3']:.8f} vs {tr['J3_ratio']:.8f}")
    else:
        log("thermal branch: no row with the same chi and K on this grid")
pickle.dump(dict(chi=chi, grid=(Ns, Ny, Nu), K=K, start=A.start, path=path, U=np.array(U), tides=np.array(tt), thermal=cmp),
            open(os.path.join(HERE, 'results', f'maxent_{tag}.pkl'), 'wb'))
log(f"done ({time.time()-t0:.0f} s)")
out.close()
