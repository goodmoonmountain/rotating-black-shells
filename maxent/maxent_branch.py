"""The branch of entropy maxima, built from the static shell with no knowledge of the thermal branch.

    python3 maxent_branch.py Ns Ny Nu [--K K] [--chis c1 c2 ...] [--tmax SECONDS] [--floor F] [--hmin H]

Construction (nothing else is imposed):
* Junction problem of ThermalShell(matter='fixed') (tidal_ads/nonpert/system_thermal.py, imported, not modified):
  vacuum exterior, regular vacuum reference ("flat with tides"), h_ext = h_ref, h_ext in the AdS conformal class of the
  tides T, W, tr K_ext = tr K_ref (traceless matter), J/M^2 = chi. The tides (2K Legendre coefficients) are left free.
* At chi = 0 we start from the static shell (tides zero). At every chi the tides are fixed by maximizing the matter entropy
  s = X/M^{4/3}, X = int eps^{2/3} u^t sqrt(-h) (2D radiation), at fixed chi: damped Newton on grad s = 0, exact gradient
  by implicit differentiation, Hessian by central differences of the gradient.
* Continuation in chi: the start at each new chi is the previous maximum (tides and fields extrapolated linearly). If the
  junction does not converge, the step is halved (intermediate maxima are recorded too).
* Tolman's law, rigid rotation and isotropy are NOT imposed. They are only measured. No thermal file is read here; the
  comparison with the thermal branch is a separate script (compare_branch.py).
* Every recorded spin gets a fresh Hessian; all eigenvalues negative = strict local maximum. If the largest eigenvalue
  approaches zero (relative to the spread), the branch may fold or split there: logged as WARNING.
Writes results/branch_<Ns>_<Ny>_<Nu>_K<K>.{txt,pkl}; the pkl is rewritten after every spin and is the checkpoint (resume)."""
import os, sys, pickle, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.join(HERE, '..', 'tidal_ads', 'nonpert'); sys.path.insert(0, TA)
import numpy as np, jax, jax.numpy as jnp
from system_thermal import ThermalShell
from newton import beta_target
import observables as ob
import entropy

DEFAULT_CHIS = ([0.0] + [round(0.05 * k, 4) for k in range(1, 19)] +
                [0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.992, 0.9942, 0.995, 0.996, 0.997, 0.998, 0.9985,
                 0.999, 0.9993, 0.9995, 0.9997, 0.9998, 0.9999])
ap = argparse.ArgumentParser()
ap.add_argument('grid', type=int, nargs=3)
ap.add_argument('--K', type=int, default=None)
ap.add_argument('--chis', type=float, nargs='+', default=DEFAULT_CHIS)
ap.add_argument('--tmax', type=float, default=1e9)
ap.add_argument('--maxit', type=int, default=25)
ap.add_argument('--floor', type=float, default=1e-10, help='Newton round-off floor (relative to max|U|)')
ap.add_argument('--hmin', type=float, default=1e-5, help='smallest Hessian probe, times max(chi^2, 0.01)')
A = ap.parse_args()
Ns, Ny, Nu = A.grid; K = A.K if A.K else max(2, Ny // 4)
tag = f"{Ns}_{Ny}_{Nu}_K{K}"
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
f_pkl = os.path.join(HERE, 'results', f'branch_{tag}.pkl'); f_txt = os.path.join(HERE, 'results', f'branch_{tag}.txt')
names = [f'T{2*(k+1)}' for k in range(K)] + [f'W{k+1}' for k in range(K)]
t0 = time.time()
out = open(f_txt, 'a')
def log(m): print(m, flush=True); out.write(m + '\n'); out.flush()

fx = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, mode='chi', beta=beta_target(1.0), matter='fixed', K=K)
a = jnp.array([1.0, 1.6])                       # ThermalShell: fixed focal pair (refit is the identity)
par = lambda c, b, tt: (c, a, b, tt[:K], tt[K:])

# entropy.s_of_U reads the radial grid fx.s, fx.Ds (set by fx.set_beta) to get M. jax.jit freezes that grid at trace
# time, so the compiled functions are kept per beta and re-traced when beta moves (bug found 23 Nov: a stale grid made
# the climb maximize the wrong function after the first beta update).
_jits = {}
def _for_beta():
    key = round(fx.beta, 12)
    if key not in _jits:
        f = lambda U: entropy.s_of_U(fx, U)
        _jits[key] = (jax.jit(f), jax.jit(jax.grad(f)))
    return _jits[key]
def s_jit(U): return _for_beta()[0](U)
def ds_dU(U): return _for_beta()[1](U)
dF_dt = jax.jit(jax.jacfwd(lambda tt, U, c, b: fx.residual(U, par(c, b, tt)), argnums=0))


def solve(U, c, b, tt, maxit=40):
    return fx.newton(U, par(c, b, tt), maxit=maxit, floor=A.floor)


def gradient(U, c, b, tt):
    dUdt = -jnp.linalg.solve(fx._jac(U, par(c, b, tt)), dF_dt(tt, U, c, b))
    return np.array(ds_dU(U) @ dUdt)


def hessian(U, c, b, tt):
    h = np.maximum(1e-3 * np.abs(np.array(tt)), A.hmin * max(c**2, 0.01))
    H = np.zeros((2 * K, 2 * K))
    for k in range(2 * K):
        gp = []
        for sg in (+1, -1):
            t2 = tt.at[k].add(sg * h[k]); U2, ok = solve(U, c, b, t2)
            if not ok: raise RuntimeError(f"Hessian probe failed (mode {names[k]})")
            gp.append(gradient(U2, c, b, t2))
        H[:, k] = (gp[0] - gp[1]) / (2 * h[k])
    return 0.5 * (H + H.T)


def update_beta(U, c, b, tt):
    """as nonperturbative/newton.update_beta, but passing the tides: move beta toward beta_target(M) in steps <= 0.05"""
    target = beta_target(ob.mass(fx, U)); moved = False
    while abs(target - b) > 0.03:
        bn = b + float(np.clip(target - b, -0.05, 0.05)); fx.set_beta(bn)
        Un, ok = solve(U, c, bn, tt, maxit=25)
        if not ok: fx.set_beta(b); break
        U, b, moved = Un, bn, True
    return U, b, moved


def climb(U, c, b, tt, H):
    """damped Newton on grad s = 0 at fixed chi; H (Hessian/s) is reused while it gives full steps, else recomputed"""
    s = float(s_jit(U)); g = gradient(U, c, b, tt); fresh = H is None; its = 0
    if H is None: H = hessian(U, c, b, tt) / s
    radius = 0.5 * max(c**2, 0.05)
    while its < A.maxit:
        if np.linalg.norm(g) / s < 1e-11: break
        ev, V = np.linalg.eigh(H)
        evn = -np.maximum(np.abs(ev), 1e-6 * np.max(np.abs(ev)))
        step = -V @ ((V.T @ (g / s)) / evn)
        if np.linalg.norm(step) > radius: step *= radius / np.linalg.norm(step)
        lam = 1.0
        while True:
            t2 = tt + lam * jnp.array(step); U2, ok = solve(U, c, b, t2)
            s2 = float(s_jit(U2)) if ok else -np.inf
            if ok and s2 >= s - 1e-14 * abs(s): break
            lam *= 0.5
            if lam < 1e-4: break
        if lam < 1e-4:
            gain_pred = 0.5 * float(np.dot(g / s, step))       # predicted relative gain of the full Newton step
            if gain_pred < 1e-12:                                # already at the maximum to round-off (s noise ~1e-12)
                log(f"   chi = {c}: at the maximum to round-off (predicted gain {gain_pred:.1e}, |grad s|/s "
                    f"{np.linalg.norm(g) / s:.1e})"); return U, tt, s, g, H, its, True
            if fresh: log(f"   line search failed at chi = {c} (predicted gain {gain_pred:.1e})"); return U, tt, s, g, H, its, False
            H = hessian(U, c, b, tt) / s; fresh = True; continue
        its += 1; gain = s2 - s; U, tt, s = U2, t2, s2; g = gradient(U, c, b, tt)
        if lam < 1 and not fresh: H = hessian(U, c, b, tt) / s; fresh = True
        if abs(gain) < 1e-13 * s and np.linalg.norm(step) * lam < 1e-8: break
    return U, tt, s, g, H, its, its < A.maxit


def record(U, c, b, tt, s, g, H, its):
    d = entropy.diagnostics(fx, U); inv = ob.invariants(fx, U)
    T = np.array(fx._tbasis @ tt[:K])
    ev = np.linalg.eigvalsh(H)
    r = dict(chi=c, beta=b, U=np.array(U), tides=np.array(tt), s=s, grad_rel=float(np.linalg.norm(g) / s), its=its,
             hess_ev=ev, N_eq=inv['N_eq'] * float(np.exp(T[fx.jeq])), N_pole=inv['N_pole'] * float(np.exp(T[0])),
             chi_check=inv['chi'], **d)
    # the spectrum is naturally wide (|ev| ~ 0.1 ... 800: high tide modes are stiff), so warn only near the noise level
    warn = "" if ev.max() < -1e-6 * np.abs(ev).max() else "   WARNING: largest Hessian eigenvalue near zero or positive"
    log(f"{c:.4f} {s:.12f} {d['s_gas']/s:.8f} {r['grad_rel']:.1e} {its:2d} | {d['tolman']:.2e} {d['rigid']:.2e} {d['aniso']:.2e} | "
        f"{d['M2']:.8f} {d['J3']:.8f} {d['M4']:.6f} {r['N_eq']:.5f} | {np.array(tt)[0]:+.6e} {np.array(tt)[1]:+.6e} "
        f"{np.array(tt)[K]:+.6e} | {ev.max():+.2e} {int((ev < 0).sum())}/{2*K} ({time.time()-t0:.0f} s){warn}")
    return r


# ---------------------------------------------------------------- start (or resume)
targets = sorted(set(round(c, 6) for c in A.chis))
if os.path.exists(f_pkl):
    rows = pickle.load(open(f_pkl, 'rb')); r = rows[-1]
    c, b, U, tt = r['chi'], r['beta'], jnp.array(r['U']), jnp.array(r['tides']); fx.set_beta(b)
    H = r['hess_ev_H'] if 'hess_ev_H' in r else None
    prev = (rows[-2]['chi'], jnp.array(rows[-2]['U']), jnp.array(rows[-2]['tides'])) if len(rows) > 1 else None
    log(f"resuming at chi = {c}")
else:
    log(f"branch of entropy maxima from the static shell: grid {Ns}x{Ny}x{Nu}, K = {K} ({2*K} tide modes)")
    log("columns: chi  s=X/M^(4/3)  s_gas/s  |grad s|/s  its | tolman spread  rigidity spread  anisotropy | "
        "M2/M2K J3/J3K M4/M4K N_eq | T2 T4 W1 | max Hessian ev, #negative")
    b = beta_target(1.0); fx.set_beta(b); tt = jnp.zeros(2 * K)
    U = fx.static_guess(); U, ok = solve(U, 0.0, b, tt); assert ok, "static shell did not converge"
    c = 0.0
    U, tt, s, g, H, its, ok = climb(U, c, b, tt, None)
    H = hessian(U, c, b, tt) / s
    rows = [record(U, c, b, tt, s, g, H, its)]; rows[-1]['hess_ev_H'] = H; prev = None
    pickle.dump(rows, open(f_pkl, 'wb'))

step = 0.05
while True:
    nxt = [t for t in targets if t > c + 1e-12]
    if not nxt: log("all targets done"); break
    if time.time() - t0 > A.tmax: log("time limit"); break
    ct = min(nxt[0], round(c + step, 10)) if step < nxt[0] - c else nxt[0]
    # predictor: linear extrapolation in chi of fields and tides from the last two maxima
    if prev is not None:
        w = (ct - c) / (c - prev[0]); Up = U + w * (U - prev[1]); tp = tt + w * (tt - prev[2])
    else:
        Up, tp = U, tt
    Un, ok = solve(Up, ct, b, tp)
    if not ok and prev is not None:
        Un, ok = solve(U, ct, b, tt)                      # fall back on the plain previous maximum
        tp = tt
    if ok:
        try:
            Un, bn, _ = update_beta(Un, ct, b, tp)
            Un, tn, sn, gn, Hn, its, conv = climb(Un, ct, bn, tp, H)
        except RuntimeError as e:
            log(f"   {e}"); conv = False
    if not ok or not conv:
        step = (ct - c) / 2; fx.set_beta(b)
        log(f"   step to chi = {ct} failed ({'junction' if not ok else 'climb'}); halving to {step:.2e}")
        if step < 2e-6: log(f"STOP: continuation cannot pass chi = {c}"); break
        continue
    Hn = hessian(Un, ct, bn, tn) / sn
    prev = (c, U, tt); U, tt, b, H, c = Un, tn, bn, Hn, ct
    rows.append(record(U, c, b, tt, sn, gn, H, its)); rows[-1]['hess_ev_H'] = H
    pickle.dump(rows, open(f_pkl, 'wb'))
    step = max(step * 1.5, 1e-3) if c < 0.9 else max(step, 1e-4)
log(f"final tides at chi = {c}: " + ', '.join(f'{n} {v:+.6e}' for n, v in zip(names, np.array(tt))))
log(f"done ({time.time()-t0:.0f} s)")
out.close()
