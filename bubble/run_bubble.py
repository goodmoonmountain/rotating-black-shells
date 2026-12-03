"""Continuation of the nonlinear bubble in the boundary amplitude: boundary data lambda * (T, W) of a thermal row,
lambda = 0 -> 1, Newton at each step (step halved on failure). Static first (W = 0), then with W.
    python3 run_bubble.py CHI [Nr Nt] [--rot] [--dl 0.1] [--fine] [--ftol 1e-9] [--grow 3] [--resume]
        -> results/bubble_chi<CHI>_<Nr>_<Nt>_<static|rot>.txt (table) + .pkl (U per lambda), both rewritten after every
           accepted step; --resume continues from the last saved lambda
Per step: Newton iterations and |F|; max |xi|^2 (DeTurck vector; must -> 0, else a Ricci soliton, not Einstein);
min N^2 (lapse^2 of the conformally rescaled metric, = 0 at a horizon); max g_tt (> 0: ergoregion, allowed without a horizon);
max C^2 (Weyl invariant, AdS units L = 1); sigma_min of the Jacobian / sigma_max (-> 0 at a fold); spectral tail (largest
|coefficient| among the last two Chebyshev / Fourier modes of any field, relative to the largest).
"""
import os, sys, time, pickle, argparse
import numpy as np, jax.numpy as jnp
from bubble import Bubble
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')

ap = argparse.ArgumentParser()
ap.add_argument('chi'); ap.add_argument('Nr', nargs='?', type=int, default=16); ap.add_argument('Nt', nargs='?', type=int, default=12)
ap.add_argument('--rot', action='store_true'); ap.add_argument('--dl', type=float, default=0.1)
ap.add_argument('--fine', action='store_true', help='boundary data from results/boundary_fine_chi*.npz (rows of thermal_combined_fine.pkl)')
ap.add_argument('--best', action='store_true', help='boundary data from results/boundary_best_chi*.npz (26 Nov: best rows, 96x72x57 K18 / 80x112x71 K34)')
ap.add_argument('--L', type=int, default=None, help='keep boundary modes P_0..P_2L only (default: all in the file)')
ap.add_argument('--ftol', type=float, default=1e-9, help='accept a lambda step when max|F| <= ftol (Newton round-off floor '
                'on 48+ grids is ~5e-10..2e-9; 28 Nov runs use 3e-9)')
ap.add_argument('--grow', type=int, default=3, help='double the step again after a step with <= GROW Newton iterations')
ap.add_argument('--resume', action='store_true', help='continue from the last lambda saved in results/bubble_<tag>.pkl')
a = ap.parse_args()

bd = np.load(os.path.join(RES, f"boundary_{'best_' if a.best else 'fine_' if a.fine else ''}chi{float(a.chi):.4f}.npz"))
cT, cW = bd['cT'], (bd['cW'] if a.rot else 0 * bd['cW'])
if a.L is not None: cT, cW = cT[:a.L + 1], cW[:a.L + 1]
tag = f"chi{float(bd['chi']):.4f}_{a.Nr}_{a.Nt}_{'rot' if a.rot else 'static'}{'_best' if a.best else '_fine' if a.fine else ''}"
b = Bubble(a.Nr, a.Nt, cT=cT, cW=cW)

lines = []
def out(s): print(s, flush=True); lines.append(s)
def save():   # after every accepted step, so a stopped or killed run keeps what it reached
    open(os.path.join(RES, f'bubble_{tag}.txt'), 'w').write('\n'.join(lines) + '\n')
    tmp = os.path.join(RES, f'bubble_{tag}.pkl.tmp')
    pickle.dump(dict(sols=sols, cT=cT, cW=cW, Nr=a.Nr, Nt=a.Nt, chi=float(bd['chi'])), open(tmp, 'wb'))
    os.replace(tmp, os.path.join(RES, f'bubble_{tag}.pkl'))
U = jnp.zeros(b.n); lam, dl, sols = 0.0, a.dl, {}
if a.resume:
    old = pickle.load(open(os.path.join(RES, f'bubble_{tag}.pkl'), 'rb')); sols = old['sols']
    lines += [l for l in open(os.path.join(RES, f'bubble_{tag}.txt')).read().splitlines() if not l.startswith(('reached', 'STOPPED'))]
    lam = max(sols); U = jnp.array(sols[lam])
    out(f"# resumed at lambda = {lam:.4f} (ftol {a.ftol:g}, grow {a.grow}, dl {a.dl})")
else:
    out(f"# bubble {tag}: chi {float(bd['chi']):.6f}, boundary modes {len(cT)}, T(pole) {np.sum(cT):.6f}, W(pole) {np.sum(cW):.3e}, "
        f"unknowns {b.n}, ftol {a.ftol:g}, grow {a.grow}")
    out(f"{'lambda':>8} {'it':>3} {'|F|':>9} {'max xi^2':>9} {'min N^2':>9} {'max gtt':>10} {'max C^2':>10} {'smin/smax':>10} {'tail':>9} {'sec':>6}")
while lam < 1 - 1e-12 and dl > 1e-4:
    lt = min(1.0, lam + dl); t0 = time.time()
    Un, nF, it = b.newton(U, lam=lt, tol=a.ftol / 10, maxit=12, verbose=False)
    if not np.isfinite(nF) or nF > a.ftol:
        out(f"{lt:8.4f}  no convergence (|F| {nF:.1e}); halving the step"); dl /= 2; continue
    lam, U = lt, Un
    d = b.diagnostics(U, lam)
    J = np.array(b._jac(U, lam * b.cT, lam * b.cW)); sv = np.linalg.svd(J, compute_uv=False)
    sp = b.spectrum(U); top = max(max(r.max(), t.max()) for r, t in sp)
    tail = max(max(r[-2:].max(), t[-2:].max()) for r, t in sp) / top if top > 0 else 0
    out(f"{lam:8.4f} {it:3d} {nF:9.1e} {float(np.max(d['xi2'])):9.1e} {float(np.min(d['lapse2'])):9.5f} "
        f"{float(np.max(d['gtt_hat'])):10.3e} {float(np.max(d['C2'])):10.4e} {sv[-1] / sv[0]:10.3e} {tail:9.1e} {time.time() - t0:6.1f}")
    sols[round(lam, 6)] = np.array(U)
    save()
    if it <= a.grow: dl = min(2 * dl, a.dl)
out('reached lambda = 1' if lam > 1 - 1e-12 else f'STOPPED at lambda = {lam:.4f} (step < 1e-4)')
save()
