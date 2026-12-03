"""Does the radial direction couple to the tides at finite spin, and does that make the radial entropy minimum better or worse?

    python3 hess_radial.py CHI [--src family_thermal_56_32_25.pkl] [--grid 56 32 25] [--m 6] [--hd 1e-4]
        -> results/hess_radial_chi<CHI>_<grid>_m<m>.{txt,pkl}

Background. On the thermal (equilibrium) shell the matter entropy is a strict local maximum in all tide directions
(maxent_branch.py, hess_thermal.py). In the radial direction the static shell is a MINIMUM: on time-symmetric data at fixed M,
S''(R)/S = +0.790/M^2 at R = 9M/4 (second_variation_static.py). At chi = 0 the radial (l = 0) mode and the tides (l >= 2)
decouple by symmetry. At finite spin they couple, and this script measures how.

The breathing coordinate. The junction of ThermalShell(matter='fixed') imposes tracelessness tr K_ext = tr K_ref pointwise.
We relax its uniform part:  tr K_ext - tr K_ref = delta / M  (delta dimensionless, uniform in y). delta = 0 is the traceless
shell; delta != 0 moves the shell at fixed chi (fixed M and J, since s = X/M^{4/3} is scale-free). At chi = 0 the energy
density of the Lanczos stress depends only on the angular components of the jump in K, which are those of the time-symmetric
slice, so this family reproduces the radial S(R) of second_variation_static.py; that is the first check (+0.790).

What is computed, on a thermal row taken as is (tides held at their thermal values, the row re-solved by Newton):
* parameters p = (delta, T modes 1..m, W modes 1..m); exact gradient of s in p by implicit differentiation; Hessian by central
  differences of that gradient (normalized by s, as hess_thermal.py);
* the areal radius r_A = sqrt(A / 4 pi) / M of the shell (A the area of a t = const section) and its gradient in p; the
  Hessian is transformed to coordinates (r_A, tides), with the tides held fixed along r_A. This is tensorial because the
  gradient of s vanishes at a thermal point (checked: the first variation is logged);
* H_rr: (1/s) d^2 s / d r_A^2 at fixed tides;  Schur = H_rr - H_rt H_tt^{-1} H_tr: the same curvature when the tides follow to
  their entropy maximum at each radius. H_tt is negative definite, so Schur >= H_rr: coupling can only deepen the minimum.
  The eigenvalues of the full Hessian and the overlap of its positive eigenvector with the radial direction are logged.
"""
import os, sys, time, pickle, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.join(HERE, '..', 'tidal_ads', 'nonpert'); sys.path.insert(0, TA)
import numpy as np, jax, jax.numpy as jnp
from system_thermal import ThermalShell
import entropy


class RadialShell(ThermalShell):
    """ThermalShell(matter='fixed') with the uniform part of the tracelessness relaxed: tr K_ext - tr K_ref = delta / M.
    par = (chi, apair, beta, tm, wm, delta)."""
    def residual(self, U, par):
        self._delta = par[5]
        try:
            return super().residual(U, par[:5])
        finally:
            del self._delta

    def junction(self, U, apair, tides=None):
        out = list(super().junction(U, apair, tides))
        d, nus, jun = out[0], out[3], out[5]
        Mv = -d['X'][self.jeq] * nus[-1, self.jeq]
        out[5] = jun[:-1] + [jun[-1] - self._delta / Mv]
        return tuple(out)


def r_area(fx, U):
    m = entropy.matter(fx, U); h = m['h']
    return jnp.sqrt(entropy.integrate(fx, jnp.sqrt(h[:, 1, 1] * h[:, 2, 2] - h[:, 1, 2]**2)) / (4 * jnp.pi)) / m['M']


ap = argparse.ArgumentParser()
ap.add_argument('chi', type=float); ap.add_argument('--src', default='family_thermal_56_32_25.pkl')
ap.add_argument('--grid', type=int, nargs=3, default=[56, 32, 25]); ap.add_argument('--m', type=int, default=6)
ap.add_argument('--hd', type=float, default=1e-4, help='central-difference step in delta')
ap.add_argument('--floor', type=float, default=1e-6)
A = ap.parse_args()
rows = pickle.load(open(A.src if os.path.exists(A.src) else os.path.join(TA, 'results', A.src), 'rb'))
rows = [q for q in rows if len(q['tm']) == (int(q['K']) if q.get('K') else len(q['tm']))]
r = min(rows, key=lambda q: abs(q['chi'] - A.chi)); chi = float(r['chi'])
Ns, Ny, Nu = (int(v) for v in (r['grid'] if 'grid' in r else A.grid)); K = int(r['K']) if r.get('K') else len(r['tm'])
th = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='thermal', K=K); fx = RadialShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='fixed', K=K)
b = float(r['beta']); th.set_beta(b); fx.set_beta(b); apair = jnp.array(r['a'])
d = th.unpack(jnp.array(r['U_thermal'] if 'U_thermal' in r else r['U'])); assert len(d['tm']) == K
t0 = jnp.concatenate([jnp.array(d['tm']), jnp.array(d['wm'])])
p0 = jnp.concatenate([jnp.zeros(1), t0])                                 # p = (delta, T_1..T_K, W_1..W_K)
par = lambda p: (chi, apair, b, p[1:K + 1], p[K + 1:], p[0])
m = min(A.m, K)
U = fx.pack({k: d[k] for k in fx.keys})
tag = f"chi{chi:.6f}_{Ns}_{Ny}_{Nu}_m{m}"
out = open(os.path.join(HERE, 'results', f'hess_radial_{tag}.txt'), 'w')
def log(s): print(s, flush=True); out.write(s + '\n'); out.flush()
T0 = time.time()
log(f"thermal row chi {chi:.6f} from {A.src}, grid {Ns}x{Ny}x{Nu}, K {K}; Hessian in delta + {m} T + {m} W modes")
U, ok = fx.newton(U, par(p0), maxit=40, floor=A.floor); assert ok, 'the thermal row does not re-solve'
log(f"junction residual after Newton {float(jnp.max(jnp.abs(fx._res(U, par(p0))))):.1e}  ({time.time() - T0:.0f} s incl. compile)")

s_of = jax.jit(lambda U: entropy.s_of_U(fx, U)); ds_dU = jax.jit(jax.grad(lambda U: entropy.s_of_U(fx, U)))
dr_dU = jax.jit(jax.grad(lambda U: r_area(fx, U))); r_of = jax.jit(lambda U: r_area(fx, U))
dF_dp = jax.jit(jax.jacfwd(lambda p, U: fx.residual(U, par(p)), argnums=0))
def dU_dp(U, p): return -jnp.linalg.solve(fx._jac(U, par(p)), dF_dp(p, U))
def grads(U, p):
    Z = dU_dp(U, p); return np.array(ds_dU(U) @ Z), np.array(dr_dU(U) @ Z)

s0 = float(s_of(U)); r0 = float(r_of(U)); gs, gr = grads(U, p0)
log(f"s {s0:.12f}   r_A = sqrt(A/4pi)/M {r0:.8f}   (static shell: 2.25)")
log(f"first variation /s: d/d delta {gs[0] / s0:+.2e};  max over tides {np.max(np.abs(gs[1:])) / s0:.2e} "
    f"(lowest 4 T, W: {np.max(np.abs(np.r_[gs[1:5], gs[K + 1:K + 5]])) / s0:.2e})")
log(f"d r_A / d delta {gr[0]:+.6e};  d r_A / d T2 {gr[1]:+.3e}, d r_A / d T4 {gr[2]:+.3e}, d r_A / d W1 {gr[K + 1]:+.3e}")

idx = [0] + list(range(1, m + 1)) + list(range(K + 1, K + 1 + m))
names = ['delta'] + [f'T{2*(k+1)}' for k in range(m)] + [f'W{k+1}' for k in range(m)]
h = np.maximum(1e-3 * np.abs(np.array(p0)), 1e-5 * max(chi**2, 0.01)); h[0] = A.hd
H = np.zeros((len(idx), len(idx)))
for j, k in enumerate(idx):
    gp = []
    for sg in (1, -1):
        p2 = p0.at[k].add(sg * h[k]); U2, ok = fx.newton(U, par(p2), maxit=40, floor=A.floor); assert ok, f'probe {names[j]} failed'
        gp.append(grads(U2, p2)[0][idx])
    H[:, j] = (gp[0] - gp[1]) / (2 * h[k])
log(f"Hessian columns done ({time.time() - T0:.0f} s)")
asym = np.max(np.abs(H - H.T)) / np.max(np.abs(H)); H = 0.5 * (H + H.T) / s0

# coordinates (r_A, tides): delta = (r_A - r0 - gr_t . dt) / gr_delta  ->  Jacobian Jc = d(delta, t)/d(r_A, t)
gri = gr[idx]; n = len(idx); Jc = np.eye(n); Jc[0, 0] = 1 / gri[0]; Jc[0, 1:] = -gri[1:] / gri[0]
Hr = Jc.T @ H @ Jc
Hrr, Hrt, Htt = Hr[0, 0], Hr[0, 1:], Hr[1:, 1:]
schur = Hrr - Hrt @ np.linalg.solve(Htt, Hrt)
ev_t = np.linalg.eigvalsh(Htt)
ev, V = np.linalg.eigh(Hr); ev, V = ev[::-1], V[:, ::-1]
log(f"Hessian of s/s (asymmetry {asym:.1e}), coordinates (r_A, tides):")
log(f"  H_rr = (1/s) d2s/dr_A^2 at fixed tides       {Hrr:+.6f}   (static, analytic: +0.790123)")
log(f"  Schur = same with the tides at their maximum {schur:+.6f}   (Schur - H_rr = {schur - Hrr:+.3e}, relative {(schur - Hrr) / Hrr:+.2e})")
log(f"  coupling H_rt: " + ' '.join(f'{names[i + 1]} {Hrt[i]:+.2e}' for i in np.argsort(-np.abs(Hrt))[:5]))
log(f"  tide block: largest eigenvalue {ev_t.max():+.5f} (negative definite: {bool(np.all(ev_t < 0))})")
log(f"  full eigenvalues: " + np.array2string(ev, precision=4, max_line_width=120))
log(f"  positive eigenvalues: {int(np.sum(ev > 0))};  overlap of the top eigenvector with r_A: {abs(V[0, 0]):.6f}")
log(f"done ({time.time() - T0:.0f} s)")
pickle.dump(dict(chi=chi, grid=(Ns, Ny, Nu), K=K, m=m, s=s0, rA=r0, grad_s=gs, grad_r=gr, H_delta=H, H_rA=Hr, names=names,
                 Hrr=Hrr, schur=schur, Hrt=Hrt, ev=ev, V=V, ev_tides=ev_t, asym=asym, src=A.src),
            open(os.path.join(HERE, 'results', f'hess_radial_{tag}.pkl'), 'wb'))
out.close()
