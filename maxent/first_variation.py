"""Numerical checks of the first-variation identities of App. D of the electromagnetic paper.
    python3 first_variation.py  ->  results/first_variation_56_32_25.txt

Auxiliary spacetime: exterior + traceless matter shell + reference (both sides vacuum and regular); the brane and the
bubble do not appear in it. Checks, with shell coordinates (t, y, phi) of the exterior, xi = d_t, psi = d_phi, and
dSigma_a V^a = V^t sqrt(-h) dy dphi on a t = const section of the shell:
 (I)   J_inf = J_m = -int S^t_phi sqrt(-h) (no angular momentum in the brane or the bubble; the solver's phi runs
       against the rotation: S^t_phi < 0 and Omega_L < 0 for J > 0, so Omega = -Omega_L), and Komar M = 2 E_sh
 (II)  dM = d E_sh + (1/2) int S^{ab} dh_ab sqrt(-h),  E_sh = -int S^t_t sqrt(-h)
       for variations between neighbouring solutions (tide modes and chi), at configurations OFF the thermal branch
 (III) at the thermal point, node by node:
       -d(S^t_t sqrt(-h)) + (1/2) S^{ab} dh_ab sqrt(-h) = Ttil d(s u^t sqrt(-h)) + Omega_L d(S^t_phi sqrt(-h))
       (local thermodynamics; Ttil = T |xi_L|, s = 3 eps^{2/3} / (2 alpha), alpha drops out)
 (IV)  at the thermal point: dM = T_inf dS + Omega dJ for every tide mode (no brane/bubble work).
Variations by central differences (step h) of re-solved junctions at the same (a, beta)."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
TA = os.path.join(HERE, '..', 'tidal_ads', 'nonpert'); sys.path.insert(0, TA)
import numpy as np, jax.numpy as jnp
from system_thermal import ThermalShell
import entropy as en

Ns, Ny, Nu = 56, 32, 25; gtag = f"{Ns}_{Ny}_{Nu}"
fx = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='fixed'); K = fx.K
pure = {round(r['chi'], 4): r for r in pickle.load(open(os.path.join(HERE, 'results', f'pure_{gtag}.pkl'), 'rb'))}
out = open(os.path.join(HERE, 'results', f'first_variation_{gtag}.txt'), 'w')
def log(m): print(m, flush=True); out.write(m + '\n'); out.flush()


def shell(U):
    m = {k: np.array(v) for k, v in en.matter(fx, U).items()}
    S, h, sq = m['S'], m['h'], m['sqrth']
    Sup = np.einsum('jab,jbc->jac', S, np.linalg.inv(h))               # S^{ab}
    I = lambda f: float(en.integrate(fx, jnp.array(f)))
    return dict(m=m, Sup=Sup, M=float(m['M']), J=float(m['J']), E=I(-S[:, 0, 0] * sq), Jm=I(-S[:, 0, 2] * sq),
                X=I(m['eps']**(2 / 3) * m['vol']), I=I)


def case(label, chi, tt, U0, a, b):
    par = lambda c, t: (c, a, b, t[:K], t[K:])
    U0, ok = fx.newton(U0, par(chi, tt), maxit=40, floor=1e-10); assert ok
    s0 = shell(U0); m = s0['m']
    log(f"\n== {label}: chi = {chi}, anisotropy max |p_y - p_phi|/eps = {np.max(np.abs(m['py'] - m['pphi']) / m['eps']):.2e}")
    log(f"   (I) J_inf = {s0['J']:.12f}, J_matter = {s0['Jm']:.12f}, relative difference {s0['Jm'] / s0['J'] - 1:+.2e}; M = {s0['M']:.12f}, 2 E_sh = {2 * s0['E']:.12f}, relative difference {2 * s0['E'] / s0['M'] - 1:+.2e}")
    dirs = [('chi', None)] + [(n, k) for n, k in (('T2', 0), ('T4', 1), ('W1', K), ('W2', K + 1))]
    Th = m['eps']**(1 / 3) * m['xi']; Tinf = np.mean(Th); Om = -np.mean(m['OmL'])
    for name, k in dirs:
        h = 1e-4 if k is None else 1e-3 * max(abs(float(tt[k])), 0.01)
        sol = []
        for sg in (+1, -1):
            if k is None: c, t = chi + sg * h, tt
            else: c, t = chi, tt.at[k].add(sg * h)
            U, ok = fx.newton(U0, par(c, t), maxit=40, floor=1e-10); assert ok; sol.append(shell(U))
        d = lambda key: (sol[0][key] - sol[1][key]) / (2 * h)
        dh = (sol[0]['m']['h'] - sol[1]['m']['h']) / (2 * h)
        W = s0['I'](0.5 * np.einsum('jab,jab->j', s0['Sup'], dh) * m['sqrth'])
        dM, dE = d('M'), d('E')
        log(f"   (II) d/d{name:4s}: dM = {dM:+.10e}, dE_sh + W = {dE + W:+.10e}  (dE_sh {dE:+.3e}, W {W:+.3e}); "
            f"relative residual {(dE + W - dM) / max(abs(dM), abs(dE), abs(W)):+.1e}")
        if label.startswith('thermal'):
            # (III) node by node
            dS = lambda f: (f(sol[0]['m']) - f(sol[1]['m'])) / (2 * h)
            lhs = -dS(lambda q: q['S'][:, 0, 0] * q['sqrth']) + 0.5 * np.einsum('jab,jab->j', s0['Sup'], dh) * m['sqrth']
            rhs = 1.5 * Th * dS(lambda q: q['eps']**(2 / 3) * q['vol']) + m['OmL'] * dS(lambda q: q['S'][:, 0, 2] * q['sqrth'])
            log(f"   (III) node by node: max|lhs - rhs| / max|lhs| = {np.max(np.abs(lhs - rhs)) / np.max(np.abs(lhs)):.1e}")
            # (IV) global
            r4 = dM - 1.5 * Tinf * d('X') - Om * d('J')
            log(f"   (IV) dM - T_inf dS - Omega dJ = {r4:+.2e}  (relative to dM: {r4 / dM:+.1e}); "
                f"spreads of T_inf, Omega over nodes {np.ptp(Th)/Tinf:.1e}, {np.ptp(m['OmL'])/abs(Om):.1e}; T_inf dS = {1.5 * Tinf * d('X'):+.3e}, Omega dJ = {Om * d('J'):+.3e}")


for chi in (0.7, 0.9):
    r = pure[chi]; a = jnp.array(r['a']); b = float(r['beta']); fx.set_beta(b)
    case('pure AdS (off the thermal branch)', chi, jnp.zeros(2 * K), jnp.array(r['U']), a, b)
    me = pickle.load(open(os.path.join(HERE, 'results', f'maxent_chi{chi:.4f}_pure_{gtag}_K8.pkl'), 'rb'))
    case('thermal point (entropy maximum)', chi, jnp.array(me['tides']), jnp.array(me['U']), a, b)
r = pure[0.7]; a = jnp.array(r['a']); b = float(r['beta']); fx.set_beta(b)
kick = jnp.zeros(2 * K).at[0].set(-0.5 * 0.49).at[K].set(0.7 / 50)
U = jnp.array(r['U'])
for lam in np.linspace(0, 1, 11)[1:]:
    U, ok = fx.newton(U, (0.7, a, b, lam * kick[:K], lam * kick[K:]), maxit=40, floor=1e-10)
case('deformed bubble (off the thermal branch)', 0.7, kick, U, a, b)
out.close()
