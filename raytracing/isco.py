"""Innermost stable circular orbits (ISCO) on the equator of the black-shell exterior vs Kerr.

On the equator the metric is  ds^2 = -N^2 dt^2 + (rho^2/N^2)(dphi - omega dt)^2 + ...,  rho^2 = x^2 - 1 (solver units,
focal length 1), so  g_tt = -N^2 + rho^2 omega^2/N^2,  g_tphi = -rho^2 omega/N^2,  g_phiphi = rho^2/N^2.
Circular geodesics at x: angular velocity (as seen from infinity)
    Omega = [-g_tphi' +- sqrt(g_tphi'^2 - g_tt' g_phiphi')] / g_phiphi'        (prime: d/dx; + root: prograde)
energy and angular momentum per unit mass
    E = -(g_tt + g_tphi Omega)/sqrt(D),  L = (g_tphi + g_phiphi Omega)/sqrt(D),  D = -(g_tt + 2 g_tphi Omega + g_phiphi Omega^2) > 0.
Along the sequence of circular orbits E(x) has its minimum at the ISCO (dE/dx = 0; the outermost one is reported); if
there is no minimum outside the shell, stable circular orbits reach the surface and the disk's inner edge is the shell
itself ("surface"). All turning points of E are also recorded ('turning'): for the shell at chi = 0.85 there is, inside the
ISCO, an unstable band and then a second stable band reaching the surface; at chi_2 = 0.8822 (plot_isco_branching.py,
results/isco_branching.txt) the unstable band closes and the inner edge jumps from the ISCO to the surface.
Reported: x, the Boyer-Lindquist radius r_BL = M + sqrt(M^2 - a^2 + rho^2) (common chart with Kerr, see
plot_light_rings_bl.py), M*Omega and the binding energy 1 - E (thin-disk radiative efficiency).
Kerr (Bardeen, Press & Teukolsky 1972): Z1 = 1 + (1-chi^2)^(1/3) [(1+chi)^(1/3) + (1-chi)^(1/3)], Z2 = sqrt(3 chi^2 + Z1^2),
r_isco = 3 + Z2 -+ sqrt((3 - Z1)(3 + Z1 + 2 Z2)),  M Omega = 1/(r^(3/2) +- chi),
E = (r^(3/2) - 2 r^(1/2) +- chi) / (r^(3/4) sqrt(r^(3/2) - 3 r^(1/2) +- 2 chi))   (M = 1, upper sign prograde).

    python3 isco.py         -> results/isco.txt, results/isco.pkl, results/isco.png
"""
import os, sys, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax, jax.numpy as jnp
from shell_metric import GridExterior, load_rows
from light_rings import _fields_eq

OUT = os.path.join(HERE, 'results')


def _metric_eq(x, Cnu, Cpsi, CX, beta, Ns, Ny):
    nu, om = _fields_eq(x, Cnu, Cpsi, CX, beta, Ns, Ny)
    N2 = jnp.exp(2 * nu); r2 = x * x - 1
    return -N2 + r2 * om**2 / N2, -r2 * om / N2, r2 / N2


def _orbit(x, sg, *a):
    gtt, gtp, gpp = _metric_eq(x, *a)
    d = jax.jacfwd(lambda xx: jnp.stack(_metric_eq(xx, *a)))(x)
    dtt, dtp, dpp = d[0], d[1], d[2]
    Om = (-dtp + sg * jnp.sqrt(jnp.maximum(dtp**2 - dtt * dpp, 0.0))) / dpp
    D = -(gtt + 2 * gtp * Om + gpp * Om**2)
    E = -(gtt + gtp * Om) / jnp.sqrt(jnp.maximum(D, 1e-300))
    return E, Om, D


_E = jax.jit(jax.vmap(lambda x, sg, *a: _orbit(x, sg, *a)[0], in_axes=(0, None, None, None, None, None, None, None)), static_argnums=(6, 7))
_D = jax.jit(jax.vmap(lambda x, sg, *a: _orbit(x, sg, *a)[2], in_axes=(0, None, None, None, None, None, None, None)), static_argnums=(6, 7))
_Om = jax.jit(jax.vmap(lambda x, sg, *a: _orbit(x, sg, *a)[1], in_axes=(0, None, None, None, None, None, None, None)), static_argnums=(6, 7))
_dE = jax.jit(jax.vmap(jax.grad(lambda x, sg, *a: _orbit(x, sg, *a)[0]), in_axes=(0, None, None, None, None, None, None, None)), static_argnums=(6, 7))
_nu = jax.jit(jax.vmap(lambda x, *a: _fields_eq(x, *a)[0], in_axes=(0, None, None, None, None, None, None)), static_argnums=(5, 6))


def isco(ge, r_max=40.0, ngrid=4000, nbis=60):
    """ISCO (prograde, retrograde) of a GridExterior; dict with x, r_BL, M*Omega, 1 - E, or 'surface'."""
    a = (ge.C['nu'], ge.C['psi'], ge.CX, float(ge.beta)); Ns, Ny = ge.Ns, ge.Ny
    X0 = float(ge.shell_x(jnp.array(0.0))); m = ge.M; chi = ge.chi
    xs = X0 * np.exp(np.linspace(1e-7, np.log(m * (r_max - 1) / X0), ngrid))
    rbl = lambda x: 1 + np.sqrt(1 - chi**2 + (x * x - 1) / m**2)
    out = dict(chi=chi, x_surf=X0, r_surf=rbl(X0))
    for name, sg in (('pro', 1.0), ('retro', -1.0)):
        D = np.asarray(_D(jnp.asarray(xs), sg, *a, Ns, Ny)); g = np.asarray(_dE(jnp.asarray(xs), sg, *a, Ns, Ny))
        ok = D > 0                                    # timelike circular orbits exist
        # ISCO: outermost x where dE/dx changes from < 0 (inside) to > 0 (outside), within the timelike region
        idx = [i for i in range(len(xs) - 1) if ok[i] and ok[i + 1] and g[i] < 0 <= g[i + 1]]
        tp = [(float(rbl(0.5 * (xs[i] + xs[i + 1]))), 'min' if g[i] < 0 else 'max')
              for i in range(len(xs) - 1) if ok[i] and ok[i + 1] and np.sign(g[i]) != np.sign(g[i + 1])]
        res = dict(D_surf=float(D[0]), dE_surf=float(g[0]), turning=tp, stable_at_surface=bool(ok[0] and g[0] > 0))
        if idx:
            i = idx[-1]; lo, hi = xs[i], xs[i + 1]
            for _ in range(nbis):
                mid = 0.5 * (lo + hi); gm = float(_dE(jnp.array([mid]), sg, *a, Ns, Ny)[0])
                lo, hi = (mid, hi) if gm < 0 else (lo, mid)
            x = 0.5 * (lo + hi); res['kind'] = 'isco'
        elif ok[0] and g[0] > 0:
            x = X0 * (1 + 1e-7); res['kind'] = 'surface'          # stable circular orbits down to the shell
        else:
            x = np.nan; res['kind'] = 'none'
        if np.isfinite(x):
            E = float(_E(jnp.array([x]), sg, *a, Ns, Ny)[0]); Om = float(_Om(jnp.array([x]), sg, *a, Ns, Ny)[0])
            res.update(x=x, r_bl=rbl(x), MOmega=m * Om, eff=1 - E)
        out[name] = res
    return out


def kerr_isco(chi, s=+1):
    Z1 = 1 + (1 - chi**2)**(1 / 3) * ((1 + chi)**(1 / 3) + (1 - chi)**(1 / 3)); Z2 = np.sqrt(3 * chi**2 + Z1**2)
    r = 3 + Z2 - s * np.sqrt((3 - Z1) * (3 + Z1 + 2 * Z2))
    MOm = s / (r**1.5 + s * chi)
    E = (r**1.5 - 2 * np.sqrt(r) + s * chi) / (r**0.75 * np.sqrt(r**1.5 - 3 * np.sqrt(r) + 2 * s * chi))
    return dict(r_bl=r, MOmega=MOm, eff=1 - E)


def plot(R, fn):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    c = np.array([e['chi'] for e in R]); x = np.linspace(0, 0.99999, 1000)
    K = {s: [kerr_isco(v, s) for v in x] for s in (+1, -1)}
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))
    for name, s, col in (('pro', +1, 'C0'), ('retro', -1, 'C3')):
        lab = 'prograde' if s > 0 else 'retrograde'
        isc = np.array([e[name]['kind'] == 'isco' for e in R])
        for j, q in enumerate(('r_bl', 'MOmega', 'eff')):
            v = np.array([e[name].get(q, np.nan) for e in R]); v = np.abs(v) if q == 'MOmega' else v
            ax[j].plot(x, [abs(k[q]) if q == 'MOmega' else k[q] for k in K[s]], '--', c=col, lw=1.3, label=f'Kerr: {lab} ISCO')
            ax[j].plot(c[isc], v[isc], '-', c=col, lw=2.2, label=f'black shell: {lab} ISCO')
            if (~isc).any() and np.isfinite(v[~isc]).any():
                ax[j].plot(c[~isc], v[~isc], 'o:', c=col, lw=1.8, ms=3, label=f'black shell: {lab}, inner edge = surface')
    ax[0].plot(c, [e['r_surf'] for e in R], 'k-', lw=2, label='black shell: surface')
    for e in R:                                   # unstable band inside the ISCO, with a stable band below it
        tp = e['pro'].get('turning', [])
        if e['pro']['kind'] == 'isco' and any(t == 'max' for _, t in tp):
            rmax = max(r for r, t in tp if t == 'max')
            ax[0].plot([e['chi']] * 2, [rmax, e['pro']['r_bl']], '-', c='C1', lw=4, alpha=0.7)
            ax[0].plot([e['chi']] * 2, [e['r_surf'], rmax], '-', c='C0', lw=4, alpha=0.35)
    ax[0].plot([], [], '-', c='C1', lw=4, alpha=0.7, label='black shell: unstable band inside the ISCO')
    ax[0].plot([], [], '-', c='C0', lw=4, alpha=0.35, label='black shell: inner stable band')
    jump = [e['chi'] for e in R if e['pro']['kind'] == 'isco']; sur = [e['chi'] for e in R if e['pro']['kind'] == 'surface']
    if jump and sur:
        for a in ax:
            a.axvspan(max(jump), min(sur), color='C1', alpha=0.12, lw=0)
        ax[1].text(max(jump) - 0.005, 0.47, 'inner edge jumps\nto the surface', fontsize=8, ha='right', color='C1')
    ax[2].axhline(1 - 1 / np.sqrt(3), c='0.5', ls=':', lw=1)
    ax[2].text(0.02, 1 - 1 / np.sqrt(3) + 0.01, r'extremal Kerr: $1-1/\sqrt{3}$', fontsize=8, color='0.4')
    ax[0].plot(x, 1 + np.sqrt(1 - x**2), 'k--', lw=1.2, label=r'Kerr: horizon $r_+$')
    ax[0].set_ylabel(r'Boyer–Lindquist radius $r/M$ (equator)'); ax[0].set_title('ISCO radius (common Boyer–Lindquist chart)', fontsize=10)
    ax[1].set_ylabel(r'$M|\Omega_{\rm ISCO}|$'); ax[1].set_title('orbital angular velocity at the ISCO (seen from infinity)', fontsize=10)
    ax[2].set_ylabel(r'$1-E_{\rm ISCO}$'); ax[2].set_title('binding energy at the ISCO (thin-disk efficiency)', fontsize=10)
    for a in ax:
        a.set_xlim(0, 1); a.set_xlabel(r'$\chi=J/M^2$'); a.grid(alpha=0.3)
    ax[0].legend(fontsize=7.5, loc='upper right'); ax[2].legend(fontsize=8, loc='upper left')
    fig.tight_layout(); fig.savefig(fn, dpi=140)


if __name__ == '__main__':
    import pickle
    os.makedirs(OUT, exist_ok=True); L = open(os.path.join(OUT, 'isco.txt'), 'w')
    def say(s):
        print(s, flush=True); L.write(s + '\n'); L.flush()
    R = []
    for kind, Ns, Ny, sel in (('family', 56, 32, lambda c: True), ('high', 56, 32, lambda c: c > 0.9001),
                              ('limit', 88, 44, lambda c: c > 0.9)):
        for row in load_rows(kind, Ns, Ny):
            if not sel(row['chi']) or row['chi'] > 0.997:       # vacuum residual ~5e-4 at 0.997, 1% at 0.999
                continue
            e = isco(GridExterior.from_row(row, Ns, Ny)); e['sol'] = f'{kind} {Ns}x{Ny}'; R.append(e)
            k = {s: kerr_isco(e['chi'], s) for s in (+1, -1)}
            f = lambda d, q: f"{d[q]:.4f}" if q in d else '  -   '
            say(f"chi={e['chi']:.4f} ({e['sol']}): pro [{e['pro']['kind']}] r={f(e['pro'],'r_bl')} (Kerr {k[1]['r_bl']:.4f}) "
                f"MOm={f(e['pro'],'MOmega')} (Kerr {k[1]['MOmega']:.4f}) 1-E={f(e['pro'],'eff')} (Kerr {k[1]['eff']:.4f}) | "
                f"retro [{e['retro']['kind']}] r={f(e['retro'],'r_bl')} (Kerr {k[-1]['r_bl']:.4f}) 1-E={f(e['retro'],'eff')} (Kerr {k[-1]['eff']:.4f})")
    R.sort(key=lambda e: e['chi'])
    pickle.dump(R, open(os.path.join(OUT, 'isco.pkl'), 'wb')); plot(R, os.path.join(OUT, 'isco.png')); L.close()
