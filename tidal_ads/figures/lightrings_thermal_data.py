"""Equatorial light rings and ISCOs of the THERMAL family (exterior only), for lightrings_thermal.py.
Copies of raytracing/light_rings.py:equatorial (light rings, dOmega_+/dx at the surface -> chi_crit), raytracing/isco.py:isco
(ISCOs, turning points of E_c) and the threshold logic of raytracing/plot_isco_branching.py (chi_1, chi_2), run on the
thermal rows in the production layout (exterior metric exact; nothing here touches the reference interior).
    python3 tidal_ads/figures/lightrings_thermal_data.py 56 32   (rows: tidal_ads/nonpert/results/prodlayout_thermal_56_32.pkl)
    python3 tidal_ads/figures/lightrings_thermal_data.py 48 28   (rows: tidal_ads/figures/data/prodlayout_thermal_48_28.pkl)
    python3 tidal_ads/figures/lightrings_thermal_data.py combined (rows: tidal_ads/nonpert/results/thermal_combined.pkl,
        chi = 0.02..0.988; every row on its own grid row['grid'] = (Ns, Ny, Nu): 56x32 up to 0.95, extremal continuations
        at 72x48 / 64x40 / 48x28 above; row['U'] is in the production layout of BlackShell(Ns, Ny) of that grid)
 -> tidal_ads/figures/data/lightrings_thermal_<Ns>_<Ny>.{pkl,txt} or lightrings_thermal_combined.{pkl,txt}"""
import os, sys, pickle, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'raytracing'))
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from shell_metric import GridExterior, cheb_T

COMBINED = sys.argv[1] == 'combined'
if COMBINED:
    Ns = Ny = None
    SRC = os.path.join(HERE, '..', 'nonpert', 'results', 'thermal_combined.pkl')
    OUT = os.path.join(HERE, 'data', 'lightrings_thermal_combined')
else:
    Ns, Ny = int(sys.argv[1]), int(sys.argv[2])
    SRC = {(56, 32): os.path.join(HERE, '..', 'nonpert', 'results', 'prodlayout_thermal_56_32.pkl'),
           (48, 28): os.path.join(HERE, 'data', 'prodlayout_thermal_48_28.pkl')}[(Ns, Ny)]
    OUT = os.path.join(HERE, 'data', f'lightrings_thermal_{Ns}_{Ny}')


# ------------------------------------------------------------------ light rings (copy of raytracing/light_rings.py)
def _fields_eq(x, Cnu, Cpsi, CX, beta, Ns, Ny):
    Ty = cheb_T(jnp.zeros(()), Ny); X0 = Ty @ CX; s = X0 / x
    tq = 2 * jnp.arcsinh(s * jnp.sinh(beta)) / beta - 1
    Ts = cheb_T(tq, Ns)
    return Ts @ Cnu @ Ty, -s**3 * (Ts @ Cpsi @ Ty)


def _Omega(x, sg, Cnu, Cpsi, CX, beta, Ns, Ny):
    nu, om = _fields_eq(x, Cnu, Cpsi, CX, beta, Ns, Ny)
    return om + sg * jnp.exp(2 * nu) / jnp.sqrt(x * x - 1)


_dOm = jax.jit(jax.vmap(jax.grad(_Omega), in_axes=(0, None, None, None, None, None, None, None)), static_argnums=(6, 7))
_nu = jax.jit(jax.vmap(lambda x, Cnu, Cpsi, CX, beta, Ns, Ny: _fields_eq(x, Cnu, Cpsi, CX, beta, Ns, Ny)[0],
                       in_axes=(0, None, None, None, None, None, None)), static_argnums=(5, 6))


def equatorial(ge, r_max=60.0, ngrid=4000, nbis=60):
    args = (ge.C['nu'], ge.C['psi'], ge.CX, float(ge.beta))
    X0 = float(ge.shell_x(jnp.array(0.0))); m = ge.M
    xs = X0 * np.exp(np.linspace(0, np.log(m * (r_max - 1) / X0), ngrid))
    D = lambda x, sg: np.asarray(_dOm(jnp.asarray(x), sg, *args, ge.Ns, ge.Ny))
    nu_of = lambda x: np.asarray(_nu(jnp.asarray(x), *args, ge.Ns, ge.Ny))
    rr = lambda x: x / m + 1
    RR = lambda x: np.sqrt(x * x - 1) * np.exp(-nu_of(x)) / m
    out = dict(chi=ge.chi, M=m, x_surf=X0, r_surf=rr(X0), R_surf=float(RR(np.array([X0]))[0]))
    for name, sg in (('pro', 1.0), ('retro', -1.0)):
        g = D(xs, sg); i = np.where(np.sign(g[:-1]) != np.sign(g[1:]))[0]
        a, b = xs[i], xs[i + 1]; ga = g[i]
        for _ in range(nbis):
            c = 0.5 * (a + b); gc = D(c, sg) if len(c) else c
            same = np.sign(gc) == np.sign(ga); a = np.where(same, c, a); b = np.where(same, b, c)
        x = 0.5 * (a + b)
        out[f'x_{name}'] = x; out[f'r_{name}'] = rr(x); out[f'R_{name}'] = RR(x) if len(x) else x
        out[f'dOm_surface_{name}'] = float(D(np.array([X0]), sg)[0])
    return out


# ------------------------------------------------------------------ ISCOs (copy of raytracing/isco.py)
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


IA = (0, None, None, None, None, None, None, None)
_E = jax.jit(jax.vmap(lambda x, sg, *a: _orbit(x, sg, *a)[0], in_axes=IA), static_argnums=(6, 7))
_D = jax.jit(jax.vmap(lambda x, sg, *a: _orbit(x, sg, *a)[2], in_axes=IA), static_argnums=(6, 7))
_Om = jax.jit(jax.vmap(lambda x, sg, *a: _orbit(x, sg, *a)[1], in_axes=IA), static_argnums=(6, 7))
_dE = jax.jit(jax.vmap(jax.grad(lambda x, sg, *a: _orbit(x, sg, *a)[0]), in_axes=IA), static_argnums=(6, 7))


def isco(ge, r_max=40.0, ngrid=4000, nbis=60):
    a = (ge.C['nu'], ge.C['psi'], ge.CX, float(ge.beta)); Ns, Ny = ge.Ns, ge.Ny
    X0 = float(ge.shell_x(jnp.array(0.0))); m = ge.M; chi = ge.chi
    xs = X0 * np.exp(np.linspace(1e-7, np.log(m * (r_max - 1) / X0), ngrid))
    rbl = lambda x: 1 + np.sqrt(1 - chi**2 + (x * x - 1) / m**2)
    out = dict(chi=chi, x_surf=X0, r_surf=rbl(X0))
    for name, sg in (('pro', 1.0), ('retro', -1.0)):
        D = np.asarray(_D(jnp.asarray(xs), sg, *a, Ns, Ny)); g = np.asarray(_dE(jnp.asarray(xs), sg, *a, Ns, Ny))
        ok = D > 0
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
            x = X0 * (1 + 1e-7); res['kind'] = 'surface'
        else:
            x = np.nan; res['kind'] = 'none'
        if np.isfinite(x):
            E = float(_E(jnp.array([x]), sg, *a, Ns, Ny)[0]); Om = float(_Om(jnp.array([x]), sg, *a, Ns, Ny)[0])
            res.update(x=x, r_bl=rbl(x), MOmega=m * Om, eff=1 - E)
        out[name] = res
    return out


def kerr_isco(chi, s=+1):
    Z1 = 1 + (1 - chi**2)**(1 / 3) * ((1 + chi)**(1 / 3) + (1 - chi)**(1 / 3)); Z2 = np.sqrt(3 * chi**2 + Z1**2)
    return 3 + Z2 - s * np.sqrt((3 - Z1) * (3 + Z1 + 2 * Z2))


if __name__ == '__main__':
    rows = pickle.load(open(SRC, 'rb'))
    L = open(OUT + '.txt', 'w')
    def say(s):
        print(s, flush=True); L.write(s + '\n'); L.flush()
    say(f'thermal family {"per-row grids" if COMBINED else f"{Ns}x{Ny}"} ({os.path.basename(SRC)}): equatorial light rings and ISCOs, r_BL/M')
    say(' chi     r_surf   r_LR_pro  r_LR_ret  dOm+_surf    ISCO_pro kind     r_Emax   ISCO_ret  | Kerr ISCO_pro')
    res = []
    for row in sorted(rows, key=lambda r: r['chi']):
        gNs, gNy = (row['grid'][0], row['grid'][1]) if COMBINED else (Ns, Ny)
        ge = GridExterior.from_row(row, gNs, gNy)
        e = equatorial(ge); q = isco(ge); e['isco'] = q; e['grid'] = tuple(row['grid']) if COMBINED else (Ns, Ny); res.append(e)
        rbl = lambda x: 1 + np.sqrt(1 - e['chi']**2 + (x * x - 1) / e['M']**2)
        rp = rbl(e['x_pro'][-1]) if len(e['x_pro']) else np.nan; rr = rbl(e['x_retro'][-1]) if len(e['x_retro']) else np.nan
        mx = [v for v, s in q['pro']['turning'] if s == 'max']
        say(f"{e['chi']:.4f}  {q['r_surf']:.5f}  {rp:.5f}  {rr:.5f}  {e['dOm_surface_pro']:+.3e}  {q['pro'].get('r_bl', np.nan):.5f} "
            f"{q['pro']['kind']:8s} {mx[0] if mx else np.nan:.5f}  {q['retro'].get('r_bl', np.nan):.5f}  | {kerr_isco(e['chi']):.5f}  {'x'.join(map(str, e['grid']))}")
    pickle.dump(res, open(OUT + '.pkl', 'wb'))
    c = np.array([e['chi'] for e in res])
    # chi_crit: zero of dOmega_+/dx at the surface (cubic through 4 points), as light_rings.py
    g = np.array([e['dOm_surface_pro'] for e in res]); k = np.where((g[:-1] > 0) & (g[1:] <= 0))[0]
    if len(k):
        j = int(k[0]); sl = slice(max(j - 1, 0), min(j + 3, len(c)))
        rts = [float(r.real) for r in np.roots(np.polyfit(c[sl], g[sl], len(c[sl]) - 1))
               if abs(r.imag) < 1e-12 and c[j] <= r.real <= c[j + 1]]
        say(f"chi_crit = {rts[0]:.5f} (prograde light ring enters the surface; between stored chi = {c[j]:.3f} and {c[j + 1]:.3f})")
    else:
        say('chi_crit: dOmega_+/dx at the surface does not change sign in the range')
    # chi_1, chi_2 as plot_isco_branching.py
    dE = np.array([e['isco']['pro']['dE_surf'] for e in res]); kind = [e['isco']['pro']['kind'] for e in res]
    isc = np.array([s == 'isco' for s in kind]); rin = np.array([e['isco']['pro'].get('r_bl', np.nan) for e in res])
    rmx = np.array([([v for v, s in e['isco']['pro']['turning'] if s == 'max'] or [np.nan])[0] for e in res])
    j = np.where((dE[:-1] < 0) & (dE[1:] > 0))[0]
    if len(j):
        j = j[0]; chi1 = c[j] - dE[j] * (c[j + 1] - c[j]) / (dE[j + 1] - dE[j])
        say(f"chi_1 = {chi1:.5f} (dE_c/dr at the surface changes sign: inner stable band born at the surface)")
    else:
        say('chi_1: dE_c/dr at the surface does not change sign in the range')
    k = np.where(isc[:-1] & ~isc[1:])[0]
    if len(k):
        k = k[0]; g2 = (rin - rmx)**2
        chi2 = c[k] - g2[k] * (c[k] - c[k - 1]) / (g2[k] - g2[k - 1])
        say(f"chi_2 = {chi2:.5f} (unstable band closes; inner edge jumps from the ISCO to the surface; last ISCO at {c[k]:.3f})")
    else:
        say('chi_2: the prograde ISCO stays outside the surface over the whole range (no jump)')
    say('kinds: ' + ' '.join(f"{x:.2f}:{s[0]}" for x, s in zip(c, kind)))
    L.close()
