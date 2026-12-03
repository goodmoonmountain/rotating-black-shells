"""Equatorial circular photon orbits (light rings) of the black-shell exterior vs Kerr, and the surfaces.

The exterior metric has the form  ds^2 = -N^2 dt^2 + (rho^2/N^2)(dphi - omega dt)^2 + ...,  rho^2 = x^2 - 1 on the
equator (y = 0). For it g_tphi^2 - g_tt g_phiphi = rho^2 exactly, so a circular null orbit has angular velocity
    Omega_pm(x) = omega(x) +- N(x)^2 / rho(x),
and light rings are the extrema dOmega_pm/dx = 0 (prograde: the sign co-rotating with omega > 0, i.e. +).
Outside the ring Omega_+ decreases with x (-> 0 at infinity), so a prograde ring exists outside the surface
x = X(0) iff dOmega_+/dx > 0 at the surface; the spin at which that derivative vanishes is where the ring enters the
shell (chi_crit, found by interpolating it between stored solutions).

Two radius measures, both in units of M:
  r/M = x/m + 1      the chart radius (Boyer-Lindquist r for Kerr; m = M in the solver's sigma = 1 units)
  R/M = sqrt(g_phiphi)/M = sqrt(x^2 - 1) e^{-nu} / M,  the circumferential radius (gauge invariant)
Kerr: r_ph = 2M(1 + cos(2/3 arccos(-+chi))), horizon r_+ = M(1 + sqrt(1 - chi^2)); R^2 = r^2 + a^2 + 2 M a^2 / r
(horizon: R = 2M).

    python3 light_rings.py        -> results/light_rings.txt, light_rings.pkl, light_rings.png
    python3 light_rings.py plot   -> only redraw the figure from results/light_rings.pkl
Solutions used in the figure: family 56x32 for chi <= 0.9, limit 88x44 above (the 64x32 limit rows agree with
88x44 to ~1e-3 in r_surf up to chi ~ 0.9986 and are under-resolved beyond, where they run past chi = 1).
"""
import os, sys, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax, jax.numpy as jnp
from shell_metric import GridExterior, load_rows, cheb_T

OUT = os.path.join(HERE, 'results')


# ------------------------------------------------------------------ equatorial evaluation, compiled once per (Ns, Ny)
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
    """light rings (all extrema of Omega_+ and Omega_- outside the surface) and surface data for a GridExterior.
    Returns dict with x-values and both radius measures; 'dOm_surface' = dOmega_+/dx at the surface."""
    args = (ge.C['nu'], ge.C['psi'], ge.CX, float(ge.beta))
    X0 = float(ge.shell_x(jnp.array(0.0))); m = ge.M
    xs = X0 * np.exp(np.linspace(0, np.log(m * (r_max - 1) / X0), ngrid))     # surface .. r = r_max M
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


def kerr_equatorial(chi):
    rp = lambda s: 2 * (1 + np.cos(2 / 3 * np.arccos(s * chi)))
    R = lambda r: np.sqrt(r * r + chi * chi + 2 * chi * chi / r)
    r_pro, r_ret, r_h = rp(-1), rp(+1), 1 + np.sqrt(1 - chi * chi)
    return dict(r_pro=r_pro, r_retro=r_ret, r_h=r_h, R_pro=R(r_pro), R_retro=R(r_ret), R_h=2.0)


def first(v):
    """the light ring (the single extremum); nan if none, the outermost if several"""
    return float(v[-1]) if len(v) else np.nan


def family(kind, Ns, Ny, chi_min=-1.0, log=None):
    res = []
    for row in load_rows(kind, Ns, Ny):
        if row['chi'] <= chi_min:
            continue
        e = equatorial(GridExterior.from_row(row, Ns, Ny)); e['Ceq'] = float(row['Ceq']); res.append(e)
        if log:
            log(f"{kind} {Ns}x{Ny} chi={e['chi']:.5f}: r_surf {e['r_surf']:.5f}, r_pro {e['r_pro']}, "
                f"r_retro {e['r_retro']}, R_surf {e['R_surf']:.5f} (Ceq {e['Ceq']:.5f})")
    return res


def plot(sets, chi_crit=None, fn=None):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    S = sets[('family', 56, 32)] + sets[('limit', 88, 44)]
    c = np.array([e['chi'] for e in S]); o = np.argsort(c); S = [S[i] for i in o]; c = c[o]
    ck = np.linspace(0, 1, 2001)[:-1]; K = [kerr_equatorial(x) for x in ck]
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
    for j, (q, lab) in enumerate((('r', r'chart radius $r/M$ ($= r_{\rm BL}/M$ for Kerr)'),
                                  ('R', r'circumferential radius $R/M=\sqrt{g_{\phi\phi}}/M$'),
                                  ('R', r'$R/M$ (zoom)'))):
        a = ax[j]
        a.plot(ck, [k[f'{q}_pro'] for k in K], '--', c='C0', lw=1.3, label='Kerr prograde light ring')
        a.plot(ck, [k[f'{q}_retro'] for k in K], '--', c='C3', lw=1.3, label='Kerr retrograde light ring')
        a.plot(ck, [k[f'{q}_h'] for k in K], '--', c='k', lw=1.3, label='Kerr horizon (equator)')
        cp, yp = c, np.array([first(e[f'{q}_pro']) for e in S])
        if chi_crit:      # close the curve: at chi_crit the ring lies on the surface (surface radius interpolated)
            ys = np.interp(chi_crit, c, [e[f'{q}_surf'] for e in S]); k = np.searchsorted(c, chi_crit)
            cp, yp = np.insert(c, k, chi_crit), np.insert(yp, k, ys)
            a.plot([chi_crit], [ys], 'o', c='C0', ms=5)
        a.plot(cp, yp, '-', c='C0', lw=2.2, label='black shell prograde light ring')
        a.plot(c, [first(e[f'{q}_retro']) for e in S], '-', c='C3', lw=2.2, label='black shell retrograde light ring')
        a.plot(c, [e[f'{q}_surf'] for e in S], '-', c='k', lw=2.2, label='black shell surface (equator)')
        if chi_crit:
            a.axvline(chi_crit, c='gray', ls=':', lw=1); a.axvspan(chi_crit, 1, color='C0', alpha=0.06)
        for x in (0.45, 0.6, 0.8, 0.9):
            a.axvline(x, c='C2', lw=0.6, alpha=0.5)
        a.set_xlabel(r'$\chi = J/M^2$'); a.set_ylabel(lab); a.grid(alpha=0.3); a.set_xlim(0, 1)
    ax[2].set_xlim(0.5, 0.85); ax[2].set_ylim(1.75, 2.45)
    if chi_crit:
        ax[2].annotate(f'prograde ring enters the shell\n$\\chi_{{\\rm crit}}$ = {chi_crit:.4f}', (chi_crit, 1.95),
                       xytext=(0.705, 2.3), fontsize=9, arrowprops=dict(arrowstyle='->', lw=0.8))
    ax[0].legend(fontsize=8, loc='upper left')
    ax[0].set_title('equatorial light rings and surfaces (green: spins of the band runs)', fontsize=10)
    ax[1].set_title('same, gauge-invariant radius', fontsize=10)
    ax[2].set_title('zoom on the crossing', fontsize=10)
    fig.tight_layout(); fig.savefig(fn or os.path.join(OUT, 'light_rings.png'), dpi=130); plt.close(fig)


if __name__ == '__main__':
    import pickle
    if sys.argv[1:] == ['plot']:
        sets = pickle.load(open(os.path.join(OUT, 'light_rings.pkl'), 'rb'))
        cc = [l for l in open(os.path.join(OUT, 'light_rings.txt')) if 'chi_crit' in l and '56, 32' in l]
        plot(sets, float(cc[0].split('chi_crit = ')[1].split()[0]) if cc else None); sys.exit()
    os.makedirs(OUT, exist_ok=True); L = open(os.path.join(OUT, 'light_rings.txt'), 'w')
    def say(s):
        print(s, flush=True); L.write(s + '\n'); L.flush()
    sets = {('family', 56, 32): family('family', 56, 32, log=say),
            ('limit', 88, 44): family('limit', 88, 44, chi_min=0.9, log=say),
            ('family', 48, 28): family('family', 48, 28, log=say),
            ('limit', 64, 32): family('limit', 64, 32, chi_min=0.9, log=say)}
    pickle.dump(sets, open(os.path.join(OUT, 'light_rings.pkl'), 'wb'))
    chi_crit = None
    # chi at which the prograde ring enters the shell: zero of dOmega_+/dx at the surface (cubic through 4 points)
    for key in (('family', 56, 32), ('family', 48, 28)):
        S = sets[key]; c = np.array([e['chi'] for e in S]); g = np.array([e['dOm_surface_pro'] for e in S])
        k = np.where((g[:-1] > 0) & (g[1:] <= 0))[0]
        if len(k):
            j = int(k[0]); sl = slice(max(j - 1, 0), min(j + 3, len(c)))
            p = np.polyfit(c[sl], g[sl], len(c[sl]) - 1); rts = np.roots(p)
            rts = [float(r.real) for r in rts if abs(r.imag) < 1e-12 and c[j] <= r.real <= c[j + 1]]
            say(f"{key}: prograde light ring enters the surface at chi_crit = {rts[0]:.5f} "
                f"(between stored chi = {c[j]:.3f} and {c[j + 1]:.3f})")
            if key == ('family', 56, 32):
                chi_crit = rts[0]
    L.close()
    plot(sets, chi_crit)
