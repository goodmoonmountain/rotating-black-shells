"""Feeding threshold chi_f of the inner stable band (the earlier draft: chi_f = 0.8658, Table of thresholds and the
paragraph "From chi_f = 0.8658 on, gas from the ISCO can reach the inner band"; methods: docs/raytracing_methods.tex,
paragraph on the effective potential, "Feeding of the inner band").

Criterion. Gas leaving the ISCO of the outer disk inward has the ISCO's energy and angular momentum per unit mass,
E_ISCO and L_ISCO. With the prograde equatorial effective potential at fixed L,
    V_eff(r; L) = omega L + N sqrt(1 + L^2 N^2 / rho^2)        (as in plot_effective_potential_compare.py),
the parcel can move only where E_ISCO >= V_eff. V_eff(r; L_ISCO) touches E_ISCO at the ISCO (inflection) and falls
just inside it. Define
    excess = max V_eff(r; L_ISCO) - E_ISCO   over  surface <= r <= r_dip,
where r_dip is the location of the minimum of V_eff between the surface and the ISCO (so the ISCO's own tangency is
excluded). excess < 0: V_eff stays below E_ISCO all the way in, the gas plunges onto the surface (inner band unfed).
excess > 0: a barrier just outside the surface reflects the gas and it settles in the inner stable band (fed).
chi_f is the zero of excess(chi), from the rows feed_56_32 (chi = 0.862-0.868, nonperturbative/run_rows.py),
bracketed by the sign change and interpolated (linear and quadratic through the neighbouring rows). Rows
family_56_32 / branch_56_32 at 0.85-0.882, if present, are added for context.

    source ~/.venvs/blackshell/bin/activate && python3 feed_threshold.py      (from raytracing/; ~1-2 min)
    -> results/feed_threshold.txt
"""
import os, sys, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax, jax.numpy as jnp
from shell_metric import GridExterior, load_rows
from light_rings import _fields_eq
import isco as I

OUT = os.path.join(HERE, 'results', 'feed_threshold.txt')
_nuom = jax.jit(jax.vmap(lambda x, *a: jnp.stack(_fields_eq(x, *a)), in_axes=(0, None, None, None, None, None, None)),
                static_argnums=(5, 6))


def criterion(ge, n=60000):
    """excess = max V_eff(r; L_ISCO) - E_ISCO between the surface and the dip inside the ISCO (see docstring)."""
    a = (ge.C['nu'], ge.C['psi'], ge.CX, float(ge.beta)); m = ge.M; c = ge.chi
    e = I.isco(ge)['pro']
    if e['kind'] != 'isco':
        return dict(chi=c, kind=e['kind'])
    xi = e['x']
    E0 = float(I._E(jnp.array([xi]), 1.0, *a, ge.Ns, ge.Ny)[0])
    Om = float(I._Om(jnp.array([xi]), 1.0, *a, ge.Ns, ge.Ny)[0]); D = float(I._D(jnp.array([xi]), 1.0, *a, ge.Ns, ge.Ny)[0])
    nu, om = np.asarray(_nuom(jnp.array([xi]), *a, ge.Ns, ge.Ny))[0]; N = np.exp(nu); rho2 = xi * xi - 1
    Lsol = (-rho2 * om / N**2 + rho2 / N**2 * Om) / np.sqrt(D)          # solver units (sigma = 1)
    X0 = float(ge.shell_x(jnp.array(0.0)))
    xs = X0 * np.exp(np.linspace(1e-9, np.log(xi / X0), n))
    nu, om = np.asarray(_nuom(jnp.asarray(xs), *a, ge.Ns, ge.Ny)).T; N = np.exp(nu); rho = np.sqrt(xs**2 - 1)
    V = om * Lsol + N * np.sqrt(1 + Lsol**2 * N**2 / rho**2)
    rbl = 1 + np.sqrt(1 - c**2 + rho**2 / m**2)
    j = int(np.argmin(V)); k = int(np.argmax(V[:j + 1])) if j > 0 else 0
    # sanity: V at the ISCO equals E_ISCO
    nui, omi = np.asarray(_nuom(jnp.array([xi]), *a, ge.Ns, ge.Ny))[0]; Ni = np.exp(nui)
    Vi = omi * Lsol + Ni * np.sqrt(1 + Lsol**2 * Ni**2 / rho2)
    return dict(chi=c, kind='isco', r_surf=rbl[0], r_isco=e['r_bl'], E=E0, L=Lsol / m, V_isco_minus_E=Vi - E0,
                r_dip=rbl[j], V_dip_minus_E=V[j] - E0, r_bar=rbl[k], excess=V[k] - E0)


if __name__ == '__main__':
    L = open(OUT, 'w')
    def say(s=''):
        print(s, flush=True); L.write(s + '\n'); L.flush()
    say("Feeding threshold chi_f of the inner stable band (feed_threshold.py). excess = max V_eff(r; L_ISCO) - E_ISCO between")
    say("the surface and the minimum of V_eff inside the ISCO; > 0: gas leaving the ISCO is reflected into the inner band.")
    say("r: Boyer-Lindquist radius / M (equator); L per unit mass in units of M. Prograde.")
    say()
    say(f"{'rows':14s} {'chi':>8s} {'r_surf':>8s} {'r_isco':>8s} {'E_isco':>10s} {'L_isco':>9s} {'r_dip':>8s} {'V_dip-E':>10s} {'r_bar':>8s} {'excess':>11s} {'|V(isco)-E|':>11s}")
    R = []
    sets = [('feed', 56, 32, lambda c: True), ('family', 56, 32, lambda c: 0.849 < c < 0.881),
            ('branch', 56, 32, lambda c: 0.849 < c < 0.883)]
    for kind, Ns, Ny, sel in sets:
        try:
            rows = load_rows(kind, Ns, Ny)
        except FileNotFoundError:
            continue
        for row in rows:
            if not sel(row['chi']):
                continue
            d = criterion(GridExterior.from_row(row, Ns, Ny)); d['sol'] = f'{kind}_{Ns}_{Ny}'
            if d['kind'] != 'isco':
                say(f"{d['sol']:14s} {d['chi']:8.4f}  inner edge: {d['kind']}"); continue
            R.append(d)
            say(f"{d['sol']:14s} {d['chi']:8.4f} {d['r_surf']:8.4f} {d['r_isco']:8.4f} {d['E']:10.7f} {d['L']:9.6f} {d['r_dip']:8.4f} "
                f"{d['V_dip_minus_E']:+10.2e} {d['r_bar']:8.4f} {d['excess']:+11.3e} {abs(d['V_isco_minus_E']):11.1e}")
    F = sorted([d for d in R if d['sol'].startswith('feed')], key=lambda d: d['chi'])
    c = np.array([d['chi'] for d in F]); x = np.array([d['excess'] for d in F])
    say()
    s = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    if len(s):
        i = s[0]; lin = c[i] - x[i] * (c[i + 1] - c[i]) / (x[i + 1] - x[i])
        say(f"sign change between chi = {c[i]:.4f} (excess {x[i]:+.3e}) and {c[i + 1]:.4f} (excess {x[i + 1]:+.3e})")
        say(f"chi_f (linear interpolation)               = {lin:.5f}")
        lo = max(0, i - 1); hi = min(len(c), lo + 3)
        p = np.polyfit(c[lo:hi], x[lo:hi], 2); rts = [r.real for r in np.roots(p) if abs(r.imag) < 1e-12 and c[i] <= r.real <= c[i + 1]]
        if rts:
            say(f"chi_f (quadratic through rows {', '.join(f'{v:.3f}' for v in c[lo:hi])}) = {rts[0]:.5f}")
        say(f"paper / plotstyle.CHI_F: 0.8658")
    else:
        say("no sign change of the excess among the feed rows")
    L.close()
