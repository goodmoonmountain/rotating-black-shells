"""Onset of limb-bounded arcs on the critical curve of the black shell.

Above chi_crit = 0.6987 the shell's prograde equatorial light ring lies inside its surface (light_rings.py). A camera
at inclination i sees on the prograde side of its critical curve spherical photon orbits that reach latitudes up to
~90 deg - i, so a limb arc (critical curve = image of the surface limb, no photon ring) appears only above an onset
inclination i_onset(chi), with i_onset -> 90 deg as chi -> chi_crit.

Speed: the chunk is sized to the 26 screen angles (no padding waste in the bisection) and, after the first
inclination, rho_c is bracketed around its value at the nearest evaluated inclination (coarse scan only where that
fails): 3x faster per evaluation than the first version, same i_onset (validated at chi = 0.8).
Deep in the limb regime all limb angles have g ~ 1e-8, so the angle of the minimum is arbitrary there; N_out is
therefore also reported as its range over the limb angles (N_limb).

Method, per stored solution:
  g(i, phi) = gapmin of the escaping ray at rho_c(phi) + 1e-8 M (relative distance of closest approach to the
              surface); on a photon-ring arc it is the gap between the near-critical photon orbit and the surface,
              on a limb arc it is ~1e-8.
  g(i)      = min over screen angles phi in [PHI_LO, PHI_HI] (grid, then parabolic refinement of the minimum).
i_onset is where g(i) drops to G_LIMB: g is positive below the onset and ~1e-8 above it. A step after a positive
evaluation extrapolates g linearly through the two positive evaluations nearest the onset (safeguarded within the
bracket); a step after a limb evaluation bisects, so the bracket at least halves every other step (near extremality g is
far from linear away from the onset, and extrapolation alone stalls next to the limb end of the bracket). Reported: i_onset, the angle phi* where the arc first appears, and
N_out there (number of crossings just outside rho_c: bands n <= N_out - 1 exist on the arc).
The critical curve is found by a coarse scan in rho plus bisection (tolerance 1e-9 M), as in bands.find_bands.

    python3 limb_onset.py kind Ns Ny chi[,chi..]      e.g.  python3 limb_onset.py family 56 32 0.75,0.8
Appends to results/limb_onset.txt; one result file per solution, results/limb_onset/<kind>_<Ns>x<Ny>_chi<chi>.pkl
(skipped if present, so runs are resumable and parallel jobs never write the same file).
"""
import os, sys, time, pickle, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from shell_metric import GridExterior, load_rows
from bands import Classifier, ESCAPED, ABSORBED

R_CAM = 1000.0; RHO_LO, RHO_HI, NSCAN = 1.0, 9.0, 64; TOL = 1e-9; D_PROBE = 1e-8
PHI_LO, PHI_HI, NPHI = 130.0, 230.0, 26            # deg; prograde side (spin along +phi: prograde side at phi = 180)
I_LO, I_HI = 5.0, 89.0; I_TOL = 0.05; G_LIMB = 1e-4
CHUNK = 32                                          # >= NPHI: one chunk per bisection step (no padding waste)
# crossing cap of the integrator: a ray is stopped as 'orbiting' after NSTOP equatorial crossings, and the bisection
# counts it as inside. Near extremality rays near the critical curve wind more than the default 12 times, so the
# bisection then finds the N = NSTOP contour instead of rho_c. Override with the environment variable NSTOP.
NSTOP = int(os.environ.get('NSTOP', 12))
OUT = os.path.join(HERE, 'results')


def _bisect(cls, phi, lo, hi):
    """bisection of the absorbed (lo) -> escaped (hi) boundary at each screen angle, to TOL"""
    lo, hi = lo.copy(), hi.copy(); ok = np.isfinite(lo) & np.isfinite(hi)
    while ok.any() and np.max((hi - lo)[ok]) > TOL:
        m = 0.5 * (lo + hi); o = cls((m * np.cos(phi))[ok], (m * np.sin(phi))[ok])
        esc = np.asarray(o['status']) == ESCAPED; mm = m[ok]
        h, l = hi[ok], lo[ok]; h[esc] = mm[esc]; l[~esc] = mm[~esc]; hi[ok], lo[ok] = h, l
    return 0.5 * (lo + hi)


def critical(cls, phi, guess=None):
    """rho_c at each screen angle: the outermost absorbed -> escaped transition.
    With a guess (rho_c at a nearby inclination) the bracket is [guess - w, guess + w], accepted if its inner end is
    absorbed and its outer end escapes, with w widened x4 from 0.05 M up to 3.2 M; angles where that fails, and all
    angles without a guess, use a coarse scan of NSCAN points in [RHO_LO, RHO_HI]."""
    n = len(phi); lo = np.full(n, np.nan); hi = np.full(n, np.nan)
    if guess is not None:
        w = np.full(n, 0.05); todo = np.isfinite(guess)
        for _ in range(4):
            if not todo.any():
                break
            a = np.maximum(guess - w, RHO_LO); b = np.minimum(guess + w, RHO_HI)
            o = cls(np.concatenate([a[todo] * np.cos(phi[todo]), b[todo] * np.cos(phi[todo])]),
                    np.concatenate([a[todo] * np.sin(phi[todo]), b[todo] * np.sin(phi[todo])]))
            st = np.asarray(o['status']); m = int(todo.sum()); good = (st[:m] == ABSORBED) & (st[m:] == ESCAPED)
            idx = np.where(todo)[0]
            lo[idx[good]], hi[idx[good]] = a[idx[good]], b[idx[good]]
            todo[idx[good]] = False; w = w * 4
        scan = ~np.isfinite(lo)
    else:
        scan = np.ones(n, bool)
    if scan.any():
        rr = np.linspace(RHO_LO, RHO_HI, NSCAN); ps = phi[scan]; P, R = np.meshgrid(ps, rr, indexing='ij')
        o = cls((R * np.cos(P)).ravel(), (R * np.sin(P)).ravel()); st = np.asarray(o['status']).reshape(P.shape)
        for j, k in enumerate(np.where(scan)[0]):
            ab = np.where(st[j] == ABSORBED)[0]
            if len(ab) and ab[-1] + 1 < NSCAN:
                lo[k], hi[k] = rr[ab[-1]], rr[ab[-1] + 1]
    return _bisect(cls, phi, lo, hi)


def gap_profile(cls, inc_deg, phi, guess=None):
    cls.at_inclination(np.radians(inc_deg)); rc = critical(cls, phi, guess)
    o = cls((rc + D_PROBE) * np.cos(phi), (rc + D_PROBE) * np.sin(phi))
    g = np.asarray(o['gapmin'], float); st = np.asarray(o['status'])
    g = np.where(st == ESCAPED, g, np.nan)                     # only escaping rays measure the gap
    return rc, g, np.asarray(o['ncross'])


def g_of_i(cls, inc_deg, phi, guess=None):
    rc, g, N = gap_profile(cls, inc_deg, phi, guess)
    k = int(np.nanargmin(g)); gm = g[k]; ps = phi[k]
    if 0 < k < len(phi) - 1 and np.all(np.isfinite(g[k - 1:k + 2])):          # parabolic refinement of phi*
        a, b, c = g[k - 1], g[k], g[k + 1]; den = a - 2 * b + c
        if den > 0:
            dk = 0.5 * (a - c) / den; ps = phi[k] + dk * (phi[1] - phi[0])
    lim = g < G_LIMB          # on the limb arc N_out varies along it: report its range there
    return dict(i=inc_deg, g=float(gm), phi_star=float(np.degrees(ps)), N_out=int(N[k]),
                n_limb=int(np.sum(lim)), N_limb=(int(N[lim].min()), int(N[lim].max())) if lim.any() else None,
                g_all=g, rho_c=rc)


def onset(cls, log, tag=''):
    phi = np.radians(np.linspace(PHI_LO, PHI_HI, NPHI))
    ev = {}
    def E(i):
        if i not in ev:
            # warm start: rho_c of the evaluated inclination nearest to i (rho_c moves smoothly with i)
            near = min(ev, key=lambda j: abs(j - i)) if ev else None
            t = time.time(); ev[i] = g_of_i(cls, i, phi, ev[near]['rho_c'] if near is not None else None)
            log(f"    {tag}i = {i:7.3f} deg: min gap {ev[i]['g']:.3e} at phi = {ev[i]['phi_star']:.1f} deg, "
                f"limb at {ev[i]['n_limb']}/{NPHI} angles, N_out {ev[i]['N_out']}"
                + (f" (on the arc {ev[i]['N_limb'][0]}-{ev[i]['N_limb'][1]})" if ev[i]['N_limb'] else '')
                + f" ({time.time() - t:.0f} s)")
        return ev[i]
    a, b = I_LO, I_HI; ga, gb = E(a)['g'], E(b)['g']
    if gb > G_LIMB:
        return dict(i_onset=np.nan, note=f'no limb arc up to i = {I_HI} deg', evals=ev)
    if ga <= G_LIMB:
        return dict(i_onset=np.nan, note=f'limb arc already at i = {I_LO} deg', evals=ev)
    last_limb = False
    while b - a > I_TOL:
        pos = sorted((i, e['g']) for i, e in ev.items() if e['g'] > G_LIMB and i <= a)
        if last_limb:          # the last step landed on the limb side: bisect (guarantees the bracket halves at least
            c = 0.5 * (a + b)  # every other step; extrapolation alone can stall when g is far from linear)
        elif len(pos) >= 2:    # g is smooth and ~linear in i near the onset: extrapolate the two nearest points to 0
            (i1, g1), (i2, g2) = pos[-2], pos[-1]
            c = i2 + g2 * (i2 - i1) / (g1 - g2) if g1 > g2 else 0.5 * (a + b)
        else:
            c = 0.5 * (a + b)
        c = round(min(max(c, a + 0.02 * (b - a)), b - 0.02 * (b - a)), 4)
        if c - a < 0.5 * I_TOL or b - c < 0.5 * I_TOL:
            c = round(0.5 * (a + b), 4)
        gc = E(c)['g']
        if gc > G_LIMB:
            a, ga = c, gc; last_limb = False
        else:
            b, gb = c, gc; last_limb = True
    # first limb evaluation above the onset gives phi* and N_out on the nascent arc
    first = E(b)
    return dict(i_onset=0.5 * (a + b), i_bracket=(a, b), phi_star=first['phi_star'], N_out=first['N_out'], evals=ev)


if __name__ == '__main__':
    kind, Ns, Ny = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    chis = [float(c) for c in sys.argv[4].split(',')]
    D = os.path.join(OUT, 'limb_onset'); os.makedirs(D, exist_ok=True)
    L = open(os.path.join(OUT, 'limb_onset.txt'), 'a')
    def log(s):
        print(s, flush=True); L.write(s + '\n'); L.flush()
    rows = load_rows(kind, Ns, Ny)
    for chi in chis:
        row = min(rows, key=lambda q: abs(q['chi'] - chi)); c = float(row['chi'])
        fp = os.path.join(D, f'{kind}_{Ns}x{Ny}_chi{c:.6f}.pkl')
        if os.path.exists(fp):
            log(f"skip {os.path.basename(fp)} (done)"); continue
        log(f"\n=== {kind} {Ns}x{Ny} chi = {c:.6f}, camera r = {R_CAM:g} M, phi = {PHI_LO:g}-{PHI_HI:g} deg ===")
        t = time.time(); cls = Classifier(GridExterior.from_row(row, Ns, Ny).spacetime(), R_CAM, np.radians(60), chunk=CHUNK, nstop=NSTOP,
                         max_steps=40000 * max(1, NSTOP // 12))
        r = onset(cls, log, f'[{kind} {Ns}x{Ny} chi={c:.4f}] '); r.update(chi=c, kind=kind, Ns=Ns, Ny=Ny)
        if np.isfinite(r['i_onset']):
            log(f"  chi = {c:.6f}: i_onset = {r['i_onset']:.3f} deg (bracket {r['i_bracket'][0]:.3f}-{r['i_bracket'][1]:.3f}), "
                f"arc first at phi* = {r['phi_star']:.1f} deg with N_out = {r['N_out']}; {time.time() - t:.0f} s")
        else:
            log(f"  chi = {c:.6f}: {r['note']}; {time.time() - t:.0f} s")
        for e in r['evals'].values():
            e.pop('g_all', None); e.pop('rho_c', None)
        pickle.dump(r, open(fp, 'wb'))
    L.close()
