"""Summary of the uniform comparison (07_fit_uniform.sh): one spin per source = sum of the chi^2 profiles of its
observations (only the spin shared). chi^2 here is the goodness of fit, chi the black-shell spin.
    python3 xspec/runs/summarise_uniform.py [EDGE]      EDGE: '' (nominal, default) or a tag suffix such as M19.0, f1.6
For each source and model: best spin and summed chi^2 (minimum of the profile, refined by a parabola through the lowest
grid point and its neighbours), dof (sum over observations + number of observations - 1, as the spin is shared),
Delta = shell - our Kerr (krdisk), and Delta rescaled to chi^2/dof = 1: divided by s2, the chi^2/dof of the better of the
two fits (krdisk or shell), in both directions (s2 > 1 inflates the errors, s2 < 1 shrinks them). Black shell: also the best chi^2 on each
branch (ISCO: chi <= 0.8822; surface: chi >= 0.883). GRS 1915+105: at each inclination of the grid (edges: 57.5, 60, 62.5, 65, from step 8), then with the prior
((i - 60)/5)^2 added and minimised over the grid (each model separately)."""
import sys, glob, os, re
import numpy as np

U = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'uniform')
CHI2 = 0.8822


def read(f):
    prof, dof, fit = {}, {}, {}
    for l in open(f):
        m = re.match(r'(kerrbb|krdisk|bsdisk)\s+\w+\s+=\s+([\d.]+).*?\s([\d.]+)/(\d+)\s', l)
        if m:
            dof[m.group(1)] = int(m.group(4)); fit[m.group(1)] = (float(m.group(2)), float(m.group(3)))
        if l.startswith('profile'):
            name = l.split(':', 1)[0].split()[1]
            prof[name] = {float(a): float(b) for a, b in (t.split(':') for t in l.split(':', 1)[1].split())}
    return prof, dof, fit


def combine(files):
    """summed profiles; refined by a parabola, or, for one observation on a coarse grid, by its free fit; for several
    observations on a coarse grid the result is flagged by coarse() and must be refitted on a finer grid (--pgrid)"""
    P = [read(f) for f in files]
    out = {}
    for name in ('kerrbb', 'krdisk', 'bsdisk'):
        grid = sorted(set.intersection(*(set(p[name]) for p, _, _ in P)))
        c = np.array([sum(p[name][s] for p, _, _ in P) for s in grid]); s = np.array(grid)
        dof = sum(d[name] for _, d, _ in P) + len(P) - 1
        fitpt = P[0][2][name] if len(P) == 1 else None   # one observation: its free fit is also a candidate
        if name == 'bsdisk':      # never interpolate across the jump
            br = {}
            for b, sel in (('ISCO', s <= CHI2 + 1e-9), ('surface', s > CHI2 + 1e-9)):
                br[b] = refine(s[sel], c[sel])
                if fitpt and (fitpt[0] <= CHI2 + 1e-9) == (b == 'ISCO') and (fitpt[1] < br[b][1] or (coarse(s[sel], c[sel]) and fitpt[1] <= c[sel].min())):
                    br[b] = fitpt
            k = min(br, key=lambda b: br[b][1]); out[name] = (*br[k], dof, k, br)
        else:
            r = refine(s, c)
            out[name] = (*(fitpt if fitpt and (fitpt[1] < r[1] or (coarse(s, c) and fitpt[1] <= c.min())) else r), dof, None, None)
    return out


STEP = 0.0201      # a parabola through grid points further apart than this is not trusted (the profile is not parabolic
                   # over 0.1; through 0.7/0.8/0.85 it fell up to 3 below the true minimum of LMC X-1's low-spin edges)


def coarse(s, c):
    """the grid around the profile minimum is too coarse for the parabola"""
    k = int(np.argmin(c))
    return max(s[min(k + 1, len(s) - 1)] - s[k], s[k] - s[max(k - 1, 0)]) > STEP


def refine(s, c):
    k = int(np.argmin(c))
    if 0 < k < len(s) - 1:
        a, b, cc = np.polyfit(s[k - 1:k + 2], c[k - 1:k + 2], 2)
        if a > 0:
            x = -b / (2 * a)
            if s[k - 1] <= x <= s[k + 1]:
                return x, min(c[k], np.polyval([a, b, cc], x))
    return s[k], c[k]


def line(label, r):
    kb, kr, bs = r['kerrbb'], r['krdisk'], r['bsdisk']
    s2 = min(kr[1] / kr[2], bs[1] / bs[2]); d = bs[1] - kr[1]   # better fit's chi^2/dof; rescaling in both directions
    br = bs[4]
    print(f"{label:34s} kerrbb a={kb[0]:.3f} {kb[1]:8.1f} | krdisk a={kr[0]:.3f} {kr[1]:8.1f}/{kr[2]} (s2 {s2:.2f}) | "
          f"shell chi={bs[0]:.3f} {bs[1]:8.1f} [{bs[3]}] | Delta {d:+7.1f}, rescaled {d / s2:+7.1f} | "
          f"ISCO branch {br['ISCO'][1] - kr[1]:+.1f}, surface {br['surface'][1] - kr[1]:+.1f}")


def main(EDGE):
    tag = f"U_{EDGE}" if EDGE else "U"
    print(f"uniform comparison, {'nominal' if not EDGE else 'edge ' + EDGE}; chi^2 = goodness of fit, chi = black-shell spin;"
          " values relative to krdisk; s2 = chi^2/dof of the better fit (krdisk or shell); rescaled = Delta / s2 (both ways)")
    f = glob.glob(f"{U}/lmcx1/fit_real_LMCX-1_{tag}.txt")
    if f:
        line('LMC X-1 (NICER+NuSTAR)', combine(f))
    f = sorted(glob.glob(f"{U}/cygx1/fit_real_CygX-1_66430101??_{tag}.txt"))
    if len(f) == 3:
        line('Cyg X-1 (May 1 + May 2 + June)', combine(f))
        for x in f:
            line('  ' + os.path.basename(x).split('_')[3], combine([x]))
    else:
        print(f"Cyg X-1: {len(f)}/3 observations done")
    res = {}
    for i in (55, 57.5, 60, 61, 61.5, 62.5, 65):
        t = (f"U_i{i:g}" if not EDGE else (f"U_{EDGE}" if i == 60 else f"U_{EDGE}_i{i:g}"))
        f = sorted(glob.glob(f"{U}/grs1915/fit_real_GRS1915+105_*_{t}.txt"))
        if len(f) == 3:
            res[i] = combine(f); line(f'GRS 1915+105 (RXTE x3), i = {i:g}', res[i])
    if res:
        pen = {}
        for name in ('kerrbb', 'krdisk', 'bsdisk'):
            i = min(res, key=lambda i: res[i][name][1] + ((i - 60) / 5) ** 2)
            pen[name] = (res[i][name][0], res[i][name][1] + ((i - 60) / 5) ** 2, res[i][name][2], i)
        kr, bs, kb = pen['krdisk'], pen['bsdisk'], pen['kerrbb']
        print(f"GRS 1915+105 with prior 60+-5 (on i = {', '.join(f'{i:g}' for i in res)}): kerrbb a={kb[0]:.4f} {kb[1]:.1f} (i={kb[3]:g}) | "
              f"krdisk a={kr[0]:.4f} {kr[1]:.1f} (i={kr[3]:g}) | shell chi={bs[0]:.3f} {bs[1]:.1f} (i={bs[3]:g}) | "
              f"Delta {bs[1] - kr[1]:+.1f} (vs kerrbb {bs[1] - kb[1]:+.1f}); not rescaled (penalised chi^2)")


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '')
