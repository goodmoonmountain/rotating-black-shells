"""Corner fits (xspec/runs/11_fit_uniform_corners.sh) against the predictions written before the runs
(../corners_predictions.md): Kerr a* (our krdisk; Cyg X-1 the common spin of the three epochs) predicted from the
r_ISCO(a*) ~ xi^s collapse of the one-at-a-time edge fits, then the slope refitted with the corners included.
GRS 1915+105: chi^2 (fit statistic, not the black-shell spin) of both models against xi_p for p = 1.0 / 1.3 / 1.6.
    python3 corners.py   (venv blackshell)   -> prints, and writes ../corners_results.md"""
import os, sys, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); U = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'runs'))
import summarise_uniform as SU
from mc2_load import load, risco, COR, GLOB      # same edge-fit table as mc2.py

NOM = {'cygx1': (21.2, 2.22, 1.7), 'lmcx1': (10.91, 48.1, 1.7)}
ra = np.linspace(0, 0.9999, 20000); rr = np.array([risco(a) for a in ra])
a_of_r = lambda r: float(np.interp(-r, -rr, ra))

def fitted(src, tag):
    import glob
    f = sorted(glob.glob(os.path.join(U, GLOB[src].format(tag))))
    c = SU.combine(f)
    return c['krdisk'][0], c['krdisk'][1], c['bsdisk'][0], c['bsdisk'][1]

md = ['# Corner fits: results against the predictions (16 Nov 2026)', '',
      'Predictions: corners_predictions.md (written before the runs). Kerr a* = our krdisk (Cyg X-1: common spin of the three',
      'epochs, summed profiles as in summarise_uniform.py). chi^2 = goodness-of-fit statistic, chi = black-shell spin.', '']
for src in ('cygx1', 'lmcx1'):
    R = load(src); n = [r for r in R if r['run'] == 'nominal'][0]; M0, D0, f0 = NOM[src]; xin = D0*f0**2/M0
    assert abs(n['D']*n['f']**2/n['M'] - xin) < 1e-9, (src, n)
    lx = [math.log(r['D']*r['f']**2/r['M']/xin) for r in R]; ly = [math.log(risco(r['a'])/risco(n['a'])) for r in R]
    s_e = np.polyfit(lx, ly, 1)
    md += [f'## {src}', '', f'edge fits only: s = {s_e[0]:.3f} (intercept {s_e[1]:+.4f})', '',
           '| run | setting | xi | predicted a* | fitted a* | fitted - predicted | shell chi | Delta chi^2 (shell - Kerr) |', '|---|---|---|---|---|---|---|---|']
    cx, cy = [], []
    for lab, tag, M, D, f, pred in COR[src]:
        a, cK, chi, cS = fitted(src, tag); xi = D*f**2/M/xin
        p_now = a_of_r(risco(n['a'])*math.exp(np.polyval(s_e, math.log(xi))))
        md.append(f'| {lab} | {tag} | {xi:.3f} | {pred:.4f} | {a:.4f} | {a - pred:+.4f} | {chi:.3f} | {cS - cK:+.1f} |')
        print(f'{src} {lab:4s} xi={xi:.3f} predicted {pred:.4f} (recomputed {p_now:.4f}) fitted {a:.4f} diff {a - pred:+.4f}  chi {chi:.3f}  Delta {cS - cK:+.1f}')
        cx.append(math.log(xi)); cy.append(math.log(risco(a)/risco(n['a'])))
    s_a = np.polyfit(lx + cx, ly + cy, 1)
    res = np.array(ly + cy) - np.polyval(s_a, lx + cx)
    dadr = (0.002)/(risco(n['a'] + 0.001) - risco(n['a'] - 0.001))       # spin change per unit r_ISCO at the nominal spin
    sc = res.std()*risco(n['a'])*abs(dadr)
    md += ['', f'edge fits + corners: s = {s_a[0]:.3f} (intercept {s_a[1]:+.4f}), rms scatter {sc:.4f} in spin over {len(res)} fits', '']
    print(f'{src}: s edges {s_e[0]:.3f} -> edges+corners {s_a[0]:.3f}, scatter {sc:.4f}')

md += ['## grs1915', '', 'chi^2 of the three RXTE observations summed (spin shared), at the inclination of the corner.', '',
       '| run | setting | Kerr chi^2 | shell chi^2 | Delta | predicted p=1.0 | p=1.3 | p=1.6 |', '|---|---|---|---|---|---|---|---|']
GP = [('G1', 'XD10.6', 55, '43 / 42 (-1.5)', '61 / 43 (-18)', '80 / 48 (-31.5)'),
      ('G2', 'XD7.0', 65, '124 / 74 (-50.5)', '68 / 44 (-23.9)', '53 / 43 (-10.5)'),
      ('G3', 'XM14.4', 62.5, '196 / 114 (-82)', '120 / 71 (-49)', '88 / 53 (-35)')]
import glob
for lab, e, i, p1, p2, p3 in GP:
    c = SU.combine(sorted(glob.glob(os.path.join(U, f'grs1915/fit_real_GRS1915+105_*_U_{e}_i{i:g}.txt'))))
    cK, cS = c['krdisk'][1], c['bsdisk'][1]
    md.append(f'| {lab} | {e}, i {i:g} | {cK:.1f} | {cS:.1f} | {cS - cK:+.1f} | {p1} | {p2} | {p3} |')
    print(f'grs {lab} Kerr {cK:.1f} shell {cS:.1f} Delta {cS - cK:+.1f}')
open(os.path.join(U, 'corners_results.md'), 'w').write('\n'.join(md) + '\n')
print('wrote corners_results.md')
