"""Perturbative chi-series (a^14) vs the non-perturbative family: multipole ratios to Kerr, invariant radii, ergoregion
onset. Non-perturbative values from family_80_72; error = max(angular |80_72 - 80_64|, radial |80_64 - 72_64|), an upper
estimate (the angular step dominates). Rows: chi <= 0.3 in steps of 0.02, then 0.35..0.9 in steps of 0.05.
Writes results/compare_observables.txt and results/compare_observables.png."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
import pert_reader as P, np_reader as N

S = P.series(14); B, B2, A = N.rows('family', 80, 72), N.rows('family', 80, 64), N.rows('family', 72, 64)
grid = np.round(np.concatenate([np.arange(0.02, 0.301, 0.02), np.arange(0.35, 0.901, 0.05)]), 4)
B, B2, A = [[r for r in R if np.isclose(grid, r['param']).any()] for R in (B, B2, A)]
chi = N.column(B, 'param'); assert np.allclose(chi, grid) and all(np.allclose(chi, N.column(R, 'param')) for R in (B2, A))
qty = [('M2_ratio', 'M2_ratio', 'M2/M2Kerr'), ('J3_ratio', 'J3_ratio', 'J3/J3Kerr'), ('M4_ratio', 'M4_ratio', 'M4/M4Kerr'),
       ('Ceq', 'Ceq', 'R_eq/M'), ('Cpol', 'Cpol', 'R_pol/M'), ('R_area', 'Area', 'R_area/M')]
lines = ["chi  " + "  ".join(f"{lab}: series  non-pert  [err]  diff" for _, _, lab in qty)]
table = {}
for _, nk, _ in qty:
    v, v2, va = N.column(B, nk), N.column(B2, nk), N.column(A, nk); e = np.maximum(np.abs(v2 - va), np.abs(v - v2))
    if nk == 'Area': v, e = np.sqrt(v), e / (2 * np.sqrt(v))
    table[nk] = (v, e)
for i, c in enumerate(chi):
    if c < 0.1 and i % 2: continue
    parts = []
    for sk, nk, _ in qty:
        s = P.evaluate(S[sk], c); v, e = table[nk][0][i], table[nk][1][i]
        parts.append(f"{s:.6f} {v:.6f} [{e:.0e}] {s - v:+.1e}")
    lines.append(f"{c:.2f}  " + "  ".join(parts))
fmin = N.column(B, 'fmin'); m = (chi > 0.4) & (chi < 0.8)
chi_ergo = brentq(CubicSpline(chi[m], fmin[m]), 0.55, 0.65)
lines += ["", f"ergoregion onset: series chi = {S['chi_ergo']:.5f}, non-perturbative chi = {chi_ergo:.5f}"]
open('results/compare_observables.txt', 'w').write("\n".join(lines) + "\n"); print("\n".join(lines))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6)); cc = np.linspace(0, 0.92, 200)
for (sk, nk, lab), col in zip(qty[:3], ('C0', 'C1', 'C2')):
    ax[0].plot(cc, [P.evaluate(S[sk], c) for c in cc], '-', color=col, lw=1, label=f'{lab}: series $a^{{14}}$')
    ok = chi > (0.09 if nk == 'M4_ratio' else 0.0)       # non-pert. M4 extraction floor at small chi (M4 ~ chi^4)
    ax[0].plot(chi[ok], table[nk][0][ok], 'o', color=col, ms=3, label=f'{lab}: non-perturbative')
    d = np.abs([P.evaluate(S[sk], c) for c in chi] - table[nk][0])
    ax[1].semilogy(chi[ok], d[ok], '-o', color=col, ms=3, label=f'|series - non-pert.|, {lab}')
ax[1].semilogy(chi, np.maximum(table['M2_ratio'][1], 1e-12), 'k:', label='non-pert. resolution error (M2)')
ax[0].set_xlabel(r'$\chi$'); ax[0].set_ylabel('ratio to Kerr'); ax[0].legend(fontsize=7.5); ax[0].grid(alpha=.3)
ax[1].set_xlabel(r'$\chi$'); ax[1].legend(fontsize=7.5); ax[1].grid(alpha=.3); ax[1].set_ylim(1e-12, 1)
fig.tight_layout(); fig.savefig('results/compare_observables.png', dpi=150)
