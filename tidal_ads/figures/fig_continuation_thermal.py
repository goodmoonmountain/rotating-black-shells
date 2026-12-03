"""Electromagnetic paper, Fig. fig:continuation (Appendix B): the computed family of rotating black shells in the plane of spin and
equatorial lapse, each dot a converged nonperturbative solution, from the static shell (exact start), stepped in chi on the
96x72x57 grid and then in ln N_eq on the 80x112x71 grid. Rows: tidal_ads/nonpert/results/thermal_combined_fine.pkl (the rows
the paper's figures use, to chi = 0.99897).
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_continuation_thermal.py
Writes tidal_ads/figures/electromagnetic/continuation.{pdf,png}, continuation_data.{csv,md}."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S.setup()
OUT = os.path.join(HERE, 'electromagnetic')
rows = sorted(pickle.load(open(os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined_fine.pkl'), 'rb')),
              key=lambda r: r['chi'])
stage = lambda r: 'chi' if tuple(r['grid'][:2]) == (96, 72) else 'lnN'
A = [r for r in rows if stage(r) == 'chi']; B = [r for r in rows if stage(r) == 'lnN']
fig, ax = plt.subplots(figsize=(S.COL, 2.0))
fig.subplots_adjust(left=0.16, right=0.97, bottom=0.19, top=0.97)
ax.plot([r['chi'] for r in A], [r['N_eq'] for r in A], 'o', color=S.BLUE, ms=1.8, mew=0, label=r'stepping in $\chi$')
ax.plot([r['chi'] for r in B], [r['N_eq'] for r in B], 'o', color=S.RED, ms=1.8, mew=0, label=r'stepping in $\ln N_{\rm eq}$')
ax.plot(0, 1 / 3, '*', color=S.INK, ms=7, zorder=5)
ax.annotate('static shell (exact start)', xy=(0, 1 / 3), xytext=(0.06, 0.40), fontsize=7, va='bottom', color=S.INK)
ax.set_yscale('log'); ax.set_ylim(0.01, 0.7); ax.set_xlim(-0.03, 1.03)
from matplotlib.ticker import FixedLocator, NullFormatter, FixedFormatter
ax.yaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3])); ax.yaxis.set_major_formatter(FixedFormatter(['0.01', '0.03', '0.1', '0.3']))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(r'$\chi=J/M^2$'); ax.set_ylabel(r'equatorial lapse $N_{\rm eq}$')
ax.legend(loc='lower left', handletextpad=0.2, markerscale=2)
ax.grid(True, which='major', color=S.GRID, lw=0.5); ax.set_axisbelow(True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'continuation.{ext}'), dpi=220 if ext == 'png' else None)
with open(os.path.join(OUT, 'continuation_data.csv'), 'w') as f:
    f.write('chi,N_eq,N_pole,stage,grid\n')
    for r in rows:
        f.write(f"{r['chi']:.9f},{r['N_eq']:.9f},{r['N_pole']:.9f},{stage(r)},{'x'.join(str(g) for g in r['grid'])}\n")
md = ['# Data of electromagnetic/continuation.pdf: the computed family in the (chi, N_eq) plane', '',
      f"Rows: tidal_ads/nonpert/results/thermal_combined_fine.pkl, {len(rows)} converged solutions: {len(A)} stepped in chi "
      f"(grid 96x72x57, chi {A[0]['chi']:.3f}-{A[-1]['chi']:.3f}), {len(B)} stepped in ln N_eq (grid 80x112x71, chi "
      f"{B[0]['chi']:.5f}-{B[-1]['chi']:.5f}, N_eq {B[0]['N_eq']:.4f}-{B[-1]['N_eq']:.4f}). Start: the exact static shell, N_eq = 1/3. "
      'All rows in continuation_data.csv. Produced by `tidal_ads/figures/fig_continuation_thermal.py`.', '',
      '| chi | N_eq | stage |', '|---|---|---|']
md += [f"| {r['chi']:.5f} | {r['N_eq']:.5f} | {stage(r)} |" for r in rows[::8] + [rows[-1]]]
open(os.path.join(OUT, 'continuation_data.md'), 'w').write('\n'.join(md) + '\n')
print(md[2])
