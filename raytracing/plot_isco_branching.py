"""Prograde circular-orbit structure vs spin, black shell vs Kerr, through the branching region.

For each stored solution (family, onset, branch, high; 56x32) the turning points of the circular-orbit energy E_c(r)
(isco.isco) give: the ISCO (outermost minimum), the maximum of E_c (inner edge of the unstable band) when present, and the
surface. Between chi_1 (an inner stable band is born at the surface: dE_c/dr at the surface changes sign) and chi_2 (the
unstable band closes) the stable orbits form two disconnected bands; above chi_2 the disk's inner edge is the surface.
    python3 plot_isco_branching.py     -> results/isco_branching.png, results/isco_branching.txt
"""
import os, sys, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from shell_metric import GridExterior, load_rows
from isco import isco, kerr_isco

rows = {}
for kind in ('family', 'onset', 'branch', 'high'):
    for r in load_rows(kind, 56, 32):
        rows.setdefault(round(r['chi'], 4), r)            # identical rows from different files agree to all digits
R = []
for c in sorted(rows):
    e = isco(GridExterior.from_row(rows[c], 56, 32)); p = e['pro']
    rmax = [v for v, s in p['turning'] if s == 'max']
    R.append(dict(chi=c, surf=e['r_surf'], kind=p['kind'], r_in=p['r_bl'], rmax=rmax[0] if rmax else np.nan,
                  dE=p['dE_surf'], eff=p['eff']))
ch = np.array([q['chi'] for q in R]); surf = np.array([q['surf'] for q in R]); rmx = np.array([q['rmax'] for q in R])
isc = np.array([q['kind'] == 'isco' for q in R]); rin = np.array([q['r_in'] for q in R]); dE = np.array([q['dE'] for q in R])
# thresholds: chi_1 from the sign change of dE_c/dr at the surface; chi_2 from the closing of the unstable band
j = np.where((dE[:-1] < 0) & (dE[1:] > 0))[0][0]; chi1 = ch[j] - dE[j] * (ch[j + 1] - ch[j]) / (dE[j + 1] - dE[j])
k = np.where(isc[:-1] & ~isc[1:])[0][0]
g2 = (rin - rmx)**2                                        # band width^2 ~ linear in chi near the fold
chi2 = ch[k] - g2[k] * (ch[k] - ch[k - 1]) / (g2[k] - g2[k - 1])
with open(os.path.join(HERE, 'results', 'isco_branching.txt'), 'w') as fh:
    fh.write(f"chi_1 (inner stable band born at the surface) = {chi1:.4f}\nchi_2 (unstable band closes) = {chi2:.4f}\n")
    fh.write(" chi    surface  E_c max   ISCO / inner edge  kind     1-E   | Kerr ISCO\n")
    for q in R:
        fh.write(f"{q['chi']:.4f}  {q['surf']:.4f}  {q['rmax']:.4f}   {q['r_in']:.4f}          {q['kind']:8s} {q['eff']:.4f} | {kerr_isco(q['chi'])['r_bl']:.4f}\n")
print(f"chi_1 = {chi1:.4f}, chi_2 = {chi2:.4f}")

xk = np.linspace(0, 0.95, 600); rk = [kerr_isco(v)['r_bl'] for v in xk]; rh = 1 + np.sqrt(1 - xk**2)
fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
for a, (x0, x1) in zip(ax, ((0, 0.95), (0.79, 0.95))):
    a.plot(xk, rk, 'C0--', lw=1.4, label='Kerr: ISCO'); a.plot(xk, rh, 'k:', lw=1.2, label=r'Kerr: horizon $r_+$')
    a.plot(ch, surf, 'k-', lw=2, label='black shell: surface')
    a.plot(np.concatenate([ch[isc], [chi2]]), np.concatenate([rin[isc], [0.5 * (rin[isc][-1] + rmx[isc][-1])]]), 'C0-', lw=2.4,
           label='black shell: ISCO (outer stable branch)')
    # band ends: born at the surface at chi_1, closes at the fold (chi_2, r_fold) where E_c's maximum and minimum meet
    b = np.isfinite(rmx); kb = np.where(b)[0][-1]; r_fold = 0.5 * (rin[kb] + rmx[kb])
    s1 = np.interp(chi1, ch, surf); cb = np.concatenate([[chi1], ch[b], [chi2]])
    rmax_b = np.concatenate([[s1], rmx[b], [r_fold]]); rin_b = np.concatenate([[np.interp(chi1, ch, rin)], rin[b], [r_fold]])
    surf_b = np.interp(cb, ch, surf)
    a.fill_between(cb, rmax_b, rin_b, color='C1', alpha=0.35, lw=0, label='black shell: unstable band')
    a.fill_between(cb, surf_b, rmax_b, color='C0', alpha=0.18, lw=0, label='black shell: inner stable band')
    a.plot(cb, rmax_b, '-', c='C1', lw=1.2)
    edge_c = np.concatenate([ch[isc], [chi2, chi2], ch[~isc]])
    edge_r = np.concatenate([rin[isc], [r_fold, np.interp(chi2, ch, surf)], surf[~isc]])
    a.plot(edge_c, edge_r, '-', c='C3', lw=1.3, alpha=0.9, label='black shell: inner edge of a thin disk')
    for v in (chi1, chi2):
        a.axvline(v, c='0.4', ls='--', lw=0.9)
    a.set_xlim(x0, x1); a.set_xlabel(r'$\chi=J/M^2$'); a.set_ylabel(r'Boyer–Lindquist radius $r/M$ (equator)'); a.grid(alpha=0.3)
ax[0].axvline(0.938, c='C3', lw=0.8, alpha=0.6); ax[1].axvline(0.938, c='C3', lw=0.8, alpha=0.6)
ax[1].set_ylim(1.25, 2.75)
for v, lab in ((chi1, rf'$\chi_1={chi1:.3f}$' + '\ninner band\nborn'), (chi2, rf'$\chi_2={chi2:.3f}$' + '\nbands\nmerge')):
    ax[1].text(v + 0.002, 2.62, lab, fontsize=8, va='top', color='0.25')
ax[1].text(0.9365, 2.62, 'max spin\n0.938', fontsize=8, va='top', ha='right', color='C3')
ax[0].set_ylim(1.0, 6.2); ax[0].legend(fontsize=8, loc='upper right'); ax[0].set_title('prograde ISCO vs spin', fontsize=10)
ax[1].set_title('zoom on the branching region', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(HERE, 'results', 'isco_branching.png'), dpi=140)
