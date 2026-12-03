"""Clean, converged rows of the thermal branch near extremality from the two fine-grid runs.
    python3 table_fine.py [fine=80_112_71_K34] [coarse=72_96_61_K30] [tol_clean=1e-3] [tol_conv=1e-6]
Reported rows are those of the FINE run; the convergence estimate of each is |fine - coarse| with the coarse run interpolated
(cubic, in ln N_eq) to the fine row's N_eq, for chi, M2/M2Kerr, J3/J3Kerr, M4/M4Kerr. A row is listed as clean if aniso,
tolman_flat and OmL_flat of BOTH runs are < tol_clean, and as converged if all four differences are < tol_conv.
Writes results/fine_rows.{csv,md} (all fine rows, with flags) and results/fine_clean.pkl (clean + converged fine rows, U in the
ThermalShell layout of grid (Ns, Ny, Nu) with K tides)."""
import os, sys, pickle
import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
a = sys.argv[1:]
fine_tag = a[0] if len(a) > 0 else '80_112_71_K34'; coarse_tag = a[1] if len(a) > 1 else '72_96_61_K30'
tol_clean = float(a[2]) if len(a) > 2 else 1e-3; tol_conv = float(a[3]) if len(a) > 3 else 1e-6
F = pickle.load(open(os.path.join(RES, f'limit_fine_{fine_tag}.pkl'), 'rb'))
C = pickle.load(open(os.path.join(RES, f'limit_fine_{coarse_tag}.pkl'), 'rb'))
C = sorted([r for r in C if r['aniso'] < 1e-2], key=lambda r: np.log(r['N_eq']))   # broken coarse rows (aniso ~ 1) would bend the spline
x = np.log([r['N_eq'] for r in C])
qs = ['chi', 'M2_ratio', 'J3_ratio', 'M4_ratio']
cl = ['aniso', 'tolman_flat', 'OmL_flat']
spl = {q: CubicSpline(x, [r[q] for r in C]) for q in qs + cl}
out, keep = [], []
for r in sorted(F, key=lambda r: -r['N_eq']):
    lx = np.log(r['N_eq'])
    inside = x[0] <= lx <= x[-1]
    d = {q: abs(r[q] - float(spl[q](lx))) if inside else np.nan for q in qs}
    cc = {q: float(spl[q](lx)) if inside else np.nan for q in cl}
    clean = all(r[q] < tol_clean for q in cl) and all(cc[q] < tol_clean for q in cl)
    conv = inside and all(d[q] < tol_conv for q in qs)
    out.append((r, d, cc, clean, conv))
    if clean and conv: keep.append(r)
hdr = ['chi', 'N_eq', 'M2_ratio', 'J3_ratio', 'M4_ratio', 'aniso', 'tolman_flat', 'OmL_flat',
       'coarse_aniso', 'd_chi', 'd_M2r', 'd_J3r', 'd_M4r', 'clean', 'converged']
fmt = lambda v: f"{v:.10f}" if isinstance(v, float) and abs(v) > 0.1 else (f"{v:.2e}" if isinstance(v, float) else str(v))
with open(os.path.join(RES, 'fine_rows.csv'), 'w') as fh:
    fh.write(','.join(hdr) + '\n')
    for r, d, cc, c1, c2 in out:
        vals = [r['chi'], r['N_eq'], r['M2_ratio'], r['J3_ratio'], r['M4_ratio'], r['aniso'], r['tolman_flat'], r['OmL_flat'],
                cc['aniso'], d['chi'], d['M2_ratio'], d['J3_ratio'], d['M4_ratio']]
        fh.write(','.join(f"{float(v):.12g}" for v in vals) + f",{int(c1)},{int(c2)}\n")
with open(os.path.join(RES, 'fine_rows.md'), 'w') as fh:
    fh.write(f"# Thermal branch near extremality: fine grid {fine_tag} vs {coarse_tag}\n\n"
             f"Clean: aniso, Tolman and Omega_L flatness < {tol_clean:g} on both grids. Converged: |fine - coarse| < {tol_conv:g} in "
             f"chi and the three multipole ratios (coarse interpolated in ln N_eq). Here chi is the spin J/M^2.\n\n")
    fh.write('| ' + ' | '.join(hdr) + ' |\n|' + '---|' * len(hdr) + '\n')
    for r, d, cc, c1, c2 in out:
        vals = [float(r['chi']), float(r['N_eq']), float(r['M2_ratio']), float(r['J3_ratio']), float(r['M4_ratio']), float(r['aniso']),
                float(r['tolman_flat']), float(r['OmL_flat']), cc['aniso'], d['chi'], d['M2_ratio'], d['J3_ratio'], d['M4_ratio']]
        fh.write('| ' + ' | '.join(fmt(v) for v in vals) + f" | {'yes' if c1 else 'no'} | {'yes' if c2 else 'no'} |\n")
pickle.dump(keep, open(os.path.join(RES, 'fine_clean.pkl'), 'wb'))
print(f"{len(out)} fine rows; clean and converged: {len(keep)}" +
      (f", up to chi = {keep[-1]['chi']:.6f} (N_eq = {keep[-1]['N_eq']:.5f})" if keep else ''))
