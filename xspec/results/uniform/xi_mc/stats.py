"""Table VII numbers (tab:propagation of the earlier draft) from mc2.npz: median and 16/84 percentiles of Kerr a* and chi,
fractions below / in / above the gap, sigma(ln xi).   python3 stats.py [file.npz]   (default mc2.npz next to this script)"""
import os, sys, numpy as np
F = sys.argv[1] if len(sys.argv) > 1 else 'mc2.npz'
d = np.load(F if os.path.isabs(F) else os.path.join(os.path.dirname(os.path.abspath(__file__)), F))
for s in ('lmcx1', 'cygx1'):
    a, c, g = d[f'{s}_a'], d[f'{s}_chi'], d[f'{s}_gap']
    x = np.log(d[f'{s}_D']*d[f'{s}_f']**2/d[f'{s}_M'])
    q = lambda v: (lambda p: f'{p[1]:.3f} +{p[2]-p[1]:.3f} -{p[1]-p[0]:.3f}')(np.percentile(v, [16, 50, 84]))
    fr = [np.mean(a < g[0]), np.mean((a >= g[0]) & (a <= g[1])), np.mean(a > g[1])]
    print(f"{s}: sigma(ln xi) {x.std():.3f}  Kerr {q(a)}  chi {q(c)}  below/in/above {' / '.join(f'{100*v:.0f}' for v in fr)}%  gap {g[0]:.4f}-{g[1]:.4f}")
