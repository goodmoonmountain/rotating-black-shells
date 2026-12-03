"""Minimum redshift factor g_min of the ray-traced disk images, Kerr vs black shell.

Backs: the earlier draft ~L1877 (iron line: "minimum redshift factor 0.06-0.08 once its disk reaches the surface, against 0.27
for Kerr at a* = 0.9").
g_min is defined as in fit_disk.py (column g_min of results/disk/fit_160x96_i*.txt): the smallest g = E_obs/E_emit over the
pixels of the 160x96 image (inner image, rho <= 60 M, camera at 1000 M) that hit the disk, np.nanmin(c['g']). It is a
pixel minimum, so it depends slightly on the screen sampling near the inner edge (the true infimum is at the edge itself).
Reads every results/disk/{kerr,shell}_*_i<inc>_160x96.pkl (not in git; ~580 MB, see README) for the given inclinations.

    source ~/.venvs/blackshell/bin/activate && python3 disk_gmin.py [inc,...]     (from raytracing/; default 27.5; ~10 s)
    -> results/disk/gmin_160x96.txt
"""
import os, sys, glob, re, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, 'results', 'disk')
incs = [v for v in (sys.argv[1].split(',') if len(sys.argv) > 1 else ['27.5'])]
out = ["Minimum redshift factor g_min over the disk pixels of the 160x96 images (disk_gmin.py; as fit_disk.py's g_min column)."]
for inc in incs:
    out += ["", f"inclination {inc} deg", f"  {'model':34s} {'spin':>8s} {'edge':>8s} {'r_in/M':>8s} {'g_min':>8s}"]
    rows = []
    for fn in glob.glob(os.path.join(D, f'*_i{inc}_160x96.pkl')):
        c = pickle.load(open(fn, 'rb')); b = os.path.basename(fn)[:-4]
        spin = float(re.search(r'(?:_a|chi)([0-9.]+)_i', b).group(1))
        rows.append((0 if b.startswith('kerr') else 1, spin, b.split('_i')[0], c['edge'].get('kind', 'isco'), float(c['edge']['r']),
                     float(np.nanmin(c['g']))))
    for k, s, nm, ek, r, g in sorted(rows):
        out.append(f"  {nm:34s} {s:8.5f} {ek:>8s} {r:8.4f} {g:8.4f}")
    sh = [g for k, s, nm, ek, r, g in rows if k == 1 and ek == 'surface']
    if sh:
        out.append(f"  black shell, disk edge at the surface (chi > chi_2): g_min = {min(sh):.4f}-{max(sh):.4f}")
    kk = {round(s, 5): g for k, s, nm, ek, r, g in rows if k == 0}
    for a in (0.9, 0.95, 0.97, 0.98, 0.998):
        if a in kk:
            out.append(f"  Kerr a = {a}: g_min = {kk[a]:.4f}")
out += ["", "paper ~L1877: shell 0.06-0.08 (disk edge at the surface), Kerr 0.27 at a* = 0.9 (27.5 deg)"]
open(os.path.join(D, 'gmin_160x96.txt'), 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
