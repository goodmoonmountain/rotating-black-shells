"""Iron-line fit of the thermal shells at 320x192 (i = 27.5 deg) with 200, 400 and 800 redshift bins, for the band drawn
around the iron-line curve of the electromagnetic paper Fig. fig:fit27 (the paper's value is the 400-bin fit of fit_disk.py).
Uses the 320x192 shell and Kerr images in tidal_ads/results/disk (Kerr: 27 production spins + 0.55, 0.65, 0.725).
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/raytracing/line_binning_320.py
Writes tidal_ads/results/disk/fit_320x192_i27.5_binning.pkl: rows {chi, a_fe: {200: a, 400: a, 800: a}}."""
import os, sys, glob, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
D = os.path.join(REPO, 'tidal_ads', 'results', 'disk'); os.environ['DISK_DIR'] = D
sys.path.insert(0, os.path.join(REPO, 'raytracing')); sys.argv = sys.argv[:1]
import fit_disk as F
K = sorted([pickle.load(open(f, 'rb')) for f in glob.glob(os.path.join(D, 'kerr_a*_i27.5_320x192.pkl'))], key=lambda c: c['meta']['spin'])
SH = sorted([pickle.load(open(f, 'rb')) for f in glob.glob(os.path.join(D, 'shell_thermal*_i27.5_320x192.pkl'))], key=lambda c: c['meta']['spin'])
rows = [dict(chi=c['meta']['spin'], a_fe={}) for c in SH]
for nb in (200, 400, 800):
    F.EDGES = np.linspace(0.02, 1.6, nb)
    KL = [(k['meta']['spin'], F.line(k)) for k in K]
    for r, c in zip(rows, SH):
        r['a_fe'][nb] = F.best(F.fit_line(F.line(c), KL))[0]
pickle.dump(dict(rows=rows, kerr_spins=[k['meta']['spin'] for k in K]), open(os.path.join(D, 'fit_320x192_i27.5_binning.pkl'), 'wb'))
for r in rows:
    print(f"{r['chi']:.4f} " + ' '.join(f"{nb}:{r['a_fe'][nb]:.5f}" for nb in (200, 400, 800)))
