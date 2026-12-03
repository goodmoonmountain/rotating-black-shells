"""VLBI ring analysis (raytracing/vlbi_ring.py, unchanged) on the thermal rings of images_thermal.py.
    python3 tidal_ads/raytracing/vlbi_thermal.py [refit|report]     (venv blackshell; spawns 6 workers like production)
Reads tidal_ads/results/images/vlbi/ring_thermal_*.pkl and the thermal band runs tidal_ads/results/images/shell_bands_*.pkl;
writes tidal_ads/results/images/vlbi/vlbi_ring.{pkl,txt}. Plots: `python3 tidal_ads/raytracing/vlbi_thermal.py plot`
(raytracing/plot_vlbi_ring.py unchanged -> tidal_ads/results/images/vlbi/vlbi_ring_*.png)."""
import os, sys, glob, pickle, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
IMG = os.path.join(REPO, 'tidal_ads', 'results', 'images')
os.environ['VLBI_DIR'] = os.path.join(IMG, 'vlbi')               # read by vlbi_ring at import (also in the spawned workers)
sys.path.insert(0, os.path.join(REPO, 'raytracing'))
import numpy as np
import vlbi_ring as v
assert v.D == os.path.join(IMG, 'vlbi'), v.D


def band_widths(chi, incd):
    """as vlbi_ring.band_widths, from the thermal band runs"""
    fs = sorted(glob.glob(os.path.join(IMG, f'shell_bands_chi{chi:g}_i{incd:g}_*.pkl')))
    if not fs:
        return None
    b = pickle.load(open(fs[0], 'rb'))
    w = {s: [b[s]['outer'][n] - b[s]['inner'][n] for n in (1, 2)] for s in ('shell', 'kerr')}
    return dict(phi=b['phi'], w=w, limb=b['shell'].get('limb', np.zeros(len(b['phi']), bool)), N_out=b['shell'].get('N_out'))
v.band_widths = band_widths

if __name__ == '__main__':
    sys.modules['__main__']._job = v._job; sys.modules['__main__']._refit_job = v._refit_job
    a = sys.argv[1] if len(sys.argv) > 1 else ''
    if a == 'refit': v.refit()
    elif a == 'report': v.report(pickle.load(open(os.path.join(v.D, 'vlbi_ring.pkl'), 'rb')))
    elif a == 'plot': runpy.run_path(os.path.join(REPO, 'raytracing', 'plot_vlbi_ring.py'), run_name='__main__')
    else: v.main()
