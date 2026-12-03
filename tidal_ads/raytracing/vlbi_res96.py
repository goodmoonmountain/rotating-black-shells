"""Ring-resolution check of the VLBI residual (paper Sec. IX todo): the critical curve at high spin and inclination recomputed
on the 96x72x57 production rows (tidal_ads/nonpert/results/thermal_combined.pkl), to compare with the 56x32 rings of fig:vlbi
(tidal_ads/results/images/vlbi/ring_thermal_56x32_chi*.pkl). One process per (chi, inc), each writing its own directory so
parallel jobs at the same chi do not overwrite each other's pickle.
    python3 tidal_ads/raytracing/vlbi_res96.py <chi> <inc>
Output: tidal_ads/results/images/vlbi_res96/c<chi>_i<inc>/ring_thermal_96x72_chi<chi>.pkl (layout of run_vlbi_ring.py)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, 'raytracing'))
import images_thermal as it
import run_vlbi_ring as m
chi, inc = float(sys.argv[1]), sys.argv[2]
Ns, Ny = it.grid_of(chi); assert (Ns, Ny) == (96, 72), (Ns, Ny)
m.load_rows = it.load_rows
# progress: every chunk of 180 rays is logged with the chunks done out of the expected total (coarse scan 64, bisection to
# 1e-9 M ~27, limb test 3: ~94), the stage, the time of that chunk, elapsed time and a linear ETA
import time, math, numpy as np
import limb_onset as lo
_T0 = time.time(); _done = [0]
_TOTAL = lo.NSCAN + math.ceil(math.log2((lo.RHO_HI - lo.RHO_LO) / (lo.NSCAN - 1) / lo.TOL)) + 3
_init = m.Classifier.__init__
def _init2(self, *a, **k):
    _init(self, *a, **k); tr = self.tracer
    def traced(y0):
        t = time.time(); o = tr(y0); _done[0] += 1; d = _done[0]
        stage = 'coarse scan' if d <= lo.NSCAN else ('bisection' if d <= _TOTAL - 3 else 'limb test')
        el = time.time() - _T0; frac = min(d / _TOTAL, 0.999)
        print(f"PROGRESS {d:3d}/{_TOTAL} ({100 * frac:4.1f}%) {stage:11s} chunk {time.time() - t:5.1f} s | "
              f"elapsed {el / 60:5.1f} min | ETA {el / frac * (1 - frac) / 60:5.1f} min", flush=True)
        return o
    self.tracer = traced
m.Classifier.__init__ = _init2
m.OUT = os.path.join(REPO, 'tidal_ads', 'results', 'images', 'vlbi_res96', f'c{chi:g}_i{inc}'); os.makedirs(m.OUT, exist_ok=True)
sys.argv = [sys.argv[0], 'thermal', str(Ns), str(Ny), str(chi), inc]
m.main()
