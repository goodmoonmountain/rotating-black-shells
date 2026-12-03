"""paper App. convergence (constant small-spin offset).   python3 comparison/offset_small_spin.py > comparison/results/offset_small_spin.txt
series (N14, chi-series) minus nonperturbative M2/M2K and J3/J3K at small spin, on every stored family grid."""
import sys, glob, os, pickle, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(ROOT, 'comparison'))
import pert_reader as P
S = P.series(14)
files = sorted(glob.glob(os.path.join(ROOT, 'nonperturbative/results/family_*_*.pkl')))
files = [f for f in files if 'ckpt' not in f]
print("grid      chi   dM2(series-np)  dJ3(series-np)  dReq/M? (n/a)")
for f in files:
    R = pickle.load(open(f, 'rb')); g = os.path.basename(f)[7:-4]
    for c in (0.1, 0.2, 0.3, 0.45):
        r = [x for x in R if abs(x['chi'] - c) < 1e-9]
        if not r: continue
        r = r[0]
        print(f"{g:8s} {c:4.2f}  {P.evaluate(S['M2_ratio'], c) - r['M2_ratio']:+.2e}        {P.evaluate(S['J3_ratio'], c) - r['J3_ratio']:+.2e}")
