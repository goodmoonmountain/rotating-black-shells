"""Starting points for the entropy climb: the PURE-AdS shell (all bubble tides zero), by natural continuation in chi
from the static solution. Nothing from the thermal branch is used.
    python3 pure_start.py [Ns Ny Nu]   (default 56 32 25)  ->  results/pure_<Ns>_<Ny>_<Nu>.pkl  (rows at the target spins)
Uses ThermalShell(matter='pure') from tidal_ads/nonpert (imported, not modified): the production model with the
grid reference, whose unknowns are the same as those of matter='fixed' (tides as parameters) used by maxent.py."""
import os, sys, pickle, functools, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tidal_ads', 'nonpert'))
from system_thermal import ThermalShell
from continuation import chi_stage

Ns, Ny, Nu = (int(v) for v in sys.argv[1:4]) if len(sys.argv) > 3 else (56, 32, 25)
TARGETS = [0.1, 0.3, 0.5, 0.7, 0.9]
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
t0 = time.time()
cls = functools.partial(ThermalShell, Nu=Nu, matter='pure')
sh, U, a, b, rows = chi_stage(Ns, Ny, chi_end=max(TARGETS), record=TARGETS, cls=cls, log=lambda m: print(m, flush=True))
rows = [r for r in rows if any(abs(r['chi'] - c) < 1e-9 for c in TARGETS)]
pickle.dump(rows, open(os.path.join(HERE, 'results', f'pure_{Ns}_{Ny}_{Nu}.pkl'), 'wb'))
print(f"wrote results/pure_{Ns}_{Ny}_{Nu}.pkl: chi = {[round(r['chi'], 4) for r in rows]} ({time.time() - t0:.0f} s)")
