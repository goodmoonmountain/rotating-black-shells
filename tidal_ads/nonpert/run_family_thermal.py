"""Thermal (tidal-AdS) black-shell family, non-perturbatively:  python3 run_family_thermal.py Ns Ny Nu [chi_max=0.95] [matter]
Natural continuation in chi with the production driver (nonperturbative/continuation.chi_stage) and ThermalShell.
Writes results/family_<matter>_<Ns>_<Ny>_<Nu>.txt (invariants + tide coefficients) and .pkl (rows with solutions).
chi grid as the production run_family.py: 0.02..0.3 in steps of 0.02, then 0.31..chi_max in steps of 0.01."""
import os, sys, pickle, functools, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from system_thermal import ThermalShell
from continuation import chi_stage

Ns, Ny, Nu = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
cmax = float(sys.argv[4]) if len(sys.argv) > 4 else 0.95
matter = sys.argv[5] if len(sys.argv) > 5 else 'thermal'
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
Kenv = os.environ.get('K')                       # number of tide modes (default Ny // 4); in the tag only if set
tag = f"{matter}_{Ns}_{Ny}_{Nu}" + (f"_K{Kenv}" if Kenv else '')
chis = [round(c, 4) for c in np.concatenate([np.arange(0.02, 0.301, 0.02), np.arange(0.31, cmax + 1e-9, 0.01)])]
cls = functools.partial(ThermalShell, Nu=Nu, matter=matter, K=int(Kenv) if Kenv else None)
t0 = time.time()
log = lambda m: print(m, flush=True)
sh, U, a, b, rows = chi_stage(Ns, Ny, chi_end=max(chis), record=chis, cls=cls, log=log,
                              checkpoint=os.path.join(HERE, 'results', f"family_{tag}_ckpt.pkl"))
for r in rows:
    sh.set_beta(r['beta']); d = sh.unpack(np.array(r['U']))
    if matter == 'thermal':
        r['tm'] = np.array(d['tm']); r['wm'] = np.array(d['wm']); r['C'], r['OL'] = (float(v) for v in d['cc'])
        # lapse on the shell: production invariants use the pure-AdS relation N = At R; with the tide N = At R e^T
        T = np.array(d['T']); r['N_eq'] *= float(np.exp(T[sh.jeq])); r['N_pole'] *= float(np.exp(T[0]))
keys = ['chi', 'M2_ratio', 'J3_ratio', 'M4_ratio', 'Ceq', 'Cpol', 'Area', 'N_eq', 'N_pole', 'OmM', 'smarr', 'fmin', 'chi_axis']
with open(os.path.join(HERE, 'results', f"family_{tag}.txt"), "w") as fh:
    fh.write(" ".join(keys + (['tau2', 'OL'] if matter == 'thermal' else [])) + "\n")
    for r in rows:
        ext = [r['tm'][0], r['OL']] if matter == 'thermal' else []
        fh.write(" ".join(f"{v:.10f}" for v in [r[k] for k in keys] + ext) + "\n")
pickle.dump(rows, open(os.path.join(HERE, 'results', f"family_{tag}.pkl"), "wb"))
print(f"wrote results/family_{tag}.txt and .pkl ({len(rows)} rows, {time.time()-t0:.0f}s)")
