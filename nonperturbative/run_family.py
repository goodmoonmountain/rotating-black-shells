"""The black-shell family at moderate and high spin: python3 run_family.py Ns Ny [chi_max=0.92]
Natural continuation in chi; writes results/family_<Ns>_<Ny>.txt (table of invariants) and .pkl (rows with solutions).
Reference: (80,72), with (80,64) and (72,64) for the error (see README, resolution guide). chi grid: 0.02..0.3 in steps
of 0.02, then 0.31..chi_max in steps of 0.01."""
import sys, os, pickle, numpy as np
from continuation import chi_stage
Ns, Ny = int(sys.argv[1]), int(sys.argv[2]); cmax = float(sys.argv[3]) if len(sys.argv) > 3 else 0.92
os.makedirs('results', exist_ok=True)
chis = [round(c, 4) for c in np.concatenate([np.arange(0.02, 0.301, 0.02), np.arange(0.31, cmax + 1e-9, 0.01)])]
sh, U, a, b, rows = chi_stage(Ns, Ny, chi_end=max(chis), record=chis, checkpoint=f"results/family_{Ns}_{Ny}_ckpt.pkl")
keys = ['chi', 'M2_ratio', 'J3_ratio', 'M4_ratio', 'Ceq', 'Cpol', 'Area', 'N_eq', 'N_pole', 'OmM', 'smarr', 'fmin', 'chi_axis']
with open(f"results/family_{Ns}_{Ny}.txt", "w") as fh:
    fh.write(" ".join(keys) + "\n")
    for r in rows: fh.write(" ".join(f"{r[k]:.10f}" for k in keys) + "\n")
pickle.dump(rows, open(f"results/family_{Ns}_{Ny}.pkl", "wb"))
print(f"wrote results/family_{Ns}_{Ny}.txt and .pkl ({len(rows)} rows)")
