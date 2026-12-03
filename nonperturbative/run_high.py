"""Extra family rows across the inner-edge jump and up to the energy-condition limit:
python3 run_high.py Ns Ny  ->  results/high_<Ns>_<Ny>.pkl"""
import sys, pickle
from continuation import chi_stage
Ns, Ny = int(sys.argv[1]), int(sys.argv[2])
rec = [0.85, 0.86, 0.87, 0.88, 0.89, 0.90, 0.91, 0.92, 0.93, 0.938]
sh, U, a, b, rows = chi_stage(Ns, Ny, chi_end=0.938, record=rec, checkpoint=f"results/high_{Ns}_{Ny}_ckpt.pkl")
pickle.dump(rows, open(f"results/high_{Ns}_{Ny}.pkl", "wb")); print("done", len(rows))
