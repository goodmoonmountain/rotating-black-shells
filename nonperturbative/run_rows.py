"""Family rows at chosen spins: python3 run_rows.py Ns Ny tag chi1,chi2,...  ->  results/<tag>_<Ns>_<Ny>.pkl
(natural continuation in chi from 0, resumable via results/<tag>_<Ns>_<Ny>_ckpt.pkl)"""
import sys, pickle
from continuation import chi_stage
Ns, Ny, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rec = sorted(float(c) for c in sys.argv[4].split(','))
sh, U, a, b, rows = chi_stage(Ns, Ny, chi_end=max(rec), record=rec, checkpoint=f"results/{tag}_{Ns}_{Ny}_ckpt.pkl")
pickle.dump(rows, open(f"results/{tag}_{Ns}_{Ny}.pkl", "wb")); print("done", len(rows))
