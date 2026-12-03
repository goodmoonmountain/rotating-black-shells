import pickle, numpy as np
from continuation import chi_stage
rec = sorted(set(np.round(np.r_[np.arange(0.90, 0.9501, 0.005), np.arange(0.935, 0.9401, 0.001)], 4)))
for Ns, Ny in ((64, 32), (72, 36), (80, 40)):
    sh, U, a, b, rows = chi_stage(Ns, Ny, chi_end=0.95, record=list(rec),
                                  checkpoint=f'results/ckpt_gap_{Ns}_{Ny}.pkl')
    pickle.dump(rows, open(f'results/gap_{Ns}_{Ny}.pkl', 'wb'))
    print(Ns, Ny, 'done:', [round(r['chi'], 4) for r in rows])
