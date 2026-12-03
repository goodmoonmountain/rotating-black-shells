"""paper Sec. extremal: 1 - M2/M2^Kerr near the limit on several grids.   python3 checks/limit_deficit.py > results/limit_deficit.txt
1 - M2/M2Kerr near extremality from stored limit runs (and family_80_72 at chi = 0.9)."""
import pickle, numpy as np
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
R0 = os.path.join(ROOT, 'nonperturbative/results/')
F = pickle.load(open(R0 + 'family_80_72.pkl', 'rb')); r = min(F, key=lambda r: abs(r['chi'] - 0.9))
print(f"family_80_72 chi={r['chi']:.4f}: 1-M2/M2K = {1 - r['M2_ratio']:.4e}")
G = {}
for g in ('96_64', '80_56', '88_64', '88_44'):
    G[g] = sorted([r for r in pickle.load(open(R0 + f'limit_{g}.pkl', 'rb')) if 'U' in r], key=lambda r: r['chi'])
print("nearest row per grid:  target | " + " | ".join(f"limit_{g}: chi, N_eq, 1-M2r" for g in G))
for c in (0.99, 0.997, 0.998, 0.999, 0.9995):
    out = []
    for g, R in G.items():
        r = min(R, key=lambda r: abs(r['chi'] - c)); out.append(f"{r['chi']:.6f} {r['N_eq']:.5f} {1 - r['M2_ratio']:.3e}")
    print(f"  {c:.4f} | " + " | ".join(out))
print("\nrows with |chi - 0.9995| <= 2e-4:")
for g, R in G.items():
    v = np.array([1 - r['M2_ratio'] for r in R if abs(r['chi'] - 0.9995) <= 2e-4]); nn = [r['N_eq'] for r in R if abs(r['chi'] - 0.9995) <= 2e-4]
    if len(v): print(f"  limit_{g}: n={len(v)}  1-M2r median {np.median(v):.3e}  range [{v.min():.3e}, {v.max():.3e}]  N_eq range [{min(nn):.4f}, {max(nn):.4f}]")
    else: print(f"  limit_{g}: no rows (max chi {R[-1]['chi']:.5f})")
# smoothed: fit ln(1-M2r) vs ln N_eq (cubic) on 96_64 for N_eq < 0.03, excluding transient 0.0105-0.0125 as limit_summary does
for g in ('96_64', '80_56'):
    R = G[g]; N = np.array([r['N_eq'] for r in R]); y = np.array([1 - r['M2_ratio'] for r in R]); ch = np.array([r['chi'] for r in R])
    k = (N < 0.03) & ~((N > 0.0105) & (N < 0.0125)) & (y > 0)
    p = np.polyfit(np.log(N[k]), np.log(y[k]), 3); s = np.std(np.log(y[k]) - np.polyval(p, np.log(N[k])))
    pc = np.polyfit(np.log(N[k]), np.log(1 - ch[k]), 3)
    for c in (0.997, 0.998, 0.999, 0.9995):
        from scipy.optimize import brentq
        n0 = np.exp(brentq(lambda t: np.polyval(pc, t) - np.log(1 - c), np.log(N[k].min()) - 0.2, np.log(0.03)))
        print(f"  smooth {g}: chi={c}: N_eq={n0:.5f}  1-M2r = {np.exp(np.polyval(p, np.log(n0))):.3e}  (rms scatter in ln: {s:.3f})")
