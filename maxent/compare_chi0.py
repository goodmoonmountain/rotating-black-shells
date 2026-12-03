"""Compare the analytic chi = 0 second variation (second_variation_static.py) with a numerical Hessian (hess_thermal.py pkl)
in the code's own tide basis: T modes P_2k(y) - P_2k(0) <-> l = 2k one to one; W modes P_2k(y) - P_2k(0) = sum over odd l of
C_lk P_l'(y) (l = 1 is gauge), so the prediction for the W block is C^T D C.
    python3 compare_chi0.py results/hess_thermal_chi<...>.pkl"""
import sys, re, pickle, numpy as np
from numpy.polynomial import legendre as NLg
from scipy.integrate import solve_ivp
d = pickle.load(open(sys.argv[1], 'rb')); K = d['m']; H = d['H']
R0, eps0 = 2.25, 2 / (27 * np.pi)
DT = {int(l.split()[0]): float(l.split()[-1]) for l in open('results/second_variation_static.txt') if re.match(r'^ +\d+ +[+-]\d\.\d+e', l)}
def DW(l):
    rhs = lambda rr, y: [y[1], (l * (l + 1) * rr - 4) / (rr**2 * (rr - 2)) * y[0]]
    s = solve_ivp(rhs, [2000.0, R0], [2000.0**(-l), -l * 2000.0**(-l - 1)], rtol=1e-12, atol=1e-300, method='DOP853')
    Lam = s.y[1, -1] / s.y[0, -1] / 3 - (l + 1) / R0; om = 2 / (3 * eps0) * (Lam / (16 * np.pi) - eps0)
    return -9 * R0**2 * om * (1 + om) * l * (l + 1) / (2 * l + 1)
yq, wq = NLg.leggauss(120)
Pl = lambda l, x: NLg.legval(x, [0] * l + [1]); dPl = lambda l, x: NLg.legval(x, NLg.legder([0] * l + [1]))
ls = list(range(3, 2 * K + 2, 2)); C = np.array([[np.sum(wq * (1 - yq**2) * Pl(2 * k, yq) * dPl(l, yq)) / (2 * l * (l + 1) / (2 * l + 1))
                                                   for k in range(1, K + 1)] for l in ls])
pT = np.sort([DT[2 * k] for k in range(1, K + 1)])[::-1]; pW = np.sort(np.linalg.eigvalsh(C.T @ np.diag([DW(l) for l in ls]) @ C))[::-1]
nT = np.sort(np.linalg.eigvalsh(H[:K, :K]))[::-1]; nW = np.sort(np.linalg.eigvalsh(H[K:, K:]))[::-1]
print(f"chi {d['chi']:.4f}, grid {d['grid']}, K {K}; T-W coupling in the numerical Hessian: {np.abs(H[:K, K:]).max():.1e}")
print("   T: analytic   numerical  rel        W: analytic   numerical  rel")
for a, b, c, e in zip(pT, nT, pW, nW): print(f"     {a:+10.4f} {b:+10.4f} {abs(a/b-1):.1e}        {c:+10.4f} {e:+10.4f} {abs(c/e-1):.1e}")
