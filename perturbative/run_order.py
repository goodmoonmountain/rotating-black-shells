"""One-shot driver:  python3 run_order.py N [dps] [D] [mp|num]   (tidal interior: TidalMP (default) or double-precision TidalNum)
1. exact exterior to a^N (resumes from ernst_ckpt_N{N}.pkl if present; checkpoints every order)
2. high-precision junction (num_mp) -> nummp_N{N}.pkl
3. physical series in chi, coefficient ratios, Pade estimates, figure fig1_a{N}.png
"""
import sys, os, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
N = int(sys.argv[1]); dps = int(sys.argv[2]) if len(sys.argv) > 2 else 30; D = int(sys.argv[3]) if len(sys.argv) > 3 else 20
tidal = sys.argv[4] if len(sys.argv) > 4 else "mp"
import general as G
T0 = time.time()
G.exterior_fw(N); print(f"exterior done ({time.time()-T0:.0f}s)", flush=True)
import num_mp as NM, mpmath, sympy as sp
S = NM.SystemMP(N, D=D, dps=dps, tidal=tidal); v = S.run()
print("tidal interior ranks per order (rank, matrix shape):", S.tid.ranks, flush=True)
vf = {k: float(x) for k, x in v.items()}
Mc = [float(S.extS.asym(n, 1, "U", vf)) for n in range(2, N + 1, 2)]
Jc = [-float(S.extS.asym(n, 2, "V", vf)) for n in range(1, N + 1, 2)]
M2c = [float(S.extS.asym(n, 3, "U", vf)) for n in range(2, N + 1, 2)]
pickle.dump({k: str(x) for k, x in v.items()}, open(f"nummp_N{N}.pkl", "wb"))
a, chi = sp.symbols('a chi')
M = 1 + sum(sp.Float(c, 25) * a**(2 * k + 2) for k, c in enumerate(Mc)); J = sum(sp.Float(c, 25) * a**(2 * k + 1) for k, c in enumerate(Jc)); M2 = sum(sp.Float(c, 25) * a**(2 * k + 2) for k, c in enumerate(M2c))
chiA = sp.series(J / M**2, a, 0, N + 1).removeO()
ainv = chi
for _ in range(6): ainv = sp.expand(sp.series(chi - (chiA.subs(a, ainv) - ainv), chi, 0, N + 1).removeO())
xs = lambda yy: sp.Rational(5, 4) + sum(a**(2 * m) * sum(sp.Float(vf[f"xs{m}_{n}"], 25) * yy**(2 * n) for n in range(m + 1)) for m in range(1, N // 2 + 1))
inchi = lambda e, o: sp.expand(sp.series(sp.series(e, a, 0, o + 1).removeO().subs(a, ainv), chi, 0, o + 1).removeO())
rp = inchi((xs(1) + M) / M, N); re = inchi((xs(0) + M) / M, N); ratio = inchi(M2 / (-M**3 * (J / M**2)**2), N - 2)
cp = [float(rp.coeff(chi, k)) for k in range(0, N + 1, 2)]; ce = [float(re.coeff(chi, k)) for k in range(0, N + 1, 2)]
print("M  =", Mc); print("J  =", Jc); print("M2 =", M2c)
print("r_pole/M coefficients in chi^2:", cp); print("r_eq/M   coefficients in chi^2:", ce)
print("M2/M2Kerr coefficients in chi^2:", [float(ratio.coeff(chi, k)) for k in range(0, N - 1, 2)])
print("pole ratios c_{n+1}/c_n:", [cp[i + 1] / cp[i] for i in range(1, len(cp) - 1)])
print("eq   ratios c_{n+1}/c_n:", [ce[i + 1] / ce[i] for i in range(1, len(ce) - 1)])
import numpy as np
def pade(c, L, Mm):
    A = np.array([[c[L + 1 + i - 1 - j] if 0 <= L + 1 + i - 1 - j < len(c) else 0 for j in range(Mm)] for i in range(Mm)]); b = np.array([-c[L + 1 + i] for i in range(Mm)])
    q = [1] + list(np.linalg.solve(A, b)); p = [sum(c[k - j] * q[j] for j in range(0, min(k, Mm) + 1)) for k in range(L + 1)]
    return (lambda t: sum(p[k] * t**k for k in range(L + 1)) / sum(q[k] * t**k for k in range(Mm + 1))), np.roots(q[::-1])
K = len(cp) - 1
for lab, c in (("pole", cp), ("eq", ce)):
    for (L, Mm) in [(K // 2, K - K // 2), (K - 1, 1), (1, K - 1)]:
        P, roots = pade(c, L, Mm)
        print(f"{lab} Pade[{L}/{Mm}]: r(chi=1)={P(1.0):.4f}  r(0.9)={P(0.81):.4f}  r(0.8)={P(0.64):.4f}  denominator roots in chi^2: {np.round(roots, 3)}")
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
x = np.linspace(0, 1, 400); t = x**2
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for c, col, lab in ((cp, 'b', 'pole'), (ce, 'r', 'equator')):
    ax.plot(x, sum(c[j] * t**j for j in range(len(c))), col + '-', lw=1.6, label=f'{lab}: series to $a^{{{N}}}$')
    ax.plot(x, pade(c, K // 2, K - K // 2)[0](t), col + '--', lw=1.2, label=f'{lab}: Padé')
ax.plot(x, 1 + np.sqrt(1 - x**2), 'k-', lw=1.5, label='Kerr horizon'); ax.plot(x, 2 * np.ones_like(x), 'k--', lw=1.2, label='Kerr ergosphere (equator)')
ax.set_xlabel(r'$\chi=J/M^2$'); ax.set_ylabel('r/M'); ax.set_xlim(0, 1); ax.set_ylim(0.9, 2.4); ax.grid(alpha=.3); ax.legend(fontsize=8, loc='lower left')
fig.tight_layout(); fig.savefig(f'fig1_a{N}.png', dpi=160); print(f"figure written: fig1_a{N}.png  (total {time.time()-T0:.0f}s)")
