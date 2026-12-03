"""Kinetic prediction kappa = 3/4: in the Einstein frame (unit static R x S^2), D = (1/2)(p_Theta - p_phi) (Landau
rest frame) vs eps_L * (1/2)(Hess_ThTh - Hess_phph) of f = ln(T|xi|), T = eps_L^(1/3), |xi| = sqrt(1 - Om_L^2 s^2)
(Om_L = local Landau angular velocity on the unit sphere). With u = cos Theta: (1/2)(f_ThTh - cot f_Th) = (1/2) s^2 f_uu.
    python3 kappa_einstein.py -> results/kappa_einstein.txt"""
import pickle, numpy as np
from shell_stress import ShellStress
from kinetic import einstein_frame
Cheb = np.polynomial.chebyshev.Chebyshev
R = pickle.load(open('../nonperturbative/results/family_56_32.pkl', 'rb'))
L = ["# chi | single kappa_hat fitted over the shell (Einstein frame), for f = ln(T|xi|) and f = ln(|xi|/T); kinetic: 3/4 for ln(T|xi|)"]
for row in R:
    if round(row['chi'], 2) not in (0.02, 0.04, 0.06, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9): continue
    st = ShellStress(row, 56, 32); ef = einstein_frame(st); Dt = ef['data']; u = np.cos(ef['Theta']); s = np.sin(ef['Theta'])
    epsL, D, v = [], [], []
    for e, j, pT, pP in zip(Dt['eps'], Dt['j'], Dt['pT'], Dt['pP']):
        # Landau boost in the (tau, phi) plane: T^{ab} = [[e, j], [j, pP]]; eigen of T^a_b with eta = diag(-1, 1)
        Tm = np.array([[-e, -j], [j, pP]])                 # T^a_b = T^{ac} eta_cb
        w, V = np.linalg.eig(Tm); k = int(np.argmin([V[:, i] @ np.diag([-1, 1]) @ V[:, i] for i in range(2)]))
        vv = V[1, k] / V[0, k]; epsL.append(-w[k].real); pphiL = w[1 - k].real
        D.append(0.5 * (pT - pphiL)); v.append(vv.real)
    epsL, D, v = map(np.array, (epsL, D, v))
    OmL = v / s
    out = []
    for sg in (+1, -1):          # +1: ln(T|xi|) (Tolman violation); -1: ln(|xi|/T)
        f = sg * np.log(epsL) / 3 + 0.5 * np.log(1 - (OmL * s)**2)
        F = Cheb.fit(u, f, len(u) - 1, domain=[-1, 1]); Hh = 0.5 * s**2 * F.deriv(2)(u)
        A = (epsL * Hh)[3:-3]; c = np.sum(A * D[3:-3]) / np.sum(A * A); r = c * A - D[3:-3]
        out.append(f"kappa {c:.5f} (shape residual {np.sqrt(np.mean(r**2) / np.mean(D[3:-3]**2)):.1e})")
    L.append(f"{st.chi:.2f} | T|xi|: {out[0]}   ||   |xi|/T: {out[1]}")
    print(L[-1], flush=True)
open('results/kappa_einstein.txt', 'w').write('\n'.join(L) + '\n')
