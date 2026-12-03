"""Eq. (tolman) of the paper, p_y - p_phi = (3/4) R^2 eps (e_y e_y - e_phi e_phi).DD ln(T|xi|), pointwise at the equator and as a
single coefficient over the shell (paper: reproduced to 5e-5 over the shell at chi = 0.02 and to 0.6% at the equator at 0.1;
6% at 0.3 and a factor 1.6 at 0.8). Evaluated as in kappa_einstein.py, in the Einstein frame (unit static sphere), where the
relation reads (1/2)(p_Theta - p_phi) = kappa eps_L (1/2) s^2 f_uu, f = ln(T|xi|) = (1/3) ln eps_L + (1/2) ln(1 - Om_L^2 s^2),
u = cos(Theta), kinetic value kappa = 3/4.
    python3 tolman_equator.py      -> results/tolman_equator.txt   (~1 min)"""
import os, sys, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from shell_stress import ShellStress
from kinetic import einstein_frame
Cheb = np.polynomial.chebyshev.Chebyshev
R = pickle.load(open(os.path.join(HERE, '..', 'nonperturbative', 'results', 'family_56_32.pkl'), 'rb'))
L = ["# chi | equator: LHS (p_Th-p_ph)/2, RHS with kappa = 3/4, LHS/RHS | kappa fitted over the shell, its deviation from 3/4"]
for c in (0.02, 0.1, 0.3, 0.6, 0.8):
    row = min(R, key=lambda r: abs(r['chi'] - c)); st = ShellStress(row, 56, 32); ef = einstein_frame(st); Dt = ef['data']
    u = np.cos(ef['Theta']); s = np.sin(ef['Theta'])
    epsL, D, v = [], [], []
    for e, j, pT, pP in zip(Dt['eps'], Dt['j'], Dt['pT'], Dt['pP']):
        Tm = np.array([[-e, -j], [j, pP]]); w, V = np.linalg.eig(Tm)
        k = int(np.argmin([V[:, i] @ np.diag([-1, 1]) @ V[:, i] for i in range(2)]))
        v.append((V[1, k] / V[0, k]).real); epsL.append(-w[k].real); D.append(0.5 * (pT - w[1 - k].real))
    epsL, D, v = map(np.array, (epsL, D, v)); OmL = v / s
    f = np.log(epsL) / 3 + 0.5 * np.log(1 - (OmL * s)**2)
    F = Cheb.fit(u, f, len(u) - 1, domain=[-1, 1]); Hh = 0.5 * s**2 * F.deriv(2)(u)
    je = int(np.argmin(abs(u))); rhs = 0.75 * epsL[je] * Hh[je]
    A = (epsL * Hh)[3:-3]; kfit = np.sum(A * D[3:-3]) / np.sum(A * A)
    L.append(f"{st.chi:.2f} | {D[je]:+.4e} {rhs:+.4e} {D[je] / rhs:.4f} | {kfit:.5f} {kfit / 0.75 - 1:+.1e}"); print(L[-1], flush=True)
open(os.path.join(HERE, 'results', 'tolman_equator.txt'), 'w').write('\n'.join(L) + '\n')
