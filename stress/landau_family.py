"""Frame-independent content of the gas stress tensor along the family: Landau frame (timelike eigenvector of
S^a_b, necessarily in the t-phi plane since S^t_y = S^phi_y = 0), energy density, principal pressures, Landau
angular velocity vs the shell's rigid rotation Omega_H = omega|shell, energy conditions; and the first-order
kinematics of the Landau flow (shear sigma_{y phi} ~ dOmega_L/dy; sigma_yy = sigma_phiphi = expansion = 0).
    python3 landau_family.py [Ns Ny]  ->  results/landau_<Ns>_<Ny>.{txt,pkl}"""
import sys, pickle, numpy as np
from shell_stress import ShellStress
Ns, Ny = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (56, 32)
R = pickle.load(open(f'../nonperturbative/results/family_{Ns}_{Ny}.pkl', 'rb'))
out = []; L = [f"# family {Ns}x{Ny}: gas stress tensor in its Landau frame (M units; y = 0 equator, |y| -> 1 poles)",
     "# chi   typeI  M eps(eq)  M eps(pole) (p_y-p_phi)/eps eq,pole   Omega_L/Omega_H eq,pole   v_rel(eq)   "
     "max|dlnOmega_L/dy|  DEC  |D.S|/max"]
for row in R:
    st = ShellStress(row, Ns, Ny); Ld = st.landau(); M = st.M; y = st.y
    jeq = int(np.argmin(abs(y))); jp = 0
    OmH = -st.Om                                                    # shell rigid rotation (solver orientation)
    h = st.h_out
    # velocity of the Landau frame relative to the co-rotating (= ZAMO) frame on the shell
    def vrel(j):
        ht, htp, hp = h[j, 0, 0], h[j, 0, 2], h[j, 2, 2]
        N = np.sqrt(htp**2 / hp - ht); return (Ld['Omega_L'][j] - OmH) * np.sqrt(hp) / N
    an = (Ld['p_y'] - Ld['p_phi']) / Ld['eps']
    fit = np.polynomial.chebyshev.Chebyshev.fit(y, Ld['Omega_L'], len(y) - 1, domain=[-1, 1])
    dln = np.max(np.abs(fit.deriv()(y) / Ld['Omega_L']))
    dec = bool(np.all(Ld['eps'] >= np.maximum(np.abs(Ld['p_y']), np.abs(Ld['p_phi']))))
    cons = st.conservation()[1]
    L.append(f"{st.chi:5.3f}  {str(Ld['typeI'].all()):5s} {M*Ld['eps'][jeq]:.5f}  {M*Ld['eps'][jp]:.5f}   "
             f"{an[jeq]:+.4f} {an[jp]:+.4f}            {Ld['Omega_L'][jeq]/OmH:.4f} {Ld['Omega_L'][jp]/OmH:.4f}            "
             f"{vrel(jeq):+.4f}     {dln:.3e}        {dec}  {cons:.1e}")
    print(L[-1], flush=True)
    out.append(dict(chi=st.chi, M=M, y=y, Om=st.Om, landau=Ld, S_gas=st.S_gas, S_ref=st.S_ref, h=st.h_out,
                    K_out=st.K_out, K_ref=st.K_ref, checks=st.checks(), conservation=cons))
open(f'results/landau_{Ns}_{Ny}.txt', 'w').write('\n'.join(L) + '\n')
pickle.dump(out, open(f'results/landau_{Ns}_{Ny}.pkl', 'wb'))
