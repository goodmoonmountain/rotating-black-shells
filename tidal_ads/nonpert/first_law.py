"""Maximum-entropy test A: first law and Smarr relation along the thermal family.
    python3 first_law.py [Ns Ny Nu ...]     (default: 80 56 33 and 72 48 31)
Matter entropy (2D radiation, T = alpha eps^{1/3}, s = (3/2) eps / T):  S = (3 / 2 alpha) X,
    X = int eps^{2/3} u^t sqrt(-h) dy dphi,  u^t = 1/|xi_L|,
over the shell's t = const slice (eps, xi_L from the Landau frame of S = -(K_out - K_ref)/8pi at the interior y nodes, poles by
spectral extrapolation, Clenshaw-Curtis quadrature). T_inf = alpha C with C = eps^{1/3}|xi_L| (uniform on the thermal branch).
If the thermal branch extremizes S at fixed (M, J), neighbouring equilibria obey the first law
    dM = T_inf dS + Omega_L dJ = (3/2) C dX + Omega_L dJ          (alpha cancels),
and, since M(S, J) is then homogeneous of degree 1 in (S^{3/4}, J^{1/2}) (S ~ M^{4/3}, J ~ M^2 at fixed alpha), Smarr:
    M = (4/3) T_inf S + 2 Omega_L J = 2 E_th + 2 Omega_L J,   E_th = C X = int eps sqrt(-h) dy dphi.
Only matter entropy enters (brane and bubble carry none); a failure would mean the brane or the bubble does work.
Derivatives along chi by cubic splines; J = chi M^2; signs: magnitudes of Omega_L and J (solver orientation).
Writes results/first_law_<tag>.txt."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax.numpy as jnp
from scipy.interpolate import CubicSpline
from system_thermal import ThermalShell
import exterior

grids = [tuple(int(v) for v in sys.argv[i:i + 3]) for i in range(1, len(sys.argv), 3)] or [(80, 56, 33), (72, 48, 31)]
for (Ns, Ny, Nu) in grids:
    tag = f'{Ns}_{Ny}_{Nu}'
    rows = pickle.load(open(os.path.join(HERE, 'results', f'family_thermal_{tag}.pkl'), 'rb'))
    sh = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='thermal')
    out = []
    for r in rows:
        sh.set_beta(r['beta']); d = sh.unpack(jnp.array(r['U'])); At, Om, B = d['c']
        _, _, e0, _ = exterior.field_equations(sh, d['nu'], d['om'], d['X'])
        _, _, eaux = exterior.shell_quantities(sh, e0, d['X'])
        _, _, _, _, loc = sh.reference(d, B, Om)
        hE, KE, hR, KR = (np.array(v) for v in sh.full_K(d, e0, eaux, loc, B, Om))
        S = -np.einsum('jac,jcb->jab', np.linalg.inv(hE), KE - KR) / (8 * np.pi)
        eps, xi, Oml = [], [], []
        for j in range(S.shape[0]):
            w, V = np.linalg.eig(S[j][np.ix_([0, 2], [0, 2])]); w = w.real; V = V.real
            h2 = hE[j][np.ix_([0, 2], [0, 2])]; nrm = np.einsum('ak,ab,bk->k', V, h2, V); k = int(np.argmin(nrm))
            ol = V[1, k] / V[0, k]; eps.append(-w[k]); Oml.append(ol)
            xi.append(np.sqrt(-(hE[j, 0, 0] + 2 * ol * hE[j, 0, 2] + ol**2 * hE[j, 2, 2])))
        eps, xi, Oml = np.array(eps), np.array(xi), np.array(Oml)
        sqh = np.sqrt(-np.linalg.det(hE))
        def integ(f):
            pole = float(np.asarray(sh._pole_row) @ f); full = np.r_[pole, f, pole]
            return 2 * np.pi * float(np.asarray(sh.wcc) @ full)
        Cn = eps**(1 / 3) * xi
        X = integ(eps**(2 / 3) / xi * sqh); Eth = integ(eps * sqh)
        out.append(dict(chi=float(r['chi']), M=float(r['M']), OL=float(np.mean(np.abs(Oml))), C=float(np.mean(Cn)),
                        Cflat=float(np.ptp(Cn) / np.mean(Cn)), X=X, Eth=Eth))
    c = np.array([o['chi'] for o in out]); M = np.array([o['M'] for o in out]); Jm = c * M**2
    X = np.array([o['X'] for o in out]); C = np.array([o['C'] for o in out]); OL = np.array([o['OL'] for o in out])
    Eth = np.array([o['Eth'] for o in out])
    dM, dJ, dX = (CubicSpline(c, v)(c, 1) for v in (M, Jm, X))
    fl = (dM - 1.5 * C * dX - OL * dJ) / dM                       # relative first-law residual
    sm = (M - 2 * Eth - 2 * OL * Jm) / M                          # relative Smarr residual
    with open(os.path.join(HERE, 'results', f'first_law_{tag}.txt'), 'w') as fh:
        fh.write('chi M J X C_flatness Omega_L firstlaw_rel smarr_rel  (T_inf S)/M = 1.5 C X / M   2 Omega_L J / M\n')
        for i in range(len(c)):
            fh.write(f'{c[i]:.4f} {M[i]:.8f} {Jm[i]:.8f} {X[i]:.8e} {out[i]["Cflat"]:.1e} {OL[i]:.8f} {fl[i]:+.2e} {sm[i]:+.2e} '
                     f'{1.5 * C[i] * X[i] / M[i]:.6f} {2 * OL[i] * Jm[i] / M[i]:.6f}\n')
    inner = (c > 0.05) & (c < 0.93)                               # spline ends excluded
    print(f'{tag}: first law |rel. residual| max {np.max(np.abs(fl[inner])):.1e} (median {np.median(np.abs(fl[inner])):.1e}); '
          f'Smarr |rel. residual| max {np.max(np.abs(sm)):.1e} (median {np.median(np.abs(sm)):.1e})', flush=True)
    for c0 in (0.1, 0.5, 0.9):
        i = int(np.argmin(np.abs(c - c0)))
        print(f'   chi={c[i]:.2f}: first law {fl[i]:+.2e}, Smarr {sm[i]:+.2e}; M = {M[i]:.6f} vs 2E_th + 2 Om J = {2*Eth[i] + 2*OL[i]*Jm[i]:.6f}'
              f' (2E_th {2*Eth[i]:.6f}, 2 Om J {2*OL[i]*Jm[i]:.6f})', flush=True)
