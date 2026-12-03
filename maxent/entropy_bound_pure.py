"""Does the pure-AdS shell obey S <= A_shell/4?  Compared with the thermal shell of the same spin, grid 56_32_25.

    python3 entropy_bound_pure.py        (needs results/pure_56_32_25.pkl and the thermal family on the same grid)

The pure-AdS shell is not in equilibrium, so its entropy needs a rule for the local temperature. Three rules, all with
T s = eps (one third of the energy is the cost of the species; for plain radiation multiply every S by 3/2):
  (a) same species number as the equilibrium shell of the same (M, J):  S = S_thermal * (X_pure / X_thermal) at equal M,
      X = int eps^{2/3} dSigma (local-equilibrium formula; an upper bound for anisotropic matter).
  (b) local Unruh temperature of the exterior acceleration (the heater picture, as on the static shell):
      T = alpha_ext / 2 pi,  S = int (2 pi eps / alpha_ext) dSigma.
  (c) local Unruh temperature of the JUMP of the normal acceleration: by the junction condition K^out_uu - K^ref_uu
      = -8 pi eps, so s = 1/4 exactly and S = Sigma/4 with Sigma = int dSigma the rest-frame area.
dSigma = u^t sqrt(-h) dy dphi. A_shell = area of the t = const section. Acceleration of the rest frame u ~ d_t + Omega(y) d_phi
(not rigid on the pure shell): normal part K_uu, tangential part d_y ln|k| at fixed Omega.
Writes results/entropy_bound_pure_56_32_25.{txt,md}.
"""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); NP = os.path.join(HERE, '..', 'tidal_ads', 'nonpert'); sys.path.insert(0, NP)
import numpy as np, jax.numpy as jnp
from numpy.polynomial import chebyshev as Ch
from system_thermal import ThermalShell
import exterior

Ns, Ny, Nu = 56, 32, 25
R0 = 9 / 4; X0 = 4 * np.pi * R0**2 * (6 * np.pi * R0)**(-2 / 3); S0 = 81 * np.pi / 16


def analyse(sh, r):
    y = np.array(sh.y)[1:Ny]
    sh.set_beta(r['beta']); d = sh.unpack(jnp.array(r['U'])); At, Om, B = d['c']
    _, _, e0, _ = exterior.field_equations(sh, d['nu'], d['om'], d['X'])
    _, _, eaux = exterior.shell_quantities(sh, e0, d['X'])
    _, _, _, _, loc = sh.reference(d, B, Om)
    hE, KE, hR, KR = (np.array(v) for v in sh.full_K(d, e0, eaux, loc, B, Om))
    S = -np.einsum('jac,jcb->jab', np.linalg.inv(hE), KE - KR) / (8 * np.pi)
    eps, xi, Oml, an = [], [], [], []
    for j in range(S.shape[0]):
        w, V = np.linalg.eig(S[j][np.ix_([0, 2], [0, 2])]); w = w.real; V = V.real
        h2 = hE[j][np.ix_([0, 2], [0, 2])]; nrm = np.einsum('ak,ab,bk->k', V, h2, V); k = int(np.argmin(nrm))
        ol = V[1, k] / V[0, k]; eps.append(-w[k]); Oml.append(ol); an.append(abs(S[j, 1, 1] - w[1 - k]) / -w[k])
        xi.append(np.sqrt(-(hE[j, 0, 0] + 2 * ol * hE[j, 0, 2] + ol**2 * hE[j, 2, 2])))
    eps, xi, Oml = np.array(eps), np.array(xi), np.array(Oml); sqh = np.sqrt(-np.linalg.det(hE))

    def integ(f):
        pole = float(np.asarray(sh._pole_row) @ f); return 2 * np.pi * float(np.asarray(sh.wcc) @ np.r_[pole, f, pole])

    def ddy(f):                                            # derivative of an even function of y at the nodes
        c = Ch.chebfit(y, f, np.arange(0, 2 * ((len(y) - 1) // 2) + 1, 2)); return Ch.chebval(y, Ch.chebder(c))
    # tangential acceleration: d_y ln|k| at FIXED Omega = Omega(y_j)
    dk2 = -(ddy(hE[:, 0, 0]) + 2 * Oml * ddy(hE[:, 0, 2]) + Oml**2 * ddy(hE[:, 2, 2]))
    a_tan = np.sqrt(np.linalg.inv(hE)[:, 1, 1]) * np.abs(dk2 / (2 * xi**2))
    u = np.stack([1 / xi, 0 * xi, Oml / xi], axis=1)
    KuuE = np.einsum('ja,jab,jb->j', u, KE, u); KuuR = np.einsum('ja,jab,jb->j', u, KR, u)
    aE = np.sqrt(KuuE**2 + a_tan**2)
    M = float(r['M'])
    return dict(chi=float(r['chi']), M=M, A=integ(np.sqrt(hE[:, 1, 1] * hE[:, 2, 2])), Sig=integ(sqh / xi),
                X=integ(eps**(2 / 3) / xi * sqh), S_unruh=integ(2 * np.pi * eps / aE * sqh / xi),
                jump=float(np.max(np.abs(np.abs(KuuE - KuuR) / (8 * np.pi * eps) - 1))), aniso=float(np.max(an)),
                tolman=float(np.ptp(eps**(1 / 3) * xi) / np.mean(eps**(1 / 3) * xi)),
                rigid=float(np.ptp(Oml) / np.mean(np.abs(Oml))))


pure = pickle.load(open(os.path.join(HERE, 'results', f'pure_{Ns}_{Ny}_{Nu}.pkl'), 'rb'))
therm = pickle.load(open(os.path.join(NP, 'results', f'family_thermal_{Ns}_{Ny}_{Nu}.pkl'), 'rb'))
shp = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='pure'); sht = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='thermal')
L = ["| chi | shell | A_shell/(4 pi M^2) | (a) same N: S/(A/4) | (b) exterior Unruh: S/(A/4) | (c) jump Unruh: S/(A/4) = Sigma/A |"
     " Tolman spread | Omega spread | max anisotropy |", "|---|---|---|---|---|---|---|---|---|"]
for rp in pure:
    rt = min(therm, key=lambda q: abs(q['chi'] - rp['chi'])); assert abs(rt['chi'] - rp['chi']) < 1e-6
    p = analyse(shp, rp); t = analyse(sht, rt)
    f_th = S0 * (t['X'] / X0)**1.5 / t['M']**2                       # S/M^2 of the equilibrium shell (closed form)
    for nm, q in (('pure AdS', p), ('thermal', t)):
        Sa = f_th * (q['X'] / q['M']**(4 / 3)) / (t['X'] / t['M']**(4 / 3)) * q['M']**2
        L.append(f"| {q['chi']:.1f} | {nm} | {q['A'] / (4 * np.pi * q['M']**2):.4f} | {Sa / (q['A'] / 4):.4f} | "
                 f"{q['S_unruh'] / (q['A'] / 4):.4f} | {q['Sig'] / q['A']:.4f} | {q['tolman']:.1e} | {q['rigid']:.1e} | {q['aniso']:.1e} |")
        assert q['jump'] < 1e-8, q['jump']
txt = "\n".join(L); print(txt)
head = ("# Entropy against a quarter of the shell area: pure-AdS and thermal shells, grid 56_32_25\n\n"
        "T s = eps in all three rules (for plain radiation multiply S by 3/2). See entropy_bound_pure.py for the rules.\n\n")
open(os.path.join(HERE, 'results', f'entropy_bound_pure_{Ns}_{Ny}_{Nu}.md'), 'w').write(head + txt + "\n")
