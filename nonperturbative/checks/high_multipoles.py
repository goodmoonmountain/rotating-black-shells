"""paper Sec. multipoles: J5 and M6 from the nonperturbative solutions (fhp6.py from perturbative/checks).   python3 checks/high_multipoles.py family_80_64.pkl family_80_72.pkl 0.2,0.45,0.9 > results/high_multipoles.txt
J5/J5_Kerr and M6/M6_Kerr from saved nonperturbative solutions: the axis rational fit of observables.multipoles, extended to
m6, for 12 fit variants; FHP P6 from perturbative/checks/fhp6.py (validated there by hansen.py / fit_p6.py / qm_multipoles6.py). Convention as observables.py:
P_n = M_n - i J_n, Kerr P_n = M(-i a)^n -> M6_Kerr = -M^7 chi^6, J5_Kerr = +M^6 chi^5.
Usage: python3 checks/high_multipoles.py family_56_32.pkl [family_64_32.pkl ...] chi1,chi2,...   (nearest stored rows)"""
import sys, os, pickle, numpy as np, jax
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
jax.config.update("jax_enable_x64", True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'nonperturbative')); sys.path.insert(0, os.path.join(ROOT, 'perturbative', 'checks'))   # fhp6.py
import observables as ob
from spectral import bary_weights
from fhp6 import fhp
from system import BlackShell  # noqa
def moms(sh, U, zr=2.0, L=6, nsamp=120):
    xi_ax, X1 = ob.axis_xi(sh, U)
    tq = 2 * sh.q - 1; w = bary_weights(len(tq) - 1); smax = 1.0 / zr
    ts = np.cos(np.pi * (np.arange(nsamp) + 0.5) / nsamp); ss = smax * (ts + 1) / 2
    def interp(F, t0):
        dd = t0 - tq; j = np.argmin(np.abs(dd))
        if abs(dd[j]) < 1e-15: return F[j]
        c = w / dd; return (c @ F) / c.sum()
    vals = np.array([interp(np.asarray(xi_ax), sh.s_to_t(s0)) for s0 in ss]); u = ss / smax
    A = np.hstack([np.stack([u**(k + 1) for k in range(L)], 1), -np.stack([vals * u**k for k in range(1, L + 1)], 1)])
    coef = np.linalg.lstsq(A, vals, rcond=None)[0]; p = coef[:L]; qc = np.concatenate([[1.0], coef[L:]])
    nmax = 7; t = np.zeros(nmax + 1, complex); Pf = np.zeros(nmax + 1, complex)
    for k in range(min(L, nmax)): Pf[k + 1] = p[k]
    for n in range(1, nmax + 1): t[n] = Pf[n] - sum(qc[k] * t[n - k] for k in range(1, min(n, L) + 1) if n - k >= 1)
    m = [complex(t[k + 1] / smax**(k + 1) * X1**(k + 1)) for k in range(7)]
    P = fhp(m, conj=np.conj); M = m[0].real; J = -m[1].imag; chi = J / M**2
    return dict(chi=chi, M2=P[2].real / (-M**3 * chi**2), J3=-P[3].imag / (-M**4 * chi**3), M4=P[4].real / (M**5 * chi**4),
                J5=-P[5].imag / (M**6 * chi**5), M6=P[6].real / (-M**7 * chi**6),
                J5raw=-m[5].imag / (M**6 * chi**5), M6raw=m[6].real / (-M**7 * chi**6), M6im=P[6].imag / (M**7 * chi**6))
K = ("M2", "J3", "M4", "J5", "M6")
for f in sys.argv[1:-1]:
    rows = pickle.load(open(os.path.join(ROOT, 'nonperturbative/results', f), 'rb'))
    Ns, Ny = (int(v) for v in f.split('.')[0].split('_')[-2:])
    for target in [float(c) for c in sys.argv[-1].split(',')]:
        row = min(rows, key=lambda r: abs(r['chi'] - target))
        sh = BlackShell(Ns=Ns, Ny=Ny); sh.set_beta(row['beta']); U = jax.numpy.array(row['U'])
        print(f"{f} row chi={row['chi']:.4f} (stored M2_ratio {row['M2_ratio']:.5f} J3_ratio {row['J3_ratio']:.5f} M4_ratio {row['M4_ratio']:.5f})")
        R = []
        for zr in (1.5, 2.0, 3.0):
            for L in (5, 6, 7, 8):
                r = moms(sh, U, zr, L); R.append(r)
                print(f"  zmin/X1={zr} L={L}: chi_axis={r['chi']:.5f} " + " ".join(f"{k}={r[k]:.5f}" for k in K)
                      + f"  (uncorr. J5 {r['J5raw']:.5f}, M6 {r['M6raw']:.5f}; Im P6/(M^7chi^6) {r['M6im']:.1e})")
        for k in K:
            v = np.array([r[k] for r in R]); print(f"  SUMMARY {f} chi={row['chi']:.4f} {k}: median {np.median(v):.5f}  mean {v.mean():.5f}  "
                                                   f"std {v.std():.5f}  range [{v.min():.5f}, {v.max():.5f}]")
