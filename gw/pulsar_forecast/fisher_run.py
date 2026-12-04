"""Fisher forecast for one configuration of a pulsar around Sgr A*.

python3 fisher_run.py --Pb 0.3 --e 0.5 --chi 0.9 --theta 60 --lam 60 --Phi 45 --psi 45 [--sampling anomaly] [--check]
Prints/returns a dict with sigma of every parameter (1 sigma), sigma_q, sigma_kappa and the fiducial geometry.
"""
import argparse
import json
import time
import numpy as np
import pulsar_timing as pt


def run(Pb_yr=0.3, e=0.5, chi=0.9, kappa=1.0, theta=60.0, lam=60.0, Phi=45.0, psi=45.0, M0=0.0,
        Msun=4.3e6, years=5.0, n_toa=None, sigma_us=100.0, sampling="time", check=False, rtol=1e-13, step_scale=10.0):
    T_M = Msun * pt.TSUN
    n_toa = n_toa or int(round(years * 52.18))
    par = dict(t_off=0.0, eps1=0.0, eps2=0.0, m=1.0, Pb=Pb_yr * pt.YEAR / T_M, e=e,
               theta=np.radians(theta), Phi=np.radians(Phi), psi=np.radians(psi), M0=np.radians(M0),
               chi=chi, kappa=kappa, lam=np.radians(lam))
    tau0, t_end = pt.toa_grid(par, years, n_toa, sampling, T_M)
    names_all = pt.PNAMES + pt.NUIS + pt.PK
    for k in pt.NUIS + pt.PK:
        par[k] = 0.0
    t0 = time.time()
    _, Jac = pt.jacobian(par, tau0, t_end, scale=step_scale, names=names_all)
    sigma = sigma_us * 1e-6 / T_M
    out = dict(Pb_yr=Pb_yr, e=e, chi=chi, kappa=kappa, theta=theta, lam=lam, Phi=Phi, psi=psi, M0=M0,
               Msun=Msun, years=years, n_toa=len(tau0), sigma_us=sigma_us, sampling=sampling,
               a_over_M=float((Pb_yr * pt.YEAR / T_M / (2 * np.pi)) ** (2 / 3)), seconds=None)
    # "clean": full physical model; "periodic": secular precession absorbed by the rotation nuisances;
    # "agnostic": in addition, Einstein and Shapiro amplitudes free (closest to the TEMPO-style fit of Liu+ 2012)
    for variant, names in (("clean", pt.PNAMES), ("periodic", pt.PNAMES + pt.NUIS), ("agnostic", names_all)):
        idx = [names_all.index(nm) for nm in names]
        C, cond = pt.covariance(Jac[:, idx], sigma)
        ik, ic = names.index("kappa"), names.index("chi")
        g = np.zeros(len(names)); g[ik] = -chi ** 2; g[ic] = -2 * kappa * chi
        out[variant] = dict(sig={nm: float(np.sqrt(C[i, i])) for i, nm in enumerate(names)},
                            sig_q=float(np.sqrt(g @ C @ g)), sig_kappa=float(np.sqrt(C[ik, ik])),
                            sig_chi=float(np.sqrt(C[ic, ic])),
                            corr_chi_kappa=float(C[ic, ik] / np.sqrt(C[ic, ic] * C[ik, ik])), cond=float(cond))
    out["seconds"] = time.time() - t0
    h = pt.rot_z(par["Phi"]) @ pt.rot_x(par["theta"]) @ np.array([0, 0, 1.0])
    nobs = np.array([0, np.sin(par["lam"]), np.cos(par["lam"])])
    out["i_sky_deg"] = float(np.degrees(np.arccos(-h @ nobs)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in dict(Pb=0.3, e=0.5, chi=0.9, kappa=1.0, theta=60.0, lam=60.0, Phi=45.0, psi=45.0, M0=0.0,
                     Msun=4.3e6, years=5.0, sigma_us=100.0).items():
        ap.add_argument(f"--{k}", type=float, default=v)
    ap.add_argument("--sampling", default="time")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    res = run(a.Pb, a.e, a.chi, a.kappa, a.theta, a.lam, a.Phi, a.psi, a.M0, a.Msun, a.years, None, a.sigma_us,
              a.sampling)
    print(json.dumps(res, indent=1))
