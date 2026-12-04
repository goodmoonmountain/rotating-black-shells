"""Compare the forecast code with published pulsar-timing forecasts for Sgr A*; writes results/validation_literature.md.

  Liu, Wex, Kramer, Cordes & Lazio 2012, ApJ 747, 1 (arXiv:1112.2151): chi = 1, theta = lam = 60 deg,
    Phi0 = Psi0 = 45 deg, 5 yr, 260 TOAs of 100 us; quadrupole: TOAs uniform in true anomaly (their Fig. 10, 95% C.L.,
    read off the figure); spin: chi = 0.9997 +- 0.0010 (95%) for Pb = 0.3 yr, e = 0.5 (their Fig. 5, weekly TOAs).
    Their fit is a TEMPO model with free post-Keplerian parameters and secular derivatives, closest to our 'agnostic'.
  Hu, Wang & Shao 2026, ApJS 286, 41 (arXiv:2602.19546): chi = 0.6, q = -0.36, e = 0.8, i = pi/5, omega = 5pi/7,
    Omega = 0, f0 = -3pi/4, lam = pi/6, eta = 5pi/9, 260 weekly TOAs of 1 ms over 5 yr; fractional precision read off
    their Fig. 3a. Full numerical 2PN+SO+Q timing model, closest to our 'clean'. Their line-of-sight sign convention is
    not stated unambiguously, so both signs are run.
    source ~/.venvs/blackshell/bin/activate && python3 gw/pulsar_forecast/validate_literature.py
"""
import os
from multiprocessing import Pool
import numpy as np
import fisher_run as fr
from sky_to_spin import convert

HERE = os.path.dirname(os.path.abspath(__file__))
LIU_Q95 = {(0.1, 0.5): 0.0055, (0.3, 0.5): 0.012, (0.5, 0.5): 0.016,
           (0.1, 0.8): 0.0012, (0.3, 0.8): 0.012, (0.5, 0.8): 0.015}
HU_FRAC = {0.1: (1e-4, 3e-5), 0.3: (2e-3, 6e-4), 0.5: (1e-2, 2.5e-3)}   # (sigma_q/|q|, sigma_chi/chi)


def liu(args):
    Pb, e, smp = args
    return args, fr.run(Pb, e, 1.0, theta=60, lam=60, Phi=45, psi=45, sampling=smp, step_scale=30.0)


def hu(args):
    Pb, k = args
    c = convert(np.pi / 5, 5 * np.pi / 7, 0.0, -3 * np.pi / 4, 0.8, np.pi / 6, 5 * np.pi / 9, k)
    return args, fr.run(Pb, 0.8, 0.6, theta=c["theta"], lam=c["lam"], Phi=c["Phi"], psi=c["psi"], M0=c["M0"],
                        sigma_us=1000.0, step_scale=30.0)


if __name__ == "__main__":
    with Pool(8) as P:
        L = P.map(liu, [(Pb, e, "anomaly") for (Pb, e) in LIU_Q95] + [(0.3, 0.5, "time")])
        H = P.map(hu, [(Pb, k) for Pb in (0.1, 0.3, 0.5) for k in (1, -1)])
    o = ["# Comparison with published pulsar-timing forecasts for Sgr A*\n",
         "Written by `validate_literature.py`. Our errors are Fisher-matrix errors of `fisher_run.py` at the published "
         "configurations; literature values are read off the published figures (about 20% reading accuracy on a log "
         "axis). `clean` = full timing model; `periodic` = secular precession free; `agnostic` = in addition Einstein "
         "and Shapiro amplitudes free. chi is the spin.\n",
         "## Liu et al. 2012 (chi = 1, 100 us, TOAs uniform in true anomaly), quadrupole at 95% C.L. (2 sigma)\n",
         "| Pb [yr] | e | Liu+12 delta q | ours clean | ours periodic | ours agnostic |", "|---|---|---|---|---|---|"]
    for (Pb, e, smp), r in L:
        if smp != "anomaly":
            continue
        o.append(f"| {Pb} | {e} | {LIU_Q95[(Pb, e)]:.1e} | {2 * r['clean']['sig_q']:.1e} | "
                 f"{2 * r['periodic']['sig_q']:.1e} | {2 * r['agnostic']['sig_q']:.1e} |")
    r = [r for a, r in L if a[2] == "time"][0]
    o += ["", f"Spin, Pb = 0.3 yr, e = 0.5, weekly TOAs: Liu+12 delta chi = 1.0e-3 (95%); ours "
              f"{2 * r['clean']['sig_chi']:.1e} (clean), {2 * r['periodic']['sig_chi']:.1e} (periodic), "
              f"{2 * r['agnostic']['sig_chi']:.1e} (agnostic).", "",
          "## Hu, Wang & Shao 2026 (chi = 0.6, e = 0.8, 1 ms, weekly TOAs), fractional 1-sigma errors\n",
          "| Pb [yr] | line of sight | Hu+26 sigma_q/|q| | ours clean | ours agnostic | Hu+26 sigma_chi/chi | ours clean | "
          "ours agnostic |", "|---|---|---|---|---|---|---|---|"]
    for (Pb, k), r in H:
        hq, hc = HU_FRAC[Pb]
        o.append(f"| {Pb} | {'+K' if k > 0 else '-K'} | {hq:.0e} | {r['clean']['sig_q'] / 0.36:.1e} | "
                 f"{r['agnostic']['sig_q'] / 0.36:.1e} | {hc:.0e} | {r['clean']['sig_chi'] / 0.6:.1e} | "
                 f"{r['agnostic']['sig_chi'] / 0.6:.1e} |")
    open(os.path.join(HERE, "results", "validation_literature.md"), "w").write("\n".join(o) + "\n")
    print("\n".join(o))
