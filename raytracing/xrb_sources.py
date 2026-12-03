"""Black shells against the published continuum-fitting spins of X-ray binaries.
    python3 xrb_sources.py images [jobs=6]   # ray-trace the inclinations not yet available (run_disk_all.py; ~1 h each)
    python3 xrb_sources.py fits              # fit_disk_kev.py for every source with its own M, L/L_Edd, inclination
    python3 xrb_sources.py summary           # -> results/disk/xrb_summary.txt
For each source: the measured spin (central value and the published range); the black-shell spins whose Kerr-fit spin a*(chi)
falls in that range (read off the 21 black-shell rows of the fit tables, 16 + 5 at the jump at 0.882-0.888, without
interpolation); and for those, the probability that a real observation with 1% (2%) errors rejects the Kerr fit at 95%
confidence (non-central chi^2, as in fit_disk_kev.py; here chi^2 is the
goodness-of-fit statistic, not the spin). "max a*" is the largest spin a Kerr fit assigns to any black shell (at chi = 0.938):
if it is below the measured range, no black shell reproduces the measurement.

Source parameters (inclination, black-hole mass, typical Eddington fraction of the thermal-state data used for the spin; the
luminosity only sets where the spectrum falls in the 0.8-10 keV band) and measured continuum-fitting spins, with references:
  Cyg X-1       27.5 deg (binary orbit) and 47 deg (inner disk from reflection)  21.2 Msun  0.03   a* > 0.9985 (3 sigma)
                Zhao et al. 2021; Miller-Jones et al. 2021
  GRS 1915+105  60 deg (jet, 60 +- 5)  12.4 Msun  0.1 (data selected at < 0.3)   a* > 0.92 (3 sigma; best ~0.98)
                Reid et al. 2014; McClintock et al. 2006 (0.98-1); Mills et al. 2021 (contested: 0.86 / poor fits)
  LMC X-1       36.4 deg (36.38 +- 2.02)  10.91 Msun  0.16                        a* = 0.92 +0.05 -0.07
                Orosz et al. 2009; Gou et al. 2009
  M33 X-7       74.6 deg (+- 1.0)  15.65 Msun  0.1 (assumed; "moderate")          a* = 0.84 +- 0.05
                Orosz et al. 2007; Liu et al. 2008, 2010 (erratum: 0.77 -> 0.84)
"""
import os, sys, re, subprocess, numpy as np
from scipy.stats import ncx2, chi2 as chi2dist
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, 'results', 'disk')
RES = ('160', '96')
SOURCES = [   # name, inclination, M/Msun, L/L_Edd, (a_lo, a_central, a_hi) of the measurement
    ('CygX-1_binary', '27.5', 21.2, 0.03, (0.9985, 0.9999, 1.0)),
    ('CygX-1_reflection', '47', 21.2, 0.03, (0.9985, 0.9999, 1.0)),
    ('GRS1915+105', '60', 12.4, 0.10, (0.92, 0.98, 1.0)),
    ('LMCX-1', '36.4', 10.91, 0.16, (0.85, 0.92, 0.97)),
    ('M33X-7', '74.6', 15.65, 0.10, (0.79, 0.84, 0.89)),
]


def table(inc, tag):
    f = os.path.join(D, f"fit_kev_{RES[0]}x{RES[1]}_i{inc}_{tag}.txt")
    rows = []
    for l in open(f):
        m = re.match(r"\s*(0\.\d+)\s+(\w+)\s+([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*(>?)([\d.]+)\s+([\deE.+-]+)", l)
        if m:
            rows.append((float(m[1]), m[2], float(m[6]), m[5] == '>', float(m[7])))
    return rows


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'summary'
    if what == 'images':
        import glob
        need = sorted({s[1] for s in SOURCES if len(glob.glob(os.path.join(D, f"*_i{s[1]}_{RES[0]}x{RES[1]}.pkl"))) < 43},
                      key=float)                                     # 27 Kerr + 16 black-shell images per inclination
        jobs = sys.argv[2] if len(sys.argv) > 2 else '6'
        print("ray-tracing inclinations:", need or "none needed")
        if need:
            subprocess.run([sys.executable, os.path.join(HERE, 'run_disk_all.py'), jobs, *RES, ','.join(need)], check=True)
    elif what == 'fits':
        for name, inc, M, l, _ in SOURCES:
            print(f"--- {name}: i = {inc}, M = {M}, L/L_Edd = {l}")
            subprocess.run([sys.executable, os.path.join(HERE, 'fit_disk_kev.py'), *RES, inc, '--M', str(M), '--ledd', str(l),
                            '--tag', name], check=True)
    else:
        crit = chi2dist.isf(0.05, 38); out = []
        out.append("chi2 = goodness-of-fit statistic (not the spin); P_rej = probability that a real observation rejects the Kerr fit at 95%")
        out.append(f"{'source':18s} {'i':>5s}  {'measured a*':16s} {'max a* (chi=0.938)':>19s}  black shells reproducing it: chi range -> P_rej(1%), P_rej(2%)")
        for name, inc, M, l, (lo, ac, hi) in SOURCES:
            try:
                r = table(inc, name)
            except FileNotFoundError:
                out.append(f"{name:18s} {inc:>5s}  (no fit table yet: run images and fits)"); continue
            ch = np.array([q[0] for q in r]); a = np.array([q[2] for q in r]); pg = np.array([q[3] for q in r])
            lam = 38 * np.array([q[4] for q in r])
            ok = (a >= lo) & (a <= hi) | (pg & (hi >= 0.9999))
            meas = f"{ac:g} [{lo:g}, {hi:g}]"
            amax = f"{'>' if pg[-1] else ''}{a[-1]:.4f}"
            if not ok.any():
                verdict = "none (every black shell is read below the measured range)" if a.max() < lo else "none"
            else:
                parts = []
                edges = np.array([q[1] for q in r])
                for kind, lab in (('isco', 'disk to ISCO'), ('surface', 'disk to surface')):
                    sel = ok & (edges == kind)
                    if sel.any():
                        p1 = 100 * ncx2.sf(crit, 38, lam[sel]); p2 = 100 * ncx2.sf(crit, 38, lam[sel] / 4)
                        parts.append(f"{lab}: chi = {ch[sel].min():.3f}-{ch[sel].max():.3f}, P_rej {p1.min():.0f}-{p1.max():.0f}% "
                                     f"(1%), {p2.min():.0f}-{p2.max():.0f}% (2%)")
                verdict = "; ".join(parts)
            out.append(f"{name:18s} {inc:>5s}  {meas:16s} {amax:>19s}  {verdict}")
        open(os.path.join(D, 'xrb_summary.txt'), 'w').write("\n".join(out) + "\n"); print("\n".join(out))
