"""Continuum fits in physical units, as for Cyg X-1: chi^2 with realistic binning and errors.
    python3 fit_disk_kev.py [n_rho n_phi] [inc] [--M 21.2] [--ledd 0.03] [--fcol 1.7] [--err 0.01] [--nbins 40] [--tag NAME]
Reads the disk pickles of run_disk.py (results/disk/*_i<inc>_<res>.pkl) and fits every black-shell spectrum with the Kerr grid
(spin and accretion rate free; mass, distance, inclination and colour correction fixed, as in kerrbb), on nbins log bins with a
uniform fractional error err, in two bands: 0.8-10 keV (standard) and 1.2-10 keV (less weight on the region near the peak;
tests the sensitivity to where the fit is anchored). Writes results/disk/fit_kev_<res>_i<inc>[_<tag>].txt (--tag: e.g. a
source name, when the same inclination is fitted with different mass or luminosity; xrb_sources.py).

Physical scale. With G = c = 1, Mdot = 1, M = 1, the code's flux F is F_phys = F Mdot c^2 / r_g^2 (r_g = G M / c^2), so the
local colour temperature is T = f_col t (Mdot c^2 / (sigma r_g^2))^(1/4), t = F^(1/4). The code's photon energy e (in units of
the flux temperature) is therefore E = e * k T_unit with k T_unit = k f_col (Mdot c^2 / (sigma r_g^2))^(1/4). The target's
accretion rate is set by its disk luminosity, L = eta Mdot c^2 = ledd * L_Edd (eta = 1 - E_in of the black shell; the energy
reaching the surface is not radiated). Distance only scales the flux and drops out together with the free accretion rate.

Notation and meaning of chi^2. chi^2 = sum over bins of ((data - model)/sigma)^2 is the goodness-of-fit statistic; it has nothing
to do with the spin chi. The mock spectra carry no noise, so the tabulated chi2/dof is the systematic misfit only,
Delta chi^2 / 38. A real observation with these errors has chi^2 ~ non-central chi^2 (38 dof, non-centrality Delta chi^2, which
scales as 1/err^2); the last columns give the probability that it rejects the Kerr fit at 95% confidence (chi^2 > 53.4), for the
chosen errors and for twice those errors. A correct model is rejected 5% of the time.
"""
import os, sys, glob, pickle, warnings, numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fit_disk as F
from scipy.stats import ncx2, chi2 as chi2dist

G, C, MSUN, SIGMA, KEV = 6.674e-8, 2.998e10, 1.989e33, 5.670e-5, 1.0 / 1.1605e7      # cgs; k_B in keV/K


def kT_unit(M_sun, eta, ledd, fcol):
    rg = G * M_sun * MSUN / C**2; L_edd = 1.26e38 * M_sun; mdotc2 = ledd * L_edd / eta
    return fcol * (mdotc2 / (SIGMA * rg**2))**0.25 * KEV


def opt(name, default):
    return float(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


if __name__ == '__main__':
    pos = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith('--') and not sys.argv[i - 1].startswith('--')]
    res = pos[0:2] if len(pos) >= 2 else ['160', '96']; inc = pos[2] if len(pos) >= 3 else '27.5'
    Msun, ledd, fcol, err, nb = opt('--M', 21.2), opt('--ledd', 0.03), opt('--fcol', 1.7), opt('--err', 0.01), int(opt('--nbins', 40))
    sfx = f"_i{inc}_{res[0]}x{res[1]}.pkl"
    cases = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(os.path.join(F.D, '*' + sfx)))]
    kerr = sorted([c for c in cases if c['model'] == 'kerr'], key=lambda c: c['meta']['spin'])
    shell = sorted([c for c in cases if c['model'] == 'shell'], key=lambda c: c['meta']['spin'])
    LIMB = '--limb' in sys.argv                        # optional limb darkening of the disk emission (default off)
    KT = [(c['meta']['spin'], F.thermal(c, LIMB)) for c in kerr]
    CRIT = chi2dist.isf(0.05, nb - 2)
    tag = sys.argv[sys.argv.index('--tag') + 1] if '--tag' in sys.argv else ''
    out = open(os.path.join(F.D, f"fit_kev_{res[0]}x{res[1]}_i{inc}{'_' + tag if tag else ''}.txt"), 'w')
    def say(s):
        print(s, flush=True); out.write(s + '\n')
    say(f"M = {Msun} Msun, L_disk = {ledd} L_Edd, f_col = {fcol}, {nb} log bins, {100*err:g}% errors, i = {inc} deg, "
        f"screen {res[0]}x{res[1]}, Kerr grid {len(KT)} spins up to {KT[-1][0] if KT else '-'}; dof = {nb} - 2")
    say("chi2 = goodness-of-fit statistic (not the spin); chi2/dof = noise-free misfit Delta chi^2 / 38; P_rej = probability that a real\n"
        "observation rejects the Kerr fit at 95% (0.8-10 keV), for err and 2 err")
    say(" chi_BSh  edge     eta    | E_peak/keV | 0.8-10 keV: a*      chi2/dof | 1.2-10 keV: a*      chi2/dof | P_rej err, 2 err")
    for c in shell:
        Sd = F.thermal(c, LIMB); eta = c['disk']['eff']; kT = kT_unit(Msun, eta, ledd, fcol)
        ep = F.E[np.argmax(F.E * Sd)] * kT
        row = f" {c['meta']['spin']:.4f}  {c['edge']['kind']:8s} {eta:.4f} |   {ep:5.2f}    |"
        for lo, hi in ((0.8, 10.0), (1.2, 10.0)):
            eb = np.geomspace(lo, hi, nb + 1); ec = np.sqrt(eb[1:] * eb[:-1]) / kT          # bin centres in code units
            if ec[-1] > F.E[-1] or ec[0] < F.E[0]:
                row += "   (band outside the energy grid)       |"; continue
            r = F.thermal_fit(Sd, KT, ebins=ec)
            chi2 = r['chi2'] / err**2
            if lo == 0.8: rej_lam = chi2                                     # non-centrality for the rejection probability
            row += f" {('>' if r['pegged'] else ' ')}{r['a']:.5f}  {chi2 / (nb - 2):9.3g}  |"
        lam = rej_lam
        row += f" {100*ncx2.sf(CRIT, nb - 2, lam):5.1f}%  {100*ncx2.sf(CRIT, nb - 2, lam / 4):5.1f}%"
        say(row)
    out.close()
