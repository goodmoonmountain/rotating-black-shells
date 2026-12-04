"""Fisher widths at O4 when the quadrupole enters as the all-frequency analytic phase of the public PhenomX tidal models
(gw/fit_lvk_branch_analytic.py: the closest public stand-in found for LVK's private SIQM branch), instead of our TIGER map
(inspiral coefficients only, ending at 207 Hz in the 22 mode). Same 16-parameter Fisher matrix as gw/fisher_forecast.py.
Run: source ~/.venvs/gw/bin/activate && python gw/fisher_analytic_phase.py  -> gw/results/fisher_analytic_phase.txt"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fisher_forecast as F
import fit_lvk_branch_analytic as A
from bilby.gw.source import binary_black_hole_frequency_sequence as bbh_seq
T = F.T; orig = F.response; CFG = dict(c35='none', fmax=2048.0)


def response(dets, p, devkey):
    if p.get(devkey, 0.0) == 0.0:
        return orig(dets, p, devkey)
    q = dict(p); q.setdefault('dQuadMonA', 0.0)
    pp, _ = (T.convert_blackshell_tiger if devkey == 'A' else T.convert_siqm_tiger)(q)
    c1, c2 = pp['a_1'] * np.cos(pp['tilt_1']), pp['a_2'] * np.cos(pp['tilt_2']); Mt = pp['mass_1'] + pp['mass_2']
    pfaN, c2pn, c3pn, ss, sss = A.coeffs(pp['mass_1'], pp['mass_2'], c1, c2, pp['dQuadMon1'], pp['dQuadMon2'])
    c35 = {'none': 0.0, 'tail+cubic': ss + sss}[CFG['c35']]; out = []
    for d, f, S in dets:
        pol = {'plus': 0.0, 'cross': 0.0}
        for m, arr in A.MODES.items():
            h = bbh_seq(f, pp['mass_1'], pp['mass_2'], pp['luminosity_distance'], pp['a_1'], pp['tilt_1'], pp['phi_12'], pp['a_2'],
                        pp['tilt_2'], pp['phi_jl'], pp['theta_jn'], pp['phase'], frequencies=f, reference_frequency=60.0,
                        waveform_approximant='IMRPhenomXPHM', PhenomXPrecVersion=320, mode_array=arr)
            e = np.exp(-1j * (round(m) / 2.0) * A.phiQ(2.0 * f / round(m), Mt, pfaN, c2pn, c3pn, c35))
            for k in pol: pol[k] = pol[k] + h[k] * e
        out.append(d.get_detector_response(pol, pp, frequencies=f))
    return out


def det(spec, nf):
    return [(F.bilby.gw.detector.get_empty_interferometer(n), f, np.interp(f, *F.LVK[n]))
            for n, c, fmin in spec for f in [np.geomspace(fmin, CFG['fmax'], nf)]]


O4 = F.NETS[0][1]; F.detectors = det
L = ['Fisher widths, O4 (H1+V1, LVK PSDs), GW241011 max-L, XPHM PV320, expanded about Kerr; sigma scales as 1/s for a phase s x phi_Q.',
     f'{"quadrupole model":44s} {"band":>12s} {"sig(dk_s)":>9s} {"sig(A)":>7s} {"sig(a_1)":>8s}']
for lab, c35, use in (('TIGER map (inspiral coefficients, to 207 Hz)', 'none', False),
                      ('analytic 2PN+3PN, all frequencies', 'none', True), ('analytic 2PN+3PN+3.5PN, all frequencies', 'tail+cubic', True)):
    for fmax in (2048.0, 458.0):
        CFG.update(c35=c35, fmax=fmax); F.response = response if use else orig
        _, s, _ = F.fisher(O4, 'dQuadMonS'); _, sA, _ = F.fisher(O4, 'A')
        L.append(f'{lab:44s} {"full" if fmax > 1000 else "f < 458 Hz":>12s} {s["dQuadMonS"]:9.4f} {sA["A"]:7.2f} {s["a_1"]:8.4f}'); print(L[-1], flush=True)
L += ['', 'LVK posterior (real data, private branch): Gaussian-equivalent sigma(dk_s) = 0.063; real-data A width ~2.5.']
open(os.path.join(HERE, 'results', 'fisher_analytic_phase.txt'), 'w').write('\n'.join(L) + '\n')
