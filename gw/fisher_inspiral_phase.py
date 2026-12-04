"""Fisher forecast for the black-shell amplitude A with the quadrupole (and octupole) entering as the analytic PN phase through
the whole inspiral, up to the black-shell ISCO of the primary (458 Hz in the 22 harmonic), likelihood cut at 458 Hz.

Waveform: public IMRPhenomXPHM (Kerr, PrecVersion 320) built one co-precessing harmonic at a time; each harmonic (l, m) is
multiplied by exp(-i A (m/2) phi(2f/m)), with phi frozen (continued linearly) above 458 Hz, and
  phi(f) = 3/(128 X_A X_B) [ c2 v^-1 + c3 v + c3.5 v^2 ],  v = (pi M f)^(1/3),
  c2  = -50 sum_i dk_i X_i^2 chi_i^2                                                          (2PN, quadrupole)
  c3  = sum_i (4703.5/8.4 + 2935/6 X_i - 120 X_i^2) dk_i X_i^2 chi_i^2                        (3PN, quadrupole)
  c3.5 = -400 pi sum_i dk_i X_i^2 chi_i^2  + cubic-in-spin terms with dk_i and the octupole dl_i   (3.5PN; LALSimNRTunedTides.c)
with the shell's own moments dk_i = kappa(chi_i) - 1 and dl_i = J3/J3_Kerr(chi_i) - 1 (thermal_combined_fine.pkl), chi_i the
spin component along L. Models: 'TIGER' (our earlier map: inspiral coefficients of XPHM, ending at 207 Hz), '2PN+3PN',
'2PN+3PN+3.5PN'. 16-parameter Fisher matrix and networks of gw/fisher_forecast.py; separation shell vs Kerr = 1/sigma(A).
Run: source ~/.venvs/gw/bin/activate && python gw/fisher_inspiral_phase.py   -> gw/results/fisher_inspiral_phase.{txt,csv}
"""
import os, sys, pickle
import numpy as np
import lal
from scipy.interpolate import PchipInterpolator
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fisher_forecast as F
from bilby.gw.source import binary_black_hole_frequency_sequence as bbh_seq
T = F.T; orig = F.response; FC = 458.0; CFG = dict(model='2PN+3PN', fmax=FC)
MODES = {2.0: [[2, 2], [2, -2]], 1.0: [[2, 1], [2, -1]], 3.0: [[3, 3], [3, -3]], 2.0001: [[3, 2], [3, -2]], 4.0: [[4, 4], [4, -4]]}
rows = pickle.load(open(os.path.join(T.REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined_fine.pkl'), 'rb'))
t = {round(float(r['chi']), 8): float(r['J3_ratio']) for r in rows if 0 < float(r['chi']) < 1}; ck = np.array(sorted(t))
_L = PchipInterpolator(np.r_[0.0, ck], np.r_[1.2881, [t[c] for c in ck]])          # J3/J3_Kerr; 1.288 at low spin (series)
DLAMBDA_BS = lambda c: _L(np.clip(c, 0.0, ck[-1])) - 1.0


def phase22(f, pp, A):
    m1, m2 = pp['mass_1'], pp['mass_2']; M = m1 + m2; XA, XB = m1 / M, m2 / M
    c1, c2 = pp['a_1'] * np.cos(pp['tilt_1']), pp['a_2'] * np.cos(pp['tilt_2'])
    k1, k2 = A * float(T.DKAPPA_BS(pp['a_1'])), A * float(T.DKAPPA_BS(pp['a_2']))
    o1, o2 = A * float(DLAMBDA_BS(pp['a_1'])), A * float(DLAMBDA_BS(pp['a_2']))
    c2pn = -50.0 * (k1 * XA**2 * c1**2 + k2 * XB**2 * c2**2)
    g = lambda X: (4703.5 / 8.4 + 2935.0 / 6.0 * X - 120.0 * X * X) * X * X
    c3pn = g(XA) * k1 * c1**2 + g(XB) * k2 * c2**2; c35 = 0.0
    if CFG['model'] == '2PN+3PN+3.5PN':
        c35 = (-400.0 * np.pi * (k1 * c1**2 * XA**2 + k2 * c2**2 * XB**2)
               + 10.0 * ((XA**2 + 308.0 / 3.0 * XA) * c1 + (XB**2 - 89.0 / 3.0 * XB) * c2) * k1 * XA**2 * c1**2
               + 10.0 * ((XB**2 + 308.0 / 3.0 * XB) * c2 + (XA**2 - 89.0 / 3.0 * XA) * c1) * k2 * XB**2 * c2**2
               - 440.0 * o1 * XA**3 * c1**3 - 440.0 * o2 * XB**3 * c2**3)
    pfaN = 3.0 / (128.0 * XA * XB); v = lambda x: (np.pi * M * lal.MTSUN_SI * x) ** (1.0 / 3.0)
    ph = lambda x: pfaN * (c2pn / v(x) + c3pn * v(x) + c35 * v(x)**2)
    dph = pfaN * (-c2pn / v(FC) + c3pn * v(FC) + 2 * c35 * v(FC)**2) / (3.0 * FC)
    fc = np.minimum(f, FC); return ph(fc) + dph * (f - fc)


def response(dets, p, devkey):
    if CFG['model'] == 'TIGER' or p.get(devkey, 0.0) == 0.0:
        return orig(dets, p, devkey)
    pp, _ = T.convert_blackshell_tiger(dict(p)); out = []
    for d, f, S in dets:
        pol = {'plus': 0.0, 'cross': 0.0}
        for m, arr in MODES.items():
            h = bbh_seq(f, pp['mass_1'], pp['mass_2'], pp['luminosity_distance'], pp['a_1'], pp['tilt_1'], pp['phi_12'], pp['a_2'],
                        pp['tilt_2'], pp['phi_jl'], pp['theta_jn'], pp['phase'], frequencies=f, reference_frequency=60.0,
                        waveform_approximant='IMRPhenomXPHM', PhenomXPrecVersion=F.PV, mode_array=arr)
            e = np.exp(-1j * (round(m) / 2.0) * phase22(2.0 * f / round(m), pp, p['A']))
            for k in pol: pol[k] = pol[k] + h[k] * e
        out.append(d.get_detector_response(pol, pp, frequencies=f))
    return out


def detectors(spec, nf):
    out = []
    for name, c, fmin in spec:
        ds = list(F.bilby.gw.detector.get_empty_interferometer('ET')) if name == 'ET' else [F.bilby.gw.detector.get_empty_interferometer(name)]
        for d in ds:
            f = np.geomspace(fmin, CFG['fmax'], nf)
            out.append((d, f, np.interp(f, *F.LVK[name]) if isinstance(c, str) else c.power_spectral_density_interpolated(f)))
    return out


if __name__ == '__main__':
    F.detectors = detectors; F.response = response
    L = ['Fisher forecast for the black-shell amplitude A (A = 1 shell, A = 0 Kerr), GW241011-like source (LVK max-L, 231 Mpc);',
         'likelihood 20 (10, 5) Hz to 458 Hz; quadrupole/octupole phase through the inspiral up to 458 Hz (see docstring).',
         'sep = 1/sigma(A): separation of the shell from Kerr in sigma. Fisher is ~1.4x too narrow at O4 (injections, 28 Nov).', '',
         f'{"network":36s} {"rho(<458)":>9s} | {"TIGER sig(A)":>12s} {"sep":>5s} | {"2PN+3PN":>8s} {"sep":>5s} {"h/2":>7s} | {"+3.5PN":>8s} {"sep":>5s} {"h/2":>7s}']
    csv = ['network,rho_below_458,sigma_A_TIGER,sigma_A_2PN3PN,sigma_A_2PN3PN_halfstep,sigma_A_2PN3PN35PN,sigma_A_2PN3PN35PN_halfstep']
    for lab, spec in F.NETS:
        r = {}
        for model in ('TIGER', '2PN+3PN', '2PN+3PN+3.5PN'):
            CFG['model'] = model; rho, s, _ = F.fisher(spec, 'A'); r[model] = s['A']
            if model != 'TIGER': r[model + 'h'] = F.fisher(spec, 'A', scale=0.5)[1]['A']
        a, b, c = r['TIGER'], r['2PN+3PN'], r['2PN+3PN+3.5PN']
        L.append(f'{lab:36s} {rho:9.0f} | {a:12.3f} {1 / a:5.1f} | {b:8.3f} {1 / b:5.1f} {r["2PN+3PNh"]:7.3f} | {c:8.3f} {1 / c:5.1f} {r["2PN+3PN+3.5PNh"]:7.3f}')
        csv.append(f'"{lab}",{rho:.1f},{a:.4f},{b:.4f},{r["2PN+3PNh"]:.4f},{c:.4f},{r["2PN+3PN+3.5PNh"]:.4f}'); print(L[-1], flush=True)
    open(os.path.join(HERE, 'results', f'fisher_inspiral_phase{F.SUF}.txt'), 'w').write('\n'.join(L) + '\n')
    open(os.path.join(HERE, 'results', f'fisher_inspiral_phase{F.SUF}.csv'), 'w').write('\n'.join(csv) + '\n')
