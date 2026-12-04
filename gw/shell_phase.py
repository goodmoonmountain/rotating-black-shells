"""Black-shell waveform with the quadrupole (and octupole) phase through the whole inspiral ("on-top" model, 28 Nov 2026).

Public IMRPhenomXPHM (Kerr) is built one co-precessing harmonic at a time (mode_array) and each harmonic (l, m) is multiplied
by exp(-i (m/2) phi(2f/m)), where phi is the analytic PN phase of the spin-induced moments, as in the public PhenomX tidal
models (LALSimIMRPhenomX.c, LALSimNRTunedTides.c), with the black shell's own moments scaled by the amplitude A
(A = 0 Kerr, A = 1 black shell):
  phi(f) = 3/(128 X_1 X_2) [ c2 v^-1 + c3 v + c3.5 v^2 ],  v = (pi M f)^(1/3),
  c2 = -50 sum_i dk_i X_i^2 chi_i^2,   c3 = sum_i (4703.5/8.4 + 2935/6 X_i - 120 X_i^2) dk_i X_i^2 chi_i^2,
  c3.5 (only pn = '235') = -400 pi sum_i dk_i X_i^2 chi_i^2 + cubic-in-spin terms with dk_i and the octupole dl_i,
  dk_i = A [kappa(a_i) - 1],  dl_i = A [J3/J3_Kerr(a_i) - 1],  chi_i = a_i cos(tilt_i).
Above f_stop (default 458 Hz, the black-shell ISCO of GW241011's primary, in the 22 harmonic) the phase is continued
linearly (a time shift): the deviation stops growing there. The value and slope of phi at 60 Hz are removed (a time and
phase shift). waveform_arguments: shell_pn = '23' | '235', shell_fstop.
Source models for bilby: shell_sequence (frequency sequence, for MBGravitationalWaveTransient) and shell_full (full grid,
for injections). Checked against the Fisher code gw/fisher_inspiral_phase.py and, at f_stop = 207 Hz, the TIGER map.
"""
import os, pickle
import numpy as np
import lal
from scipy.interpolate import PchipInterpolator
from bilby.gw.source import binary_black_hole_frequency_sequence as _bbh_seq
import tiger_siqm as T

F0 = 60.0
N_FALLBACK = 0
MODES = {2.0: [[2, 2], [2, -2]], 1.0: [[2, 1], [2, -1]], 3.0: [[3, 3], [3, -3]], 2.0001: [[3, 2], [3, -2]], 4.0: [[4, 4], [4, -4]]}
_rows = pickle.load(open(os.path.join(T.REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined_fine.pkl'), 'rb'))
_t = {round(float(r['chi']), 8): float(r['J3_ratio']) for r in _rows if 0 < float(r['chi']) < 1}; _ck = np.array(sorted(_t))
_L = PchipInterpolator(np.r_[0.0, _ck], np.r_[1.2881, [_t[c] for c in _ck]])
DLAMBDA_BS = lambda c: _L(np.clip(c, 0.0, _ck[-1])) - 1.0          # J3/J3_Kerr - 1 (1.288 at low spin, from the series)


def phase22(f, m1, m2, a_1, a_2, tilt_1, tilt_2, A, pn='23', fstop=458.0):
    M = m1 + m2; XA, XB = m1 / M, m2 / M
    c1, c2 = a_1 * np.cos(tilt_1), a_2 * np.cos(tilt_2)
    k1, k2 = A * float(T.DKAPPA_BS(a_1)), A * float(T.DKAPPA_BS(a_2))
    c2pn = -50.0 * (k1 * XA**2 * c1**2 + k2 * XB**2 * c2**2)
    g = lambda X: (4703.5 / 8.4 + 2935.0 / 6.0 * X - 120.0 * X * X) * X * X
    c3pn = g(XA) * k1 * c1**2 + g(XB) * k2 * c2**2; c35 = 0.0
    if pn == '235':
        o1, o2 = A * float(DLAMBDA_BS(a_1)), A * float(DLAMBDA_BS(a_2))
        c35 = (-400.0 * np.pi * (k1 * c1**2 * XA**2 + k2 * c2**2 * XB**2)
               + 10.0 * ((XA**2 + 308.0 / 3.0 * XA) * c1 + (XB**2 - 89.0 / 3.0 * XB) * c2) * k1 * XA**2 * c1**2
               + 10.0 * ((XB**2 + 308.0 / 3.0 * XB) * c2 + (XA**2 - 89.0 / 3.0 * XA) * c1) * k2 * XB**2 * c2**2
               - 440.0 * o1 * XA**3 * c1**3 - 440.0 * o2 * XB**3 * c2**3)
    pfaN = 3.0 / (128.0 * XA * XB); v = lambda x: (np.pi * M * lal.MTSUN_SI * x) ** (1.0 / 3.0)
    ph = lambda x: pfaN * (c2pn / v(x) + c3pn * v(x) + c35 * v(x)**2)
    dph = pfaN * (-c2pn / v(fstop) + c3pn * v(fstop) + 2 * c35 * v(fstop)**2) / (3.0 * fstop)
    # remove the value and slope at F0: a pure orbital-phase and time shift (the same for every harmonic after the m/2
    # rescaling), so no physics changes, but A is then not degenerate with coalescence time and phase in the sampler
    d0 = pfaN * (-c2pn / v(F0) + c3pn * v(F0) + 2 * c35 * v(F0)**2) / (3.0 * F0)
    fc = np.minimum(f, fstop); return ph(fc) + dph * (f - fc) - ph(F0) - d0 * (f - F0)


def _sum(f, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, A, kw):
    kw = dict(kw); pn = kw.pop('shell_pn', '23'); fstop = float(kw.pop('shell_fstop', 458.0)); kw.pop('frequencies', None)
    def build(kw):
        pol = {'plus': 0.0, 'cross': 0.0}
        for m, arr in MODES.items():
            h = _bbh_seq(f, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase,
                         frequencies=f, mode_array=arr, **kw)
            if h is None: return None
            mm = round(m)
            e = 1.0 if A == 0 else np.exp(-1j * (mm / 2.0) * phase22(2.0 * f / mm, mass_1, mass_2, a_1, a_2, tilt_1, tilt_2, A, pn, fstop))
            for k in pol: pol[k] = pol[k] + h[k] * e
        return pol
    try:
        return build(kw)
    except RuntimeError:
        # For rare parameter values the SpinTaylor precession angles (PrecVersion 320) cannot be built for a single harmonic
        # ("could not compute gamma at the end of inspiral"; 1 in 1500 prior draws, for the 44 harmonic). Use the MSA angles
        # (223) for ALL harmonics of that point, the fallback XPHM itself uses; if that fails too, the point is rejected.
        global N_FALLBACK; N_FALLBACK += 1
        try:
            return build(dict(kw, PhenomXPrecVersion=223))
        except RuntimeError:
            return None


def shell_sequence(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn,
                   phase, A, **kwargs):
    return _sum(np.asarray(kwargs['frequencies']), mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2,
                phi_jl, theta_jn, phase, float(A), kwargs)


def shell_full(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn,
               phase, A, **kwargs):
    kw = dict(kwargs); fmin = kw.pop('minimum_frequency', 20.0); fmax = kw.pop('maximum_frequency', frequency_array[-1])
    msk = (frequency_array >= fmin) & (frequency_array <= fmax)
    p = _sum(frequency_array[msk], mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn,
             phase, float(A), kw)
    out = {}
    for k in p:
        out[k] = np.zeros(len(frequency_array), complex); out[k][msk] = p[k]
    return out
