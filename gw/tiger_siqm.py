"""Spin-induced quadrupole (SIQM) in PUBLIC IMRPhenomXPHM through its TIGER phase deviations.

Public LALSuite XPHM ignores dQuadMon1/2. LVK's GW241011 SIQM analysis (Divyajyoti+ 2024, arXiv:2311.05506) modifies the
2PN and 3PN inspiral phase coefficients of XPHM; those are exactly the coefficients the TIGER parameters NonGRDChi4 and
NonGRDChi6 shift. In TaylorF2, dQuadMon changes only v[4] and v[6] of the phasing series (validate_tiger_siqm.py), so

    NonGRDChi4 = Delta phi_4^SIQM / c4(eta),     NonGRDChi6 = Delta phi_6^SIQM / c6_XAS(eta),

where Delta phi_k^SIQM is taken from LALSimulation's own TaylorF2 phasing (SimInspiralTaylorF2AlignedPhasing with and
without dQuadMon, aligned spin components chi_iz = a_i cos(tilt_i) at the reference frequency), c4 is the non-spinning
2PN coefficient (TIGER in XAS multiplies it), and c6_XAS is the coefficient a unit NonGRDChi6 multiplies in XAS/XPHM,
measured numerically on an eta grid (it differs from TaylorF2's by 11-15%) and cached in results/tiger_c6_table.npz.

Provides: dchi_from_dquadmon(m1, m2, chi1z, chi2z, dq1, dq2), conversion functions for bilby (dQuadMonS/A or the
black-shell amplitude A -> NonGRDChi4/6), and source models (full grid and relative binning) with explicit NonGRDChi4/6.
"""
import os, pickle
import numpy as np
import lal, lalsimulation as ls
from scipy.interpolate import PchipInterpolator
from bilby.gw.source import lal_binary_black_hole_relative_binning
from bilby.gw.conversion import convert_to_lal_binary_black_hole_parameters

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
C6_FILE = os.path.join(HERE, 'results', 'tiger_c6_table.npz')


def c4_ns(eta):
    """Non-spinning 2PN phase coefficient including the Newtonian 3/(128 eta) (what unit NonGRDChi4 multiplies)."""
    return 3 / (128 * eta) * (15293365 / 508032 + 27145 / 504 * eta + 3085 / 72 * eta**2)


def _measure_c(app, eta, k, Mtot=30.0, df=1 / 64, flo=15.0, fhi=60.0):
    """Coefficient of v^(k-5) added to the phasing series by unit NonGRDChi_k, from a pure-shape fit of the phase change."""
    m1 = Mtot / (1 + (1 - 2 * eta - np.sqrt(1 - 4 * eta)) / (2 * eta)) if eta < 0.25 else Mtot / 2
    m2 = Mtot - m1

    def wf(val):
        d = lal.CreateDict()
        if val: getattr(ls, f'SimInspiralWaveformParamsInsertNonGRDChi{k}')(d, val)
        hp, _ = ls.SimInspiralChooseFDWaveform(m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0, 0, 0, 0, 0, 0, 400e6 * lal.PC_SI,
                                               0.5, 0, 0, 0, 0, df, flo, 2048, 20, d, app)
        return hp.data.data
    a, b = wf(0.0), wf(0.01)
    f = np.arange(len(a)) * df; m = (f > flo) & (f < fhi); ff = f[m]
    e = np.unwrap(np.angle(b[m] / a[m])) / 0.01
    v = (np.pi * Mtot * lal.MTSUN_SI * ff)**(1 / 3)
    X = np.c_[v**(k - 5), np.ones_like(ff), ff]
    return -np.linalg.lstsq(X, e, rcond=None)[0][0]      # sign: np.angle convention opposite to the phasing series


def _c6_table():
    if not os.path.exists(C6_FILE):
        etas = np.r_[np.linspace(0.04, 0.24, 41), 0.245, 0.2499, 0.25]
        c6 = np.array([_measure_c(ls.IMRPhenomXAS, e, 6) for e in etas])
        os.makedirs(os.path.dirname(C6_FILE), exist_ok=True); np.savez(C6_FILE, eta=etas, c6=c6)
    t = np.load(C6_FILE)
    return PchipInterpolator(t['eta'], t['c6'])


C6_XAS = _c6_table()


def dchi_from_dquadmon(m1, m2, chi1z, chi2z, dq1, dq2):
    """TIGER (NonGRDChi4, NonGRDChi6) for XAS/XPHM equivalent to the SIQM deviations dQuadMon1/2. Scalars."""
    d0 = lal.CreateDict(); d1 = lal.CreateDict()
    ls.SimInspiralWaveformParamsInsertdQuadMon1(d1, float(dq1)); ls.SimInspiralWaveformParamsInsertdQuadMon2(d1, float(dq2))
    p0 = ls.SimInspiralTaylorF2AlignedPhasing(float(m1), float(m2), float(chi1z), float(chi2z), d0)
    p1 = ls.SimInspiralTaylorF2AlignedPhasing(float(m1), float(m2), float(chi1z), float(chi2z), d1)
    eta = m1 * m2 / (m1 + m2)**2
    return (p1.v[4] - p0.v[4]) / c4_ns(eta), (p1.v[6] - p0.v[6]) / float(C6_XAS(eta))


def _kappa_table():
    rows = pickle.load(open(os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined_fine.pkl'), 'rb'))
    t = {round(float(r['chi']), 8): float(r['M2_ratio']) for r in rows if 0 < float(r['chi']) < 1}
    ck = np.array(sorted(t))
    K = PchipInterpolator(np.r_[0.0, ck], np.r_[1.1660405, [t[c] for c in ck]])
    return lambda c: K(np.clip(c, 0.0, ck[-1])) - 1.0


DKAPPA_BS = _kappa_table()


def _add_dchi(p, added):
    c1z = p['a_1'] * np.cos(p.get('tilt_1', 0.0)); c2z = p['a_2'] * np.cos(p.get('tilt_2', 0.0))
    p['NonGRDChi4'], p['NonGRDChi6'] = dchi_from_dquadmon(p['mass_1'], p['mass_2'], c1z, c2z, p['dQuadMon1'], p['dQuadMon2'])
    return p, added + ['NonGRDChi4', 'NonGRDChi6']


def convert_siqm_tiger(parameters):
    """dQuadMonS, dQuadMonA (LVK) or dQuadMon1/2 -> NonGRDChi4/6."""
    p, added = convert_to_lal_binary_black_hole_parameters(parameters)
    if 'dQuadMonS' in p:
        p['dQuadMon1'] = p['dQuadMonS'] + p.get('dQuadMonA', 0.0); p['dQuadMon2'] = p['dQuadMonS'] - p.get('dQuadMonA', 0.0)
    p.setdefault('dQuadMon1', 0.0); p.setdefault('dQuadMon2', 0.0)
    return _add_dchi(p, added + ['dQuadMon1', 'dQuadMon2'])


def convert_blackshell_tiger(parameters):
    """Black-shell amplitude A: dQuadMon_i = A [kappa_BS(a_i) - 1] -> NonGRDChi4/6 (A = 0 Kerr, A = 1 black shell)."""
    p, added = convert_to_lal_binary_black_hole_parameters(parameters)
    A = p.get('A', 0.0)
    p['dQuadMon1'] = A * float(DKAPPA_BS(p['a_1'])); p['dQuadMon2'] = A * float(DKAPPA_BS(p['a_2']))
    return _add_dchi(p, added + ['dQuadMon1', 'dQuadMon2'])


def tiger_relative_binning(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2,
                           phi_jl, theta_jn, phase, NonGRDChi4, NonGRDChi6, **kwargs):
    return lal_binary_black_hole_relative_binning(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn,
        phase, NonGRDChi4=float(NonGRDChi4), NonGRDChi6=float(NonGRDChi6), **kwargs)


def tiger_full(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2,
               phi_jl, theta_jn, phase, NonGRDChi4, NonGRDChi6, **kwargs):
    kwargs.pop('fiducial', None); kwargs.pop('frequency_bin_edges', None)
    return tiger_relative_binning(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2,
                                  phi_jl, theta_jn, phase, NonGRDChi4, NonGRDChi6, fiducial=1, **kwargs)


def tiger_sequence(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2,
                   phi_jl, theta_jn, phase, NonGRDChi4, NonGRDChi6, **kwargs):
    """Frequency-sequence model for bilby's MBGravitationalWaveTransient (multibanding, Morisaki 2021), which handles
    higher modes. bilby's RelativeBinning likelihood does NOT work with XPHM (ln L off by ~40 even at the fiducial point,
    also for plain XPHM without TIGER; fine for XP): use multibanding. Pass PhenomXHMThresholdMband = 0 and
    PhenomXPHMThresholdMband = 0 in waveform_arguments: XPHM's internal multibanding adds ~0.1 scatter in ln L."""
    from bilby.gw.source import binary_black_hole_frequency_sequence
    return binary_black_hole_frequency_sequence(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn,
        phase, NonGRDChi4=float(NonGRDChi4), NonGRDChi6=float(NonGRDChi6), **kwargs)
