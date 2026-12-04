"""Public benchmark for our spin-induced-quadrupole implementation: the zero-noise injections of Divyajyoti et al. 2024
(arXiv:2311.05506, the methods paper LVK cite for their SIQM test), redone as a Fisher calculation with our TIGER map
(gw/tiger_siqm.py: textbook 2PN + 3PN quadrupole term through XPHM/XHM's TIGER inspiral coefficients).

Their set-up (Sec. II-III, Table 1, Fig. 2): total mass 30 Msun (detector frame), q = m1/m2 = 1.5, 3, 5; chi_1z = 0.6,
chi_2z = 0.35 (a1 = 0.6164, a2 = 0.5913 at small tilts; chi_eff = 0.56 at q = 5); theta_jn = 0.4606; ra = dec = psi = 0;
network SNR 40 in two advanced LIGO + advanced Virgo at design sensitivity; zero noise; dkappa_s free (U(-500, 500)),
dkappa_a = 0. Reported in the text for recovery with the aligned-spin higher-mode model IMRPhenomXHM: the 90% bound on
dkappa_s "improves from 1.3 to 0.18" from q = 1.5 to q = 5.
Not stated there: frequency band and exact PSD files; here 20-2048 Hz, aLIGO_ZERO_DET_high_P and AdV design (bilby).
We recover with IMRPhenomXHM (aligned spins) as in their quoted numbers, 11 parameters + distance, broad Gaussian priors.
Fisher was ~1.4x too narrow against our sampled GW241011 injections, so compare 1.4 x Fisher with their sampled numbers.
Run: source ~/.venvs/gw/bin/activate && python gw/benchmark_divyajyoti.py  -> gw/results/benchmark_divyajyoti.md
"""
import os, sys
import numpy as np
import bilby
from bilby.gw.source import binary_black_hole_frequency_sequence as seq
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tiger_siqm as T
bilby.core.utils.logger.setLevel('ERROR')
BNC = os.path.join(os.path.dirname(bilby.__file__), 'gw', 'detector', 'noise_curves')
PSD = {'H1': 'aLIGO_ZERO_DET_high_P_psd.txt', 'L1': 'aLIGO_ZERO_DET_high_P_psd.txt', 'V1': 'AdV_psd.txt'}
NF, FMIN, FMAX = 20000, 20.0, 2048.0
DETS = []
for name, fn in PSD.items():
    d = bilby.gw.detector.get_empty_interferometer(name); f = np.geomspace(FMIN, FMAX, NF)
    DETS.append((d, f, bilby.gw.detector.PowerSpectralDensity(psd_file=os.path.join(BNC, fn)).power_spectral_density_interpolated(f)))
STEP = dict(chirp_mass=2e-4, mass_ratio=2e-3, chi_1=2e-3, chi_2=2e-3, dQuadMonS=2e-2, theta_jn=2e-3, phase=2e-3, psi=2e-3,
            geocent_time=2e-5, ra=2e-4, dec=2e-4)
PRI = dict(chi_1=0.99 / 3**0.5, chi_2=0.99 / 3**0.5, theta_jn=0.68, phase=1.81, psi=0.91, mass_ratio=0.875 / 12**0.5)


def resp(p, approx):
    m1, m2 = bilby.gw.conversion.chirp_mass_and_mass_ratio_to_component_masses(p['chirp_mass'], p['mass_ratio'])
    d4, d6 = T.dchi_from_dquadmon(m1, m2, p['chi_1'], p['chi_2'], p['dQuadMonS'], p['dQuadMonS'])
    out = []
    for d, f, S in DETS:
        pol = seq(f, m1, m2, p['luminosity_distance'], abs(p['chi_1']), 0.0 if p['chi_1'] >= 0 else np.pi, 0.0, abs(p['chi_2']),
                  0.0 if p['chi_2'] >= 0 else np.pi, 0.0, p['theta_jn'], p['phase'], frequencies=f, reference_frequency=20.0,
                  waveform_approximant=approx, NonGRDChi4=float(d4), NonGRDChi6=float(d6))
        out.append(d.get_detector_response(pol, dict(p, geocent_time=p['geocent_time']), frequencies=f))
    return out


def inner(a, b):
    return sum(4 * np.trapezoid((x * np.conj(y)).real / S, f) for x, y, (d, f, S) in zip(a, b, DETS))


def fisher(qbig, approx='IMRPhenomXHM', scale=1.0):
    M = 30.0; m1 = M * qbig / (1 + qbig); m2 = M - m1
    p = dict(chirp_mass=(m1 * m2)**0.6 / M**0.2, mass_ratio=m2 / m1, chi_1=0.6, chi_2=0.35, dQuadMonS=0.0, theta_jn=0.4606,
             phase=0.0, psi=0.0, geocent_time=1126259462.0, ra=0.0, dec=0.0, luminosity_distance=1000.0)
    h = resp(p, approx); rho = np.sqrt(inner(h, h)); p['luminosity_distance'] *= rho / 40.0   # network SNR 40
    h0 = resp(p, approx); names = list(STEP) + ['ln_d']; der = []
    for k in names:
        if k == 'ln_d': der.append([-x for x in h0]); continue
        e = STEP[k] * scale * (p[k] if k == 'chirp_mass' else 1.0)
        hp, hm = resp(dict(p, **{k: p[k] + e}), approx), resp(dict(p, **{k: p[k] - e}), approx)
        der.append([(a - b) / (2 * e) for a, b in zip(hp, hm)])
    n = len(names); G = np.array([[inner(der[i], der[j]) for j in range(n)] for i in range(n)])
    G += np.diag([1 / PRI[k]**2 if k in PRI else 0.0 for k in names])
    C = np.linalg.inv(G); s = np.sqrt(np.diag(C)); i = names.index('dQuadMonS')
    return s[i], C[i, names.index('chi_1')] / (s[i] * s[names.index('chi_1')]), p['luminosity_distance'], 1 / np.sqrt(G[i, i])


rows = []
for q in (1.5, 3.0, 5.0):
    for approx in ('IMRPhenomXHM', 'IMRPhenomXAS'):
        s, c, dl, s0 = fisher(q, approx); s2 = fisher(q, approx, scale=0.5)[0]
        rows.append((q, approx, s, s2, c, dl, s0))
        print(f'q={q} {approx}: sigma(dks) {s:.4f} (h/2 {s2:.4f}), 90% half-width 1.645 sigma = {1.645 * s:.3f}, '
              f'full width {3.29 * s:.3f}; x1.4: half {1.4 * 1.645 * s:.3f}, full {1.4 * 3.29 * s:.3f}; corr(dks, chi_1) {c:+.2f}; '
              f'd_L {dl:.0f} Mpc; fixed-others sigma {s0:.4f}', flush=True)
md = ['# Benchmark: Divyajyoti et al. 2024 (arXiv:2311.05506) injections, Fisher with our TIGER quadrupole map', '',
      'Total mass 30 Msun, chi_1z = 0.6, chi_2z = 0.35, theta_jn = 0.4606, network SNR 40 (H1, L1 aLIGO design; V1 AdV design),',
      '20-2048 Hz, aligned-spin recovery, dkappa_s with dkappa_a = 0. Paper (XHM recovery, sampled): 90% bound 1.3 at q = 1.5,',
      '0.18 at q = 5 (whether half-width or full width is not stated). Fisher was ~1.4x too narrow against our sampled runs.',
      'Script gw/benchmark_divyajyoti.py.', '',
      '| q | recovery model | Fisher sigma(dk_s) | step/2 | 90% half-width (1.645 sigma) | 90% full width | x1.4 half / full | corr(dk_s, chi_1) | fixed-others sigma | d_L (Mpc) | paper |',
      '|---|---|---|---|---|---|---|---|---|---|---|']
paper = {1.5: '1.3', 3.0: '-', 5.0: '0.18'}
for q, ap, s, s2, c, dl, s0 in rows:
    md.append(f'| {q} | {ap} | {s:.4f} | {s2:.4f} | {1.645 * s:.3f} | {3.29 * s:.3f} | {1.4 * 1.645 * s:.3f} / {1.4 * 3.29 * s:.3f} | '
              f'{c:+.2f} | {s0:.4f} | {dl:.0f} | {paper[q] if ap == "IMRPhenomXHM" else ""} |')
open(os.path.join(HERE, 'results', 'benchmark_divyajyoti.md'), 'w').write('\n'.join(md) + '\n'); print('wrote gw/results/benchmark_divyajyoti.md')


# ---- variant: the quadrupole as the analytic 2PN+3PN phase at ALL frequencies (closest public stand-in for LVK's branch,
# gw/fit_lvk_branch_analytic.py), 22-mode model IMRPhenomXAS: h -> h exp(-i phi_Q(f))
if __name__ == '__main__' and os.environ.get('VARIANT') == 'allf':
    import fit_lvk_branch_analytic as B
    def resp(p, approx):
        m1, m2 = bilby.gw.conversion.chirp_mass_and_mass_ratio_to_component_masses(p['chirp_mass'], p['mass_ratio'])
        pfaN, c2pn, c3pn, ss, sss = B.coeffs(m1, m2, p['chi_1'], p['chi_2'], p['dQuadMonS'], p['dQuadMonS'])
        out = []
        for d, f, S in DETS:
            pol = seq(f, m1, m2, p['luminosity_distance'], abs(p['chi_1']), 0.0 if p['chi_1'] >= 0 else np.pi, 0.0, abs(p['chi_2']),
                      0.0 if p['chi_2'] >= 0 else np.pi, 0.0, p['theta_jn'], p['phase'], frequencies=f, reference_frequency=20.0,
                      waveform_approximant='IMRPhenomXAS')
            e = np.exp(-1j * B.phiQ(f, m1 + m2, pfaN, c2pn, c3pn, 0.0)) if p['dQuadMonS'] else 1.0
            out.append(d.get_detector_response({k: v * e for k, v in pol.items()}, p, frequencies=f))
        return out
    md = ['', '## Variant: analytic 2PN+3PN quadrupole phase at all frequencies (IMRPhenomXAS)', '',
          '| q | Fisher sigma(dk_s) | 90% half-width | 90% full width | corr(dk_s, chi_1) | paper (XHM) |', '|---|---|---|---|---|---|']
    for q in (1.5, 3.0, 5.0):
        s, c, dl, s0 = fisher(q, 'IMRPhenomXAS')
        print(f'all-f q={q}: sigma {s:.4f}, half {1.645 * s:.3f}, full {3.29 * s:.3f}, corr {c:+.2f}', flush=True)
        md.append(f'| {q} | {s:.4f} | {1.645 * s:.3f} | {3.29 * s:.3f} | {c:+.2f} | {paper[q]} |')
    open(os.path.join(HERE, 'results', 'benchmark_divyajyoti.md'), 'a').write('\n'.join(md) + '\n')
