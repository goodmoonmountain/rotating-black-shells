"""Optimal network SNR of a GW241011-like signal in current and future detector networks, and the implied separation of
the black-shell prediction from Kerr under the letter's illustrative scaling (the gravitational paper.tex, Fig. 4b / Methods).

Source: LVK's maximum-likelihood sample of the GW241011 common-deviation run (detector-frame masses 22.7 + 5.8 Msun,
231 Mpc, its sky position and orientation), Kerr waveform (public IMRPhenomXPHM, PrecVersion 320, LVK's preferred
model for GW241011). Same distance and orientation in every network: "this very event, observed with that network".
Networks (detector locations and arm geometry from bilby; Earth rotation during the signal neglected):
  O4 as observed     H1 + V1 with LVK's PSDs for GW241011, 20 Hz (reference; should give ~35)
  A+ (O5)            H1, L1 at A+ design (LIGO-T1500293) + V1 at AdV design, 10 Hz
  A#                 H1, L1 at A# (LIGO-T2300041) + V1 at AdV design, 10 Hz
  ET                 ET-D triangle (bilby 'ET', 3 interferometers), 5 Hz
  CE 40 km           one 40 km Cosmic Explorer (CE-T2000017; bilby 'CE' site/orientation), 5 Hz
  CE 40 + CE 20      the 40 km at bilby's CE site plus a 20 km at the L1 site and orientation (illustrative placement)
  ET + CE 40         both
Scaling: delta kappa / sigma = (0.039 / 0.063) * rho / 35.8, sigma from LVK's 90% width at GWOSC SNR 35.8.
We also show it with sigma x 2.2 (if LVK's delta kappa moves the waveform 2.2x more than the textbook term:
gw/compare_lvk_branch.py). Run: source ~/.venvs/gw/bin/activate && python gw/snr_future_detectors.py
-> gw/results/snr_future_detectors.{txt,csv}
"""
import os, sys, warnings
import numpy as np
warnings.filterwarnings('ignore')
import bilby
bilby.core.utils.logger.setLevel('ERROR')
sys.argv = [sys.argv[0], 'none']
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_gw241011_dks as R

NC = os.path.join(HERE, 'noise_curves')
BNC = os.path.join(os.path.dirname(bilby.__file__), 'gw', 'detector', 'noise_curves')
ps = R.g['posterior_samples'][()]
i0 = int(np.argmax(ps['log_likelihood']))
keys = ['chirp_mass', 'mass_ratio', 'a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_12', 'phi_jl', 'theta_jn', 'luminosity_distance',
        'phase', 'ra', 'dec', 'psi', 'geocent_time']
inj = {k: float(ps[k][i0]) for k in keys}
DUR, FS = 512.0, 4096.0
START = inj['geocent_time'] + 2 - DUR


def asd(path):
    return bilby.gw.detector.PowerSpectralDensity(asd_file=path)


def psd(path):
    return bilby.gw.detector.PowerSpectralDensity(psd_file=path)


def ifo(name, curve, fmin, site=None):
    d = bilby.gw.detector.get_empty_interferometer(site or name) if name != 'ET' else None
    if site:
        d.name = name
    d.power_spectral_density = curve; d.minimum_frequency = fmin; d.maximum_frequency = FS / 2
    return d


def network(spec):
    ifos = bilby.gw.detector.InterferometerList([])
    for name, curve, fmin, site in spec:
        if name == 'ET':
            for d in bilby.gw.detector.get_empty_interferometer('ET'):
                d.power_spectral_density = curve; d.minimum_frequency = fmin; d.maximum_frequency = FS / 2
                ifos.append(d)
        else:
            ifos.append(ifo(name, curve, fmin, site))
    return ifos


def snr(ifos, dur=DUR):
    st = inj['geocent_time'] + 2 - dur
    wg = bilby.gw.WaveformGenerator(duration=dur, sampling_frequency=FS, start_time=st,
                                    frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
                                    parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
                                    waveform_arguments=dict(waveform_approximant='IMRPhenomXPHM', reference_frequency=60.,
                                                            minimum_frequency=min(i.minimum_frequency for i in ifos),
                                                            PhenomXPrecVersion=320))
    for i in ifos:
        i.set_strain_data_from_zero_noise(sampling_frequency=FS, duration=dur, start_time=st)
    ifos.inject_signal(waveform_generator=wg, parameters=inj)
    per = {i.name: float(np.sqrt(i.meta_data['optimal_SNR']**2)) for i in ifos}
    return float(np.sqrt(sum(v**2 for v in per.values()))), per


lvk = {d: bilby.gw.detector.PowerSpectralDensity(frequency_array=np.array(R.g['psds'][d])[:, 0],
                                                 psd_array=np.array(R.g['psds'][d])[:, 1]) for d in ('H1', 'V1')}
AP, ASH, ADV = asd(os.path.join(BNC, 'Aplus_asd.txt')), asd(os.path.join(NC, 'Asharp_strain.txt')), asd(os.path.join(BNC, 'AdV_asd.txt'))
ETD, CE40, CE20 = psd(os.path.join(BNC, 'ET_D_psd.txt')), asd(os.path.join(NC, 'cosmic_explorer_40km_strain.txt')), \
    asd(os.path.join(NC, 'cosmic_explorer_20km_strain.txt'))
nets = [
    ('O4 as observed (H1+V1, LVK PSDs)', [('H1', lvk['H1'], 20., None), ('V1', lvk['V1'], 20., None)], 32.0),
    ('A+ (O5): H1, L1 A+; V1 AdV design', [('H1', AP, 10., None), ('L1', AP, 10., None), ('V1', ADV, 10., None)], 128.0),
    ('A#: H1, L1 A#; V1 AdV design', [('H1', ASH, 10., None), ('L1', ASH, 10., None), ('V1', ADV, 10., None)], 128.0),
    ('ET (ET-D triangle)', [('ET', ETD, 5., None)], DUR),
    ('CE 40 km', [('CE', CE40, 5., None)], DUR),
    ('CE 40 km + CE 20 km (at L1 site)', [('CE', CE40, 5., None), ('CE20', CE20, 5., 'L1')], DUR),
    ('ET + CE 40 km', [('ET', ETD, 5., None), ('CE', CE40, 5., None)], DUR),
]
rows = []
for lab, spec, dur in nets:
    rho, per = snr(network(spec), dur)
    sep = 0.039 / 0.063 * rho / 35.8
    rows.append((lab, rho, sep, sep / 2.2, ', '.join(f'{k} {v:.0f}' for k, v in per.items())))
lines = ['GW241011 (LVK maxL sample, 231 Mpc, its sky position/orientation), Kerr XPHM: optimal network SNR and the letter\'s',
         'illustrative separation of the black-shell prediction from Kerr, delta kappa / sigma = 0.619 rho / 35.8',
         '(last column: the same if LVK\'s delta kappa is 2.2x stronger than the textbook term, i.e. sigma x 2.2)', '',
         f'{"network":40s} {"SNR":>6s} {"sep.":>6s} {"sep./2.2":>8s}   per detector']
for r in rows:
    lines.append(f'{r[0]:40s} {r[1]:6.0f} {r[2]:6.1f} {r[3]:8.1f}   {r[4]}')
open(os.path.join(HERE, 'results', 'snr_future_detectors.txt'), 'w').write('\n'.join(lines) + '\n')
with open(os.path.join(HERE, 'results', 'snr_future_detectors.csv'), 'w') as f:
    f.write('network,snr,separation_sigma,separation_sigma_if_2.2x,per_detector\n')
    for r in rows: f.write(f'"{r[0]}",{r[1]:.1f},{r[2]:.2f},{r[3]:.2f},"{r[4]}"\n')
print('\n'.join(lines))
