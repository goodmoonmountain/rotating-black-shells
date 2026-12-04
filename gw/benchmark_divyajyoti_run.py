"""Sampled version of the public benchmark (gw/benchmark_divyajyoti.py): Divyajyoti et al. 2024 (arXiv:2311.05506), q = 5 case,
redone with OUR quadrupole implementation (TIGER map, gw/tiger_siqm.py). Their text quotes a 90% bound of 0.18 on dkappa_s for
this case, recovered with the aligned-spin model IMRPhenomXHM from a precessing IMRPhenomXPHM injection; our Fisher with an
aligned-spin injection gave a 90% half-width of 0.75. This run tests whether the mis-specified recovery (precessing signal,
aligned-spin model) produces their narrow number.

Injection (their Table 1 and Fig. 2, q = 5): m1 = 25, m2 = 5 Msun (detector frame), a1 = 0.6164, a2 = 0.5913, tilt_1 = 0.2315,
tilt_2 = 0.9374, phi_12 = 0, phi_jl = 3.7926, theta_jn = 0.4606, ra = dec = psi = phase = 0, t = 1126259462, dkappa_s = 0;
IMRPhenomXPHM (default precession version), zero noise, H1 + L1 (aLIGO design) + V1 (AdV design), 20-2048 Hz, 8 s,
distance set for network SNR 40.
Recovery: IMRPhenomXHM (aligned spins) + TIGER map with dkappa_1 = dkappa_2 = dkappa_s; their priors: dkappa_s U(-500, 500),
1/q U(0.125, 1), chirp mass 0.5x-3x injected, aligned spins (bilby AlignedSpin, a_max 0.99), d_L uniform in source frame
100-1000 Mpc (distance marginalised), isotropic angles; geocent time +-0.1 s (theirs +-2 s). Multibanding likelihood, dynesty
nlive 500, naccept 60, acceptance-walk, 8 processes.
  source ~/.venvs/gw/bin/activate
  python gw/benchmark_divyajyoti_run.py dry          (SNR, ln L at the injection, time per likelihood call)
  nohup python gw/benchmark_divyajyoti_run.py > gw/runs/bench_div/run.log 2>&1 &
-> gw/runs/bench_div/ (bilby result), summary with  python gw/benchmark_divyajyoti_run.py report
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.path.join(HERE, 'runs', 'bench_div'); os.makedirs(OUT, exist_ok=True)
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'

if MODE == 'report':
    import bilby
    r = bilby.core.result.read_in_result(os.path.join(OUT, 'bench_div_result.json')); x = r.posterior['dQuadMonS'].to_numpy()
    q5, q50, q95 = np.percentile(x, [5, 50, 95])
    L = [f'Divyajyoti et al. 2024 q = 5 case, our TIGER map, XPHM injection -> XHM recovery, {len(x)} samples',
         f'dkappa_s median {q50:+.3f}, 90% [{q5:+.3f}, {q95:+.3f}]: half-width {(q95 - q5) / 2:.3f}, full width {q95 - q5:.3f}, '
         f'std {x.std():.3f}', 'paper (their implementation): 90% bound 0.18; our Fisher (aligned injection): half-width 0.75',
         f'corr(dkappa_s, chi_1) {np.corrcoef(x, r.posterior["chi_1"])[0, 1]:+.2f}']
    for k in ('chirp_mass', 'mass_ratio', 'chi_1', 'chi_2'):
        v = r.posterior[k]; L.append(f'  {k}: median {np.median(v):.4g}, 90% [{np.percentile(v, 5):.4g}, {np.percentile(v, 95):.4g}]')
    open(os.path.join(OUT, 'report.txt'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); sys.exit()

import bilby
import tiger_siqm as T
bilby.core.utils.logger.setLevel('INFO')
BNC = os.path.join(os.path.dirname(bilby.__file__), 'gw', 'detector', 'noise_curves')
PSD = {'H1': 'aLIGO_ZERO_DET_high_P_psd.txt', 'L1': 'aLIGO_ZERO_DET_high_P_psd.txt', 'V1': 'AdV_psd.txt'}
DUR, FS, FMIN, FMAX, TGPS = 8.0, 4096.0, 20.0, 2048.0, 1126259462.0
START = TGPS + 2.0 - DUR
m1, m2 = 25.0, 5.0
inj = dict(mass_1=m1, mass_2=m2, chirp_mass=(m1 * m2)**0.6 / (m1 + m2)**0.2, mass_ratio=m2 / m1, a_1=0.6164, a_2=0.5913,
           tilt_1=0.2315, tilt_2=0.9374, phi_12=0.0, phi_jl=3.7926, theta_jn=0.4606, phase=0.0, ra=0.0, dec=0.0, psi=0.0,
           geocent_time=TGPS, luminosity_distance=400.0, dQuadMonS=0.0)

wf_inj = bilby.gw.WaveformGenerator(duration=DUR, sampling_frequency=FS, start_time=START,
                                    frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
                                    parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
                                    waveform_arguments=dict(waveform_approximant='IMRPhenomXPHM', reference_frequency=20.0,
                                                            minimum_frequency=FMIN, maximum_frequency=FMAX))
ifos = bilby.gw.detector.InterferometerList([])
for det, fn in PSD.items():
    ifo = bilby.gw.detector.get_empty_interferometer(det)
    ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(psd_file=os.path.join(BNC, fn))
    ifo.minimum_frequency, ifo.maximum_frequency = FMIN, FMAX
    ifo.set_strain_data_from_zero_noise(sampling_frequency=FS, duration=DUR, start_time=START); ifos.append(ifo)
# distance for network SNR 40
pol = wf_inj.frequency_domain_strain(inj)
snr = np.sqrt(sum(ifo.optimal_snr_squared(ifo.get_detector_response(pol, inj)).real for ifo in ifos))
inj['luminosity_distance'] *= snr / 40.0
ifos.inject_signal(waveform_generator=wf_inj, parameters=inj)

Mc = inj['chirp_mass']
pr = bilby.gw.prior.BBHPriorDict(aligned_spin=True)
pr['chirp_mass'] = bilby.gw.prior.UniformInComponentsChirpMass(0.5 * Mc, 3.0 * Mc, name='chirp_mass')
pr['mass_ratio'] = bilby.gw.prior.UniformInComponentsMassRatio(0.125, 1.0, name='mass_ratio')
pr['luminosity_distance'] = bilby.gw.prior.UniformSourceFrame(100.0, 1000.0, name='luminosity_distance')
pr['chi_1'] = bilby.gw.prior.AlignedSpin(a_prior=bilby.core.prior.Uniform(0, 0.99), name='chi_1')
pr['chi_2'] = bilby.gw.prior.AlignedSpin(a_prior=bilby.core.prior.Uniform(0, 0.99), name='chi_2')
pr['geocent_time'] = bilby.core.prior.Uniform(TGPS - 0.1, TGPS + 0.1, name='geocent_time')
for k in ('mass_1', 'mass_2'): pr.pop(k, None)
pr['dQuadMonS'] = bilby.core.prior.Uniform(-500, 500, name='dQuadMonS'); pr['dQuadMonA'] = bilby.core.prior.DeltaFunction(0.0, name='dQuadMonA')

wf_rec = bilby.gw.WaveformGenerator(duration=DUR, sampling_frequency=FS, start_time=START,
                                    frequency_domain_source_model=T.tiger_sequence, parameter_conversion=T.convert_siqm_tiger,
                                    waveform_arguments=dict(waveform_approximant='IMRPhenomXHM', reference_frequency=20.0,
                                                            PhenomXHMThresholdMband=0))
like = bilby.gw.likelihood.MBGravitationalWaveTransient(ifos, wf_rec, reference_chirp_mass=pr['chirp_mass'].minimum, highest_mode=4,
                                                        priors=pr, distance_marginalization=True,
                                                        distance_marginalization_lookup_table=os.path.join(OUT, 'distance_lookup.npz'))
truth = {k: inj[k] for k in ('chirp_mass', 'mass_ratio', 'theta_jn', 'phase', 'ra', 'dec', 'psi', 'geocent_time', 'dQuadMonS')}
truth.update(chi_1=inj['a_1'] * np.cos(inj['tilt_1']), chi_2=inj['a_2'] * np.cos(inj['tilt_2']), dQuadMonA=0.0,
             luminosity_distance=inj['luminosity_distance'])
if MODE == 'dry':
    like.parameters.update(truth); t0 = time.time(); v = [like.log_likelihood_ratio() for _ in range(20)]; dt = (time.time() - t0) / 20
    print(f'SNR scaled to 40 (d_L {inj["luminosity_distance"]:.0f} Mpc); ln L ratio at the aligned projection of the injection '
          f'{v[0]:.2f} (SNR^2/2 = 800); {dt * 1e3:.1f} ms per likelihood call')
    for dk in (0.2, 1.0): like.parameters['dQuadMonS'] = dk; print(f'  dkappa_s = {dk}: ln L ratio {like.log_likelihood_ratio():.2f}')
    sys.exit()
import multiprocessing, functools
multiprocessing.set_start_method('fork', force=True)   # macOS default is spawn, which reruns this script in every worker
_mt = int(os.environ.get('POOL_MAXTASKS', 20))
if _mt > 0:
    multiprocessing.Pool = functools.partial(multiprocessing.Pool, maxtasksperchild=_mt)
bilby.run_sampler(likelihood=like, priors=pr, sampler='dynesty', nlive=500, naccept=60, sample='acceptance-walk', npool=8,
                  check_point_delta_t=600, print_method='interval-60', outdir=OUT, label='bench_div',
                  resume=os.environ.get('RESUME') == '1', check_point_plot=False, injection_parameters=truth)
