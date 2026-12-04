"""Profile likelihood of the black-shell amplitude A for the phase23 injection (why the phase23 posteriors lean to A ~ -8).

Same zero-noise set-up as the cluster run gw/runs/inj_A50/A1_fcut458_phase23_np24 (gw/injection_timing.py with
INJ_MODEL=phase23 INJ_FCUT=458, black-shell injection A = 1 at LVK's maximum-likelihood GW241011 sample, H1+V1 with LVK's
PSDs, multibanding likelihood, distance marginalised). For each fixed A on a grid, the log-likelihood ratio is maximised
over the other 14 sampled parameters (Nelder-Mead from the best posterior samples near that A, inside the prior bounds).
Result: the profile ln L_max(A). If it is flat while the posterior mass is lopsided, the lean is prior volume (how much
parameter space sits at each A); if the profile itself is lopsided, it is the likelihood (how well each A can be fitted).
Compared with the posterior's mass per A bin and the injected ln L (zero noise: SNR^2/2, the global maximum).
One process.
  source ~/.venvs/gw/bin/activate
  python gw/profile_A_phase23.py dry        (ln L at the injection, time per call)
  nohup python gw/profile_A_phase23.py > gw/runs/profile_A_phase23/run.log 2>&1 &
-> gw/runs/profile_A_phase23/profile.{csv,md}
"""
import os, sys, time, warnings
import numpy as np
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.path.join(HERE, 'runs', 'profile_A_phase23'); os.makedirs(OUT, exist_ok=True)
RUN = os.path.join(HERE, 'runs', 'inj_A50', 'A1_fcut458_phase23_np24')
MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
GRID = [-40.0, -30.0, -20.0, -14.0, -8.0, -4.0, 0.0, 1.0, 4.0, 8.0, 14.0, 20.0, 30.0, 40.0]
NSTART, MAXEV = 5, 4000

import bilby
from scipy.optimize import minimize
import tiger_siqm as T
import run_gw241011_dks as R
import shell_phase as SP
bilby.core.utils.logger.setLevel('ERROR')

res = bilby.core.result.read_in_result(os.path.join(RUN, 'inj_timing_result.json'))
inj = dict(res.injection_parameters); KEYS = [k for k in res.search_parameter_keys if k != 'A']
DUR, FMIN = R.DUR, R.FMIN; START = R.TRIG + 2.0 - DUR
EXTRA = dict(PhenomXHMThresholdMband=0, PhenomXPHMThresholdMband=0, PhenomXPrecVersion=320, shell_pn='23', shell_fstop=458.0)


def wg(model):
    w = dict(waveform_approximant='IMRPhenomXPHM', reference_frequency=R.FREF, **EXTRA)
    if model is not SP.shell_sequence: w.update(minimum_frequency=FMIN, maximum_frequency=R.FMAX)
    return bilby.gw.WaveformGenerator(duration=DUR, sampling_frequency=R.FS, start_time=START, frequency_domain_source_model=model,
                                      parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
                                      waveform_arguments=w)


ifos = bilby.gw.detector.InterferometerList([])
for d in ('H1', 'V1'):
    ifo = bilby.gw.detector.get_empty_interferometer(d)
    ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=np.array(R.g['psds'][d])[:, 0],
                                                                         psd_array=np.array(R.g['psds'][d])[:, 1])
    ifo.minimum_frequency, ifo.maximum_frequency = FMIN, 458.0
    ifo.set_strain_data_from_zero_noise(sampling_frequency=R.FS, duration=DUR, start_time=START); ifos.append(ifo)
ifos.inject_signal(waveform_generator=wg(SP.shell_full), parameters=inj)
pr = R.priors()
for k in [k for k in pr if k.startswith('recalib_') or k in ('dQuadMonS', 'dQuadMonA')]: pr.pop(k)
pr['A'] = bilby.core.prior.Uniform(-50, 50, name='A')
like = bilby.gw.likelihood.MBGravitationalWaveTransient(
    ifos, wg(SP.shell_sequence), reference_chirp_mass=pr['chirp_mass'].minimum, highest_mode=4, priors=pr,
    distance_marginalization=True, reference_frame='H1V1', time_reference='H1',
    distance_marginalization_lookup_table=os.path.join(RUN, 'distance_lookup.npz'))
LO = np.array([pr[k].minimum for k in KEYS]); HI = np.array([pr[k].maximum for k in KEYS])
NCALL = [0]
like.parameters['luminosity_distance'] = inj['luminosity_distance']   # marginalised, but the generator wants a value


def lnl(x, A):
    if np.any(x < LO) or np.any(x > HI): return -1e10
    like.parameters.update(dict(zip(KEYS, x)), A=A); NCALL[0] += 1
    v = like.log_likelihood_ratio()
    return v if np.isfinite(v) else -1e10


x_inj = np.array([inj[k] for k in KEYS])
if MODE == 'dry':
    t0 = time.time(); v = [lnl(x_inj, 1.0) for _ in range(5)]; dt = (time.time() - t0) / 5
    snr2 = sum(ifo.meta_data['optimal_SNR']**2 for ifo in ifos)
    print(f'ln L ratio at the injection {v[0]:.2f} (SNR^2/2 = {snr2 / 2:.2f}); {dt * 1e3:.0f} ms per call; '
          f'estimate {len(GRID) * NSTART * MAXEV * dt / 3600:.1f} h for {len(GRID)} A values x {NSTART} starts x {MAXEV} calls')
    sys.exit()

P = res.posterior; Apost = P['A'].to_numpy(); Lpost = P['log_likelihood'].to_numpy(); X = P[KEYS].to_numpy()
scale = X.std(axis=0)
rows = []; L_inj = lnl(x_inj, 1.0)
print(f'ln L at the injection (A = 1, true parameters): {L_inj:.3f}', flush=True)
for A in GRID:
    near = np.argsort(np.abs(Apost - A) + 1e-3 * (Lpost.max() - Lpost))[:200]           # samples near this A
    starts = near[np.argsort(-Lpost[near])[:NSTART]]                                     # the best of them
    best, t0 = (-np.inf, None), time.time()
    for s in starts:
        x0 = X[s].copy(); simplex = np.vstack([x0] + [x0 + 0.5 * scale[j] * np.eye(len(KEYS))[j] for j in range(len(KEYS))])
        simplex = np.clip(simplex, LO, HI)
        r = minimize(lambda x: -lnl(x, A), x0, method='Nelder-Mead',
                     options=dict(maxfev=MAXEV, initial_simplex=simplex, xatol=1e-6, fatol=1e-3))
        if -r.fun > best[0]: best = (-r.fun, r.x)
    m = np.abs(Apost - A) < 2.5
    rows.append((A, best[0], best[0] - L_inj, int(m.sum()), Lpost[near].max(),
                 *[best[1][KEYS.index(k)] for k in ('chirp_mass', 'mass_ratio', 'a_1', 'tilt_1')]))
    x = best[1]; q = x[KEYS.index('mass_ratio')]
    ce = (x[KEYS.index('a_1')] * np.cos(x[KEYS.index('tilt_1')]) + q * x[KEYS.index('a_2')] * np.cos(x[KEYS.index('tilt_2')])) / (1 + q)
    rows[-1] = rows[-1] + (ce,)
    print(f'A = {A:+6.1f}: profile ln L {best[0]:.3f} ({best[0] - L_inj:+.3f} vs injection); best posterior sample nearby '
          f'{Lpost[near].max():.3f}; posterior samples within +-2.5: {m.sum()}; chi_eff at max {ce:.3f}; '
          f'{time.time() - t0:.0f} s, {NCALL[0]} calls so far', flush=True)
    hdr = 'A,profile_lnL,minus_injection,posterior_samples_within_2.5,best_posterior_sample_lnL,chirp_mass,mass_ratio,a_1,tilt_1,chi_eff'
    np.savetxt(os.path.join(OUT, 'profile.csv'), np.array(rows), delimiter=',', header=hdr, comments='', fmt='%.5g')
md = ['# Profile likelihood of A, phase23 model, black-shell injection (A = 1), f < 458 Hz', '',
      f'Script gw/profile_A_phase23.py. ln L ratio at the injection (true parameters, A = 1): {L_inj:.3f}. '
      f'Max over the other 14 sampled parameters at fixed A (Nelder-Mead, {NSTART} starts x {MAXEV} calls).', '',
      '| A | profile ln L - injection | posterior samples with abs(A - A_grid) < 2.5 | chi_eff at the maximum | q | a_1 | tilt_1 |',
      '|---|---|---|---|---|---|---|']
for A, Lp, d, n, _, mc, q, a1, t1, ce in rows:
    md.append(f'| {A:+.0f} | {d:+.2f} | {n} | {ce:.3f} | {q:.3f} | {a1:.3f} | {t1:.3f} |')
open(os.path.join(OUT, 'profile.md'), 'w').write('\n'.join(md) + '\n'); print('\n'.join(md))
