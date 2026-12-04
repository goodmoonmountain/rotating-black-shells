"""Timing test for the injection-recovery forecasts (black-shell amplitude A), BEFORE committing to the full set.

One zero-noise injection of a GW241011-like binary at LVK's maximum-likelihood SIQM sample (network SNR ~36 with LVK's
PSDs), with the black-shell quadrupole switched on (A = 1: dkappa_i = kappa_BS(a_i) - 1). Recovery with A free,
everything else as in the lean setup proposed for the forecasts:
  public IMRPhenomXPHM (PrecVersion 320, LVK's preferred precessing model for GW241011) + TIGER map (gw/tiger_siqm.py),
  multibanding likelihood (XPHM internal multibanding off), H1+V1, 32 s, 20-1792 Hz, distance marginalisation,
  LVK's priors without calibration unknowns, A ~ U(-10, 10); dynesty nlive 500, naccept 60, acceptance-walk, 9 processes.
The test is stopped after MAXSEC seconds (default 1200) by gw/run_injection_timing.sh; the dynesty progress lines in the log
give likelihood calls per iteration and iterations per minute, from which the full-run time is extrapolated
(python3 gw/injection_timing.py report).
Run:  bash gw/run_injection_timing.sh          (starts, stops itself after 20 min, then prints the report)
"""
import sys, os, re, math, warnings
import numpy as np
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('INJ_OUT', os.path.join(HERE, 'runs', 'inj_timing'))   # INJ_OUT: per-job folder on the cluster
NLIVE = 500


def report():
    txt = open(os.path.join(OUT, 'run.log'), errors='ignore').read().replace('\r', '\n')
    pat = re.compile(r'(\d+)it \[(?:(\d+) days?, )?(\d+):(\d\d):(\d\d) .*?ncall:([\d.e+]+) .*?dlogz:([\d.e+]+)>')
    rows = [(int(m[1]), int(m[2] or 0) * 86400 + int(m[3]) * 3600 + int(m[4]) * 60 + int(m[5]), float(m[6]), float(m[7]))
            for m in pat.finditer(txt)]
    if len(rows) < 3:
        print('not enough progress lines yet'); return
    it, el, nc, dl = map(np.array, zip(*rows))
    h = len(rows) // 2                                     # second half: past the cheap start
    cpi = (nc[-1] - nc[h]) / max(it[-1] - it[h], 1); cps = (nc[-1] - nc[h]) / max(el[-1] - el[h], 1)
    # expected total iterations: nlive * (H + ln(10) ...); H ~ 70-90 nats for this event (LVK: maxlogL - lnZ = 77.6)
    lines = [f'timing test: {it[-1]} iterations in {el[-1] / 60:.0f} min; {nc[-1]:.2e} likelihood calls; dlogz {dl[-1]:.0f}',
             f'  second half: {cpi:.0f} calls per iteration, {cps:.0f} calls/s, {60 * cps / cpi:.1f} iterations/min']
    for H in (70, 80, 95):
        tot = NLIVE * (H + 2.3)
        for growth in (1.0, 2.0):                          # calls per iteration usually grow as the live set shrinks
            hrs = (tot - it[-1]) * cpi * growth / cps / 3600 + el[-1] / 3600
            lines.append(f'  if H = {H} nats ({tot:.0f} iterations) and calls/iteration x{growth:.0f} later on: {hrs:.1f} h per run')
    open(os.path.join(OUT, 'timing_report.txt'), 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'report':
    report(); sys.exit()

import h5py, bilby
sys.path.insert(0, HERE)
import tiger_siqm as T
import run_gw241011_dks as R                              # reuses LVK's config, PSDs and priors

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    bilby.core.utils.logger.setLevel('INFO')
    ps = R.g['posterior_samples'][()]
    i0 = int(np.argmax(ps['log_likelihood']))
    keys = ['chirp_mass', 'mass_ratio', 'a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_12', 'phi_jl', 'theta_jn',
            'luminosity_distance', 'phase', 'ra', 'dec', 'psi', 'geocent_time', 'zenith', 'azimuth', 'H1_time']
    inj = {k: float(ps[k][i0]) for k in keys}; inj['A'] = float(os.environ.get('INJ_A', 1.0))   # INJ_A=0: Kerr injection (null test)
    EXTRA = dict(PhenomXHMThresholdMband=0, PhenomXPHMThresholdMband=0, PhenomXPrecVersion=320)

    # INJ_NET: detector network. O4 (default): H1 + V1 with LVK's PSDs for GW241011, 20 Hz, 32 s.
    # Aplus / Asharp: H1, L1 at A+ (LIGO-T1500293) or A# (LIGO-T2300041) + V1 at AdV design, 10 Hz, 128 s (as in
    # snr_future_detectors.py). ET / CE need a sky frame without H1/V1: not implemented yet.
    NET = os.environ.get('INJ_NET', 'O4')
    BNC = os.path.join(os.path.dirname(bilby.__file__), 'gw', 'detector', 'noise_curves')
    asd = lambda path: bilby.gw.detector.PowerSpectralDensity(asd_file=path)
    if NET == 'O4':
        DUR, FMIN = R.DUR, R.FMIN
        curves = {d: bilby.gw.detector.PowerSpectralDensity(frequency_array=np.array(R.g['psds'][d])[:, 0],
                                                            psd_array=np.array(R.g['psds'][d])[:, 1]) for d in ('H1', 'V1')}
    elif NET in ('Aplus', 'Asharp'):
        DUR, FMIN = 128.0, 10.0
        ligo = asd(os.path.join(BNC, 'Aplus_asd.txt')) if NET == 'Aplus' else asd(os.path.join(HERE, 'noise_curves', 'Asharp_strain.txt'))
        curves = {'H1': ligo, 'L1': ligo, 'V1': asd(os.path.join(BNC, 'AdV_asd.txt'))}
    else:
        raise SystemExit(f'INJ_NET={NET} not implemented (O4, Aplus, Asharp)')
    # INJ_LOUD = s (30 Nov 2026): the same source seen by a network s times more sensitive at every frequency (noise PSD
    # divided by s^2), so the SNR is s times larger while the injected parameters, the distance and all priors stay as in
    # the O4 runs. In zero noise this equals moving the source s times closer, apart from the distance prior.
    LOUD = float(os.environ.get('INJ_LOUD', 1.0))
    if LOUD != 1.0:
        curves = {d: bilby.gw.detector.PowerSpectralDensity(frequency_array=c.frequency_array, psd_array=c.psd_array / LOUD**2)
                  for d, c in curves.items()}
    START = R.TRIG + 2.0 - DUR

    # INJ_MODEL: how the shell's moments enter. tiger (default): XPHM's inspiral coefficients (2PN, 3PN), ends at 207 Hz.
    # phase23 / phase235: analytic 2PN+3PN (+3.5PN with the shell's octupole) phase on every harmonic, growing up to
    # INJ_FSTOP (default 458 Hz, the shell's ISCO), gw/shell_phase.py.
    MODEL = os.environ.get('INJ_MODEL', 'tiger')
    if MODEL != 'tiger':
        import shell_phase as SP
        EXTRA.update(shell_pn=MODEL.replace('phase', ''), shell_fstop=float(os.environ.get('INJ_FSTOP', 458.0)))
    SEQ, FULL = (T.tiger_sequence, T.tiger_full) if MODEL == 'tiger' else (SP.shell_sequence, SP.shell_full)

    def wg(model):
        w = dict(waveform_approximant='IMRPhenomXPHM', reference_frequency=R.FREF, **EXTRA)
        if model is not SEQ: w.update(minimum_frequency=FMIN, maximum_frequency=R.FMAX)
        conv = T.convert_blackshell_tiger if MODEL == 'tiger' else bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters
        return bilby.gw.WaveformGenerator(duration=DUR, sampling_frequency=R.FS, start_time=START,
                                          frequency_domain_source_model=model, parameter_conversion=conv, waveform_arguments=w)
    ifos = bilby.gw.detector.InterferometerList([])
    for det, curve in curves.items():
        ifo = bilby.gw.detector.get_empty_interferometer(det); ifo.power_spectral_density = curve
        # INJ_FCUT: likelihood only up to f_cut (inspiral-only, as Krishnendu+ 2025, arXiv:2511.17341: 489 Hz = Kerr ISCO
        # of GW241011's max-likelihood masses and spins); the injected signal itself is still the full waveform
        ifo.minimum_frequency, ifo.maximum_frequency = FMIN, float(os.environ.get('INJ_FCUT', R.FMAX))
        ifo.set_strain_data_from_zero_noise(sampling_frequency=R.FS, duration=DUR, start_time=START)
        ifos.append(ifo)
    ifos.inject_signal(waveform_generator=wg(FULL), parameters=inj)
    pr = R.priors()
    for k in [k for k in pr if k.startswith('recalib_') or k in ('dQuadMonS', 'dQuadMonA')]: pr.pop(k)
    AMAX = float(os.environ.get('INJ_AMAX', 50))            # A ~ U(-AMAX, AMAX); 50 lets dkappa_1 reach ~ +-2 (27 Nov; was 10)
    pr['A'] = bilby.core.prior.Uniform(-AMAX, AMAX, name='A')
    pr_full = pr.copy()                                     # untouched copy for the INJ_DRY comparison likelihood
    like = bilby.gw.likelihood.MBGravitationalWaveTransient(
        ifos, wg(SEQ), reference_chirp_mass=pr['chirp_mass'].minimum, highest_mode=4, priors=pr,
        distance_marginalization=True, reference_frame='H1V1', time_reference='H1',
        distance_marginalization_lookup_table=os.path.join(OUT, 'distance_lookup.npz'))
    if os.environ.get('INJ_DRY') == '1':                    # set-up check: ln L at the injection (zero noise: SNR^2/2) and time per call
        import time
        like.parameters.update({k: v for k, v in inj.items() if k in pr}); like.parameters['luminosity_distance'] = inj['luminosity_distance']
        t0 = time.time(); vals = [like.log_likelihood_ratio() for _ in range(5)]; dt = (time.time() - t0) / 5
        snr2 = sum(ifo.meta_data['optimal_SNR']**2 for ifo in ifos)
        print(f'DRY {MODEL} A={inj["A"]}: ln L ratio at injection {vals[0]:.3f} (distance-marginalised); full-band injected SNR^2/2 = {snr2 / 2:.2f}; {dt * 1e3:.0f} ms per likelihood call')
        for dA in (5.0, 20.0):
            like.parameters['A'] = inj['A'] + dA; print(f'  A + {dA:.0f}: ln L ratio {like.log_likelihood_ratio():.3f}')
        if os.environ.get('INJ_DRYFULL') == '1':            # multibanding against the plain likelihood on the full frequency grid
            full = bilby.gw.likelihood.GravitationalWaveTransient(
                ifos, wg(FULL), priors=pr_full, distance_marginalization=True, reference_frame='H1V1', time_reference='H1',
                distance_marginalization_lookup_table=os.path.join(OUT, 'distance_lookup_full.npz'))
            rng = np.random.default_rng(0); base = {k: v for k, v in inj.items() if k in pr}
            print('  multibanding vs full-grid likelihood (ln L ratio; the difference must stay << 1):')
            for lab, dp in [('injection', {})] + [(f'A {dA:+.2f}', {'A': inj['A'] + dA}) for dA in (0.5 / LOUD, 5.0 / LOUD, 20.0 / LOUD)] + \
                           [(f'chirp_mass {dm:+.1e}', {'chirp_mass': inj['chirp_mass'] + dm}) for dm in (1e-3 / LOUD, 1e-2 / LOUD)] + \
                           [(f'a_1 {da:+.3f}', {'a_1': inj['a_1'] + da}) for da in (0.02 / LOUD, 0.1 / LOUD)]:
                vals = []
                for L in (like, full):
                    L.parameters.update(base); L.parameters['luminosity_distance'] = inj['luminosity_distance']; L.parameters.update(dp)
                    vals.append(L.log_likelihood_ratio())
                print(f'    {lab:24s} MB {vals[0]:14.3f}  full {vals[1]:14.3f}  MB - full {vals[0] - vals[1]:+9.3f}')
        sys.exit()
    # Worker recycling (28 Nov 2026): each XPHM call that fails inside LAL ("could not compute gamma", then the PV223
    # fallback in shell_phase.py) leaks about 1.9 MB that LAL never frees. In one of our cluster runs that reached the 288 GB limit
    # after 165k failures, a worker was killed and the pool hung. bilby builds its pool with multiprocessing.Pool, so
    # handing it maxtasksperchild replaces each worker (forked afresh, initializer rerun) after POOL_MAXTASKS tasks,
    # which returns the leaked memory. Results unchanged; 0 switches it off.
    _mt = int(os.environ.get('POOL_MAXTASKS', 20))
    if _mt > 0:
        import multiprocessing, functools
        multiprocessing.Pool = functools.partial(multiprocessing.Pool, maxtasksperchild=_mt)
    bilby.run_sampler(likelihood=like, priors=pr, sampler='dynesty', nlive=NLIVE, naccept=60, sample='acceptance-walk',
                      npool=int(os.environ.get('NPOOL', 9)), check_point_delta_t=600, print_method='interval-60',
                      outdir=OUT, label='inj_timing', resume=os.environ.get('INJ_RESUME') == '1', check_point_plot=False, injection_parameters=inj)
