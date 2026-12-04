"""Reproduce LVK's GW241011 common-deviation SIQM analysis (dkappa_s, kappa_1 = kappa_2) with PUBLIC LALSuite:
IMRPhenomXPHM + the TIGER map of gw/tiger_siqm.py, bilby multibanding likelihood (exact to 0.003 in ln L, check C).

Everything else copies LVK's run (config stored in their data release, GW241011_1param_posterior_samples.h5):
  H1+V1, 32 s, 4096 Hz, 20-1792 Hz, f_ref 60 Hz, post-trigger 2 s, Tukey roll-off 1 s; LVK's PSDs; their priors
  (incl. dQuadMonS ~ U(-500, 500), H1V1 sky frame, H1 arrival time); spline calibration (10 nodes per detector) with
  LVK's calibration priors; distance marginalisation; dynesty nlive 1000, naccept 60, acceptance-walk.
XPHM precession version 223 as in LVK's branch (its default). Differences: strain from GWOSC (O4b 16 kHz R1 release, resampled to 4096 Hz) rather than LVK's internal frames;
public XPHM + TIGER map instead of the private SIQM branch; multibanding instead of the full-grid likelihood with
XPHM's internal multibanding (which adds ~0.65 rms noise in ln L, check C).

Modes:
  check [N]  : ln L of our likelihood at N of LVK's posterior samples (their calibration parameters), exact vs
               multibanding, compared with LVK's stored log_likelihood (minutes). Writes runs/dks_tiger/check.txt
  run        : the sampling run (npool from NPOOL env, default 9), checkpointed every 30 min, resumable.
Run: source ~/.venvs/gw/bin/activate && python gw/run_gw241011_dks.py check 40
     nohup caffeinate -i python gw/run_gw241011_dks.py run > gw/runs/dks_tiger/run.log 2>&1 &
"""
import sys, os, time, warnings
import numpy as np, h5py
warnings.filterwarnings('ignore')
import bilby
from gwpy.timeseries import TimeSeries
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiger_siqm as T

MODE = sys.argv[1] if len(sys.argv) > 1 else 'check'
OUT = os.path.join(T.HERE, 'runs', 'dks_tiger'); os.makedirs(OUT, exist_ok=True)
bilby.core.utils.logger.setLevel('INFO' if MODE == 'run' else 'ERROR')
LVK = os.path.expanduser('~/gw241011/data/spin_induced_quadrupole/GW241011_1param_posterior_samples.h5')
g = h5py.File(LVK, 'r')['1754033706_siqm_analysis_data0_1412725132-9554443_analysis_H1V1_merge_result']
cfg = lambda k: g['config_file/config'][k][0].decode()
TRIG = float(cfg('trigger-time')); DUR = 32.0; FS = 4096.0; FMIN, FMAX, FREF = 20.0, 1792.0, 60.0
START = TRIG + 2.0 - DUR
STRAIN = {'H1': '~/gw241011/strain/H-H1_GWOSC_O4b_16KHZ_R1-1412722688-4096.hdf5',
          'V1': '~/gw241011/strain/V-V1_GWOSC_O4b_16KHZ_R1-1412722688-4096.hdf5'}
# PhenomXPrecVersion 223 (MSA angles): the default of LVK's lalsimulation 6.0.0.1 branch. Public LALSuite 8 defaults to
# 320 (SpinTaylor), which misses LVK's stored likelihoods by ~100 even at near-Kerr samples (compare_lvk_branch.py).
OFF = dict(PhenomXHMThresholdMband=0, PhenomXPHMThresholdMband=0, PhenomXPrecVersion=223)


def interferometers():
    ifos = bilby.gw.detector.InterferometerList([])
    for det in ('H1', 'V1'):
        ts = TimeSeries.read(os.path.expanduser(STRAIN[det]), format='hdf5.gwosc')
        ts = ts.crop(START - 4, START + DUR + 4).resample(FS).crop(START, START + DUR)
        ifo = bilby.gw.detector.get_empty_interferometer(det)
        ifo.strain_data.roll_off = 1.0
        ifo.set_strain_data_from_gwpy_timeseries(ts)
        psd = np.array(g['psds'][det])
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=psd[:, 0], psd_array=psd[:, 1])
        ifo.minimum_frequency, ifo.maximum_frequency = FMIN, FMAX
        ifo.calibration_model = bilby.gw.calibration.CubicSpline(prefix=f'recalib_{det}_', minimum_frequency=FMIN,
                                                                 maximum_frequency=FMAX, n_points=10)
        ifos.append(ifo)
    return ifos


def priors():
    """LVK's priors exactly as stored in their result (H1_time, zenith/azimuth in the H1V1 frame, calibration, ...)."""
    pr = bilby.gw.prior.BBHPriorDict(dictionary={k: eval_prior(g['priors/analytic'][k][0].decode(), k)
                                                 for k in g['priors/analytic']})
    return pr


def eval_prior(s, name):
    ns = dict(bilby.core.prior.__dict__); ns.update(bilby.gw.prior.__dict__); ns['np'] = np; ns['bilby'] = bilby
    p = eval(s, ns); p.name = name
    return p


def waveform_generator(model, extra):
    w = dict(waveform_approximant='IMRPhenomXPHM', reference_frequency=FREF, **extra)
    if model is not T.tiger_sequence:          # the frequency-sequence model takes its frequencies from the likelihood
        w.update(minimum_frequency=FMIN, maximum_frequency=FMAX)
    return bilby.gw.WaveformGenerator(duration=DUR, sampling_frequency=FS, start_time=START,
                                      frequency_domain_source_model=model, parameter_conversion=T.convert_siqm_tiger,
                                      waveform_arguments=w)


def likelihood(ifos, pr, kind='mb'):
    common = dict(priors=pr, distance_marginalization=True, reference_frame='H1V1', time_reference='H1',
                  distance_marginalization_lookup_table=os.path.join(OUT, 'distance_lookup.npz'))
    if kind == 'mb':
        return bilby.gw.likelihood.MBGravitationalWaveTransient(
            ifos, waveform_generator(T.tiger_sequence, OFF), reference_chirp_mass=pr['chirp_mass'].minimum,
            highest_mode=4, **common)
    return bilby.gw.likelihood.GravitationalWaveTransient(ifos, waveform_generator(T.tiger_full, OFF), **common)


if __name__ == '__main__':
    ifos = interferometers(); pr = priors()
    if MODE == 'check':
        N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
        ps = g['posterior_samples'][()]
        cols = [k for k in pr.keys() if k in ps.dtype.names]
        Lmb = likelihood(ifos, pr.copy(), 'mb'); Lex = likelihood(ifos, pr.copy(), 'exact')
        rng = np.random.default_rng(2); idx = rng.choice(len(ps), N, replace=False)
        rows = []; tm = te = 0.0
        for i in idx:
            p = {k: float(ps[k][i]) for k in cols}
            t = time.time(); Lmb.parameters.update(p); a = Lmb.log_likelihood_ratio(); tm += time.time() - t
            t = time.time(); Lex.parameters.update(p); b = Lex.log_likelihood_ratio(); te += time.time() - t
            rows.append((ps['log_likelihood'][i], b, a, ps['dQuadMonS'][i]))
        r = np.array(rows); d = r[:, 1] - r[:, 0]
        cc = np.corrcoef(r[:, 0], r[:, 1])[0, 1]
        sl = np.polyfit(r[:, 3], d, 1)[0]
        lines = [f'{N} LVK posterior samples (their parameters incl. calibration), distance-marginalised ln L ratio:',
                 f'  LVK stored ln L: {r[:, 0].min():.2f} .. {r[:, 0].max():.2f}',
                 f'  ours (exact, public XPHM + TIGER map, GWOSC strain) minus LVK: median {np.median(d):+.3f}, std {np.std(d):.3f}, '
                 f'max |dev from median| {np.abs(d - np.median(d)).max():.3f}; correlation {cc:.4f}; '
                 f'slope of the difference against dQuadMonS {sl:+.2f} per unit',
                 f'  multibanding minus exact: median {np.median(r[:, 2] - r[:, 1]):+.4f}, std {np.std(r[:, 2] - r[:, 1]):.4f}',
                 f'  time per call: exact {1e3 * te / N:.0f} ms, multibanding {1e3 * tm / N:.0f} ms']
        open(os.path.join(OUT, 'check.txt'), 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
        np.savetxt(os.path.join(OUT, 'check_rows.txt'), r, header='lnL_LVK lnL_ours_exact lnL_ours_mb dQuadMonS')
    elif MODE == 'run':
        npool = int(os.environ.get('NPOOL', 9))
        like = likelihood(ifos, pr, 'mb')
        res = bilby.run_sampler(likelihood=like, priors=pr, sampler='dynesty', nlive=1000, naccept=60,
                                sample='acceptance-walk', npool=npool, check_point_delta_t=1800, print_method='interval-60',
                                outdir=OUT, label='dks_tiger', resume=True, check_point_plot=False,
                                conversion_function=bilby.gw.conversion.generate_all_bbh_parameters,
                                result_class=bilby.gw.result.CBCResult)
        q = np.percentile(res.posterior['dQuadMonS'], [5, 50, 95])
        msg = (f'DONE dkappa_s = {q[1]:.3f} (+{q[2] - q[1]:.3f} / -{q[1] - q[0]:.3f}, 90%); LVK 0.10 +0.09/-0.11; '
               f'ln BF = {res.log_bayes_factor:.2f} (LVK 601.23)')
        open(os.path.join(OUT, 'summary.txt'), 'w').write(msg + '\n'); print(msg)
