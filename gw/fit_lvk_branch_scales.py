"""Which combination of the textbook 2PN and 3PN quadrupole terms reproduces LVK's private SIQM branch of IMRPhenomXPHM?

At a stratified set of LVK's GW241011 posterior samples (common run) we recompute the likelihood with public XPHM
(PrecVersion 223) + TIGER shifts  dchi4 = s4 x textbook(2PN),  dchi6 = s6 x textbook(3PN)  on a grid of (s4, s6), and
compare with LVK's stored H1+V1 log-likelihoods. A constant offset is allowed (data conditioning); the figure of merit is
the scatter (std) of ours - LVK over the samples. s4 = s6 = 1 is the textbook term; s4 = s6 = s a pure rescaling of dkappa.
Run: source ~/.venvs/gw/bin/activate && python gw/fit_lvk_branch_scales.py   (8 processes, a few minutes)
-> gw/results/fit_lvk_branch_scales.txt
"""
import sys, os, itertools, warnings
import numpy as np
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
S4 = np.arange(0.0, 4.01, 0.5); S6 = np.arange(-4.0, 10.01, 2.0)
_st = {}


def init():
    sys.argv = ['x', 'none']
    import run_gw241011_dks as R, tiger_siqm as T, bilby.gw.utils as gu, bilby
    bilby.core.utils.logger.setLevel('ERROR')
    _st.update(R=R, T=T, gu=gu, ifos=R.interferometers(), ps=R.g['posterior_samples'][()],
               wg=R.waveform_generator(T.tiger_full, dict(R.OFF, PhenomXPrecVersion=223)))
    _st['wg'].parameter_conversion = lambda p: (p, [])


def work(i):
    R, T, gu, ifos, ps, wg = (_st[k] for k in ('R', 'T', 'gu', 'ifos', 'ps', 'wg'))
    keys = ['chirp_mass', 'mass_ratio', 'a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_12', 'phi_jl', 'theta_jn', 'luminosity_distance',
            'phase', 'ra', 'dec', 'psi', 'geocent_time', 'dQuadMonS'] + [n for n in ps.dtype.names if n.startswith('recalib')]
    q, _ = T.convert_siqm_tiger(dict({k: float(ps[k][i]) for k in keys}, dQuadMonA=0.0))
    d4, d6 = q['NonGRDChi4'], q['NonGRDChi6']; lvk = float(ps['H1_log_likelihood'][i] + ps['V1_log_likelihood'][i]); out = []
    for s4, s6 in itertools.product(S4, S6):
        q['NonGRDChi4'], q['NonGRDChi6'] = s4 * d4, s6 * d6
        pol = wg.frequency_domain_strain(q); t = 0.0
        for ifo in ifos:
            h = ifo.get_detector_response(pol, q); m = ifo.frequency_mask
            dh = gu.noise_weighted_inner_product(ifo.frequency_domain_strain[m], h[m], ifo.power_spectral_density_array[m], 32.)
            t += dh.real - gu.noise_weighted_inner_product(h[m], h[m], ifo.power_spectral_density_array[m], 32.).real / 2
        out.append(t - lvk)
    return i, float(ps['dQuadMonS'][i]), np.array(out).reshape(len(S4), len(S6))


if __name__ == '__main__':
    import multiprocessing as mp, h5py
    sys.argv = ['x', 'none']
    import run_gw241011_dks as R
    dq = R.g['posterior_samples'][()]['dQuadMonS']; rng = np.random.default_rng(5)
    edges = np.quantile(dq, np.linspace(0, 1, 9)); idx = []
    for lo, hi in zip(edges[:-1], edges[1:]):                      # 8 strata in dkappa_s, 6 samples each
        idx += list(rng.choice(np.where((dq >= lo) & (dq <= hi))[0], 6, replace=False))
    with mp.get_context('spawn').Pool(8, initializer=init) as pool:
        res = pool.map(work, [int(i) for i in idx], chunksize=1)
    D = np.array([r[2] for r in res]); d = np.array([r[1] for r in res])
    sd = D.std(axis=0); mu = D.mean(axis=0)
    L = [f'{len(idx)} samples of LVK common run, dkappa_s from {d.min():+.3f} to {d.max():+.3f}; scatter (std) of ours - LVK [mean offset]',
         'rows: s4 (2PN scale), columns: s6 (3PN scale)', '        ' + ''.join(f'{s:>14.1f}' for s in S6)]
    for a, s4 in enumerate(S4):
        L.append(f's4={s4:3.1f}  ' + ''.join(f'{sd[a, b]:7.2f}[{mu[a, b]:+6.1f}]' for b in range(len(S6))))
    a, b = np.unravel_index(np.argmin(sd), sd.shape)
    L += ['', f'best grid point: s4 = {S4[a]:.1f}, s6 = {S6[b]:.1f}: scatter {sd[a, b]:.2f}, offset {mu[a, b]:+.1f}',
          f'textbook (1, 1): scatter {sd[list(S4).index(1.0), list(S6).index(2.0) - 0]:.2f} at s6=2 (grid has no s6=1); '
          f'pure rescaling (2, 2): scatter {sd[list(S4).index(2.0), list(S6).index(2.0)]:.2f}',
          'residual at the best point, by sample (dkappa_s, ours - LVK - offset):',
          '  ' + '  '.join(f'({x:+.3f}, {y - mu[a, b]:+.1f})' for x, y in sorted(zip(d, D[:, a, b])))]
    np.savez(os.path.join(HERE, 'results', 'fit_lvk_branch_scales.npz'), D=D, d=d, S4=S4, S6=S6, idx=np.array(idx))
    open(os.path.join(HERE, 'results', 'fit_lvk_branch_scales.txt'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
