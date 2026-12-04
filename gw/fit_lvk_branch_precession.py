"""Does adding the spin-induced quadrupole to the spin-PRECESSION equations make our waveform reproduce LVK's stored likelihoods
(private branch siqm_xp_review, PhenomXSIQMFlag)? Same test as gw/fit_lvk_branch_analytic.py (48 samples of LVK's common run,
ln L maximised over a common time shift and an orbital-phase shift per sample, ours - LVK), now with XPHM PrecVersion 320 and
the patched LALSimulation (gw/lalsiqm/: quadparam_i = 1 + dkappa_i in the SpinTaylor precession equations, LALSIM_SIQM_PREC=1).
Models (all PV320, harmonic by harmonic):
  Kerr; precession only; TIGER (2PN+3PN inspiral coefficients) without / with precession;
  analytic 2PN+3PN phase at all frequencies (x1, x1.25: the closest stand-ins of 28 Nov) without / with precession.
A correct model gives a small scatter over the samples and no trend with dkappa_s^2.
Run (patched env, 8 processes, minutes):
  source ~/miniforge3/etc/profile.d/conda.sh; conda activate lalsiqm; source gw/lalsiqm/env.sh
  LALSIM_SIQM_PREC=1 python gw/fit_lvk_branch_precession.py   -> gw/results/fit_lvk_branch_precession.{txt,npz}
"""
import sys, os, warnings
import numpy as np
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fit_lvk_branch_analytic as B
_st = B._st


def init():
    assert os.environ.get('LALSIM_SIQM_PREC') == '1'
    sys.argv = ['x', 'none']
    import run_gw241011_dks as R, tiger_siqm as T, bilby, lalsimulation as ls
    assert 'lalsiqm' in ls.__file__, ls.__file__
    bilby.core.utils.logger.setLevel('ERROR')
    wgs = {}
    for m, arr in B.MODES.items():
        wgs[m] = R.waveform_generator(T.tiger_full, dict(R.OFF, PhenomXPrecVersion=320, mode_array=arr))
        wgs[m].parameter_conversion = lambda p: (p, [])
    _st.update(R=R, T=T, ifos=R.interferometers(), ps=R.g['posterior_samples'][()], wgs=wgs)


def pieces(q, dk_prec):
    for wg in _st['wgs'].values():
        wg.waveform_arguments.update(dQuadMon1=dk_prec, dQuadMon2=dk_prec); wg._cache['parameters'] = None
    return B.pieces(q)


def work(i):
    T, ps = _st['T'], _st['ps']
    keys = ['chirp_mass', 'mass_ratio', 'a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_12', 'phi_jl', 'theta_jn', 'luminosity_distance',
            'phase', 'ra', 'dec', 'psi', 'geocent_time', 'dQuadMonS'] + [n for n in ps.dtype.names if n.startswith('recalib')]
    q, _ = T.convert_siqm_tiger(dict({k: float(ps[k][i]) for k in keys}, dQuadMonA=0.0))
    d4, d6, dk = q['NonGRDChi4'], q['NonGRDChi6'], float(ps['dQuadMonS'][i])
    lvk = float(ps['H1_log_likelihood'][i] + ps['V1_log_likelihood'][i]); res = {}
    c1, c2 = q['a_1'] * np.cos(q['tilt_1']), q['a_2'] * np.cos(q['tilt_2']); Mt = q['mass_1'] + q['mass_2']
    pfaN, c2pn, c3pn, ss, sss = B.coeffs(q['mass_1'], q['mass_2'], c1, c2, dk, dk)
    an = lambda s: (lambda m, f: s * (round(m) / 2.0) * B.phiQ(2.0 * f / round(m), Mt, pfaN, c2pn, c3pn, 0.0))
    for prec in (False, True):
        tag = ' + precession' if prec else ''
        q['NonGRDChi4'] = q['NonGRDChi6'] = 0.0; pc = pieces(q, dk if prec else 0.0)
        res[('Kerr' if not prec else 'precession only', 1.0)] = B.maxlnl(pc)[0] - lvk
        for s in (1.0, 1.25):
            res[('analytic 2PN+3PN all f' + tag, s)] = B.maxlnl(pc, an(s))[0] - lvk
        q['NonGRDChi4'], q['NonGRDChi6'] = d4, d6
        res[('TIGER inspiral-only' + tag, 1.0)] = B.maxlnl(pieces(q, dk if prec else 0.0))[0] - lvk
    return i, dk, res


if __name__ == '__main__':
    import multiprocessing as mp
    idx = np.load(os.path.join(HERE, 'results', 'fit_lvk_branch_scales.npz'))['idx']
    with mp.get_context('spawn').Pool(8, initializer=init) as pool:
        out = pool.map(work, [int(i) for i in idx], chunksize=1)
    d = np.array([o[1] for o in out]); keys = list(out[0][2]); small = np.abs(d) < 0.03
    L = [f'{len(idx)} samples of LVK common run (as fit_lvk_branch_analytic), dkappa_s {d.min():+.3f} to {d.max():+.3f}; '
         f'{small.sum()} with |dkappa_s| < 0.03. XPHM PV320, patched LALSimulation (gw/lalsiqm).',
         'ours - LVK, maximised over a time shift and an orbital-phase shift; std = scatter over samples (all / |dk|<0.03);',
         'slope = linear trend of (ours - LVK) with dkappa_s^2 (0 for a correct model).', '',
         f'{"model":42s} {"s":>5s} {"mean":>8s} {"std":>7s} {"std small":>9s} {"min":>8s} {"max":>7s} {"slope/dk^2":>11s}']
    for k in keys:
        y = np.array([o[2][k] for o in out]); sl = np.polyfit(d**2, y, 1)[0]
        L.append(f'{k[0]:42s} {k[1]:5.2f} {y.mean():8.2f} {y.std():7.2f} {y[small].std():9.2f} {y.min():8.1f} {y.max():7.1f} {sl:11.0f}')
    np.savez(os.path.join(HERE, 'results', 'fit_lvk_branch_precession.npz'), d=d, idx=idx,
             keys=np.array([f'{a}|{b}' for a, b in keys]), Y=np.array([[o[2][k] for k in keys] for o in out]))
    open(os.path.join(HERE, 'results', 'fit_lvk_branch_precession.txt'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
