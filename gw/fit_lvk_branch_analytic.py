"""Does the quadrupole phase of the PUBLIC PhenomX tidal models, added to IMRPhenomXPHM at all frequencies, reproduce LVK's
private SIQM branch (PhenomXSIQMFlag)?

Public IMRPhenomX*_NRTidalv2 adds an analytic phase to the finished waveform, h -> h exp(-i phi_Q), at every frequency:
  phi_Q(f) = 3/(128 X_A X_B) [ c2 v^-1 + c3 v + c3.5 v^2 ],  v = (pi M f)^(1/3),
  c2 = -50 sum_i dk_i X_i^2 chi_iL^2 (2PN),  c3 = sum_i (4703.5/8.4 + 2935/6 X_i - 120 X_i^2) dk_i X_i^2 chi_iL^2 (3PN),
  c3.5 = spin-spin tail + spin-cubed terms (XLALSimInspiralGetHOSpinTerms).
Here: public XPHM (PrecVersion 223, Kerr) is generated one co-precessing harmonic at a time (mode_array), each harmonic
gets exp(-i s (m/2) phi_Q(2f/m)), and the likelihood is compared with LVK's stored H1+V1 log-likelihoods at 48 posterior
samples of the common run. Because the time/phase convention of the private branch is unknown, each model's likelihood is
maximised over a common time shift and an orbital-phase shift per sample (the same for every model, also for the controls).
Models: analytic 2PN+3PN, +3.5PN tail, +3.5PN tail and cubic, each for s = 0 ... 3 (s = 1: as written; s = 0: Kerr);
controls: our TIGER map (inspiral coefficients only, ends at 207 Hz in the 22 mode) at 1x and 2.2x.
A correct model gives a small scatter of (ours - LVK) over the samples, independent of dkappa.
Run: source ~/.venvs/gw/bin/activate && python gw/fit_lvk_branch_analytic.py   (8 processes, minutes)
     python gw/fit_lvk_branch_analytic.py check    (mode-sum and sign checks)
-> gw/results/fit_lvk_branch_analytic.txt
"""
import sys, os, warnings
import numpy as np
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
MODES = {2.0: [[2, 2], [2, -2]], 1.0: [[2, 1], [2, -1]], 3.0: [[3, 3], [3, -3]], 2.0001: [[3, 2], [3, -2]], 4.0: [[4, 4], [4, -4]]}
SGRID = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
DT = np.arange(-6e-3, 6e-3 + 1e-9, 2.5e-5); DEL = np.linspace(0, 2 * np.pi, 48, endpoint=False)
_st = {}


def coeffs(m1, m2, c1, c2, dk1, dk2):
    import lalsimulation as ls
    M = m1 + m2; XA, XB = m1 / M, m2 / M
    c2pn = -50.0 * (dk1 * XA**2 * c1**2 + dk2 * XB**2 * c2**2)
    g = lambda X: (4703.5 / 8.4 + 2935.0 / 6.0 * X - 120.0 * X * X) * X * X
    c3pn = g(XA) * dk1 * c1**2 + g(XB) * dk2 * c2**2
    ss, sss = ls.SimInspiralGetHOSpinTerms(XA, XB, c1, c2, 1.0 + dk1, 1.0 + dk2)
    return 3.0 / (128.0 * XA * XB), c2pn, c3pn, ss, sss


def phiQ(f, Mtot_sun, pfaN, c2pn, c3pn, c35):
    import lal
    v = (np.pi * Mtot_sun * lal.MTSUN_SI * f) ** (1.0 / 3.0)
    return pfaN * (c2pn / v + c3pn * v + c35 * v * v)


def init():
    sys.argv = ['x', 'none']
    import run_gw241011_dks as R, tiger_siqm as T, bilby.gw.utils as gu, bilby
    bilby.core.utils.logger.setLevel('ERROR')
    wgs = {}
    for m, arr in MODES.items():
        wgs[m] = R.waveform_generator(T.tiger_full, dict(R.OFF, PhenomXPrecVersion=223, mode_array=arr))
        wgs[m].parameter_conversion = lambda p: (p, [])
    _st.update(R=R, T=T, gu=gu, ifos=R.interferometers(), ps=R.g['posterior_samples'][()], wgs=wgs)


def pieces(q):
    """per detector: data, psd, frequencies and the detector response of each co-precessing harmonic"""
    out = []
    pols = {m: wg.frequency_domain_strain(q) for m, wg in _st['wgs'].items()}
    for ifo in _st['ifos']:
        msk = ifo.frequency_mask
        out.append((ifo.frequency_domain_strain[msk], ifo.power_spectral_density_array[msk], ifo.frequency_array[msk],
                    {m: ifo.get_detector_response(pols[m], q)[msk] for m in pols}))
    return out


def maxlnl(pc, corr=None):
    """max over time shift and orbital-phase shift of ln L, for harmonics h_m exp(-i corr_m(f))"""
    ms = list(MODES); nm = len(ms); Z = np.zeros((nm, len(DT)), complex); G = np.zeros((nm, nm), complex)
    for d, S, f, r in pc:
        h = [r[m] * (np.exp(-1j * corr(m, f)) if corr else 1.0) for m in ms]
        E = np.exp(-2j * np.pi * np.outer(DT, f))
        for a in range(nm):
            Z[a] += (4 / 32.) * (E * (np.conj(d) * h[a] / S)).sum(axis=1)
            for b in range(nm):
                G[a, b] += (4 / 32.) * np.sum(np.conj(h[a]) * h[b] / S)
    mm = np.round(np.array(ms))
    ph = np.exp(1j * np.outer(DEL, mm))                                   # (ndelta, nm)
    dh = (ph[:, :, None] * Z[None, :, :]).sum(axis=1).real                # (ndelta, ndt)
    hh = np.einsum('da,ab,db->d', np.conj(ph), G, ph).real
    L = dh - 0.5 * hh[:, None]
    i, j = np.unravel_index(np.argmax(L), L.shape)
    # refine: parabola in each direction
    def par(y0, y1, y2): return y1 + 0.125 * (y2 - y0) ** 2 / max(2 * y1 - y0 - y2, 1e-12)
    best = L[i, j]
    if 0 < j < L.shape[1] - 1: best = max(best, par(L[i, j - 1], L[i, j], L[i, j + 1]))
    return best + max(0.0, par(L[i - 1, j], L[i, j], L[(i + 1) % len(DEL), j]) - L[i, j]), DT[j]


def work(i):
    R, T, ps = _st['R'], _st['T'], _st['ps']
    keys = ['chirp_mass', 'mass_ratio', 'a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_12', 'phi_jl', 'theta_jn', 'luminosity_distance',
            'phase', 'ra', 'dec', 'psi', 'geocent_time', 'dQuadMonS'] + [n for n in ps.dtype.names if n.startswith('recalib')]
    q, _ = T.convert_siqm_tiger(dict({k: float(ps[k][i]) for k in keys}, dQuadMonA=0.0))
    d4, d6, dk = q['NonGRDChi4'], q['NonGRDChi6'], float(ps['dQuadMonS'][i])
    lvk = float(ps['H1_log_likelihood'][i] + ps['V1_log_likelihood'][i]); res = {}
    c1, c2 = q['a_1'] * np.cos(q['tilt_1']), q['a_2'] * np.cos(q['tilt_2']); Mt = q['mass_1'] + q['mass_2']
    pfaN, c2pn, c3pn, ss, sss = coeffs(q['mass_1'], q['mass_2'], c1, c2, dk, dk)
    q['NonGRDChi4'] = q['NonGRDChi6'] = 0.0; pc = pieces(q)
    if os.environ.get('ROUND') == '2':
        # second round: finer s; correction on the 22 harmonic only; correction frozen (continued linearly) above f_c (22 mode)
        def cut(m, f, s, c35, fc):
            x = 2.0 * f / round(m); xc = np.minimum(x, fc); import lal
            v = (np.pi * Mt * lal.MTSUN_SI * fc) ** (1.0 / 3.0); dphi = pfaN * (-c2pn / v + c3pn * v + 2 * c35 * v * v) / (3.0 * fc)
            return s * (round(m) / 2.0) * (phiQ(xc, Mt, pfaN, c2pn, c3pn, c35) + dphi * (x - xc))
        for s in (0.75, 1.0, 1.25, 1.5, 1.75):
            res[('2PN+3PN all f', s)] = maxlnl(pc, lambda m, f, s=s: s * (round(m) / 2.0) * phiQ(2.0 * f / round(m), Mt, pfaN, c2pn, c3pn, 0.0))[0] - lvk
            res[('2PN+3PN all f, 22 only', s)] = maxlnl(pc, lambda m, f, s=s: (s * phiQ(f, Mt, pfaN, c2pn, c3pn, 0.0) if m == 2.0 else 0.0 * f))[0] - lvk
        for fc in (300.0, 458.0, 700.0):
            for s in (1.0, 1.25, 1.5, 2.0):
                res[(f'2PN+3PN to {fc:.0f} Hz', s)] = maxlnl(pc, lambda m, f, s=s, fc=fc: cut(m, f, s, 0.0, fc))[0] - lvk
            for s in (1.0, 1.5, 2.0):
                res[(f'+3.5PN all to {fc:.0f} Hz', s)] = maxlnl(pc, lambda m, f, s=s, fc=fc: cut(m, f, s, ss + sss, fc))[0] - lvk
        return i, dk, res
    for name, c35 in (('analytic 2PN+3PN', 0.0), ('analytic +3.5PN tail', ss), ('analytic +3.5PN tail+cubic', ss + sss)):
        for s in SGRID:
            if s == 0 and name != 'analytic 2PN+3PN': continue
            res[(name, s)] = maxlnl(pc, lambda m, f, s=s, c35=c35: s * (round(m) / 2.0) * phiQ(2.0 * f / round(m), Mt, pfaN, c2pn, c3pn, c35))[0] - lvk
    for s in (1.0, 2.2):
        q['NonGRDChi4'], q['NonGRDChi6'] = s * d4, s * d6
        res[('TIGER inspiral-only', s)] = maxlnl(pieces(q))[0] - lvk
    return i, dk, res


def check():
    import lal, lalsimulation as ls
    init(); R, T, ps = _st['R'], _st['T'], _st['ps']
    i = int(np.argmax(ps['log_likelihood']))
    keys = ['chirp_mass', 'mass_ratio', 'a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_12', 'phi_jl', 'theta_jn', 'luminosity_distance',
            'phase', 'ra', 'dec', 'psi', 'geocent_time', 'dQuadMonS'] + [n for n in ps.dtype.names if n.startswith('recalib')]
    q, _ = T.convert_siqm_tiger(dict({k: float(ps[k][i]) for k in keys}, dQuadMonA=0.0)); q['NonGRDChi4'] = q['NonGRDChi6'] = 0.0
    full = R.waveform_generator(T.tiger_full, dict(R.OFF, PhenomXPrecVersion=223)); full.parameter_conversion = lambda p: (p, [])
    pf = full.frequency_domain_strain(q); tot = sum(wg.frequency_domain_strain(q)['plus'] for wg in _st['wgs'].values())
    print('mode sum vs full XPHM, max |diff| / max |h+|:', np.max(abs(tot - pf['plus'])) / np.max(abs(pf['plus'])))
    # sign and normalisation of phi_Q against public IMRPhenomXAS_NRTidalv2 (zero tidal deformability), 25-150 Hz
    m1, m2, c1, c2, dk, df = 22.7124, 5.7581, 0.689, 0.010, 0.1, 1 / 32.
    def ph(dq):
        d = lal.CreateDict(); ls.SimInspiralWaveformParamsInsertTidalLambda1(d, 0.0); ls.SimInspiralWaveformParamsInsertTidalLambda2(d, 0.0)
        ls.SimInspiralWaveformParamsInsertdQuadMon1(d, dq); ls.SimInspiralWaveformParamsInsertdQuadMon2(d, dq)
        hp, _ = ls.SimInspiralChooseFDWaveform(m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0, 0, c1, 0, 0, c2, 1e8 * lal.PC_SI, 0, 0, 0, 0, 0, df, 20., 512.,
                                               60., d, ls.GetApproximantFromString('IMRPhenomXAS_NRTidalv2'))
        return np.unwrap(np.angle(hp.data.data))
    F = np.arange(int(512 / df) + 1) * df; sel = (F > 25) & (F < 150); dphi = (ph(dk) - ph(0.0))[sel]
    pfaN, c2pn, c3pn, ss, sss = coeffs(m1, m2, c1, c2, dk, dk)
    for name, c35 in (('2PN+3PN', 0.0), ('+3.5PN tail', ss), ('+3.5PN tail+cubic', ss + sss)):
        y = -phiQ(F[sel], m1 + m2, pfaN, c2pn, c3pn, c35); A = np.vstack([np.ones(sel.sum()), F[sel]]).T
        r = (dphi - y) - A @ np.linalg.lstsq(A, dphi - y, rcond=None)[0]
        print(f'XAS_NRTidalv2 phase change minus (-phi_Q {name}), up to a constant and a time shift: max {np.max(abs(r)):.2e} rad '
              f'(phi_Q itself spans {np.ptp(y):.2f} rad)')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'check':
        check(); sys.exit()
    import multiprocessing as mp
    idx = np.load(os.path.join(HERE, 'results', 'fit_lvk_branch_scales.npz'))['idx']
    with mp.get_context('spawn').Pool(8, initializer=init) as pool:
        out = pool.map(work, [int(i) for i in idx], chunksize=1)
    d = np.array([o[1] for o in out]); keys = list(out[0][2])
    L = [f'{len(idx)} samples of LVK common run (same as fit_lvk_branch_scales), dkappa_s {d.min():+.3f} to {d.max():+.3f}.',
         'ours - LVK, each maximised over a time shift and an orbital-phase shift; std = scatter over samples;',
         'slope = linear trend of (ours - LVK) with dkappa_s^2 (0 for a correct model).', '',
         f'{"model":30s} {"s":>4s} {"mean":>8s} {"std":>7s} {"min":>8s} {"max":>7s} {"slope/dk^2":>11s}']
    for k in keys:
        y = np.array([o[2][k] for o in out]); sl = np.polyfit(d**2, y, 1)[0]
        L.append(f'{k[0]:30s} {k[1]:4.1f} {y.mean():8.2f} {y.std():7.2f} {y.min():8.1f} {y.max():7.1f} {sl:11.0f}')
    np.savez(os.path.join(HERE, 'results', 'fit_lvk_branch_analytic%s.npz' % os.environ.get('ROUND', '')), d=d, idx=idx, keys=np.array([f'{a}|{b}' for a, b in keys]),
             Y=np.array([[o[2][k] for k in keys] for o in out]))
    open(os.path.join(HERE, 'results', 'fit_lvk_branch_analytic%s.txt' % os.environ.get('ROUND', '')), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
