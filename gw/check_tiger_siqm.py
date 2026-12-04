"""Checks of the TIGER route to SIQM in public IMRPhenomXPHM (gw/tiger_siqm.py) before any sampling run.

Reference point: LVK's maximum-likelihood sample of the GW241011 common-deviation (1-parameter) SIQM run; LVK's PSDs.
  A. dchi6 (and dchi4) in XHM higher modes (expect (m/2) c_k at the mode's orbital velocity), and in precessing XPHM:
     each co-precessing mode alone (ModeArray) must change by exactly the aligned-spin PN phase (twisting is unchanged).
  B. Where the deviation stops: XAS response vs the pure PN shape; then the ln L difference between our TIGER waveform and
     a 'branch-like' one whose SIQM phase stops at a cutoff fc (C1-linear continuation above fc), maximised over time and
     phase, ΔlnL = rho^2 (1 - match); compared with ΔlnL(Kerr vs black shell). (2,2) mode, XAS amplitude, H1 PSD, rho = 36.
  C. Fast likelihoods vs exact for XPHM+TIGER (zero-noise injection at the reference point, H1+V1, 32 s, 20-1792 Hz as
     validate_rb.py), at N points near the peak with LVK's dQuadMonS values (+ N/3 with dQuadMonS shifted by -0.3..+0.3):
     relative binning (fails for XPHM), multibanding (MB) with XPHM's internal multibanding on and off; timing per call.
  D. SIQM in the precession equations (not in any XPHM implementation): SpinTaylorT4 orbit evolution with quadparam
     1 vs 1 + dkappa; change of the precession angles alpha, beta of L-hat as functions of f (orbit, 20 Hz to ~MECO).
Run: source ~/.venvs/gw/bin/activate && python gw/check_tiger_siqm.py [A B C D] [N]   -> results/check_tiger_siqm_<X>.txt
"""
import sys, os, time, warnings
import numpy as np, h5py
warnings.filterwarnings('ignore')
import lal, lalsimulation as ls
import bilby
bilby.core.utils.logger.setLevel('ERROR')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tiger_siqm as T

OUTD = os.path.join(T.HERE, 'results')
WHICH = [a for a in sys.argv[1:] if a in 'ABCD'] or list('ABCD')
N = next((int(a) for a in sys.argv[1:] if a.isdigit()), 150)
g = h5py.File(os.path.expanduser('~/gw241011/data/spin_induced_quadrupole/GW241011_1param_posterior_samples.h5'), 'r')[
    '1754033706_siqm_analysis_data0_1412725132-9554443_analysis_H1V1_merge_result']
ps = g['posterior_samples'][()]
keys = ['chirp_mass', 'mass_ratio', 'a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_12', 'phi_jl', 'theta_jn', 'luminosity_distance',
        'phase', 'ra', 'dec', 'psi', 'geocent_time', 'dQuadMonS']
i0 = int(np.argmax(ps['log_likelihood'])); p0 = {k: float(ps[k][i0]) for k in keys}; p0['dQuadMonA'] = 0.0
P0, _ = T.convert_siqm_tiger(dict(p0))
m1d, m2d = P0['mass_1'], P0['mass_2']                      # detector-frame masses
c1z, c2z = P0['a_1'] * np.cos(P0['tilt_1']), P0['a_2'] * np.cos(P0['tilt_2'])
BS = (float(T.DKAPPA_BS(P0['a_1'])), float(T.DKAPPA_BS(P0['a_2'])))
FREF = 60.0
head = (f'reference: LVK maxL sample (common run): m1,m2 (det) = {m1d:.2f}, {m2d:.2f}; a1,a2 = {P0["a_1"]:.3f}, '
        f'{P0["a_2"]:.3f}; tilts = {P0["tilt_1"]:.3f}, {P0["tilt_2"]:.3f}; chi_z = {c1z:.3f}, {c2z:.3f}; '
        f'dQuadMonS = {p0["dQuadMonS"]:.4f}; black shell dkappa_1,2 = {BS[0]:.4f}, {BS[1]:.4f}')


def report(tag, lines):
    open(os.path.join(OUTD, f'check_tiger_siqm_{tag}.txt'), 'w').write('\n'.join([head] + lines) + '\n')
    print('\n'.join([f'--- {tag}'] + lines))


def ldict(kv, mode=None):
    d = lal.CreateDict()
    for k, v in kv.items(): getattr(ls, 'SimInspiralWaveformParamsInsert' + k)(d, v)
    if mode:
        ma = ls.SimInspiralCreateModeArray(); ls.SimInspiralModeArrayActivateMode(ma, *mode)
        ls.SimInspiralWaveformParamsInsertModeArray(d, ma)
    return d


def fd(app, kv, spins, mode=None, df=1 / 64, flo=15.0, fmax=2048, inc=0.9, m=(m1d, m2d)):
    hp, _ = ls.SimInspiralChooseFDWaveform(m[0] * lal.MSUN_SI, m[1] * lal.MSUN_SI, *spins, 400e6 * lal.PC_SI, inc, 0, 0, 0,
                                           0, df, flo, fmax, FREF, ldict(kv, mode), app)
    return hp.data.data


def shape_fit(a, b, f, msk, basis):
    e = np.unwrap(np.angle(b[msk] / a[msk])); ff = f[msk]
    X = np.c_[basis, np.ones_like(ff), ff]; co = np.linalg.lstsq(X, e, rcond=None)[0]
    return -co[0], np.sqrt(np.mean((X @ co - e)**2)), np.ptp(e)


# ---------------------------------------------------------------------------------------------------------------- A
if 'A' in WHICH:
    L = []; Mt = (m1d + m2d) * lal.MTSUN_SI; eta = m1d * m2d / (m1d + m2d)**2
    c = {4: T.c4_ns(eta), 6: float(T.C6_XAS(eta))}
    al = (0, 0, c1z, 0, 0, c2z)
    for k in (4, 6):
        for mode in ((2, 2), (2, 1), (3, 3), (3, 2), (4, 4)):
            a = fd(ls.IMRPhenomXHM, {}, al, mode); b = fd(ls.IMRPhenomXHM, {f'NonGRDChi{k}': 0.01}, al, mode)
            f = np.arange(len(a)) * (1 / 64); mm = mode[1]
            msk = (f > 15 * mm / 2) & (f < 60 * mm / 2) & (np.abs(a) > 0)
            v = (2 * np.pi * Mt * f[msk] / mm)**(1 / 3)
            co, r, _ = shape_fit(a, b, f, msk, v**(k - 5))
            L.append(f'A. XHM {mode} unit dchi{k}: {co / 0.01:10.4f} v^{k-5}; expected (m/2) c{k} = {mm / 2 * c[k]:10.4f}; '
                     f'ratio {co / 0.01 / (mm / 2 * c[k]):.5f}; pure-shape residual {r:.1e} rad')
    # precessing: reference point spins (components at FREF)
    inc, s1x, s1y, s1z, s2x, s2y, s2z = ls.SimInspiralTransformPrecessingNewInitialConditions(
        P0['theta_jn'], P0['phi_jl'], P0['tilt_1'], P0['tilt_2'], P0['phi_12'], P0['a_1'], P0['a_2'],
        m1d * lal.MSUN_SI, m2d * lal.MSUN_SI, FREF, P0['phase'])
    sp = (s1x, s1y, s1z, s2x, s2y, s2z)
    d4, d6 = T.dchi_from_dquadmon(m1d, m2d, c1z, c2z, *BS)
    L.append(f'A. black shell at the reference point: NonGRDChi4 = {d4:.5f}, NonGRDChi6 = {d6:.5f}')
    for mode in ((2, 2), (3, 3), (2, 1)):
        a = fd(ls.IMRPhenomXPHM, {}, sp, mode, inc=inc); b = fd(ls.IMRPhenomXPHM, {'NonGRDChi4': d4, 'NonGRDChi6': d6}, sp, mode, inc=inc)
        aa = fd(ls.IMRPhenomXHM, {}, al, mode, inc=inc); bb = fd(ls.IMRPhenomXHM, {'NonGRDChi4': d4, 'NonGRDChi6': d6}, al, mode, inc=inc)
        f = np.arange(len(a)) / 64; mm = mode[1]
        msk = (f > 15 * mm / 2) & (f < 60 * mm / 2) & (np.abs(a) > 1e-3 * np.abs(a).max()) & (np.abs(aa) > 0)
        e1 = np.unwrap(np.angle(b[msk] / a[msk])); e2 = np.unwrap(np.angle(bb[msk] / aa[msk])); ff = f[msk]
        X = np.c_[np.ones_like(ff), ff]; r = e1 - e2; r -= X @ np.linalg.lstsq(X, r, rcond=None)[0]
        L.append(f'A. XPHM co-precessing mode {mode} (precessing spins): SIQM phase change {np.ptp(e1):.4f} rad; minus the '
                 f'aligned-spin XHM change (same chi_z): rms {np.sqrt(np.mean(r**2)):.1e} rad; '
                 f'|amp ratio - 1| max {np.abs(np.abs(b[msk] / a[msk]) - 1).max():.1e}')
    report('A', L)

# ---------------------------------------------------------------------------------------------------------------- B
if 'B' in WHICH:
    L = []; df = 1 / 32; al = (0, 0, c1z, 0, 0, c2z); Mt = (m1d + m2d) * lal.MTSUN_SI; eta = m1d * m2d / (m1d + m2d)**2
    psd = np.array(g['psds']['H1'])
    for lab, dq in (('black shell', BS), ('dkappa_s = 0.1', (0.1, 0.1)), ('dkappa_s = 1', (1.0, 1.0))):
        d4, d6 = T.dchi_from_dquadmon(m1d, m2d, c1z, c2z, *dq)
        a = fd(ls.IMRPhenomXAS, {}, al, df=df, flo=20); b = fd(ls.IMRPhenomXAS, {'NonGRDChi4': d4, 'NonGRDChi6': d6}, al, df=df, flo=20)
        f = np.arange(len(a)) * df; ok = (f >= 20) & (f <= 1792) & (np.abs(a) > 0)
        f, a, b = f[ok], a[ok], b[ok]
        S = np.interp(f, psd[:, 0], psd[:, 1]); w = np.abs(a)**2 / S; w /= w.sum()
        dT = np.unwrap(np.angle(b / a))
        # exact PN SIQM phase: Delta psi = (Delta v4) v^-1 + (Delta v6) v (TaylorF2 SPA convention, sign as XAS)
        p0_ = ls.SimInspiralTaylorF2AlignedPhasing(m1d, m2d, c1z, c2z, lal.CreateDict())
        dd = lal.CreateDict(); ls.SimInspiralWaveformParamsInsertdQuadMon1(dd, dq[0]); ls.SimInspiralWaveformParamsInsertdQuadMon2(dd, dq[1])
        p1_ = ls.SimInspiralTaylorF2AlignedPhasing(m1d, m2d, c1z, c2z, dd)
        v = (np.pi * Mt * f)**(1 / 3)
        dPN = -((p1_.v[4] - p0_.v[4]) / v + (p1_.v[6] - p0_.v[6]) * v)
        lo = f < 50; X = np.c_[np.ones(lo.sum()), f[lo]]
        off = np.linalg.lstsq(X, dT[lo] - dPN[lo], rcond=None)[0]; dev = dT - dPN - (off[0] + off[1] * f)
        slopeT = np.gradient(dT, f); slopePN = np.gradient(dPN, f)
        f1 = f[np.argmax(np.abs(dev) > 1e-3 * np.ptp(dPN[f < 140]))] if np.any(np.abs(dev) > 1e-3 * np.ptp(dPN[f < 140])) else np.nan
        frz = f[np.argmax((f > 100) & (np.abs(slopeT) < 0.01 * np.abs(slopePN)))]

        def dlnl(dpsi):                        # rho^2 (1 - match), maximised over phase (abs) and time (FFT + refinement)
            n = 2**20; z = np.zeros(n, complex); idx = np.round(f / df).astype(int); z[idx] = w * np.exp(1j * dpsi)
            k = int(np.argmax(np.abs(np.fft.fft(z)))); t0 = -k / (n * df) if k < n // 2 else (n - k) / (n * df)
            ov = lambda t: -np.abs(np.sum(w * np.exp(1j * (dpsi + 2 * np.pi * f * t))))
            from scipy.optimize import minimize_scalar
            r = minimize_scalar(ov, bracket=(t0 - 2 / (n * df), t0, t0 + 2 / (n * df)), tol=1e-12)
            best = min(r.fun, ov(t0), ov(-t0))
            return 36.0**2 * (1 + best)
        L.append(f'B. {lab}: dchi4 = {d4:.4f}, dchi6 = {d6:.4f}; TIGER phase follows the PN shape (to 0.1% of its 20-140 Hz '
                 f'range) up to {f1:.0f} Hz; its slope is frozen (< 1% of PN) from {frz:.0f} Hz. ΔlnL(Kerr vs this) = {dlnl(dT):.3f}')
        for fc in (80, 100, 120, 140, 160, 180, 200):
            i = np.searchsorted(f, fc); dB = dPN.copy(); dB[i:] = dPN[i] + slopePN[i] * (f[i:] - f[i])
            from scipy.optimize import minimize_scalar
            sc = minimize_scalar(lambda x: dlnl(dT - x * dB), bounds=(0.3, 3.0), method='bounded')
            L.append(f'   branch-like cutoff fc = {fc:3d} Hz: ΔlnL(TIGER vs branch-like) = {dlnl(dT - dB):.4f}; best-matching '
                     f'branch-like deviation = {sc.x:.3f} x this one (residual ΔlnL {sc.fun:.4f})')
    L.append(f'   (rho = 36, H1 PSD shape, (2,2) mode only; ISCO-like Mf = 0.018 -> {0.018 / Mt:.0f} Hz)')
    report('B', L)

# ---------------------------------------------------------------------------------------------------------------- C
if 'C' in WHICH:
    L = []; FMAX, FS, DUR = 1792., 4096., 32
    OFF = dict(PhenomXHMThresholdMband=0, PhenomXPHMThresholdMband=0)
    ifos = bilby.gw.detector.InterferometerList([])
    for det in ['H1', 'V1']:
        psd = np.array(g['psds'][det]); ifo = bilby.gw.detector.get_empty_interferometer(det)
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=psd[:, 0], psd_array=psd[:, 1])
        ifo.minimum_frequency = 20; ifo.maximum_frequency = FMAX
        ifo.set_strain_data_from_zero_noise(sampling_frequency=FS, duration=DUR, start_time=p0['geocent_time'] + 2 - DUR)
        ifos.append(ifo)

    def wg(model, extra={}):
        w = dict(waveform_approximant='IMRPhenomXPHM', reference_frequency=FREF, minimum_frequency=20.,
                 maximum_frequency=FMAX, **extra)
        return bilby.gw.WaveformGenerator(duration=DUR, sampling_frequency=FS, frequency_domain_source_model=model,
                                          parameter_conversion=T.convert_siqm_tiger, waveform_arguments=w)
    ifos.inject_signal(waveform_generator=wg(T.tiger_full, OFF), parameters=p0)
    liks = {'exact (internal MB off)': bilby.gw.likelihood.GravitationalWaveTransient(ifos, wg(T.tiger_full, OFF)),
            'exact (XPHM default)': bilby.gw.likelihood.GravitationalWaveTransient(ifos, wg(T.tiger_full)),
            'relative binning': bilby.gw.likelihood.RelativeBinningGravitationalWaveTransient(
                ifos, wg(T.tiger_relative_binning), fiducial_parameters=dict(p0), epsilon=0.025),
            'multibanding (internal MB off)': bilby.gw.likelihood.MBGravitationalWaveTransient(
                ifos, wg(T.tiger_sequence, OFF), reference_chirp_mass=0.95 * p0['chirp_mass'], highest_mode=4)}
    lnl = lambda lik, p: (lik.parameters.update(p), lik.log_likelihood_ratio())[1]
    LF = liks['exact (internal MB off)']; Lmax = lnl(LF, p0)
    L.append(f'C. XPHM+TIGER, 32 s, 20-{FMAX:.0f} Hz: ln L ratio at injection {Lmax:.2f} (optimal SNR {np.sqrt(2 * Lmax):.1f}); '
             + '; '.join(f'{k} {lnl(v, p0):.3f}' for k, v in liks.items() if k != 'exact (internal MB off)'))
    rng = np.random.default_rng(1); mean = {k: float(np.mean(ps[k])) for k in keys}
    pts = []
    for i in rng.choice(len(ps), 6 * N, replace=False):
        if len(pts) >= N + N // 3: break
        shift = rng.uniform(-0.3, 0.3) if len(pts) >= N else 0.0
        for frac in (0.5, 0.3, 0.15):
            p = {k: p0[k] + frac * (float(ps[k][i]) - mean[k]) for k in keys}; p['dQuadMonA'] = 0.0; p['dQuadMonS'] += shift
            p['a_1'], p['a_2'] = np.clip(p['a_1'], 0, 0.99), np.clip(p['a_2'], 0, 0.99); p['mass_ratio'] = min(p['mass_ratio'], 1.)
            for k in ('tilt_1', 'tilt_2', 'theta_jn'): p[k] = float(np.clip(p[k], 0, np.pi))
            a = lnl(LF, p)
            if a > Lmax - 25 or shift: break
        if a > Lmax - 25 or shift: pts.append((p, a))
    ex = np.array([a for _, a in pts]); dq = np.array([p['dQuadMonS'] for p, _ in pts])
    L.append(f'C. {len(pts)} test points: ln L exact {ex.min():.1f} to {ex.max():.1f}, dQuadMonS {dq.min():.3f} to {dq.max():.3f}')
    for k, lik in liks.items():
        t = time.time(); v = np.array([lnl(lik, p) for p, _ in pts]); dt = (time.time() - t) / len(pts)
        dd = v - ex
        L.append(f'   {k:32s}: minus exact: median {np.median(dd):+.4f}, std {np.std(dd):.4f}, |max dev from median| '
                 f'{np.abs(dd - np.median(dd)).max():.4f};  {1e3 * dt:.1f} ms per call')
    report('C', L)

# ---------------------------------------------------------------------------------------------------------------- D
if 'D' in WHICH:
    L = []
    inc, s1x, s1y, s1z, s2x, s2y, s2z = ls.SimInspiralTransformPrecessingNewInitialConditions(
        P0['theta_jn'], P0['phi_jl'], P0['tilt_1'], P0['tilt_2'], P0['phi_12'], P0['a_1'], P0['a_2'],
        m1d * lal.MSUN_SI, m2d * lal.MSUN_SI, 20.0, P0['phase'])
    Mt = (m1d + m2d) * lal.MTSUN_SI

    def orbit(q1, q2):
        r = ls.SimInspiralSpinTaylorPNEvolveOrbit(1 / 8192, m1d * lal.MSUN_SI, m2d * lal.MSUN_SI, 20., 0., s1x, s1y, s1z,
                                                 s2x, s2y, s2z, 0, 0, 1, 1, 0, 0, 0, 0, q1, q2, ls.SIM_INSPIRAL_SPIN_ORDER_ALL,
                                                 ls.SIM_INSPIRAL_TIDAL_ORDER_ALL, 7, 0, ls.SpinTaylorT4)
        V = r[0].data.data; Lx, Ly, Lz = (r[k].data.data for k in (8, 9, 10))
        J = np.array([0.0, 0.0, 0.0])                         # precession angles about the initial J direction
        eta = m1d * m2d / (m1d + m2d)**2; Lmag = eta / V[0]
        J = Lmag * np.array([Lx[0], Ly[0], Lz[0]]) + np.array([s1x * (m1d / (m1d + m2d))**2 + s2x * (m2d / (m1d + m2d))**2,
                                                               s1y * (m1d / (m1d + m2d))**2 + s2y * (m2d / (m1d + m2d))**2,
                                                               s1z * (m1d / (m1d + m2d))**2 + s2z * (m2d / (m1d + m2d))**2])
        z = J / np.linalg.norm(J); x = np.cross([0, 1, 0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
        Lv = np.c_[Lx, Ly, Lz]
        beta = np.arccos(np.clip(Lv @ z, -1, 1)); alpha = np.unwrap(np.arctan2(Lv @ y, Lv @ x))
        f = V**3 / (np.pi * Mt)
        return f, alpha, beta
    f0, a0, b0 = orbit(1.0, 1.0)
    for lab, dq in (('black shell', BS), ('dkappa_s = 0.1', (0.1, 0.1)), ('dkappa_s = 1', (1.0, 1.0))):
        f1, a1, b1 = orbit(1 + dq[0], 1 + dq[1])
        fg = np.linspace(20, min(f0.max(), f1.max(), 140), 400)
        da = np.interp(fg, f1, a1) - np.interp(fg, f0, a0); db = np.interp(fg, f1, b1) - np.interp(fg, f0, b0)
        L.append(f'D. {lab}: up to {fg[-1]:.0f} Hz, |Delta alpha| max {np.abs(da).max():.4f} rad, |Delta beta| max '
                 f'{np.abs(db).max():.5f} rad (alpha advances {np.interp(fg[-1], f0, a0) - a0[0]:.2f} rad, beta = '
                 f'{np.degrees(b0[0]):.1f} deg at 20 Hz)')
    L.append('   orbit-averaged SpinTaylorT4 (QM terms enter both precession and phasing; compared at equal f, so only the '
             'precession-angle change remains). Waveform impact ~ |m| Delta alpha (1 - cos beta) for the (2,m) modes.')
    report('D', L)
