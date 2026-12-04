"""Fisher-matrix forecast for the spin-induced quadrupole of a GW241011-like binary, with each detector network's OWN noise
curve (improves on the 1/rho rule of snr_future_detectors.py, which keeps the O4 noise shape).

Fisher matrix: Gamma_ij = sum_d ( d h_d / d theta_i | d h_d / d theta_j ),  (a|b) = 4 Re int a b* / S_d df.
For a loud signal the posterior is approximately Gaussian with covariance Gamma^-1, so sigma(theta_i) = sqrt[(Gamma^-1)_ii].
This includes all correlations (spins, masses, orientation, ...); broad Gaussian priors stand in for the bounded priors
(they change sigma(dkappa) by < 5% here); no non-Gaussian shape.

Source: LVK's maximum-likelihood GW241011 sample (common-deviation run), 231 Mpc, its sky position/orientation; public
IMRPhenomXPHM (PrecVersion 320) with the quadrupole through the TIGER map (gw/tiger_siqm.py: textbook 2PN + 3PN term).
16 parameters: chirp mass, mass ratio, a_1, a_2, tilt_1, tilt_2, phi_12, phi_jl, theta_jn, phase, psi, geocent_time,
ln(distance), ra, dec, and the deviation: either dkappa_s (kappa_1 = kappa_2, LVK's common run) or the black-shell
amplitude A (dkappa_i = A [kappa_BS(a_i) - 1]; A = 0 Kerr, A = 1 shell). Expanded about the Kerr signal (deviation 0).
Waveforms on a logarithmic frequency grid (frequency-sequence interface; integrand smooth), central differences.
Stability checks: step sizes halved, grid doubled. Networks and noise curves as in snr_future_detectors.py.
Run: source ~/.venvs/gw/bin/activate && python gw/fisher_forecast.py   (a few minutes, 1 core)
-> gw/results/fisher_forecast.{txt,csv}
"""
import os, sys, warnings
import numpy as np
warnings.filterwarnings('ignore')
import bilby
bilby.core.utils.logger.setLevel('ERROR')
sys.argv = [sys.argv[0], 'none']
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_gw241011_dks as R
import tiger_siqm as T

ps = R.g['posterior_samples'][()]
i0 = int(np.argmax(ps['log_likelihood']))
base = {k: float(ps[k][i0]) for k in ['chirp_mass', 'mass_ratio', 'a_1', 'a_2', 'tilt_1', 'tilt_2', 'phi_12', 'phi_jl',
                                     'theta_jn', 'phase', 'psi', 'geocent_time', 'luminosity_distance', 'ra', 'dec']}
STEP = dict(chirp_mass=2e-4, mass_ratio=2e-3, a_1=2e-3, a_2=2e-3, tilt_1=2e-3, tilt_2=2e-3, phi_12=2e-3, phi_jl=2e-3,
            theta_jn=2e-3, phase=2e-3, psi=2e-3, geocent_time=2e-5, ra=2e-4, dec=2e-4, dQuadMonS=2e-2, A=0.2)
STEP_SCALE = float(os.environ.get('STEP_SCALE', '1'))  # multiplies every finite-difference step (0.5: converged for ET, 3 Dec)
STEP = {k: v * STEP_SCALE for k, v in STEP.items()}
PV = int(os.environ.get('PHENOMX_PV', '320'))          # IMRPhenomXPHM precession version (223 = MSA, smooth in the spins)
SUF = '' if PV == 320 else f'_pv{PV}'                  # output suffix
NC = os.path.join(HERE, 'noise_curves'); BNC = os.path.join(os.path.dirname(bilby.__file__), 'gw', 'detector', 'noise_curves')


def curve(kind, path):
    return (bilby.gw.detector.PowerSpectralDensity(asd_file=path) if kind == 'asd'
            else bilby.gw.detector.PowerSpectralDensity(psd_file=path))


LVK = {d: (np.array(R.g['psds'][d])[:, 0], np.array(R.g['psds'][d])[:, 1]) for d in ('H1', 'V1')}
AP, ASH, ADV = (curve('asd', os.path.join(BNC, 'Aplus_asd.txt')), curve('asd', os.path.join(NC, 'Asharp_strain.txt')),
                curve('asd', os.path.join(BNC, 'AdV_asd.txt')))
ETD, CE40 = curve('psd', os.path.join(BNC, 'ET_D_psd.txt')), curve('asd', os.path.join(NC, 'cosmic_explorer_40km_strain.txt'))
NETS = [('O4 as observed (H1+V1, LVK PSDs)', [('H1', 'lvk', 20.), ('V1', 'lvk', 20.)]),
        ('A+ (O5): H1, L1 A+; V1 AdV', [('H1', AP, 10.), ('L1', AP, 10.), ('V1', ADV, 10.)]),
        ('A#: H1, L1 A#; V1 AdV', [('H1', ASH, 10.), ('L1', ASH, 10.), ('V1', ADV, 10.)]),
        ('ET (ET-D triangle)', [('ET', ETD, 5.)]),
        ('CE 40 km', [('CE', CE40, 5.)])]


def detectors(spec, nf):
    out = []
    for name, c, fmin in spec:
        ds = list(bilby.gw.detector.get_empty_interferometer('ET')) if name == 'ET' else [bilby.gw.detector.get_empty_interferometer(name)]
        for d in ds:
            f = np.geomspace(fmin, 2048., nf)
            S = np.interp(f, *LVK[name]) if isinstance(c, str) else c.power_spectral_density_interpolated(f)
            out.append((d, f, S))
    return out


def response(dets, p, devkey):
    q = dict(p); q.setdefault('dQuadMonA', 0.0)
    if devkey == 'A':
        conv, src = T.convert_blackshell_tiger, T.tiger_sequence
    else:
        conv, src = T.convert_siqm_tiger, T.tiger_sequence
    pp, _ = conv(q)
    out = []
    for d, f, S in dets:
        pol = src(f, pp['mass_1'], pp['mass_2'], pp['luminosity_distance'], pp['a_1'], pp['tilt_1'], pp['phi_12'],
                  pp['a_2'], pp['tilt_2'], pp['phi_jl'], pp['theta_jn'], pp['phase'], pp['NonGRDChi4'], pp['NonGRDChi6'],
                  frequencies=f, reference_frequency=60.0, waveform_approximant='IMRPhenomXPHM', PhenomXPrecVersion=PV)
        out.append(d.get_detector_response(pol, pp, frequencies=f))
    return out


def inner(a, b, dets):
    return sum(4 * np.trapezoid((x * np.conj(y)).real / S, f) for x, y, (d, f, S) in zip(a, b, dets))


def fisher(spec, devkey, nf=20000, scale=1.0):
    dets = detectors(spec, nf)
    p0 = dict(base); p0[devkey] = 0.0
    h0 = response(dets, p0, devkey)
    names = [k for k in STEP if k in p0] + ['ln_d']
    derivs = []
    for k in names:
        if k == 'ln_d':
            derivs.append([-x for x in h0]); continue
        e = STEP[k] * scale * (p0[k] if k == 'chirp_mass' else 1.0)
        hp = response(dets, dict(p0, **{k: p0[k] + e}), devkey); hm = response(dets, dict(p0, **{k: p0[k] - e}), devkey)
        derivs.append([(a - b) / (2 * e) for a, b in zip(hp, hm)])
    n = len(names); G = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            G[i, j] = G[j, i] = inner(derivs[i], derivs[j], dets)
    # broad Gaussian priors standing in for the bounded priors of the real analysis (uniform spins, isotropic angles)
    pri = dict(a_1=0.99 / 12**0.5, a_2=0.99 / 12**0.5, tilt_1=0.68, tilt_2=0.68, phi_12=1.81, phi_jl=1.81, theta_jn=0.68,
               phase=1.81, psi=0.91, mass_ratio=0.9 / 12**0.5)
    G = G + np.diag([1 / pri[k]**2 if k in pri else 0.0 for k in names])
    C = np.linalg.inv(G)
    rho = np.sqrt(inner(h0, h0, dets))
    return rho, dict(zip(names, np.sqrt(np.diag(C)))), np.linalg.cond(G)


if __name__ == '__main__':
    lines = ['Fisher forecast, GW241011 (LVK maxL, 231 Mpc), XPHM PV' + str(PV) + ' + textbook quadrupole term; expanded about Kerr.',
             'sigma(dk_s): common deviation (kappa_1 = kappa_2); sigma(A): black-shell amplitude (A = 1 shell, A = 0 Kerr),',
             'separation = 1/sigma(A) (shell vs Kerr, includes the secondary\'s own prediction). "1/rho rule" = 0.62 rho/35.8.',
             'stability: same quantities with steps halved (h/2) and the frequency grid doubled (2N).', '',
             f'{"network":36s} {"rho":>6s} {"sig(dk_s)":>9s} {"h/2":>7s} {"2N":>7s} {"sig(A)":>7s} {"sep.":>6s} {"1/rho rule":>10s} {"sig(chi1)":>9s}']
    csv = ['network,rho,sigma_dks,sigma_dks_halfstep,sigma_dks_2N,sigma_A,separation_shell_vs_kerr,separation_1_over_rho_rule,sigma_a1']
    for lab, spec in NETS:
        rho, s, cond = fisher(spec, 'dQuadMonS')
        _, s2, _ = fisher(spec, 'dQuadMonS', scale=0.5)
        _, s3, _ = fisher(spec, 'dQuadMonS', nf=40000)
        _, sA, _ = fisher(spec, 'A')
        rule = 0.62 * rho / 35.8
        lines.append(f'{lab:36s} {rho:6.0f} {s["dQuadMonS"]:9.4f} {s2["dQuadMonS"]:7.4f} {s3["dQuadMonS"]:7.4f} {sA["A"]:7.3f} '
                     f'{1 / sA["A"]:6.1f} {rule:10.1f} {s["a_1"]:9.4f}')
        csv.append(f'"{lab}",{rho:.1f},{s["dQuadMonS"]:.5f},{s2["dQuadMonS"]:.5f},{s3["dQuadMonS"]:.5f},{sA["A"]:.4f},'
                   f'{1 / sA["A"]:.2f},{rule:.2f},{s["a_1"]:.5f}')
        print(lines[-1], flush=True)
    lines += ['', 'LVK measured (O4, their implementation): 90% width of dk_s -> sigma 0.063 (Gaussian equivalent).']
    open(os.path.join(HERE, 'results', f'fisher_forecast{SUF}.txt'), 'w').write('\n'.join(lines) + '\n')
    open(os.path.join(HERE, 'results', f'fisher_forecast{SUF}.csv'), 'w').write('\n'.join(csv) + '\n')
    print('\n'.join(lines[-1:]))
