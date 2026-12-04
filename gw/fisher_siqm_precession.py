"""Does the spin-induced quadrupole in the spin-PRECESSION equations explain why LVK's dkappa_s is ~5x tighter than ours?
Fisher sigma for GW241011 (O4, H1+V1, LVK PSDs, LVK's max-L sample), same set-up as gw/fisher_forecast.py, with the quadrupole
entering
  phase      : 2PN + 3PN phase through the TIGER map (gw/tiger_siqm.py), as in all our runs so far
  phase+prec : the same plus the SpinTaylor precession equations of XPHM PrecVersion 320 (patched LALSimulation,
               gw/lalsiqm/: quadparam_i = 1 + dkappa_i without tides when LALSIM_SIQM_PREC=1)
  prec       : precession equations only (no TIGER phase term)
for the common deviation dkappa_s (LVK's 1param run) and the black-shell amplitude A (dkappa_i = A f(chi_i)).
Full band (20-1792 Hz) and inspiral only (f < 458 Hz). Also the correlation of the quadrupole parameter with chi_1 and chirp mass.
Run (patched env):  source ~/miniforge3/etc/profile.d/conda.sh; conda activate lalsiqm; source gw/lalsiqm/env.sh;
                    LALSIM_SIQM_PREC=1 python gw/fisher_siqm_precession.py   -> gw/results/fisher_siqm_precession.{txt,md}
"""
import os, sys
import numpy as np
assert os.environ.get('LALSIM_SIQM_PREC') == '1', 'run with LALSIM_SIQM_PREC=1 in the patched env (see docstring)'
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fisher_forecast as F
T = F.T
import lalsimulation as ls
assert 'lalsiqm' in ls.__file__, f'patched lalsimulation not loaded: {ls.__file__}'

MODE = {'v': 'phase'}


def response(dets, p, devkey):
    q = dict(p); q.setdefault('dQuadMonA', 0.0)
    conv = T.convert_blackshell_tiger if devkey == 'A' else T.convert_siqm_tiger
    pp, _ = conv(q)
    c4, c6 = (pp['NonGRDChi4'], pp['NonGRDChi6']) if MODE['v'] in ('phase', 'phase+prec') else (0.0, 0.0)
    extra = dict(dQuadMon1=pp['dQuadMon1'], dQuadMon2=pp['dQuadMon2']) if MODE['v'] in ('phase+prec', 'prec') else {}
    out = []
    for d, f, S in dets:
        pol = T.tiger_sequence(f, pp['mass_1'], pp['mass_2'], pp['luminosity_distance'], pp['a_1'], pp['tilt_1'], pp['phi_12'],
                               pp['a_2'], pp['tilt_2'], pp['phi_jl'], pp['theta_jn'], pp['phase'], c4, c6, frequencies=f,
                               reference_frequency=60.0, waveform_approximant='IMRPhenomXPHM', PhenomXPrecVersion=320, **extra)
        out.append(d.get_detector_response(pol, pp, frequencies=f))
    return out


F.response = response
PRI = dict(a_1=0.99 / 12**0.5, a_2=0.99 / 12**0.5, tilt_1=0.68, tilt_2=0.68, phi_12=1.81, phi_jl=1.81, theta_jn=0.68,
           phase=1.81, psi=0.91, mass_ratio=0.9 / 12**0.5)


def fisher(spec, devkey, fmax, nf=20000):
    def det(spec, nf):
        out = []
        for name, c, fmin in spec:
            d = F.bilby.gw.detector.get_empty_interferometer(name); f = np.geomspace(fmin, fmax, nf)
            out.append((d, f, np.interp(f, *F.LVK[name])))
        return out
    dets = det(spec, nf)
    p0 = dict(F.base); p0[devkey] = 0.0
    h0 = response(dets, p0, devkey)
    names = [k for k in F.STEP if k in p0] + ['ln_d']
    der = []
    for k in names:
        if k == 'ln_d': der.append([-x for x in h0]); continue
        e = F.STEP[k] * (p0[k] if k == 'chirp_mass' else 1.0)
        hp = response(dets, dict(p0, **{k: p0[k] + e}), devkey); hm = response(dets, dict(p0, **{k: p0[k] - e}), devkey)
        der.append([(a - b) / (2 * e) for a, b in zip(hp, hm)])
    n = len(names); G = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n): G[i, j] = G[j, i] = F.inner(der[i], der[j], dets)
    G = G + np.diag([1 / PRI[k]**2 if k in PRI else 0.0 for k in names])
    C = np.linalg.inv(G); s = np.sqrt(np.diag(C)); R = C / np.outer(s, s); ix = {k: i for i, k in enumerate(names)}
    return dict(sig=s[ix[devkey]], sig_a1=s[ix['a_1']], c_a1=R[ix[devkey], ix['a_1']], c_mc=R[ix[devkey], ix['chirp_mass']],
                c_q=R[ix[devkey], ix['mass_ratio']], c_t1=R[ix[devkey], ix['tilt_1']],
                unmarg=1 / np.sqrt(G[ix[devkey], ix[devkey]]))


O4 = F.NETS[0][1]
rows = []
for devkey in ('dQuadMonS', 'A'):
    for fmax, band in ((1792., 'full 20-1792 Hz'), (458., 'f < 458 Hz')):
        for mode in ('phase', 'phase+prec', 'prec'):
            MODE['v'] = mode; r = fisher(O4, devkey, fmax)
            rows.append((devkey, band, mode, r))
            print(f'{devkey:9s} {band:16s} {mode:10s} sigma {r["sig"]:8.3f}  (fixed others {r["unmarg"]:.4f})  '
                  f'corr a_1 {r["c_a1"]:+.2f} Mc {r["c_mc"]:+.2f} q {r["c_q"]:+.2f} tilt_1 {r["c_t1"]:+.2f}', flush=True)
hdr = ('| parameter | band | quadrupole enters | Fisher sigma | sigma with all other parameters fixed | corr. with chi_1 | '
       'corr. with chirp mass | corr. with q | corr. with tilt_1 |\n|---|---|---|---|---|---|---|---|---|')
md = ['# Fisher: spin-induced quadrupole in the phase only vs also in the spin precession (GW241011, O4)', '',
      'Set-up as gw/fisher_forecast.py (H1+V1, LVK PSDs, LVK max-L sample, XPHM PV320, 16 parameters + distance, broad Gaussian',
      'priors). "phase": TIGER map (2PN+3PN); "prec": patched LALSimulation (gw/lalsiqm), quadparam in the SpinTaylor precession',
      'equations of PV320. LVK real data (1param run): dkappa_s 90% [-0.017, +0.190], i.e. sigma ~0.063. Script gw/fisher_siqm_precession.py.', '', hdr]
for devkey, band, mode, r in rows:
    md.append(f'| {"dkappa_s" if devkey == "dQuadMonS" else "A"} | {band} | {mode} | {r["sig"]:.4g} | {r["unmarg"]:.4g} | '
              f'{r["c_a1"]:+.2f} | {r["c_mc"]:+.2f} | {r["c_q"]:+.2f} | {r["c_t1"]:+.2f} |')
open(os.path.join(HERE, 'results', 'fisher_siqm_precession.md'), 'w').write('\n'.join(md) + '\n')
print('wrote gw/results/fisher_siqm_precession.md')
