"""Diagnose the irregular spin dependence of the TIGER full-band Fisher width sigma(A) (fisher_spin_scan_TIGER_full).

For one network and a list of primary spins a_1 (other parameters at LVK's GW241011 max-L values) prints:
  sig      marginalized sigma(A) (as fisher_spin_scan.py)
  sig_h2   same with all finite-difference steps halved
  sig_2N   same with the frequency grid doubled
  cond     condition number of the Fisher matrix
  1/sqrt(G_AA)  unmarginalized width (no correlations)
  dA_lo, dA_hi  share of (dh/dA|dh/dA) below / above 207 Hz
  top correlations of A with the other parameters.
Run: source ~/.venvs/gw/bin/activate && OMP_NUM_THREADS=1 python gw/diag_tiger_spin_jumps.py A+ full 0.5 0.6 0.7
Here a_1 is a spin; no chi^2 goodness-of-fit statistic appears.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
net, band = sys.argv[1], sys.argv[2]; spins = [float(x) for x in sys.argv[3:]]
sys.argv = [sys.argv[0]]
import fisher_inspiral_phase as P
F = P.F
P.CFG['model'] = 'TIGER'; F.response = P.response
if band == 'cut': F.detectors = P.detectors
spec = [s for lab, s in F.NETS if lab.startswith(net)][0]
ONLY = os.environ.get('ONLY', '').split(',') if os.environ.get('ONLY') else None   # scale only these parameters' steps
if os.environ.get('PV'):            # override IMRPhenomXPHM's precession version (320 = numerical SpinTaylor angles, 223 = MSA)
    _ts = F.T.tiger_sequence
    def _ts_pv(*a, **k):
        k['PhenomXPrecVersion'] = int(os.environ['PV']); return _ts(*a, **k)
    F.T.tiger_sequence = _ts_pv



def gamma(nf=20000, scale=1.0, fsplit=None):
    dets = F.detectors(spec, nf)
    p0 = dict(F.base); p0['A'] = 0.0
    h0 = F.response(dets, p0, 'A')
    names = [k for k in F.STEP if k in p0] + ['ln_d']
    der = []
    for k in names:
        if k == 'ln_d':
            der.append([-x for x in h0]); continue
        sc = scale if (ONLY is None or k in ONLY) else 1.0
        e = F.STEP[k] * sc * (p0[k] if k == 'chirp_mass' else 1.0)
        hp = F.response(dets, dict(p0, **{k: p0[k] + e}), 'A'); hm = F.response(dets, dict(p0, **{k: p0[k] - e}), 'A')
        der.append([(a - b) / (2 * e) for a, b in zip(hp, hm)])
    n = len(names); G = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            G[i, j] = G[j, i] = F.inner(der[i], der[j], dets)
    pri = dict(a_1=0.99 / 12**0.5, a_2=0.99 / 12**0.5, tilt_1=0.68, tilt_2=0.68, phi_12=1.81, phi_jl=1.81, theta_jn=0.68,
               phase=1.81, psi=0.91, mass_ratio=0.9 / 12**0.5)
    Gp = G + np.diag([1 / pri[k]**2 if k in pri else 0.0 for k in names])
    iA = names.index('A')
    split = None
    if fsplit:
        dA = der[iA]
        lo = sum(4 * np.trapezoid(np.where(f < fsplit, np.abs(x)**2 / S, 0), f) for x, (d, f, S) in zip(dA, dets))
        split = lo / G[iA, iA]
    return names, Gp, iA, split


if os.environ.get('SCAN'):          # step-convergence mode: sigma(A) for each step scale (ONLY=... limits which steps scale)
    for a1 in spins:
        F.base['a_1'] = a1; out = []
        for sc in [float(x) for x in os.environ.get("SCALES", "2,1,0.5,0.25,0.125").split(",")]:
            names, G, iA, _ = gamma(scale=sc); out.append(f'{sc:g}:{np.sqrt(np.linalg.inv(G)[iA, iA]):.3f}')
        print(f'a1={a1:.3f} ONLY={ONLY} ' + ' '.join(out), flush=True)
    sys.exit()
for a1 in spins:
    F.base['a_1'] = a1
    names, G, iA, lo = gamma(fsplit=207.0)
    C = np.linalg.inv(G); sig = np.sqrt(C[iA, iA])
    corr = C[iA] / np.sqrt(C[iA, iA] * np.diag(C))
    top = sorted([(abs(c), names[i], c) for i, c in enumerate(corr) if i != iA], reverse=True)[:3]
    _, Gh, _, _ = gamma(scale=0.5); sh = np.sqrt(np.linalg.inv(Gh)[iA, iA])
    _, G2, _, _ = gamma(nf=40000); s2 = np.sqrt(np.linalg.inv(G2)[iA, iA])
    print(f'a1={a1:.3f} sig={sig:.3f} sig_h2={sh:.3f} sig_2N={s2:.3f} cond={np.linalg.cond(G):.1e} '
          f'1/sqrt(G_AA)={1/np.sqrt(G[iA, iA]):.3f} dA_lo207={lo:.3f} top corr: ' +
          ', '.join(f'{n} {c:+.3f}' for _, n, c in top), flush=True)
# (step-convergence mode handled below the function definitions)
