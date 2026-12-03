"""XSPEC templates for the thermal branch (model 'thdisk' in xspec/bsdisk.py), from the thermal disk images with the outer image.
    python3 tidal_ads/raytracing/make_templates_thermal.py        (venv ~/.venvs/blackshell)
-> tidal_ads/results/disk/templates_thermal.npz with the same layout as raytracing/make_templates.py (eps, spins, incs, S_iso,
S_limb, eta, edge) plus r_in (Boyer-Lindquist-like radius of the inner edge, the ISCO, per row; thdisk interpolates in ln r_in).
The spectrum of each case is computed exactly as raytracing/make_templates.template (copied here: that script runs its loop on
import): S(eps) = sum_pixels A w eps^3 / (exp(eps / (g t)) - 1), t = F^(1/4), isotropic (w = 1) and limb-darkened.
Only cases with the outer image and emission angles are used; inclinations missing for some row are reported, and only
inclinations complete for every row are kept (a single inclination is fine: thdisk then uses it for any i)."""
import os, sys, glob, pickle, re, warnings, numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'raytracing'))
from disk_spectrum import pixels
D = os.path.join(REPO, 'tidal_ads', 'results', 'disk')
EPS = np.geomspace(1e-4, 60.0, 2000)


def template(c, limb):                                   # = raytracing/make_templates.template
    g, r, A, w = pixels(c, limb)
    t = np.interp(r, c['disk']['r'], np.maximum(c['disk']['F'], 0))**0.25
    gt = g * t; S = np.zeros(len(EPS))
    for k in range(0, len(g), 20000):
        x = np.clip(EPS[:, None] / gt[None, k:k + 20000], 1e-12, 700)
        S += (A[k:k + 20000] * w[k:k + 20000] * EPS[:, None]**3 / np.expm1(x)).sum(1)
    return S


cases = {}
for f in sorted(glob.glob(os.path.join(D, 'shell_thermal*_160x96.pkl'))):
    c = pickle.load(open(f, 'rb'))
    if 'mu' not in c or 'outer' not in c:
        continue
    cases[(round(float(re.search(r"_chi([\d.]+)_", f)[1]), 5), float(c['inc']))] = c
spins = sorted({k[0] for k in cases}); allinc = sorted({k[1] for k in cases})
incs = [i for i in allinc if all((s, i) in cases for s in spins)]
if set(allinc) - set(incs):
    print('incomplete inclinations dropped:', sorted(set(allinc) - set(incs)))
S0 = np.full((len(spins), len(incs), len(EPS)), np.nan); S1 = S0.copy(); eta = np.full(len(spins), np.nan); rin = eta.copy(); edge = [''] * len(spins)
for i, s in enumerate(spins):
    for j, inc in enumerate(incs):
        c = cases[(s, inc)]
        S0[i, j] = template(c, False); S1[i, j] = template(c, True)
        eta[i] = c['disk']['eff']; rin[i] = c['edge']['r']; edge[i] = c['edge']['kind']
assert all(e == 'isco' for e in edge), edge
assert np.all(np.diff(rin) < 0), 'r_in must fall with spin'
np.savez(os.path.join(D, 'templates_thermal.npz'), eps=EPS, spins=np.array(spins), incs=np.array(incs), S_iso=S0, S_limb=S1,
         eta=eta, edge=np.array(edge), r_in=rin)
print(f"thermal: {len(spins)} rows ({spins[0]}-{spins[-1]}) x inclinations {incs} -> {os.path.join(D, 'templates_thermal.npz')}")
