"""Spectral templates for the XSPEC disk models (../xspec/bsdisk.py), from the images of run_table_grid.py.
    python3 make_templates.py       -> results/disk/templates_kerr.npz, templates_shell.npz
For every case (spin or black-shell spin chi, inclination) the dimensionless spectrum
    S(eps) = sum_pixels A w eps^3 / (exp(eps / (g t)) - 1),      t = F^(1/4) (code units, Mdot = M = 1),
on eps = 1e-4 ... 60 (2000 log points), for isotropic emission (w = 1) and limb darkening (w = (1+2.06 mu)/(1+2.06*2/3));
A in M^2 (pixels of the inner image and, beyond 60 M on the sky, of the outer image). Physical spectrum (bsdisk.py):
    E = eps f k T0,   F_E = (r_g/D)^2 (2/f) (k T0)^3 / (h^3 c^2) S(eps),   T0 = (Mdot c^2 / (sigma r_g^2))^(1/4).
Only cases with the outer image and emission angles are used; missing grid points are reported."""
import os, sys, glob, pickle, re, numpy as np, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, 'results', 'disk'); sys.path.insert(0, HERE)
from disk_spectrum import pixels
EPS = np.geomspace(1e-4, 60.0, 2000)


def template(c, limb):
    g, r, A, w = pixels(c, limb)
    t = np.interp(r, c['disk']['r'], np.maximum(c['disk']['F'], 0))**0.25
    gt = g * t; S = np.zeros(len(EPS))
    for k in range(0, len(g), 20000):
        x = np.clip(EPS[:, None] / gt[None, k:k + 20000], 1e-12, 700)
        S += (A[k:k + 20000] * w[k:k + 20000] * EPS[:, None]**3 / np.expm1(x)).sum(1)
    return S


for model in ('kerr', 'shell'):
    files = sorted(glob.glob(os.path.join(D, f"{model}_*_160x96.pkl")))
    cases = {}
    for f in files:
        c = pickle.load(open(f, 'rb'))
        if 'mu' not in c or 'outer' not in c:
            continue
        s = float(c['meta']['spin']) if model == 'kerr' else float(re.search(r"_chi([\d.]+)_", f)[1])
        cases[(round(s, 5), float(c['inc']))] = c
    if not cases:
        print(f"{model}: no complete images yet"); continue
    spins = sorted({k[0] for k in cases}); incs = sorted({k[1] for k in cases})
    S0 = np.full((len(spins), len(incs), len(EPS)), np.nan); S1 = S0.copy()
    eta = np.full(len(spins), np.nan); edge = [''] * len(spins); missing = []
    for i, s in enumerate(spins):
        for j, inc in enumerate(incs):
            c = cases.get((s, inc))
            if c is None:
                missing.append((s, inc)); continue
            S0[i, j] = template(c, False); S1[i, j] = template(c, True)
            eta[i] = c['disk']['eff']; edge[i] = c['edge']['kind']
    np.savez(os.path.join(D, f"templates_{model}.npz"), eps=EPS, spins=spins, incs=incs, S_iso=S0, S_limb=S1,
             eta=eta, edge=np.array(edge))
    print(f"{model}: {len(spins)} spins x {len(incs)} inclinations -> results/disk/templates_{model}.npz"
          + (f"; missing {len(missing)}: {missing[:6]}{' ...' if len(missing) > 6 else ''}" if missing else ""))
