"""The black-shell kappa(chi) hypothesis tested on the PUBLIC LVK spin-induced-quadrupole
posteriors, by reweighting (no new parameter estimation).

Model. kappa_BS(chi) = M2/M2^Kerr of the rotating black shell (equilibrium family, tidal_ads/nonpert/results/
thermal_combined_fine.pkl, kappa(0) = 1.1660405 from the series). f(chi) = kappa_BS(chi) - 1. Amplitude family
delta kappa_i = A f(chi_i): A = 0 is Kerr, A = 1 is the black shell.

Common run (kappa_1 = kappa_2 = kappa_s). A pair of black shells is mapped onto it through the 2PN quadrupole term,
sigma_qm ~ sum_i kappa_i w_i with w_i = X_i^2 chi_i^2 (3 cos^2 tilt_i - 1) (orbit-averaged; 'aligned' variant: w_i =
X_i^2 chi_i^2), per posterior sample: dk_eff(theta) = sum_i w_i f(chi_i) / sum_i w_i. With the uniform prior on dk_s
independent of theta, the generalised Savage-Dickey ratio gives the marginal likelihood of A (up to a constant) as the
posterior density of r_A = dk_s - A dk_eff(theta) at r_A = 0 (Gaussian KDE). B(BSh/Kerr) = L(1)/L(0).

Independent run (GW241011 only), primary only (as Krishnendu et al.): L(A) ~ 1D density of dk_1 - A f(chi_1) at 0,
marginalised over dk_2 (secondary agnostic). The 2D version (both bodies at the prediction) is NOT used: dk_2 is
prior-dominated (90% within +-440), only ~8 of 4116 samples have |dk_2| < 1, so the 2D density near the prediction is not
determined (B between 1.1 and 1.9 depending on the KDE width; 26 Nov 2026).

KDE width. The dk_1 marginal has a sharp core (width ~0.1) on broad wings (std 0.5); the default (Scott) KDE width,
~0.25 std = 0.12, smooths the core away and biased the first estimate to B = 1.14. Fixed absolute widths are used and
scanned (WIDTHS). Primary-only: converged, B = 1.43-1.49 for widths 0.005-0.02. Common run: B drifts 2.2 -> 2.8 as the width falls from 0.02 to 0.005 (Kerr sits on a noisy flank of the posterior; counting windows agree), so quote B = 2.5 +- 0.3 (estimator spread).

Stacking: A is the same for every event (no free parameter per event), so the L_i(A) multiply.

Errors: bootstrap over posterior samples (KDE + finite samples). Caveat: full-band (20-1792 Hz) posteriors, which assume
a black-hole merger-ringdown.

Inputs: gw/data/siqm_columns.npz (GW241011, both runs), gw/data/siqm_gw190412.npz (extract_gw190412.py).
Output: gw/results/siqm_reweight.{txt,json}.  Run: source ~/.venvs/blackshell/bin/activate && python3 gw/siqm_reweight.py
"""
import os, json, pickle
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'results'); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261125)

rows = pickle.load(open(os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined_fine.pkl'), 'rb'))
t = {round(float(r['chi']), 8): float(r['M2_ratio']) for r in rows if 0 < float(r['chi']) < 1}
ck = np.array(sorted(t)); K = PchipInterpolator(np.r_[0.0, ck], np.r_[1.1660405, [t[c] for c in ck]])
CHI_MAX = ck[-1]
f = lambda c: K(np.clip(c, 0, CHI_MAX)) - 1.0      # spins above the table top (0.99897): kappa -> 1 there anyway

A_GRID = np.round(np.arange(-6.0, 15.0001, 0.05), 4)
NBOOT = 100


def weights(q, a1, a2, c1, c2, aligned):
    X1, X2 = 1 / (1 + q), q / (1 + q)
    g1 = 1.0 if aligned else (3 * c1**2 - 1); g2 = 1.0 if aligned else (3 * c2**2 - 1)
    return X1**2 * a1**2 * g1, X2**2 * a2**2 * g2


def dk_eff(d, p, aligned):
    w1, w2 = weights(d[p + 'mass_ratio'], d[p + 'a_1'], d[p + 'a_2'], d[p + 'cos_tilt_1'], d[p + 'cos_tilt_2'], aligned)
    return (w1 * f(d[p + 'a_1']) + w2 * f(d[p + 'a_2'])) / (w1 + w2)


def logL_1d(dks, eff, idx=None, width=None):
    if idx is not None: dks, eff = dks[idx], eff[idx]
    out = []
    for A in A_GRID:
        r = dks - A * eff
        out.append(np.log(gaussian_kde(r, bw_method=None if width is None else width / r.std())(0.0)[0]))
    return np.array(out)


WIDTH = 0.01                       # absolute KDE width used for both runs (B spread over 0.005-0.02 quoted)
WIDTHS = (0.03, 0.02, 0.015, 0.01, 0.007, 0.005)


def width_scan(dks, eff):
    return {w: float(np.log(gaussian_kde(dks - eff, bw_method=w / (dks - eff).std())(0.0)[0]
                            / gaussian_kde(dks, bw_method=w / dks.std())(0.0)[0])) for w in WIDTHS}


def logL_2d(k1, k2, f1, f2, idx=None):
    if idx is not None: k1, k2, f1, f2 = k1[idx], k2[idx], f1[idx], f2[idx]
    return np.array([np.log(gaussian_kde(np.vstack([k1 - A * f1, k2 - A * f2]))([[0.0], [0.0]])[0]) for A in A_GRID])


def boot(fun, n, *args):
    full = fun(*args)
    bs = np.array([fun(*args, idx=rng.integers(0, n, n)) for _ in range(NBOOT)])
    return full, bs


i0, i1 = int(np.argmin(abs(A_GRID))), int(np.argmin(abs(A_GRID - 1)))


def summary(name, full, bs):
    lnB = full[i1] - full[i0]; lnB_bs = bs[:, i1] - bs[:, i0]
    post = np.exp(full - full.max()); post /= np.trapezoid(post, A_GRID)
    cdf = np.cumsum(post) * (A_GRID[1] - A_GRID[0])
    q05, q50, q95 = (float(np.interp(x, cdf, A_GRID)) for x in (0.05, 0.5, 0.95))
    return dict(name=name, lnB=float(lnB), lnB_boot_16_84=[float(x) for x in np.percentile(lnB_bs, [16, 84])],
                B=float(np.exp(lnB)), A_median=q50, A_90=[q05, q95])


res, curves = [], {}
d = np.load(os.path.join(REPO, 'gw', 'data', 'siqm_columns.npz'))
e = np.load(os.path.join(REPO, 'gw', 'data', 'siqm_gw190412.npz'))

lines = ['kappa_BS(chi) table: thermal_combined_fine.pkl, %d rows, top spin %.5f' % (len(ck), CHI_MAX),
         'kappa_BS - 1 at chi = 0.44 / 0.69 / 0.78 / 0.87: ' + ' / '.join('%.4f' % f(c) for c in (0.44, 0.69, 0.78, 0.87)), '']

for ev, dd, p in (('GW241011', d, 's_'), ('GW190412', e, 's_')):
    dks = dd[p + 'dQuadMonS']; n = len(dks)
    for aligned in (False, True):
        eff = dk_eff(dd, p, aligned)
        tag = f'{ev} common, {"aligned" if aligned else "tilted"} weights'
        full = logL_1d(dks, eff, width=WIDTH)
        bs = np.array([logL_1d(dks, eff, idx=rng.integers(0, n, n), width=WIDTH) for _ in range(NBOOT)])
        s = summary(tag, full, bs); curves[tag] = full.tolist(); s['lnB_width_scan'] = width_scan(dks, eff)
        q = np.quantile(eff, [0.05, 0.5, 0.95]); med = np.median(dks)
        # two-sided tail mass beyond the predicted value (as in the draft): fraction of |dks - med| > |pred - med|
        s.update(n=n, dk_s_90=[float(x) for x in np.quantile(dks, [.05, .5, .95])], dk_eff_90=[float(x) for x in q],
                 tail_BSh=float(np.mean(abs(dks - med) > abs(q[1] - med))), tail_Kerr=float(np.mean(abs(dks - med) > abs(med))))
        res.append(s)

k1, f1 = d['12_dQuadMon1'], f(d['12_a_1']); n1 = len(k1)
full = logL_1d(k1, f1, width=WIDTH)
bs = np.array([logL_1d(k1, f1, idx=rng.integers(0, n1, n1), width=WIDTH) for _ in range(NBOOT)])
s = summary('GW241011 independent, primary only', full, bs); curves[s['name']] = full.tolist()
s.update(n=n1, lnB_width_scan=width_scan(k1, f1), dk_1_90=[float(x) for x in np.quantile(k1, [.05, .5, .95])]); res.append(s)

# stack: GW241011 common (tilted) + GW190412 common (tilted)
st = np.array(curves['GW241011 common, tilted weights']) + np.array(curves['GW190412 common, tilted weights'])
s = summary('STACK GW241011 + GW190412 (common, tilted)', st, np.zeros((1, len(A_GRID))) * np.nan); s.pop('lnB_boot_16_84')
res.append(s)

for s in res:
    lines.append(s['name'])
    for k, v in s.items():
        if k == 'lnB_width_scan': lines.append('    B vs KDE width: ' + ', '.join(f'{w}: {np.exp(x):.2f}' for w, x in v.items())); continue
        if k != 'name': lines.append(f'    {k} = {np.round(v, 4).tolist() if isinstance(v, list) else round(v, 4) if isinstance(v, float) else v}')
txt = '\n'.join(lines); print(txt)
open(os.path.join(OUT, 'siqm_reweight.txt'), 'w').write(txt + '\n')
json.dump(dict(A_grid=A_GRID.tolist(), logL=curves, results=res), open(os.path.join(OUT, 'siqm_reweight.json'), 'w'), indent=1)
