"""Used for the paper's GW241011 comparison (Sec. multipoles): kappa at the quoted spins.   python3 comparison/kappa_gw.py > comparison/results/kappa_gw.txt
kappa = M2/M2^Kerr from stored nonperturbative families (row['M2_ratio']) and the series."""
import pickle, numpy as np
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from scipy.interpolate import CubicSpline
R = ROOT + '/'
def fam(files):
    rows = []
    for f in files: rows += pickle.load(open(R + 'nonperturbative/results/' + f, 'rb'))
    d = {}
    for r in rows: d[round(float(r['chi']), 6)] = float(r['M2_ratio'])
    c = np.array(sorted(d)); return c, np.array([d[k] for k in c])
ser = pickle.load(open(R + 'perturbative/results/multipoles_N14.pkl', 'rb'))['M2']
print('series N14 M2 coeffs (chi^2k):', ', '.join(f'{c:+.6f}' for c in ser))
paper = lambda x: 0.7725 + 0.1435 * x**2 + 0.0675 * x**4
full = lambda x: np.polyval(ser[::-1], x * x)
fams = {'56x32(+high)': fam(['family_56_32.pkl', 'high_56_32.pkl']), '64x32': fam(['family_64_32.pkl']), '56x40': fam(['family_56_40.pkl'])}
sp = {k: CubicSpline(*v) for k, v in fams.items()}
for k, (c, _) in fams.items(): print(k, 'nodes', len(c), 'range', c[0], c[-1], 'near:', [x for x in c if 0.55 < x < 0.9])
X = [0.0, 0.3, 0.6, 0.69, 0.78, 0.87]
print(' chi  | 56x32   64x32   56x40  | series(N14 full) paper3term')
K = {}
for x in X:
    v = [float(sp[k](max(x, 0.02))) if x > 0 else np.nan for k in sp]
    if x == 0: v = [np.nan] * 3
    K[x] = v
    print(f'{x:4.2f} | ' + '  '.join(f'{u:.5f}' for u in v) + f' | {full(x):.5f}  {paper(x):.5f}')
print('chi=0 limit exact 0.7725097; family lowest node chi=0.02:', {k: round(float(v[1][0]), 5) for k, v in fams.items()})
k1 = float(sp['64x32'](0.78)); print('\nbinary: chi1=0.78 kappa1(64x32)=%.5f' % k1)
for c2 in [0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    k2 = 0.7725097 if c2 == 0 else float(sp['64x32'](max(c2, 0.02)))
    print(f' chi2={c2:.1f} kappa2={k2:.5f} dkappa_s={(k1 + k2) / 2 - 1:+.5f}')
# absolute deviation of the quadrupole, (M2^Kerr - M2)/M^3 = (1 - kappa) chi^2 (paper Summary, result 2), and kappa on the
# reference solutions family_80_72 + limit_96_64
ref = fam(['family_80_72.pkl']); spr = CubicSpline(*ref)
cc = np.linspace(0.05, 0.95, 1801); dev = (1 - spr(cc)) * cc**2; i = int(np.argmax(dev))
print(f'\nfamily_80_72: kappa(0.69) = {float(spr(0.69)):.5f}, kappa(0.78) = {float(spr(0.78)):.5f}, kappa(0.87) = {float(spr(0.87)):.5f}')
print(f'largest absolute deficit (1 - kappa) chi^2 = {dev[i]:.4f} M^3 at chi = {cc[i]:.3f}; at chi = 0.7: {float((1 - spr(0.7)) * 0.49):.4f}')
