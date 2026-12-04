"""Can public LALSuite IMRPhenomXPHM carry the spin-induced quadrupole (SIQM) through its TIGER phase deviations?

Public XPHM ignores dQuadMon1/2 (only LVK's private 'siqm_xp_review' branch implements it), but it honours the TIGER
deviations NonGRDChi4 / NonGRDChi6 (fractional shifts of PN phase coefficients). In TaylorF2, dQuadMon changes ONLY the
2PN and 3PN phase coefficients (pure v^-1 and v^+1 terms relative to the leading 3/(128 eta v^5), no log term). So
    dchi4 = Delta phi_4^SIQM / c4,   dchi6 = Delta phi_6^SIQM / c6(approximant)
reproduces the SIQM inspiral phase exactly, where c_k is the coefficient that unit dchi_k multiplies. This script checks:
  1. dQuadMon in TaylorF2 changes only v[4] and v[6] (Delta from SimInspiralTaylorF2AlignedPhasing);
  2. c4 (TaylorF2 and XAS) = non-spinning 2PN coefficient; c6 measured per approximant (they differ);
  3. TaylorF2 with dQuadMon == TaylorF2 with the mapped dchi4, dchi6 (phase residual);
  4. XHM higher modes carry dchi4 with the (m/2) scaling expected of a physical inspiral phase term;
  5. XPHM and its frequency-sequence interface (relative binning) respond to dchi4.
Run: source ~/.venvs/gw/bin/activate && python gw/validate_tiger_siqm.py   (seconds; writes gw/results/validate_tiger_siqm.txt)
"""
import os
import numpy as np
import lal, lalsimulation as ls

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'validate_tiger_siqm.txt')
m1, m2, c1, c2 = 20.0, 6.0, 0.7, 0.4            # GW241011-like, aligned spins
dq1, dq2 = 0.05, 0.10
df, flo = 1 / 64, 15.0
eta = m1 * m2 / (m1 + m2)**2; M = (m1 + m2) * lal.MTSUN_SI
lines = []
say = lambda s: (print(s), lines.append(s))


def ldict(kv):
    d = lal.CreateDict()
    for k, v in kv.items():
        getattr(ls, 'SimInspiralWaveformParamsInsert' + k)(d, v)
    return d


def wf(app, kv, sx=0.0, mode=None, inc=0.5):
    d = ldict(kv)
    if mode:
        ma = ls.SimInspiralCreateModeArray(); ls.SimInspiralModeArrayActivateMode(ma, *mode)
        ls.SimInspiralWaveformParamsInsertModeArray(d, ma)
    hp, _ = ls.SimInspiralChooseFDWaveform(m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, sx, 0, c1, 0, 0, c2, 400e6 * lal.PC_SI,
                                           inc, 0, 0, 0, 0, df, flo, 2048, 20, d, app)
    return hp.data.data


def dpsi(a, b, msk):
    return np.unwrap(np.angle(b[msk] / a[msk]))


def fitcoef(e, basis, ff):                      # remove time/phase freedom (const + linear in f)
    X = np.c_[basis, np.ones_like(ff), ff]; co = np.linalg.lstsq(X, e, rcond=None)[0]
    return co, np.sqrt(np.mean((X @ co - e)**2))


# 1. which PN coefficients dQuadMon changes
p0 = ls.SimInspiralTaylorF2AlignedPhasing(m1, m2, c1, c2, ldict({}))
p1 = ls.SimInspiralTaylorF2AlignedPhasing(m1, m2, c1, c2, ldict({'dQuadMon1': dq1, 'dQuadMon2': dq2}))
dv = np.array(p1.v) - np.array(p0.v); dl = np.array(p1.vlogv) - np.array(p0.vlogv)
say(f'1. TaylorF2 phasing change for dQuadMon = ({dq1}, {dq2}): Delta v[k] = {np.round(dv[:8], 5).tolist()}; '
    f'max |Delta vlogv| = {np.abs(dl).max():.1e}')

# 2. what unit dchi4, dchi6 multiply, per approximant
f = np.arange(len(wf(ls.TaylorF2, {}))) * df
msk = (f > flo) & (f < 100); ff = f[msk]; v = (np.pi * M * ff)**(1 / 3)
c = {}
for app in (ls.TaylorF2, ls.IMRPhenomXAS):
    a = wf(app, {}); name = ls.GetStringFromApproximant(app)
    for k in (4, 6):
        co, r = fitcoef(dpsi(a, wf(app, {f'NonGRDChi{k}': 0.01}), msk) / 0.01, v**(k - 5), ff)
        c[name, k] = -co[0]                     # sign: np.angle convention is opposite to the phasing series
        say(f'2. {name}: unit dchi{k} adds {-co[0]:.4f} v^{k-5} (pure-shape fit residual {r:.1e} rad)')
c4NS = 3 / (128 * eta) * (15293365 / 508032 + 27145 / 504 * eta + 3085 / 72 * eta**2)
say(f'   non-spinning 2PN coefficient (incl. 3/(128 eta)) = {c4NS:.4f}')

# 3. mapped TIGER == dQuadMon in TaylorF2
dchi = {k: dv[k] / c['TaylorF2', k] for k in (4, 6)}
a = wf(ls.TaylorF2, {}); bq = wf(ls.TaylorF2, {'dQuadMon1': dq1, 'dQuadMon2': dq2})
bt = wf(ls.TaylorF2, {'NonGRDChi4': dchi[4], 'NonGRDChi6': dchi[6]})
_, r = fitcoef(dpsi(bt, bq, msk), np.zeros_like(ff), ff)
say(f'3. TaylorF2: dchi4 = {dchi[4]:.5f}, dchi6 = {dchi[6]:.5f}; SIQM phase {np.ptp(dpsi(a, bq, msk)):.3f} rad over '
    f'{flo:.0f}-100 Hz, residual (dQuadMon vs mapped TIGER, after time/phase alignment) {r:.1e} rad')
say(f'   XAS needs dchi6 = {dv[6] / c["IMRPhenomXAS", 6]:.5f} for the same physics (different c6)')

# 4. higher modes scale as m/2
for mode in ((2, 2), (2, 1), (3, 3), (4, 4)):
    a = wf(ls.IMRPhenomXHM, {}, mode=mode, inc=0.9); b = wf(ls.IMRPhenomXHM, {'NonGRDChi4': 0.01}, mode=mode, inc=0.9)
    mm = mode[1]; mk = (f > flo * mm / 2) & (f < 60 * mm / 2) & (np.abs(a) > 0); fm = f[mk]
    co, r = fitcoef(dpsi(a, b, mk) / 0.01, (2 * np.pi * M * fm / mm)**(-1 / 3), fm)
    say(f'4. XHM mode {mode}: unit dchi4 adds {-co[0]:.4f} v^-1, expected (m/2) c4 = {mm / 2 * c["IMRPhenomXAS", 4]:.4f} '
        f'(residual {r:.1e})')

# 5. XPHM (precessing) and its sequence interface respond
a = wf(ls.IMRPhenomXPHM, {}, sx=0.3); b = wf(ls.IMRPhenomXPHM, {'NonGRDChi4': 0.1}, sx=0.3)
fs = np.array([20., 40, 80, 160, 300])
seq = lambda d: ls.SimInspiralChooseFDWaveformSequence(0, m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0.3, 0, c1, 0, 0, c2, 20,
                                                       400e6 * lal.PC_SI, 0.5, d, ls.IMRPhenomXPHM, _vec(fs))[0].data.data


def _vec(x):
    vv = lal.CreateREAL8Vector(len(x)); vv.data = x.copy(); return vv


s0 = seq(ldict({})); s1 = seq(ldict({'NonGRDChi4': 0.1}))
say(f'5. XPHM full grid: max|dh|/max|h| = {np.abs(b - a).max() / np.abs(a).max():.3f}; '
    f'sequence interface: {np.abs(s1 - s0).max() / np.abs(s0).max():.3f}  (0 would mean ignored)')
say('   for comparison, XPHM response to dQuadMon1 = 0.1: '
    f'{np.abs(wf(ls.IMRPhenomXPHM, {"dQuadMon1": 0.1}, sx=0.3) - a).max():.1e}')
open(OUT, 'w').write('\n'.join(lines) + '\n')
