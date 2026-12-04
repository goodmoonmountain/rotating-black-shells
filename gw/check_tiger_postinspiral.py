"""Does XPHM's TIGER deviation (NonGRDChi4/6, our SIQM map) change the waveform beyond the inspiral?

Mode by mode (IMRPhenomXHM, aligned spins = LVK max-likelihood GW241011 sample projected on L, internal multibanding off),
the phase difference dphi(f) = arg(h_A / h_0) between black-shell amplitude A and Kerr (A = 0). A pure a + b f is a time
and phase shift; for mode (l, m) an orbital phase shift gives a = (m/2) a_orb, which the 'phase' parameter absorbs. So
the deviation is unobservable above the frequency where dphi becomes linear, if all modes share b and a_orb.
(Checking h_plus instead mixes modes whose constant offsets differ by m/2 and looks non-linear: not a real effect.)
Run:  source ~/.venvs/gw/bin/activate && python3 gw/check_tiger_postinspiral.py      (seconds)
Out:  gw/results/tiger_postinspiral.txt
"""
import os, sys, warnings
import numpy as np
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lal, lalsimulation as ls
import tiger_siqm as T

m1, m2 = 22.7124, 5.7581                                   # LVK max-L, detector frame
c1, c2 = 0.7833 * np.cos(0.4968), 0.7018 * np.cos(1.5564)  # a_i cos(tilt_i)
M = m1 + m2; DF = 1 / 32
lines = [f'GW241011 max-L (aligned projection): m1 {m1}, m2 {m2} Msun (detector), chi1z {c1:.3f}, chi2z {c2:.3f}']
for A in (1.0, 10.0):
    d4, d6 = T.dchi_from_dquadmon(m1, m2, c1, c2, A * float(T.DKAPPA_BS(0.7833)), A * float(T.DKAPPA_BS(0.7018)))

    def wf(dev, mode):
        d = lal.CreateDict()
        if dev:
            ls.SimInspiralWaveformParamsInsertNonGRDChi4(d, d4); ls.SimInspiralWaveformParamsInsertNonGRDChi6(d, d6)
        ls.SimInspiralWaveformParamsInsertPhenomXHMThresholdMband(d, 0)
        ma = ls.SimInspiralCreateModeArray(); ls.SimInspiralModeArrayActivateMode(ma, *mode)
        ls.SimInspiralWaveformParamsInsertModeArray(d, ma)
        return ls.SimInspiralChooseFDWaveform(m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, 0, 0, c1, 0, 0, c2, 400e6 * lal.PC_SI,
                                              0.3, 0, 0, 0, 0, DF, 20, 1700, 60, d, ls.IMRPhenomXHM)[0].data.data
    lines.append(f'\nA = {A:g} (NonGRDChi4 {d4:+.4f}, NonGRDChi6 {d6:+.4f})')
    for mode in ((2, 2), (2, 1), (3, 3), (3, 2), (4, 4)):
        a, b = wf(0, mode), wf(1, mode); f = np.arange(len(a)) * DF
        k = (f >= 20) & (f <= 1600) & (np.abs(a) > 0); ff = f[k]; dp = np.unwrap(np.angle(b[k] / a[k]))
        fend = np.nan
        for fb in np.arange(20, 1200, 1.0):
            q = ff >= fb; c = np.polyfit(ff[q], dp[q], 1)
            if np.max(np.abs(dp[q] - np.polyval(c, ff[q]))) < 1e-6 * abs(dp[0]): fend = fb; break
        q = ff >= 700; c = np.polyfit(ff[q], dp[q], 1); c[1] = np.angle(np.exp(1j * c[1]))   # phase mod 2 pi
        lines.append(f'  mode {mode}: deviation ends at {fend:.0f} Hz (M f = {fend * M * lal.MTSUN_SI:.4f}; x 2/m = '
                     f'{fend * 2 / mode[1]:.0f} Hz); above: time shift {c[0] / (2 * np.pi) * 1e3:+.5f} ms, '
                     f'phase {c[1]:+.4f} rad = (m/2) x {c[1] / (mode[1] / 2):+.4f}')
txt = '\n'.join(lines); print(txt)
os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
open(os.path.join(HERE, 'results', 'tiger_postinspiral.txt'), 'w').write(txt + '\n')
