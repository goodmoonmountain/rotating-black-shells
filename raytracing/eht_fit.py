"""Image-level comparison of the black shell with Kerr screens: Kerr's size, position and flux free, at each beam.

    python3 eht_fit.py            -> results/eht/eht_fit.txt

An observer knows neither the hole's mass to 0.1% nor its position on the sky to a fraction of a micro-arcsecond, and the
flux scale depends on the emission. So for each pair (black shell, Kerr screen) and each beam (EHT 20, ngEHT 15, BHEX 6
uas) the Kerr image is scaled in size by m, shifted by (dx, dy) and multiplied by f to minimise the rms difference from the
shell's image after the beam; reported: that rms relative to the shell's peak, and m, dx, dy. Both images use the same
emission profile J (centred on the Kerr horizon radius of the pair, as eht_image.py with --compare). Rotation on the sky is
not fitted (both are traced with the spin axis up).
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
import eht_image as E

TH = 3.8
BEAMS = [(20.0, 'EHT'), (15.0, 'ngEHT'), (6.0, 'BHEX')]
S = 'shell_high56x32_chi0.9380_i{}_512_fov20'
PAIRS = [('17', S.format(17), 'kerr_a0.95300_i17_512_fov20', 'twin a=0.953'),
         ('17', S.format(17), 'kerr_a0.93800_i17_512_fov20', 'same spin'),
         ('30', S.format(30), 'kerr_a0.95800_i30_512_fov20', 'twin a=0.958'),
         ('30', S.format(30), 'kerr_a0.93800_i30_512_fov20', 'same spin'),
         ('30', S.format(30), 'kerr_a0.98600_i27_512_fov20', 'valley .986/27'),
         ('30', S.format(30), 'kerr_a0.99800_i25.7_512_fov20', 'valley .998/25.7'),
         ('60', S.format(60), 'kerr_a0.98600_i60_512_fov20', 'twin a=0.986'),
         ('60', S.format(60), 'kerr_a0.93800_i60_512_fov20', 'same spin')]


def transform(I, m, dx, dy, px):
    """image of the same object with lengths scaled by m and shifted by (dx, dy) M (surface brightness kept)"""
    N = I.shape[0]; c = (N - 1) / 2; y, x = np.mgrid[0:N, 0:N]
    xs = c + ((x - c) - dx / px) / m; ys = c + ((y - c) + dy / px) / m
    return map_coordinates(I, [ys, xs], order=1, mode='constant')


def fit(A, B, beam, px):
    s = beam / 2.3548 / (px * TH); Ab = E.gblur(A, s); peak = Ab.max()
    def cost(p):
        m, dx, dy = p; Bb = E.gblur(transform(B, m, dx, dy, px), s)
        f = (Ab * Bb).sum() / (Bb * Bb).sum()                      # flux factor in closed form
        return np.sqrt(np.mean((Ab - f * Bb)**2)) / peak
    r = minimize(cost, [1.0, 0.0, 0.0], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-8, maxiter=400))
    return r.fun, r.x, cost([1.0, 0.0, 0.0])


if __name__ == '__main__':
    L = [__doc__.split('\n')[0], '', f"{'inc':>4} {'Kerr':<14}" + ''.join(f" | {n:>5}: rms fitted (unfitted)   m       dx      dy" for _, n in BEAMS)]
    for inc, ts, tk, nm in PAIRS:
        Zk = dict(np.load(os.path.join(E.D, tk + '.npz')))
        A = E.image(ts, -1.5, 0.5, 1.5, mu=float(Zk['r_surf']))[0].sum(0)
        B = E.image(tk, -1.5, 0.5, 1.5)[0].sum(0)
        px = 20.0 / A.shape[0]; row = f"{inc:>4} {nm:<14}"
        for b, _ in BEAMS:
            c, (m, dx, dy), c0 = fit(A, B, b, px)
            row += f" | {100 * c:6.3f}% ({100 * c0:5.2f}%) {m:7.4f} {dx:+7.4f} {dy:+7.4f}"
        L.append(row); print(row, flush=True)
    open(os.path.join(E.D, 'eht_fit.txt'), 'w').write('\n'.join(L) + '\n')
