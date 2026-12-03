"""Thermal disk spectra from run_disk.py images: code units (as fit_disk.thermal) and physical units (keV, as kerrbb).

Pixels: the image itself (screen radius < 60 M) and, when present, the wide outer image (key 'outer', run_disk.py --outer)
for screen radii >= 60 M, so the whole disk out to ~800 M contributes. Per pixel: emission radius, redshift g = E_obs/E_emit,
solid angle (as a sky-plane area A in M^2, i.e. dOmega r_cam^2) and, for runs made with mu, the emission angle mu
(cosine of the angle to the disk normal in the gas frame).

Observed intensity of a pixel: g^3 I(E/g) with I the colour-corrected blackbody f^-4 B_E(E; f T), T = (F/sigma)^(1/4),
so  g^3 I(E/g) = f^-4 * 2 E^3 / (h^3 c^2) / (exp(E / (g f k T)) - 1).  Limb darkening (limb=True, as kerrbb lflag = 1):
I -> I (1 + 2.06 mu) / (1 + 2.06 * 2/3), which keeps the emitted flux F.
"""
import numpy as np

G, C, MSUN, SIG, KPC, H, KEV, KB = 6.674e-8, 2.998e10, 1.989e33, 5.670e-5, 3.086e21, 6.626e-27, 1.602e-9, 1.380649e-16
LIMB_NORM = 1 + 2.06 * 2 / 3


def eta_kerr(a):
    z1 = 1 + (1 - a**2)**(1 / 3) * ((1 + a)**(1 / 3) + (1 - a)**(1 / 3)); z2 = np.sqrt(3 * a**2 + z1**2)
    r = 3 + z2 - np.sqrt((3 - z1) * (3 + z1 + 2 * z2)); return 1 - np.sqrt(1 - 2 / (3 * r))


def pixels(c, limb=False):
    """g, r_e (common BL radius), A (sky-plane area, M^2) and limb-darkening weight of every pixel that sees the disk"""
    parts = [(c, c.get('r_cam', 1000.0), None)]
    if 'outer' in c:
        parts.append((c['outer'], c['outer']['r_cam'], c['outer']['rho_cut']))
    g, r, A, w = [], [], [], []
    for p, rc, cut in parts:
        h = p['hit'].copy()
        if cut is not None:
            h &= np.hypot(p['alpha'], p['beta']) >= cut
        g.append(p['g'][h]); r.append(p['r_e'][h]); A.append(p['dOmega'][h] * rc**2)
        if limb:
            if 'mu' not in p:
                raise ValueError("limb darkening needs images with mu (rerun run_disk.py)")
            w.append((1 + 2.06 * p['mu'][h]) / LIMB_NORM)
        else:
            w.append(np.ones(h.sum()))
    return [np.concatenate(v) for v in (g, r, A, w)]


def physical_spectrum(c, E_keV, M=21.2, D_kpc=2.22, mdot=None, fcol=1.7, limb=False):
    """E F_E [keV^2 ph cm^-2 s^-1 keV^-1]; mdot in g/s"""
    g, r, A, w = pixels(c, limb)
    rg = G * M * MSUN / C**2; D = D_kpc * KPC
    F = np.interp(r, c['disk']['r'], np.maximum(c['disk']['F'], 0)) * mdot * C**2 / rg**2
    kT = fcol * (F / SIG)**0.25 * KB; Ee = np.asarray(E_keV, float) * KEV; WA = w * A * rg**2 / D**2
    out = np.zeros(len(Ee))
    for k in range(0, len(g), 20000):
        x = np.clip(Ee[:, None] / (g[None, k:k + 20000] * kT[None, k:k + 20000]), 1e-12, 700)
        out += (2 * Ee[:, None]**3 / (H**3 * C**2) / np.expm1(x) / fcol**4 * WA[None, k:k + 20000]).sum(1)
    return out / Ee * KEV * np.asarray(E_keV)**2


def bolometric_code(c, limb=False):
    """observed bolometric flux in code units (Mdot = M = 1, distance 1): sum A w g^4 F / pi"""
    g, r, A, w = pixels(c, limb)
    return float((A * w * g**4 * np.interp(r, c['disk']['r'], np.maximum(c['disk']['F'], 0)) / np.pi).sum())
