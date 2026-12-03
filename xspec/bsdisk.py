"""XSPEC models from our ray-traced thin disks: 'bsdisk' (black shell) and 'krdisk' (Kerr, same code; for checks), and
'thdisk' (the thermal branch of tidal_ads/, exploratory; registered only if its templates exist).
Use in PyXspec (henv environment):
    import bsdisk; bsdisk.register()                  # adds the models
    m = xspec.Model("tbabs*bsdisk")                    # like kerrbb
Parameters (as kerrbb where they overlap): spin (chi for bsdisk, a for krdisk), i [deg], Mbh [Msun], Mdd [1e18 g/s],
Dbh [kpc], hd (colour correction), lflag (0 isotropic, 1 limb-darkened I ~ 1 + 2.06 mu), norm (1 for M, D, i given).
No returning radiation (kerrbb rflag = 0), zero torque at the inner edge, the energy reaching the black shell's
surface not radiated. Spin and inclination are interpolated linearly between the template grid points (in ln r_ISCO for
Kerr, in chi for the black shell; note the jump of the black shell's inner edge at chi_2 = 0.8822 between grid rows).
Templates: ../raytracing/results/disk/templates_{kerr,shell}.npz (make_templates.py); thdisk:
../tidal_ads/results/disk/templates_thermal.npz (tidal_ads/raytracing/make_templates_thermal.py). The thermal disk ends at the
ISCO at every row (no jump), so thdisk interpolates between rows in ln r_ISCO of each row (stored as r_in), like krdisk.
spectrum(...) is the pure-numpy model (photons cm^-2 s^-1 per energy bin), usable without XSPEC."""
import os, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.join(HERE, '..', 'raytracing', 'results', 'disk')
TDIR_THERMAL = os.path.join(HERE, '..', 'tidal_ads', 'results', 'disk')
G, C, MSUN, SIG, KPC, H, KEV, KB = 6.674e-8, 2.998e10, 1.989e33, 5.670e-5, 3.086e21, 6.626e-27, 1.602e-9, 1.380649e-16
_T = {}


def table(model):
    if model not in _T:
        z = np.load(os.path.join(TDIR_THERMAL if model == 'thermal' else TDIR, f"templates_{model}.npz"))
        _T[model] = {k: z[k] for k in z.files}
    return _T[model]


def _isco(a):
    z1 = 1 + (1 - a**2)**(1 / 3) * ((1 + a)**(1 / 3) + (1 - a)**(1 / 3)); z2 = np.sqrt(3 * a**2 + z1**2)
    return 3 + z2 - np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


def _weights(grid, v, coord=lambda x: x):
    """linear interpolation weights [(index, weight), ...] of v on grid, in the coordinate coord (any monotonic order:
    ln r_ISCO decreases with spin)"""
    u = np.array([coord(x) for x in grid]); x = coord(v)
    if len(u) == 1:
        return [(0, 1.0)]
    o = np.argsort(u); us = u[o]
    k = int(np.clip(np.searchsorted(us, x) - 1, 0, len(us) - 2)); w = float(np.clip((x - us[k]) / (us[k + 1] - us[k]), 0, 1))
    return [(int(o[k]), 1 - w), (int(o[k + 1]), w)]


CHI_2 = 0.8822      # black shell: the disk's inner edge jumps from the ISCO to the surface here (Sec. "Innermost stable ...")


def template(model, spin, inc, limb):
    """interpolated template. Black shell: never across the jump at chi_2 -- below it only rows whose disk ends at the ISCO,
    above it only rows whose disk reaches the surface (clipped to the nearest such row), so that the model is always a disk of
    one kind and the spectrum is discontinuous at chi_2, as the physics is (an unfed inner band is assumed; see the docs)"""
    T = table(model); S = T['S_limb' if limb else 'S_iso']
    if model == 'kerr':
        ws = _weights(T['spins'], spin, lambda a: np.log(_isco(min(a, 0.99999))))
    elif model == 'thermal':                 # every row ends at the ISCO: interpolate in ln r_ISCO of the rows (as krdisk)
        if 'r_in' in T and np.all(np.isfinite(T['r_in'])):
            u = np.log(T['r_in']); x = float(np.interp(spin, T['spins'], u))
            ws = _weights(list(u), x)
        else:
            ws = _weights(T['spins'], spin)
    else:
        side = np.array([s >= CHI_2 for s in T['spins']])
        if 'edge' in T and len(T['edge']) == len(T['spins']) and all(e in ('isco', 'surface') for e in T['edge']):
            side = np.array([e == 'surface' for e in T['edge']])
        keep = np.where(side == (spin >= CHI_2))[0]
        if len(keep) == 0:
            keep = np.arange(len(T['spins']))
        sub = [T['spins'][k] for k in keep]
        ws = [(int(keep[i]), w) for i, w in _weights(sub, spin)]
    wi = _weights(T['incs'], inc)
    lnS = sum(a * b * np.log(np.maximum(S[i, j], 1e-300)) for i, a in ws for j, b in wi)
    return T['eps'], np.exp(lnS)


def spectrum(engs, model, spin, inc, M, Mdd, Dkpc, fcol, limb, norm=1.0):
    """photon flux per bin [ph cm^-2 s^-1] on the bin edges engs [keV]"""
    eps, S = template(model, spin, inc, bool(limb))
    rg = G * M * MSUN / C**2; D = Dkpc * KPC; mdot = Mdd * 1e18
    kT0 = KB * (mdot * C**2 / (SIG * rg**2))**0.25
    pref = (rg / D)**2 * 2 / fcol * kT0**3 / (H**3 * C**2)                       # cm^-2 s^-1
    e = np.asarray(engs, float) * KEV / (fcol * kT0)                              # bin edges in eps
    # photons per bin = pref * int S(eps)/eps d eps  (log-log interpolation of S, trapezoid on a fine sub-grid)
    le, lS = np.log(eps), np.log(np.maximum(S, 1e-300))
    out = np.zeros(len(e) - 1)
    for k in range(len(e) - 1):
        x = np.geomspace(max(e[k], 1e-12), e[k + 1], 9)
        y = np.exp(np.interp(np.log(x), le, lS, left=-700, right=-700)) / x
        out[k] = np.trapezoid(y, x)
    return norm * pref * out


def register():
    """add 'bsdisk' and 'krdisk' to PyXspec"""
    import xspec
    pars = ("i deg 30 0 0 85 85 -1", "Mbh Msun 10 1 1 100 100 -1", "Mdd 1e18g/s 1 1e-4 1e-4 1e4 1e4 0.01",
            "Dbh kpc 10 0.01 0.01 1e4 1e4 -1", "hd \" \" 1.7 1 1 3 3 -1", "lflag \" \" 0 0 0 1 1 -1")
    have = [m for m in ('shell', 'kerr') if os.path.exists(os.path.join(TDIR, f"templates_{m}.npz"))]
    if os.path.exists(os.path.join(TDIR_THERMAL, "templates_thermal.npz")):
        have.append('thermal')
    if 'shell' in have:
        Ts = table('shell')
        def bsdisk(engs, p, flux): flux[:] = spectrum(engs, 'shell', p[0], p[1], p[2], p[3], p[4], p[5], p[6] > 0.5)
        xspec.AllModels.addPyMod(bsdisk, (f"chi \" \" 0.9 {Ts['spins'].min()} {Ts['spins'].min()} {Ts['spins'].max()} "
                                          f"{Ts['spins'].max()} 0.001",) + pars, 'add')
    if 'kerr' in have:
        Tk = table('kerr')
        def krdisk(engs, p, flux): flux[:] = spectrum(engs, 'kerr', p[0], p[1], p[2], p[3], p[4], p[5], p[6] > 0.5)
        xspec.AllModels.addPyMod(krdisk, (f"a \" \" 0.9 {Tk['spins'].min()} {Tk['spins'].min()} {Tk['spins'].max()} "
                                          f"{Tk['spins'].max()} 0.001",) + pars, 'add')
    if 'thermal' in have:
        Tt = table('thermal')
        def thdisk(engs, p, flux): flux[:] = spectrum(engs, 'thermal', p[0], p[1], p[2], p[3], p[4], p[5], p[6] > 0.5)
        xspec.AllModels.addPyMod(thdisk, (f"chi \" \" 0.9 {Tt['spins'].min()} {Tt['spins'].min()} {Tt['spins'].max()} "
                                          f"{Tt['spins'].max()} 0.001",) + pars, 'add')
    return have
