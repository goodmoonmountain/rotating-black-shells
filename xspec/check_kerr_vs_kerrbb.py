"""Does our ray-traced Kerr disk reproduce XSPEC's kerrbb at the parameters of the real sources?
    python3 check_kerr_vs_kerrbb.py            (henv; needs results/disk/kerr_a*_i{25,30,35,40,60}_160x96.pkl)

kerrbb is a table with inclinations every 5 deg (0, 5, ..., 85) and interpolates LINEARLY in flux between them. Deep in the
Wien tail the spectrum changes exponentially with inclination, so between grid angles kerrbb is too high there (at 27.5 deg,
Cyg X-1 setup, a = 0.99: by 10% at 10 keV, a factor 2 at 25 keV; kerrbb(27.5) = mean of kerrbb(25), kerrbb(30) exactly).
The fair test is therefore at kerrbb's grid angles: our spectrum straight from the ray-traced images (disk_spectrum.py)
against kerrbb (rflag = 0, lflag = 0, eta = 0) for the Cyg X-1 (25, 30 deg), LMC X-1 (35, 40) and GRS 1915+105 (60) setups.
Writes results/kerr_vs_kerrbb.txt."""
import os, sys, glob, pickle, numpy as np, xspec
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'raytracing'))
from disk_spectrum import physical_spectrum
xspec.Xset.chatter = 0
xspec.AllData.dummyrsp(0.3, 40.0, 3000, "log")
DISK = os.path.join(HERE, '..', 'raytracing', 'results', 'disk')
SETUP = {'CygX-1': dict(M=21.2, D=2.22, mdd=0.36, incs=(25, 30)), 'LMCX-1': dict(M=10.91, D=48.1, mdd=1.8, incs=(35, 40)),
         'GRS1915+105': dict(M=12.4, D=8.6, mdd=1.1, incs=(60,))}
E = np.array([1, 2, 3, 5, 8, 10, 15, 20, 25.0])


def kerrbb(a, i, p):
    k = xspec.Model("kerrbb"); k.setPars({1: 0.0, 2: a, 3: i, 4: p['M'], 5: p['mdd'], 6: p['D'], 7: 1.7, 8: 0, 9: 0, 10: 1.0})
    v = np.array(k.values(0)); e = np.array(k.energies(0)); ec = np.sqrt(e[1:] * e[:-1])
    return np.exp(np.interp(np.log(E), np.log(ec), np.log(ec**2 * v / np.diff(e))))             # E F_E


out = []
for src, p in SETUP.items():
    out.append(f"== {src} setup: M = {p['M']}, D = {p['D']} kpc, Mdd = {p['mdd']}e18 g/s, f_col 1.7; ours / kerrbb (E F_E) at E [keV]")
    out.append("   a       i  | " + " ".join(f"{x:>6g}" for x in E))
    for i in p['incs']:
        for f in sorted(glob.glob(os.path.join(DISK, f"kerr_a*_i{i}_160x96.pkl"))):
            c = pickle.load(open(f, 'rb'))
            if 'outer' not in c:
                continue
            a = float(c['meta']['spin'])
            if a < 0.9:
                continue
            ours = physical_spectrum(c, E, M=p['M'], D_kpc=p['D'], mdot=p['mdd'] * 1e18, fcol=1.7)
            out.append(f"  {a:<7g} {i:>3} | " + " ".join(f"{r:6.3f}" for r in ours / kerrbb(a, float(i), p)))
    out.append("")
txt = "\n".join(out); print(txt)
open(os.path.join(HERE, 'results', 'kerr_vs_kerrbb.txt'), 'w').write(__doc__.split('\n\n')[1] + "\n\n" + txt + "\n")
