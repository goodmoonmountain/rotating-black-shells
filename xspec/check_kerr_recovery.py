"""Fit-level test: does our Kerr disk (krdisk) recover the spin of a kerrbb spectrum seen through the real instruments?
    python3 check_kerr_recovery.py           (henv)
Simulates (fakeit, Poisson noise, the real exposure and response, 1% systematics) tbabs*kerrbb for spins 0.9-0.9999 at kerrbb
grid inclinations (where kerrbb does not interpolate in angle): GRS 1915+105 with RXTE (60 deg, 3-25 keV) and Cyg X-1 with NICER
(25 and 30 deg, 1-10 keV); then fits tbabs*krdisk and tbabs*kerrbb (spin, accretion rate and N_H free) to each and reports the
recovered spins and chi^2 (the goodness-of-fit statistic). Writes results/kerr_recovery.txt."""
import os, numpy as np, xspec, bsdisk
HERE = os.path.dirname(os.path.abspath(__file__))
bsdisk.register(); xspec.Xset.chatter = 0; xspec.Xset.abund = "wilm"; xspec.Fit.query = "yes"; xspec.Fit.nIterations = 200
H = os.path.expanduser('~')
SETUPS = [
    dict(name='GRS1915+105 RXTE', rsp=f'{H}/rxte_grs1915/10408-01-20-00/xp10408012000.rsp', arf=None, expo=4000.0,
         band=(3.0, 25.0), M=12.4, D=8.6, mdd=1.1, nh=6.0, incs=(60,)),
    dict(name='CygX-1 NICER', rsp=f'{H}/nicer_cygx1/6643010101/xti/event_cl/ni6643010101mpu7.rmf',
         arf=f'{H}/nicer_cygx1/6643010101/xti/event_cl/ni6643010101mpu7.arf', expo=4747.0,
         band=(1.0, 10.0), M=21.2, D=2.22, mdd=0.36, nh=0.75, incs=(25, 30)),
]
SPINS = [0.9, 0.95, 0.98, 0.99, 0.998, 0.9999]


def fit(model, p, inc, a0):
    m = xspec.Model(f"tbabs*{model}")
    if model == 'kerrbb':
        m.setPars({2: 0.0, 3: a0, 4: inc, 5: p['M'], 6: p['mdd'], 7: p['D'], 8: 1.7, 9: 0, 10: 0, 11: 1.0})
        disk = m.kerrbb; sp = disk.a
    else:
        m.setPars({2: a0, 3: inc, 4: p['M'], 5: p['mdd'], 6: p['D'], 7: 1.7, 8: 0, 9: 1.0})
        disk = m.krdisk; sp = disk.a
    m.TBabs.nH.values = p['nh']
    for par in disk.parameterNames:
        getattr(disk, par).frozen = True
    sp.frozen = False; disk.Mdd.frozen = False
    sp.values = [a0, 0.001, 0.0, 0.0, 0.9999, 0.9999]
    best = None
    for start in (0.9, 0.98, 0.998):                     # several starting spins: the profile has shallow minima
        sp.values = [start, 0.001, 0.0, 0.0, 0.9999, 0.9999]
        try:
            xspec.Fit.perform()
        except Exception:
            continue
        if best is None or xspec.Fit.statistic < best[1]:
            best = (sp.values[0], xspec.Fit.statistic, xspec.Fit.dof)
    return best


out = []
for p in SETUPS:
    out.append(f"== {p['name']}: band {p['band'][0]}-{p['band'][1]} keV, exposure {p['expo']:.0f} s, 1% systematics; "
               f"truth tbabs*kerrbb (M {p['M']}, D {p['D']}, Mdd {p['mdd']}, f_col 1.7, rflag 0, lflag 0)")
    out.append("   inc  true a  |  krdisk: a, chi^2/dof      |  kerrbb: a, chi^2/dof")
    for inc in p['incs']:
        for a in SPINS:
            xspec.AllData.clear(); xspec.AllModels.clear()
            m = xspec.Model("tbabs*kerrbb"); m.TBabs.nH.values = p['nh']
            m.setPars({2: 0.0, 3: a, 4: inc, 5: p['M'], 6: p['mdd'], 7: p['D'], 8: 1.7, 9: 0, 10: 0, 11: 1.0})
            fs = xspec.FakeitSettings(response=p['rsp'], arf=p['arf'] or "", exposure=p['expo'], fileName="fake_recovery.pha")
            xspec.AllData.fakeit(1, fs, applyStats=True, noWrite=True)
            s = xspec.AllData(1); s.ignore(f"**-{p['band'][0]} {p['band'][1]}-**"); xspec.AllData.ignore("bad")
            xspec.AllModels.systematic = 0.01
            xspec.AllModels.clear()
            rk = fit('krdisk', p, inc, a); xspec.AllModels.clear(); rb = fit('kerrbb', p, inc, a)
            out.append(f"   {inc:>3}  {a:<7g} |  {rk[0]:.4f}, {rk[1]:7.1f}/{rk[2]:<4d}   |  {rb[0]:.4f}, {rb[1]:7.1f}/{rb[2]}")
            print(out[-1], flush=True)
    out.append("")
txt = "\n".join(out); print(txt)
open(os.path.join(HERE, 'results', 'kerr_recovery.txt'), 'w').write(txt + "\n")
