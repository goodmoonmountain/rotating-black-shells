"""Check the PyXspec models of bsdisk.py inside XSPEC (henv environment), after make_templates.py:
    python3 test_bsdisk.py
krdisk (our Kerr) against kerrbb (rflag = 0) for Cyg X-1-like parameters at the template spins and inclinations, with
isotropic emission (lflag = 0) and limb darkening (lflag = 1); then bsdisk evaluated at its maximum spin. Expected:
krdisk/kerrbb within ~2% from 0.5 to 5 keV (a few per cent low in the far Wien tail)."""
import numpy as np, xspec, bsdisk
from check_xspec import eta_kerr
print("models added:", bsdisk.register())
xspec.Xset.chatter = 5
xspec.AllData.dummyrsp(0.3, 20.0, 400, "log")
M, D, fcol = 21.2, 2.22, 1.7
Tk = bsdisk.table('kerr')
for a in Tk['spins'][::max(1, len(Tk['spins']) // 4)]:
    for inc in Tk['incs']:
        mdd = 0.03 * 1.26e38 * M / (eta_kerr(a) * (2.998e10)**2) / 1e18
        for lf in (0, 1):
            k = xspec.Model("kerrbb"); k.setPars({1: 0.0, 2: a, 3: inc, 4: M, 5: mdd, 6: D, 7: fcol, 8: 0, 9: lf, 10: 1.0})
            vk = np.array(k.values(0)); e = np.array(k.energies(0)); ec = np.sqrt(e[1:] * e[:-1])
            o = xspec.Model("krdisk"); o.setPars({1: a, 2: inc, 3: M, 4: mdd, 5: D, 6: fcol, 7: lf, 8: 1.0})
            vo = np.array(o.values(0))
            print(f"a = {a:6.4f}, i = {inc:4.1f}, lflag = {lf}: krdisk/kerrbb at 0.5, 1, 2, 5, 10 keV: "
                  + " ".join(f"{np.interp(x, ec, vo / vk):.3f}" for x in (0.5, 1, 2, 5, 10)))
if 'shell' in bsdisk.register.__code__.co_consts or True:
    try:
        Ts = bsdisk.table('shell'); b = xspec.Model("bsdisk")
        b.setPars({1: Ts['spins'].max(), 2: Ts['incs'][0], 3: M, 4: 0.1, 5: D, 6: fcol, 7: 0, 8: 1.0})
        v = np.array(b.values(0)); print("bsdisk evaluates:", np.isfinite(v).all(), "total photons", v.sum())
    except FileNotFoundError:
        print("no black-shell templates yet")
