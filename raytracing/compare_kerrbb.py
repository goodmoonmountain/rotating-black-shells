"""Absolute comparison of our ray-traced Kerr thin-disk spectra with XSPEC's kerrbb.
    python3 compare_kerrbb.py [../xspec/kerrbb_grid.npz]     -> results/disk/compare_kerrbb.{txt,png}
For each spin (0, 0.9, 0.998) and inclination (27.5, 47, 60 deg) our spectrum is put in physical units exactly as kerrbb
defines it (M = 21.2 Msun, D = 2.22 kpc, accretion rate for 0.03 L_Edd with the Novikov-Thorne efficiency, f_col = 1.7):
    E F_E = E^2 sum_pixels (A_pix / D^2) g^3 f^-4 B_E(E/g; f T(r_e)) / E,  where g^3 B_E(E/g; T) = 2E^3/(h^3c^2)/(exp(E/gkT)-1),   T = (F_PT Mdot c^2 / (sigma r_g^2))^(1/4),
A_pix the pixel's area on the sky plane (rho drho dphi r_g^2), B_E the Planck intensity, F_PT our Page-Thorne flux per face.
Rays are taken at the pixel centres (8x8 supersampling changes nothing at this resolution, < 0.5%). Our image reaches
60 M on the sky, so the outer disk is missing and the spectrum is low below ~1 keV; compare above that."""
import os, sys, pickle, numpy as np, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); D_ = os.path.join(HERE, 'results', 'disk')
G, C, MSUN, SIG, KPC, H, KEV, KB = 6.674e-8, 2.998e10, 1.989e33, 5.670e-5, 3.086e21, 6.626e-27, 1.602e-9, 1.380649e-16


from disk_spectrum import physical_spectrum, eta_kerr, C   # (moved to disk_spectrum.py; inner + outer image, limb darkening)


if __name__ == '__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'xspec', 'kerrbb_grid.npz')
    K = np.load(f); E = K['E']; lines = []; probe = (1, 2, 3, 5, 8)
    fd = os.path.join(os.path.dirname(f), 'kerrd_grid.npz'); KD = np.load(fd) if os.path.exists(fd) else None
    fig, ax = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
    lines.append("ratio ours / kerrbb at E = " + ", ".join(f"{p} keV" for p in probe) + "  (rflag, lflag of kerrbb); outer disk included if the images have it")
    for i, a in enumerate((0.0, 0.9, 0.998)):
        for j, inc in enumerate((27.5, 47.0, 60.0)):
            p = os.path.join(D_, f"kerr_a{a:.5f}_i{inc:g}_160x96.pkl")
            if not os.path.exists(p):
                lines.append(f"a = {a}, i = {inc:g}: no image {os.path.basename(p)}"); continue
            c = pickle.load(open(p, 'rb')); mdot = 0.03 * 1.26e38 * 21.2 / (eta_kerr(a) * C**2)
            ours = physical_spectrum(c, E, mdot=mdot); A = ax[i, j]
            ours_l = physical_spectrum(c, E, mdot=mdot, limb=True) if 'mu' in c else None
            A.loglog(E, ours, 'k-', lw=2, label='ours')
            if ours_l is not None: A.loglog(E, ours_l, 'k:', lw=1.5, label='ours, limb-darkened')
            for (rf, lf), st in (((0, 0), 'C0--'), ((1, 0), 'C1:'), ((0, 1), 'C2-.')):
                kb = K[f"a{a}_i{inc:g}_r{rf}_l{lf}"]; A.loglog(E, kb, st, label=f'kerrbb r{rf} l{lf}')
                if lf == 1 and ours_l is not None:
                    idx = [np.argmin(abs(E - q)) for q in probe]
                    lines.append(f"a = {a:5}, i = {inc:4g}, (0,1) vs ours limb-darkened: "
                                 + "  ".join(f"{ours_l[k] / kb[k]:.3f}" for k in idx))
                idx = [np.argmin(abs(E - q)) for q in probe]
                lines.append(f"a = {a:5}, i = {inc:4g}, ({rf},{lf}): " + "  ".join(f"{ours[k] / kb[k]:.3f}" for k in idx))
            if KD is not None and a == 0.998:
                kd = np.interp(E, KD['E'], KD[f"i{inc:g}"]); A.loglog(E, kd, 'C3-', lw=1, label='kerrd')
                idx = [np.argmin(abs(E - q)) for q in probe]
                lines.append(f"a = {a:5}, i = {inc:4g}, kerrd: " + "  ".join(f"{ours[k] / kd[k]:.3f}" for k in idx)
                             + "   (kerrbb(0,0)/kerrd: " + "  ".join(f"{K[f'a{a}_i{inc:g}_r0_l0'][k] / kd[k]:.3f}" for k in idx) + ")")
            A.set_ylim(ours.max() * 1e-3, ours.max() * 3); A.set_title(f'a = {a}, i = {inc:g}°', fontsize=9); A.grid(alpha=0.3)
            if (i == 0 and j == 0) or (i == 2 and j == 0): A.legend(fontsize=7)
    for A in ax[-1]: A.set_xlabel('E [keV]')
    for A in ax[:, 0]: A.set_ylabel(r'$E F_E$')
    fig.tight_layout(); fig.savefig(os.path.join(D_, 'compare_kerrbb.png'), dpi=120)
    open(os.path.join(D_, 'compare_kerrbb.txt'), 'w').write("\n".join(lines) + "\n"); print("\n".join(lines))
