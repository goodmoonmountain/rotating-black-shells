"""Source and background regions for a NuSTAR spectrum (used by nustar_reduce.sh; henv, astropy).
    python3 place_regions.py CL_EVT RA DEC SRC_REG BKG_REG [R_SRC_ARCSEC=120 R_BKG_ARCSEC=80]
Source: circle of R_SRC around the brightest point within 1' of (RA, DEC). Background: circle of R_BKG whose centre lies
3-4' from the source and that contains the fewest counts among candidate positions entirely covered by events (so on the
detector), i.e. away from the source's wings and from stray light. Regions are written in sky (physical) pixels."""
import sys, numpy as np
from astropy.io import fits
evt, ra, dec, fsrc, fbkg = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
rs, rb = (float(x) for x in (sys.argv[6:8] if len(sys.argv) >= 8 else (120, 80)))
h = fits.open(evt)['EVENTS']; d = h.data; hd = h.header
ix = [k for k in hd if hd[k] == 'X' and k.startswith('TTYPE')][0][5:]; iy = [k for k in hd if hd[k] == 'Y' and k.startswith('TTYPE')][0][5:]
crpx, crvx, cdx = hd['TCRPX' + ix], hd['TCRVL' + ix], hd['TCDLT' + ix]
crpy, crvy, cdy = hd['TCRPX' + iy], hd['TCRVL' + iy], hd['TCDLT' + iy]
pix = abs(cdx) * 3600.0                                                  # arcsec per sky pixel
# tangent-plane projection of (ra, dec)
r0, d0, r1, d1 = np.radians([crvx, crvy, ra, dec])
cosc = np.sin(d0) * np.sin(d1) + np.cos(d0) * np.cos(d1) * np.cos(r1 - r0)
xi = np.cos(d1) * np.sin(r1 - r0) / cosc; eta = (np.cos(d0) * np.sin(d1) - np.sin(d0) * np.cos(d1) * np.cos(r1 - r0)) / cosc
x0 = crpx + np.degrees(xi) / cdx; y0 = crpy + np.degrees(eta) / cdy
X, Y = d['X'].astype(float), d['Y'].astype(float); ok = (X > 0) & (Y > 0)
X, Y = X[ok], Y[ok]
near = np.hypot(X - x0, Y - y0) < 60 / pix                               # refine on the brightest point within 1'
H, xe, ye = np.histogram2d(X[near], Y[near], bins=40)
i, j = np.unravel_index(np.argmax(H), H.shape); xs, ys = 0.5 * (xe[i] + xe[i + 1]), 0.5 * (ye[j] + ye[j + 1])
best = None
for rad in (180, 210, 240):
    for ang in np.radians(np.arange(0, 360, 15)):
        bx, by = xs + rad / pix * np.cos(ang), ys + rad / pix * np.sin(ang)
        inb = np.hypot(X - bx, Y - by) < rb / pix
        n = inb.sum()
        # require events all around the circle (on the detector): 8 rim points each with an event within 15"
        rim = all(np.any(np.hypot(X - (bx + 0.9 * rb / pix * np.cos(t)), Y - (by + 0.9 * rb / pix * np.sin(t))) < 15 / pix)
                  for t in np.radians(np.arange(0, 360, 45)))
        if rim and (best is None or n < best[0]):
            best = (n, bx, by, rad, np.degrees(ang))
if best is None:
    raise SystemExit("no background position found on the detector")
open(fsrc, 'w').write(f"physical\ncircle({xs:.2f},{ys:.2f},{rs / pix:.2f})\n")
open(fbkg, 'w').write(f"physical\ncircle({best[1]:.2f},{best[2]:.2f},{rb / pix:.2f})\n")
print(f"source at sky ({xs:.1f}, {ys:.1f}) [catalogue ({x0:.1f}, {y0:.1f})], r = {rs}\"; background {best[3]}\" away at "
      f"{best[4]:.0f} deg, r = {rb}\", {best[0]} events (source circle {np.sum(np.hypot(X - xs, Y - ys) < rs / pix)})")
