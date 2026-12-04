"""Fig. 1 of the gravitational paper: a 3D version of the chi = 0.7 panel in the top row of the paper's Fig. shape.

One body cut by a plane through the spin axis. On one side the Kerr black hole (horizon black), on the other the rotating
black shell (blue) of the same mass and angular momentum, each inside its ergoregion (pink, translucent). The chart is the
one of the paper figure: x = sqrt(r^2+a^2) sin(theta), z = r cos(theta) in Boyer-Lindquist coordinates of Kerr (the shell is
mapped through its Weyl coordinates), rotated about the spin axis. Where the two halves meet, the cut shows the shell's AdS
interior (light blue) reaching outside the horizon.

Overlays (schematic, as in the paper's Fig. 1): the matter on the shell as streaks along circles of latitude, all of the same
angular length because the matter rotates rigidly; dashed arcs in the equatorial plane for the dragging of frames, their
length and darkness following omega(r) of Kerr on both sides (the shell's own omega(r) from the 56x32 exterior differs from
Kerr's by 1.3% at the shell and by less than 0.3% at the arcs); the sense of rotation as an arrow about the spin axis.

Curves: tidal_ads/figures/electromagnetic/shape_data.csv (the data of the paper figure); nothing is recomputed here.
The picture is ray-marched per pixel (orthographic), with labels and the spin axis as vector overlays.

    source ~/.venvs/blackshell/bin/activate && python3 gw/figures/fig1_halves.py [--az 25] [--el 16]

Writes fig1_halves.{pdf,png} and fig1_halves_data.{csv,md} next to this file (--tag adds a suffix to the names)."""
import argparse, csv, os
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
ap = argparse.ArgumentParser()
ap.add_argument('--chi', type=float, default=0.7)
ap.add_argument('--az', type=float, default=-18.0, help='camera azimuth from the cutting plane (deg; >0 towards the shell side)')
ap.add_argument('--el', type=float, default=16.0, help='camera elevation (deg)')
ap.add_argument('--px', type=int, default=1020, help='width of the picture in pixels (3.4 in at 300 dpi)')
ap.add_argument('--ss', type=int, default=3, help='supersampling factor')
ap.add_argument('--tag', default='')
ap.add_argument('--nolabels', action='store_true')
A = ap.parse_args()
CHI = A.chi

# ---------------------------------------------------------------- curves of the paper figure, as polar curves d(alpha)
rows = [r for r in csv.DictReader(open(os.path.join(REPO, 'tidal_ads', 'figures', 'electromagnetic', 'shape_data.csv')))
        if abs(float(r['chi']) - CHI) < 1e-9]
assert rows, f'no curves at chi = {CHI} in shape_data.csv'


def curve(name):
    """(alpha, d) of a curve: latitude angle in the chart and distance from the centre, sorted from equator to pole"""
    r = np.array([float(q['r_BL_over_M']) for q in rows if q['curve'] == name])
    th = np.radians([float(q['theta_deg']) for q in rows if q['curve'] == name])
    X = np.sqrt(r**2 + CHI**2) * np.sin(th); z = r * np.cos(th)
    al = np.arctan2(z, X); k = np.argsort(al)
    return al[k], np.hypot(X, z)[k]


AL = np.linspace(0, np.pi / 2, 721)
aS, dS = curve('black shell shell'); aE, dE = curve('black shell shell ergosurface')
D = dict(S=np.interp(AL, aS, dS))
D['Es'] = np.where(AL <= aE.max(), np.interp(AL, aE, dE), D['S'])         # outside the band the ergosurface is the shell
th = np.linspace(np.pi / 2, 0, 2001)                                      # Kerr in closed form (the csv has 46 points)
for key, r in (('H', np.full_like(th, 1 + np.sqrt(1 - CHI**2))), ('Ek', 1 + np.sqrt(1 - CHI**2 * np.cos(th)**2))):
    X = np.sqrt(r**2 + CHI**2) * np.sin(th); z = r * np.cos(th)
    D[key] = np.interp(AL, np.arctan2(z, X), np.hypot(X, z))
D['Es'] = np.maximum(D['Es'], D['S'])
DP = {k: np.gradient(v, AL) for k, v in D.items()}

# ---------------------------------------------------------------- camera (orthographic)
az, el = np.radians(A.az), np.radians(A.el)
V = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])      # from the centre to the camera
RT = np.array([np.cos(az), np.sin(az), 0.0]); UP = np.cross(V, RT)
HW, HH, LD = 3.95, 2.95, 2.6          # half width, half height of the view (room for the dragging arcs); half depth marched
NS = 900; DS = 2 * LD / NS
W = A.px * A.ss; H = A.ss * int(round(A.px * HH / HW))
LIGHT = np.array([-0.45, -0.55, 0.70]); LIGHT /= np.linalg.norm(LIGHT)
HALF = (LIGHT + V) / np.linalg.norm(LIGHT + V)


def hexrgb(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255


DARKBLUE = '#0b2f66'                  # the shell (darker than plotstyle's BLUE, so the white streaks stand out)
BLUE, RED, SHELLFILL, HORIZON = map(hexrgb, (DARKBLUE, '#cc4778', '#bcd6ea', '#1a1a1a'))


def fields(p):
    """f_k = |p| - d_k(alpha) for the four surfaces (negative inside), and x"""
    R = np.hypot(p[:, 0], p[:, 1]); rho = np.hypot(R, p[:, 2]); al = np.arctan2(np.abs(p[:, 2]), R)
    return {k: rho - np.interp(al, AL, D[k]) for k in D}, p[:, 0]


def solid(p):
    f, x = fields(p); return ((x < 0) & (f['H'] < 0)) | ((x >= 0) & (f['S'] < 0))


def ergo(p):
    f, x = fields(p); return ((x < 0) & (f['Ek'] < 0) & (f['H'] >= 0)) | ((x >= 0) & (f['Es'] < 0) & (f['S'] >= 0))


def normal(p, key):
    R = np.hypot(p[:, 0], p[:, 1]) + 1e-12; rho = np.hypot(R, p[:, 2]); sg = np.sign(p[:, 2]); al = np.arctan2(np.abs(p[:, 2]), R)
    dp = np.interp(al, AL, DP[key])
    # grad(rho - d(alpha)), alpha = atan2(|z|, R): grad alpha = (-|z| Rhat + R sgn(z) zhat) / rho^2
    gR = R / rho + dp * np.abs(p[:, 2]) / rho**2; gz = p[:, 2] / rho - dp * R * sg / rho**2
    n = np.stack([gR * p[:, 0] / R, gR * p[:, 1] / R, gz], 1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def bisect(test, o, lo, hi, n=12):
    """refine the first s in (lo, hi) where test turns true"""
    for _ in range(n):
        mid = 0.5 * (lo + hi); t = test(o - mid[:, None] * V); hi = np.where(t, mid, hi); lo = np.where(t, lo, mid)
    return hi


def render_rows(j0, j1):
    rng = np.random.default_rng(j0)
    u = (np.arange(W) + 0.5) / W * 2 * HW - HW; w = HH - (np.arange(j0, j1) + 0.5) / H * 2 * HH
    uu, ww = np.meshgrid(u, w); uu = uu.ravel(); ww = ww.ravel(); n = uu.size
    o = uu[:, None] * RT + ww[:, None] * UP + LD * V                      # p(s) = o - s V
    jit = rng.random(n) * DS
    shit = np.full(n, np.nan); sergo = np.full(n, np.nan); Lerg = np.zeros(n); live = np.hypot(uu, ww) < 2.35
    for i in range(NS):
        idx = np.flatnonzero(live)
        if not idx.size: break
        s = i * DS + jit[idx]; p = o[idx] - s[:, None] * V
        f, x = fields(p)
        sol = ((x < 0) & (f['H'] < 0)) | ((x >= 0) & (f['S'] < 0))
        erg = ~sol & (((x < 0) & (f['Ek'] < 0)) | ((x >= 0) & (f['Es'] < 0)))
        Lerg[idx[erg]] += DS
        new = erg & np.isnan(sergo[idx]); sergo[idx[new]] = s[new]
        shit[idx[sol]] = s[sol]; live[idx[sol]] = False
    rgb = np.ones((n, 3)); depth = np.full(n, np.inf); cutface = np.zeros(n, bool)
    # ---- opaque bodies
    k = np.flatnonzero(~np.isnan(shit))
    if k.size:
        sh = bisect(solid, o[k], np.maximum(shit[k] - DS, 0), shit[k]); p = o[k] - sh[:, None] * V; depth[k] = sh
        f, x = fields(p); col = np.zeros((k.size, 3))
        onH = (x < 0) & (np.abs(f['H']) < 6e-3); onS = (x >= 0) & (np.abs(f['S']) < 6e-3); face = ~(onH | onS)
        for m, key, base, amb, dif, spec in ((onH, 'H', HORIZON, 0.75, 0.8, 0.12), (onS, 'S', BLUE, 0.62, 0.55, 0.20)):
            if m.any():
                nn = normal(p[m], key); lam = np.clip(nn @ LIGHT, 0, 1); sp = np.clip(nn @ HALF, 0, 1)**90
                col[m] = np.clip(base * (amb + dif * lam)[:, None] + spec * sp[:, None], 0, 1)
        if face.any():                                                   # the cut: what the plane x = 0 shows
            fS, fH = f['S'][face], f['H'][face]
            c = np.where((fH < 0)[:, None] & (fS >= 0)[:, None], HORIZON, SHELLFILL)   # horizon beyond the shell: none at 0.7
            c = np.where(((fS > -0.035) & (fS < 0))[:, None], BLUE * 0.85, c)             # the brane, seen in section
            c = np.where((fH < 0)[:, None] & (V[0] > 0), HORIZON, c)                      # from the shell's side the face is Kerr's
            col[face] = c; cutface[k[face]] = (fS < 0) & ~((fH < 0) & (V[0] > 0))     # the shell's section
        rgb[k] = col
    # ---- ergoregion: translucent volume, a brighter rim at its surface, and its section on the cutting plane
    a_vol = 1 - np.exp(-Lerg / 10.0)
    a_rim = np.zeros(n); k = np.flatnonzero(~np.isnan(sergo))
    if k.size:
        se = bisect(ergo, o[k], np.maximum(sergo[k] - DS, 0), sergo[k]); p = o[k] - se[:, None] * V
        f, x = fields(p)
        for sgn, key in ((-1, 'Ek'), (1, 'Es')):
            m = (sgn * x >= 0) & (np.abs(f[key]) < 6e-3)
            if m.any():
                nn = normal(p[m], key); a_rim[k[m]] = (0.05 + 0.60 * (1 - np.abs(nn @ V))**3) * np.clip(Lerg[k[m]] / (0.30 if sgn < 0 else 0.04), 0, 1)   # fades where the layer thins
    a_pl = np.zeros(n)
    if abs(V[0]) > 1e-6:
        s0 = o[:, 0] / V[0]; q = o - s0[:, None] * V; f, _ = fields(q)
        inreg = ((f['Ek'] < 0) & (f['H'] >= 0)) | ((f['Es'] < 0) & (f['S'] >= 0))
        a_pl = np.where(inreg & (s0 > 0) & (s0 < np.where(np.isfinite(depth), depth, 1e9) + 1e-3), 0.20, 0.0)
    a = 1 - (1 - a_vol) * (1 - a_rim) * (1 - a_pl)
    a[cutface] = 0                        # no pink over the section of the shell: the AdS interior stays plain
    rgb = rgb * (1 - a[:, None]) + RED * a[:, None]
    return j0, rgb.reshape(j1 - j0, W, 3), depth.reshape(j1 - j0, W)


if __name__ == '__main__':
    cuts = np.linspace(0, H, 49).astype(int)
    with Pool(6) as pool: parts = pool.starmap(render_rows, list(zip(cuts[:-1], cuts[1:])))
    parts.sort(key=lambda t: t[0]); img = np.concatenate([t[1] for t in parts]); dep = np.concatenate([t[2] for t in parts])
    img = img.reshape(H // A.ss, A.ss, W // A.ss, A.ss, 3).mean((1, 3))

    import sys
    sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
    import plotstyle as S
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    S.setup()
    fig = plt.figure(figsize=(S.COL, S.COL * HH / HW)); ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, extent=(-HW, HW, -HH, HH), interpolation='lanczos'); ax.set_axis_off()

    def proj(P): P = np.atleast_2d(P); return P @ RT, P @ UP, LD - P @ V       # screen u, w and depth s

    def visible(P):
        u, w, s = proj(P); i = np.clip(((HH - w) / (2 * HH) * H).astype(int), 0, H - 1); j = np.clip(((u + HW) / (2 * HW) * W).astype(int), 0, W - 1)
        return s < dep[i, j] - 0.02

    from matplotlib.collections import LineCollection
    import matplotlib.colors as mc
    GREY = np.array(mc.to_rgb(S.INK2))

    def polyline(P, col, lw, al, z, eps=0.02):
        """tapered polyline: per-segment width lw and opacity al, hidden behind the bodies"""
        u, w, s = proj(P); i = np.clip(((HH - w) / (2 * HH) * H).astype(int), 0, H - 1); j = np.clip(((u + HW) / (2 * HW) * W).astype(int), 0, W - 1)
        vis = s < dep[i, j] + eps; ok = vis[1:] & vis[:-1] & (np.broadcast_to(al, (len(u) - 1,)) > 0)
        seg = np.stack([np.c_[u[:-1], w[:-1]], np.c_[u[1:], w[1:]]], 1)[ok]
        rgba = np.c_[np.tile(col, (ok.sum(), 1)), np.broadcast_to(al, (len(u) - 1,))[ok]]
        ax.add_collection(LineCollection(seg, colors=rgba, linewidths=np.broadcast_to(lw, (len(u) - 1,))[ok], capstyle='round', zorder=z))

    # ---- spin axis: dashed where it is outside the bodies
    zz = np.linspace(-2.75, 2.95, 1200); P = np.stack([0 * zz, 0 * zz, zz], 1); u, w, _ = proj(P); vis = visible(P) & (np.abs(w) < HH)
    w_ = np.where(vis, w, np.nan); ax.plot(u, w_, color=S.INK2, lw=0.6, ls=(0, (3, 2.2)), zorder=3)

    # ---- the matter on the shell: streaks along circles of latitude, bright head in the sense of rotation (increasing phi).
    # Rigid rotation: every streak spans the same angle.
    rng = np.random.default_rng(3); NST = 950; kk = np.arange(NST) + 0.5
    zf = np.clip(1 - 2 * kk / NST + rng.normal(scale=0.5 / np.sqrt(NST), size=NST), -1, 1); lat = np.arcsin(zf)
    phf = np.pi * (1 + 5**0.5) * kk + rng.normal(scale=0.08, size=NST)
    dph = 0.42 * (1 + 0.15 * rng.uniform(-1, 1, NST)); rad = 1.004 * np.interp(np.abs(lat), AL, D['S'])
    tt = np.linspace(0, 1, 23); ph = phf[:, None] - dph[:, None] * (1 - tt[None])
    P = np.stack([rad[:, None] * np.cos(lat)[:, None] * np.cos(ph), rad[:, None] * np.cos(lat)[:, None] * np.sin(ph),
                  np.broadcast_to((rad * np.sin(lat))[:, None], ph.shape)], -1)
    u, w, sd = proj(P.reshape(-1, 3)); i = np.clip(((HH - w) / (2 * HH) * H).astype(int), 0, H - 1); j = np.clip(((u + HW) / (2 * HW) * W).astype(int), 0, W - 1)
    vis = ((sd < dep[i, j] + 0.03) & np.isfinite(dep[i, j]) & (P.reshape(-1, 3)[:, 0] > 0.012)).reshape(ph.shape); u = u.reshape(ph.shape); w = w.reshape(ph.shape)
    ok = vis[:, 1:] & vis[:, :-1] & (np.abs(lat) < np.radians(80))[:, None]
    seg = np.stack([np.stack([u[:, :-1], w[:, :-1]], -1), np.stack([u[:, 1:], w[:, 1:]], -1)], 2)[ok]
    tm = np.broadcast_to(0.5 * (tt[1:] + tt[:-1]), ok.shape); sb = rng.uniform(0.55, 1.0, NST)[:, None]
    al = ((tm**1.3) * sb)[ok]; lw = (0.25 + 0.75 * tm)[ok]
    for fw, fa in ((1.0, 0.85),):
        ax.add_collection(LineCollection(seg, colors=np.c_[np.tile([0.90, 0.95, 1.0], (len(seg), 1)), np.clip(al * fa, 0, 1)],
                                         linewidths=0.7 * lw * fw, capstyle='round', zorder=4))

    # ---- dragging of frames: dashed arcs in the equatorial plane, longer and darker where omega(r) is larger
    def omega(x):                                         # Kerr, equatorial, at chart radius x = sqrt(r^2 + a^2)
        r = np.sqrt(x**2 - CHI**2); return 2 * CHI * r / ((r**2 + CHI**2)**2 - CHI**2 * (r**2 - 2 * r + CHI**2))
    RINGS = (2.50, 2.83, 3.16, 3.49); NARC = 2; ARCS = []       # one family of arcs on each side
    for ir, x0 in enumerate(RINGS):
        q = omega(x0) / omega(RINGS[0]); dphi = (0.45 + 0.55 * q) * 1.5
        for jA in range(NARC):
            t = np.linspace(0, 1, 91); phis = 2 * np.pi * jA / NARC + 0.10 * ir + az - 0.5 * dphi + 0.05 + dphi * t; tmid = 0.5 * (t[1:] + t[:-1])
            on = (np.arange(90) % 8) < 5
            P = np.c_[x0 * np.cos(phis), x0 * np.sin(phis), 0 * t]; u, w, _ = proj(P)
            i = np.clip(((HH - w) / (2 * HH) * H).astype(int), 0, H - 1); j = np.clip(((u + HW) / (2 * HW) * W).astype(int), 0, W - 1)
            clear = ~np.isfinite(dep[i, j]) & (np.hypot(u / 2.20, w / 1.95) > 1)      # not across the bodies or their ergoregions
            on = on & clear[1:] & clear[:-1]
            polyline(P, GREY, 0.3 + 0.9 * tmid, np.where(on, (0.30 + 0.70 * q) * tmid**1.1, 0), 2.5)
            ARCS.append((x0, phis[-1], q))

    # ---- sense of rotation: an arrow about the spin axis, passing in front of it
    zr, rr0, gap = 2.42, 0.36, np.radians(15)
    phis = np.linspace(az + np.pi / 2 + gap, az + 5 * np.pi / 2 - gap, 200)     # camera at phi = az - pi/2; gap at the back
    P = np.c_[rr0 * np.cos(phis), rr0 * np.sin(phis), np.full_like(phis, zr)]; u, w, _ = proj(P)
    front = np.cos(phis - (az - np.pi / 2)) > 0.35
    ax.plot(u[front], w[front], color='white', lw=3.6, zorder=5, solid_capstyle='butt')
    ax.plot(u, w, color=S.INK2, lw=0.9, zorder=6, solid_capstyle='round')
    ax.annotate('', xy=(u[-1], w[-1]), xytext=(u[-7], w[-7]), zorder=7,
                arrowprops=dict(arrowstyle='-|>,head_length=0.5,head_width=0.25', color=S.INK2, lw=0.9, shrinkA=0, shrinkB=0))
    ax.set_xlim(-HW, HW); ax.set_ylim(-HH, HH)
    if not A.nolabels:
        kw = dict(fontsize=8, va='bottom')
        ax.text(-HW + 0.12, -HH + 0.10, 'Kerr black hole', color=S.INK, ha='left', **kw)
        ax.text(HW - 0.12, -HH + 0.10, 'black shell', color=DARKBLUE, ha='right', **kw)
        ax.text(HW - 0.12, HH - 0.10, rf'$\chi={CHI:g}$', color=S.INK, ha='right', va='top', fontsize=8)
        ax.text(0.50, zr * np.cos(el) + 0.02, r'$\Omega$', color=S.INK2, ha='left', va='center', fontsize=8)
        if abs(A.az + 18) < 1e-6 and abs(A.el - 16) < 1e-6 and abs(CHI - 0.7) < 1e-6:      # leaders placed for the default view
            lk = dict(lw=0.5, solid_capstyle='round')
            ax.text(-2.55, 2.02, 'ergoregion', color=S.RED, ha='center', fontsize=7, va='bottom')
            ax.plot([-2.45, -1.68], [1.98, 0.97], color=S.RED, **lk)
            ax.text(0.62, -2.52, 'AdS interior', color=DARKBLUE, ha='left', fontsize=7, va='center')
            ax.plot([0.58, 0.30], [-2.42, -1.80], color=DARKBLUE, **lk)
            ax.text(2.45, 2.02, 'rotating matter', color=DARKBLUE, ha='center', fontsize=7, va='bottom')
            ax.plot([2.25, 1.35], [1.98, 1.05], color=DARKBLUE, **lk)
            ax.text(HW - 0.12, -1.05, 'frame dragging', color=S.INK2, ha='right', fontsize=7, va='top')
    base = os.path.join(HERE, 'fig1_halves' + A.tag)
    fig.savefig(base + '.pdf', dpi=600); fig.savefig(base + '.png', dpi=300)

    # ---------------------------------------------------------------- companion data
    with open(base + '_data.csv', 'w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(['latitude_deg', 'kerr_horizon', 'kerr_ergosurface', 'black_shell', 'black_shell_ergosurface'])
        for i in range(0, len(AL), 8): wr.writerow([f'{np.degrees(AL[i]):.2f}'] + [f'{D[k][i]:.5f}' for k in ('H', 'Ek', 'S', 'Es')])
    with open(base + '_data.md', 'w') as fh:
        fh.write(f"# Data of {os.path.basename(base)}.pdf (gravitational paper, Fig. 1)\n\n"
                 f"Produced by `gw/figures/fig1_halves.py --az {A.az:g} --el {A.el:g}` at chi = {CHI:g}. The surfaces are "
                 "the curves of the paper's Fig. shape (`tidal_ads/figures/electromagnetic/shape_data.csv`) rotated about the spin axis, in "
                 "the chart x = sqrt(r^2+a^2) sin(theta), z = r cos(theta) (Boyer-Lindquist coordinates of Kerr, units of M). The table "
                 "gives the distance of each surface from the centre against the latitude angle in that chart (0 = equator, 90 = pole); "
                 "where the shell has no ergoregion its ergosurface coincides with the shell. The matter streaks (equal angular length: rigid "
                 "rotation), the frame-dragging arcs (length and darkness follow Kerr's equatorial omega(r) at chart radii x = 2.50, 2.83, "
                 "3.16, 3.49 M) and the rotation arrow are schematic overlays. Every 2 degrees here, every 1 degree in "
                 f"`{os.path.basename(base)}_data.csv`.\n\n| quantity | value |\n|---|---|\n")
        for lab, k in (('Kerr horizon', 'H'), ('Kerr ergosurface', 'Ek'), ('black shell', 'S'), ('black-shell ergosurface', 'Es')):
            fh.write(f"| {lab}: equatorial x/M | {D[k][0]:.4f} |\n| {lab}: polar z/M | {D[k][-1]:.4f} |\n")
        fh.write(f"| latitude where the shell's ergoregion ends (deg) | {np.degrees(aE.max()):.2f} |\n")
        fh.write("\n| latitude (deg) | Kerr horizon | Kerr ergosurface | black shell | black-shell ergosurface |\n|---|---|---|---|---|\n")
        for i in range(0, len(AL), 16): fh.write(f"| {np.degrees(AL[i]):.0f} | " + ' | '.join(f'{D[k][i]:.4f}' for k in ('H', 'Ek', 'S', 'Es')) + ' |\n')
    print('wrote', base + '.{pdf,png}', img.shape)
