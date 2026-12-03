"""Electromagnetic paper: alternate Fig. 1 -- copy of docs/figures/physics/make_blackshell_art.py for THIS paper's shell (rigid rotation,
tidal AdS interior). --exact CHI now reads the thermal family: shape X(y), matter speed v_rig and Omega_L from
tidal_ads/figures/data/gas_thermal.pkl (chi = 0.3, 0.9, 0.95), frame dragging from the exterior of
tidal_ads/nonpert/results/prodlayout_thermal_56_32.pkl. The cut faces are coloured by the Weyl curvature of the AdS interior
(bubble/results/bubble_chi*_rot.pkl, as Fig. adsinterior), drawn in the interior's compactified radius 2 rho/pi stretched to the
shell's shape; the matter streaks are tinted by the local temperature of the matter (Tolman: hotter at the equator).
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/make_blackshell_art_thermal.py --light --column \
        --streaks --exact 0.9 --elev 15 --fullslice --wedge 30 --wedgeoff 15 --dasharcs --nst 2500 --arclen 2.3 --clipcut

Original description:
Artistic cutaway illustration of a rotating black shell.

A black shell (brane carrying a gas) with a wedge removed; the cut faces show the AdS interior as a
{7,3} hyperbolic tiling (Poincare disk), whose cells shrink towards the brane. Outside: frame-dragging streaks,
the spin axis and the rotation arrow.

Raster (shell, faces, background) is ray-cast per pixel with supersampling; strings, streaks, axis and labels are
vector overlays depth-tested against the raster's depth buffer.

    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/physics/make_blackshell_art.py [--light] [--nolabels]

--exact CHI draws the content from the 56x32 nonperturbative solution at spin CHI (output name ..._exact): the shell's true
shape in the chart of paper figs. shape and gassphere (x = sqrt(r^2+a^2) sin theta, z = r cos theta, normalised to its
equatorial radius) ray-cast as a surface of revolution r = R(alpha) with its true normals; the matter streaks' lengths follow
the speed of the matter's rest frame relative to the shell, v(alpha); the frame-dragging arcs' brightness and length follow
omega(r)/Omega from the metric. The wall thickness, the AdS tiling and the glow stay schematic.
"""
import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe

ap = argparse.ArgumentParser()
ap.add_argument("--light", action="store_true", help="white background variant")
ap.add_argument("--nolabels", action="store_true")
ap.add_argument("--column", action="store_true", help="larger labels for a single-column (3.4 in) figure")
ap.add_argument("--streaks", action="store_true", help="draw the gas as azimuthal streaks (rotating) instead of particles")
ap.add_argument("--ss", type=int, default=2, help="supersampling factor")
ap.add_argument("--dpi", type=int, default=300)
ap.add_argument("--exact", type=float, default=None, help="draw shape, matter speed and frame dragging from the solution at this spin")
ap.add_argument("--elev", type=float, default=27.0, help="viewing elevation above the equatorial plane (deg)")
ap.add_argument("--wedge", type=float, default=35.0, help="half-width of the cut slice (deg)")
ap.add_argument("--wedgeoff", type=float, default=0.0, help="azimuth of the slice centre relative to the view (deg; >0 = to the right)")
ap.add_argument("--cap", type=float, default=0.0, help="with --fullslice: the cut stops this many degrees short of each pole")
ap.add_argument("--fullslice", action="store_true", help="cut the wedge from pole to pole (two half-disc faces, no floor)")
ap.add_argument("--dasharcs", action="store_true", help="frame-dragging arcs dashed, and kept farther out from the shell")
ap.add_argument("--exactarcs", action="store_true", help="with --exact: frame-dragging arc angle exactly proportional to omega(r)")
ap.add_argument("--nst", type=int, default=1500, help="number of matter streaks (paper Fig. 1 uses 2500)")
ap.add_argument("--arclen", type=float, default=1.0, help="factor on the matter streak length (paper Fig. 1 uses 2.3)")
ap.add_argument("--clipcut", action="store_true", help="matter streaks crossing the cut are sliced at its edge instead of dropped (paper Fig. 1)")
ap.add_argument("--adsrotlabel", default="not rotating", help="third line of the AdS-interior label ('' drops it; the electromagnetic paper Fig. 1)")
ap.add_argument("--matlabel", default="traceless matter\ncarrying entropy", help="label text for the matter (the electromagnetic paper Fig. 1: 'traceless matter')")
ap.add_argument("--tempcmap", default="plain", choices=["plain", "mono", "gold", "orange"], help="streak colour (plain: one tint, length = speed; others: local temperature)")
ap.add_argument("--shellgrade", default="tide", choices=["tide", "temperature"], help="what grades the shell surface")
ap.add_argument("--shellcmap", default="navy", choices=["navy", "viridis", "grey"])
ap.add_argument("--navy", type=lambda c: matplotlib.colors.to_rgb(c), default="#1F3A93", help="pole colour of the navy grading")
ap.add_argument("--vlo", type=float, default=0.0)
ap.add_argument("--vhi", type=float, default=0.5)
ap.add_argument("--glowlayer", type=float, default=0.0, help="0..1: matter drawn as a luminous film whose brightness follows its energy density")
ap.add_argument("--filmop", type=float, default=0.0, help="max opacity of the matter film tint (follows eps)")
ap.add_argument("--filmcol", type=lambda c: matplotlib.colors.to_rgb(c), default="#3C6E9E")
ap.add_argument("--shellheat", type=float, default=1.0, help="strength of the shell surface grading by local temperature (0: off)")
ap.add_argument("--weylchi", type=float, default=None, help="spin of the AdS-interior Weyl map (default: --exact)")
ap.add_argument("--outdir", default=None, help="write the output here instead of next to the script")
ap.add_argument("--rings", action="store_true",
                help="frame dragging as continuous rings with arrowheads (opacity and width ~ omega(r)/Omega with --exact)")
ap.add_argument("--timelapse", type=float, default=None,
                help="with --exact: tracer columns of the matter, released on shell meridians, after the time in which the "
                     "equatorial matter runs this many degrees ahead of the shell")
args = ap.parse_args()
FS = 1.55 if args.column else 1.0

# ---------------------------------------------------------------- exact content from the solution (optional)
from scipy.interpolate import CubicSpline


def _mirror(a, q):                                  # spline in the polar angle, even about both poles
    return CubicSpline(np.r_[-a[::-1], a, 2 * np.pi - a[::-1]], np.r_[q[::-1], q, q[::-1]])


if args.exact is not None:
    import sys, pickle, warnings
    warnings.filterwarnings("ignore")
    _HERE = os.path.dirname(os.path.abspath(__file__)); _REPO = os.path.join(_HERE, "..", "..")
    sys.path.insert(0, os.path.join(_REPO, "raytracing")); sys.path.insert(0, os.path.join(_REPO, "nonperturbative"))
    import jax.numpy as jnp
    from shell_metric import GridExterior
    import glob as _glob
    _rows = pickle.load(open(os.path.join(_HERE, "data", "gas_thermal.pkl"), "rb"))
    for _f in _glob.glob(os.path.join(_HERE, "data", "gas_thermal_art_*.pkl")): _rows += pickle.load(open(_f, "rb"))
    _gr = min(_rows,
              key=lambda r: abs(r["chi"] - args.exact) + (0 if "Xshell" in r else 9))
    _ys = np.asarray(_gr["y"]); _o0 = np.argsort(np.arccos(_ys))
    _th = np.arccos(_ys)[_o0]; _X = np.asarray(_gr["Xshell"])[_o0]; _m = float(_gr["ge_M"]); _chi = float(_gr["chi"])
    _v = np.abs(np.asarray(_gr["v_rig"]))[_o0]; _Ttol = np.asarray(_gr["T_tolman_rel"])[_o0]
    def _chart(x, y):
        rw = np.sqrt(np.clip((x ** 2 - 1) * (1 - y ** 2), 0, None)) / _m; zw = x * y / _m
        sK = np.sqrt(1 - _chi ** 2); Rp = np.hypot(rw, zw + sK); Rm = np.hypot(rw, zw - sK)
        r = 1 + 0.5 * (Rp + Rm); ct = np.clip((Rp - Rm) / (2 * sK), -1, 1)
        return np.sqrt(r ** 2 + _chi ** 2) * np.sqrt(1 - ct ** 2), r * ct
    _xs, _zs = _chart(_X, np.cos(_th))
    _REQ = float(np.interp(np.pi / 2, _th, _xs))
    _al = np.arctan2(_xs, _zs); _o = np.argsort(_al)
    _al, _Rn = _al[_o], np.hypot(_xs, _zs)[_o] / _REQ
    RFUN = _mirror(_al, _Rn)
    VFUN = _mirror(_al, _v[_o]); VEQ = float(VFUN(np.pi / 2))
    TFUN = _mirror(_al, _Ttol[_o])                               # local temperature / its value at the pole
    _Tt = np.asarray(_gr["T"])[_o0]                                  # mass-type tide T on the shell (0 on the equator)
    TIDEFUN = _mirror(_al, np.exp(_Tt - _Tt[np.argmin(np.abs(_th - np.pi / 2))])[_o])   # e^T, normalised to the equator
    RATFUN = _mirror(_al, np.abs(np.asarray(_gr["Omega_L"]) / _gr["Om"])[_o0][_o])
    _row = min(pickle.load(open(os.path.join(_REPO, "tidal_ads", "nonpert", "results", "prodlayout_thermal_56_32.pkl"), "rb")),
               key=lambda r: abs(r["chi"] - _chi))
    _ge = GridExterior.from_row(_row, 56, 32); _X0 = float(_ge.shell_x(jnp.array(0.0)))
    _f = np.linspace(1.0, 8.0, 120)
    _w = np.abs(np.array([float((lambda G: G[0, 3] / G[3, 3])(np.asarray(_ge.metric(jnp.array([0.0, _X0 * q, 0.0, 0.0])))))
                          for q in _f])) / abs(float(_gr["Om"]))
    _rc = np.array([_chart(_X0 * q, 0.0)[0] for q in _f]) / _REQ
    WFUN = lambda r: np.interp(r, _rc, _w)
    # Weyl curvature of the AdS interior (both tides) on (u = 2 rho/pi, Theta), for the cut faces
    sys.path.insert(0, _HERE)
    from adsinterior_fields import load as _bload, evaluate as _beval
    from scipy.interpolate import RegularGridInterpolator
    _bf = {0.3: "0.3000_24_20", 0.7: "0.7000_24_20", 0.9: "0.9000_24_20", 0.95: "0.9500_24_20", 0.9942: "0.9942_28_32"}
    _bk = min(_bf, key=lambda c: abs(c - args.exact if args.weylchi is None else c - args.weylchi))
    _b, _U, _ = _bload(os.path.join(_REPO, "bubble", "results", f"bubble_chi{_bf[_bk]}_rot.pkl"))
    _rho = np.linspace(0.06, np.pi / 2, 90); _tq = np.linspace(0.002, np.pi / 2, 60)
    _C = _beval(_b, _U, _rho, _tq)["C2"] / 24
    WEYL = RegularGridInterpolator((2 * _rho / np.pi, _tq), np.log10(np.clip(_C, 1e-6, None)), bounds_error=False, fill_value=None)
    print(f"Weyl map from bubble_chi{_bf[_bk]}_rot.pkl; T_local eq/pole = {float(TFUN(np.pi / 2)):.3f}")
    print(f"exact chi = {_chi:.3f}: R(pole)/R(eq) = {float(RFUN(0.0)):.3f}, v_eq = {VEQ:.3f} c, omega/Omega at 1.2, 1.5, 2 R_eq:"
          f" {WFUN(1.2):.2f} {WFUN(1.5):.2f} {WFUN(2.0):.2f}")
else:
    RFUN = lambda a: np.ones_like(np.asarray(a, float))
    RFUN.derivative = None
  # label scale; the figure is drawn 7 in wide and shrunk to the column

rng = np.random.default_rng(7)
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"]})

# ---------------------------------------------------------------- camera
U0, U1 = (-1.98, 1.98) if args.column else (-2.32, 2.32)
V0, V1_target = -1.48, (1.88 if args.column else 1.98)  # tight crop around the content
W_IN, DPI, SS = 7.0, args.dpi, args.ss
H_IN = W_IN * (V1_target - V0) / (U1 - U0)
V1 = V0 + (U1 - U0) * H_IN / W_IN
NXf, NYf = int(W_IN * DPI), int(H_IN * DPI)
NX, NY = NXf * SS, NYf * SS

EL, AZ = np.radians(args.elev), np.radians(22.0)
dvec = np.array([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)])  # towards viewer
fwd = -dvec
right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
up = np.cross(right, fwd)
WEDGE = (AZ + np.radians(args.wedgeoff - args.wedge), AZ + np.radians(args.wedgeoff + args.wedge))  # removed azimuth range of the upper (z>0) slice facing us
FACES = (WEDGE[1], WEDGE[0])


def in_wedge(x, y, z=None):
    phi = np.arctan2(y, x)
    w = (phi > WEDGE[0]) & (phi < WEDGE[1])
    if z is None:
        return w
    if args.fullslice:                     # between the polar caps only
        a_ = np.arccos(np.clip(z / np.maximum(np.sqrt(x ** 2 + y ** 2 + z ** 2), 1e-12), -1, 1))
        return w & (a_ > np.radians(args.cap)) & (a_ < np.pi - np.radians(args.cap))
    return w & (z > 0)


def project(P):
    P = np.atleast_2d(P)
    return P @ right, P @ up, 10.0 - P @ dvec  # u, v, ray parameter t (depth)


# ---------------------------------------------------------------- ray casting
u = U0 + (np.arange(NX) + 0.5) / NX * (U1 - U0)
v = V1 - (np.arange(NY) + 0.5) / NY * (V1 - V0)
UU, VV = np.meshgrid(u, v)
O = UU[..., None] * right + VV[..., None] * up + 10.0 * dvec  # ray origins, direction -dvec

tbest = np.full(UU.shape, np.inf)
kind = np.zeros(UU.shape, np.int8)  # 0 bg, 1 shell, 2/3 faces
rho2 = UU ** 2 + VV ** 2
if args.exact is None:
    hit = rho2 < 1.0
    t1 = np.where(hit, 10.0 - np.sqrt(np.clip(1.0 - rho2, 0, None)), np.inf)
else:                                   # surface of revolution r = R(alpha): iterate the sphere intersection on R(alpha)
    Rk = np.full(UU.shape, float(max(RFUN(0.0), RFUN(np.pi / 2))) * 1.02)
    for _ in range(14):
        sk = np.sqrt(np.clip(Rk ** 2 - rho2, 0, None))
        Pk = UU[..., None] * right + VV[..., None] * up + sk[..., None] * dvec
        ak = np.arccos(np.clip(Pk[..., 2] / np.maximum(np.linalg.norm(Pk, axis=-1), 1e-12), -1, 1))
        Rk = RFUN(ak)
    hit = rho2 < Rk ** 2
    t1 = np.where(hit, 10.0 - np.sqrt(np.clip(Rk ** 2 - rho2, 0, None)), np.inf)
P1 = O - t1[..., None] * dvec
ok = hit & ~in_wedge(P1[..., 0], P1[..., 1], P1[..., 2])
tbest[ok] = t1[ok]; kind[ok] = 1

face_s = {}
for k, alpha in enumerate(FACES):
    n = np.array([-np.sin(alpha), np.cos(alpha), 0.0])
    nd = n @ dvec
    t = (O @ n) / nd
    P = O - t[..., None] * dvec
    s = P[..., 0] * np.cos(alpha) + P[..., 1] * np.sin(alpha)
    afc = np.arctan2(np.abs(s), P[..., 2])
    valid = (s >= -0.004) & ((P[..., 2] >= 0) | args.fullslice) & (s ** 2 + P[..., 2] ** 2 <= (1.006 * RFUN(afc)) ** 2) & (t > 0) & (t < tbest)
    if args.fullslice:
        valid &= (afc >= np.radians(args.cap) - 1e-3) & (afc <= np.pi - np.radians(args.cap) + 1e-3)
    tbest[valid] = t[valid]; kind[valid] = 2 + k
    face_s[k] = (s, P[..., 2])

t = (O[..., 2]) / dvec[2]  # equatorial cut face z = 0 inside the wedge
P = O - t[..., None] * dvec
valid = (P[..., 0] ** 2 + P[..., 1] ** 2 <= 1.0) & in_wedge(P[..., 0], P[..., 1]) & (t < tbest) & (not args.fullslice)
tbest[valid] = t[valid]; kind[valid] = 4
face_s[2] = (P[..., 0], P[..., 1])

cone_P = {}
if args.fullslice and args.cap > 0:
    Od = O @ (-dvec); OO = np.sum(O * O, axis=-1); dz_ = -dvec[2]
    for kc, a0 in enumerate((np.radians(args.cap), np.pi - np.radians(args.cap))):
        c2 = np.cos(a0) ** 2
        A = dz_ ** 2 - c2; B = 2 * O[..., 2] * dz_ - 2 * c2 * Od; C = O[..., 2] ** 2 - c2 * OO
        disc = B ** 2 - 4 * A * C; sq = np.sqrt(np.clip(disc, 0, None))
        for tt in ((-B - sq) / (2 * A), (-B + sq) / (2 * A)):
            P = O - tt[..., None] * dvec
            rP = np.linalg.norm(P, axis=-1); phiP = np.arctan2(P[..., 1], P[..., 0])
            ok_ = ((disc >= 0) & (tt > 0) & (tt < tbest) & (np.sign(P[..., 2]) == np.sign(np.cos(a0)))
                   & (phiP > WEDGE[0]) & (phiP < WEDGE[1]) & (rP <= 1.006 * RFUN(np.full(rP.shape, a0))))
            tbest[ok_] = tt[ok_]; kind[ok_] = 5 + kc
            cone_P[kc] = np.where(ok_[..., None], P, cone_P.get(kc, np.zeros_like(P)))

# ---------------------------------------------------------------- palettes
if args.light:
    BG_IN, BG_OUT = np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0])  # pure white: sits seamlessly on the page
    TXT, AXC, STREAK = "#1b1b2b", "#30304a", np.array([0.20, 0.25, 0.55])
    if args.exact is not None:   # frame dragging in neutral grey: blue is the matter colour (it would look like escaping matter)
        STREAK = np.array([0.62, 0.62, 0.65])
else:
    BG_IN, BG_OUT = np.array([0.075, 0.07, 0.13]), np.array([0.012, 0.014, 0.03])
    TXT, AXC, STREAK = "#e9e6f5", "#c9c6e0", np.array([0.70, 0.78, 1.0])

img = np.zeros(UU.shape + (3,))

# background: radial vignette + faint warm halo + stars (dark only)
rr = np.sqrt(rho2)
bgw = np.clip((rr - 0.6) / 2.6, 0, 1) ** 0.8
img[:] = BG_IN * (1 - bgw[..., None]) + BG_OUT * bgw[..., None]
halo = np.exp(-np.clip(rr - 1.0, 0, None) / 0.18) * (rr > 1)
atmo = np.exp(-np.clip(rr - 1.0, 0, None) / 0.022) * (rr > 1)  # gas atmosphere just outside the limb
if args.exact is not None or args.fullslice:     # no glow where the outline belongs to the cut-away slice
    _Ps = (UU[..., None] * right + VV[..., None] * up) / np.maximum(rr, 1e-9)[..., None]
    _cut = in_wedge(_Ps[..., 0], _Ps[..., 1], _Ps[..., 2])
    halo = halo * ~_cut; atmo = atmo * ~_cut
if args.exact is not None:                         # the matter sits on the shell: no atmosphere outside the outline
    halo = 0 * halo; atmo = 0 * atmo
img += (np.array([0.35, 0.28, 0.18]) if not args.light else np.array([-0.05, -0.05, -0.04]))[None, None] * \
    (0.35 * halo)[..., None]
img += (0.45 * atmo)[..., None] * np.array([1.0, 0.78, 0.40])[None, None] * (1 if not args.light else 0)
if args.light:
    img -= (0.30 * atmo)[..., None] * np.array([0.0, 0.25, 0.65])[None, None]
if not args.light:
    nst = 260
    sx, sy = rng.uniform(U0, U1, nst), rng.uniform(V0, V1, nst)
    sb = rng.uniform(0.15, 0.7, nst) ** 2
    for x0, y0, b in zip(sx, sy, sb):
        if x0 ** 2 + y0 ** 2 < 1.3:
            continue
        ix, iy = int((x0 - U0) / (U1 - U0) * NX), int((V1 - y0) / (V1 - V0) * NY)
        sl = (slice(max(iy - 3, 0), iy + 4), slice(max(ix - 3, 0), ix + 4))
        yy, xx = np.mgrid[sl]
        g = np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (0.8 * SS ** 2))
        img[sl] += b * g[..., None] * np.array([0.9, 0.92, 1.0])

# ---- shell: hot string gas, banded along latitude (texture only), limb-brightened
m = kind == 1
P = P1[m]
if args.exact is not None:              # true outward normal of r = R(alpha); P below = that normal (shading), RH = direction
    rP = np.linalg.norm(P, axis=1); RH = P / rP[:, None]
    aP = np.arccos(np.clip(RH[:, 2], -1, 1)); phP = np.arctan2(P[:, 1], P[:, 0])
    ah = np.c_[np.cos(aP) * np.cos(phP), np.cos(aP) * np.sin(phP), -np.sin(aP)]
    Nn = RH - (RFUN(aP, 1) / RFUN(aP))[:, None] * ah; P = Nn / np.linalg.norm(Nn, axis=1)[:, None]
mu = P @ dvec
th = np.arccos(np.clip(P[:, 2], -1, 1))
ph = np.arctan2(P[:, 1], P[:, 0])
noise = np.zeros(len(P))
for i in range(48):
    mm = rng.integers(0, 4)
    ll = rng.uniform(4, 40)
    amp = 1.0 / ll ** 0.55
    noise += amp * np.cos(mm * ph + ll * th + rng.uniform(0, 2 * np.pi) + 0.6 * np.sin(rng.uniform(1, 3) * ph))
for i in range(40):  # fine grain
    kv = rng.normal(size=3); kv *= rng.uniform(25, 70) / np.linalg.norm(kv)
    noise += 0.035 * np.cos(P @ kv + rng.uniform(0, 2 * np.pi))
noise = (noise - noise.mean()) / noise.std()
L = np.array([0.35, -0.55, 0.76]); L /= np.linalg.norm(L)
lam = np.clip(P @ L, 0, 1)
H = L + dvec; H /= np.linalg.norm(H)
spec = np.clip(P @ H, 0, 1) ** 60
fres = (1 - np.clip(mu, 0, 1)) ** 3
soft = np.clip(P @ H, 0, 1) ** 8
shade3 = np.clip(0.5 + 0.5 * (P @ L), 0, 1) ** 1.6  # wrapped diffuse: lit side grey, far side black
shell_rgb = (np.array([0.010, 0.010, 0.014])[None] * (1 + 0.25 * noise[:, None])
             + 0.16 * shade3[:, None] * np.array([0.78, 0.82, 0.95])
             + 0.10 * soft[:, None] * np.array([0.85, 0.88, 1.0])
             + 0.45 * spec[:, None] * np.array([0.95, 0.96, 1.0])
             + (0.20 if not args.light else 0.10) * fres[:, None] * (1 - shade3[:, None]) * np.array([0.55, 0.62, 0.85]))
# the gas as a thin luminous layer: emission ~ path length through it, ~1/mu (capped), so it brightens to the limb
gas_glow = np.clip(0.06 / np.clip(mu, 0.05, 1), 0, 0.6) * (1 + 0.15 * noise)
MATC = np.array(matplotlib.colors.to_rgb("#2962FF"))   # the traceless matter (exact mode): its colour in Fig. stack
GASC = MATC if args.exact is not None else np.array([1.0, 0.80, 0.42])
if args.exact is not None and args.glowlayer > 0:   # the matter as a thin luminous film: brightness ~ its energy density
    _en = np.clip(TFUN(aP) ** 3 / float(TFUN(np.pi / 2)) ** 3, 0, 1)   # eps ~ T^3, 1 at the equator
    gas_glow = gas_glow * (1 - args.glowlayer + args.glowlayer * 3.2 * _en ** 1.2)
shell_rgb = shell_rgb + (0.55 if not args.light else 0.55) * gas_glow[:, None] * GASC
FILM = None
if args.exact is not None and args.filmop > 0:      # matter film as a translucent tint over the whole face, opacity ~ eps
    _en2 = np.clip(TFUN(aP) ** 3 / float(TFUN(np.pi / 2)) ** 3, 0, 1)
    FILM = (args.filmop * _en2 ** 1.2 * (0.65 + 0.35 * shade3))[:, None]
if args.exact is not None and args.shellheat > 0:   # the shell graded by the local temperature of its matter (Tolman):
    if args.shellgrade == 'tide':     # strength of the mass-type tide e^T: 0 on the equator (T = 0) .. 1 at the poles
        heat = np.clip((TIDEFUN(aP) - 1) / (float(TIDEFUN(0.0)) - 1), 0, 1)
    else:
        heat = np.clip((TFUN(aP) - 1) / (float(TFUN(np.pi / 2)) - 1), 0, 1)   # 0 at the cool poles .. 1 at the hot equator
    _hc = matplotlib.colors.LinearSegmentedColormap.from_list(   # black (cool poles) -> charcoal -> slate grey (hot equator)
        'heat', [(0.0, (0.0, 0.0, 0.0)), (0.45, (0.13, 0.14, 0.18)), (1.0, (0.44, 0.47, 0.55))])
    if args.shellcmap == 'navy':      # black (no tide, equator) -> navy blue (strongest tide, poles)
        _hc = matplotlib.colors.LinearSegmentedColormap.from_list('navy', [(0.0, (0.0, 0.0, 0.0)), (1.0, args.navy)])
    if args.shellcmap == 'viridis':   # dark end of viridis: deep purple (no tide) -> blue -> teal (strongest tide)
        _hc = lambda h: matplotlib.colormaps['viridis'](args.vlo + (args.vhi - args.vlo) * h)
    shell_rgb = shell_rgb + args.shellheat * np.array(_hc(heat))[:, :3] * (0.55 + 0.45 * shade3[:, None])
if FILM is not None:
    shell_rgb = shell_rgb * (1 - FILM) + FILM * np.array(args.filmcol)[None]
img[m] = shell_rgb


# ---- AdS faces: {7,3} tiling in the Poincare disk
def fold(x, y, p=7, q=3, nit=70):
    a, b = np.pi / p, np.pi / q
    dd = 1 / np.sqrt(1 - np.sin(a) ** 2 / np.cos(b) ** 2)
    r = dd * np.sin(a) / np.cos(b)
    par = np.zeros(x.shape, np.int8)
    sa, ca = np.sin(a), np.cos(a)
    for _ in range(nit):
        mk = y < 0; y[mk] = -y[mk]; par[mk] ^= 1
        sd = -sa * x + ca * y
        mk = sd > 0; x[mk] += 2 * sd[mk] * sa; y[mk] -= 2 * sd[mk] * ca; par[mk] ^= 1
        dx = x - dd; r2 = dx * dx + y * y
        mk = r2 < r * r
        kk = r * r / r2[mk]; x[mk] = dd + dx[mk] * kk; y[mk] = y[mk] * kk; par[mk] ^= 1
    return x, y, par, dd, r


for k in (0, 1, 2):
    m = kind == 2 + k
    s, z = face_s[k][0][m], face_s[k][1][m]
    ang = np.pi / 2 if k < 2 else 0.0
    wx, wy = s * np.cos(ang) - z * np.sin(ang), s * np.sin(ang) + z * np.cos(ang)
    wr = np.sqrt(s ** 2 + z ** 2)
    shade = (0.92, 0.72, 1.08)[k]
    # smooth AdS: a soft glow, brightest at the centre, deepening towards the wall
    g = np.clip(1 - wr ** 2, 0, None)
    if args.light and args.exact is not None:      # Weyl curvature of the AdS interior: amber (pure AdS) -> magma (curved core)
        al_f = np.arctan2(np.abs(wx if k == 2 else s), np.abs(wy) if k == 2 else z)
        uq = np.clip(wr / RFUN(al_f), 0.04, 1.0); tq = np.where(al_f > np.pi / 2, np.pi - al_f, al_f)
        lc = WEYL(np.c_[uq, tq])                                  # log10(C^2/24)
        tw = np.clip((lc + 5.0) / 5.0, 0, 1)                      # 1e-5 .. 1
        amber = np.array([0.95, 0.80, 0.52]) + 0.18 * g[:, None] ** 1.2 * np.array([1.0, 1.0, 0.95])
        mag = np.array(matplotlib.colormaps["magma_r"](0.08 + 0.80 * tw))[:, :3]
        mix = np.clip(tw * 1.6, 0, 1)[:, None]
        rgb = (amber * (1 - mix) + mag * mix) * ((0.86 + 0.14 * shade) if args.fullslice else (0.93 + 0.07 * shade))
        rgb = np.clip(rgb, 0, 1)
    elif args.light:
        rgb = (np.array([0.60, 0.68, 0.90]) + 0.28 * g[:, None] * np.array([1.0, 0.95, 0.4])) * \
            ((0.74 + 0.26 * shade) if args.fullslice else (0.9 + 0.1 * shade))   # full slice: the two faces visibly differ
    else:
        rgb = (np.array([0.04, 0.06, 0.18]) + 0.30 * g[:, None] ** 1.5 * np.array([0.35, 0.55, 1.0])) * shade
    # the brane: bright rim where the faces meet the shell
    rim = np.clip((wr / RFUN(np.arctan2(np.abs(wx if k == 2 else s), np.abs(wy) if k == 2 else z)) - 0.968) / 0.022, 0, 1)
    rimc = np.array([1.0, 0.435, 0.0]) if args.exact is not None else np.array([1.0, 0.72, 0.30])   # brane #FF6F00 (convention)
    rgb = rgb * (1 - rim[:, None]) + rim[:, None] * rimc
    img[m] = rgb

for kc in (0, 1):
    m = kind == 5 + kc
    if not m.any():
        continue
    P = cone_P[kc][m]; rP = np.linalg.norm(P, axis=1); a0 = np.radians(args.cap) if kc == 0 else np.pi - np.radians(args.cap)
    wr = rP / RFUN(np.full(rP.shape, a0)); g = np.clip(1 - wr ** 2, 0, None)
    if args.light and args.exact is not None:
        rgb = np.clip((np.array([0.95, 0.80, 0.52]) + 0.18 * g[:, None] ** 1.2 * np.array([1.0, 1.0, 0.95])) * 0.80, 0, 1)
    elif args.light:
        rgb = (np.array([0.60, 0.68, 0.90]) + 0.28 * g[:, None] * np.array([1.0, 0.95, 0.4])) * 0.80
    else:
        rgb = (np.array([0.04, 0.06, 0.18]) + 0.30 * g[:, None] ** 1.5 * np.array([0.35, 0.55, 1.0])) * 0.75
    rim = np.clip((wr - 0.968) / 0.022, 0, 1)
    rimc = np.array([1.0, 0.435, 0.0]) if args.exact is not None else np.array([1.0, 0.72, 0.30])
    img[m] = rgb * (1 - rim[:, None]) + rim[:, None] * rimc

if os.environ.get("ART_DUMP"):
    np.savez(os.environ["ART_DUMP"], kind=kind, img=img, hit=hit)
img = np.clip(img, 0, 1)
if args.light:
    img[img.min(axis=-1) > 0.985] = 1.0  # exact page white, no faint box around the figure
img = img.reshape(NYf, SS, NXf, SS, 3).mean(axis=(1, 3))
depth = tbest.reshape(NYf, SS, NXf, SS).min(axis=(1, 3))


def visible(P, eps=2e-3):
    uu, vv, tt = project(P)
    ix = np.clip(((uu - U0) / (U1 - U0) * NXf).astype(int), 0, NXf - 1)
    iy = np.clip(((V1 - vv) / (V1 - V0) * NYf).astype(int), 0, NYf - 1)
    return tt <= depth[iy, ix] + eps, uu, vv


def draw_polyline(ax, P, color, lw, alpha=1.0, glow=True, eps=2e-3, z=3, alphas=None, lws=None):
    vis, uu, vv = visible(P, eps)
    seg = np.stack([np.c_[uu[:-1], vv[:-1]], np.c_[uu[1:], vv[1:]]], 1)
    keep = vis[:-1] & vis[1:]
    if not keep.any():
        return
    a = np.full(len(seg), alpha) if alphas is None else alphas
    w = np.full(len(seg), lw) if lws is None else lws
    c = np.array(matplotlib.colors.to_rgb(color))
    passes = [(5.0, 0.05), (2.6, 0.12), (1.0, 1.0)] if glow else [(1.0, 1.0)]
    for fw, fa in passes:
        rgba = np.c_[np.tile(c, (keep.sum(), 1)), np.clip(a[keep] * fa, 0, 1)]
        ax.add_collection(LineCollection(seg[keep], colors=rgba, linewidths=w[keep] * fw, capstyle="round", zorder=z))


# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(img, extent=[U0, U1, V0, V1], origin="upper", interpolation="lanczos", zorder=0)
ax.set_xlim(U0, U1); ax.set_ylim(V0, V1); ax.set_aspect("equal"); ax.axis("off")
ax.set_rasterization_zorder(9)  # image, gas, swirls, axis -> raster; labels stay vector

# ---- frame-dragging streaks in the equatorial plane (tapered: bright head, fading tail)
RINGS = [(1.18, 0.95), (1.42, 0.72), (1.66, 0.52), (1.90, 0.36), (2.14, 0.24)]  # radius, brightness
if args.column:  # tighter rings for the narrow canvas
    RINGS = [(1.13, 0.95), (1.29, 0.75), (1.45, 0.56), (1.61, 0.40), (1.77, 0.27)]
    if args.dasharcs:                          # farther out: a clear gap between the matter on the shell and the dragging
        RINGS = [(1.32, 0.95), (1.48, 0.75), (1.64, 0.56), (1.80, 0.40)]
ARC_HEADS = []
NARC = 4 if args.exact is not None else 6  # arcs per ring; with --exact: fewer, longer, phases shared (gentle spiral)
if args.rings:                                     # continuous rings, fading outward with the dragging rate
    for ir_, (r0, amax) in enumerate(RINGS[:4]):
        wr0 = float(WFUN(r0)) if args.exact is not None else amax
        a_ring = min(1.0, 0.30 + 1.0 * wr0); lw_ring = 0.65 + 1.4 * wr0
        phis = np.linspace(AZ - np.pi, AZ + np.pi, 721)
        P = np.c_[r0 * np.cos(phis), r0 * np.sin(phis), np.zeros_like(phis)]
        pu, pv, _ = project(P)
        front = (np.cos(phis - AZ) > 0) & (pu ** 2 + pv ** 2 < 1.12 ** 2)     # over the shell's face: hidden
        al = np.where(front[1:] | front[:-1], 0.0, a_ring)
        draw_polyline(ax, P, matplotlib.colors.to_hex(STREAK), lw=lw_ring, alphas=al,
                      lws=np.full(len(P) - 1, lw_ring), glow=not args.light, eps=0, z=2)
        for side in (-1, 1):                         # arrowheads at the left and right ends, in the sense of rotation
            ph1 = AZ + side * np.pi / 2; ph0 = ph1 - 0.10
            (u0_, u1_), (v0_, v1_) = project(np.array([[r0 * np.cos(ph0), r0 * np.sin(ph0), 0],
                                                        [r0 * np.cos(ph1), r0 * np.sin(ph1), 0]]))[:2]
            ax.annotate("", xy=(u1_, v1_), xytext=(u0_, v0_), zorder=2.5,
                        arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", lw=0,
                                        color=(*STREAK, a_ring), mutation_scale=6 + 6 * wr0))
            if side == 1 and ir_ == 2:                 # label anchor: third ring, front right, on its visible part
                ARC_HEADS.append(np.array([r0 * np.cos(AZ + 0.95), r0 * np.sin(AZ + 0.95), 0.0]))
for ir, (r0, amax) in enumerate([] if args.rings else RINGS):
    for j in range(NARC):
        p0 = 2 * np.pi * (j + 0.5 * (ir % 2)) / NARC
        dphi = 0.55 * 2 * np.pi / NARC
        if args.exact is not None:
            p0 = 2 * np.pi * j / NARC + (np.radians(137.508) * ir if args.exactarcs else 0.22 * ir)   # exactarcs: golden-angle
            dphi = 0.70 * 2 * np.pi / NARC                                                          # stagger of the heads
        if args.exact is not None:                     # brightness and length follow omega(r)/Omega
            wr0 = float(WFUN(r0)); amax = min(1.0, 0.25 + 1.1 * wr0)
            dphi = (wr0 / float(WFUN(RINGS[0][0])) if args.exactarcs else 0.45 + 0.55 * wr0 / float(WFUN(RINGS[0][0]))) * dphi
        tt = np.linspace(0, 1, 90)
        phis = p0 + dphi * tt
        P = np.c_[r0 * np.cos(phis), r0 * np.sin(phis), np.zeros_like(tt)]
        tm = 0.5 * (tt[1:] + tt[:-1])
        # hide streak parts passing in front of the shell's disk (keeps the view into the cut clear)
        pu, pv, _ = project(P)
        front = (np.cos(phis - AZ) > 0) & (pu ** 2 + pv ** 2 < 1.12 ** 2) & (not args.fullslice)   # full slice: arcs pass
        tm = np.where(front[1:] | front[:-1], 0.0, tm)                                            # in front (3D wrap)
        if (tm > 0).mean() < (0.25 if args.exact is not None else 0.6):  # skip arcs mostly hidden in front of the shell
            continue
        vh = visible(P[-3:-2], eps=0)[0][0]
        if vh and tm[-2] > 0:
            ARC_HEADS.append(P[-3])  # bright head of a visible arc (frame-dragging label anchor)
        if args.dasharcs:                      # dashes: 5 segments on, 3 off along the arc
            tm = np.where((np.arange(len(tm)) % 8) < 5, tm, 0.0)
        draw_polyline(ax, P, matplotlib.colors.to_hex(STREAK), lw=1.1, alphas=amax * tm ** 1.2,
                      lws=0.3 + 1.1 * tm, glow=not args.light, eps=0, z=2)

# ---- interior edges of the cut (where the vertical faces meet the equatorial face)
for alpha in ([] if args.fullslice else FACES):
    rr_ = np.linspace(0, 0.97, 120)
    P = np.c_[rr_ * np.cos(alpha), rr_ * np.sin(alpha), np.zeros_like(rr_)]
    draw_polyline(ax, P, "#9fd8ff" if not args.light else "#2a3a7a", lw=0.5, alpha=0.6, glow=False, eps=8e-3, z=3)

# ---- spin axis
za = np.linspace(-1.40, 1.70, 600) * (float(RFUN(0.0)) if args.exact is not None else 1.0)
P = np.c_[np.zeros_like(za), np.zeros_like(za), za]
vis, uu, vv = visible(P, eps=6e-3)
for a0 in range(0, len(za) - 8, 14):  # dashes
    sl = slice(a0, a0 + 8)
    if vis[sl].all():
        ax.plot(uu[sl], vv[sl], color=AXC, lw=0.8, alpha=0.85, zorder=4, solid_capstyle="round")

# ---- rotation arrow around the axis
zr, rr0 = 1.40, 0.30
# the arc passes in front of the axis (phi = AZ, towards the viewer) and leaves its gap behind it (phi = AZ + pi);
# it runs in the sense of the rotation, so the head sits at the back, just short of the gap
GAP = np.radians(15.0)
phis = np.linspace(AZ + np.pi + GAP, AZ + 3 * np.pi - GAP, 200)
P = np.c_[rr0 * np.cos(phis), rr0 * np.sin(phis), np.full_like(phis, zr)]
front = np.cos(phis - AZ) > 0.35  # front part: a page-coloured underlay breaks the axis dashes behind it
gap_col = "white" if args.light else matplotlib.colors.to_hex(BG_IN)
draw_polyline(ax, P[front], gap_col, lw=4.5, glow=False, eps=0.0, z=4.5)
draw_polyline(ax, P, AXC, lw=1.2, glow=not args.light, eps=0.0, z=5)
uu, vv, _ = project(P[-6:])
ax.annotate("", xy=(uu[-1], vv[-1]), xytext=(uu[0], vv[0]),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color=AXC, lw=1.2), zorder=6)

# ---- the gas: a uniform, fuzzy layer of soft glowing particles just above the brane
NGAS = 26000
kk = np.arange(NGAS) + 0.5
zf = 1 - 2 * kk / NGAS
phf = np.pi * (1 + 5 ** 0.5) * kk
G = np.c_[np.sqrt(1 - zf ** 2) * np.cos(phf), np.sqrt(1 - zf ** 2) * np.sin(phf), zf]
G += rng.normal(scale=0.35 * np.sqrt(4 * np.pi / NGAS), size=G.shape)
G /= np.linalg.norm(G, axis=1)[:, None]
G *= (1.0 + rng.exponential(0.018, NGAS))[:, None]  # thin atmosphere, densest at the brane
if args.exact is not None:                         # on the shell itself, not hovering above it
    G = G / np.linalg.norm(G, axis=1)[:, None] * 1.001
G *= RFUN(np.arccos(np.clip(G[:, 2] / np.linalg.norm(G, axis=1), -1, 1)))[:, None]
keep = ~in_wedge(G[:, 0], G[:, 1], G[:, 2])
G = G[keep]
gcol = MATC if args.exact is not None else np.array(matplotlib.colors.to_rgb("#ffe2a0" if not args.light else "#ffc860"))
if not args.streaks:
    vis, gu, gv = visible(G, eps=1e-3)
    gu, gv = gu[vis], gv[vis]
    bright = rng.uniform(0.5, 1.0, vis.sum())
    for size, a in [(16.0, 0.030), (4.5, 0.085), (1.0, 0.45)]:  # soft glow -> bright core
        rgba = np.c_[np.tile(gcol, (len(gu), 1)), a * bright]
        ax.scatter(gu, gv, s=size, c=rgba, linewidths=0, zorder=4)
else:
    # the gas as short streaks along circles of latitude, bright head in the sense of the rotation (increasing phi).
    # Linear length ~ sin(theta): the gas moves azimuthally, faster than the shell, and not at all at the poles.
    vis0, gu, gv = visible(G, eps=1e-3)  # faint fuzzy glow under the streaks keeps the layer continuous
    bright = rng.uniform(0.5, 1.0, vis0.sum())
    rgba = np.c_[np.tile(gcol, (vis0.sum(), 1)), 0.035 * bright]
    ax.scatter(gu[vis0], gv[vis0], s=10.0, c=rgba, linewidths=0, zorder=4)
    NST = args.nst
    kk = np.arange(NST) + 0.5
    zf = 1 - 2 * kk / NST
    phf = np.pi * (1 + 5 ** 0.5) * kk + rng.normal(scale=0.08, size=NST)
    zf = np.clip(zf + rng.normal(scale=0.5 / np.sqrt(NST), size=NST), -1, 1)
    sth = np.sqrt(1 - zf ** 2)
    rad = 1.0 + 0.004 + rng.exponential(0.012, NST)
    arclen = (0.20 + 0.05 * rng.uniform(-1, 1, NST)) * sth ** 1.2  # linear length on the unit sphere
    if args.exact is not None:                         # length ~ speed of the matter relative to the shell, v(alpha)
        a_ = np.arccos(zf); arclen = (0.24 + 0.05 * rng.uniform(-1, 1, NST)) * np.clip(VFUN(a_) / VEQ, 0, None)
        rad = 1.002 * RFUN(a_)                       # on the shell surface
    arclen = arclen * args.arclen
    dph = arclen / np.clip(sth, 1e-3, None)
    NSEG = 22
    tt = np.linspace(0, 1, NSEG + 1)
    phis = phf[:, None] - dph[:, None] * (1 - tt[None])  # tail -> head
    S = np.stack([rad[:, None] * sth[:, None] * np.cos(phis), rad[:, None] * sth[:, None] * np.sin(phis),
                  rad[:, None] * np.broadcast_to(zf[:, None], phis.shape)], -1)
    if args.clipcut:                   # drawn first, then cut: keep every streak with a part outside the slice
        inw = in_wedge(S[..., 0], S[..., 1], S[..., 2])
        keep = (sth > 0.12) & ~inw.all(1)
    else:
        keep = (sth > 0.12) & ~in_wedge(S[:, -1, 0], S[:, -1, 1], S[:, -1, 2]) & ~in_wedge(S[:, 0, 0], S[:, 0, 1], S[:, 0, 2])
    S = S[keep]
    if args.exact is not None:      # colour: speed of the matter relative to the shell, bright part of plasma
        _a0 = np.arccos(np.clip(S[:, -1, 2] / np.linalg.norm(S[:, -1], axis=1), -1, 1))
        _tt = np.clip((TFUN(_a0) - 1) / (float(TFUN(np.pi / 2)) - 1), 0, 1)[:, None]   # 0 pole (coolest) .. 1 equator (hottest)
        SAMP = np.ones(len(S))
        if args.tempcmap == 'plain':     # as in Fig. 1: one light tint of the matter colour; the speed is the streak length
            SCOL = np.tile(MATC + 0.6 * (1 - MATC), (len(S), 1))
        elif args.tempcmap == 'mono':      # one hue (the matter's blue): dim and deep at the cool poles, bright and pale at the hot equator
            SCOL = (0.45 + 0.55 * _tt) * (MATC + (0.15 + 0.65 * _tt) * (1 - MATC))
            SAMP = 0.35 + 0.65 * _tt[:, 0]
        elif args.tempcmap == 'gold':      # cool blue (pole) -> white -> warm gold (equator, hottest)
            _st = [(0.0, MATC + 0.30 * (1 - MATC)), (0.5, np.array([0.93, 0.95, 1.0])), (1.0, np.array([1.0, 0.74, 0.30]))]
        else:                            # 'orange': blue -> violet -> orange, no white stop
            pass
        if args.tempcmap == 'orange':
            _st = [(0.0, MATC + 0.30 * (1 - MATC)), (0.5, np.array([0.78, 0.55, 0.95])), (1.0, np.array([1.0, 0.55, 0.15]))]
        if args.tempcmap in ('gold', 'orange'):
            SCOL = np.array(matplotlib.colors.LinearSegmentedColormap.from_list('tl', _st)(_tt[:, 0]))[:, :3]   # streak colour ~ local temperature of the matter   # light tint of the matter colour (#A3BCFF): visible on the
                                                               # dark shell; one colour at all latitudes, length = speed
    sb = rng.uniform(0.55, 1.0, len(S))
    if args.exact is not None: sb = sb * SAMP                 # dimmer streaks where the matter is cooler
    vis, su, sv = visible(S.reshape(-1, 3), eps=1e-3)
    vis, su, sv = vis.reshape(S.shape[:2]), su.reshape(S.shape[:2]), sv.reshape(S.shape[:2])
    seg = np.stack([np.stack([su[:, :-1], sv[:, :-1]], -1), np.stack([su[:, 1:], sv[:, 1:]], -1)], 2)  # (n, NSEG, 2, 2)
    ok = vis[:, :-1] & vis[:, 1:]
    if args.clipcut:                   # segments inside the removed slice are not drawn
        inw = in_wedge(S[..., 0], S[..., 1], S[..., 2])
        ok = ok & ~inw[:, :-1] & ~inw[:, 1:]
    tm = np.broadcast_to(0.5 * (tt[1:] + tt[:-1]), ok.shape)
    a = (tm ** 1.3) * sb[:, None]
    w = 0.25 + 0.75 * tm
    seg, a, w = seg[ok], a[ok], w[ok]
    for fw, fa in ([(3.0, 0.10), (1.0, 0.85)] if not args.light else [(2.6, 0.12), (1.0, 0.95)]):
        if args.exact is not None:
            cs = np.broadcast_to(SCOL[:, None, :], ok.shape + (3,))[ok]
        else:
            cs = np.tile(gcol if not args.light else np.array(matplotlib.colors.to_rgb("#e8a830")), (len(seg), 1))
        rgba = np.c_[cs, np.clip(a * fa, 0, 1)]
        ax.add_collection(LineCollection(seg, colors=rgba, linewidths=0.85 * w * fw, capstyle="round", zorder=4))

# ---- time-lapse tracer columns: matter released on shell meridians, after time T, in the frame of the shell
if args.timelapse is not None:
    assert args.exact is not None, "--timelapse needs --exact"
    lead = np.radians(args.timelapse) / (float(RATFUN(np.pi / 2)) - 1.0)     # (Omega T) giving that equatorial lead
    TLC = "#fff3cf" if not args.light else "#fff0c0"
    MERC = "#d8d4ff" if not args.light else "#c9c3ff"
    for ph0 in (AZ - np.radians(115), AZ - np.radians(75), AZ - np.radians(35)):
        aa = np.linspace(0.04, np.pi - 0.04, 260)                 # the shell's meridian (moves with the shell)
        rr_ = 1.012 * RFUN(aa)
        Pm = np.c_[rr_ * np.sin(aa) * np.cos(ph0), rr_ * np.sin(aa) * np.sin(ph0), rr_ * np.cos(aa)]
        keepm = ~in_wedge(Pm[:, 0], Pm[:, 1], Pm[:, 2])
        draw_polyline(ax, np.where(keepm[:, None], Pm, np.nan), MERC, lw=0.7, alpha=0.75, glow=False, eps=2e-3, z=4.6)
        for a0 in np.radians(np.arange(12, 169, 6.0)):
            dph = (float(RATFUN(a0)) - 1.0) * lead                 # how far the matter ran ahead of the meridian
            ph = np.linspace(ph0, ph0 + dph, 40); r0 = 1.016 * float(RFUN(a0))
            Pt = np.c_[r0 * np.sin(a0) * np.cos(ph), r0 * np.sin(a0) * np.sin(ph), np.full_like(ph, r0 * np.cos(a0))]
            if in_wedge(Pt[-1, 0], Pt[-1, 1], Pt[-1, 2]) or in_wedge(Pt[0, 0], Pt[0, 1], Pt[0, 2]):
                continue
            tm = np.linspace(0, 1, len(ph) - 1)
            draw_polyline(ax, Pt, TLC, lw=0.9, alphas=0.15 + 0.75 * tm ** 1.5, lws=0.35 + 0.75 * tm, glow=True, eps=2e-3, z=4.7)
            vh, hu, hv = visible(Pt[-1:], eps=2e-3)
            if vh[0]:
                ax.scatter(hu, hv, s=5.5, c=TLC, linewidths=0, zorder=4.8)

# ---------------------------------------------------------------- labels
if not args.nolabels:
    def label(txt, xy, xytext, ha="left"):
        ax.annotate(txt, xy=xy, xytext=xytext, color=TXT, fontsize=10.5 * FS, ha=ha, va="center", zorder=10,
                    arrowprops=dict(arrowstyle="-", color=TXT, lw=0.55, alpha=0.6 if not args.light else 0.9,
                                    connectionstyle="arc3,rad=0.0", shrinkA=2, shrinkB=1,
                                    path_effects=[pe.withStroke(linewidth=1.8, foreground="white", alpha=0.85)]
                                    if args.light else None))

    def pt(P):
        uu, vv, _ = project(np.array(P, float))
        return (uu[0], vv[0])

    a0 = FACES[0]
    label("AdS interior\n" + r"$\ell_{\rm AdS}=1/k\ll M$" + "\ntidally deformed",
          pt([0.45 * np.cos(a0), 0.45 * np.sin(a0), 0.45]), (0.95, 1.36) if args.column else (1.20, 1.38))
    label(args.matlabel,
          pt([0.86 * np.cos(np.radians(-80)), 0.86 * np.sin(np.radians(-80)), 0.5]), (-1.92, 1.36) if args.column else (-2.22, 1.30))
    label("brane wall\n" + r"(tension $\simeq k/4\pi$)",
          (pt([0.995 * float(RFUN(np.radians(122))) * np.sin(np.radians(122)) * np.cos(WEDGE[1]),
               0.995 * float(RFUN(np.radians(122))) * np.sin(np.radians(122)) * np.sin(WEDGE[1]),
               0.995 * float(RFUN(np.radians(122))) * np.cos(np.radians(122))])        # on the far face's orange rim
           if args.fullslice else
           pt([0.985 * np.cos(WEDGE[0] + 0.14), 0.985 * np.sin(WEDGE[0] + 0.14), 0.0])),
          (-1.92, -1.20) if args.column else (-2.22, -1.12))
    fd_xy = (1.30, -0.96) if args.column else (1.68, -0.82)
    heads = np.array([project(h)[:2] for h in ARC_HEADS])[:, :, 0]
    near = heads[np.argmin(np.hypot(heads[:, 0] - fd_xy[0], heads[:, 1] - fd_xy[1]))]  # closest arc head
    label("frame dragging\n(rotating exterior)", tuple(near), fd_xy, ha="center")
    ax.text(*pt([0, 0, 1.76]), r"$J$", color=TXT, fontsize=11 * FS, ha="center", va="bottom")
    u0, v0 = pt([rr0 * np.cos(np.radians(60)), rr0 * np.sin(np.radians(60)), zr])
    ax.text(u0 + 0.12, v0 + 0.1, r"$\Omega$", color=TXT, fontsize=11 * FS, ha="left", va="bottom")

out = os.path.join(args.outdir or os.path.dirname(os.path.abspath(__file__)),
                   "blackshell_art_thermal" + ("_light" if args.light else "") + ("_nolabels" if args.nolabels else "") + ("_column" if args.column else "") + ("_streaks" if args.streaks else "") + ("_exact" if args.exact is not None else "") + ("_timelapse" if args.timelapse is not None else "") + ("_rings" if args.rings else "") + (f"_el{args.elev:g}" if args.elev != 27.0 else "") + ("_full" if args.fullslice else "") + (f"_w{args.wedge:g}" if args.wedge != 35.0 else "") + (f"_off{args.wedgeoff:g}" if args.wedgeoff else "") + ("_exactarcs" if args.exactarcs else "") + ("_dash" if args.dasharcs else ""))
fig.savefig(out + ".png", dpi=DPI)
fig.savefig(out + ".pdf", dpi=max(DPI, 400))
print("wrote", out + ".png/.pdf")
