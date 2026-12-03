"""Electromagnetic paper, Fig. fig:matching: how conditions (i)-(iv) of Sec. IV F fix the unknowns of the shell (Table sol-count),
drawn with the shell at chi = 0.9 in each of the three geometries (same row as fig:grids and fig:tides).
  AdS interior: the conformal boundary (unit circle), points at cos Theta = Y_A(y), ring coloured by e^T (equator = 1);
  exterior:     r = M + sigma X(y) at polar cosine y (sigma = 1), the prolate radius made Boyer-Lindquist-like;
  reference:    r~ = R~(y) at polar cosine Y_F(y).
Each panel is scaled to its own size (the three geometries have no common length). Marked symbols: exterior latitudes
y = 0, 0.45, 0.8, 0.97, as in fig:grids. Row: tidal_ads/nonpert/results/thermal_combined_fine.pkl (grid 96/72/57, K 18).
Writes electromagnetic/matching.{pdf,png} and matching_data.{csv,md}. Nothing is solved here.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_matching_thermal.py"""
import os, sys, csv, pickle
import numpy as np
from numpy.polynomial import chebyshev as NC, legendre as NL
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared')); sys.path.insert(0, os.path.join(REPO, 'nonperturbative'))
import plotstyle as S
from spectral import cheb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
from matplotlib.collections import LineCollection
S.setup()
OUT = os.path.join(HERE, 'electromagnetic')
SRC = os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined_fine.pkl')
CHI = 0.9

# ------------------------------------------------------------------ shell row (layout of ThermalShell.unpack, as fig_coords)
r = min(pickle.load(open(SRC, 'rb')), key=lambda q: abs(q['chi'] - CHI))
Ns, Ny, Nu = r['grid']; nh, nuh = Ny // 2 + 1, (Nu + 1) // 2
U = np.asarray(r['U_thermal'], float); o = 2 * (Ns + 1) * nh
half = {}
for k in ('X', 'R', 'DA', 'S', 'DF'):
    half[k] = U[o:o + nh]; o += nh
y = np.asarray(cheb(Ny)[0], float)
cf = {k: NC.chebfit(y, np.concatenate([v, v[-2::-1]]), Ny) for k, v in half.items()}
F = lambda k, t: NC.chebval(np.asarray(t, float), cf[k])
YA = lambda t: np.asarray(t) + np.asarray(t) * (1 - np.asarray(t)**2) * F('DA', t)
YF = lambda t: np.asarray(t) + np.asarray(t) * (1 - np.asarray(t)**2) * F('DF', t)
# tide T(y) (equator gauge), as fig_tides_thermal
base = 2 * (Ns + 1) * nh + 5 * nh + 2 * nuh * nh + 3 + 2; K = (len(U) - base) // 2
tm = U[len(U) - 2 - 2 * K: len(U) - 2 - K]
P = lambda l, x: NL.legval(x, [0] * l + [1])
Tf = lambda t: sum(tm[k - 1] * (P(2 * k, t) - P(2 * k, 0.0)) for k in range(1, K + 1))
assert np.allclose(Tf(y), r['T'], atol=1e-12)
Mσ = float(r['M'])

yf = np.linspace(-1, 1, 1201)
YM = np.array([0.0, 0.45, 0.8, 0.97]); MK = ['o', 's', 'D', '^']
MC = [plt.cm.viridis(v) for v in (0.08, 0.38, 0.65, 0.92)]
C1, C2, C3, C4 = '#2a78b5', '#6b4fa0', '#d9792b', S.RED          # conditions (i)..(iv)
TINT = S.SHELLFILL

fig = plt.figure(figsize=(S.WIDE, 2.7))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 21); ax.set_ylim(-3.55, 4.25); ax.axis('off')
CX = {'ads': 3.2, 'ext': 10.5, 'ref': 17.8}; CY = 0.95; RAD = 1.75

def outline(cx, rad_y, cos_y, scale):
    """shell curve and marker points for radius rad(y) at polar cosine cos(y), scaled so that max radius = RAD"""
    rr, cc = rad_y(yf) * scale, np.clip(cos_y(yf), -1, 1)
    xs = np.r_[rr * np.sqrt(1 - cc**2), -(rr * np.sqrt(1 - cc**2))[::-1]]; zs = np.r_[rr * cc, (rr * cc)[::-1]]
    rm, cm = rad_y(YM) * scale, cos_y(YM)
    return cx + xs, CY + zs, list(zip(cx + rm * np.sqrt(1 - cm**2), CY + rm * cm))

def marks(pts):
    for k, p in enumerate(pts): ax.plot(*p, MK[k], ms=4.6, mfc=MC[k], mec=S.INK, mew=0.5, zorder=8)

def title(key, t, sub):
    ax.text(CX[key], 3.95, t, ha='center', va='center', fontsize=8.5, color=S.INK)
    ax.text(CX[key], CY - RAD - 0.42, sub, ha='center', va='center', fontsize=6.6, color=S.INK2)

# --- exterior: r = M + X(y) (sigma = 1), polar cosine y; soft halo outside
rad_e = lambda t: Mσ + F('X', t); sc_e = RAD / rad_e(yf).max()
xe, ze, pe = outline(CX['ext'], rad_e, lambda t: t, sc_e)
for k in range(8)[::-1]:
    s = 1 + 0.075 * (k + 1)
    ax.add_patch(Polygon(np.c_[CX['ext'] + (xe - CX['ext']) * s, CY + (ze - CY) * s], closed=True, fc=TINT, alpha=0.17, lw=0, zorder=0))
ax.add_patch(Polygon(np.c_[xe, ze], closed=True, fc='white', lw=0, zorder=1))
ax.plot(xe, ze, color=C4, lw=3.4, alpha=0.40, zorder=2, solid_capstyle='round')
ax.plot(xe, ze, color=S.INK, lw=0.9, zorder=3)
ax.text(CX['ext'] - 0.05, CY - 0.55, 'shell\n$x=X(y)$', ha='center', va='center', fontsize=7, color=S.INK)
title('ext', 'exterior', 'vacuum, asymptotically flat')
ia = np.argmin(np.abs((xe - CX['ext']) - 0.62 * RAD) + 5 * (ze < CY))
ax.annotate('matter on the shell, (iv):\n' r'$\mathcal{T}N_{\rm m}=\mathcal{T}_\infty$,  $\Omega_{\rm m}=\Omega_\infty$',
            xy=(xe[ia], ze[ia]), xytext=(CX['ext'] + 2.7, CY + 2.35), fontsize=6.8, color=C4, ha='center', va='center',
            arrowprops=dict(arrowstyle='-', lw=0.6, color=C4, shrinkA=2, shrinkB=1))

# --- AdS interior: conformal boundary, ring coloured by e^T, Theta-rays to the marked points
cx = CX['ads']
ax.add_patch(Circle((cx, CY), RAD, fc=TINT, alpha=0.5, lw=0, zorder=0))
eT = np.exp(Tf(yf)); cT = np.clip(YA(yf), -1, 1)
pts = np.c_[cx + RAD * np.sqrt(1 - cT**2), CY + RAD * cT]
segs = np.stack([pts[:-1], pts[1:]], 1); segs = np.concatenate([segs, segs * [-1, 1] + [2 * cx, 0]])
norm = plt.Normalize(1.0, float(eT.max())); cmap = plt.get_cmap('OrRd')
lc = LineCollection(segs, colors=cmap(0.15 + 0.85 * norm(np.r_[eT[:-1], eT[:-1]])), lw=4.2, capstyle='butt', zorder=2)
ax.add_collection(lc)
ax.add_patch(Circle((cx, CY), RAD, fill=False, ec=S.INK, lw=0.9, zorder=3))
pa = [(cx + RAD * np.sqrt(1 - c**2), CY + RAD * c) for c in YA(YM)]
for k, p in enumerate(pa): ax.plot([cx, p[0]], [CY, p[1]], color=MC[k], lw=0.6, ls=(0, (2, 1.5)), zorder=1)
ax.text(cx - 0.05, CY - 0.55, 'pure AdS\n+ tides', ha='center', va='center', fontsize=7, color=S.INK)
title('ads', 'AdS interior', 'shell on its conformal boundary')
cax = fig.add_axes([(cx - 0.75) / 21, (CY - RAD - 0.98 + 3.55) / 7.8, 1.75 / 21, 0.017])
cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(1.0, float(eT.max())), plt.matplotlib.colors.ListedColormap(cmap(np.linspace(0.15, 1, 256)))),
                  cax=cax, orientation='horizontal', ticks=[1.0, round(float(eT.max()), 1)])
cb.ax.tick_params(labelsize=5.8, pad=0.8, length=1.5); cb.outline.set_linewidth(0.4)
cax.text(-0.06, 0.5, r'$e^{T}$', transform=cax.transAxes, ha='right', va='center', fontsize=6.8, color=C4)

# --- reference: r~ = R~(y) at polar cosine Y_F(y)
rad_r = lambda t: F('S', t); sc_r = RAD / rad_r(yf).max()
xr, zr, pr = outline(CX['ref'], rad_r, YF, sc_r)
ax.add_patch(Polygon(np.c_[xr, zr], closed=True, fc=TINT, alpha=0.5, lw=0, zorder=0))
ax.plot(xr, zr, color=S.INK, lw=0.9, zorder=3)
for k, p in enumerate(pr): ax.plot([CX['ref'], p[0]], [CY, p[1]], color=MC[k], lw=0.6, ls=(0, (2, 1.5)), zorder=1)
ax.text(CX['ref'] - 0.05, CY - 0.55, 'flat space\n+ tides', ha='center', va='center', fontsize=7, color=S.INK)
title('ref', 'reference', 'vacuum, regular at the center')
for k, p in enumerate(pe): ax.plot([CX['ext'], p[0]], [CY, p[1]], color=MC[k], lw=0.6, ls=(0, (2, 1.5)), zorder=1)
for P_ in (pa, pe, pr): marks(P_)

# --- the conditions between the geometries
def link(xa, xb, yy, col, lab, sub):
    ax.add_patch(FancyArrowPatch((xa, yy), (xb, yy), arrowstyle='<|-|>', mutation_scale=6.5, lw=1.0, color=col, zorder=5,
                                 shrinkA=0, shrinkB=0))
    ax.text((xa + xb) / 2, yy + 0.2, lab, ha='center', va='bottom', fontsize=7.4, color=col)
    ax.text((xa + xb) / 2, yy - 0.2, sub, ha='center', va='top', fontsize=6.3, color=col)
link(5.4, 8.2, CY + 0.55, C1, r'(i) $h^{\rm out}_{ab}=h^{\rm AdS}_{ab}$', 'same metric up to\na factor')
link(12.8, 15.6, CY + 0.55, C2, r'(ii) $h^{\rm out}_{ab}=h^{\rm ref}_{ab}$', 'same metric')
link(12.8, 15.6, CY - 1.0, C3, r'(iii) $K_{\rm out}=K_{\rm ref}$', 'traceless matter')

# --- what each condition fixes
def items(key, rows):
    for i, (txt, col) in enumerate(rows):
        ax.text(CX[key], -2.2 - 0.42 * i, txt, ha='center', va='top', fontsize=6.8, color=col)
ARR = r'$\;\leftarrow\;$'
items('ads', [(r'place $R(y)$, $\cos\Theta=Y_A(y)$' + ARR + '(i)', C1), (r'tides $T$, $W$' + ARR + '(iv)', C4),
              (r'constants $\tilde A$, $\Omega$' + ARR + '(i)', C1)])
items('ext', [(r'fields $\nu$, $\omega$ on the shell' + ARR + '(i)', C1), (r'shape $X(y)$' + ARR + '(iii)', C3),
              (r'constants $\mathcal{T}_\infty$, $\Omega_\infty$' + ARR + '(iv)', C4)])
items('ref', [(r'place $\tilde R(y)$, $Y_F(y)$' + ARR + '(ii)', C2), (r'fields $\nu_{\rm ref}$, $\omega_{\rm ref}$ on the shell' + ARR + '(ii)', C2),
              (r'constant $B$' + ARR + '(ii)', C2)])
for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'matching.{ext}'), dpi=300 if ext == 'png' else None)

# ------------------------------------------------------------------ companion data
with open(os.path.join(OUT, 'matching_data.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['y', 'X', 'r_ext=M+X', 'Y_A', 'e^T', 'Rtilde', 'Y_F'])
    for t in np.linspace(-1, 1, 81):
        w.writerow([f'{t:.4f}'] + [f'{float(v):.10e}' for v in (F('X', t), Mσ + F('X', t), YA(t), np.exp(Tf(t)), F('S', t), YF(t))])
with open(os.path.join(OUT, 'matching_data.md'), 'w') as fh:
    fh.write(f"# matching (fig:matching), chi = {r['chi']:.6f}\n\nRow: tidal_ads/nonpert/results/thermal_combined_fine.pkl, grid "
             f"{tuple(r['grid'])}, K = {r['K']}, M/sigma = {Mσ:.6f}. Units sigma = 1. Each panel scaled to its own size: "
             f"exterior x{sc_e:.4f}, reference x{sc_r:.4f}, AdS boundary radius {RAD}.\n\n"
             f"e^T on the boundary: 1 (equator) to {eT.max():.5f} (pole).\n\n"
             "| y | r_ext = M + X | Y_A | Theta (deg) | e^T | R~ | Y_F |\n|---|---|---|---|---|---|---|\n")
    for t in YM:
        fh.write(f"| {t:.2f} | {Mσ + float(F('X', t)):.5f} | {float(YA(t)):.5f} | {np.degrees(np.arccos(float(YA(t)))):.3f} | "
                 f"{float(np.exp(Tf(t))):.5f} | {float(F('S', t)):.5f} | {float(YF(t)):.5f} |\n")
    fh.write('\nFull curves (81 latitudes): matching_data.csv.\n')
print('chi', r['chi'], 'e^T pole', eT.max(), 'r_ext pole/eq', rad_e(1.0), rad_e(0.0), 'R~ pole/eq', rad_r(1.0), rad_r(0.0))
