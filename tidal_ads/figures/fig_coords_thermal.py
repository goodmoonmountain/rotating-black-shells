"""Electromagnetic paper, Fig. fig:grids: the coordinates and grids of the four geometries at chi = 0.9 (thermal shell with tides).
(a) exterior in Weyl (rho, z), sigma = 1: prolate x (ellipses), y (hyperbolas), rod x = 1, static shell x = 5/4, shell x = X(y);
(b) the exterior grid (s, y), s = X(y)/x: Chebyshev nodes in y, nodes s = sinh(beta q)/sinh(beta) in s (every 4th line);
(c) the reference grid: spherical coordinates rho~ = r~ sin, z~ = r~ cos, r~ = u R~(y), cos theta~ = Y_F(y): lines of constant u
    (every 2nd Chebyshev node, u > 0) and of constant y (rays; every 4th node);
(d) the AdS interior grid in the radius 2 varrho/pi: collocation nodes of bubble/bubble.py (even Chebyshev in varrho, Gauss
    nodes in Theta; every 2nd line), the shell on the conformal boundary at cos Theta = Y_A(y);
Marked symbols are the same exterior latitudes y = 0, 0.45, 0.8, 0.97 in every panel.
Rows: tidal_ads/nonpert/results/thermal_combined_fine.pkl at chi = 0.9 (grid 96/72/57, K 18; same row as fig:tides) and
bubble/results/bubble_chi0.9000_24_20_rot.pkl (the AdS interior of fig:adsinterior). Nothing is solved here.
Writes electromagnetic/coords.{pdf,png}, coords_data.{csv,md}.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_coords_thermal.py"""
import os, sys, csv, pickle
import numpy as np
from numpy.polynomial import chebyshev as NC
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared')); sys.path.insert(0, os.path.join(REPO, 'nonperturbative'))
import plotstyle as S
from spectral import cheb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S.setup()
OUT = os.path.join(HERE, 'electromagnetic')
SRC = os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined_fine.pkl')
BUB = os.path.join(REPO, 'bubble', 'results', 'bubble_chi0.9000_24_20_rot.pkl')
CHI = 0.9

# ------------------------------------------------------------------ shell row (layout of ThermalShell.unpack)
r = min(pickle.load(open(SRC, 'rb')), key=lambda q: abs(q['chi'] - CHI))
Ns, Ny, Nu = r['grid']; nh, nuh = Ny // 2 + 1, (Nu + 1) // 2; beta = float(r['beta'])
U = np.asarray(r['U_thermal'], float); o = 2 * (Ns + 1) * nh
half = {}
for k in ('X', 'R', 'DA', 'S', 'DF'):
    half[k] = U[o:o + nh]; o += nh
full = {k: np.concatenate([v, v[-2::-1]]) for k, v in half.items()}          # nodes y = 1 .. -1
y = np.asarray(cheb(Ny)[0], float)
cf = {k: NC.chebfit(y, v, Ny) for k, v in full.items()}                      # exact interpolants through the nodes
F = lambda k, t: NC.chebval(np.asarray(t, float), cf[k])
YA = lambda t: np.asarray(t) + np.asarray(t) * (1 - np.asarray(t)**2) * F('DA', t)
YF = lambda t: np.asarray(t) + np.asarray(t) * (1 - np.asarray(t)**2) * F('DF', t)
t_s = np.asarray(cheb(Ns)[0], float); q = (1 + t_s) / 2; s = np.sinh(beta * q) / np.sinh(beta)   # s = 1 (shell) .. 0
u_ref = np.asarray(cheb(Nu)[0], float); u_ref = u_ref[u_ref > 0]                                   # reference nodes, u > 0

# AdS interior nodes (bubble.py: even_cheb, fourier_theta)
b = pickle.load(open(BUB, 'rb')); Nr, Nt = b['Nr'], b['Nt']
u_ads = np.cos(np.pi * np.arange(Nr) / (2 * Nr - 1))                     # = 2 varrho/pi, u_0 = 1 (boundary)
th_ads = np.pi * (2 * np.arange(Nt) + 1) / (4 * Nt)                       # (0, pi/2)

yf = np.linspace(-1, 1, 721)
Xf, Rtf, YAf, YFf = F('X', yf), F('S', yf), YA(yf), YF(yf)
YM = np.array([0.0, 0.45, 0.8, 0.97]); MK = ['o', 's', 'D', '^']
MC = [plt.cm.viridis(v) for v in (0.08, 0.38, 0.65, 0.92)]
Xm, Rtm, YAm, YFm = F('X', YM), F('S', YM), YA(YM), YF(YM)

LINE = '#c9c8c2'; SHELL = S.INK; FILL = S.SHELLFILL
fig = plt.figure(figsize=(S.COL, 3.75))
W, H = 0.385, 0.368
axa = fig.add_axes([0.095, 0.585, W, H]); axb = fig.add_axes([0.605, 0.585, W, H])
axc = fig.add_axes([0.095, 0.09, W, H]); axd = fig.add_axes([0.605, 0.09, W, H])
TITLES = {}
ph = np.linspace(0, 2 * np.pi, 400)


def marks(ax, px, pz):
    for k in range(len(YM)):
        ax.plot(px[k], pz[k], MK[k], ms=3.6, mfc=MC[k], mec=S.INK, mew=0.4, zorder=8)


def shell(ax, rho, zz, fill=True):
    if fill: ax.fill(np.r_[rho, -rho[::-1]], np.r_[zz, zz[::-1]], color=FILL, alpha=0.55, lw=0, zorder=2)
    for sg in (1, -1): ax.plot(sg * rho, zz, color=SHELL, lw=1.0, zorder=4)


def ray(ax, c, L, col):
    ax.plot([0, L * np.sqrt(1 - c**2)], [0, L * c], color=col, lw=0.6, ls=(0, (2, 1.5)), zorder=5)


# (a) exterior in Weyl coordinates, sigma = 1
ax = axa; L = 2.1
for xc in (1.1, 1.25, 1.5, 2.0, 2.6, 3.4):
    ax.plot(np.sqrt(xc**2 - 1) * np.sin(ph), xc * np.cos(ph), color=LINE, lw=0.45, zorder=1)
xs = np.linspace(1, 6, 400)
for yc in np.r_[-YM[1:], 0.0, YM[1:], [-0.9, -0.6, -0.25, 0.25, 0.6, 0.9]]:
    for sg in (1, -1): ax.plot(sg * np.sqrt((xs**2 - 1) * (1 - yc**2)), xs * yc, color=LINE, lw=0.45, zorder=1)
for k, yc in enumerate(YM):
    xk = np.linspace(Xm[k], 6, 300)
    ax.plot(np.sqrt((xk**2 - 1) * (1 - yc**2)), xk * yc, color=MC[k], lw=0.7, zorder=3)
ax.plot(np.sqrt(1.25**2 - 1) * np.sin(ph), 1.25 * np.cos(ph), color=S.INK2, lw=0.7, ls=(0, (3, 2)), zorder=3)
shell(ax, np.sqrt(np.maximum((Xf**2 - 1) * (1 - yf**2), 0)), Xf * yf)
ax.plot([0, 0], [-1, 1], color=S.HORIZON, lw=1.6, zorder=5, solid_capstyle='butt')
ax.plot([0, 0], [-1, 1], 'o', color=S.HORIZON, ms=2.2, zorder=5)
marks(ax, np.sqrt((Xm**2 - 1) * (1 - YM**2)), Xm * YM)
ann = dict(fontsize=6.5, ha='center', va='center', zorder=9)
ax.annotate(r'$x\!=\!1$', xy=(0, -0.55), xytext=(-1.15, -0.75), color=S.INK,
            arrowprops=dict(arrowstyle='-', lw=0.4, color=S.INK, shrinkA=1, shrinkB=0), **ann)
ax.annotate(r'$x\!=\!5/4$', xy=(0.75 * np.sin(2.3), 1.25 * np.cos(2.3)), xytext=(1.3, -1.5), color=S.INK2,
            arrowprops=dict(arrowstyle='-', lw=0.4, color=S.INK2, shrinkA=1, shrinkB=0), **ann)
_yl = 0.35; _Xl = float(F('X', _yl))
ax.annotate(r'$x\!=\!X(y)$', xy=(-np.sqrt((_Xl**2 - 1) * (1 - _yl**2)), _Xl * _yl), xytext=(-1.3, 1.05), color=S.INK,
            arrowprops=dict(arrowstyle='-', lw=0.4, color=S.INK, shrinkA=1, shrinkB=0), **ann)
ax.set_xlim(-L, L); ax.set_ylim(-L, L)
ax.set_xlabel(r'$\rho$'); ax.set_ylabel(r'$z$')
TITLES[ax] = '(a) exterior'

# (b) the exterior grid (s, y), every 4th node line
ax = axb; EV = 4
for i in range(0, Ns + 1, EV): ax.axvline(s[i], color=LINE, lw=0.4, zorder=1)
for j in range(0, Ny + 1, EV): ax.axhline(y[j], color=LINE, lw=0.4, zorder=1)
ax.axvline(1, color=SHELL, lw=1.0, zorder=4); ax.axvline(0, color=S.INK2, lw=0.8, ls=(0, (3, 2)), zorder=4)
for k, yc in enumerate(YM): ax.axhline(yc, color=MC[k], lw=0.7, zorder=3)
marks(ax, np.ones(len(YM)), YM)
ax.text(0.97, -0.55, 'shell', rotation=90, fontsize=6.5, ha='right', va='center',
        bbox=dict(fc='white', ec='none', pad=0.4), zorder=5)
ax.text(0.03, -0.55, r'$\infty$', fontsize=8, ha='left', va='center', bbox=dict(fc='white', ec='none', pad=0.4), zorder=5)
ax.set_xlim(-0.04, 1.04); ax.set_ylim(-1.04, 1.04)
ax.set_xlabel(r'$s=X(y)/x$'); ax.set_ylabel(r'$y$', labelpad=0)
ax.set_xticks([0, 0.5, 1]); ax.set_yticks([-1, 0, 1])
TITLES[ax] = '(b) exterior grid'

# (c) the reference grid: r~ = u R~(y), cos theta~ = Y_F(y)
ax = axc; L = 1.12 * np.max(Rtf)
for uu in u_ref[::2][1:]:
    ax.plot(uu * Rtf * np.sqrt(np.maximum(1 - YFf**2, 0)), uu * Rtf * YFf, color=LINE, lw=0.45, zorder=3)
    ax.plot(-uu * Rtf * np.sqrt(np.maximum(1 - YFf**2, 0)), uu * Rtf * YFf, color=LINE, lw=0.45, zorder=3)
for yj in y[::4]:
    c = float(YF(yj)); Rj = float(F('S', yj))
    for sg in (1, -1): ax.plot([0, sg * Rj * np.sqrt(max(1 - c**2, 0))], [0, Rj * c], color=LINE, lw=0.45, zorder=3)
shell(ax, Rtf * np.sqrt(np.maximum(1 - YFf**2, 0)), Rtf * YFf)
for k in range(len(YM)): ray(ax, YFm[k], Rtm[k], MC[k])
marks(ax, Rtm * np.sqrt(1 - YFm**2), Rtm * YFm)
ax.set_xlim(-L, L); ax.set_ylim(-L, L)
ax.set_xlabel(r'$\tilde\rho$'); ax.set_ylabel(r'$\tilde z$')
TITLES[ax] = '(c) reference'

# (d) the AdS interior grid in the radius 2 varrho/pi; the conformal boundary is the unit circle
ax = axd; L = 1.12
thf = np.linspace(0, np.pi, 300)
for uu in u_ads[::2][1:]:
    for sg in (1, -1): ax.plot(sg * uu * np.sin(thf), uu * np.cos(thf), color=LINE, lw=0.45, zorder=1)
th_all = np.r_[th_ads, np.pi - th_ads[::-1]]
for th in th_all[::2]:
    for sg in (1, -1): ax.plot([0, sg * np.sin(th)], [0, np.cos(th)], color=LINE, lw=0.45, zorder=1)
ax.fill(np.sin(ph), np.cos(ph), color=FILL, alpha=0.55, lw=0, zorder=0)
ax.plot(np.sin(ph), np.cos(ph), color=SHELL, lw=1.0, zorder=4)
for k in range(len(YM)): ray(ax, YAm[k], 1.0, MC[k])
marks(ax, np.sqrt(1 - YAm**2), YAm)
ax.set_xlim(-L, L); ax.set_ylim(-L, L)
ax.set_xlabel(r'$(2\varrho/\pi)\sin\Theta$'); ax.set_ylabel(r'$(2\varrho/\pi)\cos\Theta$')
ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
TITLES[ax] = '(d) AdS interior'

for ax in (axa, axc, axd): ax.set_aspect('equal')

for ax in (axa, axb, axc, axd):
    ax.tick_params(pad=1.5); ax.xaxis.labelpad = 0.5; ax.yaxis.labelpad = 0
fig.canvas.draw()                                      # panel titles at a common height per row
for row in ((axa, axb), (axc, axd)):
    top = max(ax.get_position().y1 for ax in row)
    for ax in row: fig.text(ax.get_position().x0, top + 0.008, TITLES[ax], fontsize=7.5, ha='left', va='bottom', color=S.INK)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'coords.{ext}'), dpi=300 if ext == 'png' else None)

# ------------------------------------------------------------------ companion data
with open(os.path.join(OUT, 'coords_data.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['y_node', 'X', 'R_ads', 'Y_A', 'Rtilde_ref', 'Y_F', 'Y_A_minus_y', 'Y_F_minus_y'])
    for j in range(Ny + 1):
        w.writerow([f'{y[j]:.12f}'] + [f'{v:.12e}' for v in (full['X'][j], full['R'][j], YA(y[j]), full['S'][j], YF(y[j]),
                                                             YA(y[j]) - y[j], YF(y[j]) - y[j])])
with open(os.path.join(OUT, 'coords_data.md'), 'w') as fh:
    fh.write(f"# coords (fig:grids), chi = {r['chi']:.6f}\n\n"
             f"Shell row: tidal_ads/nonpert/results/thermal_combined_fine.pkl, grid (Ns, Ny, Nu) = {tuple(r['grid'])}, K = {r['K']}, "
             f"beta = {beta:.6f}, M/sigma = {r['M']:.6f}. AdS interior: bubble/results/bubble_chi0.9000_24_20_rot.pkl, "
             f"(N_varrho, N_Theta) = ({Nr}, {Nt}). Units sigma = 1 in panels (a)-(c); AdS length in (d).\n\n"
             f"Drawn grid lines: (b) every 4th node in s and y; (c) every 2nd node in u > 0, every 4th in y; (d) every 2nd node in "
             f"varrho and Theta.\n\n"
             f"max |Y_A - y| = {np.max(np.abs(YAf - yf)):.5f}, max |Y_F - y| = {np.max(np.abs(YFf - yf)):.5f}; "
             f"X(pole) = {F('X', 1.0):.6f}, X(eq) = {F('X', 0.0):.6f}; R~(pole) = {F('S', 1.0):.6f}, R~(eq) = {F('S', 0.0):.6f}.\n\n"
             "Marked latitudes:\n\n| y | X | R~ | Y_A | Y_F | Theta (deg) |\n|---|---|---|---|---|---|\n")
    for k in range(len(YM)):
        fh.write(f'| {YM[k]:.2f} | {Xm[k]:.5f} | {Rtm[k]:.5f} | {YAm[k]:.5f} | {YFm[k]:.5f} | {np.degrees(np.arccos(YAm[k])):.3f} |\n')
    fh.write('\nNode values of the shell functions: coords_data.csv (y nodes from pole to pole).\n')
print('chi', r['chi'], 'grid', r['grid'], 'max|Y_A-y|', np.max(np.abs(YAf - yf)), 'max|Y_F-y|', np.max(np.abs(YFf - yf)))
