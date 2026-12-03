"""paper figure: orbital, inner-disk and jet inclination of an X-ray binary (schematic section, not to scale).

A light, single-column version of docs/figures/physics/make_disk_geometry_v2.py (raytracing_methods fig:diskgeom), for the
inclination discussion of the X-ray data section of the earlier draft. The page plane contains the line of sight (up), the orbit
normal L_orb (= normal of the outer disk) and the black-hole spin S_BH (= normal of the inner disk = jet axis), drawn so that
i_in = i_orb + beta (27.5 + 19.5 = 47 deg, the Cyg X-1 values of the paper). The companion's Roche lobe is computed (q = 2).

  source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/fig_diskgeom.py   ->  docs/figures/shared/diskgeom.{pdf,png}
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, Arc
import plotstyle as S

S.setup()
I_ORB, I_IN = 27.5, 47.0
BETA = I_IN - I_ORB
GREEN, PURPLE, DISK, DISKEDGE, JET = '#38049a', '#cc4778', '#f9c6a8', '#f2844b', '#f0c4d6'


def unit(deg):
    """unit vector at angle deg from the vertical, tilted to the left (a normal)"""
    a = np.radians(deg)
    return np.array([-np.sin(a), np.cos(a)])


def along(deg):
    """unit vector in the plane whose normal is unit(deg), pointing right"""
    a = np.radians(deg)
    return np.array([np.cos(a), np.sin(a)])


# ---------------------------------------------------------------- warped disk: centreline angle from i_in to i_orb
R_WARP, W_WARP, R_OUT = 1.05, 0.4, 2.75
s = np.linspace(0, R_OUT, 600)
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
ang = I_IN + (I_ORB - I_IN) * sm((s - (R_WARP - W_WARP)) / (2 * W_WARP))     # plane angle (deg) of each piece
cen = s[:, None] * np.stack([np.cos(np.radians(ang)), np.sin(np.radians(ang))], 1)   # point at radius s lies at angle ang(s)
tan = np.gradient(cen, axis=0); tan /= np.linalg.norm(tan, axis=1)[:, None]
nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
half = 0.03 + 0.085 * (s / R_OUT) ** 1.3                                    # flared half-thickness


def disk_half(sign):
    c = sign * cen
    top, bot = c + nrm * half[:, None], c - nrm * half[:, None]
    return np.concatenate([top, bot[::-1]])


fig = plt.figure(figsize=(S.COL, 2.55))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(-3.3, 4.3); ax.set_ylim(-1.35, 4.35); ax.set_aspect('equal'); ax.axis('off')

# jet along the spin (behind the disk)
sp = unit(I_IN)
for sgn in (1, -1):
    tip, perp = sgn * sp * (3.9 if sgn > 0 else 1.9), np.array([sp[1], -sp[0]])
    ax.add_patch(Polygon([sgn * sp * 0.05 + perp * 0.02, tip + perp * 0.22, tip - perp * 0.22, sgn * sp * 0.05 - perp * 0.02],
                         closed=True, fc=JET, ec='none', alpha=0.45, zorder=1))

# companion: Roche lobe (q = M_*/M_BH = 2) through L1, in the orbital plane, beyond the right end of the disk
q = 2.0
X, Y = np.meshgrid(np.linspace(-0.2, 1.9, 700), np.linspace(-0.9, 0.9, 600))
xc = q / (1 + q)                                                               # centre of mass (BH at 0, star at 1)
phi = -1 / np.hypot(X, Y) - q / np.hypot(X - 1, Y) - 0.5 * (1 + q) * ((X - xc) ** 2 + Y ** 2)
xl = np.linspace(0.05, 0.95, 20001); yl = -1 / xl - q / (1 - xl) - 0.5 * (1 + q) * (xl - xc) ** 2
x_l1 = xl[np.argmax(yl)]; phi_l1 = yl.max()
a_sep = (R_OUT + 0.3) / x_l1                                                 # L1 just beyond the disk's rim
cs = plt.figure().add_subplot().contour(X, Y, phi, [phi_l1 - 1e-4]); plt.close()
lobe = max((p for p in cs.allsegs[0]), key=lambda p: p[:, 0].mean())           # the star's lobe
lobe = lobe[lobe[:, 0] > x_l1 - 1e-3]
t_o, n_o = along(I_ORB), unit(I_ORB)
SHRINK = 0.27                                                                  # lobe drawn shrunk about L1 (not to scale)
lx = x_l1 + SHRINK * (lobe[:, 0:1] - x_l1); ly = SHRINK * lobe[:, 1:2]
L = a_sep * (lx * t_o + ly * n_o)
ax.add_patch(Polygon(L, closed=True, fc='#dfe7f3', ec='#8aa0bf', lw=0.6, zorder=2))
cstar = a_sep * 1.0 * t_o
ax.text(*(a_sep * (x_l1 + SHRINK * 0.62) * t_o + n_o * 0.62), 'companion', ha='center', va='bottom', fontsize=7, color='#4a5f80', zorder=3)

# planes: orbital (green dashed) and black-hole equator (purple dotted)
for v, col, ls, ext in ((t_o, GREEN, (0, (4, 2.5)), (-3.6, 4.6)), (along(I_IN), PURPLE, (0, (1, 1.6)), (-1.7, 1.7))):
    ax.plot([v[0] * ext[0], v[0] * ext[1]], [v[1] * ext[0], v[1] * ext[1]], color=col, lw=0.8, ls=ls, zorder=4)

# the disk (two halves), warp ring marked
for sgn in (1, -1):
    ax.add_patch(Polygon(disk_half(sgn), closed=True, fc=DISK, ec=DISKEDGE, lw=0.6, zorder=3))
ax.plot(0, 0, 'o', ms=3.2, color=S.INK, zorder=6)

# line of sight, L_orb, S_BH
def arrow(v, length, col, lw=1.1, ls='-', z=7):
    ax.add_patch(FancyArrowPatch((0, 0), tuple(v * length), arrowstyle='-|>', mutation_scale=7, color=col, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0, zorder=z))

arrow(np.array([0, 1]), 4.2, S.INK, lw=0.9)
arrow(unit(I_ORB), 3.4, GREEN)
arrow(unit(I_IN), 2.95, PURPLE)
ax.text(0.08, 4.25, 'to observer', ha='left', va='top', fontsize=7, color=S.INK)
ax.text(*(unit(I_ORB) * 3.47 + np.array([-0.05, 0.02])), r'$\mathbf{L}_{\rm orb}$', ha='center', va='bottom', fontsize=8, color=GREEN)
ax.text(*(unit(I_IN) * 2.95 + np.array([-0.08, 0.0])), r'$\mathbf{S}_{\rm BH}$', ha='right', va='bottom', fontsize=8, color=PURPLE)
ax.text(*(unit(I_IN) * 2.95 + np.array([-0.08, -0.33])), 'jet', ha='right', va='bottom', fontsize=7, color=PURPLE)

# angles
def arc(r, a0, a1, col, label, lpos, **kw):
    ax.add_patch(Arc((0, 0), 2 * r, 2 * r, theta1=90 + a0, theta2=90 + a1, color=col, lw=0.8, zorder=5))
    am = np.radians(90 + 0.5 * (a0 + a1))
    ax.text(*(np.array([np.cos(am), np.sin(am)]) * (r + lpos)), label, ha='center', va='center', fontsize=8, color=col, **kw)

arc(1.4, 0, I_ORB, GREEN, r'$i_{\rm orb}$', 0.28)
arc(2.1, 0, I_IN, PURPLE, r'$i_{\rm in}$', 0.25)
arc(2.6, I_ORB, I_IN, S.ORANGE, r'$\beta$', 0.18)

# labels for the disk
ax.annotate('outer disk\n(orbital plane)', linespacing=1.0, xy=tuple(-cen[480] - nrm[480] * half[480]), xytext=(-3.2, -0.55), fontsize=7, color=GREEN,
            ha='left', va='center', arrowprops=dict(arrowstyle='-', color=GREEN, lw=0.5, shrinkA=1, shrinkB=1), zorder=8)
ax.annotate('inner disk\n(BH equator)', linespacing=1.0, xy=tuple(cen[110] - nrm[110] * half[110]), xytext=(0.75, -0.75), fontsize=7,
            color=PURPLE, ha='left', va='center',
            arrowprops=dict(arrowstyle='-', color=PURPLE, lw=0.5, shrinkA=1, shrinkB=1), zorder=8)
k = np.argmin(abs(s - R_WARP))
ax.annotate('warp', xy=tuple(-cen[k] - nrm[k] * half[k]), xytext=(-0.55, -1.15), fontsize=7, color=S.INK2, ha='center',
            va='center', arrowprops=dict(arrowstyle='-', color=S.INK2, lw=0.5, shrinkA=1, shrinkB=1), zorder=8)

S.save(fig, 'diskgeom')
