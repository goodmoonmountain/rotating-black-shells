"""Electromagnetic paper, Fig. fig:winding (Appendix A2): winding of ZAMO lines by the current-type tide W, chi = 0.9.
Lines of ZAMOs that start as meridians (constant phi) at t = 0 are carried around the axis at the ZAMO angular velocity.
Relative to the rigid rotation Omega (W = 0 at the boundary equator) a ZAMO at polar angle Theta turns by -W(Theta) t.
We show the lines after the time t at which the ZAMOs at the boundary poles have fallen behind by LAG0 degrees.
(a) t = 0, (b) boundary of the AdS interior (u = 1), (c) the sphere u = 2 rho/pi = 0.55 inside (interior omega, same t).
Data: tidal_ads/figures/electromagnetic/tides_data.csv, adsinterior_data.csv (chi = 0.9). Nothing is solved here.
Writes electromagnetic/winding.{pdf,png} and winding_data.{csv,md}.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_winding_thermal.py"""
import os, sys, csv
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FIG = os.path.join(REPO, 'tidal_ads', 'figures', 'electromagnetic'); OUT = FIG
T = [r for r in csv.DictReader(open(os.path.join(FIG, 'tides_data.csv'))) if r['chi'] == '0.900000']
thB = np.array([float(r['Theta_deg']) for r in T]); wB = np.array([float(r['W_over_Omega']) for r in T])
o = np.argsort(thB); thB, wB = thB[o], wB[o]; WPOLE = wB[0]
fB = lambda th: np.interp(np.minimum(th, 180 - th), thB, wB) / WPOLE
A = [r for r in csv.DictReader(open(os.path.join(FIG, 'adsinterior_data.csv'))) if r['chi'] == '0.9']
us = np.array(sorted(set(float(r['u=2rho/pi']) for r in A))); U_IN = us[np.abs(us - 0.55).argmin()]
Ai = sorted([r for r in A if float(r['u=2rho/pi']) == U_IN], key=lambda r: float(r['theta']))
thI = np.degrees([float(r['theta']) for r in Ai]); wI = np.array([float(r['omega_over_W_pole']) for r in Ai])
fI = lambda th: np.interp(np.minimum(th, 180 - th), thI, wI)
LAG0 = 120.0                                         # lag of the boundary-pole ZAMOs (deg) at the time shown
EL = np.radians(20.0)
def proj(X, Y, Z): return X, Z * np.cos(EL) + Y * np.sin(EL), -Y * np.cos(EL) + Z * np.sin(EL)
th = np.linspace(0.5, 179.5, 400)
PH0 = np.radians(-90 + np.arange(0, 360, 45))

def sphere(ax, r, lagfun, col, frame=True):
    t = np.linspace(0, 2 * np.pi, 400)
    if frame: ax.plot(r * np.cos(t), r * np.sin(t), color=S.INK, lw=0.9)
    sx, sy, d = proj(r * np.cos(t), r * np.sin(t), 0 * t)           # equator
    ax.plot(np.where(d >= 0, sx, np.nan), np.where(d >= 0, sy, np.nan), color=S.GRID, lw=0.6)
    lag = np.radians(lagfun(th)); tr = np.radians(th)
    for k, p0 in enumerate(PH0):
        p = p0 - lag                                                 # behind the rigid rotation
        X, Y, Z = r * np.sin(tr) * np.cos(p), r * np.sin(tr) * np.sin(p), r * np.cos(tr)
        sx, sy, d = proj(X, Y, Z)
        ax.plot(np.where(d >= 0, sx, np.nan), np.where(d >= 0, sy, np.nan), color=col, lw=0.8 if k else 1.6)
        ax.plot(np.where(d < 0, sx, np.nan), np.where(d < 0, sy, np.nan), color=col, lw=0.4, alpha=0.25)

S.setup()
fig, axs = plt.subplots(1, 3, figsize=(S.COL, 1.42))
fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.02, wspace=0.04)
sphere(axs[0], 1.0, lambda th: 0 * th, S.INK2)
sphere(axs[1], 1.0, lambda th: LAG0 * fB(th), S.BLUE)
axs[2].plot(np.cos(np.linspace(0, 7, 300)), np.sin(np.linspace(0, 7, 300)), color=S.GRID, lw=0.7, ls='--')
sphere(axs[2], U_IN, lambda th: LAG0 * fI(th), S.ORANGE)
for ax in axs:
    # rotation arrow above the pole, as in Fig. 1: the arc passes in front of the axis and leaves its gap behind it
    # (phi = +90 deg is the far side here); it runs in the sense of Omega, so the head sits at the back, short of the gap
    GAP = np.radians(18.0); p = np.linspace(np.pi / 2 + GAP, np.pi / 2 + 2 * np.pi - GAP, 160)
    x, y, _ = proj(0.28 * np.cos(p), 0.28 * np.sin(p), 1.36 + 0 * p)
    ax.plot(x[:-3], y[:-3], color=S.INK2, lw=0.8); ax.annotate('', xy=(x[-1], y[-1]), xytext=(x[-4], y[-4]),
        arrowprops=dict(arrowstyle='-|>,head_length=0.3,head_width=0.15', color=S.INK2, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(0.36, 1.25, r'$\Omega$', fontsize=7, color=S.INK2, va='center')
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.42); ax.set_aspect('equal'); ax.axis('off')
axs[0].set_title(r'boundary, $t=0$', fontsize=6.5, pad=1)
axs[1].set_title(r'boundary, later', fontsize=6.5, pad=1)
axs[2].set_title(r'inside, same $t$', fontsize=6.5, pad=1)
for a, l in zip(axs, '(a) (b) (c)'.split()): S.panel_label(a, l, x=-0.02, y=1.10, fontsize=7)
for ext in ('pdf', 'png'): fig.savefig(os.path.join(OUT, f'winding.{ext}'), dpi=250 if ext == 'png' else None)
with open(os.path.join(OUT, 'winding_data.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['chi', 'u', 'polar_angle_deg', 'value_over_W_pole', 'lag_deg_at_shown_t'])
    for t_ in range(0, 181, 5):
        w.writerow(['0.9', '1', t_, f'{fB(t_):.6f}', f'{LAG0 * fB(t_):.3f}'])
    for t_ in range(0, 181, 5):
        w.writerow(['0.9', f'{U_IN:.6f}', t_, f'{fI(t_):.6f}', f'{LAG0 * fI(t_):.3f}'])

TURNS = LAG0 / abs(WPOLE) / 360.0
with open(os.path.join(OUT, 'winding_data.md'), 'w') as fh:
    fh.write(f"""# Fig. winding: ZAMO lines wound by the tide W (chi = 0.9)

Source: tides_data.csv (W/Omega on the boundary) and adsinterior_data.csv (interior omega/W_pole), chi = 0.9;
script tidal_ads/figures/fig_winding_thermal.py. Every plotted lag is in winding_data.csv (both hemispheres are equal by symmetry).

W_pole/Omega = {WPOLE:.6f}; shown time: boundary-pole lag {LAG0:.0f} deg, i.e. Omega t = {LAG0/abs(WPOLE):.1f} deg = {TURNS:.2f} rigid turns.
Inner sphere: u = 2 rho/pi = {U_IN:.6f}. Lines start at phi = -90 + 45 k deg (k = 0 drawn thick).

| polar angle (deg) | W/W_pole, boundary | lag (deg), boundary | omega/W_pole, u = {U_IN:.2f} | lag (deg), u = {U_IN:.2f} |
|---|---|---|---|---|
""")
    for t_ in range(0, 91, 15):
        fh.write(f"| {t_} | {fB(t_):.4f} | {LAG0*fB(t_):.1f} | {fI(t_):.4f} | {LAG0*fI(t_):.1f} |\n")
print('turns', TURNS)
