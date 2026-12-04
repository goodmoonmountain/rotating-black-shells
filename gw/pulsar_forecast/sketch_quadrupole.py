"""Sketch for back_of_envelope.md: (a) the orbit elements and the two secular turnings caused by the quadrupole,
(b) how a turning of the orbit by dphi changes the arrival time. Schematic, angles exaggerated.
    source ~/.venvs/blackshell/bin/activate && python3 gw/pulsar_forecast/sketch_quadrupole.py
Writes results/sketch_quadrupole.{pdf,png}.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "docs", "figures", "shared"))
import plotstyle as S
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def Rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
az, el = np.radians(-60), np.radians(28)                       # viewing direction
E1 = np.array([-np.sin(az), np.cos(az), 0]); E2 = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
P = lambda X: (np.atleast_2d(X) @ E1, np.atleast_2d(X) @ E2)

def orbit(Om, th, om, e=0.45, p=0.85, n=400):
    f = np.linspace(0, 2 * np.pi, n); r = p / (1 + e * np.cos(f))
    return (Rz(Om) @ Rx(th) @ Rz(om) @ np.vstack([r * np.cos(f), r * np.sin(f), 0 * f])).T, Rz(Om) @ Rx(th) @ Rz(om)

def arrow(ax, a, b, col, lw=1.0, ms=8, ls="-", cs="arc3"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, ls=ls, connectionstyle=cs))

def arc(ax, R, c, r0, a0, a1, col, n=60, lw=1.0, head=True, label=None, lpos=None):
    t = np.linspace(a0, a1, n); X = np.array([c + r0 * (R @ np.array([np.cos(x), np.sin(x), 0])) for x in t])
    x, y = P(X); ax.plot(x[:-1], y[:-1], color=col, lw=lw)
    if head: arrow(ax, (x[-3], y[-3]), (x[-1], y[-1]), col, lw=lw)
    return x, y

S.setup()
fig, (A, B) = plt.subplots(1, 2, figsize=(S.WIDE, 3.3), gridspec_kw=dict(width_ratios=[1.25, 1]))
Om, th, om = np.radians(40), np.radians(40), np.radians(215)
dOm, dom = np.radians(25), np.radians(22)                      # exaggerated turnings
O = np.zeros(3)

# equatorial plane of the spin
t = np.linspace(0, 2 * np.pi, 200); x, y = P(np.c_[1.9 * np.cos(t), 1.9 * np.sin(t), 0 * t])
A.fill(x, y, color=S.GRID, alpha=0.5, lw=0); A.plot(x, y, color=S.INK2, lw=0.5)
A.text(*[v[0] for v in P([1.25, -1.6, 0])], "equator of the spin", fontsize=6.5, color=S.INK2)
# reference direction and node line
for X, s, c, ls in (([1.9, 0, 0], "", S.INK2, ":"),):
    x, y = P(np.array([O, X])); A.plot(x, y, ls, color=c, lw=0.7)
nod = Rz(Om) @ np.array([1, 0, 0]); x, y = P(np.array([-1.9 * nod, 1.9 * nod])); A.plot(x, y, "--", color=S.INK2, lw=0.7)
A.text(*[v[0] + d for v, d in zip(P(1.95 * nod), (0.02, -0.05))], "node line", fontsize=6.5, color=S.INK2)
arc(A, np.eye(3), O, 0.65, 0, Om, S.INK, head=False); A.text(*[v[0] for v in P(0.75 * Rz(Om / 2) @ [1, 0, 0])], r"$\Omega$", fontsize=8)
# spin axis
x, y = P(np.array([O, [0, 0, 2.0]])); arrow(A, (x[0], y[0]), (x[1], y[1]), S.INK, lw=1.4, ms=10)
A.text(x[1] + 0.05, y[1], r"spin $\hat s$" + "\n" + r"($M_2=qM^3$)", fontsize=7, va="top")
# orbit, its normal, pericentre
X, R = orbit(Om, th, om); x, y = P(X); A.plot(x, y, color=S.BLUE, lw=1.5)
h = R @ np.array([0, 0, 1]); x2, y2 = P(np.array([O, 2.1 * h])); arrow(A, (x2[0], y2[0]), (x2[1], y2[1]), S.BLUE, lw=1.2)
A.text(x2[1] + 0.06, y2[1] - 0.02, r"orbit normal $\hat h$", fontsize=7, color=S.BLUE, ha="left", bbox=dict(fc="white", ec="none", pad=0.5))
# angle theta between s and h
Rth = Rz(Om) @ Rz(np.pi / 2) @ Rx(0) ; u = np.cross([0, 0, 1], h); u /= np.linalg.norm(u)
tt = np.linspace(0, th, 30); Xa = np.array([1.45 * (np.cos(a) * np.array([0, 0, 1]) + np.sin(a) * (h - np.cos(th) * np.array([0, 0, 1])) / np.sin(th)) for a in tt])
xa, ya = P(Xa); A.plot(xa, ya, color=S.INK, lw=0.8); A.text(xa[15] + 0.02, ya[15] + 0.05, r"$\theta$", fontsize=8)
peri = X[0]; xp, yp = P(peri); A.plot(xp, yp, "o", color=S.BLUE, ms=3.5)
A.text(xp[0] - 0.08, yp[0] + 0.02, "pericentre", ha="right", fontsize=6.5, color=S.BLUE)
x, y = P(np.array([O, peri])); A.plot(x, y, color=S.BLUE, lw=0.6)
arc(A, Rz(Om) @ Rx(th), O, 0.4, 0, om, S.BLUE, head=False); A.text(*[v[0] for v in P(0.48 * Rz(Om) @ Rx(th) @ Rz(om / 2) @ [1, 0, 0])], r"$\omega$", fontsize=8, color=S.BLUE)
# turned orbit (one orbit later, exaggerated)
X2, R2 = orbit(Om + dOm, th, om + dom); x, y = P(X2); A.plot(x, y, color=S.ORANGE, lw=1.0, ls="--")
# turning arrows
arc(A, np.eye(3), np.array([0, 0, 1.55]), 0.28, np.radians(200), np.radians(470), S.RED, lw=1.1)
A.text(-0.45, 1.75, r"$\Delta\Omega$: plane turns" + "\n" + r"about $\hat s$", fontsize=6.5, color=S.RED, ha="right", va="center")
arc(A, R, O, 0.85 / 1.45 + 0.12, 0, dom, S.RED, lw=1.1)
xq, yq = P(R @ Rz(dom) @ [0.82, 0, 0]); A.text(xq[0] - 0.1, yq[0] - 0.05, r"$\Delta\omega$: pericentre turns" + "\n" + "within the plane", ha="right", va="top", fontsize=6.5, color=S.RED)
A.plot(0, 0, "o", color=S.INK, ms=4); A.text(-0.05, -0.17, "Sgr A*", fontsize=6.5, ha="right")
A.set_aspect("equal"); A.axis("off"); A.set_xlim(-2.1, 2.3); A.set_ylim(-1.55, 2.05)
S.panel_label(A, "(a)", x=0.0, y=1.0)

# (b) effect on the arrival time, in the orbital plane; observer far to the right
e, p = 0.45, 1.0; f = np.linspace(0, 2 * np.pi, 400); r = p / (1 + e * np.cos(f)); dphi = np.radians(22)
B.plot(r * np.cos(f), r * np.sin(f), color=S.BLUE, lw=1.5, label="orbit")
B.plot(r * np.cos(f + dphi), r * np.sin(f + dphi), color=S.ORANGE, lw=1.0, ls="--", label=r"orbit turned by $\delta\phi$")
B.plot(0, 0, "o", color=S.INK, ms=4); B.text(0.05, -0.15, "Sgr A*", fontsize=6.5)
f0 = np.radians(80); r0 = p / (1 + e * np.cos(f0)); x0 = r0 * np.array([np.cos(f0), np.sin(f0)])
x1 = r0 * np.array([np.cos(f0 + dphi), np.sin(f0 + dphi)])
B.plot([0, x0[0]], [0, x0[1]], color=S.INK2, lw=0.5); B.plot([0, x1[0]], [0, x1[1]], color=S.INK2, lw=0.5)
B.plot(*x0, "o", color=S.BLUE, ms=4); B.plot(*x1, "o", color=S.ORANGE, ms=4)
B.text(0.12, 0.45, r"$\delta\phi$", fontsize=8, ha="left")
arrow(B, x0, x1, S.RED, lw=1.2); B.text(x0[0] + 0.12, x0[1] - 0.02, r"$\delta\mathbf{x}\approx r\,\delta\phi$", fontsize=7.5, color=S.RED, ha="left", va="top")
xr = 1.75
B.plot([x1[0], x1[0]], [x1[1], x1[1] + 0.35], ":", color=S.INK2, lw=0.6); B.plot([x0[0], x0[0]], [x0[1], x0[1] + 0.35], ":", color=S.INK2, lw=0.6)
B.annotate("", (x0[0], x0[1] + 0.3), (x1[0], x1[1] + 0.3), arrowprops=dict(arrowstyle="<->", color=S.RED, lw=1.0))
B.text(x0[0] + 0.12, x0[1] + 0.3, r"$c\,\delta t=\hat n\cdot\delta\mathbf{x}$", fontsize=7.5, color=S.RED, ha="left", va="center")
arrow(B, (1.3, 0.0), (2.1, 0.0), S.INK, lw=1.2, ms=10)
B.text(1.7, 0.08, "to observer", fontsize=6.5, ha="center", va="bottom"); B.text(1.7, -0.08, r"$\hat n$", fontsize=7.5, ha="center", va="top")
B.text(-1.9, -1.35, r"one orbit: $\delta t\sim (a/c)\,\delta\phi$" + "\n" + r"after $N_{\rm orb}$ orbits: $\delta t\sim (a/c)\,N_{\rm orb}\,\Delta\phi_Q$",
       fontsize=7, va="top")
B.set_aspect("equal"); B.axis("off"); B.set_xlim(-2.0, 2.2); B.set_ylim(-1.95, 1.6)
B.legend(loc="upper left", fontsize=6.5, frameon=False, bbox_to_anchor=(0.02, 0.97))
S.panel_label(B, "(b)", x=0.0, y=1.0)
fig.tight_layout(w_pad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "results", f"sketch_quadrupole.{ext}"), dpi=220)
