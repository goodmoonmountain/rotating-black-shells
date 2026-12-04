"""Sketch of the angles in back_of_envelope.md: theta (spin axis to orbit normal, fixed) and vartheta (spin axis to the
pulsar's current position, changes along the orbit), with cos(vartheta) = sin(theta) sin(u).
    source ~/.venvs/blackshell/bin/activate && python3 gw/pulsar_forecast/sketch_angles.py
Writes results/sketch_angles.{pdf,png}.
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
az, el = np.radians(-70), np.radians(22)
E1 = np.array([-np.sin(az), np.cos(az), 0]); E2 = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
def P(X): X = np.atleast_2d(X); return X @ E1, X @ E2
def arrow(ax, a, b, col, lw=1.2, ms=9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, shrinkA=0, shrinkB=0))
def vec(ax, X, col, lw=1.3):
    x, y = P(np.array([np.zeros(3), X])); arrow(ax, (x[0], y[0]), (x[1], y[1]), col, lw)
def arc3(ax, a, b, r, col, lw=0.9):
    """arc of radius r from direction a to direction b (great circle), returns its midpoint in 2D"""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); w = np.arccos(np.clip(a @ b, -1, 1))
    t = np.linspace(0, 1, 50); X = np.array([r * (np.sin((1 - s) * w) * a + np.sin(s * w) * b) / np.sin(w) for s in t])
    x, y = P(X); ax.plot(x, y, color=col, lw=lw); return x[25], y[25]

S.setup()
fig, (A, B) = plt.subplots(1, 2, figsize=(S.WIDE, 3.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
th, u = np.radians(40), np.radians(60)
s = np.array([0, 0, 1.0]); R = Rx(th)                          # node line along x
h = R @ s; xp = R @ np.array([np.cos(u), np.sin(u), 0])         # unit orbit radius
# equator
t = np.linspace(0, 2 * np.pi, 200); x, y = P(np.c_[1.45 * np.cos(t), 1.45 * np.sin(t), 0 * t])
A.fill(x, y, color=S.GRID, alpha=0.55, lw=0); A.plot(x, y, color=S.INK2, lw=0.5)
A.text(*[v[0] for v in P([0.2, -1.55, 0])], "equator of the spin", fontsize=6.5, color=S.INK2, va="top")
# orbit (circle for clarity)
X = (R @ np.vstack([np.cos(t), np.sin(t), 0 * t])).T; x, y = P(X); A.plot(x, y, color=S.BLUE, lw=1.5)
# node line
x, y = P(np.array([[-1.5, 0, 0], [1.5, 0, 0]])); A.plot(x, y, "--", color=S.INK2, lw=0.7)
A.text(x[1] + 0.04, y[1] - 0.02, "node line\n($u=0$)", fontsize=6.5, color=S.INK2, va="top")
# vectors
vec(A, 1.75 * s, S.INK, 1.5); xs, ys = P(1.75 * s); A.text(xs[0] + 0.06, ys[0] - 0.02, r"spin axis $\hat s$", fontsize=7.5, va="top")
vec(A, 1.45 * h, S.BLUE, 1.3); xh, yh = P(1.45 * h); A.text(xh[0] - 0.05, yh[0] + 0.03, r"orbit normal $\hat h$", fontsize=7.5, color=S.BLUE, ha="right")
vec(A, xp, S.RED, 1.4)
xq, yq = P(xp); A.plot(xq, yq, "o", color=S.RED, ms=5, zorder=6)
A.text(xq[0] + 0.07, yq[0] + 0.02, r"pulsar now, at $\mathbf{x}$", fontsize=7, color=S.RED)
# height above equator
foot = np.array([xp[0], xp[1], 0]); x, y = P(np.array([xp, foot])); A.plot(x, y, ":", color=S.RED, lw=0.9)
x2, y2 = P(np.array([np.zeros(3), foot])); A.plot(x2, y2, ":", color=S.INK2, lw=0.6)
A.text(x[1] + 0.06, y[1] + 0.02, r"height $z=r\sin\theta\sin u$" + "\n" + r"$\cos\vartheta=z/r$", bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), fontsize=7, color=S.RED)
# angles
mx, my = arc3(A, s, h, 0.75, S.BLUE); A.text(mx - 0.03, my + 0.04, r"$\theta$", fontsize=9, color=S.BLUE, ha="right")
mx, my = arc3(A, s, xp, 0.45, S.RED); A.text(mx + 0.04, my + 0.03, r"$\vartheta$", fontsize=9, color=S.RED)
mx, my = arc3(A, np.array([1, 0, 0]), xp, 0.5, S.INK); A.text(mx + 0.03, my - 0.1, r"$u$", fontsize=9)
A.plot(0, 0, "o", color=S.INK, ms=4)
A.set_aspect("equal"); A.axis("off"); A.set_xlim(-1.7, 1.9); A.set_ylim(-1.75, 1.9)
S.panel_label(A, "(a)", x=0.0, y=1.0)
A.text(-1.7, -1.72, r"$\theta$: $\hat s$ to $\hat h$, fixed" + "\n" + r"$\vartheta$: $\hat s$ to the pulsar, changes along the orbit"
       + "\n" + r"$u$: pulsar's angle from the node, in the orbit", fontsize=7, va="bottom")

# (b) side view along the node line: orbit edge-on
B.axhline(0, color=S.INK2, lw=0.6); B.text(1.45, -0.06, "equator", fontsize=6.5, color=S.INK2, ha="right", va="top")
arrow(B, (0, 0), (0, 1.55), S.INK, 1.5); B.text(0.05, 1.55, r"$\hat s$", fontsize=8, va="top")
o = np.array([np.cos(th), np.sin(th)])                       # orbit plane, edge-on
B.plot([-1.25 * o[0], 1.25 * o[0]], [-1.25 * o[1], 1.25 * o[1]], color=S.BLUE, lw=1.5)
B.text(-1.25 * o[0], -1.25 * o[1] - 0.08, "orbit, seen edge-on", fontsize=6.5, color=S.BLUE, va="top")
hn = np.array([-np.sin(th), np.cos(th)]); arrow(B, (0, 0), tuple(1.3 * hn), S.BLUE, 1.3)
B.text(1.3 * hn[0] - 0.05, 1.3 * hn[1], r"$\hat h$", fontsize=8, color=S.BLUE, ha="right")
a = np.linspace(np.pi / 2, np.pi / 2 + th, 30); B.plot(0.6 * np.cos(a), 0.6 * np.sin(a), color=S.BLUE, lw=0.9)
B.text(0.66 * np.cos(np.pi / 2 + th / 2) - 0.02, 0.66 * np.sin(np.pi / 2 + th / 2), r"$\theta$", fontsize=9, color=S.BLUE, ha="right")
# highest point u = 90 deg
B.plot(*o, "o", color=S.RED, ms=5, zorder=6)
B.text(o[0] + 0.08, o[1] - 0.06, "highest point, $u=90^\\circ$:\n" + r"$\vartheta=90^\circ-\theta$", fontsize=7, va="top", color=S.RED)
a = np.linspace(th, np.pi / 2, 30); B.plot(0.42 * np.cos(a), 0.42 * np.sin(a), color=S.RED, lw=0.9)
B.text(0.47 * np.cos((th + np.pi / 2) / 2), 0.47 * np.sin((th + np.pi / 2) / 2), r"$\vartheta$", fontsize=9, color=S.RED)
# node u = 0 is the centre point in this view (along the line of sight)
B.text(0.06, -0.2, "nodes ($u=0,180^\\circ$) point out of the page:\nthere the pulsar is in the equator, $\\vartheta=90^\\circ$",
       fontsize=6.5, color=S.INK2, va="top")
B.plot(0, 0, "o", color=S.INK, ms=4)
B.set_aspect("equal"); B.axis("off"); B.set_xlim(-1.2, 1.7); B.set_ylim(-1.05, 1.7)
S.panel_label(B, "(b)", x=0.0, y=1.0)
fig.tight_layout(w_pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "results", f"sketch_angles.{ext}"), dpi=220)
