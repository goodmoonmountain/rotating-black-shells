"""First figure of back_of_envelope.md, in the style of viz/pulsar_angles_movie.py.
(a) 3D view of a pulsar orbit around the spinning black hole with every angle of the derivation: tilt theta (spin axis
    to orbit normal), node Omega (from a reference direction x in the spin equator), pericentre angle omega and the
    pulsar's angle u (both from the node line, in the orbital plane), vartheta (spin axis to the pulsar), the height
    z = r sin(theta) sin(u), and the two secular turnings by the quadrupole: Delta Omega about the spin axis and
    Delta omega about the orbit normal (dashed orange: the orbit one revolution later, turnings hugely exaggerated).
(b) why a turning of the orbit by delta phi changes the arrival time by about (a/c) delta phi.
    source ~/.venvs/blackshell/bin/activate && python3 gw/pulsar_forecast/sketch_orbit_3d.py
Writes results/sketch_orbit_3d.{pdf,png}.
"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
GS = dict(family="Gill Sans", weight="bold")
FG, FG2, MUTED, LINE = "#111827", "#4b5563", "#8a93a6", "#c4cad6"
BLUE, RED, ORANGE, GREEN, PURPLE, GRAYF = "#1f77b4", "#cc4778", "#f2844b", "#2a9d8f", "#6a3d9a", "#eef0f4"
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.bf": "STIXGeneral:bold", "mathtext.rm": "Gill Sans",
                     "mathtext.it": "STIXGeneral:italic"})


def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def Rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


TH, OM, OMG, U = np.radians(40), np.radians(40), np.radians(330), np.radians(120)   # tilt, node, pericentre, pulsar
E, PP = 0.4, 1.15
DOM, DOMG = np.radians(25), np.radians(25)                     # exaggerated turnings per orbit
az, el = np.radians(65) + OM, np.radians(22)
E1 = np.array([-np.sin(az), np.cos(az), 0]); E2 = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
P = lambda X: (np.atleast_2d(X) @ E1, np.atleast_2d(X) @ E2)
S = np.array([0, 0, 1.0]); O = np.zeros(3)


def frame(Om, om):
    return Rz(Om) @ Rx(TH), Rz(Om) @ Rx(TH) @ Rz(om)          # node frame, pericentre frame


def rad(f): return PP / (1 + E * np.cos(f))


def arrow2(ax, a, b, col, lw=2.6, ms=20, z=5):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, shrinkA=0, shrinkB=0, zorder=z))


def vec(ax, X, col, lw=2.6, ms=20):
    x, y = P(np.array([O, X])); arrow2(ax, (x[0], y[0]), (x[1], y[1]), col, lw, ms)


def arc_great(ax, a, b, r, col, lw=2.0):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b); w = np.arccos(np.clip(a @ b, -1, 1))
    t = np.linspace(0, 1, 60); X = np.array([r * (np.sin((1 - s) * w) * a + np.sin(s * w) * b) / np.sin(w) for s in t])
    x, y = P(X); ax.plot(x, y, color=col, lw=lw, zorder=4); return x[30], y[30]


def arc_plane(ax, R, c, r, a0, a1, col, lw=2.0, head=False, z=4):
    t = np.linspace(a0, a1, 80); X = np.array([c + R @ np.array([r * np.cos(x), r * np.sin(x), 0]) for x in t])
    x, y = P(X); ax.plot(x[:-2] if head else x, y[:-2] if head else y, color=col, lw=lw, zorder=z)
    if head: arrow2(ax, (x[-4], y[-4]), (x[-1], y[-1]), col, lw, 16, z)
    return x[40], y[40]


def lab(ax, X, s, col, dx=0.0, dy=0.0, fs=15, ha="center", va="center", bg=False, **kw):
    x, y = P(X); kw.update(GS if not s.startswith("$") else {})
    if bg: kw["bbox"] = dict(fc="white", ec="none", pad=0.6, alpha=0.85)
    ax.text(x[0] + dx, y[0] + dy, s, color=col, fontsize=fs, ha=ha, va=va, zorder=9, **kw)


def base(A, turned=False):
    c = np.linspace(0, 2 * np.pi, 300)
    x, y = P(np.c_[2.2 * np.cos(c), 2.2 * np.sin(c), 0 * c]); A.fill(x, y, color=GRAYF, lw=0, zorder=0); A.plot(x, y, color=LINE, lw=1.2, zorder=0)
    A.text(1.9, -0.95, "equator\nof the spin", color=MUTED, fontsize=15, ha="center", va="top", **GS)
    Rn, Rp = frame(OM, OMG)
    X = np.array([Rp @ np.array([rad(f) * np.cos(f), rad(f) * np.sin(f), 0]) for f in c]); x, y = P(X); A.plot(x, y, color=BLUE, lw=3.0, zorder=2)
    vec(A, 2.05 * S, FG, 3.0, 22); lab(A, 2.12 * S, r"spin axis $\mathbf{\hat s}$", FG, fs=19, va="bottom")
    x, y = P(O); A.plot(x, y, "o", color=FG, ms=13, zorder=8); A.text(x[0] + 0.07, y[0] - 0.07, "Sgr A*", color=FG, fontsize=15, va="top", zorder=9, **GS)
    A.axis("off"); A.set_aspect("equal"); A.set_xlim(-2.6, 2.6); A.set_ylim(-1.25, 2.45)
    return Rn, Rp


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "results", f"{name}.{ext}"), facecolor="white")
    plt.close(fig)


# ---------- picture 1 (3D, orbit seen nearly edge-on): the orbit's plane, the pulsar's direction, the turning of the plane
fig = plt.figure(figsize=(10, 8.4), dpi=120, facecolor="white"); A = fig.add_axes([0, 0, 1, 1]); Rn, Rp = base(A)
x, y = P(np.array([O, [2.2, 0, 0]])); A.plot(x, y, ":", color=FG2, lw=1.3, zorder=1); lab(A, [2.3, 0, 0], "reference\ndirection", FG2, dx=0.05, fs=14, ha="left")
nod = Rz(OM) @ np.array([1, 0, 0])
x, y = P(np.array([-2.2 * nod, 2.2 * nod])); A.plot(x, y, "--", color=MUTED, lw=1.4, zorder=1); lab(A, 2.3 * nod, "node line", MUTED, dx=0.05, ha="left", fs=15)
m = arc_plane(A, np.eye(3), O, 1.6, 0, OM, FG2); A.text(m[0] + 0.05, m[1], r"$\mathbf{\Omega}$", color=FG2, fontsize=26, ha="left", va="center", zorder=9)
c = np.linspace(0, 2 * np.pi, 300); Rn2, Rp2 = frame(OM + DOM, OMG)
X2 = np.array([Rp2 @ np.array([rad(f) * np.cos(f), rad(f) * np.sin(f), 0]) for f in c]); x, y = P(X2); A.plot(x, y, "--", color=ORANGE, lw=1.8, zorder=2)
h = Rn @ S; vec(A, 1.75 * h, BLUE); lab(A, 1.85 * h, r"orbit normal $\mathbf{\hat h}$", BLUE, fs=19, va="bottom", ha="right")
m = arc_great(A, S, h, 1.0, BLUE); A.text(m[0], m[1] + 0.04, r"$\mathbf{\theta}$", color=BLUE, fontsize=28, ha="center", va="bottom", zorder=9)
xp = Rn @ np.array([rad(U - OMG) * np.cos(U), rad(U - OMG) * np.sin(U), 0])
vec(A, xp, RED, 2.6, 20)
m = arc_great(A, S, xp, 0.7, RED); A.text(m[0] + 0.05, m[1] + 0.03, r"$\mathbf{\vartheta}$", color=RED, fontsize=28, ha="left", va="bottom", zorder=9)
foot = np.array([xp[0], xp[1], 0]); x, y = P(np.array([xp, foot])); A.plot(x, y, ":", color=RED, lw=2.4, zorder=3)
x, y = P(np.array([O, foot])); A.plot(x, y, ":", color=MUTED, lw=1.1, zorder=1)
x, y = P(xp); A.plot(x, y, "o", color=RED, ms=17, mec="white", mew=1.5, zorder=8)
lab(A, xp, "pulsar", RED, dx=0.12, dy=0.05, ha="left", va="bottom", fs=18)
lab(A, 0.5 * (xp + foot), r"height $\mathbf{z}$", RED, dx=0.08, ha="left", fs=17, bg=True)
arc_plane(A, np.eye(3), 1.65 * S, 0.3, np.radians(200), np.radians(480), ORANGE, lw=2.2, head=True)
lab(A, 1.65 * S, r"$\mathbf{\Delta\Omega}$: plane turns" + "\n" + r"about $\mathbf{\hat s}$", ORANGE, dx=0.38, ha="left", fs=17)
A.plot([-2.5, -2.2], [2.35, 2.35], color=BLUE, lw=3.0); A.text(-2.12, 2.35, "orbit now", color=FG, fontsize=15, va="center", **GS)
A.plot([-2.5, -2.2], [2.2, 2.2], "--", color=ORANGE, lw=1.8)
A.text(-2.12, 2.2, r"plane turned by $\mathbf{\Delta\Omega}$" + "\n(exaggerated)", color=FG, fontsize=15, va="top", **GS)
save(fig, "sketch_orbit_where")

# ---------- picture 2 (2D, the orbital plane seen face-on): shape of the ellipse, where the pulsar is, turning in the plane
fig = plt.figure(figsize=(10, 8.4), dpi=120, facecolor="white"); B = fig.add_axes([0.02, 0.02, 0.96, 0.96]); B.axis("off"); B.set_aspect("equal")
a_ = PP / (1 - E**2); om2 = np.radians(30)        # pericentre direction drawn at 30 deg from the node line
c = np.linspace(0, 2 * np.pi, 400); rr = rad(c)
B.plot(rr * np.cos(c + om2), rr * np.sin(c + om2), color=BLUE, lw=3.0)
B.plot(rr * np.cos(c + om2 + DOMG), rr * np.sin(c + om2 + DOMG), "--", color=ORANGE, lw=1.8)
B.plot([-2.3, 2.3], [0, 0], "--", color=MUTED, lw=1.4); B.text(2.32, 0, "node line", color=MUTED, fontsize=15, va="center", **GS)
B.text(2.32, -0.13, "(ascending node)", color=MUTED, fontsize=12, va="top", **GS)
d = np.array([np.cos(om2), np.sin(om2)]); dn = np.array([-np.sin(om2), np.cos(om2)])
peri = rad(0) * d; apo = -rad(np.pi) * d; cen = 0.5 * (peri + apo)
B.plot([apo[0], peri[0]], [apo[1], peri[1]], color=PURPLE, lw=1.2, ls=(0, (4, 3)))
B.plot([cen[0], peri[0]], [cen[1], peri[1]] , color=PURPLE, lw=2.6); B.plot(*cen, "o", color=PURPLE, ms=8)
B.text(*(cen + 0.25 * (peri - cen) - 0.15 * dn), r"$\mathbf{a}$", color=PURPLE, fontsize=26, ha="center", va="center")
B.text(cen[0] - 0.05, cen[1] - 0.12, "centre of\nthe ellipse", color=PURPLE, fontsize=14, ha="center", va="top", **GS)
pl = PP * dn; B.plot([0, pl[0]], [0, pl[1]], color=PURPLE, lw=2.6); B.plot(*pl, "o", color=PURPLE, ms=8)
B.text(pl[0] - 0.08, pl[1] + 0.06, "f = 90°", color=PURPLE, fontsize=14, ha="right", va="bottom", **GS)
B.text(*(0.6 * pl - 0.12 * d), r"$\mathbf{p}$", color=PURPLE, fontsize=26, ha="right", va="center")
B.plot(*peri, "o", color=GREEN, ms=13, zorder=6); B.text(peri[0] + 0.1, peri[1], "pericentre\n(closest point, f = 0)", color=GREEN, fontsize=15, va="center", **GS)
B.plot(*apo, "o", color=GREEN, ms=9, zorder=6); B.text(apo[0] - 0.08, apo[1] - 0.05, "farthest point\n(f = 180°)", color=GREEN, fontsize=14, ha="right", va="top", **GS)
t = np.linspace(0, om2, 40); B.plot(0.55 * np.cos(t), 0.55 * np.sin(t), color=GREEN, lw=2.0)
B.text(0.62 * np.cos(om2 / 2), 0.62 * np.sin(om2 / 2), r"$\mathbf{\omega}$", color=GREEN, fontsize=26, va="center")
fp = np.radians(145); xp2 = rad(fp) * np.array([np.cos(fp + om2), np.sin(fp + om2)])
arrow2(B, (0, 0), tuple(xp2), RED, 2.6, 20); B.plot(*xp2, "o", color=RED, ms=17, mec="white", mew=1.5, zorder=8)
B.text(xp2[0] - 0.1, xp2[1] + 0.05, "pulsar", color=RED, fontsize=18, ha="right", va="bottom", **GS)
B.text(*(0.55 * xp2 + np.array([0.1, 0.05])), r"$\mathbf{r}$", color=RED, fontsize=26, ha="left")
t = np.linspace(om2, om2 + fp, 60); B.plot(0.95 * np.cos(t), 0.95 * np.sin(t), color=GREEN, lw=2.0)
B.text(1.05 * np.cos(om2 + fp / 2), 1.05 * np.sin(om2 + fp / 2), r"$\mathbf{f}$", color=GREEN, fontsize=26, ha="center", va="center")
t = np.linspace(0, om2 + fp, 80); B.plot(0.32 * np.cos(t), 0.32 * np.sin(t), color=FG, lw=2.0)
B.text(0.42 * np.cos((om2 + fp) * 0.82), 0.42 * np.sin((om2 + fp) * 0.82), r"$\mathbf{u}$", color=FG, fontsize=26, ha="center", va="center")
t = np.linspace(om2, om2 + DOMG, 30); rr2 = rad(0) + 0.18
B.plot(rr2 * np.cos(t[:-2]), rr2 * np.sin(t[:-2]), color=ORANGE, lw=2.2)
arrow2(B, (rr2 * np.cos(t[-4]), rr2 * np.sin(t[-4])), (rr2 * np.cos(t[-1]), rr2 * np.sin(t[-1])), ORANGE, 2.2, 16)
B.text(rr2 * np.cos(t[-1]) + 0.08, rr2 * np.sin(t[-1]) + 0.05, r"$\mathbf{\Delta\omega}$: pericentre turns" + "\n" + "in the plane", color=ORANGE, fontsize=16, va="bottom", **GS)
B.plot(0, 0, "o", color=FG, ms=13, zorder=8); B.text(0.08, -0.1, "Sgr A*", color=FG, fontsize=15, va="top", **GS)
B.text(-2.6, 2.05, "the orbital plane, seen face-on", color=FG, fontsize=16, va="top", **GS)
for k, (sym, txt, col) in enumerate([(r"$\mathbf{\omega}$", "from node line to pericentre", GREEN), (r"$\mathbf{f}$", "from pericentre to pulsar", GREEN),
                                     (r"$\mathbf{u}$", r"from node line to pulsar (= $\mathbf{\omega+f}$)", FG), (r"$\mathbf{a}$", "half the long axis", PURPLE),
                                     (r"$\mathbf{p}$", "distance at f = 90°", PURPLE), (r"$\mathbf{r}$", "distance now", RED)]):
    B.text(1.0, -1.0 - 0.24 * k, sym, color=col, fontsize=18, va="center")
    B.text(1.62, -1.0 - 0.24 * k, txt, color=col, fontsize=14, va="center", **GS)
B.set_xlim(-2.65, 3.75); B.set_ylim(-2.3, 2.1)
save(fig, "sketch_orbit_pulsar")

# ---------- picture 3: why a turning of the orbit changes the arrival time
fig = plt.figure(figsize=(9, 7.6), dpi=120, facecolor="white"); B = fig.add_axes([0.02, 0.02, 0.96, 0.96]); B.axis("off"); B.set_aspect("equal")
f = np.linspace(0, 2 * np.pi, 400); r = 1.0 / (1 + 0.45 * np.cos(f)); dphi = np.radians(22)
B.plot(r * np.cos(f), r * np.sin(f), color=BLUE, lw=3.0)
B.plot(r * np.cos(f + dphi), r * np.sin(f + dphi), "--", color=ORANGE, lw=1.8)
B.plot(0, 0, "o", color=FG, ms=12); B.text(0.06, -0.12, "Sgr A*", color=FG, fontsize=14, va="top", **GS)
f0 = np.radians(80); r0 = 1.0 / (1 + 0.45 * np.cos(f0)); x0 = r0 * np.array([np.cos(f0), np.sin(f0)]); x1 = r0 * np.array([np.cos(f0 + dphi), np.sin(f0 + dphi)])
B.plot([0, x0[0]], [0, x0[1]], color=MUTED, lw=1.0); B.plot([0, x1[0]], [0, x1[1]], color=MUTED, lw=1.0)
B.plot(*x0, "o", color=BLUE, ms=11, zorder=6); B.plot(*x1, "o", color=ORANGE, ms=11, zorder=6)
B.text(0.1, 0.42, r"$\mathbf{\delta\phi}$", color=FG, fontsize=20)
arrow2(B, tuple(x0), tuple(x1), RED, 2.2, 16); B.text(x0[0] + 0.1, x0[1] - 0.03, r"$\mathbf{\delta x\approx r\,\delta\phi}$", color=RED, fontsize=16, va="top")
B.plot([x0[0]] * 2, [x0[1], x0[1] + 0.35], ":", color=MUTED, lw=1.1); B.plot([x1[0]] * 2, [x1[1], x1[1] + 0.35], ":", color=MUTED, lw=1.1)
B.annotate("", (x0[0], x0[1] + 0.3), (x1[0], x1[1] + 0.3), arrowprops=dict(arrowstyle="<->", color=RED, lw=1.8))
B.text(x0[0] + 0.1, x0[1] + 0.3, r"$\mathbf{c\,\delta t=\hat n\cdot\delta x}$", color=RED, fontsize=16, va="center")
arrow2(B, (1.35, 0), (2.15, 0), FG, 2.6, 20); B.text(1.75, 0.08, "to observer", color=FG, fontsize=14, ha="center", va="bottom", **GS)
B.text(1.75, -0.08, r"$\mathbf{\hat n}$", color=FG, fontsize=18, ha="center", va="top")
B.plot([-1.95, -1.65], [1.45, 1.45], color=BLUE, lw=3.0); B.text(-1.58, 1.45, "orbit", color=FG, fontsize=14, va="center", **GS)
B.plot([-1.95, -1.65], [1.27, 1.27], "--", color=ORANGE, lw=1.8); B.text(-1.58, 1.27, r"turned by $\mathbf{\delta\phi}$", color=FG, fontsize=14, va="center", **GS)
B.text(-1.95, -1.4, r"one orbit:  $\mathbf{\delta t\sim(a/c)\,\delta\phi}$", color=FG, fontsize=15, va="center", **GS)
B.text(-1.95, -1.68, r"after $\mathbf{N_{\rm orb}}$ orbits:  $\mathbf{\delta t\sim(a/c)\,N_{\rm orb}\,\Delta\phi_Q}$", color=FG, fontsize=15, va="center", **GS)
B.set_xlim(-2.0, 2.3); B.set_ylim(-1.85, 1.6)
save(fig, "sketch_timing")
