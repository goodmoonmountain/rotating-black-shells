"""Thermal-family version of paper Fig. fig:shape (adapted copy of docs/figures/shared/fig_shape_bl.py; same spins, same layout,
so the two figures can be set side by side).

Caption (draft):
  The thermal shell (blue, right halves) and the Kerr horizon (black, left halves) at chi = 0.5, 0.7 and 0.9, with the
  pure-AdS black shell of the same M and J as a faint outline (gray dashed). Top: meridional section in Boyer--Lindquist
  coordinates of Kerr, drawn at x = sqrt(r^2+a^2) sin(theta), z = r cos(theta), where the Kerr horizon appears oblate. Each
  shell is placed through its Weyl coordinates with Kerr's focal length, so that its equatorial radius is r_BL [Eq. (rbl)].
  Ergoregions red (the thermal shell's ergoregion appears at chi = 0.585, the pure-AdS shell's at 0.606). Bottom: isometric
  embeddings in flat space; red, the part of the thermal shell inside the ergoregion; faint dashed, the pure-AdS shell.
  Unlike the pure-AdS shell, which is intrinsically prolate (polar circumference longer than equatorial), the thermal shell
  is intrinsically oblate at every spin shown. Kerr's polar caps cannot be embedded above chi = sqrt(3)/2.

Data: thermal rows tidal_ads/nonpert/results/prodlayout_thermal_56_32.pkl (production row layout, exact exterior; grid
56x32 registered in shell_geometry_np.GRIDS in memory only, as fig_areal_thermal.py does). Only exterior quantities are
used (shell embedding X(y) and the exterior metric on it); nothing rebuilds the reference interior. Pure-AdS rows: the
production family via shell_geometry_np.row_at (read only).
Writes tidal_ads/figures/shape_bl_thermal.{pdf,png} and shape_bl_thermal_data.{csv,md} (plotted meridians of the top row,
both families, plus the Kerr curves; and a summary of shape numbers).
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_shape_bl_thermal.py
With --paper: the new paper's version (electromagnetic/shape.{pdf,png} + shape_data.{csv,md}): no pure-AdS shell, the shell
labelled 'black shell'."""
import os, sys, pickle, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
paper = os.path.join(REPO, 'docs', 'figures', 'shared'); sys.path.insert(0, paper)
import plotstyle as S
import shell_geometry_np as G
from shell_geometry_np import Shell as _Shell, row_at, kerr_horizon_embedding
import jax.numpy as jnp
G.GRIDS['thermal'] = (96, 72)   # 26 Nov: best rows, family_thermal_96_72_57_K18 (export_rows.py 96 72 57)
PAPER = '--paper' in sys.argv
OUT, BASE = (os.path.join(HERE, 'electromagnetic'), 'shape') if PAPER else (HERE, 'shape_bl_thermal')

T = pickle.load(open(os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'prodlayout_thermal_96_72.pkl'), 'rb'))


def thermal_row_at(chi):
    r = min(T, key=lambda r: abs(r['chi'] - chi)); return dict(r, _kind='thermal')


def to_kerr_bl(x, y, M, chi):
    """sigma = 1 prolate (x, y) of the shell's exterior -> Weyl (rho, z) / M -> Kerr Boyer-Lindquist (r/M, cos theta) with
    Kerr's focal length sigma_K = M sqrt(1 - chi^2)"""
    x = np.asarray(x, float); y = np.asarray(y, float)
    rho = np.sqrt(np.clip((x**2 - 1) * (1 - y**2), 0, None)) / M; z = x * y / M; sk = np.sqrt(1 - chi**2)
    Rp = np.hypot(rho, z + sk); Rm = np.hypot(rho, z - sk)
    return 1 + 0.5 * (Rp + Rm), np.clip((Rp - Rm) / (2 * sk), -1, 1)


class Shell(_Shell):
    def ergosurface(self, ny=60):
        ye = self.ergo_edge_on_shell()
        if ye is None: return np.zeros((0, 2))
        out = []
        for y in np.sin(np.linspace(0, np.arcsin(ye), ny)):
            Xs = float(self._X(jnp.array([y]))[0])
            xs = Xs * np.exp(np.linspace(0, np.log(4.0), 400)); g = self.gtt(xs, np.full_like(xs, y))
            if g[0] <= 0: out.append(to_kerr_bl(Xs, y, self.M, self.chi)); continue
            k = np.argmax(g <= 0)
            x0 = np.interp(0, [-g[k - 1], -g[k]], [xs[k - 1], xs[k]])
            out.append(to_kerr_bl(x0, y, self.M, self.chi))
        return np.array(out, dtype=float)

    def meridian(self, ny=200):
        y = np.sin(np.linspace(0, 0.5 * np.pi, ny)); X = np.asarray(self._X(jnp.asarray(y)))
        return to_kerr_bl(X, y, self.M, self.chi)


def summary(sh, fam):
    rho, z, yy, ok = sh.embedding()
    q = sh.on_shell(np.sin(0.5 * np.pi * np.linspace(0, 1, 2001)) * (1 - 1e-9))
    yq = np.sin(0.5 * np.pi * np.linspace(0, 1, 2001)) * (1 - 1e-9)
    Lq = np.trapezoid(q['sgyy'], yq)                     # equator-to-pole meridian length / M
    r, _ = sh.meridian()
    return dict(family=fam, chi=sh.chi, rBL_eq=r[0], rBL_pole=r[-1], Req=rho[0], Rpol=2 * Lq / np.pi,
                Ceq_row=float(sh.row['Ceq']), Cpol_row=float(sh.row['Cpol']), emb_height=z[-1], embeddable=ok,
                ergo_frac=sh.ergo_fraction(), ergo_edge_y=sh.ergo_edge_on_shell())


import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.patches

CHIS = (0.5, 0.7, 0.9)
ERGO = S.RED; ERGOFILL = '#f3c9d9'; PURE = dict(color=S.INK2, lw=0.6, ls=(0, (2.2, 1.4)), alpha=0.75, zorder=5)
S.setup()
fig, axs = plt.subplots(2, 3, figsize=(S.COL, 2.62), gridspec_kw=dict(wspace=0.06, hspace=0.06))
LIM = 2.55
SUM, SH = [], {}
for j, chi in enumerate(CHIS):
    sh = Shell(thermal_row_at(chi)); assert abs(sh.chi - chi) < 1e-6
    sp = None if PAPER else Shell(row_at(chi))
    assert PAPER or abs(sp.chi - chi) < 1e-6
    SH[chi] = (sh,) if PAPER else (sh, sp)
    X = lambda r, s: np.sqrt(r**2 + chi**2) * s
    # ---------------- top: coordinate picture
    ax = axs[0, j]; th = np.linspace(0, np.pi, 400)
    rp = 1 + np.sqrt(1 - chi**2); rerg = 1 + np.sqrt(1 - chi**2 * np.cos(th)**2)
    ex, ez = -X(rerg, np.sin(th)), rerg * np.cos(th); hx, hz = -X(rp, np.sin(th)), rp * np.cos(th)
    ax.fill(np.concatenate([ex, hx[::-1]]), np.concatenate([ez, hz[::-1]]), color=ERGOFILL, lw=0)
    ax.plot(ex, ez, color=ERGO, lw=0.7)
    ax.fill(hx, hz, color=S.HORIZON, lw=0)
    r, y = sh.meridian()
    sx = np.concatenate([X(r, np.sqrt(1 - y**2)), X(r, np.sqrt(1 - y**2))[::-1]]); sz = np.concatenate([r * y, -(r * y)[::-1]])
    E = sh.ergosurface()
    if len(E):
        re_, ye_ = E[:, 0], E[:, 1]; rs = np.interp(ye_, y, r)
        for sg in (1, -1):
            ax.fill(np.concatenate([X(re_, np.sqrt(1 - ye_**2)), X(rs, np.sqrt(1 - ye_**2))[::-1]]),
                    sg * np.concatenate([re_ * ye_, (rs * ye_)[::-1]]), color=ERGOFILL, lw=0)
            ax.plot(X(re_, np.sqrt(1 - ye_**2)), sg * re_ * ye_, color=ERGO, lw=0.7)
    ax.fill(sx, sz, color=S.SHELLFILL, lw=0); ax.plot(sx, sz, color=S.BLUE, lw=0.9)
    # faint pure-AdS shell outline and its ergosurface
    if not PAPER:
     rP, yP = sp.meridian()
     ax.plot(np.concatenate([X(rP, np.sqrt(1 - yP**2)), X(rP, np.sqrt(1 - yP**2))[::-1]]),
            np.concatenate([rP * yP, -(rP * yP)[::-1]]), **PURE)
     EP = sp.ergosurface()
     if len(EP):
        for sg in (1, -1): ax.plot(X(EP[:, 0], np.sqrt(1 - EP[:, 1]**2)), sg * EP[:, 0] * EP[:, 1], **dict(PURE, color=ERGO, alpha=0.6))
    ax.set_title(rf'$\chi={chi}$', pad=2)
    # ---------------- bottom: intrinsic shapes
    ax = axs[1, j]
    rho, z, yy, ok = sh.embedding(); assert ok
    XX = np.concatenate([rho, rho[::-1]]); ZZ = np.concatenate([z, -z[::-1]])
    ax.fill(XX, ZZ, color=S.SHELLFILL, lw=0); ax.plot(XX, ZZ, color=S.BLUE, lw=0.9)
    ye = sh.ergo_edge_on_shell()
    if ye is not None:
        k = yy <= ye
        for sg in (1, -1): ax.plot(rho[k], sg * z[k], color=ERGO, lw=2.2, solid_capstyle='butt')
    if not PAPER:
     rho2, z2, _, ok2 = sp.embedding(); assert ok2
     ax.plot(np.concatenate([rho2, rho2[::-1]]), np.concatenate([z2, -z2[::-1]]), **PURE)
    hr, hz_, hok = kerr_horizon_embedding(chi)
    # embeddable band: contiguous from the equator (the pole point alone also passes the test, so cut at the first failure)
    nb = int(np.argmin(hok)) if not hok.all() else len(hok)
    bx, bz = -hr[:nb], hz_[:nb]
    if nb < len(hok):   # non-embeddable caps: close the band by dashed lines to the axis instead of a drawn cap
        ax.fill(np.concatenate([bx, [0, 0], bx[::-1]]), np.concatenate([bz, [bz[-1], -bz[-1]], -bz[::-1]]), color=S.HORIZON, lw=0)
        for sg in (1, -1):   # hatched strip in place of the cap that cannot be embedded
            ax.add_patch(matplotlib.patches.Rectangle((bx[-1], sg * bz[-1] - 0.08), -bx[-1], 0.16, facecolor='white',
                         edgecolor=S.INK2, hatch='//////', lw=0.6, zorder=5))
        ax.text(-1.25, bz[-1] + 0.22, 'caps not\nembeddable', fontsize=6, color=S.INK2, ha='center', va='bottom', linespacing=0.9)
    else:
        ax.fill(np.concatenate([bx, bx[::-1]]), np.concatenate([bz, -bz[::-1]]), color=S.HORIZON, lw=0)
    for sg in (1, -1): ax.plot(bx, sg * bz, color=ERGO, lw=2.2, solid_capstyle='butt')
    SUM += [summary(sh, 'black shell' if PAPER else 'thermal')] + ([] if PAPER else [summary(sp, 'pure AdS')])
for ax in axs.flat:
    ax.set_aspect('equal'); ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM)
    ax.axvline(0, color=S.MUTED, lw=0.5, ls=(0, (2, 2)))
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
    ax.tick_params(labelleft=False, labelbottom=False, labelsize=6.5)
for ax in axs[:, 0]: ax.tick_params(labelleft=True)
for ax in axs[1]: ax.tick_params(labelbottom=True)
axs[0, 0].set_ylabel(r'$r\cos\theta/M$')
axs[1, 0].set_ylabel(r'embedding $z/M$')
axs[0, 2].text(-2.4, -2.35, 'Kerr', fontsize=7, color=S.INK2, va='bottom')
axs[0, 2].text(2.3 if PAPER else 2.4, -2.38 if PAPER else -2.35, 'black shell' if PAPER else 'thermal', fontsize=6.3 if PAPER else 7, color=S.BLUE, va='bottom', ha='right')
from matplotlib.lines import Line2D
if not PAPER: axs[0, 2].legend([Line2D([], [], **{k: v for k, v in PURE.items() if k != 'zorder'})], ['pure AdS'], loc='upper right',
                 fontsize=6, handlelength=1.6, handletextpad=0.4, borderaxespad=0.15, frameon=False)
axs[1, 1].set_xlabel(r'$\sqrt{r^2+a^2}\sin\theta/M$ (top), circumferential radius$/M$ (bottom)', fontsize=7)
fig.subplots_adjust(left=0.13, right=0.99, top=0.95, bottom=0.12)
fig.savefig(os.path.join(OUT, BASE + '.pdf')); fig.savefig(os.path.join(OUT, BASE + '.png'), dpi=200)

# ---------------------------------------------------------------- companion data
rows = []
for chi in CHIS:
    for fam, s in zip(('black shell',) if PAPER else ('thermal', 'pure AdS'), SH[chi]):
        r, c = s.meridian()
        rows += [(chi, f'{fam} shell', ri, np.degrees(np.arccos(ci))) for ri, ci in zip(r, c)]
        rows += [(chi, f'{fam} shell ergosurface', ri, np.degrees(np.arccos(ci))) for ri, ci in s.ergosurface()]
    for th in np.linspace(0, 90, 46):
        rows.append((chi, 'Kerr horizon', 1 + np.sqrt(1 - chi**2), th))
        rows.append((chi, 'Kerr ergosphere', 1 + np.sqrt(1 - chi**2 * np.cos(np.radians(th))**2), th))
with open(os.path.join(OUT, BASE + '_data.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['chi', 'curve', 'r_BL_over_M', 'theta_deg'])
    for a, b, x, t in rows: w.writerow([a, b, f'{x:.6f}', f'{t:.4f}'])
KH = ['family', 'chi', 'rBL_eq', 'rBL_pole', 'Req', 'Rpol', 'Ceq_row', 'Cpol_row', 'emb_height', 'ergo_frac', 'ergo_edge_y']
with open(os.path.join(OUT, BASE + '_data.md'), 'w') as fh:
    fh.write(((f"# Data of electromagnetic/{BASE}.pdf (black shell with tides and Kerr; no pure-AdS shell)\n\n"
              "Produced by `tidal_ads/figures/fig_shape_bl_thermal.py --paper`. Black-shell rows: "
              "`tidal_ads/nonpert/results/prodlayout_thermal_56_32.pkl`.\n\n") if PAPER else
             ("# Data of shape_bl_thermal.pdf (thermal-family version of paper Fig. fig:shape)\n\n"
             "Produced by `tidal_ads/figures/fig_shape_bl_thermal.py`. Thermal rows: "
             "`tidal_ads/nonpert/results/prodlayout_thermal_56_32.pkl`; pure AdS: production family (80x72).\n\n")) +
             "## Shape summary\n\nrBL_eq, rBL_pole: Boyer-Lindquist-mapped radius r_BL/M of the shell on the equator and at the pole "
             "(Kerr's focal length; Kerr r_+/M = 1.866, 1.714, 1.436 at chi = 0.5, 0.7, 0.9). Req = equatorial circumference/(2 pi M) "
             "from the embedding; Rpol = polar (meridional) circumference/(2 pi M) from the shell metric; Ceq_row, Cpol_row the same "
             "stored in the rows. Req < Rpol: intrinsically prolate; Req > Rpol: oblate. emb_height = half height of the embedding / M. "
             "ergo_frac = fraction of the shell's area with g_tt > 0; ergo_edge_y = cos(theta) of the edge of the ergo band "
             "(sin of latitude), blank if none.\n\n")
    fh.write('| ' + ' | '.join(KH + ['shape']) + ' |\n|' + '---|' * (len(KH) + 1) + '\n')
    for d in SUM:
        vals = [d['family'], f"{d['chi']:.2f}"] + [f"{d[k]:.4f}" for k in KH[2:10]] + \
               ['' if d['ergo_edge_y'] is None else f"{d['ergo_edge_y']:.4f}", 'prolate' if d['Req'] < d['Rpol'] else 'oblate']
        fh.write('| ' + ' | '.join(vals) + ' |\n')
    fh.write("\n## Top row: plotted meridians\n\nShells and their exterior ergosurfaces mapped from Weyl (rho, z) to Kerr "
             "Boyer-Lindquist with sigma_K = M sqrt(1-chi^2); Kerr horizon and ergosphere in BL. theta from the spin axis, northern "
             "half (the figure mirrors it). Drawn at x = sqrt(r^2+a^2) sin(theta), z = r cos(theta), a = chi M. The same table is in "
             f"{BASE}_data.csv.\n\n| chi | curve | r_BL/M | theta (deg) |\n|---|---|---|---|\n")
    for a, b, x, t in rows: fh.write(f"| {a} | {b} | {x:.6f} | {t:.4f} |\n")
for d in SUM:
    print(f"{d['family']:8s} chi={d['chi']:.2f}: rBL eq {d['rBL_eq']:.4f} pole {d['rBL_pole']:.4f}; Req {d['Req']:.4f} "
          f"(row {d['Ceq_row']:.4f}) Rpol {d['Rpol']:.4f} (row {d['Cpol_row']:.4f}) -> {'prolate' if d['Req'] < d['Rpol'] else 'oblate'}; "
          f"ergo frac {d['ergo_frac']:.3f}, edge y {d['ergo_edge_y']}")
print(len(rows), 'meridian rows written')
