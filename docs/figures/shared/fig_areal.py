"""paper Fig. fig:areal: areal, equatorial and polar circumferential radii of the shell vs the Kerr horizon (top) and the
fraction of the shell's area inside the ergoregion and the latitude of the edge of the ergo band (bottom), from the
nonperturbative family (replaces the series figure perturbative/ergo_plot.py for the paper). Top also: the equatorial
circumferential radius of the shell's ergosurface and of Kerr's ergosphere, sqrt(4 + 2 chi^2) M; Kerr's horizon value 2M
in gray (the shell's falls below it while the shell stays outside the would-be horizon, Sec. sizes). The ergo quantities
are cached in areal_ergo_np_v2.npz (rm it to recompute; ~2 s per solution).
    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/fig_areal.py"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plotstyle as S
from shell_geometry_np import Shell, all_rows, kerr_polar_radius
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

R = all_rows()
c = np.array([r['chi'] for r in R]); g = lambda k: np.array([float(r[k]) for r in R])
CACHE = os.path.join(HERE, 'areal_ergo_np_v2.npz')
if not os.path.exists(CACHE):
    sel = [r for r in R if r['chi'] >= 0.6 and (r['_kind'] == 'family' or r['chi'] in [q['chi'] for q in R if q['_kind'] == 'limit'][::4])]
    ce, fe, le, re_ = [], [], [], []
    for r in sel:
        sh = Shell(r); ye = sh.ergo_edge_on_shell(); Re = sh.ergo_equator_radius()
        ce.append(sh.chi); fe.append(sh.ergo_fraction()); le.append(np.nan if ye is None else np.degrees(np.arcsin(ye)))
        re_.append(np.nan if Re is None else Re)
        print(f'chi={sh.chi:.4f} ergo fraction {fe[-1]:.4f} edge latitude {le[-1]:.2f} deg, R_ergo,eq {re_[-1]:.4f}', flush=True)
    np.savez(CACHE, chi=ce, frac=fe, lat=le, Rerg=re_)
E = np.load(CACHE); ce, fe, le, Re = E['chi'], E['frac'], E['lat'], E['Rerg']
# onset at chi_ergo = 0.606 (Sec. ergoregion): fraction and latitude start from zero, the ergosurface from the shell's equator
k = fe > 0
Req0 = float(np.interp(S.CHI_ERGO, c, g('Ceq')))
cR = np.concatenate([[S.CHI_ERGO], ce[k]]); Re = np.concatenate([[Req0], Re[k]])
ce = np.concatenate([[S.CHI_ERGO], ce[k]]); fe = np.concatenate([[0.0], fe[k]]); le = np.concatenate([[0.0], le[k]])

xs = np.linspace(0, 1, 400); rp = 1 + np.sqrt(1 - xs**2)
kerr = {'Area': np.sqrt(2 * rp), 'Ceq': 2 * np.ones_like(xs), 'Cpol': np.array([kerr_polar_radius(x) for x in xs])}

# ALL_RADII = True restores the earlier panel (a): polar and equatorial circumferential radii and the equatorial radius of the
# ergosurface (shell and Kerr) next to the areal radius. Dropped for the paper: the equatorial and polar curves cross
# Kerr's in opposite senses, which reads as the shell crossing the horizon (the text explains the girth instead).
ALL_RADII = False
S.setup()
fig, (a1, a2) = plt.subplots(2, 1, figsize=(S.COL, 3.6 if ALL_RADII else 2.55), sharex=True,
                             gridspec_kw=dict(hspace=0.08, height_ratios=[2.1, 1] if ALL_RADII else [1.15, 1]))
for ax in (a1, a2):
    ax.axvspan(S.CHI_MAX, 1, color=S.BAND, lw=0, zorder=0)
    ax.axvline(S.CHI_MAX, color=S.MUTED, lw=0.6, ls=':', zorder=1)
    ax.axvline(S.CHI_ERGO, color=S.RED, lw=0.6, ls=':', zorder=1)
    ax.set_xlim(0, 1)
from matplotlib.lines import Line2D
if ALL_RADII:
    spec = (('Cpol', S.ORANGE, 'polar'), ('Area', S.INK, r'areal $\sqrt{A/4\pi}$'), ('Ceq', S.BLUE, 'equatorial'))
    for k, col, lab in spec:
        v = np.sqrt(g(k)) if k == 'Area' else g(k)
        a1.plot(c, v, color=col, lw=1.3, label=lab)
        a1.plot(xs, kerr[k], color=col, lw=0.9, ls='--', zorder=1)   # Kerr's equatorial value 2M: no bound (rho/N -> 0/0)
    a1.plot(cR, Re, color=S.RED, lw=1.1, label='ergosurface, equator')
    a1.plot(xs, np.sqrt(4 + 2 * xs**2), color=S.RED, lw=0.9, ls=':')
    h, l = a1.get_legend_handles_labels()
    h += [Line2D([], [], color=S.INK2, lw=0.9, ls='--'), Line2D([], [], color=S.RED, lw=0.9, ls=':')]
    l += ['Kerr horizon', 'Kerr ergosphere, equator']
    a1.legend(h, l, loc='lower left', bbox_to_anchor=(0.0, 0.0), ncol=2, columnspacing=0.8, handlelength=1.6, fontsize=6.3)
    a1.set_ylim(0.85, 2.5); a1.set_ylabel('radius / $M$')
else:
    a1.plot(c, np.sqrt(g('Area')), color=S.BLUE, lw=1.3, label='black shell')
    a1.plot(xs, kerr['Area'], color=S.INK, lw=0.9, ls='--', label='Kerr horizon')
    a1.legend(loc='lower left', handlelength=1.8, fontsize=6.5)
    a1.set_ylim(1.35, 2.5); a1.set_yticks([1.5, 2.0]); a1.set_ylabel(r'areal radius $\sqrt{\mathcal{A}/4\pi}\,/M$', fontsize=7.5)
S.panel_label(a1, '(a)', x=0.025, y=0.95)

a2.plot(ce, 100 * fe, color=S.RED, lw=1.3)
a2.set_ylim(0, 100); a2.set_yticks([0, 50, 100]); a2.set_ylabel('% of shell area\nin ergoregion', fontsize=7.5)
a3 = a2.twinx(); a3.plot(ce, le, color=S.INK2, lw=1.0, ls='--')
a3.set_ylim(0, 90); a3.set_yticks([0, 45, 90]); a3.set_yticklabels([r'$0^\circ$', r'$45^\circ$', r'$90^\circ$'])
a3.tick_params(labelsize=6.5, colors=S.INK2, pad=1.5)
a2.text(0.71, 22, 'edge latitude\n(right axis)', color=S.INK2, fontsize=6.5, ha='left', va='center', linespacing=0.9)
a2.text(0.66, 88, 'area', color=S.RED, fontsize=6.5, ha='left', va='center')
a2.text(S.CHI_ERGO - 0.01, 50, r'$\chi=0.606$', color=S.RED, fontsize=6.5, ha='right', va='center')
a2.set_xlabel(r'$\chi=J/M^2$')
S.panel_label(a2, '(b)', x=0.025, y=0.92)
fig.subplots_adjust(left=0.15, right=0.93, top=0.98, bottom=0.14 if not ALL_RADII else 0.10)
S.save(fig, 'areal')
for x in (0.45, 0.65, 0.7, 0.9, 0.938):
    print(f'chi={x}: areal {np.interp(x, c, np.sqrt(g("Area"))):.4f}, A/4piM^2 {np.interp(x, c, g("Area")):.3f}, eq {np.interp(x, c, g("Ceq")):.4f}, '
          f'pol {np.interp(x, c, g("Cpol")):.4f}, ergo frac {np.interp(x, ce, fe):.3f}')
