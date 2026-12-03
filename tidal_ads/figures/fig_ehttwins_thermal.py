"""Electromagnetic paper, Fig. fig:ehttwins (tidal_ads/figures/electromagnetic/ehttwins.pdf): thermal-branch version of the paper figure,
two rows: chi = 0.9 at i = 17 deg (M87*-like) and chi = 0.95 at i = 80 deg. Kerr twins: the spin a ring measurement with known
inclination reports (thermal VLBI fit_ifixed: a = 0.8885 and 0.9317). Shell screens traced on a cluster
(tidal_ads/raytracing/eht_thermal.py, 512^2, fov 20 M), Kerr on a laptop, all in tidal_ads/results/eht/. Writes ehttwins.{pdf,png},
ehttwins_data.csv (all cuts) and ehttwins_data.md (fit and subring fluxes) in tidal_ads/figures/electromagnetic/.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_ehttwins_thermal.py

Original description (paper version, raytracing_methods Fig. fig:ehttwins
(raytracing/eht_image.py --compare ... --align). Black shell chi = 0.938 against the Kerr hole a ring measurement with known
inclination reports (17 deg: a = 0.953; 30 deg: a = 0.958 at i = 30, the point of the ring-fit valley whose image matches
best; 60 deg: a = 0.986). Same emission profile J for both (centred on the Kerr horizon radius); Kerr's size, position and
flux fitted to the shell's image at the EHT beam (raytracing/eht_fit.py). M87* scale 1 M = 3.8 uas for all rows (as eht_fit.py).
Per row: shell at 2 uas with the critical curve (limb arc thick) and the two cuts; the shell blurred with the EHT, ngEHT and
BHEX beams; horizontal and vertical cuts: shell at 2 uas split by subring (stacked fills n = 0, 1, >= 2), unblurred pixels
(thin), Kerr at 2 uas dashed, both after the three beams (shell solid, Kerr dashed), critical-curve crossings dotted; inset
+-3 uas at pixel resolution around the approaching-side (left) crossing of the horizontal cut. Unit: the shell's peak at the EHT beam.
Prints F1/F0, F2+/F1 of shell and Kerr (cf. the same-J rows of raytracing/results/eht/eht_summary.txt).

    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/fig_ehttwins.py          # all three rows (paper)
    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/fig_ehttwins.py 60       # one row -> ehttwins_i60
"""
import os, sys, pickle, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'docs', 'figures', 'shared'))
import plotstyle as S
sys.path.insert(0, os.path.join(S.REPO, 'raytracing'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Patch
from matplotlib.lines import Line2D as L
import eht_image as E
import eht_fit as F
E.D = os.path.join(S.REPO, 'tidal_ads', 'results', 'eht')
OUTD = os.path.join(S.REPO, 'tidal_ads', 'figures', 'electromagnetic')

S.setup()
TH = 3.8; SHARP = 2.0; HALF = 30.0
CASES = [(17, 'shell_thermal96x72_chi0.9000_i17_512_fov20', 'kerr_a0.88850_i17_512_fov20', r'$a_*=0.889$', 0.90),
         (80, 'shell_thermal96x72_chi0.9500_i80_512_fov20', 'kerr_a0.93170_i80_512_fov20', r'$a_*=0.932$', 0.95)]
BEAMS = [(20.0, 'EHT', S.INK2), (15.0, 'ngEHT', S.GREEN), (6.0, 'BHEX', S.PURPLE)]
FILL = ['#cfe1f5', '#7fb0e6', S.BLUE]                      # n = 0, 1, >= 2

rows = [r for r in pickle.load(open(os.path.join(S.REPO, 'tidal_ads/results/images/vlbi/vlbi_ring.pkl'), 'rb')) if 'note' not in r]


def load(inc, ts, tk, chi):
    Zs = dict(np.load(os.path.join(E.D, ts + '.npz'))); Zk = dict(np.load(os.path.join(E.D, tk + '.npz')))
    A3 = E.image(ts, -1.5, 0.5, 1.5, mu=float(Zk['r_surf']))[0]
    B3 = E.image(tk, -1.5, 0.5, 1.5)[0]
    N = A3.shape[1]; px = 20.0 / N
    A, B = A3.sum(0), B3.sum(0)
    rms, (m, dx, dy), _ = F.fit(A, B, BEAMS[0][0], px)          # align Kerr at the EHT beam
    s0 = BEAMS[0][0] / 2.3548 / (px * TH)
    Bt = np.stack([F.transform(x, m, dx, dy, px) for x in B3])
    Ab, Bb = E.gblur(A, s0), E.gblur(Bt.sum(0), s0)
    f = (Ab * Bb).sum() / (Bb * Bb).sum(); Bt *= f
    unit = Ab.max()
    o = dict(inc=inc, unit=unit, fit=(rms, m, dx * TH, dy * TH, f))
    for nm, X in (('shell', A3), ('Kerr', B3)):
        Fn = X.sum((1, 2)); o['F_' + nm] = (Fn[1] / Fn[0], Fn[2] / Fn[1])
        print(f'i = {inc} {nm}: F1/F0 = {Fn[1] / Fn[0]:.4f}, F2+/F1 = {Fn[2] / Fn[1]:.4f}')
    print(f'i = {inc}: aligned at EHT beam, rms {100 * rms:.3f}%, size {m:.4f}, shift ({dx:+.4f}, {dy:+.4f}), flux {f:.4f}')
    c = N // 2; x = (np.arange(N) + 0.5 - N / 2) * px * TH
    sh = SHARP / 2.3548 / (px * TH)
    # horizontal cut: row c (beta = 0) against alpha; vertical cut: column c (alpha = 0) against beta (row 0 = top)
    cut = {'h': lambda Q: Q[c], 'v': lambda Q: Q[::-1, c]}
    o['x'] = x
    Ktot = Bt.sum(0)
    for k, g in cut.items():
        o[k + 'shell_n'] = [g(E.gblur(q, sh)) / unit for q in A3]
        o[k + 'shell_pix_n'] = [g(q) / unit for q in A3]
        o[k + 'kerr2'] = g(E.gblur(Ktot, sh)) / unit
        o[k + 'kerr_pix'] = g(Ktot) / unit
        o[k + 'beams'] = [(g(E.gblur(A, b / 2.3548 / (px * TH))) / unit, g(E.gblur(Ktot, b / 2.3548 / (px * TH))) / unit)
                          for b, _, _ in BEAMS]
    o['hcc'] = sorted(E.cut_crossings(Zs['crit'] * TH, 0))
    o['vcc'] = sorted(E.cut_crossings(Zs['crit'] * TH, 1))
    o['sharp'] = E.gblur(A, sh)
    o['blur'] = [E.gblur(A, b / 2.3548 / (px * TH)) for b, _, _ in BEAMS]
    r = next(q for q in rows if abs(q['chi'] - chi) < 1e-6 and q['inc'] == inc)
    o['curve'] = r['curve']; o['crit'] = Zs['crit'] * TH
    return o


ONE = int(sys.argv[1]) if len(sys.argv) > 1 else None        # one inclination only
if ONE is not None:
    CASES = [c for c in CASES if c[0] == ONE]
NR = len(CASES)
data = [load(inc, ts, tk, chi) for inc, ts, tk, _, chi in CASES]

ext = [-10 * TH, 10 * TH, -10 * TH, 10 * TH]
if NR == 1:
    fig = plt.figure(figsize=(S.WIDE, 2.55))
    outer = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.34, 1.5, 1.5], wspace=0.17,
                             left=0.055, right=0.995, bottom=0.17, top=0.78)
else:
    fig = plt.figure(figsize=(S.WIDE, 4.3))
    outer = fig.add_gridspec(2, 4, width_ratios=[1.0, 0.34, 1.5, 1.5], wspace=0.17, hspace=0.12,
                             left=0.055, right=0.995, bottom=0.10, top=0.89)


def cutpanel(ax, o, k, j):
    x = o['x']; base = np.zeros_like(x)
    for pn, col in zip(o[k + 'shell_n'], FILL):
        ax.fill_between(x, base, base + pn, color=col, lw=0); base = base + pn
    ax.plot(x, base, color=S.BLUE, lw=0.6)
    ax.plot(x, o[k + 'kerr2'], '--', color=S.INK, lw=0.8)
    ax.plot(x, sum(o[k + 'shell_pix_n']), color=S.INK, lw=0.35, alpha=0.6)
    for (bs, bk), (b, nm, col) in zip(o[k + 'beams'], BEAMS):
        ax.plot(x, bs, color=col, lw=1.0); ax.plot(x, bk, '--', color=col, lw=1.0)
    cc = o[k + 'cc']
    for p in cc:
        ax.axvline(p, color=S.BLUE, ls=':', lw=0.7)
    top = 1.08 * max(base.max(), o[k + 'kerr2'].max(), max(max(bs.max(), bk.max()) for bs, bk in o[k + 'beams']))
    ax.set_ylim(0, top); ax.set_xlim(-HALF, HALF); ax.set_xticks(range(-30, 31, 10))
    p0 = cc[0]                                        # approaching side (left) crossing
    if k == 'v':
        ax.tick_params(labelsize=6.5)
        if j < NR - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r'$\beta$ ($\mu$as), vertical cut', fontsize=7.5)
        return ax
    ins = ax.inset_axes([0.47 if o['inc'] == 60 else 0.37, 0.40, 0.30, 0.55])   # at 60 deg clear the main peak
    bb = np.zeros_like(x)
    for pn, col in zip(o[k + 'shell_pix_n'], FILL):
        ins.fill_between(x, bb, bb + pn, step='mid', color=col, lw=0); bb = bb + pn
    ins.step(x, bb, where='mid', color=S.BLUE, lw=0.5)
    ins.step(x, o[k + 'kerr_pix'], '--', where='mid', color=S.INK, lw=0.7)
    ins.axvline(p0, color=S.BLUE, ls=':', lw=0.7)
    ins.plot(x, base, color=S.ORANGE, lw=0.9)          # the 2 uas curve of the main panel, for comparison
    ins.text(0.04, 0.96, 'pixels', transform=ins.transAxes, ha='left', va='top', fontsize=5.5, color=S.INK)
    ins.text(0.04, 0.80, r'2 $\mu$as', transform=ins.transAxes, ha='left', va='top', fontsize=5.5, color=S.ORANGE)
    mm = (x > p0 - 3) & (x < p0 + 3)
    ins.set_xlim(p0 - 3, p0 + 3); ins.set_ylim(0, 1.12 * max(bb[mm].max(), o[k + 'kerr_pix'][mm].max()))
    ins.tick_params(labelsize=6, pad=1.2, length=1.8); ins.yaxis.set_major_locator(plt.MaxNLocator(3, integer=True)); ins.set_xticks([round(p0) - 2, round(p0), round(p0) + 2])
    if o['inc'] == 60 and k == 'h':
        ax.text(0.97, 0.30, 'inset: the crossing\nis on the limb, where\nthe photon bands end', transform=ax.transAxes,
                ha='right', va='top', fontsize=6.5, color=S.ORANGE, linespacing=1.05)
    ax.tick_params(labelsize=6.5)
    if j < NR - 1:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel(r'$\alpha$ ($\mu$as), horizontal cut' if k == 'h' else r'$\beta$ ($\mu$as), vertical cut', fontsize=7.5)
    return ax


for j, (o, (inc, _, _, alab, chi)) in enumerate(zip(data, CASES)):
    a0 = fig.add_subplot(outer[j, 0])
    v = np.percentile(o['sharp'], 99.7)
    a0.imshow(o['sharp'] / v, extent=ext, origin='upper', cmap='afmhot', norm=colors.PowerNorm(0.45, vmin=0, vmax=1))
    a0.plot(o['crit'][:, 0], o['crit'][:, 1], color='#7fd3f7', lw=0.5)
    al, be, lp = o['curve']
    a0.plot(np.where(lp, al, np.nan) * TH, np.where(lp, be, np.nan) * TH, c=S.BLUE, lw=1.6, solid_capstyle='butt')
    a0.axhline(0, color='white', lw=0.5, ls=(0, (3, 2)), alpha=0.8)
    a0.axvline(0, color='white', lw=0.5, ls=(0, (1, 1.5)), alpha=0.8)
    a0.text(0.05, 0.95, rf'$\chi={chi:g}$, $i={inc}^\circ$', transform=a0.transAxes, ha='left', va='top', color='white')
    a0.text(0.05, 0.83, 'Kerr twin ' + alab, transform=a0.transAxes, ha='left', va='top', color='white', fontsize=6.5)
    fs, fk = o['F_shell'], o['F_Kerr']
    a0.text(0.04, 0.04, f'shell  {fs[0]:.3f}, {fs[1]:.3f}\nKerr   {fk[0]:.3f}, {fk[1]:.3f}', transform=a0.transAxes,
            ha='left', va='bottom', color='white', fontsize=6.5, linespacing=1.05)
    a0.set_xlim(-HALF, HALF); a0.set_ylim(-HALF, HALF); a0.set_xticks([-20, 0, 20]); a0.set_yticks([-20, 0, 20])
    a0.tick_params(labelsize=6.5); a0.set_ylabel(r'$\beta$ ($\mu$as)', fontsize=7.5, labelpad=1)
    if j < NR - 1:
        a0.set_xticklabels([])
    else:
        a0.set_xlabel(r'$\alpha$ ($\mu$as)', fontsize=7.5)
    if j == 0:
        a0.set_title(r'black shell, 2 $\mu$as', fontsize=7.5, pad=3)
    # three blurred thumbnails, stacked
    sub = outer[j, 1].subgridspec(3, 1, hspace=0.06)
    for k, (im, (b, nm, col)) in enumerate(zip(o['blur'], BEAMS)):
        ax = fig.add_subplot(sub[k])
        ax.imshow(im / im.max(), extent=ext, origin='upper', cmap='afmhot', vmin=0, vmax=1)
        ax.add_patch(plt.Circle((HALF - 0.5 * b - 2, -HALF + 0.5 * b + 2), b / 2, fc='none', ec='white', lw=0.5))
        ax.set_xlim(-HALF, HALF); ax.set_ylim(-HALF, HALF); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(1.2)
        ax.text(0.05, 0.93, nm, transform=ax.transAxes, ha='left', va='top', color='white', fontsize=6)
    axh = cutpanel(fig.add_subplot(outer[j, 2]), o, 'h', j)
    if True:
        axh.set_ylabel('intensity', fontsize=7.5, labelpad=0)
    ax = cutpanel(fig.add_subplot(outer[j, 3]), o, 'v', j)

h = [Patch(fc=FILL[0], label='$n=0$'), Patch(fc=FILL[1], label='$n=1$'), Patch(fc=FILL[2], label=r'$n\geq2$'),
     L([], [], color=S.INK, lw=0.35, label='pixels'),
     L([], [], color=BEAMS[0][2], lw=1.0, label=r'EHT 20 $\mu$as'), L([], [], color=BEAMS[1][2], lw=1.0, label=r'ngEHT 15 $\mu$as'),
     L([], [], color=BEAMS[2][2], lw=1.0, label=r'BHEX 6 $\mu$as'),
     L([], [], color=S.INK, lw=1.0, label='black shell'), L([], [], color=S.INK, lw=1.0, ls='--', label='Kerr twin (aligned)'),
     L([], [], color=S.BLUE, lw=0.7, ls=':', label='critical curve')]
fig.legend(handles=h, loc='upper center', ncol=5, fontsize=6.8, columnspacing=1.0, handlelength=1.5, handletextpad=0.4,
           bbox_to_anchor=(0.55, 1.0))
name = 'ehttwins' if ONE is None else f'ehttwins_i{ONE}'
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUTD, f'{name}.{ext}'), dpi=200 if ext == 'png' else None)
# companion data: every cut of the figure (CSV) and the per-row numbers (Markdown)
import csv
with open(os.path.join(OUTD, f'{name}_data.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['chi', 'inc_deg', 'cut', 'coord_uas', 'shell_2uas_n0', 'shell_2uas_n1', 'shell_2uas_n2plus',
                                    'kerr_2uas', 'shell_pix', 'kerr_pix'] + [f'{s}_{nm}' for _, nm, _ in BEAMS for s in ('shell', 'kerr')])
    for o, c in zip(data, CASES):
        for k in ('h', 'v'):
            for i, xv in enumerate(o['x']):
                w.writerow([c[4], c[0], k, f'{xv:.4f}'] + [f'{q[i]:.6g}' for q in o[k + 'shell_n']] +
                           [f"{o[k + 'kerr2'][i]:.6g}", f"{sum(o[k + 'shell_pix_n'])[i]:.6g}", f"{o[k + 'kerr_pix'][i]:.6g}"] +
                           [f'{q[i]:.6g}' for pair in o[k + 'beams'] for q in pair])
md = [f'# {name}: thermal black shell against its Kerr twin, EHT-like images', '',
      'Intensity unit: the shell image peak at the EHT beam (20 uas). M87* scale 1 M = 3.8 uas. Kerr size, position and flux '
      'fitted to the shell image at the EHT beam (eht_fit.py). F1/F0 and F2+/F1: light in the n = 1 and n >= 2 subrings.', '',
      '| chi | i | Kerr twin | fit rms (EHT beam) | size | shift (uas) | flux | shell F1/F0 | shell F2+/F1 | Kerr F1/F0 | Kerr F2+/F1 |',
      '|---|---|---|---|---|---|---|---|---|---|---|']
for o, c in zip(data, CASES):
    md.append(f"| {c[4]} | {c[0]} | {c[3]} | {100 * o['fit'][0]:.3f}% | {o['fit'][1]:.4f} | ({o['fit'][2]:+.3f}, {o['fit'][3]:+.3f}) | "
              f"{o['fit'][4]:.4f} | {o['F_shell'][0]:.4f} | {o['F_shell'][1]:.4f} | {o['F_Kerr'][0]:.4f} | {o['F_Kerr'][1]:.4f} |")
md += ['', f'Full cuts in {name}_data.csv. Produced by `tidal_ads/figures/fig_ehttwins_thermal.py`.']
open(os.path.join(OUTD, f'{name}_data.md'), 'w').write('\n'.join(md) + '\n')
print('wrote', os.path.join(OUTD, name + '.pdf'))
