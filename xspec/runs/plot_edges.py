"""Edges figure of the uniform comparison, for one source: how the Kerr spin, and the black shell's answer, respond to mass,
distance and colour correction, each moved to its 1-sigma edges with the others at their central values.
    source ~/.venvs/blackshell/bin/activate && python3 xspec/runs/plot_edges.py cyg|lmc|grs
One panel per quantity, its three values (low edge, central in bold, high edge) as rows; bottom axis: the Kerr spin of our Kerr
disk (krdisk). Bold track: the fit (for several observations: all of them with a common spin), its dots coloured by the branch of
the best black-shell fit and labelled with its spin chi; thin tracks: each observation alone. Shaded: the gap, Kerr spins that no
black shell mimics, between the ray-traced top of the ISCO branch (chi = 0.882) and bottom of the surface branch (chi = 0.883) at
the source's inclination. Top axis: black-shell spin chi, each value placed at the Kerr spin it mimics (ray-traced,
raytracing/results/disk/fit_kev_160x96_i<inc>_<source>.txt), so the scale breaks at the gap. Where a Kerr spin lies in the gap,
a ring marks the Kerr spin the best black shell mimics, linked to the Kerr point. Right: Delta chi^2 = shell - Kerr and, per row,
chi^2 per degree of freedom of the Kerr and the shell fit (chi^2 = goodness of fit, chi = black-shell spin).
Rescaled Delta chi^2 (data table only): Delta chi^2 / s2, s2 = chi^2 per dof of the better of the two fits (Kerr or shell), in
both directions (s2 > 1: errors inflated; s2 < 1: shrunk). The better fit is the best estimate of the noise level; a failing
model's chi^2/dof measures its own misfit. The data table gives Delta chi^2 raw and rescaled, and s2.
GRS 1915+105: a fourth panel moves the inclination (55, 57.5, 60, 62.5, 65 deg; 60 +- 5 deg from the jet), no prior; the M, D,
f_col panels are at 60 deg; mapping and gap at 60 deg. Its spins are all near 1, so its a* axis is linear in the Kerr ISCO radius.
Delta chi^2 is grey where even the better model's chi^2 is more than twice the lowest of the source's runs (a setting
strongly disfavoured for both models; chi^2/dof itself is not comparable between sources).
Also writes the companion data table <out>_data.{csv,md}: every fit, absolute chi^2 of each model, channels, dof.
Outputs: xspec/results/uniform/<cygx1|lmcx1|grs1915>_edges{.pdf,.png,_data.csv,_data.md}"""
import os, sys, glob, json, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from summarise_uniform import combine, U, CHI2   # noqa: E402
DISK = os.path.join(HERE, '..', '..', 'raytracing', 'results', 'disk')

S = {
    'cyg': dict(name='Cyg X-1', key='CygX-1', dir='cygx1', inc='27.5', map='fit_kev_160x96_i27.5_CygX-1_binary.txt',
                obs=['6643010101', '6643010102', '6643010103'], lab=['epoch 1', 'epoch 2', 'epoch 3'],
                file=lambda o, t: f"{U}/cygx1/fit_real_CygX-1_{o}_{t}.txt", incs=None,
                edges=[('M', [('M19.0', '19.0'), ('', '21.2'), ('M23.4', '23.4')]), ('D', [('D2.05', '2.05'), ('', '2.22'), ('D2.40', '2.40')]),
                       ('f', [('f1.6', '1.6'), ('', '1.7'), ('f1.8', '1.8')])],
                xl=(0.899, 1.0), chis=[0.86, 0.87, 0.882, 0.883, 0.89, 0.9, 0.938], below=[False, True, True],
                spectra='NICER + NuSTAR A + B',
                note="NICER 1-10 keV + NuSTAR FPMA/FPMB 3-79 keV per epoch, inclination 27.5 deg. Epochs 1 and 2: NICER "
                     "6643010101 and 6643010102 (2023 May), each with the half of NuSTAR 80902318002 it overlaps; epoch 3: "
                     "NICER 6643010103 with NuSTAR 80902318006 (June). Common spin: the nine spectra together, every other "
                     "parameter per epoch, dof = sum of the epochs' dof + 2."),
    'lmc': dict(name='LMC X-1', key='LMCX-1', dir='lmcx1', inc='36.4', map='fit_kev_160x96_i36.4_LMCX-1.txt',
                obs=['NICER+NuSTAR'], lab=['NICER + NuSTAR'],
                file=lambda o, t: f"{U}/lmcx1/fit_real_LMCX-1_{t}.txt", incs=None,
                edges=[('M', [('M9.50', '9.50'), ('', '10.91'), ('M12.32', '12.32')]),
                       ('D', [('D45.88', '45.88'), ('', '48.10'), ('D50.32', '50.32')]), ('f', [('f1.6', '1.6'), ('', '1.7'), ('f1.8', '1.8')])],
                xl=(0.75, 1.0), chis=[0.75, 0.8, 0.85, 0.882, 0.883, 0.938], below=[True, True, True],
                side=True, rowscale=0.62, ylo=0.7,
                spectra='NICER + NuSTAR A + B',
                note="NICER 5100070106 1-10 keV + NuSTAR 90801324002 FPMA/FPMB 3-30 keV (October 2022), one observation, "
                     "inclination 36.38 deg, no reflection."),
    'grs': dict(name='GRS 1915+105', key='GRS1915+105', dir='grs1915', inc='60', map='fit_kev_160x96_i60_GRS1915+105.txt',
                obs=['10408-01-20-00', '10408-01-20-01', '30703-01-13-00'], lab=['observation 1', 'observation 2', 'observation 3'],
                file=lambda o, t: f"{U}/grs1915/fit_real_GRS1915+105_{o}_{t}.txt", incs=True,
                edges=[('M', [('M10.4', '10.4'), ('', '12.4'), ('M14.4', '14.4')]), ('D', [('D7.0', '7.0'), ('', '8.6'), ('D10.6', '10.6')]),
                       ('f', [('f1.6', '1.6'), ('', '1.7'), ('f1.8', '1.8')]),
                       ('i', [('i55', '55'), ('i57.5', '57.5'), ('', '60'), ('i62.5', '62.5'), ('i65', '65')])],
                xl=(0.96, 0.99995), xt=[0.96, 0.98, 0.99, 0.995, 0.999, 0.9999], chis=[0.883, 0.89, 0.9, 0.91, 0.92, 0.938], below=[False, True, True, True], risco=True,
                side=True, rowscale=0.62,
                spectra='RXTE PCA',
                note="Three RXTE PCA spectra, 3-25 keV, 1% systematics, wind absorption; inclination 60 deg (jet, 60 +- 5 deg) "
                     "except in the inclination rows, no prior. Common spin: the three spectra together, every other parameter "
                     "per observation."),
}
SRC = S[sys.argv[1] if len(sys.argv) > 1 else 'cyg']
TITLES = {'M': r'mass $M$ [$M_\odot$]', 'D': r'distance $D$ [kpc]', 'f': r'colour correction $f_{\rm col}$',
          'i': r'inclination $i$ [deg]'}
PANELS = [(TITLES[q], rows) for q, rows in SRC['edges']]
INK, INK2, MUTED, GRID, BAND = '#0b0b0b', '#52514e', '#8a8984', '#e6e5e0', '#ecebe6'
COL = {'ISCO': '#2a78d6', 'surface': '#eb6834'}
MARK = ['o', 's', '^']
MULTI = len(SRC['obs']) > 1
CH = json.load(open(os.path.join(U, 'channels.json')))[SRC['key']]
CHK = sorted(CH)                                              # channels.json keys, in observation order

# ray-traced mapping chi -> Kerr a*, per branch
mp = {'isco': [], 'surface': []}
for l in open(os.path.join(DISK, SRC['map'])):
    t = l.split()
    if len(t) > 6 and t[1] in mp:
        mp[t[1]].append((float(t[0]), float(t[6].lstrip('>'))))
iso, sur = np.array(mp['isco']), np.array(mp['surface'])
assert abs(iso[-1, 0] - 0.882) < 1e-6 and abs(sur[0, 0] - 0.883) < 1e-6, 'mapping table lacks the branch ends 0.882/0.883'
GAP = (iso[-1, 1], sur[0, 1])


def r_isco(a):
    """Kerr ISCO radius / M (Bardeen et al. 1972), prograde"""
    a = np.clip(np.asarray(a, float), -0.999999, 0.999999)
    z1 = 1 + np.cbrt(1 - a * a) * (np.cbrt(1 + a) + np.cbrt(1 - a)); z2 = np.sqrt(3 * a * a + z1 * z1)
    return 3 + z2 - np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


_AG = np.linspace(0, 0.999999, 20001)
FWD = (lambda a: -r_isco(a)) if SRC.get('risco') else (lambda a: np.asarray(a, float))     # x coordinate of a Kerr spin
INV = (lambda x: np.interp(x, -r_isco(_AG), _AG)) if SRC.get('risco') else (lambda x: np.asarray(x, float))


def mimic(chi):
    """Kerr spin that a black shell of spin chi mimics (ray-traced)"""
    t = iso if chi <= CHI2 + 1e-9 else sur
    return float(np.interp(chi, t[:, 0], t[:, 1]))


def tag(edge):
    if SRC['incs']:                                          # GRS: the central inclination 60 deg is tagged U_i60
        return f"U_{edge}" if edge else "U_i60"
    return f"U_{edge}" if edge else "U"


def fit(obs, edge):
    """combine() of these observations"""
    f = [SRC['file'](o, tag(edge)) for o in obs]
    assert all(map(os.path.exists, f)), f
    return combine(f), None


def pt(r, best):
    return dict(a=r['krdisk'][0], chi=r['bsdisk'][0], br=r['bsdisk'][3], d=r['bsdisk'][1] - r['krdisk'][1],
                s2=min(r['krdisk'][1] / r['krdisk'][2], r['bsdisk'][1] / r['bsdisk'][2]),   # better fit's chi^2/dof
                rk=r['krdisk'][1] / r['krdisk'][2], rs=r['bsdisk'][1] / r['bsdisk'][2], full=r, best=best)


cache = {}
def run(edge):
    if edge not in cache:
        ep = [pt(*fit([o], edge)) for o in SRC['obs']] if MULTI else []
        cache[edge] = dict(ep=ep, sum=pt(*fit(SRC['obs'], edge)))
    return cache[edge]


# ---------------- figure ----------------
plt.rcParams.update({'font.size': 7, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'xtick.major.size': 2.5,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'ytick.major.size': 0, 'mathtext.fontset': 'stix',
                     'font.family': 'STIXGeneral'})
NR = [len(rows) for _, rows in PANELS]
HR = [n + 0.9 for n in NR]                                   # panel heights: rows + header
SIDE = SRC.get('side', False)                                # chi labels beside the dots (compact rows)
fig, axs = plt.subplots(len(PANELS), 1, figsize=(3.4, (3.35 if MULTI else 3.1) * SRC.get('rowscale', 1.0) * sum(HR) / 11.7 + (0.9 if SIDE else 0)),
                        sharex=True,
                        gridspec_kw=dict(hspace=0.3, height_ratios=HR))
XL = SRC['xl']
from matplotlib.transforms import ScaledTranslation
COLS = {'d': 0.40, 'k': 0.69, 's': 0.95}                     # right edges of the columns right of the axes [inch]:
                                                             # Delta chi^2, chi^2/dof of Kerr, of the shell
FIT = 'common spin' if MULTI else 'fit'
if SRC.get('risco'):
    axs[0].set_xscale('function', functions=(FWD, INV))
ALL = [run(e)['sum'] for _, rows in PANELS for e, _ in rows]
FLOOR = min(min(p['full']['krdisk'][1], p['full']['bsdisk'][1]) for p in ALL)   # lowest chi^2 of any run of this source

for j, (ax, (title, rows)) in enumerate(zip(axs, PANELS)):
    below = SRC['below'][j]                                  # chi labels below the dots (clear of the tracks and headers)
    data = [run(e) for e, _ in rows]; ys = np.arange(len(rows))[::-1].astype(float)   # low edge on top
    TOP = len(rows) - 0.28                                   # height of the header line (data units)
    XT = blended_transform_factory(ax.transAxes, ax.transData)
    CT = {c: XT + ScaledTranslation(v, 0, fig.dpi_scale_trans) for c, v in COLS.items()}   # x = 1: right edge of the axes
    ax.axvspan(*GAP, color=BAND, lw=0, zorder=0)
    ax.grid(axis='x', color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s_ in ('top', 'right', 'left'):
        ax.spines[s_].set_visible(False)
    for k in range(len(data[0]['ep'])):                      # tracks of the observations alone
        xs = [d['ep'][k]['a'] for d in data]
        ax.plot(xs, ys, color=MUTED, lw=0.5, zorder=2)
        ax.plot(xs, ys, MARK[k], ls='', ms=3.3, mfc='white', mec=INK2, mew=0.65, zorder=3)
    ax.plot([d['sum']['a'] for d in data], ys, color=INK, lw=1.1, zorder=4, solid_capstyle='round')
    for d, y in zip(data, ys):
        s = d['sum']
        ax.plot(s['a'], y, 'o', ms=5.8, mfc=COL[s['br']], mec='white', mew=0.9, zorder=5)
        for p, size in [(s, 5.8)] + [(e, 3.3) for e in d['ep']]:
            am = mimic(p['chi'])
            if GAP[0] < p['a'] < GAP[1] and abs(am - p['a']) > 0.002:   # Kerr spin in the gap, black shell visibly off
                ax.plot([p['a'], am], [y, y], color=COL[p['br']], lw=0.9, zorder=4.5)
                ax.plot(am, y, 'o', ms=size * 0.85, mfc='white', mec=COL[p['br']], mew=1.0, zorder=4.6)
        if SIDE:                                             # beside the dot, at its height: left at the grid edge,
            edge = not SRC.get('risco') and (s['a'] - XL[0]) / (XL[1] - XL[0]) < 0.2   # near the left edge: right of the dot, above/below off the track
            right = s['a'] < 0.99965 and (edge or any(e['a'] < s['a'] for e in d['ep']))   # right where the single fits lie left
            under = right and s['a'] > 0.999                 # too close to the grid edge for a label on the right
            ax.annotate(rf"$\chi={s['chi']:.3f}$", (s['a'], y),
                        xytext=(0, -4.5) if under else (4, 3.5 if y == ys[0] else -3.5) if edge else (5 if right else -5, 0),
                        textcoords='offset points', ha='center' if under else 'left' if right else 'right',
                        va='top' if under else ('bottom' if y == ys[0] else 'top') if edge else 'center', fontsize=5.8, color=COL[s['br']], zorder=6,
                        bbox=dict(boxstyle='square,pad=0.02', fc='white', ec='none', alpha=0.85))
        else:
            ax.annotate(rf"$\chi={s['chi']:.3f}$", (s['a'], y), xytext=(0, -4 if below else 4), textcoords='offset points',
                        ha='center', va='top' if below else 'bottom', fontsize=5.8, color=COL[s['br']], zorder=6,
                        bbox=dict(boxstyle='square,pad=0.02', fc='white', ec='none', alpha=0.85))
        poor = min(s['full']['krdisk'][1], s['full']['bsdisk'][1]) > 2 * FLOOR   # setting strongly disfavoured for both: grey
        ax.text(1, y, f"{s['d']:+.1f}", ha='right', va='center', fontsize=6.5, color=MUTED if poor else INK,
                clip_on=False, transform=CT['d'])
        for c, k in (('k', 'rk'), ('s', 'rs')):              # chi^2 per degree of freedom of this fit, Kerr and shell
            ax.text(1, y, f"{s[k]:.2f}", ha='right', va='center', fontsize=6, color=INK2, clip_on=False, transform=CT[c])
    ax.set_yticks(ys, [v for e, v in rows])
    for lab, (e, v) in zip(ax.get_yticklabels(), rows):
        if e == '':
            lab.set_fontweight('bold')                       # central value
    ax.set_ylim(ys[-1] - (SRC.get('ylo', 0.45) if SIDE else 0.8 if below else 0.4), TOP + (0.45 if j == 0 else 0.12))   # room under the chi scale
    ax.text(-0.15, TOP, title, fontsize=7, color=INK, va='center', ha='left', transform=XT)
    if j == 0:                                               # column headers
        for c, lab in (('d', r'$\Delta\chi^2$'), ('k', 'Kerr'), ('s', 'shell')):
            ax.text(1, TOP, lab, ha='right', va='center', fontsize=6, color=INK2, clip_on=False, transform=CT[c])
        ax.text(1, TOP + 0.62, r'$\chi^2/\nu$', ha='center', va='center', fontsize=6, color=INK2, clip_on=False,
                transform=XT + ScaledTranslation((COLS['k'] + COLS['s']) / 2 - 0.1, 0, fig.dpi_scale_trans))
F0, F1 = FWD(XL[0]), FWD(XL[1])
gx = (FWD(max(GAP[0], XL[0])) + FWD(GAP[1])) / 2              # centre of the visible part of the gap (axis coordinate)
gf = float((gx - F0) / (F1 - F0))
if 0.25 < gf:                                                # 'gap' on the header line, clear of the title
    axs[0].text(gf, len(PANELS[0][1]) - 0.28, 'gap', ha='center', va='center', fontsize=6.5, color=INK2,
                transform=blended_transform_factory(axs[0].transAxes, axs[0].transData))
elif gf < 0.25:                                              # gap at the left edge: inside the band, upright
    axs[0].text(gx if not SRC.get('risco') else INV(gx), (len(PANELS[0][1]) - 1) / 2, 'gap', ha='center', va='center',
                fontsize=6.5, color=INK2, rotation=90)
else:
    axs[-1].text(gf, -0.55 - 0.15 * (SRC['below'][-1]), 'gap', ha='center', va='center', fontsize=6.5, color=INK2,
                 transform=blended_transform_factory(axs[-1].transAxes, axs[-1].transData))
axs[-1].set_xlim(*XL)
tx = axs[0].twiny()                                          # black-shell spin scale, breaking at the gap
if SRC.get('risco'):
    tx.set_xscale('function', functions=(FWD, INV))
tx.set_xlim(*XL)
CHIS = SRC['chis']
tx.set_xticks([mimic(c) for c in CHIS], [f"{c:.3f}".rstrip('0') if c in (0.882, 0.883, 0.938) else f"{c:.2f}" for c in CHIS],
              fontsize=6)
for lab, c in zip(tx.get_xticklabels(), CHIS):
    lab.set_color(COL['ISCO'] if c <= CHI2 else COL['surface'])
t2 = axs[0].twiny()
if SRC.get('risco'):
    t2.set_xscale('function', functions=(FWD, INV))
t2.set_xlim(*XL); t2.set_xticks([])
for t_, (lo, hi), c in ((tx, (XL[0], GAP[0]), COL['ISCO']), (t2, (GAP[1], XL[1]), COL['surface'])):
    for s_ in ('left', 'right', 'bottom'):
        t_.spines[s_].set_visible(False)
    if hi > lo:                                              # the ISCO part may lie left of the axis
        t_.spines['top'].set_bounds(lo, hi); t_.spines['top'].set_color(c); t_.spines['top'].set_linewidth(0.8)
    else:
        t_.spines['top'].set_visible(False)
tx.tick_params(axis='x', length=2, pad=1.5)
tx.set_xlabel(r'black-shell spin $\chi$, at the Kerr spin it mimics', fontsize=7, color=INK2, labelpad=3)
if SRC.get('risco'):
    axs[-1].set_xticks(SRC['xt'], [f"{v:g}" for v in SRC['xt']])
    axs[-1].set_xlabel(r'Kerr spin $a_*$ (scale linear in $r_{\rm ISCO}$; 0.9999: edge of the Kerr grid)')
else:
    axs[-1].set_xlabel(r'Kerr spin $a_*$')

L = lambda **k: Line2D([], [], **k)
h = [L(color=INK, lw=1.1, marker='o', ms=5.5, mfc=COL['ISCO'], mec='white', label=f'{FIT}, ISCO'),
     L(color=INK, lw=1.1, marker='o', ms=5.5, mfc=COL['surface'], mec='white', label=f'{FIT}, surface'),
     L(color=COL['surface'], lw=0.9, marker='o', ms=4.5, mfc='white', mec=COL['surface'], mew=1.0, label='shell, if in gap')]
if MULTI:
    EPR = [run('')['ep'][k]['rk'] for k in range(len(SRC['obs']))]   # Kerr chi^2/dof of each observation, central values
    h += [L(color=MUTED, lw=0.5, marker=MARK[k], ms=3.3, mfc='white', mec=INK2,
            label=rf"{SRC['lab'][k]} alone, $\chi^2/\nu={EPR[k]:.2f}$") for k in range(len(SRC['obs']))]
fig.legend(handles=h, loc='upper center', ncol=2 if MULTI else 3, frameon=False, fontsize=6,
           bbox_to_anchor=(0.5, 0.035 if MULTI else 0.0 if SIDE else 0.03), handletextpad=0.3, columnspacing=1.5 if MULTI else 1.0,
           handlelength=1.5)
fig.subplots_adjust(left=0.15, right=0.71, top=1 - 0.11 * 11.7 / sum(HR), bottom=(0.15 if MULTI else 0.12) * 11.7 / sum(HR))
out = os.path.join(U, f"{SRC['dir']}_edges")
fig.savefig(out + '.pdf', bbox_inches='tight'); fig.savefig(out + '.png', dpi=200, bbox_inches='tight')
print(f"{SRC['name']}: gap at {SRC['inc']} deg {GAP[0]:.4f}-{GAP[1]:.4f}; wrote", out + '.{pdf,png}')

# ---------------- companion data table: every fit behind the figure ----------------
QS = [q for q, _ in SRC['edges']]
cen = {q: v for q, rows in SRC['edges'] for e, v in rows if e == ''}
VAL = {e: {q: v} for q, rows in SRC['edges'] for e, v in rows if e}
HEAD = ['run'] + [{'M': 'M_Msun', 'D': 'D_kpc', 'f': 'f_col', 'i': 'incl_deg'}[q] for q in QS] + ['data', 'channels_per_spectrum', 'channels', 'dof', 'free_par',
        'kerrbb_a', 'kerrbb_chi2', 'krdisk_a', 'krdisk_chi2', 'krdisk_chi2_per_dof', 'shell_chi', 'shell_branch', 'shell_chi2',
        'shell_ISCO_best_chi', 'shell_ISCO_best_chi2', 'shell_surface_best_chi', 'shell_surface_best_chi2',
        'shell_chi2_per_dof', 's2_better_fit_chi2_per_dof', 'Delta_chi2_shell_minus_krdisk', 'Delta_chi2_rescaled_to_chi2nu_1',
        'Kerr_a_mimicked_by_best_shell']
rows = []
for edge in [''] + [e for q, rows in SRC['edges'] for e, _ in rows if e]:
    v = VAL.get(edge, {}); par = [v.get(q) or cen[q] for q in QS]
    d = run(edge)
    items = [(f"{SRC['lab'][k]} alone", d['ep'][k], [CHK[k]]) for k in range(len(d['ep']))]
    items += [(f"{len(SRC['obs'])} observations, common spin" if MULTI else SRC['lab'][0], d['sum'], CHK)]
    for lab, p, keys in items:
        r = p['full']; kb, kr, bs = r['kerrbb'], r['krdisk'], r['bsdisk']; br = bs[4]
        per = [sum(CH[k_]['spectra'][n][3] for k_ in keys) for n in range(len(CH[keys[0]]['spectra']))]
        n = sum(per)
        row = [edge or 'nominal', *par, lab, '+'.join(map(str, per)), n, kr[2], n - kr[2], f"{kb[0]:.4f}", f"{kb[1]:.1f}",
               f"{kr[0]:.4f}", f"{kr[1]:.1f}", f"{kr[1] / kr[2]:.3f}", f"{bs[0]:.4f}", bs[3], f"{bs[1]:.1f}",
               f"{br['ISCO'][0]:.4f}", f"{br['ISCO'][1]:.1f}", f"{br['surface'][0]:.4f}", f"{br['surface'][1]:.1f}",
               f"{bs[1] / bs[2]:.3f}", f"{p['s2']:.3f}", f"{p['d']:+.1f}", f"{p['d'] / p['s2']:+.1f}", f"{mimic(p['chi']):.4f}"]
        rows.append(row)
with open(out + '_data.csv', 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(HEAD); w.writerows(rows)
MD = ['run'] + (['incl. [deg]'] if 'i' in QS else []) + ['data', f"channels ({SRC['spectra']})", 'dof', 'kerrbb a / chi^2', 'krdisk a / chi^2 (per dof)',
      'shell chi [branch] / chi^2 (per dof)', 'other branch chi^2', 'Delta chi^2 (rescaled to chi^2/dof = 1)']
with open(out + '_data.md', 'w') as fo:
    fo.write(f"# {SRC['name']}: data behind the edges figure ({os.path.basename(out)}.pdf)\n\n"
             f"Uniform comparison (fits: xspec/runs/07_fit_uniform.sh; this table: xspec/runs/plot_edges.py "
             f"{sys.argv[1] if len(sys.argv) > 1 else 'cyg'}): {SRC['note']} Each run moves "
             "one of mass, distance, colour correction to its 1-sigma edge, the others at their central values. chi^2 is the "
             "goodness-of-fit statistic; chi is the black-shell spin. krdisk is our ray-traced Kerr disk (the reference for "
             "Delta chi^2), kerrbb the standard Kerr model, shell the black-shell disk (bsdisk). Each chi^2 is the minimum of "
             "the spin profile (parabolic refinement; black shell per branch, never across the jump at chi_2 = 0.8822). "
             "Channels: noticed after grouping and removal of bad channels (count_channels.py); free parameters = channels - "
             "dof. Rescaled: Delta chi^2 / s2, with s2 the chi^2 per dof of the better of the two fits (krdisk or shell), in both "
             "directions (s2 > 1 inflates the errors, s2 < 1 shrinks them); Delta chi^2 = -2 ln(likelihood ratio) only if the "
             "errors are right, and s2 = 1 is what right errors give. "
             f"Gap at {SRC['inc']} deg (Kerr spins no black shell mimics, ray-traced): {GAP[0]:.4f}-{GAP[1]:.4f}. "
             f"All columns, including the per-branch minima and the Kerr spin each best black shell mimics: "
             f"{os.path.basename(out)}_data.csv.\n\n")
    fo.write('| ' + ' | '.join(MD) + ' |\n|' + '---|' * len(MD) + '\n')
    for r in rows:
        h_ = dict(zip(HEAD, r)); other = 'surface' if h_['shell_branch'] == 'ISCO' else 'ISCO'
        fo.write(f"| {h_['run']} | " + (f"{h_['incl_deg']} | " if 'i' in QS else '') + f"{h_['data']} | {h_['channels_per_spectrum'].replace('+', ' + ')} = {h_['channels']} | "
                 f"{h_['dof']} | {h_['kerrbb_a']} / {h_['kerrbb_chi2']} | {h_['krdisk_a']} / {h_['krdisk_chi2']} "
                 f"({h_['krdisk_chi2_per_dof']}) | {h_['shell_chi']} [{h_['shell_branch']}] / {h_['shell_chi2']} ({h_['shell_chi2_per_dof']}) | "
                 f"{h_[f'shell_{other}_best_chi2']} | {h_['Delta_chi2_shell_minus_krdisk']} ({h_['Delta_chi2_rescaled_to_chi2nu_1']}) |\n")
print('wrote', out + '_data.{csv,md}', len(rows), 'rows')
