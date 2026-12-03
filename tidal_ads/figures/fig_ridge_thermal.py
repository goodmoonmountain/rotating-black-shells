"""paper (thermal) figure: the thermal family runs along the ridge of maximum entropy.

(a) Contour map of the entropy deficit 100 (1 - s/s_max(chi)) over (chi, T2) (2D; was a 3D surface until 26 Nov), on the straight line in tide space from pure AdS (lam = 0) through the
    entropy maximum (lam = 1) to lam = 1.3 (all 16 tides scale with lam; T2 = lam * T2_max). Rose line: the branch of entropy
    maxima built from the static shell (maxent_branch.py, no equilibrium imposed). Black dashed line: thermal shells of the
    same grid (tidal_ads/nonpert/results/family_thermal_56_32_25.pkl, solved WITH equilibrium imposed, independent).
    Orange: Newton climbs from pure AdS at chi = 0.3, 0.7, 0.9 (all 16 modes move; projected on T2).
(b)-(c) The entropy on the plane through pure AdS (a = 0) and the maximum (a = 1) spanned with the softest Hessian direction (b),
    at chi = 0.3, 0.7 (maxent/surface/contour_data.py + contour_fill.py): contours of
    (1 - s/s_max)/(1 - s_AdS/s_max); points with anisotropy > ANI_CUT = 2.5 are masked (rest-frame edge, s formula invalid).
ridge_data.{csv,md} still holds the maxima-vs-thermal agreement table (quoted in the text, no longer plotted).
Grid 56x32x25, K = 8 tide modes per type. Data: maxent/surface/data/line_chi*.npz (ridge_data.py), maxent/results/
branch_56_32_25_K8.pkl, maxent/results/maxent_chi*_pure_56_32_25_K8.pkl.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_ridge_thermal.py
Writes tidal_ads/figures/electromagnetic/ridge.{pdf,png}, ridge_data.{csv,md} (the branch/thermal/pure table) and
ridge_surface_data.csv (the full surface of panel a), ridge_contour_data.csv (panels b-d), ridge_climbs_data.csv (every climb iterate, pure-AdS and deformed starts).
The climb from a deformed AdS interior (chi = 0.7, maxent.py --start kick) is drawn dashed with triangles in (a) and (c)."""
import os, sys, glob, pickle
import numpy as np
fmt = lambda v: '' if not np.isfinite(v) else f'{v:.8g}'
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'docs', 'figures', 'shared'))
import plotstyle as S
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import colors, cm
from matplotlib.lines import Line2D

MX = os.path.join(REPO, 'maxent'); OUT = os.path.join(HERE, 'electromagnetic')
L = sorted([dict(np.load(f)) for f in glob.glob(os.path.join(MX, 'surface', 'data', 'line_chi*.npz'))], key=lambda d: float(d['chi']))
br = pickle.load(open(os.path.join(MX, 'results', 'branch_56_32_25_K8.pkl'), 'rb'))
th = sorted([r for r in pickle.load(open(os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'family_thermal_56_32_25.pkl'), 'rb'))
             if len(r['tm']) == 8], key=lambda r: r['chi'])
climbs = {c: pickle.load(open(os.path.join(MX, 'results', f'maxent_chi{c:.4f}_pure_56_32_25_K8.pkl'), 'rb'))['path'] for c in (0.3, 0.7, 0.9)}
# climb from an arbitrarily deformed AdS interior (maxent.py 0.7 --start kick: T2 = -0.245, W1 = 0.014 and other modes)
kicks = {0.7: pickle.load(open(os.path.join(MX, 'results', 'maxent_chi0.7000_kick_56_32_25_K8.pkl'), 'rb'))['path']}

# ---- surface of panel (a)
lam = np.round(np.arange(0, 1.3001, 0.05), 4)
chis = np.array([0.0] + [float(d['chi']) for d in L])
Ssurf = np.full((len(chis), len(lam)), np.nan); T2 = np.zeros_like(Ssurf)
Ssurf[0] = br[0]['s']
for i, d in enumerate(L, 1):
    for j, l in enumerate(lam):
        k = np.where(np.isclose(d['lam'], l))[0]
        if len(k): Ssurf[i, j] = d['s'][k[0]]
    T2[i] = lam * float(d['T2max'])
j1 = int(np.where(np.isclose(lam, 1.0))[0][0]); smax = Ssurf[:, j1]
DEF = 1 - Ssurf / smax[:, None]                    # entropy deficit, >= 0, zero on the crest
CH = np.repeat(chis[:, None], len(lam), 1)

# ---- branch vs thermal, at spins where a thermal row exists exactly
crest = dict(chi=np.array([r['chi'] for r in br]), T2=np.array([r['tides'][0] for r in br]), s=np.array([r['s'] for r in br]),
             tol=np.array([r['tolman'] for r in br]), rig=np.array([r['rigid'] for r in br]), ani=np.array([r['aniso'] for r in br]),
             M2=np.array([r['M2'] for r in br]), hess=np.array([float(np.max(r['hess_ev'])) for r in br]))
rows = []
for r in br:
    c = r['chi']; ex = [q for q in th if abs(q['chi'] - c) < 1e-9]
    if c == 0.0:
        rows.append((c, r['tides'][0], 0.0, float(np.max(np.abs(r['tides']))), abs(r['tides'][0]), np.nan, np.nan)); continue
    if not ex: rows.append((c, r['tides'][0], np.nan, np.nan, np.nan, np.nan, np.nan)); continue
    q = ex[0]; tq = np.concatenate([q['tm'], q['wm']])
    rows.append((c, r['tides'][0], q['tm'][0], float(np.max(np.abs(r['tides'] - tq))), abs(r['tides'][0] - q['tm'][0]),
                 q['M2_ratio'], abs(r['M2'] - q['M2_ratio'])))
rows = np.array(rows)
pure = dict(chi=chis[1:], tol=np.array([d['tolman'][0] for d in L]), rig=np.array([d['rigid'][0] for d in L]),
            ani=np.array([d['aniso'][0] for d in L]), s=np.array([d['s'][0] for d in L]))

# ---- contour planes (maxent/surface/contour_data.py): plane through pure AdS (a = 0) and the maximum (a = 1, b = 0)
CT = {}
ANI_CUT = 2.5                       # max |p_y - p_phi|/eps; pure AdS itself has 1.3 at chi = 0.9
for c in (0.3, 0.7):
    fs = sorted(glob.glob(os.path.join(MX, 'surface', 'data', f'contour_chi{c:.4f}_w*of*.npz')))
    if not fs: continue
    D = [dict(np.load(f)) for f in fs]; d0 = D[0]; Sg = np.full_like(d0['S'], np.nan); An = Sg.copy()
    for d in D:
        for i in d['rows']: Sg[i] = d['S'][i]; An[i] = d['aniso'][i]
    for f in glob.glob(os.path.join(MX, 'surface', 'data', f'contourfill_chi{c:.4f}_w*of*.npz')):   # second pass, walks along b
        d = dict(np.load(f)); m = np.isnan(Sg) & np.isfinite(d['S']); Sg[m] = d['S'][m]; An[m] = d['aniso'][m]
    Sg[An > ANI_CUT] = np.nan        # near the rest-frame edge the local-equilibrium entropy is not valid (Sec. V D)
    n = float(d0['tnorm']); e1, e2 = d0['e1'], d0['e2']; smx = float(d0['smax'])
    dp = 1 - float(np.load(os.path.join(MX, 'surface', 'data', f'line_chi{c:.4f}.npz'))['s'][0]) / smx
    path = np.array([[np.dot(q['t'], e1) / n, np.dot(q['t'], e2) / n] for q in climbs[c]])
    kpath = np.array([[np.dot(q['t'], e1) / n, np.dot(q['t'], e2) / n] for q in kicks[c]]) if c in kicks else None
    CT[c] = dict(A=d0['A'], B=d0['B'], S=Sg, smax=smx, dpure=dp, rel=(1 - Sg / smx) / dp, path=path, kpath=kpath, e1=e1, e2=e2, n=n)
    print(f"chi {c}: grid max s/smax - 1 = {np.nanmax(Sg) / smx - 1:.2e} at "
          f"{np.unravel_index(np.nanargmax(Sg), Sg.shape)}, NaN points {int(np.isnan(Sg).sum())}")

# ---- figure: (a) the ridge over spin, (b)-(c) the entropy on a plane through tide space at chi = 0.3, 0.7
S.setup()
fig = plt.figure(figsize=(S.WIDE, 2.7))
ax = fig.add_axes([0.055, 0.2, 0.27, 0.68])
cax_a = fig.add_axes([0.335, 0.2, 0.010, 0.68])
cxs = [fig.add_axes([0.475 + 0.225 * k, 0.2, 0.19, 0.68]) for k in range(2)]
CREST, THERM, CLIMB = S.RED, S.BLUE, S.ORANGE
THERM_A = '#111111'                # 'equilibrium imposed' in panel (a): black dashes over the rose crest (blue circles were hidden)
cmap = colors.LinearSegmentedColormap.from_list('g', plt.get_cmap('Greys')(np.linspace(0.02, 0.62, 256)))

# (a) the ridge as a contour map over (chi, T2): the entropy deficit 100 (1 - S/S_max) at fixed spin, on the line from
# pure AdS (lam = 0) through the maximum (lam = 1) to lam = 1.3. The grid is curvilinear (T2 = lam T2_max(chi)), so the filled
# region is the wedge 0 <= T2 <= 1.3 T2_max(chi); points without a solution (rest-frame edge at chi >= 0.9) are left blank.
D100 = np.ma.masked_invalid(np.clip(100 * DEF, 1e-3, 6.0))
anorm = colors.LogNorm(vmin=1e-3, vmax=6.0)
acmap = colors.LinearSegmentedColormap.from_list('ga', plt.get_cmap('Greys')(np.linspace(0.02, 0.5, 256)))   # light greys, as panels b-c: dark labels and coloured curves stay readable
ax.contourf(CH, T2, D100, levels=np.geomspace(1e-3, 6.0, 25), norm=anorm, cmap=acmap, extend='both')
cla = ax.contour(CH, T2, D100, levels=[0.001, 0.01, 0.1, 1.0], colors=S.INK2, linewidths=0.5)
ax.clabel(cla, levels=[0.01, 0.1, 1.0], fmt=lambda v: f'{v:g}%', fontsize=5.5, inline_spacing=1)
ax.plot(crest['chi'], crest['T2'], color=CREST, lw=2.0, zorder=10, solid_capstyle='butt')
m = np.isfinite(rows[:, 2]) & (rows[:, 0] > 0)
ax.plot(rows[m, 0], rows[m, 2], color=THERM_A, lw=1.0, ls=(0, (3.0, 2.2)), zorder=11)
for c, p in climbs.items():
    ax.plot([c] * len(p), [q['t'][0] for q in p], '-o', color=CLIMB, lw=0.9, ms=2.0, zorder=12)
KICK = dict(color=CLIMB, lw=0.9, ls=(0, (2.0, 1.2)), marker='^', ms=2.6, mfc='white', mew=0.7)
for c, p in kicks.items():
    ax.plot([c + 0.02] * len(p), [q['t'][0] for q in p], zorder=13, **KICK)   # drawn at chi + 0.02 so it does not hide the pure-AdS climb
ax.axhline(0, color=S.INK2, lw=0.4, zorder=1)
ax.plot(list(climbs), [0] * len(climbs), 's', ms=3.6, mfc='white', mec=S.INK, mew=0.8, zorder=14)   # pure-AdS starts, as in (b)-(c)
ax.set_xlim(0, 0.95); ax.set_ylim(-0.29, 1.3 * max(float(d['T2max']) for d in L))
ax.set_xlabel(r'$\chi$', labelpad=1); ax.set_ylabel(r'tide $T_2$', labelpad=1)
ax.tick_params(labelsize=6.5)
ax.text(0.0, 1.03, '(a)', transform=ax.transAxes, va='bottom')
cba = fig.colorbar(cm.ScalarMappable(norm=anorm, cmap=acmap), cax=cax_a); cba.ax.tick_params(labelsize=6)
cba.set_label(r'$100\,(1-S/S_{\max})$', labelpad=1, fontsize=7)
ax.legend([Line2D([], [], color=THERM_A, lw=1.0, ls=(0, (3.0, 2.2))), Line2D([], [], color=CREST, lw=2.0),
           Line2D([], [], color=CLIMB, lw=0.9, marker='o', ms=2.0), Line2D([], [], **KICK)],
          ['equilibrium imposed', 'entropy maximized', 'from pure AdS', 'from an arbitrary deformation'],
          loc='upper left', frameon=False, fontsize=6, handlelength=1.8, borderaxespad=0.3)


LEV = [0.03, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
cnorm = colors.LogNorm(vmin=0.01, vmax=3.0)
for k, (c, bx) in enumerate(zip((0.3, 0.7), cxs)):
    bx.text(0.0, 1.03, f'({"bcd"[k]})  $\\chi={c}$', transform=bx.transAxes, va='bottom')
    if c not in CT: bx.text(0.5, 0.5, 'running', transform=bx.transAxes, ha='center'); continue
    d = CT[c]; AA, BB = np.meshgrid(d['A'], d['B'])
    R = np.ma.masked_invalid(np.clip(d['rel'], 0.01, 3.0))
    cf = bx.contourf(AA, BB, R, levels=np.geomspace(0.01, 3.0, 25), norm=cnorm, cmap=cmap, extend='both')
    cl = bx.contour(AA, BB, R, levels=LEV, colors=S.INK2, linewidths=0.5)
    bx.clabel(cl, levels=[0.1, 1.0], fmt=lambda v: f'{v:g}', fontsize=5.5, inline_spacing=1)
    bx.plot(d['path'][:, 0], d['path'][:, 1], '-o', color=CLIMB, lw=0.9, ms=2.2, zorder=5)
    if d['kpath'] is not None:      # starts at a = -0.72, left of the plotted window; drawn clipped, entering from the left
        bx.plot(d['kpath'][:, 0], d['kpath'][:, 1], zorder=5, **KICK)
    bx.plot([1], [0], 'o', ms=4.5, mfc=CREST, mec=THERM_A, mew=0.9, zorder=6)   # equilibrium: crest colour of (a), black edge for 'imposed'
    bx.plot([0], [0], 's', ms=3.6, mfc='white', mec=S.INK, mew=0.8, zorder=6)
    ok = np.isfinite(d['S']).any(axis=1)
    bx.add_patch(matplotlib.patches.Rectangle((0, 0), 1, 1, transform=bx.transAxes, facecolor='white', edgecolor=S.GRID,
                 hatch='////', lw=0, zorder=-1))
    bx.set_xlim(d['A'][0], d['A'][-1])
    bx.set_ylim(min(d['B'][ok][0], d['path'][:, 1].min() - 0.03), max(d['B'][ok][-1], d['path'][:, 1].max() + 0.03))
    if k == 0: bx.set_ylabel(r'direction of slowest entropy decrease', labelpad=1)
    bx.tick_params(labelsize=6.5)
fig.text(0.475 + 0.2, 0.05, r'toward the maximum (pure-AdS interior at 0, maximum at 1)', ha='center', fontsize=8)
cbx = fig.add_axes([0.905, 0.2, 0.012, 0.68])
cb2 = fig.colorbar(cm.ScalarMappable(norm=cnorm, cmap=cmap), cax=cbx); cb2.ax.tick_params(labelsize=6.5)
cb2.set_label(r'$(1-S/S_{\max})\,/\,(1-S_{\rm AdS}/S_{\max})$', labelpad=2)
cxs[0].legend([Line2D([], [], ls='none', marker='o', ms=4.5, mfc=CREST, mec=THERM_A, mew=0.9),
               Line2D([], [], ls='none', marker='s', ms=3.6, mfc='white', mec=S.INK, mew=0.8)], ['equilibrium', 'pure-AdS interior'],
              loc='lower left', frameon=False, fontsize=6, handletextpad=0.3, borderaxespad=0.2)

# contour data (every point of panels b-d)
with open(os.path.join(OUT, 'ridge_contour_data.csv'), 'w') as f:
    f.write('chi,a,b,s,deficit,deficit_over_pureAdS\n')
    for c, d in CT.items():
        for i, b in enumerate(d['B']):
            for j, a in enumerate(d['A']):
                if np.isfinite(d['S'][i, j]):
                    f.write(f"{c},{a:.6g},{b:.6g},{d['S'][i, j]:.10g},{1 - d['S'][i, j] / d['smax']:.6g},{d['rel'][i, j]:.6g}\n")

# every climb (pure-AdS and deformed starts): Newton iterates, T2 and the projection on the plane of (b)-(c)
with open(os.path.join(OUT, 'ridge_climbs_data.csv'), 'w') as f:
    f.write('chi,start,iteration,s,T2,W1,a_plane,b_plane,offplane\n')
    for start, P in (('pureAdS', climbs), ('deformed', kicks)):
        for c, p in P.items():
            for q in p:
                t = np.asarray(q['t'])
                if c in CT:
                    a = np.dot(t, CT[c]['e1']) / CT[c]['n']; b = np.dot(t, CT[c]['e2']) / CT[c]['n']
                    off = np.linalg.norm(t / CT[c]['n'] - a * CT[c]['e1'] - b * CT[c]['e2'])
                else: a = b = off = np.nan
                f.write(f"{c},{start},{q['it']},{q['s']:.12g},{t[0]:.8g},{t[len(t)//2]:.8g},{fmt(a)},{fmt(b)},{fmt(off)}\n")

os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, 'ridge.pdf'), dpi=400); fig.savefig(os.path.join(OUT, 'ridge.png'), dpi=200)

# ---- data tables (every number in the figure)
pmap = {round(c, 6): i for i, c in enumerate(pure['chi'])}
cols = ['chi', 'T2_maxima', 'T2_thermal', 'max_dtide_all16', 'dT2', 'M2r_maxima', 'M2r_thermal', 'dM2r', 's_maxima',
        'maxHess_maxima', 'tolman_maxima', 'rigid_maxima', 'aniso_maxima', 's_pureAdS', 'tolman_pureAdS', 'rigid_pureAdS', 'aniso_pureAdS']
out = []
for k, rw in enumerate(rows):
    c = rw[0]; i = pmap.get(round(c, 6))
    pv = [pure[x][i] for x in ('s', 'tol', 'rig', 'ani')] if i is not None else [np.nan] * 4
    out.append([c, rw[1], rw[2], rw[3], rw[4], crest['M2'][k], rw[5], rw[6], crest['s'][k], crest['hess'][k],
                crest['tol'][k], crest['rig'][k], crest['ani'][k]] + pv)
with open(os.path.join(OUT, 'ridge_data.csv'), 'w') as f:
    f.write(','.join(cols) + '\n'); [f.write(','.join(fmt(v) for v in L_) + '\n') for L_ in out]
with open(os.path.join(OUT, 'ridge_data.md'), 'w') as f:
    f.write('# Data of fig:ridge (tidal_ads/figures/fig_ridge_thermal.py)\n\nGrid 56x32x25, K = 8. _maxima: branch of entropy maxima '
            'from the static shell (maxent_branch.py, no equilibrium imposed); _thermal: thermal shell of the same grid at exactly '
            'this spin (empty where none); _pureAdS: the pure-AdS shell (lam = 0 of the line). d*: absolute differences. '
            's = X/M^{4/3}; maxHess = largest Hessian eigenvalue of s at the maximum (all negative = strict maximum). '
            'The surface of panel (a) is in ridge_surface_data.csv (chi, lam, T2, s, 1 - s/s_max).\n\n')
    f.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
    for L_ in out: f.write('| ' + ' | '.join(fmt(v) for v in L_) + ' |\n')
with open(os.path.join(OUT, 'ridge_surface_data.csv'), 'w') as f:
    f.write('chi,lam,T2,s,deficit\n')
    for i in range(len(chis)):
        for j in range(len(lam)):
            if np.isfinite(Ssurf[i, j]): f.write(f'{chis[i]:.6g},{lam[j]:.4g},{T2[i, j]:.8g},{Ssurf[i, j]:.10g},{DEF[i, j]:.6g}\n')
print('wrote', OUT + '/ridge.{pdf,png}, ridge_data.{csv,md}, ridge_surface_data.csv')
