"""THERMAL BRANCH copy of docs/figures/shared/fig_plunge_images.py (thermal row via plunge_thermal.install, twin 0.5832).
paper Fig. fig:plunge, panel (b): the plunging hot spot on the observer's screen, black shell chi = 0.6 (top row) and
its Kerr twin a* = 0.636 (bottom row), i = 20 deg, at three moments of paper Fig. fig:plunge:
  T = 20 M  both direct images still there;
  T = 28 M  the shell's direct image has switched off (its spot reached the surface at T = 25 M), the lensed images remain;
  T = 38 M  the shell's first lensed image (n = 1) has switched off too (T = 36 M), the next one (n = 2) carries on.
Point-source lensing exactly as viz/plunge_ps_movie.py (same image events, same twin: nudge, time shift and amplitude fitted in
raytracing/plunge_ps_fig.py, on the black shell's clock): every image of the stream (sigma = 0.15 M along the orbit) placed
at its screen position with flux g^4 x magnification, collected in a Gaussian window in observer time, blurred by 1.5 pixels.
Common log colour scale over 6 decades relative to the brightest panel. Dark disc: rays ending on the shell / in the horizon.
Also writes plunge_images_data.{csv,md}: the flux by image order at the three moments (from plunge_psfig_chi0.60.csv).
    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/fig_plunge_images.py [--scheme sim|viridis|magma|viridis_dark]
    -> plunge_images.pdf (sim, default), plunge_images_viridis.pdf, plunge_images_magma.pdf (white background),
    plunge_images_viridis_dark.pdf"""
import os, sys, numpy as np
_F = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_F, '../../docs/figures/shared'))
import plotstyle as S
HERE = S.HERE = os.path.join(_F, 'electromagnetic')            # outputs -> tidal_ads/figures/electromagnetic/
sys.path.insert(0, os.path.join(S.REPO, 'raytracing'))
import plunge_lightcurve as pl, plunge_pointsource as ps
sys.path.insert(0, os.path.join(_F, '../raytracing')); import plunge_thermal as pt
pt.install(alias=True)                                    # 'shell' -> thermal row, pl.OUT -> tidal_ads/results/plunge
from plunge_analysis import t_at_r
from scipy.ndimage import gaussian_filter
import matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

CASES = {0.6: ((0.5832, 0.006, -3.10, 1.045), (20.0, 28.0, 40.0)),     # thermal 0.6: direct image off at 22.95 M, n = 1 at 38.0
         0.9: ((0.8832, 0.008, 0.75, 1.011), (20.0, 26.0, 38.0))}      # thermal 0.9: direct off 25.25 M (Kerr's still 2e-4 at 26), n = 1 at 36.7
CHI = float(sys.argv[sys.argv.index('--chi') + 1]) if '--chi' in sys.argv else 0.6
TWIN = CASES[CHI][0]; SUF = '' if CHI == 0.6 else f'_chi{CHI:g}'          # Kerr spin, nudge, time shift [M], amplitude (plunge_ps_fig.py)
INC, SIGMA, NPIX, FOV, DEC = 20.0, 0.15, 400, 16.0, 6.0
TIMES = CASES[CHI][1]; CROP = 6.0                        # shown: +-CROP M of the 16 M screen


def events(model, c, delta, r_al, shift=0.0, amp=1.0):
    """all images of the stream's centre on the black shell's clock (as viz/plunge_ps_movie.py)"""
    C = pl.case(model, c); tr = pl.trajectory(C, delta=delta, n_orbits=3.0); u = C['unit']
    ring = f"ring_{model}_chi{c:.3f}_i{INC:g}_n720x240"; rmax = float(C['rbl'](C['x_isco'])) + 1.0
    d4 = np.load(os.path.join(pl.OUT, f"{model}_chi{c:.2f}_i{INC:g}_N400_fov16.npz"))
    sh = ps.load_sheets(model, c, INC, C, N=400, x_min=0.0)
    rg = dict(np.load(os.path.join(pl.OUT, ring + '.npz')))
    sh += [(n, ps.ring_sheet(rg, n, C['rbl'], x_min=0.0, r_max=rmax, L_max=1.2, tau_max=8.0 * u)) for n in (2, 3, 4, 5)]
    ev = ps.point_events(C, tr, sh, dt_e=0.01 * u)
    c0 = d4['cr'][:, 0]; ok = np.isfinite(c0[:, 1]); near = ok.copy(); near[ok] = np.abs(C['rbl'](c0[ok, 1]) - r_al) < 0.2
    lag = -np.median(c0[near, 0]) / u; ta = t_at_r(C, tr, r_al) / u
    Tr = ev['T'] / u - ta - lag + shift; o = np.argsort(Tr)
    sig_t = SIGMA / (float(C['rbl'](C['x_isco'])) * tr['Om'] * u)
    return dict(T=Tr[o], w=amp * (ev['w'] * ev['dt_e'])[o], a=ev['alpha'][o], b=ev['beta'][o], sig_t=sig_t,
                shadow=(d4['status'] == 1).reshape(NPIX, NPIX))


edges = np.linspace(-FOV / 2, FOV / 2, NPIX + 1); px = FOV / NPIX


def frame(e, t):
    st = e['sig_t']; i0, i1 = np.searchsorted(e['T'], [t - 4 * st, t + 4 * st])
    k = np.exp(-0.5 * ((e['T'][i0:i1] - t) / st)**2) / (np.sqrt(2 * np.pi) * st)
    H, _, _ = np.histogram2d(e['b'][i0:i1], e['a'][i0:i1], bins=[edges, edges], weights=e['w'][i0:i1] * k)
    return gaussian_filter(H[::-1] / px**2, 1.5)


Cs = pl.case('shell', CHI); r_al = 0.5 * (float(Cs['rbl'](Cs['x_isco'])) + float(Cs['rbl'](Cs['x_end'])))
a_tw, d_tw, s_tw, A_tw = TWIN
MODELS = [(rf'black shell $\chi={CHI:g}$', events('shell', CHI, 0.01, r_al)),
          (rf'Kerr twin $a_*={a_tw:g}$', events('kerr', a_tw, d_tw, r_al, shift=s_tw, amp=A_tw))]
IM = [[frame(e, t) for t in TIMES] for _, e in MODELS]
peak = max(im.max() for row in IM for im in row)

S.setup()
# colour scheme (--scheme): 'sim' black background, faint end a visible violet (not black) so that images 1e-4..1e-6 of the
# peak (the twin's leftover direct and n = 1 images) show; 'viridis' and 'magma' (reversed) on a white background;
# 'viridis_dark' black background with viridis from 20% (its darkest purples would vanish on black)
SCHEME = sys.argv[sys.argv.index('--scheme') + 1] if '--scheme' in sys.argv else 'sim'
SCH = {'sim': (LinearSegmentedColormap.from_list('spot', ['#6a3fb8', '#9b3fa8', '#d9488a', '#fb8761', '#fcfdbf']), 'k', '#2a2a34', '0.4'),
       'viridis': (mpl.colormaps['viridis'], 'w', '#d9d9de', '0.6'),
       'viridis_dark': (LinearSegmentedColormap.from_list('vd', mpl.colormaps['viridis'](np.linspace(0.2, 1.0, 256))), 'k', '#2a2a34', '0.4'),
       'magma': (LinearSegmentedColormap.from_list('m', mpl.colormaps['magma_r'](np.linspace(0.12, 1.0, 256))), 'w', '#d9d9de', '0.6')}
cmap, BGC, DISC, EDGE = SCH[SCHEME]
# panel (b) of the combined figure* fig:plunge: printed beside the light curve (plunge.pdf, one column wide, 2.75 in tall)
fig = plt.figure(figsize=(S.WIDE - S.COL - 0.12, 2.75))
# explicit layout: square screens, the top row at the top and the bottom row at the bottom of panel (a)'s plotting area
# (S.PLUNGE_TOP, S.PLUNGE_BOT), so both panels have the same height; T labels under the bottom row, colour-bar label under the bar
FW, FH = fig.get_size_inches()
L0, R0, GW, GH = 0.07, 0.875, 0.010, 0.012                       # image block left/right, gaps (fractions of width/height)
sw = (R0 - L0 - 2 * GW) / 3; sh = sw * FW / FH                     # square side in width / height fractions
AX = [[None] * 3 for _ in range(2)]
ext = [-FOV / 2, FOV / 2, -FOV / 2, FOV / 2]
for i, (name, e) in enumerate(MODELS):
    for j, t in enumerate(TIMES):
        y0 = S.PLUNGE_TOP - sh if i == 0 else S.PLUNGE_BOT             # rows at the top and bottom of (a)'s plotting area
        ax = AX[i][j] = fig.add_axes([L0 + j * (sw + GW), y0, sw, sh]); ax.set_facecolor(BGC)
        ax.imshow(np.where(e['shadow'], 1.0, np.nan), extent=ext, cmap=LinearSegmentedColormap.from_list('g', [DISC] * 2),
                  vmin=0, vmax=1)
        a = IM[i][j] / peak
        im = ax.imshow(np.where(a > 10**-DEC, np.log10(np.maximum(a, 1e-30)), np.nan), extent=ext, cmap=cmap, vmin=-DEC, vmax=0,
                       interpolation='bilinear')
        ax.set_xlim(-CROP, CROP); ax.set_ylim(-CROP, CROP); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color(EDGE); sp.set_linewidth(0.4)
        if i == 1: ax.set_xlabel(rf'$T={t:g}\,M$', labelpad=3, fontsize=7.5)
        if j == 0: ax.set_ylabel(name, fontsize=7)
ytop, ybot = S.PLUNGE_TOP, S.PLUNGE_BOT
cax = fig.add_axes([R0 + 0.014, ybot, 0.016, ytop - ybot]); cb = fig.colorbar(im, cax=cax)
cb.set_ticks([-6, -4, -2, 0]); cb.ax.tick_params(labelsize=6.5, length=2); cb.outline.set_linewidth(0.4)
cb.ax.set_xlabel(r'$\log_{10}I$', fontsize=7, labelpad=3)          # under the bar, as the T labels
fig.text(0.005, 0.985, '(b)', fontsize=8, va='top')
S.save(fig, 'plunge_images' + SUF + ('' if SCHEME == 'sim' else '_' + SCHEME))

# full data: flux by image order at the three moments
L = [l for l in open(os.path.join(pl.OUT, f'plunge_psfig_chi{CHI:.2f}.csv')) if not l.startswith('#')]
names = L[0].strip().split(','); d = np.array([[float(x) for x in l.split(',')] for l in L[1:]]); T = d[:, 0]
col = lambda n: d[:, names.index(n)]
rows = []
for t in TIMES:
    k = int(np.argmin(np.abs(T - t)))
    for who, tot in (('black shell', f'black shell chi={CHI:g}'), ('Kerr twin', f'Kerr twin a*={a_tw:g}')):
        pre = 'shell' if who == 'black shell' else 'Kerr'
        rows.append([t, who, col(tot)[k]] + [col(f'{pre} order {n}')[k] for n in range(6)])
hdr = ['T_M', 'model', 'total'] + [f'order_{n}' for n in range(6)]
with open(os.path.join(HERE, f'plunge_images{SUF}_data.csv'), 'w') as fh:
    fh.write(','.join(hdr) + '\n')
    for r in rows: fh.write(f'{r[0]:g},{r[1]},' + ','.join(f'{x:.4e}' for x in r[2:]) + '\n')
with open(os.path.join(HERE, f'plunge_images{SUF}_data.md'), 'w') as fh:
    fh.write("# Fig. plunge_images: flux by image order at the three moments shown\n\n"
             f"Hot spot plunging from the ISCO, i = {INC:g} deg; black shell chi = {CHI:g} and its Kerr twin a* = {a_tw:g}. Flux in units\n"
             f"of its mean on the ISCO orbit, from tidal_ads/results/plunge/plunge_psfig_chi{CHI:.2f}.csv (point-source lensing). Order n:\n"
             "n = 0 direct image, n >= 1 lensed images (n more equatorial crossings).\n\n| T (M) | model | total | "
             + ' | '.join(f'n={n}' for n in range(6)) + " |\n|---|---|---|" + "---|" * 6 + "\n")
    for r in rows: fh.write(f"| {r[0]:g} | {r[1]} | " + ' | '.join(f'{x:.2e}' for x in r[2:]) + " |\n")
print('table written')
