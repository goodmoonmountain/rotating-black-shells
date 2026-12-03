"""Common style for the figures of the electromagnetic paper.

Every paper figure is drawn at its printed size, so the font sizes below are the sizes on paper:
  single column  COL  = 246 pt = 3.40 in   (\\columnwidth of revtex4-2, two columns)
  double column  WIDE = 510 pt = 7.06 in   (\\textwidth)
Include with width=\\columnwidth (or \\textwidth) and nothing gets rescaled.

Fonts: Latin Modern Roman (= Computer Modern, the font of the revtex text) with Computer Modern math, labels 8 pt, ticks/legends 7 pt, never
below 6.5 pt. Palette (colour-blind safe, checked for deuteranopia/protanopia/tritanopia, min pair Delta E_OK 9.6): the blue of Fig. 19 plus
plasma samples. blue = ISCO branch / prograde / black shell, orange = surface branch, indigo (GREEN) and rose (PURPLE, RED) =
further series and limits, black = the shell surface, grey dashed = Kerr; families use the plasma ramp (blues()).

Usage, from a script in this folder:
    import plotstyle as S
    S.setup()
    fig, ax = plt.subplots(figsize=(S.COL, 2.3))
    ...
    S.save(fig, 'name')     # -> docs/figures/shared/name.pdf (+ .png preview)
"""
import os
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))

COL = 246 / 72.27          # in
WIDE = 510 / 72.27         # in
PLUNGE_TOP, PLUNGE_BOT = 0.905, 0.145   # fig:plunge: plotting areas of panels (a) and (b) share these (2.75 in tall)

# ink and neutrals (plot_edges.py)
INK, INK2, MUTED, GRID, BAND = '#0b0b0b', '#52514e', '#8a8984', '#e6e5e0', '#ecebe6'
# branches / main series
BLUE = '#1f77b4'           # ISCO branch, prograde, black shell
ORANGE = '#f2844b'         # surface branch, inner band, limb
RED = '#cc4778'            # retrograde, limits (chi_max)
GREEN = '#38049a'          # a third series when needed
PURPLE = '#cc4778'         # a fourth series when needed
LIGHTBLUE = '#a6cbe6'      # filled stable band
LIGHTORANGE = '#f9c6a8'    # filled unstable band
KERR = INK2                # Kerr reference: dashed in this colour
SHELLFILL = '#bcd6ea'      # the shell body in pictures
HORIZON = '#1a1a1a'        # Kerr horizon in pictures

# sequential blues for families (spin, resolution)
def blues(n, lo=0.0, hi=0.75):
    # families (spins, resolutions): the plasma ramp of Fig. 19 (veff), colour-blind safe, dark -> light
    cmap = mpl.colormaps['plasma']
    return [cmap(lo + (hi - lo) * k / max(1, n - 1)) for k in range(n)]

# special spins (quote these, from the paper)
CHI_ERGO = 0.606
CHI_CRIT = 0.6987
CHI_1 = 0.8233
CHI_F = 0.8658
CHI_2 = 0.8822
CHI_MAX = 0.938


def setup():
    mpl.rcParams.update({
        'font.family': 'serif', 'font.serif': ['LM Roman 8', 'LM Roman 10', 'CMU Serif'], 'mathtext.fontset': 'cm',
        'axes.formatter.use_mathtext': True,
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
        'axes.linewidth': 0.6, 'lines.linewidth': 1.1, 'lines.markersize': 3,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'xtick.major.size': 2.8, 'ytick.major.size': 2.8, 'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'axes.spines.top': True, 'axes.spines.right': True,
        'legend.frameon': False, 'legend.handlelength': 1.8, 'legend.borderaxespad': 0.3, 'legend.labelspacing': 0.3,
        'axes.titlepad': 3, 'axes.labelpad': 2,
        'savefig.dpi': 400, 'figure.dpi': 150, 'pdf.fonttype': 42,
        'axes.prop_cycle': mpl.cycler(color=[BLUE, ORANGE, GREEN, RED, INK]),
    })


def panel_label(ax, s, x=0.03, y=0.95, **kw):
    """(a), (b) ... inside the axes, top left."""
    kw.setdefault('fontsize', 8); kw.setdefault('ha', 'left')
    ax.text(x, y, s, transform=ax.transAxes, va='top', color=INK, **kw)


# PURE_ADS=1: the copy for App. G of the electromagnetic paper, where this object is called the pure-AdS shell;
# written to tidal_ads/figures/electromagnetic/pure_<name>, the originals here are untouched.
PURE = bool(os.environ.get('PURE_ADS'))
SHELL = 'pure-AdS shell' if PURE else 'black shell'


def save(fig, name, png=True):
    out = os.path.join(HERE, name)
    if PURE:
        out = os.path.join(HERE, '..', '..', '..', 'tidal_ads', 'figures', 'electromagnetic', 'pure_' + name)
    fig.savefig(out + '.pdf')
    if png:
        fig.savefig(out + '.png', dpi=200)
    print('wrote', out + '.pdf')
