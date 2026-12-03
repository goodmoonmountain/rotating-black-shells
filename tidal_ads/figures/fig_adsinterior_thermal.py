"""Electromagnetic paper, Fig. fig:adsinterior: meridional slices of the AdS interior at chi = 0.3, 0.9, 0.999, from the two-tide
solutions bubble/results/bubble_chi*_rot*.pkl (lambda = 1; chi = 0.999: 56x40 (48x32 agrees), --best boundary data, 28 Nov), evaluated on a fine grid by adsinterior_fields.py.
Writes electromagnetic/adsinterior.{pdf,png} and adsinterior_data.{csv,md} (CSV: every plotted grid value; MD: per-spin summary).
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/fig_adsinterior_thermal.py
Colour: C_abcd C^abcd / 24 (Weyl^2 over the Riemann^2 of pure AdS), shared log scale.
Left halves: lapse N_hat of the rescaled metric cos^2(rho) g (1 in pure AdS, e^T on the boundary), fixed labelled levels.
Right halves: frame dragging omega = -g_tphi/g_phiphi, divided by its boundary value at the pole, levels 0.1..0.9."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adsinterior_fields import load, evaluate
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9})
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, '../../bubble/results') + '/'
OUT = os.path.join(HERE, 'electromagnetic') + '/'
runs = [(0.3, 'bubble_chi0.3000_24_20_rot.pkl'), (0.9, 'bubble_chi0.9000_24_20_rot.pkl'), (0.999, 'bubble_chi0.9990_56_40_rot_best.pkl')]
rho = np.concatenate([np.linspace(0.06, 1.4, 120), np.linspace(1.4, np.pi / 2, 60)[1:]])   # finer near the boundary
thh = np.linspace(0.002, np.pi / 2, 100)
th = np.concatenate([thh, np.pi - thh[::-1][1:]])

def field(f):
    b, U, d = load(R + f); E = evaluate(b, U, rho, thh)
    return {k: np.concatenate([v, v[:, ::-1][:, 1:]], axis=1) for k, v in E.items()}

data = {chi: field(f) for chi, f in runs}
Cn = colors.LogNorm(1e-5, 1.0); cmap = plt.get_cmap('magma_r')
NLEV = [1.02, 1.05, 1.1, 1.25, 1.5, 2, 3, 4, 5]
WLEV = [0.1, 0.3, 0.5, 0.7, 0.9]
u = 2 * rho / np.pi; UU, TT = np.meshgrid(u, th, indexing='ij')
XR, Z = UU * np.sin(TT), UU * np.cos(TT)

def dark(xy, C):
    r = np.hypot(*xy); t = np.arctan2(abs(xy[0]), xy[1])
    rgb = np.array(cmap(Cn(C[np.abs(u - r).argmin(), np.abs(th - t).argmin()]))[:3])
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.6

def adapt(txt, C):
    """white label text where the background colour under it is dark"""
    x, y = txt.get_position(); r = np.hypot(x, y); t = np.arctan2(abs(x), y)
    i = np.abs(u - r).argmin(); j = np.abs(th - t).argmin()
    rgb = np.array(cmap(Cn(C[i, j]))[:3]); lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    if lum < 0.4: txt.set_color('white')

fig, axs = plt.subplots(1, 3, figsize=(7.06, 2.55), constrained_layout=True)
for ax, (chi, _) in zip(axs, runs):
    E = data[chi]; C = np.clip(E['C2'] / 24, 1e-5, None)
    for sgn in (+1, -1):
        pc = ax.pcolormesh(sgn * XR, Z, C, norm=Cn, cmap=cmap, shading='gouraud', rasterized=True)
    lev = [l for l in NLEV if l < E['N'].max()]
    cs = ax.contour(-XR, Z, E['N'], levels=lev, colors='k', linewidths=0.7)
    w = E['om'] / E['om'][-1, 0]                                   # omega / W(pole) on the boundary
    cw = ax.contour(XR, Z, w, levels=WLEV, colors='#1565C0', linewidths=0.7, linestyles='solid')
    if True:
        # labels moved inward onto the dark core (white); a contour that does not reach the column is labelled at its
        # end nearest the equator, coloured by its background
        for cset, xc in (((cs, -0.22), (cw, 0.22)) if chi >= 0.9 else ((cs, -0.22),)):
            col, tip = [], []
            for segs in cset.allsegs:
                for sg in segs:
                    k = np.abs(sg[:, 0] - xc).argmin()
                    if abs(sg[k, 0] - xc) < 0.03:
                        col.append(tuple(sg[k]))
                        k2 = np.abs(sg[:, 0] - xc)                  # a second crossing (other hemisphere) on the same segment
                        far = np.abs(sg[:, 1] - sg[k, 1]) > 0.3
                        if np.any(far & (k2 < 0.03)): col.append(tuple(sg[np.where(far, k2, np.inf).argmin()]))
                    else:
                        tp = tuple(sg[np.abs(sg[:, 1]).argmin()])
                        if abs(tp[0]) < 0.8 and all(abs(tp[0] - q[0]) > 0.16 for q in tip): tip.append(tp)   # skip tips too close to label
            for t_ in ax.clabel(cset, fmt=lambda v: f'{v:g}', fontsize=6, inline_spacing=1, manual=col + tip):
                x, y = t_.get_position()
                if any(np.hypot(x - p[0], y - p[1]) < 0.05 for p in col):
                    if chi >= 0.9 and dark((x, y), C): t_.set_color('white')   # chi = 0.3: black on the light core
                else:
                    t_.set_rotation(0); adapt(t_, C)
    if chi < 0.9:
        for t_ in ax.clabel(cw, fmt=lambda v: f'{v:g}', fontsize=6, inline_spacing=1): adapt(t_, C)
    t = np.linspace(0, 2 * np.pi, 400); ax.plot(np.cos(t), np.sin(t), color='0.45', lw=0.8)
    ax.plot([0, 0], [-1, 1], color='0.6', lw=0.4, ls=':')
    ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.18, 1.05)
    ax.set_title(rf'$\chi={chi:.3g}$')
    ax.text(-0.5, -1.15, r'lapse $\hat N$', ha='center', fontsize=7)
    ax.text(0.5, -1.15, r'$\omega/W_{\rm pole}$', ha='center', fontsize=7, color='#1565C0')
cb = fig.colorbar(pc, ax=axs, shrink=0.8, pad=0.01); cb.set_label(r'$C_{abcd}C^{abcd}/24$')
fig.savefig(OUT + 'adsinterior.png', dpi=220)
fig.savefig(OUT + 'adsinterior.pdf')
# ---------------- data tables
with open(OUT + 'adsinterior_data.csv', 'w') as f:
    f.write('chi,rho,theta,u=2rho/pi,C2_over_24,N_hat,omega,omega_over_W_pole\n')
    for chi in data:
        E = data[chi]; Wp = E['om'][-1, 0]
        for i in range(len(rho)):
            for j in range(len(thh)):                          # one hemisphere; the other is its mirror image
                f.write(f"{chi},{rho[i]:.6f},{thh[j]:.6f},{u[i]:.6f},{E['C2'][i, j] / 24:.6e},{E['N'][i, j]:.6f},"
                        f"{E['om'][i, j]:.6e},{E['om'][i, j] / Wp:.6f}\n")
def last_row(f):
    rows = [l.split() for l in open(R + f.replace('.pkl', '.txt')) if l.strip() and l.split()[0] == '1.0000']
    r = rows[-1]; return dict(xi2=float(r[3]), minN2=float(r[4]), C2max=float(r[6]), tail=float(r[8]))
with open(OUT + 'adsinterior_data.md', 'w') as f:
    f.write('# Fig. adsinterior: AdS interior at three spins\n\n'
            'Source: bubble/results/bubble_chi*_rot.pkl (both tides, lambda = 1); script tidal_ads/figures/fig_adsinterior_thermal.py.\n'
            'Every plotted value (C^2/24, N_hat, omega, omega/W_pole on the (rho, theta) grid, one hemisphere) is in adsinterior_data.csv.\n'
            'AdS units (L = 1); C^2 = C_abcd C^abcd, 24 = Riemann^2 of pure AdS; N_hat = lapse of cos^2(rho) g (= e^T on the boundary);\n'
            'omega = -g_tphi/g_phiphi in boundary time; region rho < 0.06 (u < 0.04) not evaluated (polar-coordinate singularity).\n\n'
            '| chi | run (Nr x Nt) | e^T pole | W_pole | C^2/24 core | C^2/24 max (grid) | max DeTurck xi^2 | min N^2 | spectral tail |\n'
            '|---|---|---|---|---|---|---|---|---|\n')
    for chi, fn in runs:
        E = data[chi]; d = last_row(fn); nr, nt = fn.split('_')[2:4]
        f.write(f"| {chi} | {fn} ({nr} x {nt}) | {E['N'][-1, 0]:.4f} | {E['om'][-1, 0]:.4e} | {E['C2'][0].mean() / 24:.4g} | "
                f"{E['C2'].max() / 24:.4g} | {d['xi2']:.1e} | {d['minN2']:.5f} | {d['tail']:.1e} |\n")
for chi in data:
    E = data[chi]; print(chi, 'N max %.3f  W_pole %.3g  C2/24 core %.3g' % (E['N'].max(), E['om'][-1, 0], E['C2'][0].mean() / 24))
