"""EHT-like image and brightness cuts from an eht_trace.py screen (optically thin equatorial emission).

    python3 eht_image.py <tag> [--compare <tag2> [--mcmp 1]] [--ref <tag>] [--sharp 2] [--beams 20:EHT,15:ngEHT,6:BHEX] [--theta 3.8] [--gamma -1.5] [--sigma 0.5] [--fudge 1.5]

Intensity per ray (Gralla, Lupsasca & Marrone 2020; Johnson et al. 2020, "equatorial emission model"):
    I = sum over crossings n of  f_n g_n^3 J(r_n),   f_0 = 1, f_n = --fudge for n >= 1 (stands in for the longer path of
    later, more oblique crossings through a thick flow)
    J(r) = exp(-(gamma + asinh((r - mu)/sigma))^2 / 2) / sqrt((r - mu)^2 + sigma^2),   mu = inner boundary r (horizon or
    shell surface), gamma = --gamma, sigma = --sigma M  (GLM's M87*-like choice: gamma = -3/2, sigma = M/2)
g^3: invariance of I_nu / nu^3 for a flat source spectrum. Rays absorbed by the horizon / surface keep the light of the
crossings before absorption; the surface itself does not emit (perfectly absorbing).
Angular scale: --theta micro-arcsec per M (M87*: GM/(c^2 D) = 3.8 uas). Blurs: circular Gaussian beams, FWHM in uas, from
--beams (default EHT 20, ngEHT 15 at 345 GHz, BHEX 6: the space-VLBI mission concept, Johnson et al. 2024, arXiv:2406.12917).
A Gaussian beam stands in for an array's resolution; real arrays measure visibilities (sparse baselines), not blurred images.
Figure: (a) model image at --sharp uas resolution (default 2, a space-VLBI-like beam: peak heights then converge with the
pixel size; 0 = raw pixels), (b) the image blurred with each beam of --beams (stacked, each on its own peak scale), cuts drawn on both (horizontal blue, vertical red; open
circles = critical curve on the cut); (c, d) the cuts at --sharp resolution split by subring (stacked fills: direct n = 0,
n = 1, n >= 2), the unblurred pixel cut (thin black; its spike heights depend on the pixel size; inset: +-3 uas around the brightest
critical-curve crossing at pixel resolution, split by subring, where the ~0.3 uas wide n >= 2 spike shows), the cut blurred with each beam, critical-curve crossings dotted; one intensity unit throughout (peak of the first
model in the first beam = 1). Printed and in the figure: the light per subring F_n summed over the field (independent of
resolution once resolved) and the ratios F1/F0, F2+/F1 (F2+/F1 ~ exp(-Lyapunov exponent of the photon orbits)).
--ref <tag>: intensity unit = that screen's peak in the first beam (one fixed unit across figures; default: the
first model's own peak). The model-image colour scale is set by its 99.7th percentile (not by the photon-ring spike).
With --compare both models use the same emission profile J (centred on the comparison model's inner boundary), so
the images differ only through the spacetime; --ownJ centres each on its own boundary (horizon / surface).
--align fits the comparison's size, position and flux to the first model's image at the first beam (eht_fit.py), as an
observer who knows neither mass, position nor flux scale would; --mcmp is then not needed.
--mcmp m scales the comparison screen's lengths by m (its mass in units of the first model's: a fitted Kerr twin).
--compare <tag2> adds a second screen (dashed outline / dashed lines) on the same normalisation, e.g. Kerr on the shell.
Output: results/eht/<tag>_eht.png
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import colors
D = os.path.join(HERE, 'results', 'eht')


def opt(name, default, typ=float):
    return typ(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def J(r, mu, gamma, sigma):
    return np.exp(-0.5 * (gamma + np.arcsinh((r - mu) / sigma))**2) / np.sqrt((r - mu)**2 + sigma**2)


def intensity(Z, pre, mu, gamma, sigma, fudge):
    """per ray and crossing: f_n g^3 J(r), shape (rays, crossings); zero where there is no crossing"""
    r, g = Z[pre + 'r'], Z[pre + 'g']
    ok = np.isfinite(r) & np.isfinite(g)
    f = np.ones(r.shape[1]); f[1:] = fudge
    return np.where(ok, f[None] * np.where(ok, g, 0)**3 * J(np.where(ok, r, mu + 1), mu, gamma, sigma), 0.0)


def image(tag, gamma=-1.5, sigma=0.5, fudge=1.5, mu=None):
    """images of the direct light (n = 0, first crossing), the first subring (n = 1, second crossing) and the rest
    (n >= 2); shape (3, N, N). For equatorial emission the k-th crossing of a ray is its n = k - 1 image
    (Gralla & Lupsasca 2020)."""
    Z = dict(np.load(os.path.join(D, tag + '.npz'))); N, ss = int(Z['N']), int(Z['ss'])
    if mu is None:
        mu = float(Z['r_surf'])                      # horizon (Kerr) or equatorial surface (shell), BL-like r
    split = lambda c: np.stack([c[:, 0], c[:, 1], c[:, 2:].sum(1)])
    I = split(intensity(Z, 'base_', mu, gamma, sigma, fudge)).reshape(3, N, N)
    if len(Z['sub_iy']):
        Is = split(intensity(Z, 'sub_', mu, gamma, sigma, fudge)).reshape(3, -1, ss * ss).mean(2)
        I[:, Z['sub_iy'], Z['sub_ix']] = Is
    return I, Z


def gblur(img, sig_px):
    """Gaussian blur via FFT with zero padding (no wrap-around)"""
    n = img.shape[0]; p = int(4 * sig_px) + 1
    P = np.pad(img, p); k = np.fft.fftfreq(P.shape[0])
    G = np.exp(-2 * (np.pi * sig_px)**2 * (k[:, None]**2 + k[None]**2))
    return np.real(np.fft.ifft2(np.fft.fft2(P) * G))[p:p + n, p:p + n]


def cut_crossings(cc, axis):
    """positions where the critical curve crosses the horizontal (axis=0: beta = 0) or vertical (alpha = 0) line"""
    if len(cc) == 0:
        return []
    u, v = (cc[:, 0], cc[:, 1]) if axis == 0 else (cc[:, 1], cc[:, 0])
    out = []
    for i in range(len(cc)):
        j = (i + 1) % len(cc)
        if (v[i] > 0) != (v[j] > 0):
            out.append(u[i] + (u[j] - u[i]) * (0 - v[i]) / (v[j] - v[i]))
    return out


if __name__ == '__main__':
    tag = sys.argv[1]; cmp_tag = opt('--compare', None, str); mcmp = opt('--mcmp', 1.0)
    th, sbeam = opt('--theta', 3.8), opt('--sharp', 2.0)
    beams = [(float(b.split(':')[0]), b.split(':')[1]) for b in opt('--beams', '20:EHT,15:ngEHT,6:BHEX', str).split(',')]
    BCOL = ['0.3', 'tab:olive', 'tab:purple', 'tab:brown']
    pars = (opt('--gamma', -1.5), opt('--sigma', 0.5), opt('--fudge', 1.5))
    models = [(tag, '-')] + ([(cmp_tag, '--')] if cmp_tag else [])
    data = []
    # same emission profile for both models (default with --compare): the first model's J is centred on the comparison
    # model's inner boundary, so the two images differ only through the spacetime (--ownJ: each on its own boundary)
    mu_cmp = None
    if cmp_tag and '--ownJ' not in sys.argv:
        mu_cmp = float(np.load(os.path.join(D, cmp_tag + '.npz'))['r_surf'])
    align_txt = ''
    for t, ls in models:
        In, Z = image(t, *pars, mu=mu_cmp if ls == '-' else None)
        mk = (mcmp if ls == '--' else 1.0) if '--align' not in sys.argv else 1.0   # comparison's mass (fitted twin); --align fits it
        N, fov = int(Z['N']), float(Z['fov']); px = fov / N * mk
        if ls == '--' and '--align' in sys.argv:          # fit the comparison's size, position, flux to the first (EHT beam)
            import eht_fit
            A0 = data[0]['Inraw'].sum(0); p0 = data[0]['px']
            c, (am, adx, ady), _ = eht_fit.fit(A0, In.sum(0), beams[0][0], p0)
            Bb = gblur(eht_fit.transform(In.sum(0), am, adx, ady, p0), beams[0][0] / 2.3548 / (p0 * th))
            Ab = gblur(A0, beams[0][0] / 2.3548 / (p0 * th)); af = (Ab * Bb).sum() / (Bb * Bb).sum()
            In = np.stack([af * eht_fit.transform(x, am, adx, ady, p0) for x in In]); px = p0
            Z = dict(Z); Z['crit'] = Z['crit'] * am + np.array([adx, ady])
            print(f"aligned: size x{am:.4f}, shift ({adx:+.4f}, {ady:+.4f}) M, flux x{af:.4f}; EHT-beam rms {100 * c:.3f}%")
            align_txt = " (aligned)"
        Is = np.stack([gblur(x, sbeam / 2.3548 / (px * th)) for x in In]) if sbeam > 0 else In
        Ibs = [gblur(In.sum(0), b / 2.3548 / (px * th)) for b, _ in beams]
        F = In.sum((1, 2)) * px**2                                   # light per subring within the field (M^2 units)
        name = (f"Kerr $a$ = {float(Z['spin']):g}" if str(Z['model']) == 'kerr' else f"black shell $\\chi$ = {float(Z['spin']):g}")
        if data and float(Z['inc']) != float(data[0]['Z']['inc']):    # comparison seen at another inclination
            name += f", $i$ = {float(Z['inc']):g}°"
        if mk != 1.0:
            name += f", $M$ = {mk:g}"
        if ls == '--' and '--align' in sys.argv:
            name += align_txt
        data.append(dict(In=Is, Inraw=In, I=Is.sum(0), Iraw=In.sum(0), Ib=Ibs[0], Ibs=Ibs, F=F, Z=Z, N=N, fov=fov, px=px, ls=ls, name=name, cc=Z['crit'] * th * mk))
        print(f"{name}: subring light F0, F1, F2+ = {F[0]:.4g}, {F[1]:.4g}, {F[2]:.4g}; F1/F0 = {F[1] / F[0]:.4f}, "
              f"F2+/F1 = {F[2] / F[1]:.4f}")
    nb = data[0]['Ib'].max()                     # common unit: the first model's peak in the first beam (beams conserve flux)
    ref = opt('--ref', None, str)                # or a fixed unit across figures: a reference screen's peak in the first beam
    if ref:
        Ir, Zr = image(ref, *pars); pr = float(Zr['fov']) / int(Zr['N'])
        nb = gblur(Ir.sum(0), beams[0][0] / 2.3548 / (pr * th)).max()
    d0 = data[0]; half = d0['fov'] / 2 * th; ext = [-half, half, -half, half]
    top = 1.06 * max(max(d['I'][d['N'] // 2].max(), d['I'][:, d['N'] // 2].max()) for d in data) / nb
    top_raw = 1.06 * max(max(d['Iraw'][d['N'] // 2].max(), d['Iraw'][:, d['N'] // 2].max()) for d in data) / nb
    fig = plt.figure(figsize=(16, 6.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 0.62, 1.35], wspace=0.22, hspace=0.1)
    a0 = fig.add_subplot(gs[:, 0])
    gm = gs[:, 1].subgridspec(len(beams), 1, hspace=0.28); am = [fig.add_subplot(gm[j]) for j in range(len(beams))]
    ch = fig.add_subplot(gs[0, 2]); cv = fig.add_subplot(gs[1, 2], sharex=ch)
    sname = f'{sbeam:g} $\\mu$as beam' if sbeam > 0 else 'pixel resolution'
    vimg = np.percentile(d0['I'] / nb, 99.7)          # colour scale from a high percentile, not the photon-ring spike
    a0.imshow(d0['I'] / nb, extent=ext, cmap='afmhot', norm=colors.PowerNorm(0.4, vmin=0, vmax=vimg))
    a0.set_title(f'model image, {sname}', fontsize=10)
    for j, ((b, bn), a) in enumerate(zip(beams, am)):              # each beam's image on its own peak scale
        a.imshow(d0['Ibs'][j], extent=ext, cmap='afmhot', vmin=0, vmax=d0['Ibs'][j].max())
        a.add_patch(plt.Circle((0.72 * half, -0.72 * half), b / 2, fc='none', ec='w', lw=0.8))
        a.set_title(f'{bn}: {b:g} $\\mu$as beam', fontsize=8.5, color=BCOL[j] if j else 'k', pad=2)
    for a in [a0] + am:
        a.axhline(0, color='C0', lw=1.1); a.axvline(0, color='C3', lw=1.1)
        for d in data:
            if len(d['cc']):
                a.plot(np.r_[d['cc'][:, 0], d['cc'][:1, 0]], np.r_[d['cc'][:, 1], d['cc'][:1, 1]], d['ls'], color='cyan', lw=0.7)
            for k, col in ((0, 'C0'), (1, 'C3')):
                for p in cut_crossings(d['cc'], k):
                    a.plot(*((p, 0) if k == 0 else (0, p)), 'o', ms=5, mfc='none', mec=col, mew=1.3)
        a.set_xlim(-half, half); a.set_ylim(-half, half)
        if a is a0:
            a.set_xlabel(r'$\alpha$ ($\mu$as)'); a.set_ylabel(r'$\beta$ ($\mu$as)')
        else:
            a.tick_params(labelsize=6.5)
    a0.plot([], [], '-', color='cyan', lw=0.7, label='critical curve')
    a0.plot([], [], 'o', ms=5, mfc='none', mec='w', label='its crossing of a cut'); a0.legend(loc='upper right', fontsize=7.5, framealpha=0.35)
    shades = {'C0': ['#c6dbef', '#6baed6', '#08519c'], 'C3': ['#fcbba1', '#fb6a4a', '#a50f15']}
    for k, (ax, col, lab) in enumerate(((ch, 'C0', 'horizontal cut'), (cv, 'C3', 'vertical cut'))):
        for di, d in enumerate(data):
            x = (np.arange(d['N']) + 0.5 - d['N'] / 2) * d['px'] * th; c = d['N'] // 2
            prof = [(q[c] if k == 0 else q[::-1, c]) / nb for q in d['In']]
            blur = (d['Ib'][c] if k == 0 else d['Ib'][::-1, c]) / nb
            if di == 0:                                              # first model: subrings as stacked fills
                base = np.zeros_like(x)
                for n, (pn, sh) in enumerate(zip(prof, shades[col])):
                    ax.fill_between(x, base, base + pn, color=sh, lw=0, label=['direct (n = 0)', 'n = 1', 'n ≥ 2'][n])
                    base = base + pn
                ax.plot(x, base, '-', color=col, lw=0.8)
            else:                                                    # comparison model: total as a dashed outline
                ax.plot(x, sum(prof), '--', color='k', lw=1.2, label='2 $\\mu$as total' if len(data) == 1 else None)
            raw = (d['Iraw'][c] if k == 0 else d['Iraw'][::-1, c]) / nb
            ax.plot(x, raw, d['ls'], color='k', lw=0.6, alpha=0.8, label='unblurred (pixels)' if di == 0 else None)
            for j, (b, bn) in enumerate(beams):
                bl = (d['Ibs'][j][c] if k == 0 else d['Ibs'][j][::-1, c]) / nb
                ax.plot(x, bl, d['ls'], color=BCOL[j], lw=1.1, label=f"{bn} ({b:g} $\\mu$as)" if di == 0 else None)
            for p in cut_crossings(d['cc'], k):
                ax.axvline(p, color=col, ls=':', lw=0.9)
        # inset: +-3 uas around the brightest critical-curve crossing, unblurred pixels, split by subring (n >= 2 is
        # only ~0.3 uas wide: invisible at full scale)
        d = data[0]; x = (np.arange(d['N']) + 0.5 - d['N'] / 2) * d['px'] * th; c = d['N'] // 2
        praw = [(q[c] if k == 0 else q[::-1, c]) / nb for q in d['Inraw']]
        cr = cut_crossings(d['cc'], k)
        if cr:
            p0 = max(cr, key=lambda p: np.interp(p, x, sum(praw)))
            ins = ax.inset_axes([0.36, 0.42, 0.28, 0.54]); base = np.zeros_like(x)
            for pn, sh in zip(praw, shades[col]):
                ins.fill_between(x, base, base + pn, step='mid', color=sh, lw=0); base = base + pn
            ins.step(x, base, where='mid', color=col, lw=0.6)
            for dd in data[1:]:
                xx = (np.arange(dd['N']) + 0.5 - dd['N'] / 2) * dd['px'] * th; cc_ = dd['N'] // 2
                ins.step(xx, (dd['Iraw'][cc_] if k == 0 else dd['Iraw'][::-1, cc_]) / nb, '--', where='mid', color='k', lw=0.8)
            ins.axvline(p0, color=col, ls=':', lw=0.9)
            m = (x > p0 - 3) & (x < p0 + 3)
            ins.set_xlim(p0 - 3, p0 + 3); ins.set_ylim(0, 1.1 * max(base[m].max(), 1e-9))
            ins.tick_params(labelsize=6.5); ins.set_title('pixels, $\\pm 3\\,\\mu$as', fontsize=7, pad=2)
        kt = 1.06 * max((dd['Iraw'][dd['N'] // 2] if k == 0 else dd['Iraw'][:, dd['N'] // 2]).max() for dd in data) / nb
        ax.set_ylim(0, max(kt, 1e-9)); ax.set_xlim(-half, half); ax.set_ylabel(f'{lab}\nintensity (' + (f'{beams[0][1]} peak of ref. = 1' if ref else f'{beams[0][1]} peak = 1') + ')', fontsize=9)

    plt.setp(ch.get_xticklabels(), visible=False)
    hh, ll = cv.get_legend_handles_labels()            # one shared legend below the cut panels (fills shown in grey)
    if len(data) > 1:                                  # line style = model
        hh = hh + [plt.Line2D([], [], color='k', ls=d['ls'], lw=1.2) for d in data]; ll = ll + [d['name'] for d in data]
    hh = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in ('0.85', '0.6', '0.3')] + hh[3:]
    cv.legend(hh, ll, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=4, frameon=False)
    cv.set_xlabel(r'position along the cut ($\mu$as; up / right positive)')
    ch.set_title(f"{d0['name']} ({sname}), split by subring; dotted: critical curve", fontsize=10)
    txt = '\n'.join(f"{d['name']}:  $F_1/F_0$ = {d['F'][1] / d['F'][0]:.3f},  $F_{{\\geq 2}}/F_1$ = {d['F'][2] / d['F'][1]:.3f}" for d in data)
    a0.text(0.0, -0.13, 'light per subring (whole field, resolution independent)\n' + txt, transform=a0.transAxes, fontsize=8.5, va='top')
    jtxt = (', same emission profile' if (cmp_tag and '--ownJ' not in sys.argv) else (', own emission profiles' if cmp_tag else ''))
    title = ' vs '.join(f"{d['name']} ({'solid' if d['ls'] == '-' else 'dashed'})" for d in data) if len(data) > 1 else d0['name']
    fig.suptitle(f"{title}, i = {float(d0['Z']['inc']):g}°, equatorial emission{jtxt} ($M$ = {th:g} $\\mu$as, {opt('--source', 'M87*' if th == 3.8 else ('Sgr A*' if th == 4.8 else ''), str)})", fontsize=11)
    out = os.path.join(D, tag + ('_vs_' + cmp_tag.split('_512')[0].split('_fov')[0] if cmp_tag else '') + ('_ownJ' if '--ownJ' in sys.argv else '') + ('_aligned' if '--align' in sys.argv else '') + '_eht.png')
    fig.savefig(out, dpi=150, bbox_inches='tight'); print('wrote', out)
