"""The gas, its pressures and the null energy conditions as functions of spin.
For each stored solution: in the gas rest frame (Landau frame, where it exists) at the equator and the pole, eps, p_y, p_phi
and the combinations eps + p_phi, eps + p_y (for matter in equilibrium T s = eps + p: the entropy-carrying combination);
and, frame-independently, the null energy condition min_k S_kk over unit null k = e_t + n (e_t the shell's co-rotating
frame) for the gas, the brane correction and the total (finite part, S_out), at the equator and minimised over the shell;
and the dominant energy condition of the gas, margin eps - max(|p_y|, |p_phi|) in the rest frame (type-I points), minimised
over the shell, with the latitude band where it is negative (traceless gas: the margin equals p_phi wherever p_y >= 0).
Rows: family_56_32 (chi <= 0.9), high/onset/branch/feed_56_32 (0.81-0.938, the same family on the same grid),
limit_88_44 (beyond, to show the violation past 0.938).
    python3 gas_vs_spin.py      -> results/gas_vs_spin.{txt,pkl,png}
"""
import os, sys, pickle, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from shell_stress import ShellStress
RES = os.path.join(HERE, 'results'); NP = os.path.join(HERE, '..', 'nonperturbative', 'results')
# family_56_32 has chi = 0.75, 0.80, 0.85, 0.90 only; the other 56x32 runs of the same family (onset, branch, feed, high:
# same grid, same solutions, N_eq agrees to 1e-14 where they overlap) fill 0.8-0.94 so that the curves are smooth there
src = [('family', 56, 32, lambda c: True), ('high', 56, 32, lambda c: c > 0.845),
       ('onset', 56, 32, lambda c: True), ('branch', 56, 32, lambda c: True), ('feed', 56, 32, lambda c: True),
       ('limit', 88, 44, lambda c: 0.95 < c < 0.985)]
al = np.linspace(0, 2 * np.pi, 721)


def nec(st, S):
    out = []
    for j in range(len(st.y)):
        h = st.h_out[j]; T = h @ S[j]
        et = np.array([1.0, 0, -st.Om]); et /= np.sqrt(-(et @ h @ et))
        ey = np.array([0, 1.0, 0]) / np.sqrt(h[1, 1]); ep = np.array([0, 0, 1.0]) / np.sqrt(h[2, 2])
        k = et[None] + np.cos(al)[:, None] * ey[None] + np.sin(al)[:, None] * ep[None]
        out.append(np.min(np.einsum('ka,ab,kb->k', k, T, k)))
    return np.array(out) * st.M


R = []
for kind, Ns, Ny, sel in src:
    seen = {round(r['chi'], 4) for r in R}
    for row in pickle.load(open(os.path.join(NP, f'{kind}_{Ns}_{Ny}.pkl'), 'rb')):
        c = round(row['chi'], 4)
        if not sel(c) or c in seen: continue
        st = ShellStress(row, Ns, Ny); L = st.landau(); y = np.asarray(st.y); M = st.M
        je, jp = int(np.argmin(np.abs(y))), int(np.argmax(np.abs(y)))
        d = dict(chi=st.chi)
        for tag, j in (('eq', je), ('pole', jp)):
            ok = bool(L['typeI'][j]); e = L['eps'][j] if ok else np.nan
            d[tag] = dict(typeI=ok, eps=e * M, p_y=L['p_y'][j] * M if ok else np.nan, p_phi=L['p_phi'][j] * M if ok else np.nan)
        for name, S in (('gas', st.S_gas), ('ref', st.S_ref), ('total', st.S_gas + st.S_ref)):
            n = nec(st, S); d['nec_' + name] = dict(eq=n[je], min=n.min(), y_min=y[np.argmin(n)])
        d['typeI_all'] = bool(np.all(L['typeI']))
        ok = np.asarray(L['typeI']); dec = np.asarray(L['eps']) - np.maximum(np.abs(L['p_y']), np.abs(L['p_phi']))
        bad = y[ok & (dec < 0)]  # y = cos(colatitude)
        d['dec_gas'] = dict(min=np.min(dec[ok]) * M if ok.any() else np.nan, y_min=y[ok][np.argmin(dec[ok])] if ok.any() else np.nan,
                            lat_band=float(np.degrees(np.arcsin(np.abs(bad).max()))) if bad.size else 0.0)
        R.append(d); print(f"chi={d['chi']:.4f} eq: eps={d['eq']['eps']:.5f} p_y={d['eq']['p_y']:.5f} p_phi={d['eq']['p_phi']:+.5f} | "
                           f"NEC min gas {d['nec_gas']['min']:+.5f} total {d['nec_total']['min']:+.5f} ref {d['nec_ref']['min']:+.5f} | "
                           f"DEC gas min {d['dec_gas']['min']:+.5f} band +-{d['dec_gas']['lat_band']:.0f} deg", flush=True)
R.sort(key=lambda d: d['chi'])
pickle.dump(R, open(os.path.join(RES, 'gas_vs_spin.pkl'), 'wb'))
with open(os.path.join(RES, 'gas_vs_spin.txt'), 'w') as fh:
    fh.write("units of 1/M; Landau (rest-frame) quantities at the equator; NEC = min over null directions of S_kk;\n"
             "DEC gas = min over type-I points of eps - max(|p_y|,|p_phi|) (rest frame), band = latitudes where it is < 0\n")
    fh.write(" chi     eps     p_y     p_phi   eps+p_phi | NEC gas: eq  min | NEC total: eq  min | NEC brane corr.: min | DEC gas: min  band(deg)\n")
    for d in R:
        e = d['eq']
        fh.write(f"{d['chi']:.4f} {e['eps']:.5f} {e['p_y']:.5f} {e['p_phi']:+.5f} {e['eps'] + e['p_phi']:+.5f} | "
                 f"{d['nec_gas']['eq']:+.5f} {d['nec_gas']['min']:+.5f} | {d['nec_total']['eq']:+.5f} {d['nec_total']['min']:+.5f} | "
                 f"{d['nec_ref']['min']:+.5f} | {d['dec_gas']['min']:+.5f} {d['dec_gas']['lat_band']:5.1f}\n")

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
c = np.array([d['chi'] for d in R]); g = lambda tag, q: np.array([d[tag][q] for d in R])
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for tag, ls in (('eq', '-'), ('pole', ':')):
    lab = 'equator' if tag == 'eq' else 'pole'
    ax[0].plot(c, g(tag, 'eps'), 'k' + ls, lw=1.8, label=fr'$\varepsilon$ ({lab})')
    ax[0].plot(c, g(tag, 'p_y'), 'C0' + ls, lw=1.8, label=fr'$p_y$ ({lab})')
    ax[0].plot(c, g(tag, 'p_phi'), 'C3' + ls, lw=1.8, label=fr'$p_\phi$ ({lab})')
ax[0].axhline(0, c='0.5', lw=0.8); ax[0].set_title('gas in its rest frame (Landau)', fontsize=10)
ax[0].set_ylabel(r'$M\times$ (energy density, pressure)')
e = g('eq', 'eps')
ax[1].plot(c, (e + g('eq', 'p_phi')) / e, 'C3-', lw=2, label=r'$(\varepsilon+p_\phi)/\varepsilon$, equator')
ax[1].plot(c, (e + g('eq', 'p_y')) / e, 'C0-', lw=2, label=r'$(\varepsilon+p_y)/\varepsilon$, equator')
ax[1].plot(c, g('eq', 'p_phi') / e, 'C3--', lw=1.2, label=r'$p_\phi/\varepsilon$, equator')
ax[1].axhline(0, c='0.5', lw=0.8); ax[1].set_title('rest-frame enthalpy per direction (equator)', fontsize=10)
for name, col, lab in (('gas', 'C2', 'gas'), ('total', 'k', 'total (finite part)'), ('ref', 'C1', 'brane correction')):
    n = np.array([d['nec_' + name]['min'] for d in R]); ne = np.array([d['nec_' + name]['eq'] for d in R])
    ax[2].plot(c, n, '-', c=col, lw=2, label=f'{lab}: min over shell'); ax[2].plot(c, ne, ':', c=col, lw=1.4, label=f'{lab}: equator')
ax[2].axhline(0, c='0.5', lw=0.8); ax[2].set_ylabel(r'$M\,\min_k S_{kk}$'); ax[2].set_title('null energy condition', fontsize=10)
for a in ax:
    for v, txt in ((0.6987, 'total NEC\n0.6987'), (0.938, 'max spin\n0.938')):
        a.axvline(v, c='0.6', ls='--', lw=0.8)
    a.set_xlabel(r'$\chi$'); a.grid(alpha=0.3); a.legend(fontsize=7.5)
    a.set_xlim(0, max(c) + 0.005)
yl = ax[2].get_ylim()
for v, txt in ((0.6987, 'total NEC\n0.6987'), (0.938, 'max spin\n0.938')):
    ax[2].text(v - 0.004, yl[0] + 0.05 * (yl[1] - yl[0]), txt, fontsize=7, ha='right', color='0.35')
fig.tight_layout(); fig.savefig(os.path.join(RES, 'gas_vs_spin.png'), dpi=140); print('wrote results/gas_vs_spin.png')
