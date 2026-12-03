"""THERMAL BRANCH copy of docs/figures/shared/fig_vlbi.py (data tidal_ads/results/images/vlbi/vlbi_ring.pkl from
tidal_ads/raytracing/vlbi_thermal.py; grey label from the data; writes a CSV + Markdown table of the plotted values).
paper Fig. fig:vlbi: how closely a Kerr critical curve reproduces the projected diameter d(varphi) of the black shell's
critical curve, against spin, one line per inclination (darker = more inclined). (a) inclination known (spin, mass, position angle free); (b) nothing known (inclination free too).
Grey in (a): Kerr with the shell's own spin and inclination (mass free), at i = 80 deg. Data: raytracing/results/vlbi/vlbi_ring.pkl.

    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/fig_vlbi.py
"""
import os, sys, pickle, numpy as np
_F = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_F, '../../docs/figures/shared'))
import plotstyle as S
S.HERE = os.path.join(_F, 'electromagnetic')                    # outputs -> tidal_ads/figures/electromagnetic/
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

S.setup()
rows = [r for r in pickle.load(open(os.path.join(S.REPO, 'tidal_ads/results/images/vlbi/vlbi_ring.pkl'), 'rb')) if 'note' not in r]
chis = sorted({r['chi'] for r in rows}); incs = sorted({r['inc'] for r in rows})
# x = spin, one line per inclination: the inclinations are spaced by up to a decade in the misfit, whereas the spins
# 0.75..0.95 lie on top of each other against inclination. One hue, darker with inclination (light 17 deg -> navy 80 deg).
# plasma, gold (17 deg) -> navy (80 deg), pale yellow end left out; wider steps at the dark end, where plasma changes slowly
PV = [0.88, 0.77, 0.66, 0.55, 0.43, 0.29, 0.0]
col = dict(zip(incs, [matplotlib.colormaps['plasma'](v) for v in PV] if len(incs) == len(PV) else S.blues(len(incs), 0.0, 0.85)[::-1]))


def series(i, key):
    rs = sorted([r for r in rows if r['inc'] == i], key=lambda r: r['chi'])
    return np.array([r['chi'] for r in rs]), np.array([key(r) for r in rs])


fig, axs = plt.subplots(2, 1, figsize=(S.COL, 3.55), sharex=True, gridspec_kw=dict(hspace=0.08))
for a, key, title in zip(axs, ('fit_ifixed', 'fit_all'), ('(a) inclination known; spin, mass free',
                                                          '(b) inclination, spin, mass free')):
    for i in incs:
        x, y = series(i, lambda r: r[key]['rms'])
        a.semilogy(x, y, '-', c=col[i], lw=0.9, label=rf'{i:g}$^\circ$', zorder=3)
    a.axhspan(4e-4, 1, color='#efefef', lw=0, zorder=0)              # shaded: misfit above the forecast precision, resolvable
    a.axhline(4e-4, c=S.INK, ls='--', lw=0.7, dashes=(4, 2), zorder=2)
    a.set_ylim(1e-7, 3e-2); a.set_yticks([1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
    if key == 'fit_ifixed': a.text(0.97, 0.05, title, transform=a.transAxes, ha='right', va='bottom')
    else: a.text(0.03, 0.95, title, transform=a.transAxes, ha='left', va='top')
    a.set_ylabel(r'rms $\Delta d/\langle d\rangle$')
# (a) grey: Kerr with the shell's own spin and inclination (mass free), at the highest inclination
x, y = series(incs[-1], lambda r: r['fit_Monly']['rms'])
axs[0].semilogy(x, y, '-', c=S.MUTED, lw=1.0, zorder=2)
axs[0].text(0.95, 5e-3, rf'Kerr with the true $a, i$ (${incs[-1]:g}^\circ$)', fontsize=6.5, color=S.INK2, ha='right', va='bottom')
axs[1].text(0.455, 1.6e-3, 'forecast space-VLBI precision (M87$^*$)', fontsize=6.5, color=S.INK, ha='left', va='bottom')
x = np.array(sorted({r['chi'] for r in rows})); y = np.array([max(r['floor']['rms'] for r in rows if r['chi'] == c) for c in x])
axs[1].semilogy(x, y, ':', c=S.INK2, lw=1.0)
axs[1].text(0.95, 4.5e-7, 'method floor', fontsize=6.5, color=S.INK2, ha='right', va='top')
axs[1].set_xlabel(r'black-shell spin $\chi$'); axs[1].set_xlim(0.44, 0.96)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=7, bbox_to_anchor=(0.56, 1.0), handlelength=1.4, columnspacing=0.8,
           handletextpad=0.3, fontsize=6.5, title=r'inclination $i$', title_fontsize=7)
fig.subplots_adjust(left=0.165, right=0.975, bottom=0.095, top=0.885)
S.save(fig, 'vlbi')

# full data
hdr = ['chi', 'inc_deg', 'rms_i_known', 'a_i_known', 'M_i_known', 'rms_free', 'a_free', 'i_free_deg', 'M_free', 'rms_true_a_i',
       'rms_same_MJ', 'mean_d_same', 'floor_rms']
R = [[r['chi'], r['inc'], r['fit_ifixed']['rms'], r['fit_ifixed']['a'], r['fit_ifixed']['M'], r['fit_all']['rms'], r['fit_all']['a'],
      r['fit_all']['i'], r['fit_all']['M'], r['fit_Monly']['rms'], r['same']['rms'], r['same']['mean'], r['floor']['rms']]
     for r in sorted(rows, key=lambda r: (r['chi'], r['inc']))]
with open(os.path.join(S.HERE, 'vlbi_data.csv'), 'w') as fh:
    fh.write(','.join(hdr) + '\n')
    for r in R: fh.write(f'{r[0]:g},{r[1]:g},' + ','.join(f'{x:.4e}' for x in r[2:]) + '\n')
with open(os.path.join(S.HERE, 'vlbi_data.md'), 'w') as fh:
    fh.write('# Fig. vlbi (thermal branch): Kerr fits to the projected diameter d(varphi) of the critical curve\n\n'
             'rms of (d_shell - d_Kerr)/<d> over baseline angle. i known: spin, mass, position angle free. free: inclination free too\n'
             '(bounded 0.5-89.5 deg). true a, i: Kerr with the shell\'s spin and inclination, mass free. same M, J: Kerr with the\n'
             'shell\'s M, chi, i (mean_d_same = <d_shell>/<d_Kerr> - 1). floor: the free fit applied to an exact Kerr curve.\n'
             'Data: tidal_ads/results/images/vlbi/vlbi_ring.pkl.\n\n| ' + ' | '.join(hdr) + ' |\n|' + '---|' * len(hdr) + '\n')
    for r in R: fh.write(f'| {r[0]:g} | {r[1]:g} | ' + ' | '.join(f'{x:.3e}' for x in r[2:]) + ' |\n')
print('table written')
