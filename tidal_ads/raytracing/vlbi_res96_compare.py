"""Ring-resolution check of the VLBI residual (paper Sec. IX todo), step 2: compare the critical curves of the 96x72x57 rows
(vlbi_res96.py) with those of the 56x32 rows used for fig:vlbi, and redo the Kerr fits of raytracing/vlbi_ring.py on both.
    python3 tidal_ads/raytracing/vlbi_res96_compare.py prep     merge/copy the rings into vlbi_res96/rings96 and rings56
    python3 tidal_ads/raytracing/vlbi_res96_compare.py fit 96   Kerr fits on rings96 (VLBI_DIR=rings96; 3 workers)
    python3 tidal_ads/raytracing/vlbi_res96_compare.py fit 56   the same on rings56
    python3 tidal_ads/raytracing/vlbi_res96_compare.py report   tidal_ads/results/images/vlbi_res96/compare.{txt,md}
chi^2 does not enter here; residuals are of the projected diameter d(phi), relative to its mean (forecast precision 4e-4)."""
import os, sys, glob, pickle, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
IMG = os.path.join(REPO, 'tidal_ads', 'results', 'images'); R96 = os.path.join(IMG, 'vlbi_res96')
CHIS, INCS = [0.85, 0.9, 0.95], [60.0, 70.0, 80.0]
step = sys.argv[1] if len(sys.argv) > 1 else 'report'

if step == 'prep':
    for d in ('rings96', 'rings56'):
        os.makedirs(os.path.join(R96, d), exist_ok=True)
    for c in CHIS:
        merged = None
        for i in INCS:
            fs = glob.glob(os.path.join(R96, f'c{c:g}_i{i:g}', 'ring_thermal_96x72_chi*.pkl'))
            assert len(fs) == 1, (c, i, fs)
            r = pickle.load(open(fs[0], 'rb'))
            if merged is None: merged = r; fn = os.path.basename(fs[0])
            else: merged['inc'].update(r['inc'])
        pickle.dump(merged, open(os.path.join(R96, 'rings96', fn), 'wb'))
        old = pickle.load(open(os.path.join(IMG, 'vlbi', f'ring_thermal_56x32_chi{c:.6f}.pkl'), 'rb'))
        old['inc'] = {i: v for i, v in old['inc'].items() if i in INCS}
        pickle.dump(old, open(os.path.join(R96, 'rings56', f'ring_thermal_56x32_chi{c:.6f}.pkl'), 'wb'))
        print(f'chi {c}: 96x72 row chi = {merged["chi"]:.6f}, incs {sorted(merged["inc"])}; 56x32 row chi = {old["chi"]:.6f}')

elif step == 'fit':
    res = sys.argv[2]
    os.environ['VLBI_DIR'] = os.path.join(R96, f'rings{res}')
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, 'raytracing'))
    import vlbi_ring as v                                   # reads VLBI_DIR at import (also in the spawned workers)
    assert v.D == os.environ['VLBI_DIR'], v.D

    def band_widths(chi, incd):                             # as tidal_ads/raytracing/vlbi_thermal.py (that module pins VLBI_DIR)
        fs = sorted(glob.glob(os.path.join(IMG, f'shell_bands_chi{chi:g}_i{incd:g}_*.pkl')))
        if not fs: return None
        b = pickle.load(open(fs[0], 'rb'))
        w = {s: [b[s]['outer'][n] - b[s]['inner'][n] for n in (1, 2)] for s in ('shell', 'kerr')}
        return dict(phi=b['phi'], w=w, limb=b['shell'].get('limb', np.zeros(len(b['phi']), bool)), N_out=b['shell'].get('N_out'))
    v.band_widths = band_widths
    if __name__ == '__main__':
        sys.modules['__main__']._job = v._job
        v.main(nproc=3)

elif step == 'report':
    A = {(round(r['chi'], 2), r['inc']): r for r in pickle.load(open(os.path.join(R96, 'rings96', 'vlbi_ring.pkl'), 'rb'))}
    B = {(round(r['chi'], 2), r['inc']): r for r in pickle.load(open(os.path.join(R96, 'rings56', 'vlbi_ring.pkl'), 'rb'))}
    L = ['Ring-resolution check of the VLBI residual: critical curve of the black shell on the 96x72x57 rows against the',
         '56x32 rows of fig:vlbi. d = projected diameter vs baseline angle; all numbers relative to the mean diameter.',
         'Forecast space-VLBI precision: 4e-4. drho = max |rho_c(96) - rho_c(56)| / <rho_c> over the screen angle.',
         "'fit': best Kerr with M, a, i, position angle free; 'i known': inclination fixed, M, a, position angle free.", '',
         f"{'chi':>5s} {'i':>3s} | {'drho':>8s} {'d(d) max':>9s} | {'fit rms 56':>10s} {'fit rms 96':>10s} | "
         f"{'i-known rms 56':>14s} {'i-known rms 96':>14s} {'i-known max 96':>14s} | {'a(i known) 56/96':>16s}"]
    md = ['| chi | i | max drho | max d(d) | fit rms 56x32 | fit rms 96x72 | i known rms 56x32 | i known rms 96x72 | i known max 96x72 | a (i known) 56 / 96 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for k in sorted(A):
        a, b = A[k], B[k]
        ra = pickle.load(open(glob.glob(os.path.join(R96, 'rings96', f'ring_thermal_96x72_chi*{k[0]:.2f}*.pkl'))[0], 'rb'))['inc'][k[1]]['rho_c']
        rb = pickle.load(open(glob.glob(os.path.join(R96, 'rings56', f'ring_thermal_56x32_chi*{k[0]:.2f}*.pkl'))[0], 'rb'))['inc'][k[1]]['rho_c']
        drho = np.nanmax(np.abs(ra - rb)) / np.nanmean(rb)
        dd = np.max(np.abs(a['d'] - b['d'])) / b['d'].mean()
        fa, fb, ia, ib = a['fit_all'], b['fit_all'], a['fit_ifixed'], b['fit_ifixed']
        L.append(f"{k[0]:5.2f} {k[1]:3g} | {drho:8.1e} {dd:9.1e} | {fb['rms']:10.2e} {fa['rms']:10.2e} | {ib['rms']:14.2e} "
                 f"{ia['rms']:14.2e} {ia['max']:14.2e} | {ib['a']:.4f}/{ia['a']:.4f}")
        md.append(f"| {k[0]} | {k[1]:g} | {drho:.1e} | {dd:.1e} | {fb['rms']:.2e} | {fa['rms']:.2e} | {ib['rms']:.2e} | {ia['rms']:.2e} | "
                  f"{ia['max']:.2e} | {ib['a']:.4f} / {ia['a']:.4f} |")
    open(os.path.join(R96, 'compare.txt'), 'w').write('\n'.join(L) + '\n')
    open(os.path.join(R96, 'compare.md'), 'w').write('# Ring-resolution check of the VLBI residual\n\n' + '\n'.join(L[:4]) + '\n\n' + '\n'.join(md) + '\n')
    print('\n'.join(L))
