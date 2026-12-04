"""Fisher width sigma(A) of the black-shell amplitude for a GW241011-like source as a function of the primary's spin.

Same source, waveform model (2PN+3PN quadrupole phase through the inspiral, likelihood cut at 458 Hz), 16-parameter Fisher
matrix and networks as gw/fisher_inspiral_phase.py; only the primary's spin magnitude a_1 is changed (tilts, masses,
distance, orientation kept at LVK's max-likelihood GW241011 values). Used to judge which spins carry the most information
when events are combined: A is common to all events, so independent events add their Fisher information,
1/sigma_N^2 = sum_i 1/sigma_i^2, and sigma scales as 1/rho at fixed source parameters.
Here chi (a_1) is the spin; no chi^2 goodness-of-fit statistic appears.
Run (one process per spin list): source ~/.venvs/gw/bin/activate && OMP_NUM_THREADS=1 python gw/fisher_spin_scan.py 0.2 0.5 0.8
-> gw/results/fisher_spin_scan/a1_<spin>.txt (one line each); collect with --collect -> gw/results/fisher_spin_scan.{csv,md}
"""
import os, sys, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = os.path.join(HERE, 'results', 'fisher_spin_scan')

if len(sys.argv) > 1 and sys.argv[1] == '--collect':
    import csv
    TAG = sys.argv[2] if len(sys.argv) > 2 else ''
    OUT = OUT + TAG
    rows = [l for p in glob.glob(os.path.join(OUT, 'a1_*.txt')) for l in open(p).read().strip().split('\n')]
    rows.sort(key=lambda l: (l.split('"')[1], float(l.split('"')[2].split(',')[1])))
    hdr = 'network,a_1,kappa_minus_1,rho_below_458,sigma_A,separation'
    open(os.path.join(HERE, 'results', f'fisher_spin_scan{TAG}.csv'), 'w').write(hdr + '\n' + '\n'.join(rows) + '\n')
    md = ['# Fisher width of the black-shell amplitude A against the primary spin (GW241011-like source)', '',
          'Source: LVK max-likelihood GW241011 parameters except the primary spin magnitude a_1. Model/band tag: '
          f'{TAG or "_2PN+3PN_cut"} (2PN+3PN = analytic quadrupole phase through the inspiral; TIGER = LVK convention, XPHM inspiral '
          'coefficients rescaled, acting below ~207 Hz; cut = likelihood to 458 Hz, full = to 2048 Hz). gw/fisher_spin_scan.py. '
          'separation = 1/sigma(A). Fisher widths; at O4 sensitivity the sampled posterior was 1.4-1.6 times wider. '
          'Here a_1 is the spin; no chi^2 fit statistic appears.', '',
          '| network | a_1 | kappa-1 | rho (<458 Hz) | sigma(A) | separation |', '|---|---|---|---|---|---|']
    for r in rows:
        n, a, k, rho, s, sep = next(csv.reader([r]))
        md.append(f'| {n} | {a} | {float(k):.4f} | {float(rho):.0f} | {float(s):.3f} | {float(sep):.2f} |')
    open(os.path.join(HERE, 'results', f'fisher_spin_scan{TAG}.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md)); sys.exit()

# optional: --model TIGER|2PN+3PN (default 2PN+3PN) and --band cut|full (default cut = 458 Hz; full = up to 2048 Hz)
args = sys.argv[1:]; MODEL, BAND = '2PN+3PN', 'cut'
if '--model' in args: k = args.index('--model'); MODEL = args[k + 1]; del args[k:k + 2]
if '--band' in args: k = args.index('--band'); BAND = args[k + 1]; del args[k:k + 2]
spins = [float(x) for x in args]
sys.argv = [sys.argv[0]]
import fisher_inspiral_phase as P
F = P.F
F.response = P.response; P.CFG['model'] = MODEL
if BAND == 'cut': F.detectors = P.detectors
TAG = ('' if (MODEL, BAND) == ('2PN+3PN', 'cut') else f'_{MODEL}_{BAND}') + F.SUF
OUT = OUT + TAG
NETS = [n for n in F.NETS if n[0].startswith(('O4', 'A+', 'A#'))]
os.makedirs(OUT, exist_ok=True)
for a1 in spins:
    F.base['a_1'] = a1
    lines = []
    for lab, spec in NETS:
        rho, s, _ = F.fisher(spec, 'A')
        lines.append(f'"{lab}",{a1:.2f},{float(F.T.DKAPPA_BS(a1)):.5f},{rho:.1f},{s["A"]:.4f},{1 / s["A"]:.3f}')
        print(lines[-1], flush=True)
    open(os.path.join(OUT, f'a1_{a1:.2f}.txt'), 'w').write('\n'.join(lines) + '\n')
