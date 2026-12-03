"""Driver for check_causality_thermal.py: causality / regularity of the thermal branch at the spins of the paper's causality
check (production checks/run_causality.py), plus the near-extremal fine-grid rows.
    python3 run_causality_thermal.py [tag]    -> results/causality_thermal[_tag].{jsonl,txt}   (not overwritten)
Rows: thermal_combined.pkl (56x32x25 to 0.95, 80x56x33 clean rows to 0.9942) and limit_fine_72_96_61_K30.pkl above.
(chi = black-shell spin J/M^2.)"""
import subprocess, sys, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
tag = ('_' + sys.argv[1]) if len(sys.argv) > 1 else ''
comb = os.path.join(RES, 'thermal_combined.pkl'); fineA = os.path.join(RES, 'limit_fine_72_96_61_K30.pkl')
fineB = os.path.join(RES, 'limit_fine_80_112_71_K34.pkl')
CASES = [(comb, c) for c in (0.02, 0.2, 0.45, 0.6, 0.61, 0.8, 0.9, 0.94, 0.95, 0.97, 0.99, 0.9942)] + \
        [(fineA, c) for c in (0.995, 0.997, 0.998, 0.999)] + [(fineB, c) for c in (0.995, 0.997, 0.998, 0.9985, 0.99897, 0.99937)]
out_j = os.path.join(RES, f'causality_thermal{tag}.jsonl'); out_t = os.path.join(RES, f'causality_thermal{tag}.txt')
for p in (out_j, out_t):
    if os.path.exists(p): sys.exit(f'{p} exists; move it away first')
recs, seen = [], set()
with open(out_j, 'w') as fj:
    for f, c in CASES:
        if not os.path.exists(f): continue
        r = subprocess.run([sys.executable, os.path.join(HERE, 'check_causality_thermal.py'), f, str(c)],
                           cwd=HERE, capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith('{')]
        if not lines: print('FAILED', f, c, r.stderr[-400:], flush=True); continue
        a = json.loads(lines[0]); key = (a['file'], round(a['chi'], 6))
        if key in seen: continue
        seen.add(key); fj.write(lines[0] + '\n'); fj.flush(); recs.append(a); print(a['file'], f"{a['chi']:.6f}", flush=True)
cols = [('chi', '{:.6f}'), ('N_eq', '{:.4f}'), ('min_N', '{:.4f}'), ('lorentzian', '{}'), ('finite', '{}'),
        ('min_gpp_over_rho2', '{:.4f}'), ('max_gtt_inv', '{:.3f}'), ('ergo_frac', '{:.3f}'), ('mut_south_axis', '{:.0e}'),
        ('mut_pathAB', '{:.0e}'), ('K_M4_max', '{:.2f}'), ('ric_over_sqrtKmax', '{:.0e}'), ('shell_lapse_vs_ARexpT', '{:.0e}'),
        ('shell_omega_vs_Om_plus_W', '{:.0e}'), ('gas_norm_max_over_N2', '{:.3f}')]
with open(out_t, 'w') as ft:
    ft.write('file ' + ' '.join(c for c, _ in cols) + '\n')
    for a in recs: ft.write(a['file'] + ' ' + ' '.join(f.format(a[c]) for c, f in cols) + '\n')
print('wrote', out_t)
