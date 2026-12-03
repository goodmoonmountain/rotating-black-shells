"""Driver for checks/check_causality.py: the causality / regularity scan at the spins quoted in the paper, stored.

Backs the earlier draft Sec. "Causal structure" (sec:causal): no closed timelike curves (g^tt = -1/N^2 < 0,
g_phiphi/rho^2 >= 1), no horizon (min N = N_eq > 0), Lorentzian, finite, no conical singularity (mut on the axis, path A vs B),
Kretschmann K M^4 = 0.370 at chi = 0.02 rising to 9.0 at chi = 0.94, co-rotating Killing vector timelike on the shell
(norm -N^2), for every computed solution chi = 0.02 ... 0.9995 (family_80_72 up to 0.95, limit_96_64 above).
(chi is the black-shell spin J/M^2.)

Run from nonperturbative/ (blackshell venv):  python3 checks/run_causality.py     (~10 s per row, ~3 min in all)
Output: results/causality.jsonl (two JSON lines per row: the scan, then where the Ricci residual and |K| peak) and
results/causality.txt (table).
"""
import subprocess, sys, json, os
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, '..')
CASES = [('family', 80, 72, c) for c in (0.02, 0.2, 0.45, 0.6, 0.61, 0.8, 0.9, 0.94, 0.95)] + \
        [('limit', 96, 64, c) for c in (0.97, 0.99, 0.997, 0.999, 0.9995)]
out_j = os.path.join(root, 'results', 'causality.jsonl'); out_t = os.path.join(root, 'results', 'causality.txt')
for p in (out_j, out_t):
    if os.path.exists(p): sys.exit(f'{p} exists; move it away first (results are not overwritten)')
recs = []
with open(out_j, 'w') as fj:
    for kind, Ns, Ny, c in CASES:
        r = subprocess.run([sys.executable, os.path.join(here, 'check_causality.py'), kind, str(Ns), str(Ny), str(c), 'x'],
                           cwd=root, capture_output=True, text=True, check=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith('{')]
        for l in lines: fj.write(l + '\n')
        fj.flush(); a, b = (json.loads(l) for l in lines); recs.append((a, b)); print(a['file'], a['chi'], flush=True)
hdr = ('file          chi       N_eq=minN?   min_N     Lor fin  min gpp/rho2  max g^tt   ergo  mut_axis  mut_AB    '
       'K M^4 max  K at x,y        |Ric|/sqrt(Kmax)  vac_res_max  omega_spread  N-A~R    corot_norm_max')
with open(out_t, 'w') as ft:
    ft.write('# causality/regularity scan (checks/run_causality.py -> checks/check_causality.py); chi = black-shell spin J/M^2\n')
    ft.write('# min_N = min lapse over the exterior grid; corot_norm_max = max over the shell of the co-rotating Killing norm (<0: timelike)\n')
    ft.write("# K M^4 = max Kretschmann over the grid in units M^-4 (Schwarzschild at r = 9M/4: 48 (4/9)^6 = %.4f); 'K at x,y' = prolate (x, y) of that max (shell: x = X(y); X(1) = 1.25, y = 1 pole, y = 0 equator)\n" % (48 * (4 / 9)**6))
    ft.write('# |Ric|/sqrt(Kmax): largest Ricci component in the ZAMO frame over sqrt of the largest |K| (vacuum residual); vac_res_max: Ricci relative to the local sqrt|K|\n')
    ft.write(hdr + '\n')
    for a, b in recs:
        ft.write(f"{a['file']:13s} {a['chi']:.6f} {a['N_eq']:.5f} {str(abs(a['min_N']-a['N_eq'])<1e-9):5s} {a['min_N']:.5f} "
                 f"{a['lorentzian']!s:4s} {a['finite'] and a['K_finite']!s:4s} {a['min_gpp_over_rho2']:.5f} {a['max_gtt_inv']:+.4f} "
                 f"{a['ergo_points']:5d} {a['mut_south_axis']:.1e} {a['mut_pathAB']:.1e} {a['K_M4_max']:9.4f} "
                 f"({b['K_max_at_x_over_X']:.3f},{b['K_max_at_y']:.2f}) {b['ric_over_sqrtKmax']:.1e} {a['vac_res_max']:.1e} "
                 f"{a['shell_omega_spread']:.1e} {a['shell_lapse_vs_AR']:.1e} {a['shell_corot_norm_max']:+.2e}\n")
print(open(out_t).read())
