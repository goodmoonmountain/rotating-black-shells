"""Page-Thorne flux of thin_disk.Equatorial.disk on Kerr vs the analytic formula (Page & Thorne 1974), and the
luminosity check int 4 pi sqrt(-g) F E dx = Mdot (1 - E_in).

Backs: raytracing/README.md ("Page-Thorne flux (checked against the analytic Kerr formula to 2e-6)"),
docs/raytracing_methods.tex (Validation of thin disks: ratio 1 +- 2e-6 at r/r_ISCO = 1.2-20 for a = 0, 0.5, 0.9, 0.998;
luminosity to 1.5e-5), the earlier draft ~L1737 ("Our flux reproduces the analytic Kerr result, and the luminosity at
infinity equals Mdot (1 - E_in)").

Analytic (M = 1, x = sqrt(r), x0 = sqrt(r_ISCO), x1,2,3 roots of x^3 - 3x + 2a = 0):
  F = Mdot f / (4 pi r),  f = 3/(2 x^2 (x^3 - 3x + 2a)) [x - x0 - (3/2) a ln(x/x0)
        - sum_i 3 (x_i - a)^2 / (x_i prod_{j!=i}(x_i - x_j)) ln((x - x_i)/(x0 - x_i))].

    source ~/.venvs/blackshell/bin/activate && python3 checks/check_page_thorne.py     (from raytracing/; < 1 min)
    -> stdout (stored as results/check_page_thorne.txt)
"""
import os, sys, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
from run_disk import kerr_case


def f_analytic(r, a, r0):
    x = np.sqrt(r); x0 = np.sqrt(r0); t = np.arccos(a)
    xs = [2 * np.cos((t - np.pi) / 3), 2 * np.cos((t + np.pi) / 3), -2 * np.cos(t / 3)]
    s = x - x0 - 1.5 * a * np.log(x / x0)
    for i, xi in enumerate(xs):
        o = [xj for j, xj in enumerate(xs) if j != i]
        s -= 3 * (xi - a)**2 / (xi * (xi - o[0]) * (xi - o[1])) * np.log((x - xi) / (x0 - xi))
    return 3 / (2 * x * x * (x**3 - 3 * x + 2 * a)) * s


worst = 0.0
for a in (0.0, 0.5, 0.9, 0.998):
    st, eq, edge, _ = kerr_case(a)
    d = eq.disk(edge['x'] * (1 + 1e-9))
    r = d['r']; Fa = f_analytic(r, a, edge['r']) / (4 * np.pi * r)
    sel = (r >= 1.2 * edge['r']) & (r <= 20 * edge['r'])
    q = d['F'][sel] / Fa[sel]; dev = np.max(np.abs(q - 1)); worst = max(worst, dev)
    sel2 = (r >= 1.01 * edge['r']) & (r <= 1e3 * edge['r']); dev2 = np.max(np.abs(d['F'][sel2] / Fa[sel2] - 1))
    lum = d['Linf'] / (1 - d['E_in'])
    print(f"a = {a:<5}: r_ISCO = {edge['r']:.6f}; F_num/F_PT - 1: max {dev:.1e} on r/r_ISCO = 1.2-20 "
          f"({sel.sum()} grid points), {dev2:.1e} on 1.01-1000; L_inf/(Mdot (1 - E_in)) - 1 = {lum - 1:+.1e} "
          f"(L_inf/Mdot - (1 - E_in) = {d['Linf'] - (1 - d['E_in']):+.1e}: flux beyond 1e5 M); "
          f"1 - E_in = {1 - d['E_in']:.8f} (BPT {edge['eff']:.8f})", flush=True)
print(f"max |F_num/F_PT - 1| over all spins, r/r_ISCO = 1.2-20: {worst:.1e}")
