"""paper Sec. ergoregion: g_tt on the shell = R^2(Omega^2 sin^2 Theta - At^2); onset and edge of the ergo band.   python3 checks/ergo_gtt.py > results/ergo_gtt.txt
g_tt on the shell from the exterior fields vs R^2[Omega^2(1-Y_A^2) - At^2] from the AdS-side unknowns.
Stored family_80_72 rows; exterior.field_equations + shell_quantities as in system.junction (grid at the row's beta)."""
import sys, pickle, numpy as np, jax, jax.numpy as jnp
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
jax.config.update("jax_enable_x64", True)
ROOT = os.path.join(ROOT, 'nonperturbative'); sys.path.insert(0, ROOT)
from system import BlackShell
import exterior
rows = pickle.load(open(ROOT + '/results/family_80_72.pkl', 'rb'))
sh = BlackShell(80, 72, mode='chi'); y = np.array(sh.y)
res = []
for c in (0.58, 0.59, 0.60, 0.61, 0.62, 0.63, 0.80, 0.90):
    r = min(rows, key=lambda r: abs(r['chi'] - c)); sh.set_beta(r['beta']); U = jnp.array(r['U'])
    d = sh.unpack(U); X = d['X']; At, Om, B = [float(v) for v in d['c']]
    _, _, e0, _ = exterior.field_equations(sh, d['nu'], d['om'], X); hE, _, aux = exterior.shell_quantities(sh, e0, X)
    gtt_ext = np.array(hE['tt']); N2 = np.array(aux['N2']); R = np.array(d['R']); DA = np.array(d['DA'])
    YA = y + y * (1 - y**2) * DA
    gtt_A = R**2 * (Om**2 * (1 - YA**2) - At**2)
    ratio_A = -1 + Om**2 * (1 - YA**2) / At**2
    jmax = int(np.argmax(gtt_ext / N2))
    print(f"chi={r['chi']:.4f}: Omega/At = {abs(Om)/At:.6f}  max|gtt_ext - gtt_A| = {np.max(np.abs(gtt_ext - gtt_A)):.1e}  "
          f"max|gtt/N^2 - (-1+Om^2(1-YA^2)/At^2)| = {np.max(np.abs(gtt_ext / N2 - ratio_A)):.1e}  max|N - At R| = {np.max(np.abs(np.sqrt(N2) - At * R)):.1e};  "
          f"argmax g_tt/N^2 at y = {y[jmax]:+.3f}, argmax g_tt at y = {y[int(np.argmax(gtt_ext))]:+.3f}")
    if abs(Om) > At:      # ergo band edge: sign change of gtt_ext on the shell (north half, y from 0 to 1)
        k = np.arange(sh.jeq + 1)[::-1]          # equator -> pole (y increasing)
        g = gtt_ext[k]; yy = y[k]; YAk = YA[k]
        i = int(np.argmax(g <= 0)); yA_edge = np.interp(0, [-g[i - 1], -g[i]], [YAk[i - 1], YAk[i]])
        print(f"      ergo edge: Y_A from sign change of g_tt = {yA_edge:.5f};  sqrt(1-(At/Omega)^2) = {np.sqrt(1 - (At / abs(Om))**2):.5f}")
    res.append((r['chi'], abs(Om) / At - 1, r['fmin']))
ch, dv, fm = map(np.array, zip(*res))
i = np.where(np.diff(np.sign(dv)))[0][0]
print(f"\nOmega = At crossing (linear in chi between {ch[i]:.2f} and {ch[i+1]:.2f}): chi = {np.interp(0, dv[i:i+2], ch[i:i+2]):.5f}")
print("stored fmin (min of exterior g_tt sign indicator):", ", ".join(f"{a:.2f}: {b:+.2e}" for a, b in zip(ch, fm)))
