"""paper App. convergence (derived quantities): chi_crit, chi_max and the conservation of S_mat on (80,72).   python3 checks/derived_quantities.py > results/derived_80_72.txt
on family_80_72: chi_crit from (a) total NEC at the equator (S_out, co-rotating frame, min over null k)
and (b) dOmega_+/dx at the surface (prograde light ring at the surface); chi_max from eps + p_phi - 2|j| of S_gas at
the equator; conservation of S_mat at chi = 0.02, 0.45, 0.9."""
import sys, pickle, numpy as np, jax, jax.numpy as jnp
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.join(ROOT, 'stress')); sys.path.insert(0, os.path.join(ROOT, 'raytracing'))
from shell_stress import ShellStress
from shell_metric import GridExterior
R = pickle.load(open(os.path.join(ROOT, 'nonperturbative/results/family_80_72.pkl'), 'rb'))
al = np.linspace(0, 2 * np.pi, 1441)
def row(c): return min(R, key=lambda r: abs(r['chi'] - c))
res = {}
for c in (0.68, 0.69, 0.70, 0.71, 0.92, 0.93, 0.94, 0.95):
    r = row(c); st = ShellStress(r, 80, 72); j = int(np.argmin(abs(st.y))); h = st.h_out[j]; M = st.M
    I = np.eye(3); So = -(st.Kout_m[j] - I * np.trace(st.Kout_m[j])) / (8 * np.pi)
    et = np.array([1.0, 0, -st.Om]); et /= np.sqrt(-(et @ h @ et)); ey = np.array([0, 1.0, 0]) / np.sqrt(h[1, 1])
    ep = np.array([0, 0, 1.0]); ep -= (ep @ h @ et) * (-et); ep /= np.sqrt(ep @ h @ ep)
    k = et[None] + np.cos(al)[:, None] * ey[None] + np.sin(al)[:, None] * ep[None]
    nec = M * np.min(np.einsum('ka,ab,kb->k', k, h @ So, k))
    Sg = h @ st.S_gas[j]; f = M * ((et @ Sg @ et) + (ep @ Sg @ ep) - 2 * abs(et @ Sg @ ep))
    ge = GridExterior.from_row(r, 80, 72); X0 = float(ge.shell_x(jnp.array(0.0)))
    Om = lambda x: (lambda nu, om: om + jnp.exp(2 * nu) / jnp.sqrt(x * x - 1))(*ge.fields(x, 0.0)[:2])
    Omm = lambda x: (lambda nu, om: om - jnp.exp(2 * nu) / jnp.sqrt(x * x - 1))(*ge.fields(x, 0.0)[:2])
    dp, dm = float(jax.grad(Om)(X0 * (1 + 1e-9))), float(jax.grad(Omm)(X0 * (1 + 1e-9)))
    res[r['chi']] = (nec, f, dp, dm)
    print(f"chi={r['chi']:.2f}: M NEC_total(eq) {nec:+.6f}  M(eps+p_phi-2|j|) {f:+.6f}  dOmega+/dx(surf) {dp:+.4e}  dOmega-/dx(surf) {dm:+.4e}", flush=True)
ch = np.array(sorted(res)); V = np.array([res[c] for c in ch])
def root(lo, hi, col, lab):
    m = (ch >= lo) & (ch <= hi); x, y = ch[m], V[m, col]; p = np.polyfit(x, y, min(2, len(x) - 1))
    rr = [z.real for z in np.roots(p) if abs(z.imag) < 1e-12 and x.min() - 0.01 <= z.real <= x.max() + 0.01]
    i = np.where(np.diff(np.sign(y)))[0]; lin = np.interp(0, [y[i[0]], y[i[0] + 1]], [x[i[0]], x[i[0] + 1]]) if len(i) else np.nan
    print(f"{lab}: quadratic root {rr}, linear {lin:.5f}")
root(0.68, 0.71, 0, "chi_crit (total NEC at the equator)")
for col in (2, 3):
    m = (ch >= 0.68) & (ch <= 0.71)
    if np.any(np.diff(np.sign(V[m, col]))): root(0.68, 0.71, col, f"chi_crit (dOmega{'+' if col == 2 else '-'}/dx at the surface)")
root(0.92, 0.95, 1, "chi_max (eps + p_phi - 2|j|, S_gas, equator)")
for c in (0.02, 0.45, 0.9):
    st = ShellStress(row(c), 80, 72); a, b = st.conservation(); print(f"conservation chi={c}: S_mat {a:.2e} (rel. largest term {b:.1e})")
# the same conservation test on the 56x32 grid on which the stress tensor of the paper is computed
R56 = pickle.load(open(os.path.join(ROOT, 'nonperturbative/results/family_56_32.pkl'), 'rb'))
for c in (0.3, 0.6, 0.9):
    st = ShellStress(min(R56, key=lambda r: abs(r['chi'] - c)), 56, 32); a, b = st.conservation()
    print(f"conservation on 56x32, chi={c}: S_mat {a:.2e} (rel. largest term {b:.1e})")
