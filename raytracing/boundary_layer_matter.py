"""Energy released where the disk meets the shell, in the frame of the shell and in the frame of the traceless matter
(paper, Sec. "The disk model": brought to rest in the frame of the shell, the gas would release 0.42-0.57 of its rest mass
for 0.883 <= chi <= chi_max; relative to the traceless matter, which rotates faster than the shell, much less, changing
sign near chi ~ 0.92).

Gas on the Keplerian orbit at the surface (prograde, equator) has energy per unit rest mass E_K. Brought to corotation
with a frame that moves on the equator of the shell with angular velocity Omega_f, the same rest mass has
E_f = -(g_tt + g_tphi Omega_f) / sqrt(-(g_tt + 2 g_tphi Omega_f + g_phiphi Omega_f^2)); the energy released is E_K - E_f.
  shell frame:  Omega_f = omega (ZAMO = the rigidly rotating shell), E_f = N (thin_disk.boundary_layer, as run_disk.py);
  matter frame: Omega_f = Omega_L, the Landau (rest-frame) angular velocity of the traceless matter on the equator
                (stress/shell_stress.py ShellStress.landau, as stress/landau_family.py), taken as the ratio
                Omega_L / Omega_H times omega at the surface, so that the solver's orientation does not enter.
Negative values: the matter moves faster than the Keplerian orbit and the gas would have to gain energy to join it.
Rows: branch/high/family 56x32, the solutions of the disk images of run_disk.py.

    source ~/.venvs/blackshell/bin/activate && python3 boundary_layer_matter.py      (from raytracing/; ~1 min)
    -> results/disk/boundary_layer_matter.txt
"""
import os, sys, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'stress'))
import jax.numpy as jnp
from shell_metric import GridExterior, load_rows
from thin_disk import Equatorial, boundary_layer
from isco import isco
from shell_stress import ShellStress

OUT = os.path.join(HERE, 'results', 'disk', 'boundary_layer_matter.txt')
CASES = [('branch', 0.883), ('branch', 0.884), ('branch', 0.886), ('branch', 0.888), ('high', 0.89), ('high', 0.9),
         ('high', 0.91), ('high', 0.92), ('high', 0.93), ('high', 0.938)]

if __name__ == '__main__':
    L = open(OUT, 'w')
    def say(s=''):
        print(s, flush=True); L.write(s + '\n'); L.flush()
    say("Energy per unit accreted rest mass released when Keplerian gas at the surface joins the shell (boundary_layer_matter.py).")
    say("E_K: Keplerian orbit at the surface; shell frame: E_K - N (ZAMO = shell; as run_disk.py's boundary_layer);")
    say("matter frame: E_K - E_L, E_L = energy of the same rest mass corotating with the traceless matter (Landau frame) on the equator.")
    say("Omega_L/Omega_H: angular velocity of the matter over that of the shell; Omega_K/Omega_H: Keplerian over shell.")
    say()
    say(f"{'rows':7s} {'chi':>6s} {'edge':>8s} {'r_surf':>7s} {'E_K':>8s} {'N':>8s} {'E_L':>8s} | {'Om_L/Om_H':>9s} {'Om_K/Om_H':>9s} | "
        f"{'shell frame':>11s} {'matter frame':>12s} | stored BL/Mdot")
    for kind, chi in CASES:
        row = min(load_rows(kind, 56, 32), key=lambda q: abs(q['chi'] - chi))
        ge = GridExterior.from_row(row, 56, 32); st = ge.spacetime(); m = ge.M; c = ge.chi
        rbl = lambda x: 1 + np.sqrt(1 - c * c + (np.asarray(x)**2 - 1) / m**2)
        eq = Equatorial(st, lambda x: jnp.array([0.0, x, 0.0, 0.0]), length=1 / m, rbl=rbl)
        e = isco(ge)['pro']; xs = e['x']
        o = eq.orbits(xs); EK = float(o['E'][0]); OmK = float(o['Om'][0])
        G = np.asarray(st.metric(jnp.array([0.0, xs, 0.0, 0.0]))); gtt, gtp, gpp = G[0, 0], G[0, 3], G[3, 3]
        om = -gtp / gpp; N = np.sqrt(gtp**2 / gpp - gtt)
        S = ShellStress(row, 56, 32); Ld = S.landau(); jeq = int(np.argmin(abs(S.y)))
        ratio = float(Ld['Omega_L'][jeq] / (-S.Om))
        OmL = ratio * om
        EL = -(gtt + gtp * OmL) / np.sqrt(-(gtt + 2 * gtp * OmL + gpp * OmL**2))
        bl_ref = float(boundary_layer(eq, xs, row['N_eq']))
        say(f"{kind:7s} {c:6.4f} {e['kind']:>8s} {rbl(xs):7.4f} {EK:8.5f} {N:8.5f} {EL:8.5f} | {ratio:9.4f} {OmK/om:9.4f} | "
            f"{EK - N:11.4f} {EK - EL:+12.4f} | {bl_ref:.4f}")
    L.close()
