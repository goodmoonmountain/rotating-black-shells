"""Back-of-envelope size of the black-shell quadrupole in pulsar timing (see back_of_envelope.md).
    source ~/.venvs/blackshell/bin/activate && python3 gw/pulsar_forecast/back_of_envelope.py
Writes results/back_of_envelope.md.
"""
import os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
T_M, YR = 4.3e6 * 4.925490947e-6, 3.15576e7     # GM/c^3 [s], yr [s]
SIG, N, T, CHI, DK = 100e-6, 261, 5.0, 0.6, 0.079213   # TOA error, TOAs, years, spin, kappa_shell - 1 at chi = 0.6
dq = DK * CHI**2                                          # shell - Kerr quadrupole difference
sep = {}
for l in open(os.path.join(HERE, "results", "pulsar_kappa_data.csv")).readlines()[1:]:
    c = l.split(",")
    if c[3] == "0.6": sep[(c[0], float(c[1]), float(c[2]))] = float(c[13])
o = ["| Pb [yr] | e | p/M | a/c [s] | orbits | Δφ_Q per orbit [rad] | Δφ_LT per orbit [rad] | δt after 5 yr | "
     "S/N simple | separation, Fisher clean | separation, Fisher agnostic |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for Pb in (0.1, 0.3, 0.5):
    for e in (0.5, 0.8):
        aM = (Pb * YR / (2 * np.pi * T_M))**(2 / 3); p = aM * (1 - e**2); ac = aM * T_M; No = T / Pb
        dQ = 1.5 * np.pi * dq / p**2; dLT = 4 * np.pi * CHI / p**1.5
        dt = ac * No * dQ; snr = dt / SIG * np.sqrt(N / 24)
        o.append(f"| {Pb} | {e} | {p:.0f} | {ac:.0f} | {No:.0f} | {dQ:.1e} | {dLT:.1e} | {dt*1e3:.3g} ms | {snr:.0f} | "
                 f"{sep[('clean', Pb, e)]:.3g} | {sep[('agnostic', Pb, e)]:.3g} |")
open(os.path.join(HERE, "results", "back_of_envelope.md"), "w").write(
    f"# Back-of-envelope: black shell minus Kerr at chi = {CHI} (delta q = {dq:.4f}), 100 us TOAs, 261 TOAs, 5 yr\n\n"
    + "\n".join(o) + "\n")
print("\n".join(o))
