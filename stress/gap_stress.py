"""Stress-tensor diagnostics on the gap rows (0.90-0.95): gas type-I ratio 2|j|/(eps+p_phi) at the equator (co-rotating
frame), NEC minima (total, gas, S_ref), S_out conservation (rel. largest term).  python3 gap_stress.py Ns Ny file
Stored results/gap_stress_<Ns>_<Ny>.txt (byte-identical on rerun, 16 Nov 2026):
    python3 gap_stress.py 56 32 gap_56_32_up;  python3 gap_stress.py 64 32 gap_64_32
    python3 gap_stress.py 72 36 gap_72_36;     python3 gap_stress.py 80 40 gap_80_40"""
import sys, pickle, numpy as np
from shell_stress import ShellStress
Ns, Ny, f = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
al = np.linspace(0, 2 * np.pi, 1441)
out = open(f'results/gap_stress_{Ns}_{Ny}.txt', 'w')
for r in pickle.load(open(f'../nonperturbative/results/{f}.pkl', 'rb')):
    st = ShellStress(r, Ns, Ny); y = st.y; h = st.h_out; M = st.M; n = len(y); I3 = np.eye(3)[None]
    So = -(st.Kout_m - I3 * np.trace(st.Kout_m, axis1=1, axis2=2)[:, None, None]) / (8 * np.pi)
    def frame(j):
        hj = h[j]; et = np.array([1.0, 0, -st.Om]); et /= np.sqrt(-(et @ hj @ et))
        return hj, et, np.array([0, 1.0, 0]) / np.sqrt(hj[1, 1]), np.array([0, 0, 1.0]) / np.sqrt(hj[2, 2])
    def nec(S):
        v = []
        for j in range(n):
            hj, et, ey, ep = frame(j); k = et[None] + np.cos(al)[:, None] * ey[None] + np.sin(al)[:, None] * ep[None]
            v.append(np.min(np.einsum('ka,ab,kb->k', k, hj @ S[j], k)))
        return M * min(v)
    j = int(np.argmin(abs(y))); hj, et, ey, ep = frame(j); T = lambda a, b: a @ hj @ st.S_gas[j] @ b
    ratio = 2 * abs(T(et, ep)) / (T(et, et) + T(ep, ep))
    line = (f"{st.chi:.4f} | 2|j|/(eps+p_phi) {ratio:.4f} | NEC total {nec(So):+.5f} gas {nec(st.S_gas):+.5f} ref {nec(st.S_ref):+.5f} | "
            f"cons S_out {st.conservation(So)[1]:.1e} | gas trace {st.checks()['gas_trace_rel']:.0e}")
    print(line, flush=True); out.write(line + '\n')
