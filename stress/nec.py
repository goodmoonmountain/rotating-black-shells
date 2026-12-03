"""Null energy condition on the shell: min over null k tangent to the shell of S_ab k^a k^b, with k normalised to unit
energy in the co-rotating frame (k = e_tau + cos a e_y + sin a e_phi). The tension (proportional to h) drops out, so the
total obeys the NEC iff S_out = S_ref + S_gas does. Units 1/M.   python3 nec.py -> results/nec.txt"""
import pickle, numpy as np
from shell_stress import ShellStress
R = pickle.load(open('../nonperturbative/results/family_56_32.pkl', 'rb'))
al = np.linspace(0, 2 * np.pi, 721)
L = ["# chi | min_k S_kk (M units) over the shell: total (= S_out)   S_gas   S_ref(brane correction) | where total is smallest (y)"]
for row in R:
    if round(row['chi'], 2) not in (0.02, 0.22, 0.45, 0.6, 0.7, 0.8, 0.85, 0.9): continue
    st = ShellStress(row, 56, 32)
    trK = np.trace(st.Kout_m, axis1=1, axis2=2)
    S_out = -(st.Kout_m - np.eye(3)[None] * trK[:, None, None]) / (8 * np.pi)
    res = {}
    for name, S in (('out', S_out), ('gas', st.S_gas), ('ref', st.S_ref)):
        mins = []
        for j in range(len(st.y)):
            h = st.h_out[j]; Om = st.Om
            et = np.array([1.0, 0, -Om]); et = et / np.sqrt(-(et @ h @ et))
            ey = np.array([0, 1.0, 0]) / np.sqrt(h[1, 1]); ep = np.array([0, 0, 1.0]) / np.sqrt(h[2, 2])
            Sl = h @ S[j]
            k = et[None] + np.cos(al)[:, None] * ey[None] + np.sin(al)[:, None] * ep[None]
            mins.append(np.min(np.einsum('ka,ab,kb->k', k, Sl, k)))
        mins = np.array(mins) * st.M; res[name] = mins
    jm = int(np.argmin(res['out']))
    L.append(f"{st.chi:.2f} | {res['out'].min():+.5f}   {res['gas'].min():+.5f}   {res['ref'].min():+.5f} | y = {st.y[jm]:+.3f}")
    print(L[-1], flush=True)
open('results/nec.txt', 'w').write('\n'.join(L) + '\n')
