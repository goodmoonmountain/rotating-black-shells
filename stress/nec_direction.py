"""Where and in which direction the null energy of the total finite stress S_out = S_gas + S_ref is smallest (paper Sec.
"The total stress, the light ring and the limb": the NEC fails first on the equator and in the prograde direction; numerically
the minimum over the shell lies there at every spin). For each spin: min over the shell and over unit null k = e_t + cos(a) e_y
+ sin(a) e_phi (e_t the shell's co-rotating frame, which is orthogonal to d_phi) of M S_kk; the latitude y = cos(colatitude) of
the minimising node; the angle a there; and whether the minimising direction is prograde, i.e. along the rotation of the shell
(angular velocity -Omega in the solver's orientation, Sec. "Shell coordinates" of shell_stress.py) and of the matter (Omega_L).
Rows: family_56_32 and high_56_32 (chi > 0.905), as in gas_vs_spin.py.
    python3 nec_direction.py      -> results/nec_direction.txt   (~1 min)"""
import os, sys, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from shell_stress import ShellStress
NP = os.path.join(HERE, '..', 'nonperturbative', 'results')
R = pickle.load(open(os.path.join(NP, 'family_56_32.pkl'), 'rb'))
R += [r for r in pickle.load(open(os.path.join(NP, 'high_56_32.pkl'), 'rb')) if r['chi'] > 0.905]
al = np.linspace(-np.pi, np.pi, 1441)[:-1]
L = ["# total finite stress S_out = S_gas + S_ref; M min_k S_kk over the shell (k = e_t + cos a e_y + sin a e_phi, a in deg)",
     "# chi | min over shell  at y   a(deg) | value on the equator | sign(-Omega) sign(Omega_L,eq) | minimising direction"]
for row in sorted(R, key=lambda r: r['chi']):
    st = ShellStress(row, 56, 32); y = np.asarray(st.y); M = st.M; S = st.S_gas + st.S_ref
    vals, angs = [], []
    for j in range(len(y)):
        h = st.h_out[j]; T = h @ S[j]
        et = np.array([1.0, 0, -st.Om]); et /= np.sqrt(-(et @ h @ et))
        ey = np.array([0, 1.0, 0]) / np.sqrt(h[1, 1]); ep = np.array([0, 0, 1.0]) / np.sqrt(h[2, 2])
        k = et[None] + np.cos(al)[:, None] * ey[None] + np.sin(al)[:, None] * ep[None]
        v = np.einsum('ka,ab,kb->k', k, T, k); i = int(np.argmin(v)); vals.append(v[i] * M); angs.append(al[i])
    vals = np.array(vals); jm = int(np.argmin(vals)); je = int(np.argmin(np.abs(y))); a = angs[jm]
    OmL = st.landau()['Omega_L'][je]; srot = np.sign(-st.Om); sm = np.sign(OmL) if np.isfinite(OmL) else 0
    pro = 'prograde' if np.sign(np.sin(a)) == srot and abs(np.sin(a)) > 0.99 else ('retrograde' if abs(np.sin(a)) > 0.99 else 'oblique')
    L.append(f"{st.chi:.4f} | {vals[jm]:+.5f}  {y[jm]:+.3f}  {np.degrees(a):+7.2f} | {vals[je]:+.5f} | {srot:+.0f} {sm:+.0f} | {pro}")
    print(L[-1], flush=True)
open(os.path.join(HERE, 'results', 'nec_direction.txt'), 'w').write('\n'.join(L) + '\n')
