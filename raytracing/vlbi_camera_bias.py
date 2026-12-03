"""Camera-distance bias of the VLBI ring fits (paper Sec. VIII D: "about 0.1% of this is the finite distance of our camera").

The shell's critical curves are traced to a ZAMO camera at r = 1000 M, but the Kerr curves fitted to them are Bardeen
curves at infinity (vlbi_ring.py). Fitting the same fits to the finite-distance Kerr curve of 'same' (Kerr with the
shell's M, chi, i, also at 1000 M; stored as dk in vlbi_ring.pkl) gives the part of the fitted mass that is due to the
camera distance alone. Here: 'M only' (true a and i) and 'i known' (a, M free) fits to dk, against the shell's 'i known' fit.

    python3 vlbi_camera_bias.py        (reads results/vlbi/vlbi_ring.pkl; writes results/vlbi/vlbi_camera_bias.txt)
"""
import os, sys, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import vlbi_ring as V

rows = pickle.load(open(os.path.join(V.D, 'vlbi_ring.pkl'), 'rb'))
out = [__doc__.strip().splitlines()[0], '',
       'M_same_Monly: mass fitted to the finite-distance Kerr curve with the true a and i (M = 1 exactly at infinity);',
       'M_same_ifix, a_same_ifix: inclination-known fit to that curve; M_shell_ifix: the shell\'s inclination-known fit',
       '(vlbi_ring.txt); M_shell_ifix / M_same_ifix: the shell\'s mass excess with the camera bias divided out.', '',
       f"{'chi':>7s} {'i':>4s} | {'M_same_Monly':>12s} | {'M_same_ifix':>11s} {'a_same_ifix':>11s} | {'M_shell_ifix':>12s} {'ratio':>8s}"]
for r in rows:
    if 'note' in r or r['inc'] > 30:
        continue
    mo = V.fit_mass_only(r['dk'], r['chi'], r['inc'])
    fi = V.fit_spin_mass(r['dk'], r['inc'])
    Ms = r['fit_ifixed']['M']
    out.append(f"{r['chi']:7.4f} {r['inc']:4g} | {mo['M']:12.5f} | {fi['M']:11.5f} {fi['a']:11.4f} | {Ms:12.5f} {Ms / fi['M']:8.5f}")
    print(out[-1], flush=True)
f = os.path.join(V.D, 'vlbi_camera_bias.txt'); open(f, 'w').write('\n'.join(out) + '\n'); print('wrote', f)
