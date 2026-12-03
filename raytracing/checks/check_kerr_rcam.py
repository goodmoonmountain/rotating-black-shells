"""checks/check_kerr.py with the camera at a chosen distance (default 1000 M, the distance of all production runs:
run_shell_bands.py, limb_onset.py, run_vlbi_ring.py, eht_trace.py, render_trace.py, thin_disk.DiskImage).

Backs: the earlier draft ~L1580-1591 ("The camera is a zero-angular-momentum observer at r = 1000 M ... The tracer reproduces
the Kerr critical curve and band edges to 5e-10 M, and the fate and crossing number of every random test ray").
check_kerr.py itself (unchanged) uses r_cam = 100 M and writes results/check_kerr.txt; this wrapper runs exactly its code
with only the camera distance and the output names replaced, so that file is not touched:
    results/check_kerr_rcam<D>.txt, results/check_kerr_rcam<D>_<case>.png

    source ~/.venvs/blackshell/bin/activate && python3 checks/check_kerr_rcam.py [--rcam 1000] [a,inc ...]
    (from raytracing/; default cases 0.45,17 and 0.94,80; ~3-5 min per case on one core)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]; D = 1000.0
if '--rcam' in args:
    i = args.index('--rcam'); D = float(args[i + 1]); del args[i:i + 2]
cases = args or ['0.45,17', '0.94,80']
tag = f"rcam{D:g}"
src = open(os.path.join(HERE, 'check_kerr.py')).read()
subs = [("D = 100.0\n", f"D = {D!r}\n"),
        ("'check_kerr.txt'), 'a' if sys.argv[1:] else 'w')", f"'check_kerr_{tag}.txt'), 'a')"),
        ("f'check_kerr_{tag}.png'", f"f'check_kerr_{tag}_{{tag}}.png'")]
for old, new in subs:
    assert src.count(old) == 1, f"check_kerr.py changed: cannot find {old!r}"
    src = src.replace(old, new)
sys.argv = [os.path.join(HERE, 'check_kerr.py')] + cases
exec(compile(src, os.path.join(HERE, 'check_kerr.py'), 'exec'), {'__name__': '__main__', '__file__': os.path.join(HERE, 'check_kerr.py')})
