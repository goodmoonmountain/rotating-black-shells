"""Run a thermal figure / data script of this directory on the family extended to chi ~ 0.999, without changing the script or
any existing output:
    python3 tidal_ads/figures/run_fine.py <script.py> [args...]
Inside the script, file access is redirected:
  * tidal_ads/nonpert/results/thermal_combined.pkl  ->  thermal_combined_fine.pkl (combine_thermal_fine.py: thermal_combined
    rows below the fine runs + the clean, converged 80x112x71 K34 rows to chi ~ 0.999);
  * every file WRITTEN under tidal_ads/figures/ goes to tidal_ads/figures/fine/ (same relative path, e.g. fine/isco_thermal.pdf,
    fine/data/isco_thermal.pkl);
  * a file READ under tidal_ads/figures/ comes from fine/ if a fine version exists there, else the original (inputs that do not
    depend on the extension, e.g. the 48x28 resolution-check rows, are read unchanged); files with 'combined' in their name
    (data and caches derived from thermal_combined.pkl) are read ONLY from fine/, so stale caches are recomputed.
Text inside the outputs that names the source file or its spin range is the script's own and may still say thermal_combined.pkl
/ chi <= 0.988; the actual source is thermal_combined_fine.pkl (see fine/README.md)."""
import os, sys, io, runpy, builtins
HERE = os.path.dirname(os.path.abspath(__file__)); FINE = os.path.join(HERE, 'fine')
RES = os.path.abspath(os.path.join(HERE, '..', 'nonpert', 'results'))
OLD, NEW = os.path.join(RES, 'thermal_combined.pkl'), os.path.join(RES, 'thermal_combined_fine.pkl')
assert os.path.exists(NEW), NEW


def redirect(p, writing):
    if not isinstance(p, (str, os.PathLike)): return p
    a = os.path.abspath(os.fspath(p))
    if a == OLD: assert not writing; return NEW
    if a.startswith(HERE + os.sep) and not a.startswith(FINE + os.sep):
        f = os.path.join(FINE, os.path.relpath(a, HERE))
        if writing: os.makedirs(os.path.dirname(f), exist_ok=True); return f
        if 'combined' in os.path.basename(a): return f        # derived from thermal_combined: only the fine version counts
        return f if os.path.exists(f) else p
    return p


_open, _ioopen, _exists = builtins.open, io.open, os.path.exists
def _wr(mode): return any(c in mode for c in 'wax+')
builtins.open = lambda f, mode='r', *a, **k: _open(redirect(f, _wr(mode)), mode, *a, **k)
io.open = builtins.open
os.path.exists = lambda p: _exists(redirect(p, False))
script = os.path.abspath(sys.argv[1] if os.path.isabs(sys.argv[1]) or _exists(sys.argv[1]) else os.path.join(HERE, sys.argv[1]))
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name='__main__')
