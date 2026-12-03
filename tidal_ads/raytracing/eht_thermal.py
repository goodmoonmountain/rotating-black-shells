"""EHT-like screens of the thermal (tidal-AdS) branch: wrapper around raytracing/eht_trace.py (unchanged).

    python3 tidal_ads/raytracing/eht_thermal.py shell thermal <Ns> <Ny> <chi> <inc_deg> [--N 512 --fov 20 --ss 3 --nproc P]
    python3 tidal_ads/raytracing/eht_thermal.py kerr <a> <inc_deg> [same options]        (Kerr twin, same output dir)

Ns, Ny: the grid of the thermal row (96 72 for the production rows; `python3 tidal_ads/raytracing/eht_thermal.py grid <chi>`
prints it). Rows: tidal_ads/nonpert/results/thermal_combined.pkl (THERMAL_ROWS overrides), each row on its own grid.
The source of eht_trace.py is executed with three substitutions, each asserted to occur once:
  - output directory -> tidal_ads/results/eht/ (EHT_OUT overrides), same file names as production
    (shell_thermal96x72_chi0.9000_i17_512_fov20.npz, kerr_a..._i.._512_fov20.npz);
  - critical curve read from the thermal VLBI rings tidal_ads/results/images/vlbi/ring_thermal_*_chi<chi>.pkl (any grid;
    the screen's own grid is preferred);
  - workers re-run THIS file, so the patched row loader reaches them.
shell_metric.load_rows('thermal', Ns, Ny) is patched to return the thermal rows on that grid.
Read the output with raytracing/eht_image.py / eht_fit.py after pointing their directory at tidal_ads/results/eht."""
import os, sys, glob, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
RT = os.path.join(REPO, 'raytracing'); sys.path.insert(0, RT)
ROWS = os.environ.get('THERMAL_ROWS') or os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined.pkl')
OUT = os.environ.get('EHT_OUT') or os.path.join(REPO, 'tidal_ads', 'results', 'eht'); os.makedirs(OUT, exist_ok=True)
VLBI = os.path.join(REPO, 'tidal_ads', 'results', 'images', 'vlbi')

import shell_metric
_load_prod = shell_metric.load_rows


def load_rows(kind='family', Ns=56, Ny=32):
    if kind != 'thermal':
        return _load_prod(kind, Ns, Ny)
    rows = [r for r in pickle.load(open(ROWS, 'rb')) if tuple(r['grid'][:2]) == (int(Ns), int(Ny))]
    if not rows:
        raise SystemExit(f"no thermal rows on grid {Ns}x{Ny} in {ROWS}")
    return rows


shell_metric.load_rows = load_rows


def ring_file(kind, Ns, Ny, chi):
    """thermal VLBI ring at this chi: the screen's grid if present, else any grid"""
    own = os.path.join(VLBI, f"ring_{kind}_{Ns}x{Ny}_chi{float(chi):.6f}.pkl")
    if os.path.exists(own):
        return own
    alt = sorted(glob.glob(os.path.join(VLBI, f"ring_{kind}_*_chi{float(chi):.6f}.pkl")))
    if alt and '--worker' not in sys.argv:
        print(f"critical curve from {os.path.basename(alt[0])} (no ring on the {Ns}x{Ny} grid)", flush=True)
    return alt[0] if alt else own


if __name__ == '__main__':
    if sys.argv[1:2] == ['grid']:
        chi = float(sys.argv[2]); r = min(pickle.load(open(ROWS, 'rb')), key=lambda r: abs(r['chi'] - chi))
        print(f"chi = {r['chi']:.6f}: grid {r['grid'][0]} {r['grid'][1]}"); sys.exit()
    src_path = os.path.join(RT, 'eht_trace.py'); src = open(src_path).read()
    subs = [("OUT = os.path.join(HERE, 'results', 'eht'); os.makedirs(OUT, exist_ok=True)", "OUT = _EHT_OUT"),
            ("fr = os.path.join(HERE, 'results', 'vlbi', f\"ring_{pos[1]}_{pos[2]}x{pos[3]}_chi{float(pos[4]):.6f}.pkl\")",
             "fr = _ring_file(pos[1], pos[2], pos[3], pos[4])")]
    for a, b in subs:
        assert src.count(a) == 1, f"eht_trace.py changed: {a[:50]}"
        src = src.replace(a, b)
    g = dict(__name__='__main__', __file__=os.path.abspath(__file__), _EHT_OUT=OUT, _ring_file=ring_file)
    sys.path.insert(0, RT)
    exec(compile(src, src_path, 'exec'), g)
