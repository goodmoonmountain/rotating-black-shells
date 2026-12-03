"""Image structure and VLBI ring of the thermal (tidal-AdS) branch: wrapper around raytracing/run_shell_bands.py and
raytracing/run_vlbi_ring.py (both unchanged; only their row loader and output directory are replaced).
    python3 tidal_ads/raytracing/images_thermal.py bands <chi> <inc>[,inc]     (paper fig:image: bands + critical curve vs Kerr)
    python3 tidal_ads/raytracing/images_thermal.py vlbi  <chi> <inc>[,inc...]  (paper fig:vlbi: critical curve, limb flags)
Rows: tidal_ads/nonpert/results/thermal_combined.pkl (production layout U, each row on its own grid; the grid of the row nearest
chi is used). Output: tidal_ads/results/images/ (shell_bands_chi<chi>_i<inc>_<Ns>_<Ny>.pkl, shell_bands.txt) and
tidal_ads/results/images/vlbi/ring_thermal_<Ns>x<Ny>_chi<chi>.pkl, same layouts as production."""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'raytracing'))
ROWS = os.environ.get('THERMAL_ROWS') or os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined.pkl')  # THERMAL_ROWS: another row file
OUT = os.path.join(REPO, 'tidal_ads', 'results', 'images'); os.makedirs(os.path.join(OUT, 'vlbi'), exist_ok=True)
ALL = pickle.load(open(ROWS, 'rb'))


def load_rows(kind, Ns, Ny):
    assert kind == 'thermal', kind
    return [r for r in ALL if tuple(r['grid'][:2]) == (Ns, Ny)]


def grid_of(chi):
    r = min(ALL, key=lambda r: abs(r['chi'] - chi)); return int(r['grid'][0]), int(r['grid'][1])


if __name__ == '__main__':
    what, chi, incs = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    Ns, Ny = grid_of(chi)
    if what == 'bands':
        import run_shell_bands as m
        m.load_rows = load_rows; m.OUT = OUT
        for i in incs.split(','):
            m.run(chi, float(i), Ns, Ny, 'thermal')
    elif what == 'vlbi':
        import run_vlbi_ring as m
        m.load_rows = load_rows; m.OUT = os.path.join(OUT, 'vlbi')
        sys.argv = [sys.argv[0], 'thermal', str(Ns), str(Ny), str(chi), incs]
        m.main()
