"""Inner edge of a thin disk on the thermal branch (data for the analog of paper fig:isco).
    python3 tidal_ads/figures/isco_thermal_data.py     (venv blackshell; ~10 min)
For every row of tidal_ads/nonpert/results/thermal_combined.pkl (each on its own grid): raytracing/isco.isco (production,
unchanged): prograde and retrograde ISCO (kind, r_BL, binding energy 1 - E), whether timelike circular orbits exist at the
surface (D_surf > 0) and are stable there (dE/dx > 0), and all turning points of E_c(r) (a surface branch / unstable band
would show up as an extra 'max' and a stable surface). Writes tidal_ads/figures/data/isco_thermal.pkl and .txt."""
import os, sys, pickle, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'raytracing'))
import numpy as np
from shell_metric import GridExterior
from isco import isco

rows = pickle.load(open(os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined.pkl'), 'rb'))
out = []
with open(os.path.join(HERE, 'data', 'isco_thermal.txt'), 'w') as fh:
    fh.write('chi grid r_surf pro_kind r_isco_pro eff_pro D_surf_pro stable_at_surface n_turning retro_kind r_isco_retro eff_retro\n')
    for r in rows:
        Ns, Ny = r['grid'][:2]; e = isco(GridExterior.from_row(r, Ns, Ny)); p, q = e['pro'], e['retro']
        e['grid'] = tuple(r['grid']); out.append(e)
        line = (f"{e['chi']:.6f} {Ns}x{Ny} {e['r_surf']:.5f} {p['kind']} {p.get('r_bl', np.nan):.5f} {p.get('eff', np.nan):.5f} "
                f"{p['D_surf']:+.3e} {p['stable_at_surface']} {len(p['turning'])} {q['kind']} {q.get('r_bl', np.nan):.5f} {q.get('eff', np.nan):.5f}")
        fh.write(line + '\n'); print(line, flush=True)
pickle.dump(out, open(os.path.join(HERE, 'data', 'isco_thermal.pkl'), 'wb'))
kinds = set(e['pro']['kind'] for e in out); extra = [e['chi'] for e in out if len(e['pro']['turning']) != 1]
print('prograde kinds:', kinds, '; rows with a turning-point count != 1:', extra)
