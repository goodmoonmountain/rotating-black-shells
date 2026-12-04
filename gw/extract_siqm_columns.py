"""Extract the posterior columns of the two LVK spin-induced-quadrupole runs of GW241011 that our scripts use.

Reads the LVK data release (Zenodo, doi:10.5281/zenodo.17343574, CC BY 4.0), unpacked into GW241011_DIR (default
~/gw241011): data/spin_induced_quadrupole/GW241011_{1param,2params}_posterior_samples.h5, the ":Resampled" posterior of
each run. Writes siqm_columns.npz (default: next to this script, gw/data/siqm_columns.npz) with the prefix s_ for the
run of the symmetric combination (dQuadMonS, 7342 samples) and 12_ for the run with dQuadMon1 and dQuadMon2 independent
(4116 samples). Needs numpy and h5py; takes a second.

    python3 gw/extract_siqm_columns.py [OUT.npz]
"""
import os, sys
import h5py, numpy as np

LVK = os.path.expanduser(os.environ.get('GW241011_DIR', '~/gw241011'))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'siqm_columns.npz')
COMMON = ['a_1', 'a_2', 'cos_tilt_1', 'cos_tilt_2', 'mass_ratio', 'mass_1_source', 'chi_eff', 'chi_p']
RUNS = {'s_': ('1param', ['dQuadMonS']), '12_': ('2params', ['dQuadMon1', 'dQuadMon2'])}

out = {}
for pre, (name, extra) in RUNS.items():
    f = h5py.File(os.path.join(LVK, 'data', 'spin_induced_quadrupole', f'GW241011_{name}_posterior_samples.h5'), 'r')
    label = [k for k in f if k.endswith(':Resampled')][0]
    g = f[label]
    ps = g['posterior_samples'][()]
    for c in COMMON + extra: out[pre + c] = np.asarray(ps[c], float)
    approx = g['approximant'][()]
    approx = approx[0] if np.ndim(approx) else approx
    out[pre + 'approximant'] = np.array(approx.decode() if isinstance(approx, bytes) else str(approx))
    fmax = g['config_file']['config']['maximum-frequency'][()]      # maximum frequency of the analysis (1792 Hz)
    out[pre + 'fmax'] = np.array(float((fmax[0] if np.ndim(fmax) else fmax).decode()))
    print(f'{name}: {len(ps)} samples ({label})')
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
np.savez(OUT, **out)
print('written', OUT)
