"""All thermal-branch disk images for the analog of paper Sec. X, in parallel (resumable).
    python3 tidal_ads/raytracing/run_grid_thermal.py [jobs=9] [incs=27.5,36.4,47,60] [chis=...]
Rows: the paper's 16 black-shell spins (same chi, thermal branch) plus the thermal branch beyond 0.938, to its last clean row 0.9942.
Also symlinks the production Kerr pickles (raytracing/results/disk/kerr_*_160x96.pkl) into tidal_ads/results/disk, so that
    DISK_DIR=tidal_ads/results/disk python3 raytracing/fit_disk.py 160 96 <inc>
    DISK_DIR=tidal_ads/results/disk python3 raytracing/fit_disk_kev.py 160 96 <inc>
fit the thermal shells against the same Kerr grid. Logs: tidal_ads/results/disk/logs/."""
import os, sys, glob, subprocess
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
D = os.path.join(REPO, 'tidal_ads', 'results', 'disk'); os.makedirs(os.path.join(D, 'logs'), exist_ok=True)

CHIS = [0.3, 0.45, 0.6, 0.7, 0.75, 0.8, 0.85, 0.86, 0.87, 0.88, 0.89, 0.9, 0.91, 0.92, 0.93, 0.94,    # paper rows (0.938 -> 0.94: nearest thermal row)
        0.95, 0.9653, 0.9796, 0.988, 0.9942]                                                        # beyond chi_max
jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 9
incs = sys.argv[2].split(',') if len(sys.argv) > 2 else ['27.5', '36.4', '47', '60']
chis = [float(v) for v in sys.argv[3].split(',')] if len(sys.argv) > 3 else CHIS

for f in glob.glob(os.path.join(REPO, 'raytracing', 'results', 'disk', 'kerr_*_160x96.pkl')):
    l = os.path.join(D, os.path.basename(f))
    if not os.path.exists(l):
        os.symlink(f, l)

todo = [(c, i) for i in incs for c in chis
        if not glob.glob(os.path.join(D, f"shell_thermal*_chi{c:.4f}_i{float(i):g}_160x96.pkl"))]
print(f"{len(incs) * len(chis)} cases, {len(todo)} to run on {jobs} processes", flush=True)


def run(ci):
    c, i = ci; name = f"chi{c:.4f}_i{float(i):g}"
    with open(os.path.join(D, 'logs', name + '.log'), 'w') as fh:
        r = subprocess.run([sys.executable, os.path.join(HERE, 'run_disk_thermal.py'), f'{c}', i, '160', '96'],
                           stdout=fh, stderr=subprocess.STDOUT)
    return name, r.returncode


todo.sort(key=lambda ci: -ci[0])                    # high spins (slowest, near-extremal) first
with ThreadPoolExecutor(jobs) as ex:
    for k, (name, rc) in enumerate(ex.map(run, todo), 1):
        print(f"[{k}/{len(todo)}] {name}: {'ok' if rc == 0 else 'FAILED (see log)'}", flush=True)
