"""Add the wide outer image (--outer, needed by the XSPEC templates) to the thermal disk images at given inclinations.
    python3 tidal_ads/raytracing/outer_grid_thermal.py <inc>[,<inc>...] [jobs=5]      (venv ~/.venvs/blackshell)
Slowest (near-extremal, 80x56) rows first. Logs: tidal_ads/results/disk/logs_outer/."""
import os, sys, subprocess, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
L = os.path.join(REPO, 'tidal_ads', 'results', 'disk', 'logs_outer'); os.makedirs(L, exist_ok=True)
CHIS = [0.9942, 0.988, 0.9796, 0.9653, 0.95, 0.94, 0.93, 0.92, 0.91, 0.9, 0.89, 0.88, 0.87, 0.86, 0.85, 0.8, 0.75, 0.7, 0.6, 0.45, 0.3]
incs = sys.argv[1].split(','); jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
todo = [(c, i) for i in incs for c in CHIS]


def run(ci):
    c, i = ci
    with open(os.path.join(L, f'chi{c}_i{i}.log'), 'w') as fh:
        r = subprocess.run([sys.executable, os.path.join(HERE, 'run_disk_thermal.py'), str(c), i, '160', '96', '--outer'], stdout=fh, stderr=subprocess.STDOUT)
    return f"{time.strftime('%H:%M')} chi {c} i {i}: {'ok' if r.returncode == 0 else 'FAILED'}"


print(f"{len(todo)} cases on {jobs} processes", flush=True)
with ThreadPoolExecutor(jobs) as ex:
    for s in ex.map(run, todo):
        print(s, flush=True)
print(time.strftime('%H:%M'), 'all done', flush=True)
