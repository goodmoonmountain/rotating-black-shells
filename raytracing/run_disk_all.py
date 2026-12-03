"""All disk cases (Kerr template grid + black-shell family), as independent processes in parallel; resumable.

    python3 run_disk_all.py [jobs=8] [n_rho=160] [n_phi=96] [incs=27.5,60]
then
    python3 fit_disk.py [n_rho n_phi]

Each case is one process (run_disk.py) writing results/disk/<tag>.pkl; existing files are skipped, so the launcher can
be restarted. Cost (one core): Kerr ~15 ms/ray, black shell ~50 ms/ray; 160x96 = 15360 rays per case.
Logs: results/disk/logs/<tag>.log.
"""
import os, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
nr = sys.argv[2] if len(sys.argv) > 2 else '160'; nphi = sys.argv[3] if len(sys.argv) > 3 else '96'
incs = sys.argv[4].split(',') if len(sys.argv) > 4 else ['27.5', '60']

KERR = [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.88, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99,
        0.993, 0.995, 0.997, 0.998, 0.999, 0.9995, 0.9998, 0.9999]
SHELL = [('family', 56, 32, c) for c in (0.3, 0.45, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)] + \
        [('high', 56, 32, c) for c in (0.86, 0.87, 0.88, 0.89, 0.91, 0.92, 0.93, 0.938)]

if __name__ == '__main__':
    cmds = []
    for inc in incs:
        cmds += [['kerr', f'{a}', inc] for a in KERR]
        cmds += [['shell', k, str(Ns), str(Ny), f'{c}', inc] for k, Ns, Ny, c in SHELL]
    os.makedirs(os.path.join(HERE, 'results', 'disk', 'logs'), exist_ok=True)


    def run(c):
        name = '_'.join(c).replace('.', 'p')
        with open(os.path.join(HERE, 'results', 'disk', 'logs', name + '.log'), 'w') as fh:
            r = subprocess.run([sys.executable, os.path.join(HERE, 'run_disk.py')] + c + [nr, nphi], stdout=fh, stderr=subprocess.STDOUT)
        return name, r.returncode


    # shell cases first (slowest), then Kerr
    cmds.sort(key=lambda c: c[0] != 'shell')
    with ThreadPoolExecutor(jobs) as ex:
        for name, rc in ex.map(run, cmds):
            print(('ok   ' if rc == 0 else f'FAIL({rc}) ') + name, flush=True)
