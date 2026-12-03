"""Disk images at 320x192 screen pixels (4x the production 160x96), i = 27.5 deg, for the iron-line fits of the electromagnetic paper Sec. X D:
all 21 thermal-branch shells (run_grid_thermal.CHIS) and the 27 Kerr spins of the production grid. The line profile at 160x96
moves the fitted spin by up to 0.01 when its redshift binning changes (2 Dec 2026), the continuum does not; this run checks
and replaces the line fits. Resumable (both runners skip existing images); at most 9 compute processes in total, counting
any 320x192 image already running (the timing test). Afterwards: symlinks the Kerr images into tidal_ads/results/disk and
runs DISK_DIR=tidal_ads/results/disk raytracing/fit_disk.py 320 192 27.5 (-> fit_320x192_i27.5.{txt,pkl}).
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/raytracing/run_line320.py     monitor: watch_line320.sh
Rows: THERMAL_ROWS (default thermal_combined_pre26nov.pkl, as the 160x96 images). SKIP_CHI=0.9,... leaves out shells (e.g. ones still running from
an earlier launch); KERR_FIRST=1 runs the Kerr templates first.
Logs: tidal_ads/results/disk/logs/line320/."""
import os, sys, glob, time, threading, subprocess
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, HERE)
D = os.path.join(REPO, 'tidal_ads', 'results', 'disk'); KD = os.path.join(REPO, 'raytracing', 'results', 'disk')
L = os.path.join(D, 'logs', 'line320'); os.makedirs(L, exist_ok=True)
CHIS = [0.3, 0.45, 0.6, 0.7, 0.75, 0.8, 0.85, 0.86, 0.87, 0.88, 0.89, 0.9, 0.91, 0.92, 0.93, 0.94,
        0.95, 0.9653, 0.9796, 0.988, 0.9942]                       # = run_grid_thermal.CHIS
SPINS = sorted(float(f.split('kerr_a')[1].split('_')[0]) for f in glob.glob(os.path.join(KD, 'kerr_a*_i27.5_160x96.pkl')))
CAP = 9
# the rows the production 160x96 images were made from (shell meta checked 2 Dec 2026), so only the resolution changes
os.environ.setdefault('THERMAL_ROWS', os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined_pre26nov.pkl'))
SKIP = [float(v) for v in os.environ.get('SKIP_CHI', '').split(',') if v]   # e.g. 0.9 while the timing test makes it

shells = [('shell', c) for c in CHIS if c not in SKIP and not glob.glob(os.path.join(D, f'shell_thermal*_chi{c:.4f}_i27.5_320x192.pkl'))]
kerrs = [('kerr', a) for a in SPINS if not os.path.exists(os.path.join(KD, f'kerr_a{a:.5f}_i27.5_320x192.pkl'))]
todo = sorted(shells, key=lambda j: -j[1]) + kerrs                # slowest (near-extremal shells) first, Kerr fills in
if os.environ.get('KERR_FIRST'):                                  # Kerr templates first, so finished shells can be fitted early
    todo = kerrs + sorted(shells, key=lambda j: -j[1])
print(f"{len(shells)} shells + {len(kerrs)} Kerr to run, at most {CAP} processes", flush=True)
lock = threading.Lock()


def running():
    r = subprocess.run(['pgrep', '-f', r'MacOS/Python .*run_disk.*320 192'], capture_output=True, text=True)
    return len(r.stdout.split())


def run(job):
    kind, v = job; name = f"{kind}_{v:g}"
    cmd = ([sys.executable, os.path.join(HERE, 'run_disk_thermal.py'), f'{v}', '27.5', '320', '192'] if kind == 'shell' else
           [sys.executable, os.path.join(REPO, 'raytracing', 'run_disk.py'), 'kerr', f'{v}', '27.5', '320', '192'])
    with lock:                                                        # start only while fewer than CAP are running
        while running() >= CAP:
            time.sleep(5)
        fh = open(os.path.join(L, name + '.log'), 'w'); fh.write(f"START {time.time():.0f}\n"); fh.flush()
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=os.path.join(REPO, 'raytracing'))
        time.sleep(3)
    rc = p.wait(); fh.write(f"END {time.time():.0f} rc {rc}\n"); fh.close()
    return name, rc


with ThreadPoolExecutor(CAP) as ex:
    for k, (name, rc) in enumerate(ex.map(run, todo), 1):
        print(f"[{k}/{len(todo)}] {name}: {'ok' if rc == 0 else 'FAILED (see log)'}", flush=True)
while running():                                                      # the timing-test shell (chi = 0.9) may still run
    time.sleep(10)
for f in glob.glob(os.path.join(KD, 'kerr_*_i27.5_320x192.pkl')):
    l = os.path.join(D, os.path.basename(f))
    if not os.path.exists(l):
        os.symlink(f, l)
print("images done; fitting", flush=True)
with open(os.path.join(L, 'fit.log'), 'w') as fh:
    rc = subprocess.run([sys.executable, 'fit_disk.py', '320', '192', '27.5'], cwd=os.path.join(REPO, 'raytracing'),
                        env=dict(os.environ, DISK_DIR=D), stdout=fh, stderr=subprocess.STDOUT).returncode
print(f"fit {'ok' if rc == 0 else 'FAILED'}: {D}/fit_320x192_i27.5.txt", flush=True)
