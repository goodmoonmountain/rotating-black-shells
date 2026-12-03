"""Kerr disk images at 640x384 screen pixels, i = 27.5 deg, at the 42 Kerr spins of the 320x192 line grid: the Kerr templates
for the 640x384 convergence test of the iron-line fits (the electromagnetic paper Sec. X D; the shells are run separately). Resumable
(skips existing images); at most 9 compute processes in total, counting any other run_disk process. Afterwards symlinks the
images into tidal_ads/results/disk, so that DISK_DIR=tidal_ads/results/disk raytracing/fit_disk.py 640 384 27.5 finds them.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/raytracing/run_kerr640.py     monitor: watch_kerr640.sh
Logs: tidal_ads/results/disk/logs/kerr640/."""
import os, sys, glob, time, threading, subprocess
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
D = os.path.join(REPO, 'tidal_ads', 'results', 'disk'); KD = os.path.join(REPO, 'raytracing', 'results', 'disk')
L = os.path.join(D, 'logs', 'kerr640'); os.makedirs(L, exist_ok=True)
SPINS = sorted(float(f.split('kerr_a')[1].split('_')[0]) for f in glob.glob(os.path.join(KD, 'kerr_a*_i27.5_320x192.pkl')))
CAP = 9
todo = [a for a in SPINS if not os.path.exists(os.path.join(KD, f'kerr_a{a:.5f}_i27.5_640x384.pkl'))]
print(f"{len(todo)} of {len(SPINS)} Kerr spins to run at 640x384, at most {CAP} processes", flush=True)
lock = threading.Lock()


def running():
    r = subprocess.run(['pgrep', '-f', r'MacOS/Python .*run_disk'], capture_output=True, text=True)
    return len(r.stdout.split())


def run(a):
    with lock:
        while running() >= CAP:
            time.sleep(5)
        fh = open(os.path.join(L, f'kerr_{a:g}.log'), 'w'); fh.write(f"START {time.time():.0f}\n"); fh.flush()
        p = subprocess.Popen([sys.executable, os.path.join(REPO, 'raytracing', 'run_disk.py'), 'kerr', f'{a}', '27.5', '640', '384'],
                             stdout=fh, stderr=subprocess.STDOUT, cwd=os.path.join(REPO, 'raytracing'))
        time.sleep(3)
    rc = p.wait(); fh.write(f"END {time.time():.0f} rc {rc}\n"); fh.close()
    return a, rc


with ThreadPoolExecutor(CAP) as ex:
    for k, (a, rc) in enumerate(ex.map(run, todo), 1):
        print(f"[{k}/{len(todo)}] kerr {a:g}: {'ok' if rc == 0 else 'FAILED (see log)'}", flush=True)
for f in glob.glob(os.path.join(KD, 'kerr_*_i27.5_640x384.pkl')):
    l = os.path.join(D, os.path.basename(f))
    if not os.path.exists(l):
        os.symlink(f, l)
n = len(glob.glob(os.path.join(D, 'kerr_*_i27.5_640x384.pkl')))
print(f"done: {n} Kerr images at 640x384 linked in {D}", flush=True)
