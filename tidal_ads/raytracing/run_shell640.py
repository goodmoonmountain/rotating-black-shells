"""Shell disk images at 640x384 screen pixels, i = 27.5 deg, for the convergence test of the iron-line fits of the electromagnetic paper
Sec. X D (the Kerr templates at 640x384 come from run_kerr640.py). Shells chi = 0.3, 0.75, 0.85, 0.86, 0.9, 0.95: the
user's four plus the two where the 320x192 line fit was noisiest. Rows from thermal_combined_pre26nov.pkl, as at 160x96
and 320x192. Resumable; at most 9 compute processes in total. Afterwards fits with LINE_DEPOSIT=tsc:
DISK_DIR=tidal_ads/results/disk raytracing/fit_disk.py 640 384 27.5 -> fit_640x384_i27.5.{txt,pkl}.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/raytracing/run_shell640.py     monitor: watch_shell640.sh
Logs: tidal_ads/results/disk/logs/shell640/."""
import os, sys, glob, time, threading, subprocess
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
D = os.path.join(REPO, 'tidal_ads', 'results', 'disk'); L = os.path.join(D, 'logs', 'shell640'); os.makedirs(L, exist_ok=True)
CHIS = [0.95, 0.9, 0.86, 0.85, 0.75, 0.3]                          # slowest first
CAP = 9
os.environ.setdefault('THERMAL_ROWS', os.path.join(REPO, 'tidal_ads', 'nonpert', 'results', 'thermal_combined_pre26nov.pkl'))
todo = [c for c in CHIS if not glob.glob(os.path.join(D, f'shell_thermal*_chi{c:.4f}_i27.5_640x384.pkl'))]
print(f"{len(todo)} shells to run at 640x384, at most {CAP} processes in total", flush=True)
lock = threading.Lock()


def running():
    return len(subprocess.run(['pgrep', '-f', r'MacOS/Python .*run_disk'], capture_output=True, text=True).stdout.split())


def run(c):
    with lock:
        while running() >= CAP:
            time.sleep(5)
        fh = open(os.path.join(L, f'shell_{c:g}.log'), 'w'); fh.write(f"START {time.time():.0f}\n"); fh.flush()
        p = subprocess.Popen([sys.executable, os.path.join(HERE, 'run_disk_thermal.py'), f'{c}', '27.5', '640', '384'],
                             stdout=fh, stderr=subprocess.STDOUT)
        time.sleep(3)
    rc = p.wait(); fh.write(f"END {time.time():.0f} rc {rc}\n"); fh.close()
    return c, rc


with ThreadPoolExecutor(len(CHIS)) as ex:
    for k, (c, rc) in enumerate(ex.map(run, todo), 1):
        print(f"[{k}/{len(todo)}] shell {c:g}: {'ok' if rc == 0 else 'FAILED (see log)'}", flush=True)
print("images done; fitting (LINE_DEPOSIT=tsc)", flush=True)
with open(os.path.join(L, 'fit.log'), 'w') as fh:
    rc = subprocess.run([sys.executable, 'fit_disk.py', '640', '384', '27.5'], cwd=os.path.join(REPO, 'raytracing'),
                        env=dict(os.environ, DISK_DIR=D, LINE_DEPOSIT='tsc'), stdout=fh, stderr=subprocess.STDOUT).returncode
print(f"fit {'ok' if rc == 0 else 'FAILED'}: {D}/fit_640x384_i27.5.txt", flush=True)
