"""Images for the XSPEC table models: every Kerr spin and black-shell row of run_disk_all.py at a grid of inclinations,
each with the wide outer image and emission angles (for limb darkening). Parallel and resumable.
    python3 run_table_grid.py [jobs=6] [models=shell,kerr] [incs=15,27.5,36.4,47,60,70,74.6,80]
Each case is one process: run_disk.py <case> <inc> 160 96 --outer. A case already complete (with 'mu' and 'outer') is
skipped; an older image without emission angles is remade (its inner image comes out identical); one with 'mu' but no
outer image only gets the outer image added. Logs: results/disk/logs/<case>.log.
Then: python3 make_templates.py  (and, in the henv environment, the XSPEC models of ../xspec/bsdisk.py).
Cost on 6 cores: Kerr ~10 min per inclination for all 27 spins, black shell ~1 h per inclination for all 16 rows."""
import os, sys, pickle, subprocess
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, 'results', 'disk')
sys.path.insert(0, HERE)
from run_disk_all import KERR, SHELL                      # the same spin grids as the mock fits

jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
models = sys.argv[2].split(',') if len(sys.argv) > 2 else ['shell', 'kerr']
incs = sys.argv[3].split(',') if len(sys.argv) > 3 else ['15', '27.5', '36.4', '47', '60', '70', '74.6', '80']
os.makedirs(os.path.join(D, 'logs'), exist_ok=True)


def tag(c):
    if c[0] == 'kerr':
        return f"kerr_a{float(c[1]):.5f}_i{float(c[2]):g}_160x96"
    return f"shell_{c[1]}{c[2]}x{c[3]}_chi{float(c[4]):.4f}_i{float(c[5]):g}_160x96"


cmds = []
for inc in incs:
    if 'shell' in models:
        cmds += [['shell', k, str(Ns), str(Ny), f'{x}', inc] for k, Ns, Ny, x in SHELL]
    if 'kerr' in models:
        cmds += [['kerr', f'{a}', inc] for a in KERR]
todo = []
for c in cmds:
    f = os.path.join(D, tag(c) + '.pkl')
    if os.path.exists(f):
        p = pickle.load(open(f, 'rb'))
        if 'mu' in p and 'outer' in p:
            continue
        if 'mu' not in p:
            os.remove(f)                                       # remake with emission angles
    todo.append(c)
print(f"{len(cmds)} cases, {len(cmds) - len(todo)} complete, {len(todo)} to run on {jobs} processes", flush=True)


def run(c):
    with open(os.path.join(D, 'logs', tag(c) + '.log'), 'w') as fh:
        r = subprocess.run([sys.executable, os.path.join(HERE, 'run_disk.py')] + c + ['160', '96', '--outer'],
                           stdout=fh, stderr=subprocess.STDOUT)
    return tag(c), r.returncode


todo.sort(key=lambda c: c[0] != 'shell')                      # slow cases first
with ThreadPoolExecutor(jobs) as ex:
    for k, (name, rc) in enumerate(ex.map(run, todo), 1):
        print(f"[{k}/{len(todo)}] {name}: {'ok' if rc == 0 else 'FAILED (see log)'}", flush=True)
