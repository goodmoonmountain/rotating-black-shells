"""Onset inclination of limb-bounded arcs, i_onset(chi), for the stored shell solutions (limb_onset.py), then the figure.

    python3 run_onset.py [jobs] [chi,chi,..]   # jobs = solutions in parallel (default 1); optional list of spins to
                                               # run (matched to the nearest listed job, e.g. 0.95,0.98,0.99,0.998)

Solutions: family 56x32 at chi = 0.70, 0.75, 0.80, 0.85, 0.90; limit 88x44 at chi ~ 0.95, 0.97, 0.98, 0.99, 0.995,
0.998, 0.999, 0.9995 (the 88x44 limit rows are monotonic in chi; the 80x40 ones pass a turning point near
chi ~ 0.998 and are not used); resolution checks: family 48x28 at 0.80, 0.90 and limit 72x36 at 0.95, 0.99.
Resumable (one result file per solution in results/limb_onset/); logs in results/logs/onset_*.log.
Roughly 3-5 min per solution on a fast core (longer for 88x44).
"""
import os, sys, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
LOGS = os.path.join(HERE, 'results', 'logs'); os.makedirs(LOGS, exist_ok=True)
JOBS = ([('family', 56, 32, c) for c in (0.70, 0.75, 0.80, 0.85, 0.90)]
        + [('limit', 88, 44, c) for c in (0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995)]
        + [('family', 48, 28, c) for c in (0.80, 0.90)] + [('limit', 72, 36, c) for c in (0.95, 0.99)])


def main(jobs=1, only=None):
    env = dict(os.environ)
    if jobs > 1:
        env.update(XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    todo = [j for j in JOBS if only is None or any(abs(j[3] - c) < 1e-9 for c in only)]; running = []
    print(f'{len(todo)} solutions, {jobs} in parallel (finished ones are skipped by limb_onset.py)', flush=True)
    while todo or running:
        while todo and len(running) < jobs:
            kind, Ns, Ny, c = todo.pop(0); tag = f'onset_{kind}_{Ns}x{Ny}_chi{c:g}'
            p = subprocess.Popen([sys.executable, 'limb_onset.py', kind, str(Ns), str(Ny), str(c)],
                                 stdout=open(os.path.join(LOGS, tag + '.log'), 'w'), stderr=subprocess.STDOUT, env=env)
            running.append((p, tag, time.time())); print(f'{time.strftime("%H:%M:%S")} start {tag}', flush=True)
        time.sleep(5)
        for p, tag, t in list(running):
            if p.poll() is not None:
                running.remove((p, tag, t))
                print(f'{time.strftime("%H:%M:%S")} {"done" if p.returncode == 0 else "FAILED (see log)"} {tag} '
                      f'{time.time() - t:.0f} s', flush=True)
    subprocess.run([sys.executable, 'plot_limb_onset.py'])


if __name__ == '__main__':
    a = sys.argv[1:]
    main(int(a[0]) if a else 1, [float(c) for c in a[1].split(',')] if len(a) > 1 else None)
