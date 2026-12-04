"""Scan of the pulsar-timing forecast over orbit, spin and orientation (Sgr A*, 5 yr, weekly TOAs, 100 us).

python3 scan.py [--nproc 8]      resumes: skips runs already in results/scan.jsonl
Each run appends one JSON line (fisher_run.run output + config ids). Progress lines go to results/scan.log as
PROGRESS <Pb>_<e> k/N (pct%) | elapsed X min | ETA Y min.
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
import numpy as np
import fisher_run as fr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "scan.jsonl")
LOG = os.path.join(HERE, "results", "scan.log")
PBS = [0.1, 0.3, 0.5]
ES = [0.5, 0.8]
CHIS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
NOR = 16


def orientations(n=NOR, seed=1):
    """Isotropic spin direction relative to the orbit and to the line of sight; random pericentre and phase."""
    rng = np.random.default_rng(seed)
    th = np.degrees(np.arccos(rng.uniform(-1, 1, n)))
    lam = np.degrees(np.arccos(rng.uniform(-1, 1, n)))
    Phi = rng.uniform(0, 360, n)
    psi = rng.uniform(0, 360, n)
    M0 = rng.uniform(0, 360, n)
    return [dict(theta=th[k], lam=lam[k], Phi=Phi[k], psi=psi[k], M0=M0[k]) for k in range(n)]


def task(args):
    Pb, e, chi, k, o = args
    try:
        r = fr.run(Pb, e, chi, theta=o["theta"], lam=o["lam"], Phi=o["Phi"], psi=o["psi"], M0=o["M0"], step_scale=30.0)
    except Exception as exc:     # record and continue
        r = dict(Pb_yr=Pb, e=e, chi=chi, error=repr(exc))
    r["orient"] = k
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            d = json.loads(line)
            done.add((d["Pb_yr"], d["e"], d["chi"], d["orient"]))
    ors = orientations()
    # slow (short-period) orbits first so the tail of the run is short
    tasks = [(Pb, e, chi, k, ors[k]) for Pb in PBS for e in ES for chi in CHIS for k in range(NOR)
             if (Pb, e, chi, k) not in done]
    total = {f"{Pb}_{e}": len(CHIS) * NOR for Pb in PBS for e in ES}
    count = {key: 0 for key in total}
    for (Pb, e, chi, k) in done:
        count[f"{Pb}_{e}"] += 1
    t0 = time.time()
    n0 = len(tasks)
    with open(LOG, "a") as lg:
        lg.write(f"START {time.strftime('%H:%M:%S')} tasks {n0} (already done {len(done)}) nproc {a.nproc}\n")
    with Pool(a.nproc) as P, open(OUT, "a") as fo:
        for i, r in enumerate(P.imap_unordered(task, tasks), 1):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            key = f"{r['Pb_yr']}_{r['e']}"
            count[key] += 1
            el = (time.time() - t0) / 60
            eta = el / i * (n0 - i)
            with open(LOG, "a") as lg:
                lg.write(f"PROGRESS {key} {count[key]}/{total[key]} ({100 * count[key] / total[key]:.0f}%) | all "
                         f"{i}/{n0} | elapsed {el:.1f} min | ETA {eta:.1f} min"
                         + (f" | ERROR {r['error'][:80]}" if "error" in r else "") + "\n")
    with open(LOG, "a") as lg:
        lg.write(f"ALL DONE {time.strftime('%H:%M:%S')}\n")
