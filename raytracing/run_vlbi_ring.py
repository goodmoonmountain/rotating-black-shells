"""Critical curve and limb flags of the black shell on a fine full-circle screen grid, for the VLBI ring analysis.

    python3 run_vlbi_ring.py kind Ns Ny chi inc[,inc...]      e.g.  python3 run_vlbi_ring.py family 56 32 0.9 17,30,60

Per screen angle phi (NPHI angles, 2 deg apart, offset 1e-3 rad as in run_shell_bands.py so the 5-deg grid of the
band runs is a subset): rho_c (bisection to 1e-9 M, limb_onset.critical, bracketed around the curve at the previous
inclination), and bands.limb_test (limb-bounded or photon ring; crossings N_in / N_out just inside / outside rho_c).
On a limb arc the nested images stop: bands n <= N_out - 1 exist there, none beyond.
Output: results/vlbi/ring_<kind>_<Ns>x<Ny>_chi<chi>.pkl, a dict inc -> result; resumable per inclination.
Crossing cap: NSTOP (environment, default 12) as in limb_onset.py.
"""
import os, sys, time, pickle, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from shell_metric import GridExterior, load_rows
from bands import Classifier, limb_test
import limb_onset

R_CAM = 1000.0; NPHI = 180; CHUNK = 180
NSTOP = int(os.environ.get('NSTOP', 12))
OUT = os.path.join(HERE, 'results', 'vlbi'); os.makedirs(OUT, exist_ok=True)
PHI = np.linspace(0, 2 * np.pi, NPHI, endpoint=False) + 1e-3


def main():
    kind, Ns, Ny, chi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    incs = [float(v) for v in sys.argv[5].split(',')]
    row = min(load_rows(kind, Ns, Ny), key=lambda q: abs(q['chi'] - chi)); c = float(row['chi'])
    if abs(c - chi) > 1e-3:
        raise SystemExit(f"no {kind} {Ns}x{Ny} row near chi = {chi} (nearest {c})")
    fp = os.path.join(OUT, f'ring_{kind}_{Ns}x{Ny}_chi{c:.6f}.pkl')
    res = pickle.load(open(fp, 'rb')) if os.path.exists(fp) else dict(chi=c, kind=kind, Ns=Ns, Ny=Ny, r_cam=R_CAM,
                                                                     phi=PHI, nstop=NSTOP, inc={})
    ge = GridExterior.from_row(row, Ns, Ny)
    cls = Classifier(ge.spacetime(), R_CAM, np.radians(incs[0]), chunk=CHUNK, nstop=NSTOP,
                     max_steps=40000 * max(1, NSTOP // 12))
    guess = None
    for incd in sorted(incs):
        if incd in res['inc']:
            guess = res['inc'][incd]['rho_c']; print(f"chi {c:.4f} i {incd:g}: done, skip", flush=True); continue
        t = time.time(); cls.at_inclination(np.radians(incd))
        rc = limb_onset.critical(cls, PHI, guess)
        lt = limb_test(cls, PHI, rc)
        r = dict(rho_c=rc, **{k: np.asarray(v) for k, v in lt.items()}, seconds=time.time() - t)
        res['inc'][incd] = r; guess = rc
        pickle.dump(res, open(fp, 'wb'))
        nl = int(r['limb'].sum())
        arc = (f", limb at {nl}/{NPHI} angles, phi {np.degrees(PHI[r['limb']]).min():.0f}-"
               f"{np.degrees(PHI[r['limb']]).max():.0f} deg, N_out {r['N_out'][r['limb']].min()}-{r['N_out'][r['limb']].max()}"
               if nl else ", no limb")
        print(f"chi {c:.4f} i {incd:g}: <rho_c> = {np.nanmean(rc):.5f}, nan {int(np.isnan(rc).sum())}{arc}; "
              f"{r['seconds']:.0f} s", flush=True)


if __name__ == '__main__':
    main()
