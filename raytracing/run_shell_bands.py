"""Lensing bands and critical curve of the non-perturbative black shell vs Kerr with the same mass and spin.

    python3 run_shell_bands.py chi[,chi...] inc[,inc...] [Ns Ny] [kind]
e.g. python3 run_shell_bands.py 0.45,0.6 17,60 56 32 family

Both spacetimes are traced with the same camera (ZAMO at r = R_CAM M, r = sigma x + M in each), the same screen and
the same band finder. Per case: results/shell_bands_chi<chi>_i<inc>_<Ns>_<Ny>.pkl (edges vs phi for both) and a line
block in results/shell_bands.txt. The solution used is the stored row closest to the requested chi (its chi is
reported and used for Kerr).
"""
import os, sys, time, pickle, warnings, numpy as np; warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from shell_metric import GridExterior, load_rows
import kerr
from bands import Classifier, find_bands, projected, resample_periodic

R_CAM = 1000.0; NPHI = 72; NB = 3; TOL = 1e-9


def rho_max_for(incd):
    """outer limit of the band search: the n = 1 outer edge moves outward with inclination (> 12 M at 80 deg)"""
    return 9.0 if incd < 45 else (12.0 if incd < 75 else 15.0)


def ngrid_for(rho_max):
    """coarse-scan points, keeping the spacing of 96 points over 12 M (0.125 M)"""
    return int(round(96 * max(rho_max, 12.0) / 12.0))
OUT = os.path.join(HERE, 'results'); os.makedirs(OUT, exist_ok=True)


def curve_stats(phi, r):
    """mean radius, mean projected diameter, centroid (horizontal offset, vertical offset) of a closed polar curve"""
    if not np.all(np.isfinite(r)):
        return dict(mean_r=np.nan, mean_d=np.nan, cx=np.nan, cy=np.nan)
    mean_r = float(np.mean(r)); phi, r = resample_periodic(phi, r)
    a, b = r * np.cos(phi), r * np.sin(phi)
    vp, d, c = projected(a, b)
    return dict(mean_r=mean_r, mean_d=float(np.mean(d)), cx=float(c[0]), cy=float(c[len(vp) // 2]),
                dmin=float(d.min()), dmax=float(d.max()))


def table(res, ts=np.nan, tk=np.nan):
    """the text block for one result dict (as stored in the pkl files)"""
    shell, kr, phi = res['shell'], res['kerr'], res['phi']; chi_s, kind, Ns, Ny = res['chi'], res['kind'], res['Ns'], res['Ny']
    incd = res['inc']; rho_max = res.get('rho_max', rho_max_for(incd))
    L = [f"\n=== black shell chi = {chi_s:.5f} ({kind} {Ns}x{Ny}, |mut A-B| = {res['mut_check']['path_AB']:.1e}) vs Kerr, "
         f"i = {incd:g} deg, camera r = {R_CAM:g} M" + (f"; {ts:.0f} s + {tk:.0f} s" if np.isfinite(ts) else "") + " ===",
         f"{'curve':14s} {'shell <r>':>10s} {'Kerr <r>':>10s} {'max|dr|':>9s} {'<dr>/<r>':>10s} "
         f"{'d shell':>9s} {'d Kerr':>9s} {'dd/d':>9s} {'cx shell':>9s} {'cx Kerr':>9s}"]
    curves = [('critical', shell['rho_c'], kr['rho_c'])]
    for n in range(NB):
        curves += [(f'n={n} inner', shell['inner'][n], kr['inner'][n]), (f'n={n} outer', shell['outer'][n], kr['outer'][n])]
    for name, rs, rk in curves:
        if not (np.isfinite(rs).any() and np.isfinite(rk).any()):
            L.append(f"{name:14s} (not defined in rho <= {rho_max:g})"); continue
        both = np.isfinite(rs) & np.isfinite(rk); S, K = curve_stats(phi, rs), curve_stats(phi, rk)
        L.append(f"{name:14s} {np.nanmean(rs):10.5f} {np.nanmean(rk):10.5f} {np.max(np.abs(rs - rk)[both]):9.2e} "
                 f"{np.mean((rs - rk)[both]) / np.mean(rk[both]):10.2e} {S['mean_d']:9.5f} {K['mean_d']:9.5f} "
                 f"{(S['mean_d'] - K['mean_d']) / K['mean_d'] if np.isfinite(S['mean_d'] + K['mean_d']) else np.nan:9.2e} "
                 f"{S['cx']:9.5f} {K['cx']:9.5f}")
    for n in (1, 2):
        ws = shell['outer'][n] - shell['inner'][n]; wk = kr['outer'][n] - kr['inner'][n]
        L.append(f"band n={n} width: shell {np.nanmean(ws):.5f}, Kerr {np.nanmean(wk):.5f} (mean over phi), "
                 f"ratio {np.nanmean(ws) / np.nanmean(wk):.4f}")
    for name, R in (('shell', shell), ('Kerr', kr)):
        if 'limb' in R and np.any(R['limb']):
            pl = np.degrees(phi[R['limb']])
            L.append(f"{name}: critical curve limb-bounded (no photon ring) at {int(np.sum(R['limb']))}/{len(phi)} "
                     f"angles, phi = {pl.min():.0f}-{pl.max():.0f} deg, crossings just outside N_out = "
                     f"{int(R['N_out'][R['limb']].min())}-{int(R['N_out'][R['limb']].max())}; "
                     f"inner edges set to rho_c there: " + ', '.join(f"n={n}: {int(np.sum(f))}"
                     for n, f in enumerate(R['limb_inner']) if np.any(f)))
    return '\n'.join(L)


def run(chi, incd, Ns=56, Ny=32, kind='family'):
    rows = load_rows(kind, Ns, Ny); chis = np.array([r['chi'] for r in rows]); row = rows[int(np.argmin(abs(chis - chi)))]
    chi_s = float(row['chi']); inc = np.radians(incd)
    phi = np.linspace(0, 2 * np.pi, NPHI, endpoint=False) + 1e-3
    rho_max = rho_max_for(incd); ng = ngrid_for(rho_max)
    ge = GridExterior.from_row(row, Ns, Ny)
    t = time.time()
    shell = find_bands(Classifier(ge.spacetime(), R_CAM, inc, chunk=128), phi, rho_max, n_bands=NB, ngrid=ng, tol=TOL, verbose=False)
    ts = time.time() - t; t = time.time()
    kr = find_bands(Classifier(kerr.spacetime(chi_s), R_CAM, inc, chunk=128), phi, rho_max, n_bands=NB, ngrid=ng, tol=TOL, verbose=False)
    tk = time.time() - t
    res = dict(chi=chi_s, inc=incd, Ns=Ns, Ny=Ny, kind=kind, rho_max=rho_max, M_sigma=ge.M, mut_check=ge.check, r_cam=R_CAM,
               phi=phi, shell=shell, kerr=kr)
    pickle.dump(res, open(os.path.join(OUT, f'shell_bands_chi{chi:g}_i{incd:g}_{Ns}_{Ny}.pkl'), 'wb'))
    s = table(res, ts, tk); print(s, flush=True)
    open(os.path.join(OUT, 'shell_bands.txt'), 'a').write(s + '\n')
    return res


if __name__ == '__main__':
    chis = [float(v) for v in sys.argv[1].split(',')]; incs = [float(v) for v in sys.argv[2].split(',')]
    Ns = int(sys.argv[3]) if len(sys.argv) > 3 else 56; Ny = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    kind = sys.argv[5] if len(sys.argv) > 5 else 'family'
    for c in chis:
        for i in incs:
            run(c, i, Ns, Ny, kind)
