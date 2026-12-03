"""Causality / regularity scan of one thermal (tidal-AdS) black-shell row; thermal analog of
nonperturbative/checks/check_causality.py (exterior part copied; shell part adapted to the tidal bubble).
    python3 check_causality_thermal.py <pkl> <chi_target>      -> one JSON line
<pkl>: results/thermal_combined.pkl (rows with U_thermal + grid), a limit_thermal_<Ns>_<Ny>_<Nu>.pkl or a
limit_fine_<Ns>_<Ny>_<Nu>_K<K>.pkl (ThermalShell layout). The row closest to chi_target is used.
Exterior (dense grid from the shell to s = 0.01, y to 1 - 1e-4): Lorentzian, finite, g_phiphi/rho^2 >= 1 and g^tt = -1/N^2 < 0
(no closed timelike curves, t a time function), min N (no horizon), ergoregion points, Kretschmann, vacuum residual
|Ric|/sqrt|K| in the ZAMO frame, axis regularity of mut (south axis, path A vs B).
Shell, changed for the tidal bubble: lapse N = At R e^T (pure AdS: At R); exterior frame dragging on the shell omega = Om + W(y)
(pure AdS: Om); the gas worldline d/dt + Omega_L d/dphi timelike, from the induced metric at the interior nodes
(the pure-AdS check used the gluing rate Om instead of Omega_L)."""
import os, sys, json, pickle, re
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, '..', '..')
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, 'raytracing')); sys.path.insert(0, os.path.join(REPO, 'nonperturbative'))
import numpy as np, jax, jax.numpy as jnp
from system_thermal import ThermalShell            # sets sys.path for the production modules and enables x64
from shell_metric import GridExterior, cheb_T
import curvature, exterior

path, chi_t = sys.argv[1], float(sys.argv[2])
rows = pickle.load(open(path, 'rb'))
m = re.search(r'limit_(?:thermal|fine)_(\d+)_(\d+)_(\d+)(?:_K(\d+))?\.pkl', os.path.basename(path))
if m: rows = rows[2:] if 'limit_thermal' in path else rows
row = min(rows, key=lambda r: abs(r['chi'] - chi_t))
if 'U_thermal' in row:
    Ns, Ny, Nu = row['grid']; K = None; U = row['U_thermal']
else:
    Ns, Ny, Nu = (int(v) for v in m.groups()[:3]); K = int(m.group(4)) if m.group(4) else None; U = row['U']
sh = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, K=K, matter='thermal', mode='N'); sh.set_beta(row['beta'])
d = sh.unpack(jnp.array(U)); At, Om, B = (float(v) for v in d['c'])
ge = GridExterior(d['nu'], d['om'], d['X'], row['beta'], row['M'], chi=row['chi'])
M = row['M']

# ---- exterior (as check_causality.py)
s = np.concatenate([np.linspace(1.0, 0.9, 25), np.geomspace(0.9, 0.01, 50)[1:]])
y = np.concatenate([np.linspace(0.0, 0.98, 50), 1 - np.geomspace(0.02, 1e-4, 8)[1:]])
S, Yg = np.meshgrid(s, y, indexing='ij')
Xy = np.array(cheb_T(jnp.array(y), Ny).T @ ge.CX)
xg = (Xy[None, :] / S)
pts = jnp.array(np.stack([np.zeros(xg.size), xg.ravel() * (1 + 1e-12), Yg.ravel(), np.zeros(xg.size)], 1))
fields = jax.jit(jax.vmap(lambda p: ge.fields(p[1], p[2])))
nu, om, mut, _ = (np.array(v).reshape(xg.shape) for v in fields(pts))
g = np.array(jax.jit(jax.vmap(ge.metric))(pts))
finite = bool(np.all(np.isfinite(g)))
ev = np.linalg.eigvalsh(g)
sig_ok = bool(np.all(ev[:, 0] < 0) and np.all(ev[:, 1] > 0))
rho2 = (xg**2 - 1) * (1 - Yg**2)
gpp = g[:, 3, 3].reshape(xg.shape); gtt = g[:, 0, 0].reshape(xg.shape)
det_tphi = (g[:, 0, 0] * g[:, 3, 3] - g[:, 0, 3]**2).reshape(xg.shape)
sub = pts.reshape(xg.shape + (4,))[::3, ::3].reshape(-1, 4)
vr = jax.jit(jax.vmap(lambda p: curvature.vacuum_residual(ge.spacetime(), p)))
res, Kr = (np.array(v) for v in vr(sub))
ric = res * np.sqrt(np.abs(Kr))

# ---- shell, tidal bubble
yv = np.array(sh.y); R = np.array(d['R']); Xs = np.array(d['X']); T = np.array(d['T']); W = np.array(d['W'])
psh = jnp.array(np.stack([np.zeros_like(yv), Xs * (1 + 1e-12), yv, np.zeros_like(yv)], 1))
nus, oms, _, _ = (np.array(v) for v in fields(psh))
Nsh = np.exp(nus)
_, _, e0, _ = exterior.field_equations(sh, d['nu'], d['om'], d['X']); _, _, eaux = exterior.shell_quantities(sh, e0, d['X'])
_, _, _, _, loc = sh.reference(d, B, Om)
hE = np.array(sh.full_K(d, e0, eaux, loc, B, Om)[0])
OL = float(d['cc'][1])
gas_norm = hE[:, 0, 0] + 2 * OL * hE[:, 0, 2] + OL**2 * hE[:, 2, 2]          # g(u, u) of d/dt + Omega_L d/dphi, exterior chart
out = dict(file=os.path.basename(path), grid=[Ns, Ny, Nu, sh.K], chi=float(row['chi']), M=float(M), N_eq=float(row['N_eq']),
           Xmin=float(Xs.min()), finite=finite, lorentzian=sig_ok,
           min_gpp_over_rho2=float((gpp / rho2).min()), max_gtt_inv=float((-np.exp(-2 * nu)).max()),
           min_N=float(np.exp(nu).min()), ergo_points=int((gtt > 0).sum()), ergo_frac=float((gtt > 0).mean()),
           max_det_tphi_plus_rho2=float(np.abs(det_tphi + rho2).max()),
           K_M4_max=float(np.abs(Kr).max() * M**4), K_finite=bool(np.all(np.isfinite(Kr))),
           vac_res_max=float(res.max()), ric_over_sqrtKmax=float(ric.max() / np.sqrt(np.abs(Kr).max())),
           mut_pathAB=ge.check['path_AB'], mut_south_axis=ge.check['south_axis'],
           shell_lapse_vs_ARexpT=float(np.abs(Nsh - At * R * np.exp(T)).max() / Nsh.min()),
           shell_omega_vs_Om_plus_W=float(np.abs(oms - Om - W).max() / abs(Om)) if Om else 0.0,
           shell_omega_vs_Om=float(np.abs(oms - Om).max() / abs(Om)) if Om else 0.0,
           gas_norm_max_over_N2=float(np.max(gas_norm / Nsh[1:Ny]**2)), Omega_L_M=OL * float(M), Om_M=Om * float(M))
print(json.dumps(out))
