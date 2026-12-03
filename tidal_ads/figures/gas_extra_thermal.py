"""ART EXTRAS ONLY (copy of gas_data_thermal.py): the fig:gassphere extras (shape, speeds, Tolman profile, tide) for the spins
given on the command line, e.g. `python3 gas_extra_thermal.py 0.7`, written to data/gas_thermal_art_<chi>.pkl; used by
make_blackshell_art_thermal.py. Does not touch data/gas_thermal.pkl.

Original: Data for the thermal-family versions of paper Figs. fig:gassphere and fig:gasspin (traceless matter on the shell).
Adapted copy of docs/figures/shared/gas_profiles.py + stress/gas_vs_spin.py for the thermal (tidal-AdS bubble) family.
    source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/figures/gas_data_thermal.py
Rows: tidal_ads/nonpert/results/family_thermal_56_32_25.pkl (all 80, chi = 0.02 ... 0.95). For each row, at the interior
y nodes, from ThermalShell.full_K (exterior hE, KE; reference hR, KR):
    S_gas^a_b = -(hE^-1 (KE - KR))/8pi                      (the traceless matter, as thermal_stress.py)
    S_ref^a_b = -(K_ref^a_b - delta^a_b tr K_ref)/8pi,   K_ref^a_b = hR^-1 KR   (brane correction, as stress/shell_stress.py)
    total = S_gas + S_ref.
Landau decomposition (eps, p_y, p_phi, Omega_L) as thermal_stress.py. NEC: min over unit null l = e_t + n (n unit spacelike
in the (y, phi) plane, 721 angles) of S_ab l^a l^b (lowered with hE), times M; e_t is the unit vector along
d_t - Om d_phi (exterior chart, solver orientation), Om = the rigid constant c[1]: the same frame as production
(stress/gas_vs_spin.py), where it is the static frame of the brane. Variant 'bub': e_t along d_t - (Om + W(y)) d_phi, the local
static frame of the tidal bubble (the shell's own, differentially rotating frame in the thermal family). The SIGN of
min S_ll (the NEC) does not depend on the frame; its magnitude does (null vectors are normalised in that frame).
For the three spins of fig:gassphere (0.3, 0.9, 0.95), in addition: speed of the rest frame relative to both frames, Unruh
temperature T M = |a| M / 2pi of the matter worldline d_t + Omega_L d_phi (exterior 4-metric from
raytracing/shell_metric.GridExterior on the production-layout copy prodlayout_thermal_56_32.pkl, exact exterior), the Tolman
temperature profile T_tol / T_tol(pole) = (eps / eps_pole)^{1/3} (2D radiation, eps ~ T^3), and the shell shape X(y).
Writes tidal_ads/figures/data/gas_thermal.pkl; with arguments Ns Ny Nu (e.g. 48 28 21, resolution check: stress and NEC
only) data/gas_thermal_<Ns>_<Ny>_<Nu>.pkl.
With the argument `combined`: rows of tidal_ads/nonpert/results/thermal_combined.pkl (chi = 0.02..0.988, 96 rows), each on
its own grid row['grid'] = (Ns, Ny, Nu) (56x32x25 to 0.95; extremal continuations at 72x48x31, 64x40x29, 48x28x21 above):
the stress is rebuilt exactly as above with ThermalShell(*row['grid']) and row['U_thermal'] (one ThermalShell per grid);
the fig:gassphere extras use GridExterior.from_row(row, Ns, Ny) on row['U'] (production layout of that grid).
Writes data/gas_thermal_combined.pkl."""
import os, sys, pickle, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); TA = os.path.abspath(os.path.join(HERE, '..')); REPO = os.path.abspath(os.path.join(TA, '..'))
sys.path.insert(0, os.path.join(TA, 'nonpert')); sys.path.insert(0, os.path.join(REPO, 'raytracing'))
import numpy as np, jax, jax.numpy as jnp
from system_thermal import ThermalShell
import exterior
from shell_metric import GridExterior

ART = [float(a) for a in sys.argv[1:]]; sys.argv = sys.argv[:1]
COMBINED = False
RES = os.path.join(TA, 'nonpert', 'results')
if COMBINED:
    REF = True
    prod = sorted(pickle.load(open(os.path.join(RES, 'thermal_combined.pkl'), 'rb')), key=lambda r: r['chi'])
    rows = [dict(r, U=r['U_thermal']) for r in prod]           # ThermalShell vector for the stress; r['U'] (production) for the exterior
else:
    Ns, Ny, Nu = (int(v) for v in sys.argv[1:4]) if len(sys.argv) > 3 else (56, 32, 25)
    REF = (Ns, Ny, Nu) == (56, 32, 25)   # other resolutions: stress and NEC only (resolution check), no exterior extras
    rows = pickle.load(open(os.path.join(RES, f'family_thermal_{Ns}_{Ny}_{Nu}.pkl'), 'rb'))
    prod = pickle.load(open(os.path.join(RES, f'prodlayout_thermal_{Ns}_{Ny}.pkl'), 'rb')) if REF else rows
    for r in rows: r['grid'] = (Ns, Ny, Nu)
    for r in prod: r['grid'] = (Ns, Ny, Nu)
_SH = {}


def shell_for(g, K=None):   # K = the row's number of tide modes (26 Nov fix: the 80x112x71 rows have K = 34, not Ny/4 = 28)
    if (g, K) not in _SH: _SH[(g, K)] = ThermalShell(Ns=g[0], Ny=g[1], Nu=g[2], matter='thermal', K=K)
    return _SH[(g, K)]
SPH = tuple(ART)
_keep = [i for i, r in enumerate(rows) if any(abs(r['chi'] - c) < 1e-6 for c in SPH)]
rows = [rows[i] for i in _keep]; prod = [prod[i] for i in _keep]
al = np.linspace(0, 2 * np.pi, 721)


def landau(S, h):
    eps, pph, Oml, ok = [], [], [], []
    for j in range(len(S)):
        blk = S[j][np.ix_([0, 2], [0, 2])]; w, V = np.linalg.eig(blk); h2 = h[j][np.ix_([0, 2], [0, 2])]
        real = np.all(np.abs(w.imag) < 1e-12 * np.max(np.abs(w))); w = w.real; V = V.real
        nrm = np.einsum('ak,ab,bk->k', V, h2, V); k = int(np.argmin(nrm))
        ok.append(bool(real and nrm[k] < 0)); eps.append(-w[k]); pph.append(w[1 - k]); Oml.append(V[1, k] / V[0, k])
    return np.array(eps), np.array(pph), np.array(Oml), np.array(ok)


def nec(S, h, Omf):
    """min over unit null l = e_t + n of S_ll at each node; e_t along d_t - Omf d_phi (Omf per node)"""
    out = []
    for j in range(len(S)):
        T = h[j] @ S[j]
        et = np.array([1.0, 0, -Omf[j]]); et /= np.sqrt(-(et @ h[j] @ et))
        ey = np.array([0, 1.0, 0]) / np.sqrt(h[j][1, 1])
        ep = np.array([0, 0, 1.0]) - (h[j][2] @ et) * (-et)                  # unit phi direction orthogonal to e_t
        ep /= np.sqrt(ep @ h[j] @ ep)
        k = et[None] + np.cos(al)[:, None] * ey[None] + np.sin(al)[:, None] * ep[None]
        out.append(np.min(np.einsum('ka,ab,kb->k', k, T, k)))
    return np.array(out)


def speed(h, Oml, Omf):
    """speed of the frame d_t + Oml d_phi relative to d_t - Omf d_phi, signed (+ along the matter's sense of rotation later)"""
    v = []
    for j in range(len(h)):
        u = np.array([1.0, 0, Oml[j]]); u /= np.sqrt(-(u @ h[j] @ u))
        et = np.array([1.0, 0, -Omf[j]]); et /= np.sqrt(-(et @ h[j] @ et)); gam = -(u @ h[j] @ et)
        ep = np.array([0, 0, 1.0]) / np.sqrt(h[j][2, 2])
        v.append(np.sign(u @ h[j] @ ep) * np.sqrt(max(1 - 1 / gam**2, 0)))
    return np.array(v)


OUT = []
for r, rp in zip(rows, prod):
    assert abs(r['chi'] - rp['chi']) < 1e-12
    Ns, Ny, Nu = (int(v) for v in r['grid']); sh = shell_for((Ns, Ny, Nu), r.get('K'))
    sh.set_beta(r['beta']); U = jnp.array(r['U']); d = sh.unpack(U); At, Om, B = (float(v) for v in d['c'])
    _, _, e0, _ = exterior.field_equations(sh, d['nu'], d['om'], d['X'])
    hEs, KEs, eaux = exterior.shell_quantities(sh, e0, d['X'])
    _, _, _, _, loc = sh.reference(d, B, Om)
    hE, KE, hR, KR = (np.array(v) for v in sh.full_K(d, e0, eaux, loc, B, Om))
    KEm = np.einsum('jac,jcb->jab', np.linalg.inv(hE), KE); KRm = np.einsum('jac,jcb->jab', np.linalg.inv(hR), KR)
    I3 = np.eye(3)[None]; tr = lambda K: np.trace(K, axis1=1, axis2=2)
    Sg = -(KEm - KRm) / (8 * np.pi)
    Sr = -(KRm - I3 * tr(KRm)[:, None, None]) / (8 * np.pi)
    M = float(r['M']); J = np.arange(1, Ny); y = np.array(sh.y)[J]; W = np.array(d['W'])[J]
    eps, pph, Oml, ok = landau(Sg, hE); py = Sg[:, 1, 1]
    rec = dict(chi=float(r['chi']), M=M, Om=Om, y=y, W=W, T=np.array(d['T'])[J], eps=eps * M, p_y=py * M, p_phi=pph * M,
               Omega_L=Oml, typeI=ok, grid=(Ns, Ny, Nu), dh_rel=float(np.max(np.abs(hE - hR)) / np.max(np.abs(hE))))
    for fr, Omf in (('rig', Om + 0 * y), ('bub', Om + W)):
        for nm, S_ in (('gas', Sg), ('ref', Sr), ('total', Sg + Sr)):
            n = nec(S_, hE, Omf) * M; rec[f'nec_{nm}_{fr}'] = n
    if REF and any(abs(r['chi'] - c) < 1e-6 for c in SPH):
        ge = GridExterior.from_row(rp, Ns, Ny)
        def ln_norm(xy, Ow):
            X = jnp.array([0.0, xy[0], xy[1], 0.0]); G = ge.metric(X); xi = jnp.array([1.0, 0, 0, Ow])
            return 0.5 * jnp.log(-(xi @ G @ xi))
        grad = jax.jit(jax.grad(ln_norm)); gm = jax.jit(ge.metric)
        Tu, Xs = [], []
        for j, yy in enumerate(y):
            x0 = float(ge.shell_x(jnp.array(yy))); a = np.asarray(grad(jnp.array([x0, yy]), -Oml[j]))
            Gi = np.linalg.inv(np.asarray(gm(jnp.array([0.0, x0, yy, 0.0]))))
            Tu.append(np.sqrt(a[0]**2 * Gi[1, 1] + a[1]**2 * Gi[2, 2] + 2 * a[0] * a[1] * Gi[1, 2]) * M / (2 * np.pi)); Xs.append(x0)
        v_rig, v_bub = speed(hE, Oml, Om + 0 * y), speed(hE, Oml, Om + W)
        sg = np.sign(np.median(v_rig))
        jp = int(np.argmax(np.abs(y)))
        rec.update(T_unruh=np.array(Tu), Xshell=np.array(Xs), v_rig=v_rig * sg, v_bub=v_bub * sg,
                   T_tolman_rel=(eps / eps[jp])**(1 / 3), ge_M=float(ge.M) if hasattr(ge, 'M') else M)
    OUT.append(rec)
    je = int(np.argmin(np.abs(y)))
    print(f"{Ns}x{Ny}x{Nu} chi={rec['chi']:.4f} p_y/eps={py[je]/eps[je]:.6f} p_phi/eps={pph[je]/eps[je]:.6f} typeI={ok.all()} "
          f"NEC min (rigid) gas {rec['nec_gas_rig'].min():+.5f} ref {rec['nec_ref_rig'].min():+.5f} total {rec['nec_total_rig'].min():+.5f}"
          f" | (bubble) total {rec['nec_total_bub'].min():+.5f}  |dh|={rec['dh_rel']:.1e}"
          + (f"  v max {np.max(np.abs(rec['v_rig'])):.4f}/{np.max(np.abs(rec['v_bub'])):.4f} T eq {rec['T_unruh'][je]:.4f} pole {rec['T_unruh'][0]:.4f}" if 'T_unruh' in rec else ''),
          flush=True)
for rec in OUT: pickle.dump([rec], open(os.path.join(HERE, 'data', f"gas_thermal_art_{rec['chi']:.2f}.pkl"), 'wb'))
