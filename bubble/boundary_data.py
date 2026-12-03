"""Boundary data for the nonlinear bubble: the conformal boundary of the AdS bubble on the thermal branch, as functions of the
round-sphere angle Theta of the bubble.
    python3 boundary_data.py [chi ...]      (default 0.3 0.7 0.9 0.95 0.9942)  -> results/boundary_chi<chi>.npz (+ .txt)

The shell solver (tidal_ads/nonpert/system_thermal.py) writes the AdS-side conformal class as
    h ~ -e^{2T} At^2 dt^2 + dTheta^2 + sin^2 Theta (dphi + (Om + W) dt)^2,    cos Theta = Y(y) = y + y (1 - y^2) DA(y),
with T, W = sum_k (tm_k, wm_k) [P_2k(y) - P_2k(0)] functions of the shell's GRID coordinate y, not of Theta. At and Om are
constants (a rescaling of t and a rigid rotation phi -> phi + Om t), which extend into the bulk as coordinate changes; we drop
them. The bubble therefore sees
    -e^{2T(Theta)} dt^2 + dTheta^2 + sin^2 Theta (dphi + W(Theta) dt)^2 .
We fit T and W as even Legendre series in cos Theta, sum_{k=0}^{L} c_k P_2k(cos Theta), on a dense y sample (T, W exact there;
DA by Chebyshev interpolation of its nodal values), and record the fit error. T(Theta = pi/2) = 0 (equator gauge) is kept.
Source rows: tidal_ads/nonpert/results/thermal_combined.pkl (chi <= 0.95 from the 56/32/25 family, above from the limit runs).
"""
import os, sys, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'tidal_ads', 'nonpert'))
sys.path.insert(0, os.path.join(HERE, '..', 'nonperturbative'))
import numpy as np, jax.numpy as jnp
from numpy.polynomial import legendre as NL, chebyshev as NC
from system_thermal import ThermalShell

L = int(os.environ.get('BUBBLE_L', 24))   # Legendre modes P_0 .. P_2L in cos Theta (env BUBBLE_L)
RES = os.path.join(HERE, 'results'); os.makedirs(RES, exist_ok=True)
SRC = os.environ.get('BUBBLE_SRC', 'thermal_combined.pkl')   # thermal_combined_fine.pkl: clean rows to 0.99897
rows = pickle.load(open(os.path.join(HERE, '..', 'tidal_ads', 'nonpert', 'results', SRC), 'rb'))
chis = [float(v) for v in sys.argv[1:]] or [0.3, 0.7, 0.9, 0.95, 0.9942]
shells = {}

def P(l, x): return NL.legval(x, [0] * l + [1])

for chi in chis:
    r = min(rows, key=lambda r: abs(r['chi'] - chi))
    g = tuple(r['grid'])
    K = r.get('K')                                    # the row's tide modes (26 Nov fix)
    if (g, K) not in shells: shells[(g, K)] = ThermalShell(Ns=g[0], Ny=g[1], Nu=g[2], matter='thermal', K=K)
    th = shells[(g, K)]; d = th.unpack(jnp.array(r['U_thermal']))
    y, DA = np.array(th.y), np.array(d['DA'])
    tm, wm = np.array(d['tm']), np.array(d['wm']); K = len(tm)
    assert np.allclose(np.array(d['T']), sum(tm[k - 1] * (P(2 * k, y) - P(2 * k, 0)) for k in range(1, K + 1)))
    cDA = NC.chebfit(y, DA, len(y) - 1)                       # exact interpolant through the Lobatto nodes
    yd = np.cos(np.linspace(0, np.pi / 2, 801))
    Yd = yd + yd * (1 - yd**2) * NC.chebval(yd, cDA)
    Td = sum(tm[k - 1] * (P(2 * k, yd) - P(2 * k, 0)) for k in range(1, K + 1))
    Wd = sum(wm[k - 1] * (P(2 * k, yd) - P(2 * k, 0)) for k in range(1, K + 1))
    assert np.all(np.diff(Yd) < 0), 'Y(y) not monotonic'
    V = np.stack([P(2 * k, Yd) for k in range(L + 1)], 1)
    cT = np.linalg.lstsq(V, Td, rcond=None)[0]; cW = np.linalg.lstsq(V, Wd, rcond=None)[0]
    eT, eW = np.max(np.abs(V @ cT - Td)), np.max(np.abs(V @ cW - Wd))
    tag = os.environ.get('BUBBLE_PREFIX', 'fine_' if 'fine' in SRC else '') + f"chi{r['chi']:.4f}"   # BUBBLE_PREFIX=best_ (26 Nov)
    np.savez(os.path.join(RES, f'boundary_{tag}.npz'), L=L, cT=cT, cW=cW, chi=r['chi'], grid=np.array(g), tm=tm, wm=wm,
             DAmax=np.max(np.abs(DA)), fit_err=np.array([eT, eW]))
    Tpole = sum(cT[k] * P(2 * k, 1.0) for k in range(L + 1)); Wp = sum(cW[k] * P(2 * k, 1.0) for k in range(L + 1))
    We = sum(cW[k] * P(2 * k, 0.0) for k in range(L + 1)); Te = sum(cT[k] * P(2 * k, 0.0) for k in range(L + 1))
    msg = (f"chi {r['chi']:.6f} grid {g}  max|DA| {np.max(np.abs(DA)):.3e}  T(pole) {Tpole:.6f}  T(eq) {Te:.1e}  "
           f"lapse ratio pole/eq e^T = {np.exp(Tpole - Te):.4f}  W(pole) {Wp:.3e} W(eq) {We:.3e}  fit err T {eT:.1e} W {eW:.1e}"
           f"  |cT_L| {abs(cT[-1]):.1e}")
    print(msg)
    open(os.path.join(RES, f'boundary_{tag}.txt'), 'w').write(msg + '\ncT ' + ' '.join(f'{v:.12e}' for v in cT)
                                                              + '\ncW ' + ' '.join(f'{v:.12e}' for v in cW) + '\n')
