"""Thermal family toward the extremal limit: continuation in ln N_eq (lapse on the shell's equator) from the last row of the
chi family, as the production nonperturbative/continuation.lapse_stage (copied here: that one hard-codes BlackShell).
    python3 run_limit_thermal.py Ns Ny Nu [N_end=0.01] [tmax_s=14400]
In ThermalShell the tide is gauged to T(equator) = 0, so the continuation parameter At R(equator) IS the true equatorial lapse;
the polar lapse used by the branch guards carries e^{T(pole)}. Every step also records the matter diagnostics (anisotropy, Tolman
and rigidity flatness, min NEC of matter and total) so that the approach to the limit can be judged.
Writes results/limit_thermal_<Ns>_<Ny>_<Nu>.{pkl,txt} (rows appended at every accepted step; resumable from the pkl)."""
import os, sys, time, pickle, functools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, jax.numpy as jnp
from system_thermal import ThermalShell
from newton import refit_basis, update_beta
import observables as ob
import exterior

Ns, Ny, Nu = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
N_end = float(sys.argv[4]) if len(sys.argv) > 4 else 0.01
tmax = float(sys.argv[5]) if len(sys.argv) > 5 else 14400
tag = f"{Ns}_{Ny}_{Nu}"
RES = os.path.join(HERE, 'results'); out_pkl = os.path.join(RES, f'limit_thermal_{tag}.pkl'); out_txt = os.path.join(RES, f'limit_thermal_{tag}.txt')
log = lambda m: print(m, flush=True)


def invariants(sh, U):
    r = ob.invariants(sh, U); d = sh.unpack(U); T = np.array(d['T'])
    r['N_eq'] *= float(np.exp(T[sh.jeq])); r['N_pole'] *= float(np.exp(T[0]))
    return r


def matter(sh, U):
    """anisotropy, flatness of Tolman and Omega_L, min null energy (matter, total) over the interior nodes"""
    d = sh.unpack(U); At, Om, B = d['c']
    _, _, e0, _ = exterior.field_equations(sh, d['nu'], d['om'], d['X']); _, _, eaux = exterior.shell_quantities(sh, e0, d['X'])
    _, _, _, _, loc = sh.reference(d, B, Om)
    hE, KE, hR, KR = (np.array(v) for v in sh.full_K(d, e0, eaux, loc, B, Om))
    hi = np.linalg.inv(hE); Sg = -np.einsum('jac,jcb->jab', hi, KE - KR) / (8 * np.pi)
    Kr = np.einsum('jac,jcb->jab', hi, KR); Sr = -(Kr - np.trace(Kr, axis1=1, axis2=2)[:, None, None] * np.eye(3)) / (8 * np.pi)
    an, th, oml, nec_m, nec_t = [], [], [], [], []
    for j in range(Sg.shape[0]):
        blk = Sg[j][np.ix_([0, 2], [0, 2])]; w, V = np.linalg.eig(blk); w = w.real; V = V.real
        h2 = hE[j][np.ix_([0, 2], [0, 2])]; nrm = np.einsum('ak,ab,bk->k', V, h2, V); k = int(np.argmin(nrm))
        eps, pph, Ol = -w[k], w[1 - k], V[1, k] / V[0, k]; py = Sg[j, 1, 1]
        xi2 = -(hE[j, 0, 0] + 2 * Ol * hE[j, 0, 2] + Ol**2 * hE[j, 2, 2])
        an.append(abs(py - pph) / eps); th.append(eps**(1 / 3) * np.sqrt(xi2)); oml.append(Ol)
        # null energy in the matter rest frame along e_y and e_phi (min over directions for a diagonal rest-frame tensor)
        nec_m.append(eps + min(py, pph))
        # total = gas + brane correction, minimised over null directions in the same frame (sampled)
        u = V[:, k] / np.sqrt(-nrm[k]); uf = np.array([u[0], 0, u[1]])
        hj = hE[j]; St = Sg[j] + Sr[j]; Sl = hj @ St
        # spatial orthonormal basis orthogonal to u: e_y and e_phi'
        ey = np.array([0, 1 / np.sqrt(hj[1, 1]), 0])
        v = np.array([0, 0, 1.0]); v = v + (uf @ hj @ v) * uf; ep = v / np.sqrt(v @ hj @ v)
        best = min(((uf + np.cos(a) * ey + np.sin(a) * ep) @ Sl @ (uf + np.cos(a) * ey + np.sin(a) * ep)) for a in np.linspace(0, np.pi, 73))
        nec_t.append(best)
    th = np.array(th); oml = np.array(oml)
    return dict(aniso=float(np.max(an)), tolman_flat=float(np.ptp(th) / np.mean(th)), OmL_flat=float(np.ptp(oml) / np.mean(np.abs(oml))),
                nec_matter=float(np.min(nec_m)), nec_total=float(np.min(nec_t)))


start = pickle.load(open(os.path.join(RES, f'family_thermal_{tag}.pkl'), 'rb'))
rows = pickle.load(open(out_pkl, 'rb')) if os.path.exists(out_pkl) else [start[-2], start[-1]]
sh = ThermalShell(Ns=Ns, Ny=Ny, Nu=Nu, matter='thermal', mode='N')
b = rows[-1]['beta']; sh.set_beta(b); apair = jnp.array(rows[-1]['a']); U = jnp.array(rows[-1]['U'])
lnN = float(np.log(rows[-1]['N_eq'])); Uprev = jnp.array(rows[-2]['U'])
hp = float(np.log(rows[-2]['N_eq']) - lnN) if rows[-2]['N_eq'] != rows[-1]['N_eq'] else 0.03
slope = (rows[-1]['chi'] - rows[-2]['chi']) / hp if hp > 0 else None
h = 0.03; hmax = 0.05; t0 = time.time(); status = 'done'
log(f"start: chi={rows[-1]['chi']:.5f} N_eq={rows[-1]['N_eq']:.5f} beta={b:.2f}")
while np.exp(lnN) > N_end:
    if time.time() - t0 > tmax: status = 'time limit'; break
    U, Uprev, apair = refit_basis(sh, U, Uprev, apair)
    U, b, moved = update_beta(sh, U, apair, b, float(np.exp(lnN)), ob.mass(sh, U))
    if moved: Uprev = None
    L = lnN - h; Up = U if Uprev is None else U + (U - Uprev) * (h / hp)
    Un, ok = sh.newton(Up, (float(np.exp(L)), apair, b), maxit=25)
    if ok:
        r0, r1 = invariants(sh, U), invariants(sh, Un)
        rN = (r1['N_pole'] - r0['N_pole']) / (r1['N_eq'] - r0['N_eq']); dc = r1['chi'] - r0['chi']
        if not (0.2 < rN < 5.0) or dc < -3e-4: ok = False
        elif slope is not None and abs(dc - slope * h) > 2.0 * abs(slope * h) + 3e-4: ok = False
    if not ok or not bool(jnp.all(jnp.isfinite(Un))):
        h /= 2
        if h < 1e-4: status = f'stalled at N_eq={np.exp(lnN):.5f}'; break
        continue
    c_old = r0['chi']; Uprev, U, hp, lnN = U, Un, h, L
    r = dict(r1); r.update(param=float(np.exp(L)), beta=b, a=np.array(apair), U=np.array(U)); r.update(matter(sh, U))
    d = sh.unpack(U); r['tm'] = np.array(d['tm']); r['C'], r['OL'] = (float(v) for v in d['cc'])
    rows.append(r); slope = (r['chi'] - c_old) / hp
    pickle.dump(rows, open(out_pkl, 'wb'))
    log(f"N_eq={r['N_eq']:.5f} chi={r['chi']:.6f} dchi_ax={r['chi_axis']-r['chi']:+.0e} N_pole={r['N_pole']:.5f} "
        f"M2r={r['M2_ratio']:.5f} J3r={r['J3_ratio']:.5f} M4r={r['M4_ratio']:.4f} aniso={r['aniso']:.1e} "
        f"NECm={r['nec_matter']*r['M']:+.4f} NECtot={r['nec_total']*r['M']:+.4f} M/sig={r['M']:.2f} beta={b:.2f} h={h:.3f} "
        f"({time.time()-t0:.0f}s)")
    h = min(h * 1.3, hmax)
log(status)
keys = ['chi', 'N_eq', 'N_pole', 'M2_ratio', 'J3_ratio', 'M4_ratio', 'chi_axis', 'Ceq', 'Cpol', 'Area', 'smarr', 'M', 'aniso',
        'tolman_flat', 'OmL_flat', 'nec_matter', 'nec_total', 'C', 'OL']
with open(out_txt, 'w') as fh:
    fh.write(' '.join(keys) + '\n')
    for r in rows[2:]: fh.write(' '.join(f"{float(r[k]):.10g}" for k in keys) + '\n')
log(f'wrote {out_txt}')
