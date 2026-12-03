"""Continuation along the black-shell family.
  chi_stage    natural continuation in chi = J/M^2 from the static solution (reliable to chi ~ 0.95)
  lapse_stage  continuation in ln N_eq (lapse on the shell's equator) toward the extremal limit, with branch guards
Both adapt the tidal basis (refit_basis) and the radial map (update_beta) between steps and checkpoint every step."""
import numpy as np, jax.numpy as jnp, pickle, time, os
from system import BlackShell
from newton import refit_basis, update_beta, beta_target
import observables as ob


def _row(sh, U, apair, b, p):
    sh.set_beta(b); r = ob.invariants(sh, U)
    r.update(param=float(p), beta=b, a=np.array(apair), U=np.array(U)); return r


def chi_stage(Ns, Ny, chi_end=0.95, record=None, checkpoint=None, tmax=1e9, log=print, cls=BlackShell):
    """continue in chi from 0 to chi_end; record: list of chi values at which to store full rows. Returns
    (sh, U, apair, beta, rows). Resumes from 'checkpoint' if present. cls: the system class (BlackShell, or e.g.
    system_cmc.CMCShell for formulation A)."""
    t0 = time.time(); sh = cls(Ns=Ns, Ny=Ny, mode='chi', beta=beta_target(1.0)); record = record or []
    if checkpoint and os.path.exists(checkpoint):
        st = pickle.load(open(checkpoint, 'rb')); U = jnp.array(st['U']); a = jnp.array(st['a']); c = st['c']; b = st['b']
        Uprev = None if st['Uprev'] is None else jnp.array(st['Uprev']); sp = st['sp']; step = st['step']; rows = st['rows']
        sh.set_beta(b); log(f"resuming chi stage at chi={c}")
    else:
        a = jnp.array([1.0, 1.6]); b = beta_target(1.0); sh.set_beta(b)
        U = sh.static_guess(); U, _ = sh.newton(U, (0.0, a, b)); c = 0.0; Uprev = None; sp = None; step = 0.05; rows = []
    targets = sorted(set([round(v, 6) for v in record] + [chi_end]))
    while c < chi_end - 1e-12:
        if time.time() - t0 > tmax: log("time limit in chi stage"); break
        U, Uprev, a = refit_basis(sh, U, Uprev, a)
        U, b, moved = update_beta(sh, U, a, b, c, ob.mass(sh, U))
        if moved: Uprev = None
        nxt = min(t for t in targets if t > c + 1e-12)
        stp = min(step if c < 0.85 else min(step, 0.01), nxt - c); ct = round(c + stp, 10)
        Up = U if Uprev is None else U + (U - Uprev) * ((ct - c) / sp)
        Un, ok = sh.newton(Up, (ct, a, b), maxit=25)
        if not ok:
            step = stp / 2
            if step < 1e-4: raise RuntimeError(f"chi stage failed at chi={ct}")
            continue
        Uprev, U, sp, c = U, Un, ct - c, ct; step = max(step, 0.01)
        if any(abs(c - t) < 1e-9 for t in record):
            rows.append(_row(sh, U, a, b, c)); r = rows[-1]
            log(f"chi={c:.4f} N_eq={r['N_eq']:.6f} M2r={r['M2_ratio']:.6f} J3r={r['J3_ratio']:.5f} M4r={r['M4_ratio']:.4f} "
                f"Ceq={r['Ceq']:.6f} ({time.time()-t0:.0f}s)")
        if checkpoint:
            pickle.dump(dict(U=np.array(U), Uprev=None if Uprev is None else np.array(Uprev), a=np.array(a), c=c, b=b,
                             sp=sp, step=step, rows=rows), open(checkpoint, 'wb'))
    return sh, U, a, b, rows


def lapse_stage(Ns, Ny, U, apair, b, N_end, rows, checkpoint=None, h0=0.03, hmax=0.05, tmax=1e9, log=print):
    """continue in ln N_eq from the state U toward N_end. Guards: polar lapse and shell shape must follow the
    equatorial lapse; chi must not jump; stop when the axis and Komar spins disagree persistently at large M."""
    t0 = time.time(); sh = BlackShell(Ns=Ns, Ny=Ny, mode='N'); sh.set_beta(b)
    lnN = float(np.log(rows[-1]['N_eq'] if rows else ob.invariants(sh, U)['N_eq']))
    Uprev = jnp.array(rows[-2]['U']) if len(rows) > 1 else None
    hp = float(np.log(rows[-2]['N_eq']) - lnN) if len(rows) > 1 else h0
    slope = (rows[-1]['chi'] - rows[-2]['chi']) / hp if len(rows) > 1 else None
    h = h0; bad = 0; status = "done"
    while np.exp(lnN) > N_end:
        if time.time() - t0 > tmax: status = "time limit"; break
        U, Uprev, apair = refit_basis(sh, U, Uprev, apair)
        U, b, moved = update_beta(sh, U, apair, b, float(np.exp(lnN)), ob.mass(sh, U))
        if moved: Uprev = None
        L = lnN - h; Up = U if Uprev is None else U + (U - Uprev) * (h / hp)
        Un, ok = sh.newton(Up, (float(np.exp(L)), apair, b), maxit=25)
        if ok:
            r0, r1 = ob.invariants(sh, U), ob.invariants(sh, Un)
            rN = (r1['N_pole'] - r0['N_pole']) / (r1['N_eq'] - r0['N_eq']); dS = abs(r1['S_ratio'] - r0['S_ratio']) / h
            dc = r1['chi'] - r0['chi']
            if not (0.5 < rN < 4.0 and dS < 1.0) or dc < -3e-4: ok = False
            elif slope is not None and abs(dc - slope * h) > 2.0 * abs(slope * h) + 3e-4: ok = False
        if not ok or not bool(jnp.all(jnp.isfinite(Un))):
            h /= 2
            if h < 1e-4: status = f"stalled at N_eq={np.exp(lnN):.5f}"; break
            continue
        c_old = r0['chi']; Uprev, U, hp, lnN = U, Un, h, L
        rows.append(_row(sh, U, apair, b, float(np.exp(L)))); r = rows[-1]; slope = (r['chi'] - c_old) / hp
        if checkpoint: pickle.dump(rows, open(checkpoint, 'wb'))
        log(f"N_eq={r['N_eq']:.5f} chi={r['chi']:.6f} dchi_ax={r['chi_axis']-r['chi']:+.0e} N_pole={r['N_pole']:.5f} "
            f"2OmJ/M={r['smarr']:.5f} M2r={r['M2_ratio']:.5f} J3r={r['J3_ratio']:.5f} M4r={r['M4_ratio']:.4f} "
            f"M/sig={r['M']:.2f} beta={b:.2f} h={h:.3f} ({time.time()-t0:.0f}s)")
        if r['M'] >= 6.0 and abs(r['chi_axis'] - r['chi']) > 2.5e-4:
            bad += 1
            if bad >= 6: status = f"RESOLUTION LIMIT at N_eq={r['N_eq']:.5f}"; break
        else: bad = 0
        h = min(h * 1.3, hmax)
    log(status); return rows, status
