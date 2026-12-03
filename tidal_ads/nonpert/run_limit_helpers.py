"""invariants() and matter() of run_limit_thermal.py (copied verbatim; that script runs on import)."""
import numpy as np
import observables as ob
import exterior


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


