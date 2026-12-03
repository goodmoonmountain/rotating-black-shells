"""Damped Newton iteration and the continuation helpers (tidal-basis refit, beta update, branch guards)."""
import numpy as np, jax.numpy as jnp


def newton(sh, U, par, tol=1e-11, maxit=20, floor=1e-6, verbose=False):
    """Damped Newton on sh._res. Converged if |F| < tol, or |F| below a round-off floor (floor * max(1,|U|)) and
    no longer decreasing. Returns (U, ok)."""
    nprev = np.inf
    fl = floor * max(1.0, float(jnp.max(jnp.abs(U))))
    for it in range(maxit):
        F = sh._res(U, par); nF = float(jnp.max(jnp.abs(F)))
        if verbose: print(f"   it {it}: |F|={nF:.2e}")
        if not np.isfinite(nF): return U, False
        if nF < tol or (it >= 2 and nF < fl and nF > 0.3 * nprev): return U, True
        nprev = nF
        dU = jnp.linalg.solve(sh._jac(U, par), F)
        lam = 1.0
        while True:
            Ut = U - lam * dU
            nt = float(jnp.max(jnp.abs(sh._res(Ut, par))))
            if (np.isfinite(nt) and nt < max(2.0 * nF, 10 * fl)) or lam < 1e-3: break
            lam *= 0.5
        U = Ut
    return U, nprev < fl


def beta_target(M, X1=1.25):
    """radial map parameter for mass M (units of sigma): beta = ln(2M/X1) + 0.5"""
    return float(max(0.5, np.log(2 * M / X1) + 0.5))


def refit_basis(sh, U, Uprev, apair):
    """re-adapt the tidal basis (focal length, normalisation) when it has drifted by more than 2%"""
    an = sh.focal_pair(U)
    if float(jnp.max(jnp.abs(an - apair) / jnp.abs(apair))) > 0.02:
        U, _ = sh.refit(U, apair, an)
        if Uprev is not None: Uprev, _ = sh.refit(Uprev, apair, an)
        apair = an
    return U, Uprev, apair


def update_beta(sh, U, apair, b, pval, mass):
    """move beta toward beta_target(M) in steps <= 0.05, re-solving at fixed parameter (nodal values carried over)"""
    target = beta_target(mass); moved = False
    while abs(target - b) > 0.03:
        bn = b + float(np.clip(target - b, -0.05, 0.05)); sh.set_beta(bn)
        Un, ok = newton(sh, U, (pval, apair, bn), maxit=25)
        if not ok: sh.set_beta(b); break
        U, b, moved = Un, bn, True
    return U, b, moved
