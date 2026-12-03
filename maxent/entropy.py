"""Matter entropy and equilibrium diagnostics of a black shell with a tidal bubble (ThermalShell, matter 'fixed').
Shared by maxent.py and thermal_baseline.py."""
import numpy as np, jax.numpy as jnp
import exterior, observables as ob


def matter(fx, U):
    """rest-frame quantities of the traceless matter at the interior y nodes"""
    dd = fx.unpack(U)
    At, Om, B = dd['c']
    _, _, e0, nus = exterior.field_equations(fx, dd['nu'], dd['om'], dd['X']); _, _, eaux = exterior.shell_quantities(fx, e0, dd['X'])
    _, _, _, _, loc = fx.reference(dd, B, Om)
    hE, KE, hR, KR = fx.full_K(dd, e0, eaux, loc, B, Om)
    Mx = jnp.einsum('jac,jcb->jab', jnp.linalg.inv(hE), KE - KR)
    tr = jnp.trace(Mx, axis1=1, axis2=2); Mx = Mx - tr[:, None, None] * jnp.eye(3)[None]      # = -8 pi S^a_b
    aa, bb, cc, dg = Mx[:, 0, 0], Mx[:, 0, 2], Mx[:, 2, 0], Mx[:, 2, 2]
    sq = jnp.sqrt((aa - dg)**2 + 4 * bb * cc)
    lam = 0.5 * (aa + dg + sq); OmL = cc / (lam - dg)
    eps = lam / (8 * jnp.pi); pphi = -0.5 * (aa + dg - sq) / (8 * jnp.pi); py = -Mx[:, 1, 1] / (8 * jnp.pi)
    xi = jnp.sqrt(-(hE[:, 0, 0] + 2 * OmL * hE[:, 0, 2] + OmL**2 * hE[:, 2, 2]))
    vol = jnp.sqrt(-jnp.linalg.det(hE)) / xi                                                   # u^t sqrt(-h)
    M = -dd['X'][fx.jeq] * (fx.Ds @ dd['nu'])[-1, fx.jeq]
    return dict(eps=eps, py=py, pphi=pphi, OmL=OmL, xi=xi, vol=vol, M=M, J=-eaux['J'], h=hE, S=-Mx / (8 * jnp.pi),
                sqrth=jnp.sqrt(-jnp.linalg.det(hE)))


def integrate(fx, f):
    pole = fx._pole_row @ f
    return 2 * jnp.pi * (fx.wcc @ jnp.concatenate([pole[None], f, pole[None]]))


def s_of_U(fx, U):
    """s = X / M^{4/3}, X = int eps^{2/3} u^t sqrt(-h): entropy of 2D radiation in local equilibrium (times 2 alpha/3)"""
    m = matter(fx, U); return integrate(fx, m['eps']**(2 / 3) * m['vol']) / m['M']**(4 / 3)


def diagnostics(fx, U):
    """s_gas (paper split, eps_th = eps - |p_y - p_phi|/3), relative spreads (max - min)/mean over the interior nodes of the
    Tolman combination eps^{1/3}|xi_L| and of Omega_L, max anisotropy |p_y - p_phi|/eps, multipoles"""
    m = {k: np.array(v) for k, v in matter(fx, U).items()}
    eth = m['eps'] - np.abs(m['py'] - m['pphi']) / 3
    sgas = float(integrate(fx, jnp.array(np.maximum(eth, 0)**(2 / 3) * m['vol']))) / float(m['M'])**(4 / 3)
    Th = m['eps']**(1 / 3) * m['xi']
    inv = ob.invariants(fx, U)
    return dict(s_gas=sgas, tolman=float(np.ptp(Th) / np.mean(Th)), rigid=float(np.ptp(m['OmL']) / np.mean(np.abs(m['OmL']))),
                aniso=float(np.max(np.abs(m['py'] - m['pphi']) / m['eps'])), M2=inv['M2_ratio'], J3=inv['J3_ratio'],
                M4=inv['M4_ratio'], Ceq=inv['Ceq'], Cpol=inv['Cpol'])
