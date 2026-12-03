"""Observables of a solution: mass, spin, Geroch-Hansen multipoles, invariant shell radii, lapse, Smarr ratio,
ergoregion indicator. All in units of the physical mass M. The solution's grid must be at its beta (sh.set_beta)."""
import numpy as np, jax.numpy as jnp
from spectral import integ_from_first, bary_weights, bary_row
import exterior


def mass(sh, U):
    d = sh.unpack(U); return float(-d['X'][sh.jeq] * (sh.Ds @ d['nu'])[-1, sh.jeq])


def chi_flux(sh, U):
    """chi = J/M^2 with J the Komar-type flux of the twist equation through the shell"""
    d = sh.unpack(U); _, _, e0, _ = exterior.field_equations(sh, d['nu'], d['om'], d['X'])
    _, _, aux = exterior.shell_quantities(sh, e0, d['X'])
    return -float(aux['J']) / mass(sh, U)**2


def axis_xi(sh, U):
    """Ernst potential xi = (1-E)/(1+E) on the upper axis (z = x = X(1)/s): E = e^{2nu} - i Omega_tw,
    dOmega_tw/dx = 2 omega on the axis (orientation checked on exact Kerr)"""
    d = sh.unpack(U); X1 = d['X'][0]; s = sh.s
    integrand = 2 * X1 * s * d['om'][:, 0]
    Iz = jnp.array(integ_from_first(np.array(sh.Ds)[::-1, ::-1]))[::-1, ::-1]       # integral from s = 0
    E = jnp.exp(2 * d['nu'][:, 0]) - 1j * (Iz @ integrand)
    return np.array((1 - E) / (1 + E)), float(X1)


def multipoles(sh, U, zmin_over_X1=2.0, L=6, nsamp=120):
    """Geroch-Hansen moments from a rational least-squares fit xi(s) = s P(s)/Q(s) of the axis potential on s <= 1/2.
    Exact to 1e-7 on near-extremal Kerr; m_k from xi = sum m_k z^{-k-1}; FHP: P_n = m_n (n <= 3),
    P_4 = m_4 - m_0^*(m_2 m_0 - m_1^2)/7; convention P_n = M_n - i J_n."""
    xi_ax, X1 = axis_xi(sh, U)
    tq = 2 * sh.q - 1; w = bary_weights(len(tq) - 1); smax = 1.0 / zmin_over_X1
    ts = np.cos(np.pi * (np.arange(nsamp) + 0.5) / nsamp); ss = smax * (ts + 1) / 2
    def interp(F, t0):
        dd = t0 - tq; j = np.argmin(np.abs(dd))
        if abs(dd[j]) < 1e-15: return F[j]
        c = w / dd; return (c @ F) / c.sum()
    vals = np.array([interp(xi_ax, sh.s_to_t(s0)) for s0 in ss]); u = ss / smax
    A = np.hstack([np.stack([u**(k + 1) for k in range(L)], 1), -np.stack([vals * u**k for k in range(1, L + 1)], 1)])
    coef = np.linalg.lstsq(A, vals, rcond=None)[0]
    p = coef[:L]; qc = np.concatenate([[1.0], coef[L:]])
    nmax = 6; t = np.zeros(nmax + 1, complex); Pf = np.zeros(nmax + 1, complex)
    for k in range(min(L, nmax)): Pf[k + 1] = p[k]
    for n in range(1, nmax + 1):
        t[n] = Pf[n] - sum(qc[k] * t[n - k] for k in range(1, min(n, L) + 1) if n - k >= 1)
    m = [t[k + 1] / smax**(k + 1) * X1**(k + 1) for k in range(5)]
    M = m[0].real; J = -m[1].imag; chi = J / M**2
    P4 = m[4] - np.conj(m[0]) * (m[2] * m[0] - m[1] * m[1]) / 7
    return dict(M=M, chi=chi, M2=m[2].real, J3=-m[3].imag, M4=P4.real,
                M2_ratio=m[2].real / (-M**3 * chi**2), J3_ratio=-m[3].imag / (-M**4 * chi**3), M4_ratio=P4.real / (M**5 * chi**4))


def invariants(sh, U):
    """shell and exterior invariants (units of M): circumferences/(2 pi M), area/(4 pi M^2), lapse at equator and pole,
    shell angular velocity Omega M, Smarr ratio 2 Omega J/M, ergoregion indicator, spins from flux and axis"""
    d = sh.unpack(U); X = d['X']; y = sh.y; At, Om, B = [float(c) for c in d['c']]; R = np.array(d['R'])
    _, _, e0, _ = exterior.field_equations(sh, d['nu'], d['om'], X); _, _, aux = exterior.shell_quantities(sh, e0, X)
    M = mass(sh, U); chi = -float(aux['J']) / M**2
    N2 = aux['N2']; e2m = jnp.exp(2 * aux['mut']) / N2; X1 = sh.Dy @ X
    hyy = e2m * (X**2 - y**2) * ((1 - y**2) * X1**2 / (X**2 - 1) + 1)          # (1-y^2) h_yy
    hpp = (X**2 - 1) / N2                                                      # h_phiphi/(1-y^2)
    trap = np.full(sh.Ny + 1, np.pi / sh.Ny); trap[[0, -1]] /= 2
    Cpol = 2 * float(jnp.dot(trap, jnp.sqrt(hyy))) / (2 * np.pi * M)
    Area = 2 * np.pi * float(jnp.dot(sh.wcc, jnp.sqrt(hyy * hpp))) / (4 * np.pi * M**2)
    Ceq = float(jnp.sqrt(hpp[sh.jeq])) / M
    x2m1 = (X[None, :] / jnp.where(sh.s[:, None] > 0, sh.s[:, None], 1.0))**2 - 1
    om = sh.s[:, None]**3 * d['om']; Nb2 = jnp.exp(2 * d['nu'])
    fmin = float(jnp.min((Nb2 - x2m1 * (1 - y[None, :]**2) * om**2 / Nb2)[:-1]))
    mp = multipoles(sh, U)
    return dict(M=M, chi=chi, chi_axis=mp['chi'], M2_ratio=mp['M2_ratio'], J3_ratio=mp['J3_ratio'], M4_ratio=mp['M4_ratio'],
                Ceq=Ceq, Cpol=Cpol, Area=Area, N_eq=At * R[sh.jeq], N_pole=At * R[0], OmM=abs(Om) * M,
                smarr=2 * abs(Om) * M * chi, fmin=fmin, S_ratio=float(d['S'][sh.jeq] / d['S'][0]))
