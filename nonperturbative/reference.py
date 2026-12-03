"""Flat-with-tides reference interior. Rigid gluing makes it static (W = Omega, no current tides):
    ds^2 = -e^{2U} dt~^2 + e^{-2U}[ e^{2g}(dr~^2 + r~^2 dy~^2/(1-y~^2)) + r~^2 (1-y~^2) dphi~^2 ],
with U a regular harmonic function, expanded in interior prolate-spheroidal harmonics adapted to the shell:
    U = sum_{l=2,4,...} c_l [P_l(xi) P_l(eta) - P_l(1) P_l(0)] / P_l(xi_n),
focal length a, normalisation at the shell's pole xi_n = r~_pole/a; g from g_rho = rho(U_rho^2 - U_z^2), g_z = 2 rho U_rho U_z."""
import jax, jax.numpy as jnp
from spectral import legendre
from geometry import trK_int


def U_function(ls, cl, a, xin):
    """U(r~, y~) at one point"""
    L = max(ls)
    def U(r, t):
        rho2 = r * r * (1 - t * t); z = r * t
        rp = jnp.sqrt(rho2 + (z + a)**2); rm = jnp.sqrt(rho2 + (z - a)**2)
        xi = (rp + rm) / (2 * a); eta = (rp - rm) / (2 * a)
        Px = legendre(L, xi); Pe = legendre(L, eta); Pn = legendre(L, xin); P0 = legendre(L, 0.0)
        return sum(c * (Px[l] * Pe[l] - P0[l]) / Pn[l] for c, l in zip(cl, ls))
    return U


def shell_quantities(g, ls, cl, S, DF, apair):
    """Reference side on the shell r~ = S(y), y~ = Y(y) = y + y(1-y^2) DF: e^{2U}, g, trace K, and the pieces of the
    induced metric needed by the junction."""
    a, xin = apair[0], apair[1]
    y, Dy, Iy = g.y, g.Dy, g.Iy
    Y = y + y * (1 - y**2) * DF; Y1 = 1 + (1 - 3 * y**2) * DF + y * (1 - y**2) * (Dy @ DF); S1 = Dy @ S
    Uf = U_function(ls, cl, a, xin)
    r = S
    U = jax.vmap(Uf)(r, Y); Ur = jax.vmap(jax.grad(Uf, 0))(r, Y); Uy = jax.vmap(jax.grad(Uf, 1))(r, Y)
    A_ = Ur - Y * Uy / r; Uz = Y * Ur + (1 - Y**2) * Uy / r
    ghr = r * ((1 - Y**2) * A_**2 - Uz**2); gz = 2 * r * (1 - Y**2) * A_ * Uz
    dg = ghr * (S1 * (1 - Y**2) - S * Y * Y1) + gz * (S1 * Y + S * Y1); gg = Iy @ dg
    gr = (1 - Y**2) * ghr + gz * Y; gy = -r * Y * ghr + r * gz
    f0 = jnp.exp(2 * U); q = f0 * jnp.exp(-2 * gg)
    Sc1 = S1 / Y1; Sc2 = (Dy @ Sc1) / Y1
    K = trK_int(S, Y, Sc1, Sc2, q, 2 * Ur - 2 * gr, 2 * Uy - 2 * gy)
    return K, dict(f=f0, g=gg, Y1=Y1, S1=S1, ghat=g.hat(jnp.exp(2 * gg) - 1, 2 * dg))
