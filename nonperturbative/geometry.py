"""Trace of the extrinsic curvature of the shell, exterior and reference side (outward normals; a round sphere of
radius r in flat space has K = 2/r). Both are K = div n for the unit normal of a level set, written out explicitly."""
import jax.numpy as jnp


def trK_ext(x, y, X1, X2, q, qx_q, qy_q):
    """Shell x = X(y) in prolate coordinates (sigma = 1), metric -N^2 dt^2 + ... + e^{2mu}(x^2-y^2)(dx^2/(x^2-1)+dy^2/(1-y^2)).
    q = N^2 e^{-2 mut}/(x^2-y^2), qx_q = q_x/q, qy_q = q_y/q; X1 = X', X2 = X''.
    K = q [ d_x((x^2-1)/L) - d_y((1-y^2) X'/L) ],  L = sqrt(q P),  P = (x^2-1) + (1-y^2) X'^2."""
    P = (x**2 - 1) + (1 - y**2) * X1**2
    Py = -2 * y * X1**2 + 2 * (1 - y**2) * X1 * X2
    s = 1 / jnp.sqrt(q * P)
    tx = 2 * x * s - 0.5 * (x**2 - 1) * s * qx_q - (x**2 - 1) * x * s / P
    ty = (-2 * y * X1 + (1 - y**2) * X2) * s - 0.5 * (1 - y**2) * X1 * s * qy_q - 0.5 * (1 - y**2) * X1 * s * Py / P
    return q * (tx - ty)


def trK_int(r, yt, S1, S2, q, qr_q, qy_q):
    """Shell r = Sc(yt) in polar Weyl coordinates of the reference, q = e^{2U-2g}; S1 = Sc', S2 = Sc''.
    K = (q/r^2)[ d_r(r^2/L) - d_yt((1-yt^2) Sc'/L) ],  L = sqrt(q P),  P = 1 + (1-yt^2) Sc'^2/r^2."""
    P = 1 + (1 - yt**2) * S1**2 / r**2
    Pr = -2 * (1 - yt**2) * S1**2 / r**3
    Py = (-2 * yt * S1**2 + 2 * (1 - yt**2) * S1 * S2) / r**2
    s = 1 / jnp.sqrt(q * P)
    tr = 2 * r * s - 0.5 * r**2 * s * qr_q - 0.5 * r**2 * s * Pr / P
    ty = (-2 * yt * S1 + (1 - yt**2) * S2) * s - 0.5 * (1 - yt**2) * S1 * s * qy_q - 0.5 * (1 - yt**2) * S1 * s * Py / P
    return q / r**2 * (tr - ty)
