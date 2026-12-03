"""Curvature of an arbitrary metric by automatic differentiation (for checking metrics fed to the tracer).

    christoffel(metric, x)  Gamma^a_{bc}
    riemann(metric, x)      R^a_{bcd} = d_c Gamma^a_{db} - d_d Gamma^a_{cb} + Gamma^a_{ce} Gamma^e_{db} - Gamma^a_{de} Gamma^e_{cb}
    vacuum_residual(st, x)  max |R_(ab)| in the ZAMO frame divided by sqrt(Kretschmann): ~ machine/interpolation
                            error for a vacuum metric, O(1) otherwise
"""
import jax
import jax.numpy as jnp
import camera


def christoffel(metric, x):
    g = metric(x); gi = jnp.linalg.inv(g)
    dg = jax.jacfwd(metric)(x)                       # dg[b, c, d] = d_d g_bc
    # Gamma_{d b c} = 1/2 (d_c g_db + d_b g_dc - d_d g_bc)
    Gl = 0.5 * (dg + jnp.transpose(dg, (0, 2, 1)) - jnp.transpose(dg, (2, 0, 1)))
    return jnp.einsum('ad,dbc->abc', gi, Gl)


def riemann(metric, x):
    Gam = lambda xx: christoffel(metric, xx)
    G = Gam(x); dG = jax.jacfwd(Gam)(x)              # dG[a, b, c, e] = d_e Gamma^a_bc
    return (jnp.einsum('adbc->abcd', dG) - jnp.einsum('acbd->abcd', dG)
            + jnp.einsum('ace,edb->abcd', G, G) - jnp.einsum('ade,ecb->abcd', G, G))


def vacuum_residual(st, x):
    g = st.metric(x); gi = jnp.linalg.inv(g)
    R = riemann(st.metric, x)
    Ric = jnp.einsum('abad->bd', R)
    Rl = jnp.einsum('ae,ebcd->abcd', g, R); Ru = jnp.einsum('abcd,ae,bf,cg,dh->efgh', Rl, gi, gi, gi, gi)
    K = jnp.einsum('abcd,abcd->', Rl, Ru)
    E = camera.tetrad(st, x)
    Ric_f = E @ Ric @ E.T
    return jnp.max(jnp.abs(Ric_f)) / jnp.sqrt(jnp.abs(K)), K
