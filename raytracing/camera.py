"""Pinhole camera in the local rest frame of a zero-angular-momentum observer (ZAMO), as in Cunha et al.,
paper 94, 084025 (2016).

Tetrad (Gram-Schmidt from the chart): e_0 = ZAMO four-velocity (u ~ -grad x0), then d/dx1, d/dx2, d/dx3
orthonormalised in that order, so e_1 = radial (outward), e_2 = polar, e_3 = azimuthal.

Screen: a point (alpha, beta) (in units of the mass, like Bardeen's impact parameters) is the sky direction
    s = normalise(-D e_1 + alpha e_3 + beta e_N),   e_N = north_sign * e_2  (north = up on the screen),
with D the camera radius. Alpha is along the direction of rotation (to the right for a spin pointing up),
beta points north. For D -> infinity, (alpha, beta) -> Bardeen's (alpha, beta) for Kerr.
A photon seen in direction s has local momentum p^(a) = E (1, -s); the tracer integrates the past-directed
k = -p, so the ray starts at the camera heading towards s, and each ray is a backwards-in-time null geodesic.
"""
import jax
import jax.numpy as jnp


def tetrad(st, x):
    """rows: e_0, e_1, e_2, e_3 (contravariant components) at the point x"""
    g = st.metric(x); gi = st.ginv(x)
    dot = lambda u, v: u @ g @ v
    e0 = -gi[:, 0] / jnp.sqrt(-gi[0, 0])
    es = [e0]
    for i in (1, 2, 3):
        v = jnp.zeros(4).at[i].set(1.0)
        v = v + dot(v, e0) * e0
        for e in es[1:]:
            v = v - dot(v, e) * e
        es.append(v / jnp.sqrt(dot(v, v)))
    return jnp.stack(es)


def initial_state(st, xcam, alpha, beta, D):
    """state (x^mu, k_mu) of the past-directed ray for screen point (alpha, beta); normalised E_loc = 1"""
    E = tetrad(st, xcam)
    s = jnp.array([-D, st.north_sign * beta, alpha])          # components along e_1, e_2, e_3
    s = s / jnp.linalg.norm(s)
    kup = -E[0] + s @ E[1:]
    return jnp.concatenate([xcam, st.metric(xcam) @ kup])


def screen_of_momentum(st, xcam, p_phys, D):
    """inverse map: screen (alpha, beta) at which a photon arriving with covariant momentum p_phys is seen"""
    E = tetrad(st, xcam)
    k = -p_phys
    k_loc = E @ k                                             # e_a^mu k_mu; k^(0) = -(e_0 . k), k^(i) = e_i . k
    s = k_loc[1:] / k_loc[0]                                  # spatial / (-k^(0)) with k^(0) = -k_loc[0]
    return D * s[2] / (-s[0]), D * st.north_sign * s[1] / (-s[0])


def screen_rays(st, xcam, alpha, beta, D):
    return jax.vmap(lambda a, b: initial_state(st, xcam, a, b, D))(alpha, beta)
