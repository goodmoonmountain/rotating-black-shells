"""Spacetime interface for the ray tracer.

A Spacetime is a metric in an arbitrary chart x = (x0, x1, x2, x3) plus the few pieces of geometry the tracer needs:

    metric(x)    covariant g_{mu nu}(x), a (4,4) jax array                                 (required)
    inverse(x)   contravariant g^{mu nu}(x)                                (optional; else inverted numerically)
    radius(x)    an asymptotic radius, used for the escape test and the step-size cap
    equator(x)   a function whose sign changes mark crossings of the equatorial plane (e.g. cos(theta), y, z)
    inside(x)    True where a ray is absorbed (horizon, surface of a compact object, ...)
    gap(x)       (optional, recommended) smooth signed function, > 0 outside and < 0 in the absorbing region (e.g.
                 r - r_s); lets the tracer locate grazing absorption to the interpolant accuracy (integrator.py)
    camera_point(r, inc)   chart point of a camera at radius r and inclination inc (from the north pole)
    north_sign   +1 if d/dx2 points north at the camera (e.g. x2 = y = cos(theta)), -1 if south (x2 = theta)
    height(x)    (optional) an asymptotically Cartesian height above the equatorial plane, with the sign of
                 equator(x) (e.g. r cos(theta)); on escape the ray is continued as a straight line, so a
                 crossing beyond the escape radius (the outer edges of the lensing bands) is counted exactly
                 up to O(M b / r_esc^2)

Conventions assumed by the camera (camera.py): x0 is the time coordinate (the ZAMO four-velocity is built from
grad x0), x1 is radial (outward), x2 is polar, x3 is the azimuth in the sense of rotation. Nothing in the
integrator assumes stationarity or axisymmetry: Killing symmetries simply give zero gradients, so p_0 and p_3
are conserved automatically (and are monitored as a check).
All functions take a single point and are vmapped by the tracer; write them with jax.numpy.
"""
from dataclasses import dataclass
from typing import Callable, Optional
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


@dataclass(frozen=True)
class Spacetime:
    metric: Callable
    radius: Callable
    equator: Callable
    inside: Callable
    camera_point: Callable
    north_sign: float = -1.0
    inverse: Optional[Callable] = None
    height: Optional[Callable] = None
    gap: Optional[Callable] = None
    name: str = "spacetime"
    params: tuple = ()

    def ginv(self, x):
        return self.inverse(x) if self.inverse is not None else jnp.linalg.inv(self.metric(x))

    def hamiltonian(self, x, p):
        """H = (1/2) g^{mu nu} p_mu p_nu (zero on null geodesics)"""
        return 0.5 * p @ self.ginv(x) @ p

    def rhs(self, y):
        """Hamilton's equations for the state y = (x^mu, p_mu): dx/dl = dH/dp, dp/dl = -dH/dx"""
        x, p = y[:4], y[4:]
        gi = self.ginv(x)
        dHdx = jax.grad(lambda xx: 0.5 * p @ self.ginv(xx) @ p)(x)
        return jnp.concatenate([gi @ p, -dHdx])
