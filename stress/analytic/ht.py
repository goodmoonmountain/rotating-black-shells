"""Hartle-Thorne exterior to O(eps^2) (M = 1 bare), with free quadrupole parameter K and mass shift dM:
  ds^2 = -f(1+2h)dt^2 + (1+2m/(r-2))dr^2/f + r^2(1+2k)[dth^2 + sin^2 th (dphi - w dt)^2],
  f = 1-2/r, w = 2 eps j / r^3, h = h0 + h2 P2, k = (v2 - h2) P2, m = m0 + m2 P2,
  h2 = J^2(1/r^3+1/r^4) + K Q22(r-1), v2 = -J^2/r^4 + K 2/sqrt(r(r-2)) Q21(r-1), m2 = (r-2)(-h2 + 6J^2/r^4),
  h0 = -dM/(r-2) + J^2/(r^3(r-2)), m0 = dM - J^2/r^3   (J = eps j; K, dM of order eps^2)."""
import sympy as sp
r, th, t, ph = sp.symbols('r theta t phi', real=True)
eps, j, Kq, dM = sp.symbols('epsilon j K dM', real=True)

def Qfun(z):
    L = sp.log((z + 1) / (z - 1))
    Q21 = sp.sqrt(z**2 - 1) * ((3 * z**2 - 2) / (z**2 - 1) - sp.Rational(3, 2) * z * L)
    Q22 = sp.Rational(3, 2) * (z**2 - 1) * L - (3 * z**3 - 5 * z) / (z**2 - 1)
    return Q21, Q22

def metric_funcs():
    J2 = eps**2 * j**2; K = eps**2 * Kq; D = eps**2 * dM
    z = r - 1; Q21, Q22 = Qfun(z)
    h2 = J2 * (1 / r**3 + 1 / r**4) + K * Q22
    v2 = -J2 / r**4 + K * 2 / sp.sqrt(r * (r - 2)) * Q21
    m2 = (r - 2) * (-h2 + 6 * J2 / r**4)
    h0 = -D / (r - 2) + J2 / (r**3 * (r - 2)); m0 = D - J2 / r**3
    P2 = (3 * sp.cos(th)**2 - 1) / 2
    return dict(f=1 - 2 / r, w=2 * eps * j / r**3, h=h0 + h2 * P2, k=(v2 - h2) * P2, m=m0 + m2 * P2)

def metric():
    F = metric_funcs(); f, w, h, k, m = F['f'], F['w'], F['h'], F['k'], F['m']
    s2 = sp.sin(th)**2
    g = sp.zeros(4, 4)
    g[0, 0] = -f * (1 + 2 * h) + r**2 * (1 + 2 * k) * s2 * w**2
    g[0, 3] = g[3, 0] = -r**2 * (1 + 2 * k) * s2 * w
    g[3, 3] = r**2 * (1 + 2 * k) * s2
    g[1, 1] = (1 + 2 * m / (r - 2)) / f
    g[2, 2] = r**2 * (1 + 2 * k)
    return g
