"""Universal O(chi^2) response of equatorial light ring and ISCO to a quadrupole excess dM2 at fixed M, J (M = 1).
At O(chi^2) the exterior is Hartle-Thorne: equal to Kerr of the same M, J plus a static l = 2 vacuum perturbation
of Schwarzschild proportional to dM2 = M2 - M2_Kerr (Geroch-Hansen; Kerr M2 = -chi^2 M^3, negative = oblate).
Weyl form: psi = psi_Schw + q P2(y) Q2(x), dM2 = -2q/15. Equatorial circular orbits need only g_tt, g_phiphi.
Output: Schwarzschild value and d/d(dM2) of invariants (b_ph, circumferential radii, Omega, efficiency 1 - E_isco).
Run: source ~/.venvs/blackshell/bin/activate && python3 tidal_ads/analytic/quadrupole_response.py
"""
import mpmath as mp
mp.mp.dps=40
def Q2(x): return (3*x**2-1)/4*mp.log((x+1)/(x-1))-mp.mpf(3)/2*x
# check axis coefficient
print('x^3 Q2(x) at x=1e6:', mp.nstr(1e18*Q2(mp.mpf(1e6)),12), ' 2/15=',mp.nstr(mp.mpf(2)/15,12))
def obs(dM2):
    q=-mp.mpf(15)/2*dM2       # delta psi = q P2(y) Q2(x); Geroch dM2 = -2q/15 (M=1)
    psi=lambda x: mp.log((x-1)/(x+1))/2 - q/2*Q2(x)
    A=lambda x: mp.e**(2*psi(x)); B=lambda x:(x**2-1)*mp.e**(-2*psi(x))
    b2=lambda x: B(x)/A(x)
    xp=mp.findroot(lambda x: mp.diff(b2,x),2)
    Om2=lambda x: mp.diff(A,x)/mp.diff(B,x)
    E=lambda x: A(x)/mp.sqrt(A(x)-Om2(x)*B(x))
    xi=mp.findroot(lambda x: mp.diff(E,x),5)
    return dict(b_ph=mp.sqrt(b2(xp)), R_ph=mp.sqrt(B(xp)), Om_ph=1/mp.sqrt(b2(xp)),
                R_isco=mp.sqrt(B(xi)), Om_isco=mp.sqrt(Om2(xi)), eff=1-E(xi))
h=mp.mpf('1e-12')
p,m,o=obs(h),obs(-h),obs(0)
for k in o:
    d=(p[k]-m[k])/(2*h)
    print(f'{k:8s} Schw {mp.nstr(o[k],8):>12s}  d/dM2 {mp.nstr(d,8):>12s}  dln/dM2 {mp.nstr(d/o[k],6)}')
