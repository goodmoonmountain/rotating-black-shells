"""The O(chi^2) coefficients of App. "The junction at second order in closed form" (paper): rest-frame anisotropy
p_y - p_phi = a_2 chi^2 eps sin^2(Theta), and the projected second derivative (e_y e_y - e_phi e_phi).DD ln(T|xi|) on the unit
sphere = c_2 chi^2 sin^2(Theta); their ratio 3/4 (the coefficient of Eq. tolman) at every latitude, and the Tolman violation
D = ln(T|xi|)_eq - ln(T|xi|)_pole = -(81/8) u_2. Inputs are the closed forms printed by junction2.py (results/analytic_O2.txt):
zeta/chi^2 = -4 (p_th - p_ph)_rest/eps0 at the equator = 64(111L-460)/(243(573L-548)), equal to -9B where
ln(T|xi|) = A + B chi^2 P_2(cos Theta), and u_2 = -256(111L-460)/(59049(573L-548)) chi^2, L = ln 3. The latitude dependence
sin^2(Theta) of the anisotropy is that of the l = 2 rest-frame anisotropy at this order (junction2.py).
    python3 tolman_coeffs.py      -> ../results/tolman_coeffs.txt   (seconds)"""
import os, sympy as sp
L, th = sp.log(3), sp.symbols('Theta', positive=True)
zeta = 64 * (111 * L - 460) / (243 * (573 * L - 548)); u2 = -256 * (111 * L - 460) / (59049 * (573 * L - 548))
a2 = sp.simplify(-zeta / 4)                       # (p_y - p_phi)/eps at the equator, per chi^2
B = -zeta / 9; f = B * (3 * sp.cos(th)**2 - 1) / 2  # ln(T|xi|) - A, per chi^2
hess = sp.simplify(sp.diff(f, th, 2) - sp.cos(th) / sp.sin(th) * sp.diff(f, th))   # (e_y e_y - e_phi e_phi).DD on the unit sphere
c2 = sp.simplify(hess / sp.sin(th)**2)
D = sp.simplify(f.subs(th, sp.pi / 2) - f.subs(th, 0))
out = [f"a_2 = {sp.factor(a2)} = {float(a2):.6f}",
       f"projected Hessian of B P_2: {sp.factor(hess)}   ->  c_2 = {sp.factor(c2)} = {float(c2):.6f}",
       f"a_2 / c_2 = {sp.nsimplify(sp.simplify(a2 / c2))} (independent of Theta: the anisotropy and the Hessian both go as sin^2 Theta)",
       f"Tolman violation D/chi^2 = {sp.factor(D)} = {float(D):.7f};  -(81/8) u_2 = {float(-sp.Rational(81, 8) * u2):.7f};  "
       f"difference {sp.simplify(D + sp.Rational(81, 8) * u2)}"]
print('\n'.join(out))
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'tolman_coeffs.txt'), 'w').write('\n'.join(out) + '\n')
