# The spin-induced quadrupole in the inspiral phase: the 2PN and 3PN terms

This note explains the formula used in `gw/shell_phase.py` (the phase23 model) and, through XPHM's 2PN and 3PN
coefficients, in the TIGER map (`gw/tiger_siqm.py`):

$$
\phi_Q(f) = \frac{3}{128\,X_1X_2}\Big[\,c_2\,v^{-1} + c_3\,v\,\Big],\qquad v = (\pi M f)^{1/3},
$$

$$
c_2 = -50\sum_{i=1,2}\delta\kappa_i\,X_i^2\chi_i^2,\qquad
c_3 = \sum_{i=1,2}\Big(\frac{4703.5}{8.4} + \frac{2935}{6}X_i - 120X_i^2\Big)\,\delta\kappa_i\,X_i^2\chi_i^2 .
$$

Units: $G = c = 1$, so masses are times ($M\to GM/c^3$, $M_\odot \to 4.925\,\mu$s).

## 1. Where a phase formula comes from: the stationary-phase inspiral

During the inspiral the orbit shrinks slowly: the orbital period changes little over one orbit. Two ingredients
describe the evolution:

- the **binding energy** $E(v)$ of the binary on a circular orbit, and
- the **flux** $\mathcal F(v)$, the energy carried away by gravitational waves per unit time.

Energy balance, $dE/dt = -\mathcal F$, gives the orbit's evolution. The Fourier transform of a slowly chirping
signal can be evaluated by the stationary-phase approximation: the frequency $f$ of the transform picks out the
moment $t(f)$ at which the signal's instantaneous frequency equals $f$. The result is

$$
\tilde h(f) = \mathcal A\,f^{-7/6}\,e^{-i\Psi(f)},\qquad
\Psi(f) = 2\pi f\,t_c - \phi_c - \frac{\pi}{4} + \frac{3}{128\,\eta\,v^5}\sum_k \varphi_k\,v^k ,
$$

with $t(v) = t_c + \int (dE/dv)/\mathcal F\,dv$ and the orbital phase $\phi(v) = \phi_c + \int (v^3/M)(dE/dv)/\mathcal F\,dv$
expanded in powers of $v$. This is the **TaylorF2** phase. The symbols:

| Symbol | Meaning |
|---|---|
| $f$ | gravitational-wave frequency of the dominant (22) harmonic, twice the orbital frequency |
| $M = m_1 + m_2$ | total mass (detector frame for the waveform) |
| $X_i = m_i/M$ | mass fraction of body $i$ ($X_1 + X_2 = 1$) |
| $\eta = X_1X_2 = m_1m_2/M^2$ | symmetric mass ratio (0.25 for equal masses) |
| $v = (\pi M f)^{1/3}$ | orbital velocity in units of $c$, the post-Newtonian expansion parameter; $\pi f$ is the orbital angular frequency |
| $t_c,\ \phi_c$ | time and phase of coalescence: free constants, sampled as parameters |
| $\varphi_k$ | PN coefficient of order $v^k$; each $v^2$ is one post-Newtonian (PN) order |
| $3/(128\,\eta\,v^5)$ | the leading (Newtonian) phase, set by the chirp mass |

The leading term goes as $v^{-5}$. A coefficient $\varphi_4$ (2PN) therefore contributes $\propto v^{-1}$, and $\varphi_6$
(3PN) contributes $\propto v^{+1}$. That is why the quadrupole phase has exactly the powers $v^{-1}$ and $v$.

## 2. How the quadrupole enters

A spinning body is flattened by its rotation. Its mass quadrupole is

$$
Q_i = -\kappa_i\,\chi_i^2\,m_i^3 ,
$$

with $\chi_i$ the dimensionless spin. For a Kerr black hole $\kappa = 1$ exactly (no-hair). For a neutron star
$\kappa \approx 2$–$14$ depending on the equation of state; for the black shell $\kappa(\chi)$ is our prediction
(1.166 at low spin, 1.039 at $\chi \approx 0.78$).

The quadrupole adds a $Q\,P_2(\cos\theta)/r^3$ term to each body's Newtonian potential. In the two-body problem this
changes:

- the binding energy $E(v)$: a term $\propto Q$ at relative order $v^4$ (2PN), because the extra potential falls off two
  powers of $r$ faster than $1/r$ and $Q \propto \chi^2$ adds two spin factors;
- the flux $\mathcal F(v)$: the orbit's motion changes, and with it the radiated power, at the same order.

Both corrections are quadratic in spin (one $\chi^2$ inside $Q$), which is why they are called **spin-induced
quadrupole** or **self-spin** terms. They first appear in $\varphi_4$ (Poisson 1998), and again at higher order in
$\varphi_6$ (3PN; Bohé, Faye, Marsat & Porter 2015) and $\varphi_7$ (3.5PN; also involving the spin-induced octupole).

## 3. The coefficients term by term

LALSuite's TaylorF2 (`XLALSimInspiralPNPhasing_F2`) writes each body's quadrupole as $\kappa_i = 1 + \delta\kappa_i$
(`qm_def`). The Kerr part ($\kappa = 1$) is already in every black-hole waveform; the deviation $\delta\kappa_i$ adds:

**2PN.** For aligned spins, $\varphi_4 \supset -50\,\kappa_i X_i^2\chi_i^2$ for each body (LAL:
$-720/9.6 = -75$ times $\chi_{iL}^2$ plus $240/9.6 = +25$ times $|\vec\chi_i|^2$). So

$$
c_2 = -50\sum_i \delta\kappa_i\,X_i^2\chi_i^2 .
$$

- $X_i^2\chi_i^2 = (S_i/M^2)^2$: body $i$'s spin angular momentum $S_i = \chi_i m_i^2$ in units of $M^2$, squared. It is
  why the **secondary hardly matters** for GW241011: $X_2^2 \approx 0.04$ against $X_1^2 \approx 0.64$.
- $-50$: a pure number from the PN calculation (energy and flux combined).

**3PN.**

$$
c_3 = \sum_i g(X_i)\,\delta\kappa_i\,X_i^2\chi_i^2,\qquad g(X) = \frac{4703.5}{8.4} + \frac{2935}{6}X - 120X^2 .
$$

- $g(X)$ is the next order of the same physics: the quadrupole's effect on the 1PN-corrected orbit and on the
  higher-multipole flux. It depends on $X_i$ because at this order the two bodies' motions enter differently.
- For GW241011's primary, $g(X_1 = 0.80) = 874$: much larger than 50, and of the opposite sign.

**Spin $\chi_i$.** In the code $\chi_i = a_i\cos\theta_i$, the component along the orbital angular momentum, as in XPHM's
inspiral, which works with aligned spins in the co-precessing frame. The general TaylorF2 coefficients
(`LALSimInspiralPNCoefficients.c`, lines 816-870 and 1013-1032 in LALSimulation 7.0.1) distinguish the two:
at 2PN $\delta\kappa_i X_i^2\,(-75\,\chi_{iL}^2 + 25\,|\vec\chi_i|^2)$, at 3PN $g(X_i)\,\delta\kappa_i X_i^2\,|\vec\chi_i|^2$.
For aligned spins $|\vec\chi_i| = \chi_{iL}$ and the 2PN part is $-50\,\delta\kappa_i X_i^2\chi_i^2$; for a precessing binary
they differ by the in-plane spin. The public PhenomX tidal models add the same two terms with $\chi_{iL}^2$ only
(`LALSimIMRPhenomX_internals.c`, `c2PN_tidal`, `c3PN_tidal`), as we do.

**Black shell.** $\delta\kappa_i = A\,[\kappa(\chi_i) - 1]$ with each body at its own spin; $A = 1$ is the prediction.

## 4. Size for GW241011 (primary only, $\delta\kappa_1 = 0.039$)

$M = 28.45\,M_\odot$, $X_1 = 0.798$, $\eta = 0.161$, $\chi_1 = 0.78\cos 0.497 = 0.686$; prefactor $3/(128\eta) = 0.145$,
$c_2 = -0.59$, $c_3 = 10.3$.

| $f$ (Hz) | $v$ | 2PN term (rad) | 3PN term (rad) | leading term (rad) |
|---|---|---|---|---|
| 20 | 0.206 | $-0.41$ | $+0.31$ | 387 |
| 60 | 0.298 | $-0.29$ | $+0.45$ | 62 |
| 207 | 0.450 | $-0.19$ | $+0.67$ | 8 |
| 458 | 0.586 | $-0.15$ | $+0.88$ | 2 |

How to read it:

- Only the part of $\phi_Q(f)$ that is **not** a straight line in $f$ is measurable: a constant and a slope are absorbed by
  $\phi_c$ and $t_c$. That is also why `shell_phase.py` removes the value and slope at 60 Hz: pure bookkeeping.
- The 2PN term changes by about 0.2 rad between 20 and 207 Hz; the 3PN term by about 0.4 rad, and it keeps growing:
  another 0.2 rad between 207 and 458 Hz. This is the information the TIGER map leaves out above 207 Hz (MECO), and
  the reason phase23 constrains $A$ better.
- The 2PN and 3PN terms have opposite signs and partly cancel. The 3PN term is not a small correction here
  ($v \approx 0.45$ at 207 Hz): the PN series converges slowly near merger, which is why where the term is switched off
  matters (phase23's offset).
- The same $\phi_Q$ can be imitated by changing the spins, which enter $\varphi_3$ (spin-orbit, 1.5PN) and $\varphi_4$
  themselves. This is the $\delta\kappa$–$\chi_{\rm eff}$ ridge in the corner plots.

## 5. Higher harmonics

Each harmonic $(\ell, m)$ radiates at $m$ times the orbital frequency, so it receives the orbital-phase change scaled by
$m/2$ and evaluated at the matching orbital frequency: $(m/2)\,\phi_Q(2f/m)$. See `shell_phase.py` and the TIGER check
(the deviation ends at about $m/2 \times 207$ Hz in each harmonic).

## References

- E. Poisson, Phys. Rev. D 57, 5287 (1998): spin-induced quadrupole at 2PN.
- A. Bohé, G. Faye, S. Marsat, E. K. Porter, Class. Quantum Grav. 32, 195010 (2015): quadratic-in-spin terms at 3PN.
- N. V. Krishnendu, K. G. Arun, C. K. Mishra, Phys. Rev. Lett. 119, 091101 (2017): $\delta\kappa$ as a test of black holes.
- LALSuite `LALSimInspiralPNCoefficients.c` (`XLALSimInspiralPNPhasing_F2`, `qm_def`) for the exact coefficients.
