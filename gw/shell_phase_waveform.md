# How the black-shell waveform is built

Code: [shell_phase.py](shell_phase.py) (model `phase23`, used in the injection runs gw/runs/inj_A50/*_phase23_np24). View this file with the
Markdown preview (Cmd+Shift+V in VSCode) or on GitHub, so that the equations render.

**In one sentence.** The public Kerr waveform IMRPhenomXPHM is built one harmonic at a time, and each harmonic is
multiplied by an extra phase: the post-Newtonian phase of the spin-induced quadrupole, scaled by the black shell's own
$\kappa$ and stopped at the shell's innermost stable circular orbit (ISCO).

## 1. Parameters

The sampler uses the 15 parameters of a precessing binary (masses, spin magnitudes $a_i$ and tilts, angles, distance,
time, phase) plus the amplitude $A$. From them the code computes the component masses $m_1, m_2$, the total mass $M$, the
mass fractions $X_i = m_i/M$, and the spin components along the orbital angular momentum,

$$
\chi_i = a_i \cos(\mathrm{tilt}_i).
$$

## 2. The quadrupole deviation of each body

$$
\delta\kappa_i = A\,\big[\kappa(a_i) - 1\big],
$$

where $\kappa(a) = M_2/M_2^{\rm Kerr}$ is the black shell's quadrupole ratio, taken from our table of solutions
(`thermal_combined_fine.pkl`) and interpolated in spin: $1.166$ at low spin, $1.039$ at the primary's spin $0.78$. So
$A = 0$ is Kerr and $A = 1$ is the black shell, each body at its own spin. $\kappa$ is evaluated at the spin magnitude
$a_i$; the phase below uses the aligned component $\chi_i$, as in the textbook formula, where only the aligned spin enters
at this order.

## 3. The extra phase, defined for the dominant (22) harmonic

With $v = (\pi M f)^{1/3}$ and $\nu = X_1 X_2$,

$$
\phi(f) = \frac{3}{128\,\nu}\Big[c_2\,v^{-1} + c_3\,v + c_{3.5}\,v^{2}\Big].
$$

This is the standard TaylorF2 form: the Newtonian prefactor $3/(128\nu v^5)$ times $v^4$ (2PN), $v^6$ (3PN) and $v^7$
(3.5PN). The coefficients are

$$
\begin{aligned}
c_2 &= -50 \sum_i \delta\kappa_i\, X_i^2 \chi_i^2 && \text{(2PN; } -50 = -75 + 25 \text{, LAL's two terms)}\\
c_3 &= \sum_i \Big(\tfrac{4703.5}{8.4} + \tfrac{2935}{6} X_i - 120 X_i^2\Big)\, \delta\kappa_i\, X_i^2 \chi_i^2 && \text{(3PN)}\\
c_{3.5} &= 0 && \text{(in the injection runs, model phase23)}
\end{aligned}
$$

The option `phase235` adds at 3.5PN the spin-spin tail term $-400\pi \sum_i \delta\kappa_i X_i^2 \chi_i^2$ and the
cubic-in-spin terms, in which the shell's octupole enters through $\delta\lambda_i = A\,[J_3/J_3^{\rm Kerr}(a_i) - 1]$.

These are the expressions used by the public PhenomX models for neutron stars (LALSuite files `LALSimIMRPhenomX.c` and
`LALSimNRTunedTides.c`). Check: our $\phi$ reproduces their phase change to $2\times10^{-4}$ rad.

## 4. The Kerr waveform, one harmonic at a time

XPHM describes the signal in a frame that follows the precessing orbital plane (the co-precessing frame). There it has
five harmonics,

$$
(\ell, m) = (2,2),\ (2,1),\ (3,3),\ (3,2),\ (4,4),
$$

each with its own amplitude and phase, and it rotates them into the detector frame with the precession angles. LAL can be
asked for a single harmonic (option `mode_array`), which it returns already rotated, as $h_+$ and $h_\times$. The code
calls XPHM five times, once per harmonic.

Check: without correction, the five pieces sum to the full XPHM waveform to $4\times10^{-16}$.

## 5. Each harmonic gets its share of the phase

The quadrupole shifts the orbital phase. A harmonic with index $m$ oscillates at $m$ times the orbital frequency, so it
picks up $m$ times the orbital phase shift. At gravitational-wave frequency $f$ the orbital frequency is $f/m$, where the
22 harmonic would be at $2f/m$; the orbital phase shift there is $\tfrac12\phi(2f/m)$. Hence

$$
h_m(f) \;\longrightarrow\; h_m(f)\, \exp\!\Big[-i\,\frac{m}{2}\, \phi\Big(\frac{2f}{m}\Big)\Big],
\qquad h_{+,\times} = \sum_{\text{5 harmonics}} h_m .
$$

bilby then projects $h_+$ and $h_\times$ onto H1 and V1.

The factor depends only on $f$ and $m$, and the rotation into the detector frame is linear and keeps each harmonic's
label $m$, so applying it after the rotation is equivalent to applying it in the co-precessing frame. The comparison with
LVK's likelihoods (28 Nov) showed that correcting all harmonics matters: correcting the 22 harmonic alone fits much worse.

## 6. Stopped at the shell's ISCO

Above $f_{\rm stop} = 458$ Hz in the 22 harmonic (the ISCO of a black shell with the primary's mass and spin), $\phi$ is
continued as a straight line:

$$
\phi(f) = \phi(f_{\rm stop}) + \phi'(f_{\rm stop})\,(f - f_{\rm stop}) \qquad (f > f_{\rm stop}).
$$

A phase linear in $f$ is a constant phase plus a time shift and carries no information, so the deviation stops
accumulating there. For harmonic $m$ the stop lies at $(m/2)\times 458$ Hz. In the injection runs the likelihood ends at
458 Hz, so the stop matters only for the 21 harmonic, whose orbital frequency reaches the ISCO value at 229 Hz.

## 7. A pure time and phase shift removed

From $\phi$ the code subtracts its value and slope at the reference frequency $f_0 = 60$ Hz:

$$
\phi(f) \;\longrightarrow\; \phi(f) - \phi(f_0) - \phi'(f_0)\,(f - f_0).
$$

Again only a constant and a linear term, so no physics changes. It matters for the sampler: without it, changing $A$
would also shift the arrival time and phase of the signal, which the sampler would have to compensate with the time and
phase parameters. The dry run showed this: without the subtraction, $\ln L$ hardly changed from $A = 1$ to $A = 6$.

## 8. How bilby uses it

- `shell_full`: the waveform on the full frequency grid; used once, to inject the signal into the zero-noise data with
  $A = 1$ (shell) or $A = 0$ (Kerr).
- `shell_sequence`: the waveform at the frequencies requested by the multibanding likelihood; used at every likelihood
  call during sampling.
- Fallback: at rare parameter points XPHM cannot compute the precession angles for a single harmonic ("could not compute
  gamma at the end of inspiral"). There all five harmonics are rebuilt with XPHM's analytic precession angles
  (`PrecVersion` 223), the fallback XPHM itself uses. If that also fails, the point is rejected. Test over 4000 prior
  draws: 2 fallbacks, no failures.

## 9. Difference from the TIGER version of 27 Nov

TIGER changes XPHM's internal inspiral coefficients (`NonGRDChi4`, `NonGRDChi6`). Those act only in XPHM's inspiral
region, which ends at 207 Hz in the 22 harmonic; above it the deviation stops accumulating. The new model applies the
same 2PN and 3PN phase on top of the finished waveform up to 458 Hz. Stopping the new phase at 207 Hz instead reproduces
TIGER's Fisher width:

| O4, likelihood to 458 Hz | Fisher $\sigma(A)$ |
|---|---|
| TIGER (inspiral coefficients, to 207 Hz) | 12.78 |
| new phase, stopped at 207 Hz | 12.81 |
| new phase, stopped at 300 Hz | 10.34 |
| new phase, stopped at 458 Hz (the model of the injection runs) | 8.02 |

So the two agree where they overlap, and the gain from 12.8 to 8.0 comes entirely from the band between 207 and 458 Hz.

## Checks

| Check | Result |
|---|---|
| Sum of the five harmonics vs full XPHM | $4\times10^{-16}$ |
| $\phi$ vs public IMRPhenomXAS_NRTidalv2 | $2\times10^{-4}$ rad |
| Stopped at 207 Hz vs TIGER (Fisher $\sigma_A$) | 12.81 vs 12.78 |
| $\ln L$ at the injection (dry run) | $\mathrm{SNR}^2/2$ minus the same constant as for TIGER |
| 4000 prior draws | 2 fallbacks, no failures |
