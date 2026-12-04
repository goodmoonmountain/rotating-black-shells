# Pulsar-timing forecast for the quadrupole of Sgr A*

This folder asks how well a radio pulsar on a tight orbit around Sgr A\* would measure the ratio

$$
\kappa=\frac{M_2}{M_2^{\rm Kerr}}=-\frac{q}{\chi^2},\qquad q\equiv\frac{c^4M_2}{G^2M^3},
$$

which is $1$ for a Kerr black hole and $\kappa_{\rm shell}(\chi)$ for the black shell (1.166 at small spin, 1.016 at
$\chi=0.9$; `tidal_ads/figures/electromagnetic/multipoles_data.csv`). Here $\chi$ is the dimensionless spin; no
goodness-of-fit $\chi^2$ appears in this folder.

## What is solved

The pulsar is a test particle in the vacuum exterior of a body with mass $M$, spin $J=\chi M^2$ and quadrupole
$M_2=qM^3$. In harmonic coordinates ($G=c=1$) its acceleration is

$$
\ddot{\boldsymbol x}=-\frac{M}{r^2}\boldsymbol n+\boldsymbol a_{\rm 1PN}+\boldsymbol a_{\rm 2PN}
+\frac{2}{r^3}\Big[\boldsymbol v\times\boldsymbol J-3(\boldsymbol n\cdot\boldsymbol J)\,\boldsymbol v\times\boldsymbol n\Big]
+\nabla\!\left(\frac{M_2P_2(\boldsymbol n\cdot\hat{\boldsymbol s})}{r^3}\right),
$$

with the test-mass 1PN and 2PN Schwarzschild terms (Blanchet, LRR 2014, Eq. 219 at $\nu=0$), the Lense–Thirring term
of the linearised Kerr $g_{ti}$, and the Newtonian quadrupole. The orbit is integrated numerically (DOP853, relative
tolerance $10^{-13}$) for 5 yr, so every periodic and secular effect of these terms is kept.

The pulse arrival times are

$$
t_{\rm arr}=t_e+\hat{\boldsymbol n}_{\rm obs}\!\cdot\boldsymbol x(t_e)-2M\ln\!\big(r-\hat{\boldsymbol n}_{\rm obs}\!\cdot\boldsymbol x\big)+t_0,
\qquad \frac{d\tau}{dt}=1-U-\tfrac12v^2,
$$

(Roemer, leading Shapiro and Einstein delays), where the pulsar's proper time $\tau$ of pulse $N$ follows a spin
frequency and spin-down that are fitted. The Fisher matrix of the arrival times, with derivatives by central
differences, gives the $1\sigma$ errors.

Parameters (13): $t_0$, spin frequency and spin-down, $M$, $P_b$, $e$, the orbit's inclination $\theta$ to the
equator of the spin, its node $\Phi$ and pericentre $\psi$ on that equator, the initial mean anomaly, $\chi$,
$\kappa$, and the angle $\lambda$ between the spin and the line of sight. (A rotation about the line of sight is not
observable in timing and is fixed.)

Three analyses of the same data:

- **clean**: the full model above. This is the ideal case of a system free of perturbations by nearby stars.
- **periodic**: in addition, a rotation of the orbit linear and quadratic in time (the two observable components of
  each rotation vector) is fitted freely. It absorbs any secular precession and its first change, as unmodelled
  stellar perturbations would produce, so the spin and quadrupole come only from within-orbit signatures.
- **agnostic**: as *periodic*, and the amplitudes of the Einstein and Shapiro delays are free, as in a timing fit
  with independent post-Keplerian parameters. This is the most conservative case.

## Checks

- `validate_precession.py`: the secular rates of each force term agree with the textbook rates: Lense–Thirring node
  and pericentre to $5\times10^{-4}$ and $9\times10^{-4}$, quadrupole node and pericentre to $5\times10^{-5}$; the
  1PN+2PN pericentre advance agrees with $6\pi M/p+\tfrac{3\pi}{2}(18+e^2)(M/p)^2$ to 3PN order (the 2PN part to 1% at
  $a=1000M$).
- Step sizes: the forecast errors change by about 1–3% when all finite-difference steps change by a factor of 10.
- `validate_literature.py` → `results/validation_literature.md`: comparison with Liu et al. (2012) and Hu, Wang &
  Shao (2026).

## Files

`pulsar_timing.py` (model), `fisher_run.py` (one configuration), `scan.py` (grid, resumable), `plot_forecast.py` (figure and tables), `sky_to_spin.py` (angle conversion
for the Hu et al. comparison).

Run with `source ~/.venvs/blackshell/bin/activate && cd gw/pulsar_forecast && python3 scan.py --nproc 8`.

## Results (scan of 30 Nov 2026: 768 forecasts, 0 failed, 40 min on 8 cores)

Grid: $P_b=0.1,0.3,0.5$ yr, $e=0.5,0.8$, $\chi=0.2\ldots0.9$, 16 isotropic orientations; 260 weekly TOAs of 100 µs
over 5 yr. All errors scale linearly with the TOA error (×10 for 1 ms). Figure `results/pulsar_kappa.pdf`; every
number in `results/pulsar_kappa_data.{csv,md}`.

Separation of the black shell from Kerr, $(\kappa_{\rm shell}-1)/\sigma_\kappa$, median over orientations, at
$\chi=0.6$ (where it peaks) and at $\chi=0.9$:

| orbit | clean, $\chi=0.6$ | clean, $\chi=0.9$ | agnostic, $\chi=0.6$ | agnostic, $\chi=0.9$ |
|---|---|---|---|---|
| $P_b=0.1$ yr, $e=0.8$ | $1.2\times10^4$ | $5\times10^3$ | $1.5\times10^3$ | 450 |
| $P_b=0.1$ yr, $e=0.5$ | 340 | 150 | 60 | 20 |
| $P_b=0.3$ yr, $e=0.8$ | 240 | 110 | 76 | 30 |
| $P_b=0.3$ yr, $e=0.5$ | 8.4 | 3.7 | 1.7 | 0.7 |
| $P_b=0.5$ yr, $e=0.8$ | 38 | 17 | 11 | 4.6 |
| $P_b=0.5$ yr, $e=0.5$ | 2.8 | 1.2 | 0.5 | 0.2 |

Reading:

- The separation peaks near $\chi\approx0.6$ in every case. Below it the quadrupole $|M_2|\propto\chi^2$ is too small to
  measure well; above it the black-shell excess falls toward zero (17% at small spin, 1.6% at $\chi=0.9$).
- Eccentricity matters as much as period: an orbit with $e=0.8$ separates the shell from Kerr at many sigma for every
  period up to 0.5 yr, even in the agnostic analysis. With $e=0.5$ a period of 0.1 yr is needed for a clear test once
  secular precession is not trusted.
- The test survives a TOA error of 1 ms (separations ÷10) for $e=0.8$ and $P_b\le0.3$ yr in both analyses.
- Liu et al. (2012) argue that perturbations by nearby stars become important above $P_b\approx0.1$–$0.3$ yr; the
  agnostic column is the relevant one there.

Literature check (`results/validation_literature.md`):

- Hu, Wang & Shao (2026), full numerical model at $\chi=0.6$, $e=0.8$, 1 ms: our clean errors on $q$ and $\chi$ are
  within a factor of about 2 of theirs (ours smaller; they also fit proper motion and distance) at all three periods.
- Liu et al. (2012), TEMPO-style fit with free post-Keplerian parameters: our spin error at their reference orbit
  ($P_b=0.3$ yr, $e=0.5$) is $1.5\times10^{-3}$ (95%, clean) against their $1.0\times10^{-3}$. For the quadrupole our
  agnostic analysis matches their $P_b=0.5$ yr, $e=0.5$ value and is smaller at shorter periods, by a factor of 3 at
  0.3 yr and 20–100 at 0.1 yr and $e=0.8$. Their errors depend only weakly on the period, whereas both our model and
  Hu et al. find the steep dependence expected from the stronger field and the larger number of orbits; we read the
  difference as the limitation of their first-order, phenomenological quadrupole model.

Not included: lensing and the frame-dragging and quadrupole terms in the propagation delay, 2PN Einstein and Shapiro
delays, proper motion, red timing noise, and the perturbing stars themselves (stood in for by the agnostic analysis).
Stellar-mass black holes are not computed: the quadrupole signal scales as $(GM/c^2a)^2$ and is out of reach except
in extreme systems (Liu, Eatough, Wex & Kramer 2014, MNRAS 445, 3115).
