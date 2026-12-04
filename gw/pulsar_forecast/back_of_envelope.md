# Back-of-envelope: how big is the black-shell quadrupole in pulsar timing?

A rough analytic estimate to compare with the Fisher forecast (`README.md`). The numbers come from
`back_of_envelope.py` → `results/back_of_envelope.md`. Units are $G=c=1$; $M=4.3\times10^6~M_\odot$, so $GM/c^3=21.2$ s.
Here $\chi$ is the spin.

## 0. The pictures and the symbols

**The black hole.**

- $M$: its mass, $4.3\times10^6~M_\odot$.
- $\hat s$: the unit vector along its spin axis. The plane through Sgr A\* perpendicular to $\hat s$ is the *equator of
  the spin* (grey disc).
- $\chi$: the dimensionless spin, $J=\chi M^2$. (No goodness-of-fit $\chi^2$ appears in this note.)
- $M_2$: the mass quadrupole moment, written as $M_2=qM^3$. For Kerr $q=-\chi^2$. For the black shell
  $q=-\kappa\chi^2$ with $\kappa=M_2/M_2^{\rm Kerr}$ slightly above 1; $\kappa-1=0.079$ at $\chi=0.6$.

<p><img src="results/sketch_orbit_where.png" width="49%" alt="Picture 1"> <img src="results/sketch_orbit_pulsar.png" width="49%" alt="Picture 2"></p>

*Left, Picture 1: the orbit in space, seen nearly edge-on: its tilt $\theta$ against the spin axis, its node $\Omega$, the pulsar's direction $\vartheta$ and height $z$, and the turning $\Delta\Omega$ of the plane about $\hat s$ (dashed orange, hugely exaggerated; in reality about $10^{-7}$ rad per orbit). Right, Picture 2: the same orbit seen face-on, from along $\hat h$: the size and shape of the ellipse ($a$, $p$), where the pulsar is on it ($r$, $f$, $u$), the pericentre angle $\omega$, and the turning $\Delta\omega$ of the ellipse within its plane.*

**Where the orbit lies.**

- $\hat h$: the unit normal to the orbital plane, along the orbital angular momentum.
- $\theta$: the angle between $\hat s$ and $\hat h$. It is also the tilt of the orbital plane against the spin
  equator. It is fixed over one orbit.
- *Node line*: the line where the orbital plane cuts the spin equator. The *ascending node* is the end where the
  pulsar crosses the equator going upward.
- $\Omega$: the angle in the spin equator from a fixed reference direction to the ascending node. It says how the
  orbital plane is turned about $\hat s$.
- $\omega$: angle from the node line to the pericentre, the closest point (Picture 2).

**How the orbit turns.**

- $\Delta\Omega$: the change of $\Omega$ in one orbit, a turning of the orbital plane about $\hat s$.
- $\Delta\omega$: the change of $\omega$ in one orbit, a turning of the ellipse within its plane, about $\hat h$.
- $\Delta\phi_Q$: the total angle by which the quadrupole turns the orbit in one orbit (Section 1).
- $\Delta\phi_{\rm LT}$: the same for frame dragging (Lense–Thirring), which comes from the spin itself.

**The shape and size of the orbit.** The orbit is an ellipse with Sgr A\* at one focus.

- $a$: the semi-major axis, from the centre of the ellipse to the pericentre.
- $e$: the eccentricity. The closest and farthest distances from Sgr A\* are $a(1-e)$ and $a(1+e)$.
- $p=a(1-e^2)$: distance at $f=90^\circ$ (Picture 2). The effects below scale as powers of $M/p$.
- $r$: the pulsar's current distance from Sgr A\*.
- $P_b$: the orbital period. $n=2\pi/P_b=\sqrt{M/a^3}$ is the mean angular rate (Kepler's third law).

**Where the pulsar is on the orbit.**

- $f$: angle from the pericentre to the pulsar (Picture 2). The distance is $r=p/(1+e\cos f)$.
- $u=\omega+f$: angle from the node line to the pulsar (Picture 2).
- $\vartheta$: the angle from $\hat s$ to the pulsar's current position $\mathbf x$, $\cos\vartheta=\mathbf
  x\cdot\hat s/r$. It changes as the pulsar moves. Do not confuse it with $\theta$, which belongs to the orbit.
- $z$: the pulsar's height above the spin equator. From the picture, $z=r\sin\theta\sin u$, so
  $\cos\vartheta=z/r=\sin\theta\sin u$. On the node line ($u=0^\circ$, $180^\circ$) the pulsar is in the equator and
  $\vartheta=90^\circ$. At its highest point ($u=90^\circ$) $\vartheta=90^\circ-\theta$; at its lowest point
  ($u=270^\circ$) $\vartheta=90^\circ+\theta$.

![timing](results/sketch_timing.png)

*Picture 3: why a turning of the orbit changes the arrival time, seen in the orbital plane.*

**The observation.**

- $\hat n$: the unit vector from Sgr A\* toward the observer (the line of sight).
- TOA: a pulse time of arrival. $N$ TOAs, each with error $\sigma$, are taken over a time $T$.
  $N_{\rm orb}=T/P_b$ is the number of orbits observed.
- $\delta t$: a change of an arrival time. A shift $\delta\mathbf x$ of the pulsar changes the light travel time by
  $\delta t=\hat n\cdot\delta\mathbf x/c$ (the Roemer delay). If the orbit turns by a small angle $\delta\phi$, the
  pulsar moves by about $r~\delta\phi$, so $\delta t\sim(a/c)~\delta\phi$.

## 1. What the quadrupole does to the orbit

The quadrupole adds a term to the Newtonian potential per unit mass,

$$
\Phi=-\frac{M}{r}-\frac{M_2\,P_2(\cos\vartheta)}{r^3},\qquad P_2(x)=\tfrac12(3x^2-1),
$$

where $P_2$ is the second Legendre polynomial. For Kerr $q<0$, so $M_2<0$ and the body is oblate. The extra term is
small, so its effect over many orbits follows from its average over one unperturbed (Kepler) ellipse, called the disturbing
function, $R=\langle M_2P_2(\cos\vartheta)/r^3\rangle$. Here $\langle\cdot\rangle$ is the average over one orbital
period in time.

**Averaging over the orbit.** We need the average of $P_2(\cos\vartheta)/r^3$ with $\cos\vartheta=\sin\theta\sin u$.
The pulsar sweeps $f$ at the rate $df/dt=\sqrt{Mp}/r^2$ (conservation of angular momentum), so $dt=r^2df/\sqrt{Mp}$. With
$r=p/(1+e\cos f)$ the time average of $r^{-3}$ is

$$
\Big\langle\frac{1}{r^3}\Big\rangle=\frac{1}{a^3(1-e^2)^{3/2}},
$$

and the average of $\sin^2u$ with weight $r^{-3}~dt\propto(1+e\cos f)~df$ is exactly $\tfrac12$. Hence
$\langle P_2\rangle=\tfrac34\sin^2\theta-\tfrac12=\tfrac14(1-3\cos^2\theta)$ and

$$
R=\frac{M_2\,(1-3\cos^2\theta)}{4\,a^3(1-e^2)^{3/2}} .
$$

**Lagrange's planetary equations.** The numbers $a$, $e$, $\theta$, $\Omega$, $\omega$ of Section 0 (the *orbital
elements*) fix the ellipse. A small extra potential makes them drift slowly. Lagrange's planetary equations give that
drift from $R$; a dot denotes the rate of change averaged over one orbit (the *secular* rate). $R$ does not depend on
$\Omega$ or $\omega$, so $a$, $e$ and $\theta$ do not drift. Only the node and the pericentre move:

$$
\dot\Omega=\frac{1}{na^2\sqrt{1-e^2}\,\sin\theta}\frac{\partial R}{\partial\theta},\qquad
\dot\omega=\frac{\sqrt{1-e^2}}{na^2e}\frac{\partial R}{\partial e}-\frac{\cos\theta}{na^2\sqrt{1-e^2}\,\sin\theta}\frac{\partial R}{\partial\theta}.
$$

Using $\partial R/\partial\theta=\tfrac32M_2\cos\theta\sin\theta/[a^3(1-e^2)^{3/2}]$ and
$\partial R/\partial e=3eR/(1-e^2)$, then multiplying by the period $2\pi/n$ and using $n^2a^3=M$, gives per orbit

$$
\Delta\Omega=3\pi\,q\cos\theta\left(\frac{M}{p}\right)^2,\qquad
\Delta\omega=-\frac{3\pi}{2}\,q\,(5\cos^2\theta-1)\left(\frac{M}{p}\right)^2,\qquad p=a(1-e^2).
$$

These are the rates the code is checked against (`validate_precession.py`, agreement to $5\times10^{-5}$). For
Kerr ($q<0$) and a prograde orbit ($\cos\theta>0$: the pulsar goes round in the same sense as the hole spins),
$\Delta\Omega<0$: the node moves backward, as for a satellite around the oblate Earth. For an orbit in the spin equator ($\theta=0$) the
node is undefined and only the sum $\varpi=\omega+\Omega$, the direction of the pericentre, is meaningful; and $\Delta\varpi=-3\pi q(M/p)^2=+3\pi\chi^2(M/p)^2$, the known
$\chi^2$ term of the Kerr equatorial pericentre advance.

**Total turning angle.** Per orbit the orbit turns by $\Delta\Omega$ about the spin axis $\hat s$ and by $\Delta\omega$
about its own normal $\hat h$, where $\hat s\cdot\hat h=\cos\theta$. A small rotation by an angle $\alpha$ about a
unit vector $\hat k$ can be written as the vector $\alpha\hat k$, and small rotations add as vectors. The size of the
combined rotation is therefore

$$
\Delta\phi_Q=\big|\Delta\Omega\,\hat s+\Delta\omega\,\hat h\big|
=\pi|q|\left(\frac{M}{p}\right)^2\sqrt{\tfrac94-\tfrac92\cos^2\theta+\tfrac{45}{4}\cos^4\theta}.
$$

The square root is $\tfrac32$ for a polar orbit ($\theta=90^\circ$), at least 1.34 (at $\cos^2\theta=0.2$), 3 for an equatorial orbit
($\theta=0$), and $\sqrt3=1.73$ in the root-mean-square average over all directions of $\hat h$ relative to $\hat s$. Therefore

$$
\Delta\phi_Q\simeq\frac{3\pi}{2}\,|q|\left(\frac{M}{p}\right)^2\times F(\theta),\qquad 0.9\le F\le2,\quad F_{\rm rms}=1.15 .
$$

Only the two components of this rotation that are perpendicular to the line of sight change the arrival times. That
is another factor of order 1, and the estimate below leaves it out. The black shell's $q$ differs from the Kerr value by
$\delta q=(\kappa-1)~\chi^2$ in size, which is
$0.079\times0.36=0.029$ at $\chi=0.6$. So the black shell turns the orbit by an extra

$$
\delta\Delta\phi_Q\simeq\frac{3\pi}{2}\,\delta q\left(\frac{M}{p}\right)^2
$$

per orbit. For $p\approx600M$ (a period of 0.1 yr with $e=0.5$) this is $3.5\times10^{-7}$ rad.

## 2. What that does to the arrival times

The pulse arrival time contains the light travel time across the orbit, $\hat n\cdot\mathbf x/c$ (the Roemer delay;
Picture 3). That delay has an amplitude of $a/c\sim 2\times10^4$–$5\times10^4$ s. If the orbit turns by an angle
$\delta\phi$, the delay changes by about $(a/c)~\delta\phi$. The extra turning adds up over the
$N_{\rm orb}=T/P_b$ orbits observed, so after $T=5$ yr

$$
\delta t\simeq\frac{a}{c}\,N_{\rm orb}\,\frac{3\pi}{2}\,\delta q\left(\frac{M}{p}\right)^2 .
$$

A drift of size $\delta t$ is measured with $N$ arrival times of error $\sigma$ at a signal-to-noise ratio (S/N) of
about

$$
{\rm S/N}\simeq\frac{\delta t}{\sigma}\sqrt{\frac{N}{24}}
$$

($\sqrt{12}$ for a linear trend, $\sqrt2$ because the delay oscillates around the orbit).

## 3. Numbers ($\chi=0.6$, $\sigma=100~\mu$s, $N=261$ weekly TOAs, 5 yr)

| $P_b$ [yr] | $e$ | $p/M$ | $a/c$ [s] | orbits | $\delta\Delta\phi_Q$ per orbit | $\Delta\phi_{\rm LT}$ per orbit | $\delta t$ after 5 yr | simple S/N | Fisher, clean | Fisher, agnostic |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.5 | 619 | 17 500 | 50 | $3.5\times10^{-7}$ | $4.9\times10^{-4}$ | 310 ms | $1\times10^4$ | 340 | 60 |
| 0.1 | 0.8 | 297 | 17 500 | 50 | $1.5\times10^{-6}$ | $1.5\times10^{-3}$ | 1.3 s | $4\times10^4$ | $1.2\times10^4$ | 1500 |
| 0.3 | 0.5 | 1288 | 36 400 | 17 | $8\times10^{-8}$ | $1.6\times10^{-4}$ | 49 ms | 1600 | 8 | 1.7 |
| 0.3 | 0.8 | 618 | 36 400 | 17 | $3.5\times10^{-7}$ | $4.9\times10^{-4}$ | 210 ms | 7000 | 240 | 76 |
| 0.5 | 0.5 | 1810 | 51 100 | 10 | $4\times10^{-8}$ | $1.0\times10^{-4}$ | 21 ms | 700 | 2.8 | 0.5 |
| 0.5 | 0.8 | 869 | 51 100 | 10 | $1.8\times10^{-7}$ | $2.9\times10^{-4}$ | 90 ms | 3000 | 38 | 11 |

The last two columns are the separations $(\kappa-1)/\sigma_\kappa$ from the full Fisher forecast (`README.md`):
the distance of the black shell from Kerr in units of the forecast error $\sigma_\kappa$ on $\kappa$. *Clean*
uses the full timing model; *agnostic* also leaves the slow turning of the orbit and the amplitudes of the Einstein delay (the
pulsar's clock running slow deep in the potential) and the Shapiro delay (the extra light travel time past the hole)
free.

## 4. Reading

**The effect is large.** The black shell's extra quadrupole moves the arrival times by tens of milliseconds to a
second over 5 yr, against 0.1 ms timing. On its own it would be detectable for every orbit.

**What reduces it is frame dragging.** Frame dragging turns the orbit by $\Delta\phi_{\rm LT}\simeq4\pi\chi(M/p)^{3/2}$
per orbit, 1000 to 2500 times more than the black-shell excess. It turns the orbit in a similar way: both make the
orbital plane precess about the spin axis. Neither the spin nor the direction of the spin axis is known in advance;
both are fitted from the same data. To a first approximation, the black-shell excess looks like a Kerr hole whose spin
is larger by

$$
\delta\chi_{\rm mimic}\simeq\frac{\delta\Delta\phi_Q}{\Delta\phi_{\rm LT}/\chi},
$$

which is $2.5\times10^{-4}$–$6\times10^{-4}$. The black shell is therefore told apart only through the parts of the
signal that differ in shape:

- how the precession depends on the angle between the orbit and the spin ($\propto\cos\theta$ for frame dragging,
  $\propto 5\cos^2\theta-1$ for the quadrupole);
- how it is distributed within each orbit;
- the different powers of $M/p$.

That is why the full Fisher numbers lie 30–250 times below the simple S/N. The loss is smallest for close, eccentric
orbits, where $(M/p)^{1/2}$ is largest and the pericentre passage is sharp.

**Check that this is the reason.** I reran the Fisher matrix for 4 orientations per orbit and fixed different sets of
parameters. With $\kappa$ the only orbital unknown, the Fisher error on $q$ agrees with the simple estimate above
within a factor of 1–2.5. Fixing just the spin and its direction already recovers most of the gap, for example
$\sigma_q=7\times10^{-3}\to4\times10^{-5}$ at $P_b=0.3$ yr, $e=0.5$ (clean).

**In short:** to order of magnitude, the quadrupole signal itself is easily observable. The real test is whether a
given orbit lets the timing separate it from frame dragging with the spin left free. That works for $e\approx0.8$ up
to $P_b=0.5$ yr, and for $e=0.5$ only at $P_b\approx0.1$ yr.
