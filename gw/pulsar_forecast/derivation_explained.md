# The quadrupole and pulsar timing, step by step

This note explains [back_of_envelope.md](back_of_envelope.md) at undergraduate level. The symbols are defined in the
pictures at the top of that note. Units: $G=c=1$, so a mass is also a length ($GM/c^2$) and a time ($GM/c^3$). For
Sgr A\*, $M=4.3\times10^6~M_\odot$ is 6.3 million km, or 21 s.

## Step 1. Without the quadrupole the orbit does not turn

Around a point mass, Newton's $1/r^2$ force gives a closed ellipse with Sgr A\* at one focus (Picture 2). We describe
it in polar coordinates centred on Sgr A\*:

$$
r(f)=\frac{p}{1+e\cos f}.
$$

- $r$ is the distance of the pulsar from Sgr A\*.
- $f$ is the polar angle of the pulsar, measured from the pericentre, the point closest to Sgr A\*. So $f=0$ at the
  pericentre and $f=180^\circ$ at the farthest point. (Astronomers call $f$ the *true anomaly*.)
- $e$ is the eccentricity: $e=0$ is a circle, $e$ close to 1 a long thin ellipse.
- $p$ is the distance at $f=90^\circ$. It is related to the semi-major axis $a$ (half the long axis) by $p=a(1-e^2)$.
  The closest approach is $r(0)=a(1-e)$.

The pulsar comes back to the same pericentre every orbit, and the plane of the orbit stays fixed. Any change in
direction of the orbit from one revolution to the next is caused by something extra.

## Step 2. A spinning hole is flattened, and that adds a small force

A spinning body bulges at its equator. Seen from far away, it pulls a little more toward its equator than a point
mass would. In the potential this is one extra term:

$$
\Phi=-\frac{M}{r}-\frac{M_2\,P_2(\cos\vartheta)}{r^3},\qquad P_2(x)=\tfrac12(3x^2-1).
$$

- $\vartheta$ is the angle between the spin axis and the pulsar (Picture 1).
- $\chi$ is the dimensionless spin: the hole's angular momentum is $J=\chi M^2$, with $0\le\chi<1$.
- $M_2=qM^3$ is the quadrupole moment, which measures the flattening. For Kerr $q=-\chi^2$, which is negative because the hole is flattened.
- The black shell has $q=-\kappa\chi^2$ with $\kappa$ slightly larger than 1. At $\chi=0.6$ it is flattened 7.9% more
  than Kerr.

## Step 3. The size of the effect, in one line

Compare the extra force with Newton's force at the pulsar's distance, which is about $p$:

$$
\frac{\text{quadrupole force}}{\text{Newton force}}\sim\frac{M_2/r^4}{M/r^2}=q\left(\frac{M}{r}\right)^2\sim q\left(\frac{M}{p}\right)^2 .
$$

A small extra force that acts over a whole orbit turns the orbit by roughly $2\pi$ times this ratio. So we expect a
turning per orbit of about $q(M/p)^2$ times a number of order a few. Everything below only fixes that number.

For a pulsar with $p=600M$ this ratio is $q/360~000$. The orbit turns by a tiny angle each time, but the angle adds
up orbit after orbit.

## Step 4. Average the extra potential over one orbit

The extra force is tiny, so over a single orbit the pulsar follows the ellipse almost exactly. What matters over many
orbits is the average of the extra potential over one ellipse:

$$
R=\Big\langle\frac{M_2P_2(\cos\vartheta)}{r^3}\Big\rangle .
$$

This needs two averages.

**The average of $1/r^3$.** The average over time is $\frac1{P_b}\oint dt/r^3$, where $P_b$ is the orbital period.
It is easier to integrate over the angle $f$ than over time. The pulsar's angular momentum per unit mass is constant,
$L=r^2~df/dt$, and for an ellipse $L=\sqrt{Mp}$. So $dt=r^2~df/L$, and with $r(f)$ from Step 1

$$
\Big\langle\frac1{r^3}\Big\rangle=\frac1{P_b}\oint\frac{dt}{r^3}=\frac1{P_bL}\oint\frac{df}{r}
=\frac1{P_bL}\oint\frac{1+e\cos f}{p}\,df=\frac{2\pi}{P_bLp}=\frac{1}{a^3(1-e^2)^{3/2}} .
$$

The last step uses Kepler's third law, $P_b=2\pi\sqrt{a^3/M}$, and $p=a(1-e^2)$.

**The average of the angular part.** Two more angles are needed here (Pictures 1 and 2). $\theta$ is the tilt of the
orbital plane against the spin's equator. $u$ is the pulsar's angle within the orbital plane, measured from the line
where the orbit crosses the equator (the node line); $u=\omega+f$, where $\omega$ is the angle from the node line to
the pericentre. The pulsar's height above the spin equator is then $z=r\sin\theta\sin u$, so
$\cos\vartheta=z/r=\sin\theta\sin u$. Over one orbit $\sin^2u$ averages to $\tfrac12$. Therefore

$$
\langle P_2\rangle=\tfrac32\cdot\tfrac12\sin^2\theta-\tfrac12=\tfrac14\left(1-3\cos^2\theta\right).
$$

Together:

$$
R=\frac{M_2\,(1-3\cos^2\theta)}{4\,a^3(1-e^2)^{3/2}} .
$$

The averaged potential depends on the tilt $\theta$ of the orbit, but not on $\omega$ or on $\Omega$, the angle in the
spin equator from a fixed reference direction to the node line (Picture 1). These two angles are the directions in
which the orbit points.

## Step 5. The orbit precesses like a gyroscope

$R$ is an energy that depends on the tilt $\theta$. A tilt-dependent energy means a torque, $\partial R/\partial\theta$,
on the orbit. The orbit carries angular momentum $L=\sqrt{Mp}$ along $\hat h$, the unit vector perpendicular to the orbital plane;
$\hat s$ is the unit vector along the hole's spin axis, and $\theta$ is the angle between them (Picture 1). A torque perpendicular to an angular
momentum does not change its size or its tilt. It makes it precess, like a spinning top under gravity. Here $\hat h$
goes round the spin axis $\hat s$, so the node angle $\Omega$ grows at the rate

$$
\dot\Omega=\frac{1}{L\sin\theta}\,\frac{\partial R}{\partial\theta}.
$$

(This is the first of Lagrange's planetary equations. In textbooks $L$ appears as $na^2\sqrt{1-e^2}$, which is the same
thing.)

With $\partial R/\partial\theta=\tfrac32M_2\sin\theta\cos\theta/[a^3(1-e^2)^{3/2}]$, multiplying by the period $P_b$
gives the turning per orbit:

$$
\Delta\Omega=3\pi\,q\cos\theta\left(\frac{M}{p}\right)^2 .
$$

The same reasoning with the derivative with respect to $e$ (which changes the shape of the ellipse) gives the turning
of the pericentre within the plane:

$$
\Delta\omega=-\frac{3\pi}{2}\,q\,(5\cos^2\theta-1)\left(\frac{M}{p}\right)^2 .
$$

Both are exactly the form guessed in Step 3, $q(M/p)^2$ times a number. The numerical orbit integrator in this folder
reproduces both rates to $5\times10^{-5}$ (`validate_precession.py`).

## Step 6. The total turning, and the black shell's extra part

The plane turns about $\hat s$ (Picture 1) and the ellipse turns within the plane (Picture 2). Adding the two turnings
gives a total angle per orbit

$$
\Delta\phi_Q\simeq\frac{3\pi}{2}\,|q|\left(\frac{M}{p}\right)^2\times F,
$$

where $F$ lies between 0.9 and 2 depending on the tilt $\theta$.

We only care about the difference between the black shell and Kerr, $\delta q=(\kappa-1)\chi^2=0.029$ at $\chi=0.6$.
For $p=600M$:

$$
\delta\Delta\phi_Q\simeq\frac{3\pi}{2}\times0.029\times\left(\frac1{600}\right)^2\approx3.5\times10^{-7}\ \text{rad per orbit.}
$$

## Step 7. From a turned orbit to a shifted pulse

Picture 3. The pulse has to cross the orbit to reach us. Its arrival time contains the light travel time
$\hat n\cdot\mathbf x/c$ (the Roemer delay). If the orbit is turned by $\delta\phi$, the pulsar sits about
$r~\delta\phi$ away from where it would have been, and the pulse arrives earlier or later by

$$
\delta t\sim\frac{a}{c}\,\delta\phi .
$$

For a 0.1 yr orbit, $a/c\approx17~500$ s. The turning adds up: after $N_{\rm orb}$ orbits it is $N_{\rm orb}$ times
larger. Over 5 yr (50 orbits):

$$
\delta t\approx17\,500\ \text{s}\times50\times3.5\times10^{-7}\approx0.3\ \text{s}.
$$

## Step 8. Is that measurable?

Each arrival time is measured to about $\sigma=100~\mu$ s, and there are $N=261$ of them (weekly for 5 yr). A slow
drift of size $\delta t$ stands out from the noise at a signal-to-noise ratio of about

$$
\text{S/N}\simeq\frac{\delta t}{\sigma}\sqrt{\frac{N}{24}}\approx\frac{0.3\ \text{s}}{10^{-4}\ \text{s}}\times3.3\approx10^4 .
$$

The $\sqrt{N}$ is the usual gain from averaging many measurements. The 24 accounts for fitting a straight-line drift
(a factor 12) and for the delay going up and down around the orbit (a factor 2).

So the black shell's extra flattening changes the arrival times by far more than the timing error.

## Step 9. The catch: frame dragging looks almost the same

The spin itself also turns the orbit, through frame dragging (the Lense–Thirring effect). By the same kind of
estimate, that turning is $\Delta\phi_{\rm LT}\sim4\pi\chi(M/p)^{3/2}$ per orbit, about 1000 times larger than the
black shell's extra part. It also turns the plane about $\hat s$.

The spin $\chi$ and the direction of $\hat s$ are not known in advance; they are fitted from the same data. A slightly
larger spin (by a few $\times10^{-4}$) produces almost the same extra turning as the black shell's extra flattening.
The two can only be told apart through the small ways in which they differ:

- how the turning depends on the tilt: $\cos\theta$ for frame dragging, $5\cos^2\theta-1$ for the quadrupole;
- how the turning is spread over one orbit;
- how it grows with closeness: $(M/p)^{3/2}$ against $(M/p)^2$.

That is why the full forecast, which fits everything at once, gives separations 30 to 250 times smaller than the
S/N of Step 8. It still gives many sigma for the closest and most eccentric orbits; see the table in
[back_of_envelope.md](back_of_envelope.md).
