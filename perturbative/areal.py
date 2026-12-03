"""Invariant shell radii vs chi:  python3 areal.py N      (needs ernst_N{N}.pkl and nummp_N{N}.pkl)

The induced spatial metric on the shell (t = const) equals the AdS-side one at large k:
    dl^2 = R(y)^2 [ Y'(y)^2 dy^2/(1-Y^2) + (1-Y^2) dphi^2 ]
with R = 9/4 + sum a^{2m} sum_n rA{m}_{n} y^{2n},  Y = y (1 + (1-y^2) q),  q = sum a^{2m} sum_j dA{m}_{j} y^{2j}.
Quantities, all in units of the physical mass M:
  R_area = sqrt(Area/4pi),  Area = 2pi int R^2 Y' dy
  R_eq   = equatorial circumference / 2pi = R(0)
  R_pol  = meridian (pole-to-pole-and-back) length / 2pi = (1/pi) int R Y'/sqrt(1-Y^2) dy
Ergoregion of the shell's own exterior: on the shell g_tt = R^2 (Om^2 (1-Y^2) - At^2), so it reaches the equator
where Om/At = 1 (At = k*A, large-k AdS side).
Kerr comparisons: horizon R_area = sqrt(2 r+), R_eq = 2, R_pol = (1/pi) int_0^pi sqrt(r+^2 + chi^2 cos^2).
All a-series are truncated coefficient lists (mpmath, 30 digits); M, J read off the exterior on the axis term by term.
Results also saved to areal_N{N}.pkl.
"""
import sys, os, pickle, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sympy as sp, numpy as np, mpmath
from mpmath import mpf
mpmath.mp.dps = 30
T0 = time.time()
N = int(sys.argv[1]); K = N // 2
vals = {k: mpf(s) for k, s in pickle.load(open(f"nummp_N{N}.pkl", "rb")).items()}

# ---------------------------------------------------------------- truncated series (lists of length K+1)
Z = lambda: [mpf(0)] * (K + 1)
def mul(A, B): return [sum(A[i] * B[k - i] for i in range(k + 1)) for k in range(K + 1)]
def inv(A):
    out = Z(); out[0] = 1 / A[0]
    for k in range(1, K + 1): out[k] = -sum(A[j] * out[k - j] for j in range(1, k + 1)) / A[0]
    return out
def sqrt_(A):
    out = Z(); out[0] = mpmath.sqrt(A[0])
    for k in range(1, K + 1): out[k] = (A[k] - sum(out[j] * out[k - j] for j in range(1, k))) / (2 * out[0])
    return out
def compose(A, B):          # A(B(s)), B(0) = 0
    out = Z(); P = Z(); P[0] = mpf(1)
    for k in range(K + 1):
        out = [o + A[k] * p for o, p in zip(out, P)]; P = mul(P, B)
    return out

# ---------------------------------------------------------------- M, J from the exterior on the axis
x, y, Q = sp.symbols("x y Q")
def qpow(k, M_):            # (Q/z)^k = (artanh z / z)^k in powers z^{2m}
    base = [mpf(1) / (2 * m + 1) for m in range(M_ + 1)]; out = [mpf(1)] + [mpf(0)] * M_
    for _ in range(k): out = [sum(out[a] * base[m - a] for a in range(m + 1)) for m in range(M_ + 1)]
    return out
sub = {sp.Symbol(k): sp.Float(mpmath.nstr(v, 32), 32) for k, v in vals.items()}
def axis_coef(e, p):
    """coefficient of x^-p at large x of e(x, y = 1, Q), with the mode values substituted"""
    tot = mpf(0)
    for t in sp.Add.make_args(sp.expand(sp.sympify(e).subs(y, 1))):
        c, rest = t.as_independent(x, Q); pw = rest.as_powers_dict(); k = int(pw.get(Q, 0)); i = int(pw.get(x, 0))
        twom = p - k + i                        # Q^k x^i -> z^{k - i + 2m}
        if twom < 0 or twom % 2: continue
        tot += mpf(str(sp.N(c.xreplace(sub), 32))) * qpow(k, twom // 2)[twom // 2]
    return tot
_, _, modes, Ue, Ve = pickle.load(open(f"ernst_N{N}.pkl", "rb"))
Mt = [mpf(1)] + [axis_coef(Ue[2 * k], 1) for k in range(1, K + 1)]          # M(t), t = a^2
Jt = [-axis_coef(Ve[2 * k + 1], 2) for k in range(K)] + [mpf(0)]             # J/a in t (known to t^{K-1})
print(f"M, J done ({time.time()-T0:.0f}s)", flush=True)
# chi/a = phi(t);  a = chi psi(s), s = chi^2, psi = 1/phi(s psi^2)
phi = mul(Jt, inv(mul(Mt, Mt))); psi = Z(); psi[0] = mpf(1)
for _ in range(K + 2): psi = inv(compose(phi, [mpf(0)] + mul(psi, psi)[:K]))
t_of_s = [mpf(0)] + mul(psi, psi)[:K]
in_s = lambda A: compose(A, t_of_s)

# ---------------------------------------------------------------- embedding: series in t of y-polynomials
L = 2 * N + 4
P0 = lambda: [mpf(0)] * L
def ypoly(cs):
    p = P0()
    for n, c in enumerate(cs): p[2 * n] = c
    return p
def pmul(p1, p2):
    out = P0()
    for i, u in enumerate(p1):
        if u:
            for j, w in enumerate(p2):
                if w and i + j < L: out[i + j] += u * w
    return out
padd = lambda *ps: [sum(c) for c in zip(*ps)]
def lmul(A, B): return [padd(P0(), *[pmul(A[i], B[k - i]) for i in range(k + 1)]) for k in range(K + 1)]
deriv = lambda p: [p[i + 1] * (i + 1) for i in range(L - 1)] + [mpf(0)]
one = ypoly([1]); yv = P0(); yv[1] = mpf(1); oms = ypoly([1, -1]); zero = P0()
Rl = [ypoly([mpf(9) / 4])] + [ypoly([vals[f"rA{m}_{n}"] for n in range(m + 1)]) for m in range(1, K + 1)]
ql = [zero] + [ypoly([vals[f"dA{m}_{j}"] for j in range(m)]) for m in range(1, K + 1)]
Yl = [yv] + [pmul(yv, pmul(oms, ql[m])) for m in range(1, K + 1)]
Ypl = [deriv(p) for p in Yl]
# 1/sqrt(1-Y^2) = (1-y^2)^(-1/2) S,  S = (1 - y^2 g)^(-1/2),  g = 2q + (1-y^2) q^2
q2 = lmul(ql, ql); y2g = [pmul(ypoly([0, 1]), padd([2 * c for c in ql[m]], pmul(oms, q2[m]))) for m in range(K + 1)]
S = [one] + [zero] * K; term = [one] + [zero] * K
for j in range(1, K + 1):
    term = lmul(term, y2g); cj = mpmath.binomial(2 * j, j) / mpf(4)**j
    S = [padd(s, [cj * c for c in tj]) for s, tj in zip(S, term)]
integ = lambda p: sum(p[i] * 2 / mpf(i + 1) for i in range(0, L, 2))                          # int_{-1}^{1}
cheb = lambda p: sum(p[i] * mpmath.binomial(i, i // 2) / mpf(2)**i for i in range(0, L, 2))     # (1/pi) int p/sqrt(1-y^2)
area = [2 * mpmath.pi * integ(p) for p in lmul(lmul(Rl, Rl), Ypl)]
merid = [cheb(p) for p in lmul(lmul(Rl, Ypl), S)]
Req = [p[0] for p in Rl]
At = [mpf(4) / 27] + [vals[f"AA{m}"] for m in range(1, K + 1)]
Om = [vals[f"OmA{2 * m + 1}"] for m in range(K)] + [mpf(0)]                                    # Omega/a in t
iM = inv(Mt)
coef = {"area": in_s(mul(sqrt_([c / (4 * mpmath.pi) for c in area]), iM)), "eq": in_s(mul(Req, iM)), "pol": in_s(mul(merid, iM))}
ergo = mul(in_s(mul(Om, inv(At))), psi)          # Omega/At = chi * (series in chi^2)
print(f"series done ({time.time()-T0:.0f}s)", flush=True)
coef = {k: [float(c) for c in v] for k, v in coef.items()}
for k, c in coef.items(): print(f"R_{k}/M coefficients in chi^2:", c, " ratios:", [c[i + 1] / c[i] for i in range(1, K)])

def pade(c, Lp, Mm):
    A = np.array([[c[Lp + i - j] if 0 <= Lp + i - j < len(c) else 0 for j in range(Mm)] for i in range(Mm)])
    q = [1] + list(np.linalg.solve(A, [-c[Lp + 1 + i] for i in range(Mm)]))
    p = [sum(c[k - j] * q[j] for j in range(0, min(k, Mm) + 1)) for k in range(Lp + 1)]
    return lambda t: np.polyval(p[::-1], t) / np.polyval(q[::-1], t)
for k, c in coef.items():
    for (Lp, Mm) in [(K // 2, K - K // 2), (K - 1, 1), (1, K - 1)]:
        Pf = pade(c, Lp, Mm); print(f"{k:4s} Pade[{Lp}/{Mm}]: chi=1 {Pf(1.0):.4f}  0.9 {Pf(0.81):.4f}  0.8 {Pf(0.64):.4f}")
ec = [float(c) for c in ergo][:K]
grid = np.linspace(0, 1, 20001); rv = np.abs(grid * np.polyval(ec[::-1], grid**2))
chi_ergo = float(grid[np.argmax(rv >= 1)]) if (rv >= 1).any() else None
print("Omega/A_tilde at equator, coefficients of chi^odd:", ec)
print("g_tt = 0 on the shell equator at chi =", chi_ergo)
pickle.dump({"coef": coef, "ergo": ec, "chi_ergo": chi_ergo, "M": [str(c) for c in Mt], "J_over_a": [str(c) for c in Jt]},
            open(f"areal_N{N}.pkl", "wb"))

# ---------------------------------------------------------------- figure
xs = np.linspace(0, 1, 300); rp = 1 + np.sqrt(1 - xs**2)
kerr = {"area": np.sqrt(2 * rp), "eq": 2 * np.ones_like(xs),
        "pol": np.array([float(mpmath.quad(lambda th: mpmath.sqrt(r**2 + c**2 * mpmath.cos(th)**2), [0, mpmath.pi])) / np.pi for r, c in zip(rp, xs)])}
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
titles = {"area": r"areal radius $\sqrt{A/4\pi}$", "eq": "equatorial circumferential radius", "pol": "polar circumferential radius"}
for ax, k in zip(axs, ["area", "eq", "pol"]):
    c = coef[k]; t = xs**2
    ax.plot(xs, np.polyval(c[::-1], t), "C0-", lw=1.6, label=f"shell, series to $a^{{{N}}}$")
    ax.plot(xs, pade(c, K // 2, K - K // 2)(t), "C0--", lw=1.2, label="shell, Padé")
    ax.plot(xs, kerr[k], "k-", lw=1.5, label="Kerr horizon")
    if chi_ergo is not None: ax.axvline(chi_ergo, color="C3", ls=":", lw=1.2, label=f"ergoregion reaches shell, $\\chi\\approx${chi_ergo:.2f}")
    ax.set_title(titles[k], fontsize=10); ax.set_xlabel(r"$\chi = J/M^2$"); ax.set_xlim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower left")
axs[0].set_ylabel(r"$/M$"); axs[0].set_ylim(1.15, 2.35)
fig.tight_layout(); fig.savefig(f"areal_a{N}.png", dpi=160); print(f"figure written: areal_a{N}.png  (total {time.time()-T0:.0f}s)")
