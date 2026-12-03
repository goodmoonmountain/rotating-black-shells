"""Copy of perturbative/multipoles.py extended to J5 and M6 (JMAX 6, FHP through n = 6 from fhp6.py), for the paper's
statements on J5/J5^Kerr and M6/M6^Kerr (Sec. multipoles). Run inside perturbative/results/ (reads nummp_N{N}.pkl and
ernst_N{N}.pkl there):   python3 ../checks/multipoles6.py N     (N = 14: about 3 min)
Writes multipoles6_N{N}.pkl (ratios to Kerr as series in chi^2, keys M2 J3 M4 J5 M6), aseries_N{N}.pkl (the a-series of M, J,
P2, J3, sigma = 1, read by checks/series_radius.py) and multipoles6_a{N}.png; prints the ratios at a few spins and checks that
M2..J5 agree with the production multipoles_N{N}.pkl.  python3 ../checks/multipoles6.py N plot  -> only redraw.
Geroch-Hansen multipoles of the shell's exterior vs spin, compared with Kerr.
Axis data: xi(y=1, x) = sum_j m_j x^-(j+1) (sigma = 1, Weyl z = x on the axis), m_j as a-series from the exact exterior
with the junction's mode values; P_n = M_n + i J_n from Fodor-Hoenselaers-Perjes.
Ratios to Kerr with the same M and J:  P_n M^(n-1) / P_1^n  (= 1 for Kerr), as series in chi^2.
Validation of the n = 5, 6 relations: qm_multipoles6.py (Kerr and Quevedo-Mashhoon/Erez-Rosen), hansen.py/fit_p6.py."""
import sys, os, pickle, numpy as np, mpmath, sympy as sp
from mpmath import mpf, mpc
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)   # perturbative/checks (fhp6.py)
from fhp6 import fhp
mpmath.mp.dps = 30
N = int(sys.argv[1])
x, y, Q = sp.symbols("x y Q")
def qpow(k, M_):
    base = [mpf(1) / (2 * m + 1) for m in range(M_ + 1)]; out = [mpf(1)] + [mpf(0)] * M_
    for _ in range(k): out = [sum(out[a] * base[m - a] for a in range(m + 1)) for m in range(M_ + 1)]
    return out
def axis_coefs(e, pmax):
    """coefficients of x^-p, p = 1..pmax, of e(x, y=1, Q) at large x"""
    out = [mpf(0)] * (pmax + 1)
    for t in sp.Add.make_args(sp.expand(sp.sympify(e).subs(y, 1))):
        c, rest = t.as_independent(x, Q); pw = rest.as_powers_dict(); k = int(pw.get(Q, 0)); i = int(pw.get(x, 0))
        cv = None
        for p in range(1, pmax + 1):
            twom = p - k + i
            if twom < 0 or twom % 2: continue
            if cv is None: cv = mpf(str(sp.N(c.xreplace(sub), 32)))
            out[p] += cv * qpow(k, twom // 2)[twom // 2]
    return out

def chi_1pct(c, tol=0.01):
    """largest chi up to which |last term + geometric tail| < tol * |value| (tail ratio from the last two coefficients)"""
    if len(c) < 3: return None
    r = abs(c[-1] / c[-2])
    for ch in np.linspace(0, 1, 2001):
        s2 = ch * ch; v = np.polyval(c[::-1], s2); last = abs(c[-1]) * s2**(len(c) - 1)
        err = last * (1 + (r * s2 / (1 - r * s2) if r * s2 < 1 else np.inf))
        if err > tol * abs(v): return ch
    return 1.0

def plot(res, N):
    import textwrap, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    chis = np.linspace(0, 1, 401)
    band = {k: chi_1pct(v) for k, v in res.items()}
    print("estimated 1% accuracy limit in chi:", {k: (round(float(b), 3) if b else "too few terms") for k, b in band.items()})
    print("\n  chi   " + "  ".join(f"{k}/Kerr" for k in res) + "   |   " + "  ".join(f"d{k}" for k in res))
    for c in (0.2, 0.45, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0):
        rr = [np.polyval(v[::-1], c * c) for v in res.values()]
        dd = [(r_ - 1) * c**{"M2": 2, "J3": 3, "M4": 4, "J5": 5, "M6": 6}[k] for r_, k in zip(rr, res)]
        print(f"  {c:4.2f}  " + "  ".join(f"{r_:8.4f}" for r_ in rr) + "   |   " + "  ".join(f"{d_:+.4f}" for d_ in dd))
    cols = {"M2": "C0", "J3": "C1", "M4": "C2", "J5": "C3", "M6": "C4"}
    labels = {"M2": r"$M_2$", "J3": r"$J_3$", "M4": r"$M_4$", "J5": r"$J_5$", "M6": r"$M_6$"}
    pw = {"M2": 2, "J3": 3, "M4": 4, "J5": 5, "M6": 6}
    fig, axs = plt.subplots(1, 3, figsize=(16, 6.0))
    def seg(ax, x, yv, k, b, lab):
        b = b if b is not None else 0.0
        ax.plot(x[x <= b], yv[x <= b], color=cols[k], lw=1.9, label=lab)
        ax.plot(x[x >= b], yv[x >= b], color=cols[k], lw=1.2, ls=":")
    for k, v in res.items():
        r = np.polyval(v[::-1], chis**2); kerr = chis**pw[k]
        seg(axs[0], chis, r, k, band[k], labels[k] + f"  ({len(v)} terms)")
        seg(axs[1], chis, np.abs(r) * kerr, k, band[k], labels[k] + " shell")
        axs[1].plot(chis, kerr, color=cols[k], lw=1.0, ls="--")
        seg(axs[2], chis, (r - 1) * kerr, k, band[k], labels[k])
    axs[0].axhline(1, color="k", lw=1)
    axs[0].set_title("(a) ratio to Kerr with the same $M$ and $J$", fontsize=10.5)
    axs[1].set_title(r"(b) dimensionless size $|M_n|/M^{n+1}$, $|J_n|/M^{n+1}$", fontsize=10.5)
    axs[1].set_yscale("log"); axs[1].set_ylim(1e-4, 1.3)
    axs[2].axhline(0, color="k", lw=1)
    axs[2].set_title(r"(c) deviation from Kerr, $(|X_n^{\rm shell}| - |X_n^{\rm Kerr}|)/M^{n+1}$", fontsize=10.5)
    for ax in axs:
        ax.set_xlabel(r"$\chi = J/M^2$"); ax.set_xlim(0, 1); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=9, loc="best")
    axs[1].plot([], [], color="0.4", ls="--", lw=1, label="Kerr ($\\chi^n$)"); axs[1].legend(fontsize=9, loc="lower right")
    sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    cap = (f"Geroch–Hansen multipole moments of the exterior of the rotating black shell, from the exact exterior to order "
           f"a{str(N).translate(sup)} (Fodor–Hoenselaers–Perjés construction), compared with a Kerr black hole of the same mass M "
           f"and angular momentum J; χ = J/M². "
           f"(a) Each moment divided by its Kerr value. All ratios are positive, i.e. every moment has the sign of Kerr's "
           f"(M₂, J₃ < 0; M₄, J₅ > 0). At moderate spin the shell's moments are smaller than Kerr's, increasingly so for higher n; "
           f"they approach and slightly exceed the Kerr values near extremality. "
           f"(b) Dimensionless magnitudes |Mₙ|/Mⁿ⁺¹ and |Jₙ|/Mⁿ⁺¹ (solid), which for Kerr equal χⁿ (dashed). These are the quantities "
           f"constrained by observations, e.g. the quadrupole q = −M₂/M³, which equals χ² for Kerr. "
           f"(c) Absolute deviation from Kerr in the same units, the quantity a measurement must resolve; negative values mean the "
           f"shell's moment is smaller in magnitude than Kerr's. "
           f"Solid lines: estimated truncation error of the series below 1%; dotted: beyond that.")
    fig.text(0.5, 0.01, "\n".join(textwrap.wrap(cap, 190)), ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, 0.2, 1, 1)); fig.savefig(f"multipoles6_a{N}.png", dpi=160); print(f"figure written: multipoles6_a{N}.png")

if len(sys.argv) > 2 and sys.argv[2] == "plot":
    plot(pickle.load(open(f"multipoles6_N{N}.pkl", "rb")), N); sys.exit()
vals = {k: mpf(s) for k, s in pickle.load(open(f"nummp_N{N}.pkl", "rb")).items()}
_, _, _, Ue, Ve = pickle.load(open(f"ernst_N{N}.pkl", "rb"))
sub = {sp.Symbol(k): sp.Float(mpmath.nstr(v, 32), 32) for k, v in vals.items()}
JMAX = 6
m = [[mpc(0)] * (N + 1) for _ in range(JMAX + 1)]          # m[j][n]: a^n coefficient of m_j
for n, e in Ue.items():
    c = axis_coefs(e, JMAX + 1)
    for j in range(JMAX + 1): m[j][n] += c[j + 1]
for n, e in Ve.items():
    c = axis_coefs(e, JMAX + 1)
    for j in range(JMAX + 1): m[j][n] += 1j * c[j + 1]
print("axis expansion done", flush=True)

class S:                                                   # truncated complex a-series
    def __init__(s, c): s.c = list(c)
    def __add__(s, o): return S([a + b for a, b in zip(s.c, o.c)])
    def __sub__(s, o): return S([a - b for a, b in zip(s.c, o.c)])
    def __mul__(s, o):
        if not isinstance(o, S): return S([a * o for a in s.c])
        return S([sum(s.c[i] * o.c[k - i] for i in range(k + 1)) for k in range(N + 1)])
    __rmul__ = __mul__
    def conjugate(s): return S([mpmath.conj(a) for a in s.c])
P = fhp([S(mj) for mj in m])
Mser = [mpmath.re(c) for c in P[0].c]                     # M(a) (real, even)
c1 = P[1].c[1]; phase = c1 / abs(c1)                       # J-sign convention of this exterior
Jser = [mpmath.re(c / phase) for c in P[1].c]              # J(a)
K = N // 2
def tser(lst, shift):                                      # a-series with a^shift factored out -> series in t = a^2
    return [lst[shift + 2 * k] if shift + 2 * k < len(lst) else None for k in range(K + 1)]
def mul(A, B, L): return [sum(A[i] * B[k - i] for i in range(k + 1)) for k in range(L)]
def inv(A, L):
    o = [mpf(0)] * L; o[0] = 1 / A[0]
    for k in range(1, L): o[k] = -sum(A[j] * o[k - j] for j in range(1, k + 1)) / A[0]
    return o
def compose(A, B, L):
    o = [mpf(0)] * L; Pw = [mpf(1)] + [mpf(0)] * (L - 1)
    for k in range(L): o = [u + A[k] * p for u, p in zip(o, Pw)]; Pw = mul(Pw, B, L)
    return o
Mt = tser(Mser, 0); Jt = tser(Jser, 1)                     # M(t), J/a (t)
L0 = K + 1
phi = mul(Jt[:K], inv(mul(Mt, Mt, L0), K), K)              # chi/a, known to t^(K-1)
psi = [mpf(1)] + [mpf(0)] * (K - 1)
for _ in range(K + 2): psi = inv(compose(phi, [mpf(0)] + mul(psi, psi, K)[:K - 1], K), K)
t_of_s = [mpf(0)] + mul(psi, psi, K)[:K - 1]
res = {}
for n, name in ((2, "M2"), (3, "J3"), (4, "M4"), (5, "J5"), (6, "M6")):
    Ln = (N - n) // 2 + 1                                    # number of known t-coefficients of the ratio
    if Ln < 1: continue
    pn = [P[n].c[n + 2 * k] / (phase**n if n % 2 else 1) for k in range(Ln)]   # P_n / a^n  (convention-fixed)
    if n % 2 == 0: pn = [mpmath.re(c) * (1 if n % 4 == 0 else 1) for c in pn]
    else: pn = [mpmath.re(c) for c in pn]
    # Kerr reference with the same M, J:  M_n^Kerr = M (i J/M)^n -> divide by M^(n+1) (chi)^n i^n ;  i^n folded into sign
    kerr_sign = [1, 1, -1, -1, 1, 1, -1][n]                    # Re/Im parts of i^n: M2 = -M^3chi^2, J3 = -M^4 chi^3, M4 = +, J5 = +
    Mpow = [mpf(1)] + [mpf(0)] * (Ln - 1)
    for _ in range(n + 1): Mpow = mul(Mpow, Mt[:Ln], Ln)
    Jn = [mpf(1)] + [mpf(0)] * (Ln - 1); JM = mul(Jt[:Ln], inv(Mt[:Ln], Ln), Ln)
    for _ in range(n): Jn = mul(Jn, mul(JM, inv(Mt[:Ln], Ln), Ln), Ln)          # (chi/a)^n
    den = mul(Mpow, Jn, Ln)
    ratio_t = mul(pn, inv(den, Ln), Ln)
    ratio_s = compose(ratio_t, t_of_s[:Ln] + [mpf(0)] * 0, Ln)
    if n % 2 == 0: ratio_s = [kerr_sign * c for c in ratio_s]   # odd n: phase division already gives +1 for Kerr
    res[name] = [float(c) for c in ratio_s]
    print(f"{name}/{name}_Kerr in chi^2: " + ", ".join(f"{c:+.6f}" for c in res[name]))
pickle.dump(res, open(f"multipoles6_N{N}.pkl", "wb"))
pickle.dump(dict(M=[float(c) for c in Mser], J=[float(c) for c in Jser], P2=[float(mpmath.re(c)) for c in P[2].c],
                 J3=[float(mpmath.re(c / phase**3)) for c in P[3].c]), open(f"aseries_N{N}.pkl", "wb"))
prod = pickle.load(open(f"multipoles_N{N}.pkl", "rb"))
print("max |coefficient difference| to the production multipoles_N%d.pkl (M2..J5): %.1e" % (N, max(abs(a - b) for k in prod for a, b in zip(prod[k], res[k]))))
print("value of each ratio (all terms):  chi  " + "  ".join(res))
for c in (0.0, 0.2, 0.45, 0.6, 0.9):
    print(f"  {c:4.2f}  " + "  ".join(f"{np.polyval(v[::-1], c * c):.6f}" for v in res.values()))
plot(res, N)
