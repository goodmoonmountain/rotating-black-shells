"""Numbers of the near-extremal family, read from the stored limit runs, written to results/limit_summary.txt.

Backs the earlier draft Sec. "The extremal limit" (sec:extremal, ~L982-1000) and App. "Convergence",
"Toward extremality" (~L2640-2645), and the README "Main results" table:
  * 1 - chi ∝ N_eq^p with p = 1.88-1.94 (chi = black-shell spin J/M^2, N_eq = lapse on the shell's equator);
  * chi = 0.999528 (+- 1e-5) at N_eq = 0.007;
  * 1 - M2/M2^Kerr ~ 1e-5 at chi = 0.9995 (0.043 at chi = 0.9);
  * 2 Omega J / M nearly linear in N_eq, linear extrapolation -> 1.0006 at N_eq = 0;
  * (88,64) and (96,64) agree to <= 1e-8 for N_eq >= 0.03;
  * below N_eq ~ 0.02 the rows scatter by 1e-6 - 1e-5 in chi and the multipole ratios.
Same conventions as doc_figures.fig_limit_convergence and docs/nonperturbative_methods Sec. "Approach to the extremal limit":
other grids are interpolated to the (96,64) rows by a cubic in ln N_eq through the 6 nearest rows; the transient
0.0105 < N_eq < 0.0125 is excluded from smooth fits; smoothed values below N_eq = 0.015 are a cubic in ln N_eq fitted over
+-0.25 in ln N_eq around the point.

Run from nonperturbative/ (blackshell venv):  python3 limit_summary.py      (seconds; no solves)
"""
import os, sys, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "limit_summary.txt")
LIM = [(88, 44), (80, 56), (88, 64), (96, 64)]
TRANSIENT = (0.0105, 0.0125)
KEYS = ("chi", "smarr", "M2_ratio", "J3_ratio", "M4_ratio", "N_pole", "Ceq", "chi_axis")


def lim(Ns, Ny):
    R = [r for r in pickle.load(open(os.path.join(RES, f"limit_{Ns}_{Ny}.pkl"), "rb")) if "N_eq" in r]
    n = np.array([r["N_eq"] for r in R]); o = np.argsort(n); n = n[o]; u = np.concatenate([[True], np.diff(n) > 0])
    return {"N": n[u], **{k: np.array([R[i][k] for i in o])[u] for k in KEYS}}


def at(d, key, N):
    """d[key] at N_eq = N: cubic in ln N_eq through the 6 nearest rows (nan outside the run)"""
    if N < d["N"].min() * 0.999 or N > d["N"].max(): return np.nan
    i = np.sort(np.argsort(np.abs(np.log(d["N"] / N)))[:6]); x = np.log(d["N"][i] / N)
    return np.polyval(np.polyfit(x, d[key][i], 3), 0.0)


def at4(d, key, N):
    """d[key] at N_eq = N: interpolating cubic in ln N_eq through the 4 nearest rows (exact at a row; nan outside the run)"""
    if N < d["N"].min() * 0.999 or N > d["N"].max() * 1.001: return np.nan
    i = np.sort(np.argsort(np.abs(np.log(d["N"] / N)))[:4]); x = np.log(d["N"][i] / N)
    return np.polyval(np.polyfit(x, d[key][i], 3), 0.0)


def out_tr(N): return ~((N > TRANSIENT[0]) & (N < TRANSIENT[1]))


def smooth(d, key, N0, w=0.25):
    """cubic in ln N_eq over |ln(N/N0)| <= w (transient excluded): value at N0 and max |row - fit| in the window"""
    x = np.log(d["N"] / N0); m = (np.abs(x) <= w) & out_tr(d["N"])
    if m.sum() < 6: return np.nan, np.nan
    c = np.polyfit(x[m], d[key][m], 3); return np.polyval(c, 0.0), np.abs(d[key][m] - np.polyval(c, x[m])).max()


def powerlaw(d, lo, hi):
    """exponent p of 1 - chi = C N^p, least squares in ln-ln over lo <= N_eq <= hi (transient excluded)"""
    m = (d["N"] >= lo) & (d["N"] <= hi) & out_tr(d["N"])
    return np.polyfit(np.log(d["N"][m]), np.log(1 - d["chi"][m]), 1)[0], int(m.sum())


def main():
    if os.path.exists(OUT): sys.exit(f"{OUT} exists; move it away first (results are not overwritten)")
    L = {g: lim(*g) for g in LIM}; ref = L[(96, 64)]; o = []; P = o.append
    P("# Near-extremal family: numbers quoted in the paper, from results/limit_{88_44,80_56,88_64,96_64}.pkl (limit_summary.py)")
    P("# chi = black-shell spin J/M^2 (no chi^2 here); N_eq = lapse on the shell's equator; smarr = 2 Omega J / M")
    P("# rows per grid (N_eq range): " + ", ".join(f"{g}: {len(L[g]['N'])} ({L[g]['N'].min():.4f}-{L[g]['N'].max():.4f})" for g in LIM))
    P("")
    P("## 1. Exponent p in 1 - chi ∝ N_eq^p (paper sec:extremal: p = 1.88-1.94)")
    P("  (a) straight-line fits of ln(1-chi) vs ln N_eq in windows (transient 0.0105-0.0125 excluded):")
    P("      grid       0.0125-0.03     0.007-0.0105    0.007-0.03     0.03-0.1")
    for g in LIM:
        s = "      %-9s" % (str(g),)
        for lo, hi in ((0.0125, 0.03), (0.007, 0.0105), (0.007, 0.03), (0.03, 0.1)):
            try: p, n = powerlaw(L[g], lo, hi); s += f"  {p:6.4f} (n={n:3d})"
            except Exception: s += "        --      "
        P(s)
    m = (ref["N"] < 0.03) & out_tr(ref["N"]); cfit = np.polyfit(np.log(ref["N"][m]), np.log(1 - ref["chi"][m]), 3)
    Ns_ = np.array([0.03, 0.02, 0.015, 0.012, 0.009, 0.007])
    P("  (b) local exponent d ln(1-chi)/d ln N_eq of the smooth law (cubic in ln N_eq fitted to (96,64), N_eq < 0.03,")
    P("      as in doc_figures.fig_limit_convergence panel a):")
    P("      N_eq:  " + "  ".join(f"{v:7.4f}" for v in Ns_))
    P("      p_loc: " + "  ".join(f"{np.polyval(np.polyder(cfit), np.log(v)):7.4f}" for v in Ns_))
    for g in LIM:
        k = (L[g]["N"] < 0.03) & out_tr(L[g]["N"])
        r = np.abs(L[g]["chi"][k] - 1 + np.exp(np.polyval(cfit, np.log(L[g]["N"][k]))))
        P(f"      {str(g):9s} max |chi - chi_smooth| over N_eq < 0.03 (transient excluded): {r.max():.1e}")
    # fit above the transient predicts below
    for g in [(96, 64), (80, 56), (88, 44)]:
        d = L[g]; up = (d["N"] >= TRANSIENT[1]) & (d["N"] < 0.03); dn = d["N"] <= TRANSIENT[0]
        c = np.polyfit(np.log(d["N"][up]), np.log(1 - d["chi"][up]), 2)
        P(f"      {str(g):9s} fit (quadratic, ln-ln) above the transient predicts the rows below to "
          f"{np.abs(d['chi'][dn] - 1 + np.exp(np.polyval(c, np.log(d['N'][dn])))).max():.1e}")
    P("")
    P("## 2. Smoothed values at small N_eq (cubic in ln N_eq over +-0.25, transient excluded); err = max(scatter about the fit,")
    P("##    |fit(96,64) - fit(80,56)|)  (paper: chi = 0.999528 +- 1e-5 at N_eq = 0.007; 1 - M2/M2K ~ 1e-5 at 0.9995)")
    P("   N_eq    key        (96,64)      scatter   (80,56)      err")
    for N0 in (0.015, 0.012, 0.009, 0.008, 0.007):
        for key in ("chi", "smarr", "M2_ratio", "J3_ratio", "M4_ratio", "N_pole"):
            v, sc = smooth(ref, key, N0); v2, _ = smooth(L[(80, 56)], key, N0)
            P(f"   {N0:.3f}  {key:9s}  {v:.7f}  {sc:.1e}  {v2:.7f}  {max(sc, abs(v - v2)):.1e}")
    v, _ = smooth(ref, "chi", 0.007); vm, _ = smooth(ref, "M2_ratio", 0.007)
    P(f"   => at N_eq = 0.007: chi = {v:.6f}, 1 - chi = {1 - v:.2e}; 1 - M2/M2K = {1 - vm:.2e}")
    i = int(np.argmin(ref["N"])); P(f"   lowest (96,64) row: N_eq = {ref['N'][i]:.5f}, chi = {ref['chi'][i]:.6f}, 1 - M2/M2K = {1 - ref['M2_ratio'][i]:.2e}, "
                                    f"|chi_axis - chi| = {abs(ref['chi_axis'][i] - ref['chi'][i]):.1e}")
    P("")
    P("## 3. Smarr ratio 2 Omega J / M vs N_eq (paper: approaches 1 linearly in the lapse, extrapolating to 1.0006 at N_eq = 0)")
    for g in [(96, 64), (80, 56)]:
        d = L[g]
        for lo, hi in ((0.0125, 0.03), (0.007, 0.0105), (0.007, 0.009)):
            m = (d["N"] >= lo) & (d["N"] <= hi) & out_tr(d["N"]); c = np.polyfit(d["N"][m], d["smarr"][m], 1)
            c2 = np.polyfit(d["N"][m], d["smarr"][m], 2)
            P(f"   {str(g):9s} N_eq in [{lo}, {hi}] (n={m.sum():3d}): linear slope {c[0]:+.3f}, intercept {c[1]:.5f}; "
              f"quadratic intercept {c2[2]:.5f}; max |row - line| {np.abs(d['smarr'][m] - np.polyval(c, d['N'][m])).max():.1e}")
    P("")
    P("## 4. Grid agreement with (96,64), paper: (88,64)-(96,64) <= 1e-8 for N_eq >= 0.03; methods doc: (80,56) <= 3e-7, (88,44) <= 2e-6")
    P("##    (a) rows at the same N_eq (|dN_eq| < 1e-10; the runs share their first steps): max |difference|")
    P("   grid      N_eq-range        nrows  " + "  ".join(f"{k:>9s}" for k in KEYS[:-1]))
    for g in LIM[:3]:
        for lo, hi in ((0.03, 1.0), (0.02, 0.03), (0.0, 0.02)):
            pairs = [(i, int(np.argmin(np.abs(L[g]["N"] - N)))) for i, N in enumerate(ref["N"]) if lo <= N < hi]
            pairs = [(i, j) for i, j in pairs if abs(L[g]["N"][j] - ref["N"][i]) < 1e-10]
            vals = [f"{max(abs(L[g][k][j] - ref[k][i]) for i, j in pairs):9.1e}" if pairs else "       --" for k in KEYS[:-1]]
            P(f"   {str(g):9s} [{lo:.2f}, {min(hi, ref['N'].max()):.4f})  {len(pairs):4d}   " + "  ".join(vals))
    P("##    (b) all (96,64) rows, other grid interpolated by the interpolating cubic in ln N_eq through its 4 nearest rows")
    P("##        (includes the interpolation error, largest where rows are widely spaced, N_eq > 0.03)")
    P("   grid      N_eq-range              " + "  ".join(f"{k:>9s}" for k in KEYS[:-1]))
    for g in LIM[:3]:
        for lo, hi in ((0.03, 1.0), (0.02, 0.03), (0.0, 0.02)):
            sel = (ref["N"] >= lo) & (ref["N"] < hi)
            vals = []
            for k in KEYS[:-1]:
                dd = np.array([abs(at4(L[g], k, N) - v) for N, v in zip(ref["N"][sel], ref[k][sel])])
                dd = dd[np.isfinite(dd)]; vals.append(f"{dd.max():9.1e}" if dd.size else "       --")
            P(f"   {str(g):9s} [{lo:.2f}, {min(hi, ref['N'].max()):.4f})  " + "  ".join(vals))
    P("##    (b') interpolation error alone: (96,64) interpolated to its own rows from its other rows (leave-one-out, 4 nearest)")
    for lo, hi in ((0.03, 1.0), (0.02, 0.03)):
        e = []
        for i in np.where((ref["N"] >= lo) & (ref["N"] < hi))[0]:
            d1 = {kk: np.delete(v, i) for kk, v in ref.items()}; e.append(abs(at4(d1, "chi", ref["N"][i]) - ref["chi"][i]))
        e = np.array(e); e = e[np.isfinite(e)]; P(f"   chi, N_eq in [{lo}, {hi}): max {e.max():.1e}")
    P(f"   (N_eq = 0.03 corresponds to chi = {at4(ref, 'chi', 0.03):.6f} on (96,64))")
    P("")
    P("## 5. Scatter below N_eq ~ 0.02: max |row - local smooth fit| (cubic in ln N_eq over +-0.25), transient excluded")
    P("##    (paper: 1e-6 - 1e-5 in chi and the multipole ratios, on every grid)")
    P("   grid      N_eq-range       " + "  ".join(f"{k:>9s}" for k in ("chi", "smarr", "M2_ratio", "J3_ratio", "M4_ratio", "N_pole", "Ceq")))
    for g in LIM:
        d = L[g]
        for lo, hi in ((0.02, 0.04), (0.007, 0.02)):
            rows = [N for N in d["N"] if lo <= N < hi and out_tr(np.array([N]))[0]]
            s = []
            for k in ("chi", "smarr", "M2_ratio", "J3_ratio", "M4_ratio", "N_pole", "Ceq"):
                r = [smooth(d, k, N)[1] for N in rows]; r = [v for v in r if np.isfinite(v)]
                s.append(f"{max(r):9.1e}" if r else "       --")
            P(f"   {str(g):9s} [{lo:.3f}, {hi:.3f})   " + "  ".join(s))
    P("")
    P("## 6. Transient 0.0105 < N_eq < 0.0125: max |chi - chi_smooth| and |chi_axis - chi| there")
    for g in LIM:
        d = L[g]; k = ~out_tr(d["N"])
        if not k.any(): P(f"   {str(g):9s} no rows"); continue
        r = np.abs(d["chi"][k] - 1 + np.exp(np.polyval(cfit, np.log(d["N"][k]))))
        P(f"   {str(g):9s} rows {k.sum():3d}: chi - smooth up to {r.max():.1e}; |chi_axis - chi| up to {np.abs(d['chi_axis'][k] - d['chi'][k]).max():.1e}")
    open(OUT, "w").write("\n".join(o) + "\n"); print("\n".join(o))


if __name__ == "__main__":
    main()
