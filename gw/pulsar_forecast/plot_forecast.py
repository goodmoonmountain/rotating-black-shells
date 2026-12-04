"""Figure and data tables of the pulsar-timing forecast for kappa = M2/M2^Kerr of Sgr A*.

    source ~/.venvs/blackshell/bin/activate && python3 gw/pulsar_forecast/plot_forecast.py

Reads results/scan.jsonl (scan.py) and the black-shell quadrupole ratio from
tidal_ads/figures/electromagnetic/multipoles_data.csv (column M2_ratio). Writes results/pulsar_kappa.{pdf,png} and the
full data as results/pulsar_kappa_data.{csv,md}: for every variant, orbit and spin the median and 16/84 percentiles
over the 16 orientations of sigma_kappa, sigma_q, sigma_chi (1 sigma, 100 us TOAs; all scale linearly with the TOA
error), the black-shell excess kappa_shell - 1 and the median separation (kappa_shell - 1)/sigma_kappa.
"""
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "docs", "figures", "shared"))
import plotstyle as S
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

RES = os.path.join(HERE, "results")
rows = [json.loads(l) for l in open(os.path.join(RES, "scan.jsonl"))]
bad = [r for r in rows if "error" in r]
rows = [r for r in rows if "error" not in r]
mp = np.genfromtxt(os.path.join(REPO, "tidal_ads", "figures", "electromagnetic", "multipoles_data.csv"), delimiter=",",
                   names=True)
kap_shell = lambda chi: np.interp(chi, mp["chi"], mp["M2_ratio"])

VARIANTS = [("clean", "full timing model"),
            ("agnostic", "secular precession, Einstein and Shapiro amplitudes free")]
PBS, ES = [0.1, 0.3, 0.5], [0.5, 0.8]
CHIS = sorted({r["chi"] for r in rows})
COL = {0.1: S.BLUE, 0.3: S.ORANGE, 0.5: S.GREEN}

table = []
for v, _ in VARIANTS:
    for Pb in PBS:
        for e in ES:
            for chi in CHIS:
                sel = [r for r in rows if r["Pb_yr"] == Pb and r["e"] == e and r["chi"] == chi]
                if not sel:
                    continue
                sk = np.array([r[v]["sig_kappa"] for r in sel])
                sq = np.array([r[v]["sig_q"] for r in sel])
                sc = np.array([r[v]["sig_chi"] for r in sel])
                dk = kap_shell(chi) - 1
                table.append(dict(variant=v, Pb_yr=Pb, e=e, chi=chi, n_orient=len(sel), n_toa=sel[0]["n_toa"],
                                  a_over_M=sel[0]["a_over_M"], kappa_shell_minus_1=dk,
                                  sig_kappa_med=np.median(sk), sig_kappa_p16=np.percentile(sk, 16),
                                  sig_kappa_p84=np.percentile(sk, 84),
                                  sig_q_med=np.median(sq), sig_chi_med=np.median(sc),
                                  separation_med=np.median(dk / sk), separation_p16=np.percentile(dk / sk, 16),
                                  separation_p84=np.percentile(dk / sk, 84)))

keys = list(table[0].keys())
with open(os.path.join(RES, "pulsar_kappa_data.csv"), "w") as f:
    f.write(",".join(keys) + "\n")
    for t in table:
        f.write(",".join(str(t[k]) if isinstance(t[k], str) else f"{t[k]:.6g}" for k in keys) + "\n")
with open(os.path.join(RES, "pulsar_kappa_data.md"), "w") as f:
    f.write("# Pulsar-timing forecast for the quadrupole ratio kappa = M2/M2^Kerr of Sgr A*\n\n"
            "Data of `pulsar_kappa.pdf` (`plot_forecast.py`). Fisher-matrix 1-sigma errors for a pulsar timed weekly "
            "for 5 yr with 100 us TOAs (260 TOAs); every error scales linearly with the TOA error (x10 for 1 ms). "
            "Median and 16th/84th percentiles over 16 isotropic orientations of the spin relative to the orbit and the "
            "line of sight. `clean`: full timing model; `agnostic`: secular precession of the orbit (linear and "
            "quadratic in time) and the Einstein and Shapiro amplitudes fitted freely, so that the quadrupole is "
            "measured from within-orbit signatures only. `separation` = (kappa_shell - 1)/sigma_kappa, the distance of "
            "the black-shell prediction from Kerr in units of the forecast error. Here chi is the spin; no chi^2 "
            "goodness-of-fit statistic appears.\n\n")
    f.write("| variant | Pb [yr] | e | a/M | chi | kappa_shell-1 | sigma_kappa (16-84%) | sigma_q | sigma_chi | "
            "separation (16-84%) |\n|---|---|---|---|---|---|---|---|---|---|\n")
    for t in table:
        f.write(f"| {t['variant']} | {t['Pb_yr']} | {t['e']} | {t['a_over_M']:.0f} | {t['chi']} | "
                f"{t['kappa_shell_minus_1']:.4f} | {t['sig_kappa_med']:.2e} ({t['sig_kappa_p16']:.1e}-"
                f"{t['sig_kappa_p84']:.1e}) | {t['sig_q_med']:.1e} | {t['sig_chi_med']:.1e} | "
                f"{t['separation_med']:.3g} ({t['separation_p16']:.2g}-{t['separation_p84']:.2g}) |\n")
    if bad:
        f.write(f"\n{len(bad)} runs failed and are left out: "
                + "; ".join(f"Pb={b['Pb_yr']} e={b['e']} chi={b['chi']}: {b['error'][:60]}" for b in bad) + "\n")

# figure: two panels sharing the axes; shell excess in black
S.setup()
fig, axs = plt.subplots(1, 2, figsize=(S.WIDE, 3.0), sharey=True)
cc = np.linspace(0.2, 0.9, 200)
for ax, (v, title), lab in zip(axs, VARIANTS, ["(a)", "(b)"]):
    ax.plot(cc, kap_shell(cc) - 1, color=S.INK, lw=2.0, zorder=5, label=r"black shell: $\kappa-1$")
    for Pb in PBS:
        for e, ls in ((0.8, "-"), (0.5, "--")):
            T = [t for t in table if t["variant"] == v and t["Pb_yr"] == Pb and t["e"] == e]
            x = np.array([t["chi"] for t in T])
            y = np.array([t["sig_kappa_med"] for t in T])
            lo = np.array([t["sig_kappa_p16"] for t in T]); hi = np.array([t["sig_kappa_p84"] for t in T])
            ax.plot(x, y, ls, color=COL[Pb], lw=1.1, label=rf"$P_b={Pb}$ yr, $e={e}$")
            if e == 0.8:
                ax.fill_between(x, lo, hi, color=COL[Pb], alpha=0.15, lw=0)
    ax.set_yscale("log")
    ax.set_xlim(0.2, 0.9)
    ax.set_ylim(1e-6, 2)
    ax.set_xlabel(r"spin $\chi$")
    ax.set_title(title)
    S.panel_label(ax, lab)
    ax.grid(True, which="major", color=S.GRID, lw=0.5)
axs[0].set_ylabel(r"$\sigma_\kappa$ (1$\sigma$), and $\kappa_{\rm shell}-1$")
h, l = axs[0].get_legend_handles_labels()
fig.tight_layout(w_pad=0.6, rect=(0, 0.13, 1, 1))
fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(RES, f"pulsar_kappa.{ext}"), dpi=200)
print("wrote", os.path.join(RES, "pulsar_kappa.pdf"), "and data tables;", len(rows), "runs,", len(bad), "failed")
