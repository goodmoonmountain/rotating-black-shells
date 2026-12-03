#!/bin/bash
# Redraw the figures of the paper from the stored results, with the options used for the published versions.
#   bash make_figures.sh            all figures that need only this repository (about 3 minutes)
#   bash make_figures.sh data       also the three figures that need the data archive (see README.md, "Data archive")
#   bash make_figures.sh NAME ...   single figures by the name of their PDF, e.g.  bash make_figures.sh ridge vlbi
# Output: tidal_ads/figures/electromagnetic/<name>.{pdf,png} with the table of the figure's data, <name>_data.{csv,md}.
# Run inside the Python environment of README.md ("Setup"). A rerun overwrites the stored files; `git diff --stat` then
# shows what changed (PDFs always differ in their creation date).
set -e
cd "$(dirname "$0")"; F=tidal_ads/figures; P=$F/electromagnetic; OLD=docs/figures/shared
ROWS_RT=$PWD/tidal_ads/nonpert/results/thermal_combined_pre26nov.pkl     # the rows the stored ray tracing used

fig() {
  case $1 in
    blackshell_art_thermal)   # Fig. 1
      python3 $F/make_blackshell_art_thermal.py --light --column --streaks --exact 0.7 --elev 15 --fullslice --wedge 30 \
        --wedgeoff 15 --dasharcs --nst 700 --arclen 2.3 --clipcut --matlabel "traceless matter" --shellheat 0 --outdir $P
      for e in pdf png; do mv $P/blackshell_art_thermal_light_column_streaks_exact_el15_full_w30_off15_dash.$e $P/blackshell_art_thermal.$e; done;;
    shape|construction)       python3 $F/fig_shape_bl_thermal.py --paper; python3 $F/fig_construction_thermal.py;;
    matching)                 python3 $F/fig_matching_thermal.py;;
    tides|tides_pole)         python3 $F/fig_tides_thermal.py;;
    adsinterior)              python3 $F/fig_adsinterior_thermal.py;;
    winding)                  python3 $F/fig_tides_thermal.py; python3 $F/fig_adsinterior_thermal.py; python3 $F/fig_winding_thermal.py;;
    gasspin)                  python3 $F/fig_gasspin_thermal.py --paper;;
    ridge)                    python3 $F/fig_ridge_thermal.py;;
    multipoles)               python3 $F/run_fine.py fig_multipoles_paper.py
                              for e in pdf png; do cp $F/fine/multipoles_paper.$e $P/multipoles.$e; done
                              for e in csv md; do cp $F/fine/multipoles_paper_data.$e $P/multipoles_data.$e; done;;
    lightrings)               python3 $F/fig_lightrings_thermal.py --paper;;
    image)                    python3 $F/fig_image_thermal.py --paper;;
    vlbi)                     python3 $F/fig_vlbi_thermal.py;;
    ehttwins)                 python3 $F/fig_ehttwins_thermal.py;;
    plunge_chi0.9)            python3 $F/fig_plunge_thermal.py --chi 0.9
                              for e in csv md; do cp tidal_ads/results/plunge/plunge_psfig_chi0.90.$e $P/plunge_chi0.9_data.$e; done;;
    plunge_images_chi0.9)     THERMAL_ROWS=$ROWS_RT python3 $F/fig_plunge_images_thermal.py --chi 0.9;;          # data archive
    fit27)                    python3 $F/fig_fit27_thermal.py --paper;;
    spectra)                  python3 $F/fig_spectra_thermal.py                                                    # data archive
                              for e in csv md; do cp $F/spectra_thermal_data.$e $P/spectra_data.$e; done;;
    xray_fits)                python3 $F/fig_xray_fits_thermal.py;;
    spectrum_all)             python3 $F/fig_spectrum_thermal.py all;;
    diskgeom)                 # not in the default list: the stored Fig. 18 was drawn before the plot style changed its font size
                              python3 $OLD/fig_diskgeom.py; for e in pdf png; do cp $OLD/diskgeom.$e $P/diskgeom.$e; done;;
    coords)                   python3 $F/fig_coords_thermal.py;;
    conv|pertconv)            python3 $F/fig_convergence_thermal.py --paper;;
    continuation)             python3 $F/fig_continuation_thermal.py;;
    bubbleconv)               python3 $F/fig_bubbleconv_thermal.py;;
    # Appendix G: the black shell with a pure-AdS interior
    pure_fig_lightrings)      PURE_ADS=1 python3 $OLD/fig_lightrings.py;;
    pure_fig_image)           PURE_ADS=1 python3 $OLD/fig_image.py;;
    pure_fit27)               PURE_ADS=1 python3 $OLD/fig_fit27.py;;
    pure_kev)                 PURE_ADS=1 python3 $OLD/fig_kev.py;;
    pure_spectra)             PURE_ADS=1 python3 $OLD/fig_spectra.py;;                                              # data archive
    pure_lmcx1_edges)         PURE_ADS=1 python3 $OLD/fig_edges.py lmc;;
    pure_cygx1_edges)         PURE_ADS=1 python3 $OLD/fig_edges.py cyg;;
    pure_grs1915_edges)       PURE_ADS=1 python3 $OLD/fig_edges.py grs;;
    *) echo "unknown figure: $1"; exit 1;;
  esac
}

MAIN="blackshell_art_thermal shape matching tides adsinterior winding gasspin ridge multipoles lightrings image vlbi ehttwins
plunge_chi0.9 fit27 xray_fits spectrum_all coords conv continuation bubbleconv pure_fig_lightrings pure_fig_image
pure_fit27 pure_kev pure_lmcx1_edges pure_cygx1_edges pure_grs1915_edges"
DATA="plunge_images_chi0.9 spectra pure_spectra"
case "$1" in "") L=$MAIN;; data) L="$MAIN $DATA";; *) L="$*";; esac
for f in $L; do echo "== $f"; fig $f; done
