#!/bin/bash
# Redraw the figures of the gravitational paper from the stored results.
#   bash gw/make_figures.sh            Figs. 1-4 (environment of ../requirements.txt; about 2 minutes, Fig. 1 uses 6 processes)
#   bash gw/make_figures.sh ed         also Extended Data Fig. 1 (needs the environment of gw/requirements_gw.txt, activated
#                                      here from ~/.venvs/gw, and the LVK data release in ~/gw241011; see gw/README.md)
#   bash gw/make_figures.sh NAME ...   single figures: fig1_halves fig2_quadrupole fig3_forecast fig4_pulsar edfig1_injections
# Output: gw/figures/<name>.{pdf,png} with the table of the figure's data, <name>_data.{csv,md}. Extended Data Table 1 is
# typed from gw/results/fisher_forecast_pv223.csv and fisher_inspiral_phase_pv223.csv.
set -e
cd "$(dirname "$0")/.."
fig() {
  case $1 in
    fig1_halves)        python3 gw/figures/fig1_halves.py;;                 # defaults: chi 0.7, azimuth -18, elevation 16
    fig2_quadrupole)    python3 gw/figures/fig2_quadrupole.py;;
    fig3_forecast)      python3 gw/figures/fig3_forecast.py;;
    fig4_pulsar)        python3 gw/pulsar_forecast/plot_forecast.py; python3 gw/figures/fig4_pulsar.py;;
    edfig1_injections)  ( source ~/.venvs/gw/bin/activate && python gw/figures/edfig1_injections.py );;
    *) echo "unknown figure $1"; exit 1;;
  esac
}
MAIN="fig1_halves fig2_quadrupole fig3_forecast fig4_pulsar"
if [ $# -eq 0 ]; then set -- $MAIN; elif [ "$1" = ed ]; then set -- $MAIN edfig1_injections; fi
for f in "$@"; do echo "== $f"; fig $f; done
