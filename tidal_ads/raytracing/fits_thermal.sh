#!/bin/bash
# Kerr fits of the thermal-branch disk images (analog of paper Sec. X), after run_grid_thermal.py.
#   bash tidal_ads/raytracing/fits_thermal.sh        (venv ~/.venvs/blackshell; a few minutes, runs in parallel)
# Production fit scripts, unchanged, pointed at tidal_ads/results/disk via DISK_DIR. Outputs there:
#   fit_160x96_i<inc>.{txt,pkl}       continuum (0.25-6 x peak) + iron line (fit_disk.py)
#   fit_kev_160x96_i<inc>.txt         keV fits, Cyg X-1 units (fit_disk_kev.py)
#   fit_kev_160x96_i<inc>_<source>.txt  per source, parameters as raytracing/xrb_sources.py (for the gap-table analog)
# chi^2 in these tables is the goodness-of-fit statistic, not the spin.
set -e
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO/raytracing"
export DISK_DIR="$REPO/tidal_ads/results/disk"; L="$DISK_DIR/logs"; mkdir -p "$L"
for inc in 27.5 36.4 47 60; do
  python3 fit_disk.py 160 96 $inc > "$L/fit_i$inc.log" 2>&1 &
  python3 fit_disk_kev.py 160 96 $inc > "$L/fitkev_i$inc.log" 2>&1 &
done; wait     # two batches: stay within the 9-process cap
python3 fit_disk_kev.py 160 96 27.5 --M 21.2 --ledd 0.03 --tag CygX-1_binary     > "$L/src_cyg.log" 2>&1 &
python3 fit_disk_kev.py 160 96 47   --M 21.2 --ledd 0.03 --tag CygX-1_reflection > "$L/src_cygref.log" 2>&1 &
python3 fit_disk_kev.py 160 96 60   --M 12.4 --ledd 0.10 --tag GRS1915+105       > "$L/src_grs.log" 2>&1 &
python3 fit_disk_kev.py 160 96 36.4 --M 10.91 --ledd 0.16 --tag LMCX-1           > "$L/src_lmc.log" 2>&1 &
wait
echo done
