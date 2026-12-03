#!/bin/bash
# 2 Dec 2026 (user's go): continuum (160x96) images for the Fig. 15 fill shells 0.1, 0.16, 0.2, 0.24, 0.35, 0.4, 0.5, 0.55,
# 0.65 at i = 27.5, 36.4, 47, 60, and Kerr 160x96 templates at the low-spin fill spins, at most 9 compute processes in total.
# ISOLATED: new images are moved to tidal_ads/results/disk_fig15 (with links to the existing 160x96 images), and the
# continuum fits for Fig. 15 are made there, so the production fit_160x96 tables (keV fits, gap tables, the earlier draft)
# are untouched. Rows: thermal_combined_pre26nov.pkl (as the existing 160x96 images). Logs: tidal_ads/results/disk/logs/fig15/.
cd "$(dirname "$0")/../.." || exit 1; source ~/.venvs/blackshell/bin/activate
export THERMAL_ROWS=$PWD/tidal_ads/nonpert/results/thermal_combined_pre26nov.pkl
D=tidal_ads/results/disk; KD=raytracing/results/disk; F=tidal_ads/results/disk_fig15; L=$D/logs/fig15; mkdir -p $F $L
touch $L/marker; sleep 1
n() { pgrep -f 'MacOS/Python .*run_disk' | wc -l | tr -d ' '; }
launch() { while [ $(n) -ge 9 ]; do sleep 10; done; ( echo "START $(date +%s)" > $L/$1.log; eval "$2" >> $L/$1.log 2>&1; echo "END $(date +%s) rc $?" >> $L/$1.log ) & sleep 4; }
for c in 0.1 0.16 0.2 0.24 0.35 0.4 0.5 0.55 0.65; do for i in 27.5 36.4 47 60; do
  launch shell_${c}_i$i "python3 tidal_ads/raytracing/run_disk_thermal.py $c $i 160 96"; done; done
for a in 0.04 0.06 0.08 0.09 0.1 0.11 0.12 0.14 0.16 0.18 0.19 0.22 0.24 0.26 0.28 0.3 0.32 0.35 0.42 0.44 0.46 0.48 0.55 0.57 0.58 0.59 0.65 0.67 0.68 0.69; do
  for i in 27.5 36.4 47 60; do launch kerr_${a}_i$i "cd raytracing && python3 run_disk.py kerr $a $i 160 96"; done; done
wait; echo "images done $(date +%T)"
# move the NEW 160x96 images (made after the marker) into the isolated directory; link the existing ones
for f in $(find $D $KD -maxdepth 1 -name '*_160x96.pkl' -newer $L/marker -type f); do mv $f $F/; done
for f in $D/shell_thermal*_160x96.pkl $KD/kerr_*_i27.5_160x96.pkl $KD/kerr_*_i36.4_160x96.pkl $KD/kerr_*_i47_160x96.pkl $KD/kerr_*_i60_160x96.pkl; do
  b=$(basename $f); [ -e $F/$b ] || ln -s "$(cd $(dirname $f) && pwd -P)/$(basename $(readlink $f 2>/dev/null || echo $f))" $F/$b; done
echo "$(ls $F | grep -c shell_) shell and $(ls $F | grep -c kerr_) Kerr images in $F"
while pgrep -f shell_fill_vlow.sh > /dev/null; do sleep 20; done      # let the line runs and their refits finish first
cd raytracing; for i in 27.5 36.4 47 60; do DISK_DIR=../$F python3 fit_disk.py 160 96 $i > ../$L/fit_i$i.log 2>&1 & done; wait
echo "fits done $(date +%T)"; grep -h "Kerr grid" ../$F/fit_160x96_i*.txt
