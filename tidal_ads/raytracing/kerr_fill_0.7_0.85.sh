#!/bin/bash
# 2 Dec 2026: the iron-line chi^2 of the shells at 0.85 and 0.86 is so sharp that the Kerr grid spacing 0.025 between 0.70
# and 0.85 leaves a kink in Fig. 15 (the spline's shape bias, see IRON_LINE_FIT_EXPLAINED.md). Waits for run_kerr640.py,
# then makes 14 more Kerr images at 320x192 (spacing 0.01 from 0.70, 0.005 from 0.83 to 0.85), at most 9 at a time,
# refits the line (fit_320x192_i27.5) and reruns run_kerr640.py so the 640x384 set gets the same spins.
cd "$(dirname "$0")/../.." || exit 1
source ~/.venvs/blackshell/bin/activate
L=tidal_ads/results/disk/logs/line320; D=tidal_ads/results/disk; KD=raytracing/results/disk
while pgrep -f run_kerr640.py > /dev/null; do sleep 10; done
echo "640 run finished $(date +%T); Kerr 320x192 fill starts"
for f in $D/fit_320x192_i27.5.txt $D/fit_320x192_i27.5.pkl; do cp $f ${f%.*}_42kerr.${f##*.}; done
printf '%s\n' 0.71 0.72 0.73 0.74 0.76 0.77 0.78 0.79 0.81 0.82 0.83 0.835 0.84 0.845 | \
  xargs -P 9 -I{} sh -c 'cd raytracing && python3 run_disk.py kerr {} 27.5 320 192 > ../'$L'/kerr_extra_{}.log 2>&1 && echo "kerr {} ok" || echo "kerr {} FAILED"'
for f in $KD/kerr_*_i27.5_320x192.pkl; do [ -e $D/$(basename $f) ] || ln -s "$PWD/$f" $D/; done
echo "fitting $(ls $D/kerr_*_i27.5_320x192.pkl | wc -l | tr -d ' ') Kerr spins"
(cd raytracing && DISK_DIR=../$D python3 fit_disk.py 320 192 27.5 > ../$L/fit_fill.log 2>&1) && echo "fit ok" || echo "fit FAILED"
python3 tidal_ads/raytracing/run_kerr640.py >> $D/logs/kerr640/run.log 2>&1 && echo "640 extras done"
echo "all done $(date +%T)"
