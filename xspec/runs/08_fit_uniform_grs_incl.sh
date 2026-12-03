#!/bin/bash
# Step 8: GRS 1915+105 edges with the inclination prior, as its nominal fit (07_fit_uniform.sh fits the edges at i = 60 only).
#   Each mass/distance/colour-correction edge of each RXTE observation also at i = 57.5, 62.5, 65 (54 fits, ~1.2 h each);
#   with the i = 60 fits of step 7 the prior ((i - 60)/5)^2 is applied on 4 inclinations (summarise_uniform.py).
#   Runs alongside 07 (shares its job limit: counts every running fit_real.py). Restartable (skips running/done tags).
# Outputs: $OUT/uniform/grs1915/fit_real_GRS1915+105_<obsid>_U_<edge>_i<incl>.*
source "$(dirname "$0")/config.sh"
throttle() { sleep 3; while [ "$(pgrep -f 'fit_real.py.*--tag' | wc -l)" -ge "$NJOBS" ]; do sleep 20; done; }
ufit() {
  local sub=$2 tag=$3
  pgrep -f -- "--tag $tag\$" > /dev/null && { echo "$(date +%H:%M) $tag: already running, skipped"; return; }
  ls "$OUT/$sub"/fit_real_*_"$tag".txt > /dev/null 2>&1 && { echo "$(date +%H:%M) $tag: already done, skipped"; return; }
  fit "$@"
}
echo "$(date '+%d %H:%M') starting, NJOBS=$NJOBS"
G=$RXTE_GRS; OBS="10408-01-20-00 10408-01-20-01 30703-01-13-00"
EDGE_GRS="M10.4:--mass:10.4 M14.4:--mass:14.4 D7.0:--dist:7.0 D10.6:--dist:10.6 f1.6:--fcol:1.6 f1.8:--fcol:1.8"
for i in 62.5 65 57.5; do
  for v in $EDGE_GRS; do IFS=: read t f x <<< "$v"
    for o in $OBS; do id=${o//-/}; throttle
      ufit "$G/$o" uniform/grs1915 ${o}_U_${t}_i$i xp${id}_s2.pha --rmf xp${id}.rsp --bkg xp${id}_b2.pha \
          --source GRS1915+105 --emin 3 --emax 25 --sys 0.01 --comp thcomp --lines --wind --profile --kgrid fine $f $x --incl $i &
    done
  done
done
wait; echo "$(date '+%d %H:%M') GRS edges with inclinations finished"
