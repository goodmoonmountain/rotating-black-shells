#!/bin/bash
# Step 10: step 9 again on a fine profile grid (--pgrid 0.62:0.80, step 0.01 for all models): at 47 deg the minima (a ~0.66-0.77) lie where the default grid is 0.1 apart. Was: Step 9 (optional): Cyg X-1 in the uniform comparison at the inner-disk inclination 47 deg favoured by reflection fits, instead
#   of the binary's 27.51 deg. Same protocol as step 7 (07_fit_uniform.sh): each epoch alone with profiles (--kgrid fine), one
#   spin per source by summing the profiles; reflection (ireflect, cos i = cos 47 deg) as at 27.5. 47 deg is a grid point of
#   the bsdisk/krdisk templates (no inclination interpolation).
#   Nominal: 3 fits (~4-6 h each). EDGES=1 adds the six 1-sigma edges (18 more fits, ~6 h each).
#   WAIT_FOR="pattern ..." : start only when no process matches (e.g. WAIT_FOR="08_fit_uniform").
# Outputs: $OUT/uniform/cygx1/fit_real_CygX-1_<epoch>_U_i47[_<edge>].txt
source "$(dirname "$0")/config.sh"
throttle() { sleep 3; while [ "$(pgrep -f 'fit_real.py.*--tag' | wc -l)" -ge "$NJOBS" ]; do sleep 20; done; }
ufit() {
  local sub=$2 tag=$3
  pgrep -f -- "--tag $tag\$" > /dev/null && { echo "$(date +%H:%M) $tag: already running, skipped"; return; }
  ls "$OUT/$sub"/fit_real_*_"$tag".txt > /dev/null 2>&1 && { echo "$(date +%H:%M) $tag: already done, skipped"; return; }
  fit "$@"
}
for p in ${WAIT_FOR:-}; do while pgrep -f "$p" > /dev/null; do sleep 60; done; done
echo "$(date '+%d %H:%M') starting, NJOBS=$NJOBS"
NC=$NICER_CYG; UC=$NUSTAR_CYG; K=(--profile --pgrid 0.62:0.80)
CYG="6643010101:event_cl:80902318002/out_s1:80902318002 6643010102:event_cl:80902318002/out_s2:80902318002 6643010103:event_cl_det:80902318006/out:80902318006"
cyg() {   # cyg EPOCH-SPEC SUBDIR TAG EXTRA-ARGS...  (as in 07_fit_uniform.sh)
  local n d u o; IFS=: read n d u o <<< "$1"; shift; local sub=$1 tag=$2; shift 2
  local E=$NC/$n/xti/$d
  ufit "$UC/$u" $sub ${n}_$tag "$E/ni${n}mpu7_sr.pha" --source CygX-1 --emin 1.0 --emax 10 --comp thcomp --lines --refl "${K[@]}" \
      --rmf "$E/ni${n}mpu7.rmf" --arf "$E/ni${n}mpu7.arf" --bkg "$E/ni${n}mpu7_bg.pha" \
      --add nu${o}A01_sr_grp.pha,nu${o}A01_sr.rmf,nu${o}A01_sr.arf,nu${o}A01_bk.pha,3,79 \
      --add nu${o}B01_sr_grp.pha,nu${o}B01_sr.rmf,nu${o}B01_sr.arf,nu${o}B01_bk.pha,3,79 "$@"
}
for e in $CYG; do throttle; cyg $e uniform/cygx1 U_i47f --incl 47 & done
if [ -n "${EDGES:-}" ]; then
  EDGE_CYG="M19.0:--mass:19.0 M23.4:--mass:23.4 D2.05:--dist:2.05 D2.40:--dist:2.40 f1.6:--fcol:1.6 f1.8:--fcol:1.8"
  for v in $EDGE_CYG; do IFS=: read t f x <<< "$v"; for e in $CYG; do throttle; cyg $e uniform/cygx1 U_i47f_$t --incl 47 $f $x & done; done
fi
wait; echo "$(date '+%d %H:%M') Cyg X-1 at 47 deg (fine grid) finished"
