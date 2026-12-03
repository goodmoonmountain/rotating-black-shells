#!/bin/bash
# Step 7: the uniform comparison of the three sources (one protocol for all).
#   Every observation is fitted alone (spin and all else free); one spin per source = sum of the chi^2 profiles of its
#   observations. Kerr profiles as fine as the black shell's (--kgrid fine). Reflection where the data go above 30 keV
#   (Cyg X-1 NuSTAR 3-79 keV); none for LMC X-1 (NuSTAR 3-30 keV) or GRS 1915+105 (RXTE 3-25 keV). Inclination: fixed for
#   LMC X-1 and Cyg X-1; a grid 55-65 deg for GRS 1915+105 (prior 60 +- 5 applied afterwards). Mass, distance and colour
#   correction moved to their 1-sigma edges (1.6/1.8 for f_col) for every observation of every source, at the nominal
#   inclination, with profiles.
#   67 fits: 21 Cyg X-1 (~6 h each), 46 short ones (~1 h). With NJOBS=8: about a day.
#   WAIT_FOR="pattern ..." : start only when no process matches these patterns (pgrep -f).
# Outputs: $OUT/uniform/{lmcx1,cygx1,grs1915}/fit_real_<source>_<tag>.{txt,png,_profile.png}
source "$(dirname "$0")/config.sh"
# Restartable: a fit whose tag is already running (any process) or whose summary is already in $OUT is skipped, and the
# job limit counts every running fit_real.py, so the queue can be stopped and restarted (e.g. with another NJOBS) while
# its fits keep running.
throttle() { sleep 3; while [ "$(pgrep -f 'fit_real.py.*--tag' | wc -l)" -ge "$NJOBS" ]; do sleep 20; done; }
ufit() {   # same arguments as fit
  local sub=$2 tag=$3
  pgrep -f -- "--tag $tag\$" > /dev/null && { echo "$(date +%H:%M) $tag: already running, skipped"; return; }
  ls "$OUT/$sub"/fit_real_*_"$tag".txt > /dev/null 2>&1 && { echo "$(date +%H:%M) $tag: already done, skipped"; return; }
  fit "$@"
}
for p in ${WAIT_FOR:-}; do while pgrep -f "$p" > /dev/null; do sleep 60; done; done
echo "$(date '+%d %H:%M') starting, NJOBS=$NJOBS"

NL=$NICER_LMC/5100070106/xti/event_cl; UL=$NUSTAR_LMC/90801324002/out; ol=90801324002
NC=$NICER_CYG; UC=$NUSTAR_CYG; G=$RXTE_GRS; OBS="10408-01-20-00 10408-01-20-01 30703-01-13-00"
K=(--profile --kgrid fine)

lmc=("$NL/ni5100070106mpu7_sr.pha" --source LMCX-1 --emin 1.0 --emax 10 --comp thcomp --lines "${K[@]}" --rmf "$NL/ni5100070106mpu7.rmf"
     --arf "$NL/ni5100070106mpu7.arf" --bkg "$NL/ni5100070106mpu7_bg.pha"
     --add nu${ol}A01_sr_grp.pha,nu${ol}A01_sr.rmf,nu${ol}A01_sr.arf,nu${ol}A01_bk.pha,3,30 --add nu${ol}B01_sr_grp.pha,nu${ol}B01_sr.rmf,nu${ol}B01_sr.arf,nu${ol}B01_bk.pha,3,30)

# Cyg X-1 epochs: NICER obsid, event folder, NuSTAR folder (May: the half of 80902318002 simultaneous with that NICER window)
CYG="6643010101:event_cl:80902318002/out_s1:80902318002 6643010102:event_cl:80902318002/out_s2:80902318002 6643010103:event_cl_det:80902318006/out:80902318006"
cyg() {   # cyg EPOCH-SPEC SUBDIR TAG EXTRA-ARGS...
  local n d u o; IFS=: read n d u o <<< "$1"; shift; local sub=$1 tag=$2; shift 2
  local E=$NC/$n/xti/$d
  ufit "$UC/$u" $sub ${n}_$tag "$E/ni${n}mpu7_sr.pha" --source CygX-1 --emin 1.0 --emax 10 --comp thcomp --lines --refl "${K[@]}" \
      --rmf "$E/ni${n}mpu7.rmf" --arf "$E/ni${n}mpu7.arf" --bkg "$E/ni${n}mpu7_bg.pha" \
      --add nu${o}A01_sr_grp.pha,nu${o}A01_sr.rmf,nu${o}A01_sr.arf,nu${o}A01_bk.pha,3,79 \
      --add nu${o}B01_sr_grp.pha,nu${o}B01_sr.rmf,nu${o}B01_sr.arf,nu${o}B01_bk.pha,3,79 "$@"
}
grs() {   # grs OBSID TAG EXTRA-ARGS...
  local o=$1 id=${1//-/} tag=$2; shift 2
  ufit "$G/$o" uniform/grs1915 ${o}_$tag xp${id}_s2.pha --rmf xp${id}.rsp --bkg xp${id}_b2.pha \
      --source GRS1915+105 --emin 3 --emax 25 --sys 0.01 --comp thcomp --lines --wind "${K[@]}" "$@"
}
# 1-sigma edges: tag:flag:value
EDGE_CYG="M19.0:--mass:19.0 M23.4:--mass:23.4 D2.05:--dist:2.05 D2.40:--dist:2.40 f1.6:--fcol:1.6 f1.8:--fcol:1.8"   # Miller-Jones+21
EDGE_LMC="M9.50:--mass:9.50 M12.32:--mass:12.32 D45.88:--dist:45.88 D50.32:--dist:50.32 f1.6:--fcol:1.6 f1.8:--fcol:1.8"   # Orosz+09
EDGE_GRS="M10.4:--mass:10.4 M14.4:--mass:14.4 D7.0:--dist:7.0 D10.6:--dist:10.6 f1.6:--fcol:1.6 f1.8:--fcol:1.8"   # Reid+14, as before

# nominal fits first (longest first), then the edges (longest first)
for e in $CYG; do throttle; cyg $e uniform/cygx1 U &  done
throttle; ufit "$UL" uniform/lmcx1 U "${lmc[@]}" &
for i in 60 55 57.5 61 61.5 62.5 65; do for o in $OBS; do throttle; grs $o U_i$i --incl $i & done; done
for v in $EDGE_CYG; do IFS=: read t f x <<< "$v"; for e in $CYG; do throttle; cyg $e uniform/cygx1 U_$t $f $x & done; done
for v in $EDGE_GRS; do IFS=: read t f x <<< "$v"; for o in $OBS; do throttle; grs $o U_$t $f $x & done; done
for v in $EDGE_LMC; do IFS=: read t f x <<< "$v"; throttle; ufit "$UL" uniform/lmcx1 U_$t "${lmc[@]}" $f $x & done
wait; echo "$(date '+%d %H:%M') uniform fits finished"
