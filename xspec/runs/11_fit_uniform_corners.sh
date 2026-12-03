#!/bin/bash
# Step 11: corner fits, i.e. two or three of mass, distance, colour correction (and inclination for GRS 1915+105) moved together
# to their 1-sigma edges. They test the collapse of the edge fits onto xi = D f_col^2 / M used by the exploratory Monte Carlo
# (results/uniform/xi_mc/); predictions written beforehand in results/uniform/corners_predictions.md.
# Same protocol, data and flags as 07_fit_uniform.sh / 08_fit_uniform_grs_incl.sh (functions copied unchanged); tags U_X...
# 22 fits: 9 Cyg X-1 (~6 h each), 4 LMC X-1 and 9 GRS 1915+105 (~1 h each). NJOBS counts every running fit_real.py.
#   DRYRUN=1 bash 11_fit_uniform_corners.sh   prints the commands only
# Summaries: python3 xspec/runs/summarise_uniform.py XM19.0D2.05   (GRS with inclination: see summarise_uniform.py)
source "$(dirname "$0")/config.sh"
throttle() { [ -n "${DRYRUN:-}" ] && return; sleep 3; while [ "$(pgrep -f 'fit_real.py.*--tag' | wc -l)" -ge "$NJOBS" ]; do sleep 20; done; }
ufit() {   # same arguments as fit
  local sub=$2 tag=$3
  if [ -n "${DRYRUN:-}" ]; then echo "[dry] $tag :: ${*:4}"; return; fi
  pgrep -f -- "--tag $tag\$" > /dev/null && { echo "$(date +%H:%M) $tag: already running, skipped"; return; }
  ls "$OUT/$sub"/fit_real_*_"$tag".txt > /dev/null 2>&1 && { echo "$(date +%H:%M) $tag: already done, skipped"; return; }
  fit "$@"
}
echo "$(date '+%d %H:%M') starting corners, NJOBS=$NJOBS"
NL=$NICER_LMC/5100070106/xti/event_cl; UL=$NUSTAR_LMC/90801324002/out; ol=90801324002
NC=$NICER_CYG; UC=$NUSTAR_CYG; G=$RXTE_GRS; OBS="10408-01-20-00 10408-01-20-01 30703-01-13-00"
K=(--profile --kgrid fine)
lmc=("$NL/ni5100070106mpu7_sr.pha" --source LMCX-1 --emin 1.0 --emax 10 --comp thcomp --lines "${K[@]}" --rmf "$NL/ni5100070106mpu7.rmf"
     --arf "$NL/ni5100070106mpu7.arf" --bkg "$NL/ni5100070106mpu7_bg.pha"
     --add nu${ol}A01_sr_grp.pha,nu${ol}A01_sr.rmf,nu${ol}A01_sr.arf,nu${ol}A01_bk.pha,3,30 --add nu${ol}B01_sr_grp.pha,nu${ol}B01_sr.rmf,nu${ol}B01_sr.arf,nu${ol}B01_bk.pha,3,30)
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
# corners: TAG|flags   (longest first: Cyg, then GRS, then LMC)
COR_CYG=("XM19.0D2.05|--mass 19.0 --dist 2.05" "XD2.05f1.8|--dist 2.05 --fcol 1.8" "XM19.0D2.40f1.6|--mass 19.0 --dist 2.40 --fcol 1.6")
COR_GRS=("XD10.6_i55|--dist 10.6 --incl 55" "XD7.0_i65|--dist 7.0 --incl 65" "XM14.4_i62.5|--mass 14.4 --incl 62.5")
COR_LMC=("XM12.32D45.88f1.6|--mass 12.32 --dist 45.88 --fcol 1.6" "XM12.32f1.6|--mass 12.32 --fcol 1.6" "XM12.32D45.88|--mass 12.32 --dist 45.88" "XD45.88f1.6|--dist 45.88 --fcol 1.6")
for c in "${COR_CYG[@]}"; do t=${c%%|*}; f=${c#*|}; for e in $CYG; do throttle; cyg $e uniform/cygx1 U_$t $f & done; done
for c in "${COR_GRS[@]}"; do t=${c%%|*}; f=${c#*|}; for o in $OBS; do throttle; grs $o U_$t $f & done; done
for c in "${COR_LMC[@]}"; do t=${c%%|*}; f=${c#*|}; throttle; ufit "$UL" uniform/lmcx1 U_$t "${lmc[@]}" $f & done
wait; echo "$(date '+%d %H:%M') corner fits finished"
