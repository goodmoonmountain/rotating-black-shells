#!/bin/bash
# Cyg X-1 epochs 1 and 2, refit of the profiles at 0.97, 0.98, 0.99 with krdisk,thdisk only (the seeding of the 27 Nov
# first pass). In the four-model run the shell profile of epoch 2 at 0.98 came out ~15 above the trend set by the first-pass
# point at 0.9796 (a profile point stuck in a shallower minimum, ~100 above the epoch minimum).
#   nohup caffeinate -i bash tidal_ads/xspec/fit_cyg_thermal_top12.sh > tidal_ads/results/xspec/cygx1/run_top12.log 2>&1 &   (2 processes)
source "$(dirname "$0")/../../xspec/runs/config.sh"
O="$REPO/tidal_ads/results/xspec/cygx1"; NC=$NICER_CYG; UC=$NUSTAR_CYG
echo "$(date '+%d %H:%M') start"
run() {   # run EPOCH-SPEC
  local n d u o; IFS=: read n d u o <<< "$1"; local E=$NC/$n/xti/$d W=$UC/$u t=U_top
  ( cd "$W" && python3 -u "$FIT" "$E/ni${n}mpu7_sr.pha" --source CygX-1 --emin 1.0 --emax 10 --comp thcomp --lines --refl \
      --profile --pgrid 0.97:0.99 --models krdisk,thdisk \
      --rmf "$E/ni${n}mpu7.rmf" --arf "$E/ni${n}mpu7.arf" --bkg "$E/ni${n}mpu7_bg.pha" \
      --add nu${o}A01_sr_grp.pha,nu${o}A01_sr.rmf,nu${o}A01_sr.arf,nu${o}A01_bk.pha,3,79 \
      --add nu${o}B01_sr_grp.pha,nu${o}B01_sr.rmf,nu${o}B01_sr.arf,nu${o}B01_bk.pha,3,79 --tag ${n}_$t > "fit_${n}_$t.log" 2>&1 )
  if [ -f "$W/fit_real_CygX-1_${n}_${t}_spectra.npz" ]; then
    cp "$W"/fit_real_CygX-1_${n}_${t}.txt "$W"/fit_real_CygX-1_${n}_${t}*.png "$W"/fit_real_CygX-1_${n}_${t}_spectra.npz "$O/"; echo "$(date +%H:%M) $n done"
  else
    echo "$(date +%H:%M) $n FAILED, see $W/fit_${n}_$t.log"; tail -5 "$W/fit_${n}_$t.log"
  fi
}
for e in 6643010101:event_cl:80902318002/out_s1:80902318002 6643010102:event_cl:80902318002/out_s2:80902318002; do run "$e" & sleep 3; done
wait; echo "$(date '+%d %H:%M') all done"
