#!/bin/bash
# Cyg X-1, final pass: the three epochs with krdisk, bsdisk (pure-AdS shell) and thdisk. bsdisk is in the list only for
# seeding: fit_real.py's last step restarts every model from the non-disk parameters of the overall best model, so a deeper
# minimum of the line/Comptonisation parameters found by any model reaches the Kerr and thermal-shell fits too (the paper
# uniform run had bsdisk; the 27 Nov thermal runs did not and stayed up to ~1.6 higher). Profiles in steps of 0.01 over
# 0.93-0.99 for every model, split in two processes per epoch (0.93-0.96 and 0.97-0.99; each repeats the free fits).
# fit_real.py writes the plotted spectra (_spectra.npz).
#   nohup caffeinate -i bash tidal_ads/xspec/fit_cyg_thermal_all4.sh > tidal_ads/results/xspec/cygx1/run_all4.log 2>&1 &   (6 processes, ~3 h)
source "$(dirname "$0")/../../xspec/runs/config.sh"
O="$REPO/tidal_ads/results/xspec/cygx1"; NC=$NICER_CYG; UC=$NUSTAR_CYG
CYG="6643010101:event_cl:80902318002/out_s1:80902318002 6643010102:event_cl:80902318002/out_s2:80902318002 6643010103:event_cl_det:80902318006/out:80902318006"
echo "$(date '+%d %H:%M') start"
run() {   # run EPOCH-SPEC HALF PGRID
  local n d u o; IFS=: read n d u o <<< "$1"; local E=$NC/$n/xti/$d W=$UC/$u t=U_all4_$2
  ( cd "$W" && python3 -u "$FIT" "$E/ni${n}mpu7_sr.pha" --source CygX-1 --emin 1.0 --emax 10 --comp thcomp --lines --refl \
      --profile --pgrid $3 --models krdisk,bsdisk,thdisk \
      --rmf "$E/ni${n}mpu7.rmf" --arf "$E/ni${n}mpu7.arf" --bkg "$E/ni${n}mpu7_bg.pha" \
      --add nu${o}A01_sr_grp.pha,nu${o}A01_sr.rmf,nu${o}A01_sr.arf,nu${o}A01_bk.pha,3,79 \
      --add nu${o}B01_sr_grp.pha,nu${o}B01_sr.rmf,nu${o}B01_sr.arf,nu${o}B01_bk.pha,3,79 --tag ${n}_$t > "fit_${n}_$t.log" 2>&1 )
  if [ -f "$W/fit_real_CygX-1_${n}_${t}_spectra.npz" ]; then
    cp "$W"/fit_real_CygX-1_${n}_${t}.txt "$W"/fit_real_CygX-1_${n}_${t}*.png "$W"/fit_real_CygX-1_${n}_${t}_spectra.npz "$O/"; echo "$(date +%H:%M) $n $2 done"
  else
    echo "$(date +%H:%M) $n $2 FAILED, see $W/fit_${n}_$t.log"; tail -5 "$W/fit_${n}_$t.log"
  fi
}
for e in $CYG; do run "$e" lo 0.93:0.96 & sleep 3; run "$e" hi 0.97:0.99 & sleep 3; done
wait; echo "$(date '+%d %H:%M') all done"
