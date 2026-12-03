#!/bin/bash
# Cyg X-1 epoch 3 (6643010103), refit of the top of the profiles. In the four-model run (fit_cyg_thermal_all4.sh) the
# thermal shell, reseeded from the pure-AdS shell's non-disk parameters, settled at chi2 3014.1 instead of the 3011.2 that
# the krdisk,thdisk run found (27 Nov), and its profile at 0.98/0.99 came out 3-5 above the first pass at 0.988. Here only
# krdisk,thdisk (the seeding that found the deeper minimum), profiles at 0.97, 0.98, 0.99 (_a) and 0.975, 0.985, 0.995 (_b).
#   nohup caffeinate -i bash tidal_ads/xspec/fit_cyg_thermal_ep3.sh > tidal_ads/results/xspec/cygx1/run_ep3.log 2>&1 &   (2 processes)
source "$(dirname "$0")/../../xspec/runs/config.sh"
O="$REPO/tidal_ads/results/xspec/cygx1"; NC=$NICER_CYG; UC=$NUSTAR_CYG
echo "$(date '+%d %H:%M') start"
run() {   # run HALF PGRID
  local n=6643010103 o=80902318006; local E=$NC/$n/xti/event_cl_det W=$UC/$o/out t=U_ep3_$1
  ( cd "$W" && python3 -u "$FIT" "$E/ni${n}mpu7_sr.pha" --source CygX-1 --emin 1.0 --emax 10 --comp thcomp --lines --refl \
      --profile --pgrid $2 --models krdisk,thdisk \
      --rmf "$E/ni${n}mpu7.rmf" --arf "$E/ni${n}mpu7.arf" --bkg "$E/ni${n}mpu7_bg.pha" \
      --add nu${o}A01_sr_grp.pha,nu${o}A01_sr.rmf,nu${o}A01_sr.arf,nu${o}A01_bk.pha,3,79 \
      --add nu${o}B01_sr_grp.pha,nu${o}B01_sr.rmf,nu${o}B01_sr.arf,nu${o}B01_bk.pha,3,79 --tag ${n}_$t > "fit_${n}_$t.log" 2>&1 )
  if [ -f "$W/fit_real_CygX-1_${n}_${t}_spectra.npz" ]; then
    cp "$W"/fit_real_CygX-1_${n}_${t}.txt "$W"/fit_real_CygX-1_${n}_${t}*.png "$W"/fit_real_CygX-1_${n}_${t}_spectra.npz "$O/"; echo "$(date +%H:%M) $1 done"
  else
    echo "$(date +%H:%M) $1 FAILED, see $W/fit_${n}_$t.log"; tail -5 "$W/fit_${n}_$t.log"
  fi
}
run a 0.97:0.99 & sleep 3; run b 0.975:0.995 &
wait; echo "$(date '+%d %H:%M') all done"
