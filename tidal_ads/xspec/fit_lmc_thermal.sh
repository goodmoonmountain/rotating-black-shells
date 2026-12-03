#!/bin/bash
# Validation of the thermal branch on real data: LMC X-1 nominal fit (NICER + NuSTAR, as the paper's uniform run "U" in
# xspec/runs/07_fit_uniform.sh) with our Kerr disk (krdisk) and the thermal-branch disk (thdisk), spin profiles for both.
#   bash tidal_ads/xspec/fit_lmc_thermal.sh            (needs tidal_ads/results/disk/templates_thermal.npz; ~1 h, 1 process)
# Same data, energy ranges, Comptonisation (thcomp), lines, fine Kerr grid and binary (i 36.38, M 10.91, D 48.1, f_col 1.7)
# as the paper run; only the models differ. chi^2 is the goodness-of-fit statistic.
# Output: tidal_ads/results/xspec/lmcx1/fit_real_LMCX-1_U_thermal.{txt,png,_profile.png}; log in the NuSTAR folder.
source "$(dirname "$0")/../../xspec/runs/config.sh"
NL=$NICER_LMC/5100070106/xti/event_cl; UL=$NUSTAR_LMC/90801324002/out; ol=90801324002
# MODELS/TAG (env): e.g. MODELS=kerrbb,krdisk,thdisk TAG=U_thermal_kbb, so that kerrbb is fitted first and seeds the others
# with its absorption, Comptonisation and lines, as in the paper run (27 Nov: the krdisk,thdisk-only run sat in a worse minimum).
D="$REPO/tidal_ads/results/xspec/lmcx1"; mkdir -p "$D"; t=${TAG:-U_thermal}
( cd "$UL" && python3 -u "$FIT" "$NL/ni5100070106mpu7_sr.pha" --source LMCX-1 --emin 1.0 --emax 10 --comp thcomp --lines \
    --profile --kgrid fine --models ${MODELS:-krdisk,thdisk} --rmf "$NL/ni5100070106mpu7.rmf" --arf "$NL/ni5100070106mpu7.arf" \
    --bkg "$NL/ni5100070106mpu7_bg.pha" \
    --add nu${ol}A01_sr_grp.pha,nu${ol}A01_sr.rmf,nu${ol}A01_sr.arf,nu${ol}A01_bk.pha,3,30 \
    --add nu${ol}B01_sr_grp.pha,nu${ol}B01_sr.rmf,nu${ol}B01_sr.arf,nu${ol}B01_bk.pha,3,30 --tag $t > "fit_$t.log" 2>&1 )
if grep -q "^thdisk" "$UL"/fit_real_*_$t.txt 2>/dev/null; then
  cp "$UL"/fit_real_*_$t.txt "$UL"/fit_real_*_$t*.png "$D/" 2>/dev/null; echo "$(date +%H:%M) done -> $D"
else
  echo "$(date +%H:%M) FAILED, see $UL/fit_$t.log"; tail -5 "$UL/fit_$t.log"
fi
