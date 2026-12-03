#!/bin/bash
# Direct thermal-branch fit of Cyg X-1 (replaces the "shortcut" Kerr fit read through the map a*(chi); user's go 27 Nov 2026).
#   nohup caffeinate -i bash tidal_ads/xspec/fit_cyg_thermal.sh > tidal_ads/results/xspec/cygx1/run.log 2>&1 &
#   monitor: bash tidal_ads/xspec/watch_cyg_thermal.sh
# 1. outer images of the 21 thermal disk rows at 27.5 deg (9 processes, single-threaded)
# 2. templates_thermal.npz rebuilt with incs [27.5, 36.4] (the 36.4-only file is kept as templates_thermal_i36.4only.npz)
# 3. the three 2023 epochs (NICER + NuSTAR), set up exactly as the paper uniform run U (xspec/runs/07_fit_uniform.sh, cyg()),
#    models krdisk + thdisk with spin profiles, nominal binary (i 27.51, M 21.2, D 2.22, f_col 1.7); 3 processes, ~6 h.
#    Common spin afterwards = sum of the three profiles. chi^2 is the goodness-of-fit statistic; chi is the shell spin.
# Output: tidal_ads/results/xspec/cygx1/fit_real_CygX-1_<obsid>_U_thermal.{txt,png,_profile.png}
source "$(dirname "$0")/../../xspec/runs/config.sh"
D="$REPO/tidal_ads/results/disk"; O="$REPO/tidal_ads/results/xspec/cygx1"; mkdir -p "$O"; t=U_thermal
VPY="$HOME/.venvs/blackshell/bin/python3"
echo "$(date '+%d %H:%M') start"

# 1 + 2: images and templates (venv python, not henv)
if [ ! -f "$D/templates_thermal_i36.4only.npz" ]; then cp "$D/templates_thermal.npz" "$D/templates_thermal_i36.4only.npz"; fi
# The 27.5/36.4 images were made on 23 Nov from the rows before the 26 Nov update (0.9653 and 0.988 have since moved to
# 0.96597/0.98771): add the outer image from the same rows, so each picture and the 36.4 templates share one geometry.
# One thread per process (jax would otherwise spread each over ~2 cores): 9 processes = the Mac's cap.
export THERMAL_ROWS="$REPO/tidal_ads/nonpert/results/thermal_combined_pre26nov.pkl"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$VPY" -u "$REPO/tidal_ads/raytracing/outer_grid_thermal.py" 27.5 9 > "$D/outer_27.5.log" 2>&1
unset THERMAL_ROWS XLA_FLAGS
grep -q FAILED "$D/outer_27.5.log" && { echo "$(date +%H:%M) outer images FAILED, see $D/outer_27.5.log"; exit 1; }
echo "$(date +%H:%M) outer images done"
"$VPY" -u "$REPO/tidal_ads/raytracing/make_templates_thermal.py" > "$D/templates_27.5.log" 2>&1 || { echo "templates FAILED"; cat "$D/templates_27.5.log"; exit 1; }
"$VPY" -c "import numpy as np; d=np.load('$D/templates_thermal.npz'); i=list(d['incs']); print('templates incs', i); assert 27.5 in i and 36.4 in i" || exit 1
echo "$(date +%H:%M) templates rebuilt"

# 3: the three epochs in parallel
NC=$NICER_CYG; UC=$NUSTAR_CYG
CYG="6643010101:event_cl:80902318002/out_s1:80902318002 6643010102:event_cl:80902318002/out_s2:80902318002 6643010103:event_cl_det:80902318006/out:80902318006"
run_epoch() {
  local n d u o; IFS=: read n d u o <<< "$1"; local E=$NC/$n/xti/$d W=$UC/$u
  ( cd "$W" && python3 -u "$FIT" "$E/ni${n}mpu7_sr.pha" --source CygX-1 --emin 1.0 --emax 10 --comp thcomp --lines --refl \
      --profile --kgrid fine --models krdisk,thdisk \
      --rmf "$E/ni${n}mpu7.rmf" --arf "$E/ni${n}mpu7.arf" --bkg "$E/ni${n}mpu7_bg.pha" \
      --add nu${o}A01_sr_grp.pha,nu${o}A01_sr.rmf,nu${o}A01_sr.arf,nu${o}A01_bk.pha,3,79 \
      --add nu${o}B01_sr_grp.pha,nu${o}B01_sr.rmf,nu${o}B01_sr.arf,nu${o}B01_bk.pha,3,79 --tag ${n}_$t > "fit_${n}_$t.log" 2>&1 )
  local f; f=$(ls "$W"/fit_real_*_${n}_$t.txt 2>/dev/null | head -1)
  if [ -n "$f" ] && grep -q "^thdisk" "$f"; then
    cp "$W"/fit_real_*_${n}_$t.txt "$W"/fit_real_*_${n}_$t*.png "$O/" 2>/dev/null; echo "$(date +%H:%M) $n done -> $O"
  else
    echo "$(date +%H:%M) $n FAILED, see $W/fit_${n}_$t.log"; tail -5 "$W/fit_${n}_$t.log"
  fi
}
for e in $CYG; do run_epoch "$e" & sleep 3; done
wait
echo "$(date '+%d %H:%M') all done"
