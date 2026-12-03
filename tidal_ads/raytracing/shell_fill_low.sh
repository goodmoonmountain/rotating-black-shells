#!/bin/bash
# 2 Dec 2026: the line offset of Fig. 15 bends between 0.45 and 0.7, where only shells 0.45, 0.6, 0.7 exist. Adds shells
# 0.35, 0.4, 0.5, 0.55, 0.65 at 320x192 and 0.6, 0.7 at 640x384 (rows: thermal_combined_pre26nov.pkl, as before), 7 at
# once, then refits both screens with LINE_DEPOSIT=tsc (fits before kept as *_73kerr). Monitor: watch_shell_fill.sh
cd "$(dirname "$0")/../.." || exit 1; source ~/.venvs/blackshell/bin/activate
export THERMAL_ROWS=$PWD/tidal_ads/nonpert/results/thermal_combined_pre26nov.pkl
D=tidal_ads/results/disk; L=$D/logs/shellfill; mkdir -p $L
printf '%s\n' "0.6 640 384" "0.7 640 384" "0.35 320 192" "0.4 320 192" "0.5 320 192" "0.55 320 192" "0.65 320 192" | \
  xargs -P 7 -L 1 sh -c 'echo "START $(date +%s)" > '$L'/shell_$0_$1.log; python3 tidal_ads/raytracing/run_disk_thermal.py $0 27.5 $1 $2 >> '$L'/shell_$0_$1.log 2>&1 && r=0 || r=1; echo "END $(date +%s) rc $r" >> '$L'/shell_$0_$1.log; echo "shell $0 $1x$2 rc $r"'
for r in "320 192" "640 384"; do set -- $r
  for e in txt pkl; do cp $D/fit_$1x$2_i27.5.$e $D/fit_$1x$2_i27.5_73kerr.$e; done
  (cd raytracing && DISK_DIR=../$D LINE_DEPOSIT=tsc python3 fit_disk.py $1 $2 27.5 > ../$L/fit_$1.log 2>&1) && echo "fit $1 ok" || echo "fit $1 FAILED"
done
echo "all done $(date +%T)"
