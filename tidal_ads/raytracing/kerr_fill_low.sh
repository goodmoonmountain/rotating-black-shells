#!/bin/bash
# 2 Dec 2026: below 0.7 the Kerr line grid is sparse (0.2, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7), and the line spin of the shell at
# chi = 0.3 moved by 0.0067 from 320x192 to 640x384 (spacing 0.2 there). Adds 17 Kerr spins at both resolutions, at most 9
# processes, then refits both screens with LINE_DEPOSIT=tsc (old fits kept as *_56kerr_tsc).
cd "$(dirname "$0")/../.." || exit 1; source ~/.venvs/blackshell/bin/activate
D=tidal_ads/results/disk; KD=raytracing/results/disk; L=$D/logs/kerr_low; mkdir -p $L
SP="0.22 0.24 0.26 0.28 0.3 0.32 0.35 0.42 0.44 0.46 0.48 0.57 0.58 0.59 0.67 0.68 0.69"
for r in "320 192" "640 384"; do set -- $r
  printf '%s\n' $SP | xargs -P 9 -I{} sh -c "cd raytracing && python3 run_disk.py kerr {} 27.5 $1 $2 > ../$L/kerr_{}_$1.log 2>&1 && echo 'kerr {} $1 ok' || echo 'kerr {} $1 FAILED'"
done
for f in $KD/kerr_*_i27.5_320x192.pkl $KD/kerr_*_i27.5_640x384.pkl; do [ -e $D/$(basename $f) ] || ln -s "$PWD/$f" $D/; done
for r in "320 192" "640 384"; do set -- $r
  for e in txt pkl; do cp $D/fit_$1x$2_i27.5.$e $D/fit_$1x$2_i27.5_56kerr_tsc.$e; done
  (cd raytracing && DISK_DIR=../$D LINE_DEPOSIT=tsc python3 fit_disk.py $1 $2 27.5 > ../$L/fit_$1.log 2>&1) && echo "fit $1 ok" || echo "fit $1 FAILED"
done
echo "all done $(date +%T)"
