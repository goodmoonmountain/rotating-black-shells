#!/bin/bash
# 3 Dec 2026 (user's go for "additional runs as required" for smooth Fig. 15 curves): the 320x192 line offsets jitter by
# ~0.003 between 0.2 and 0.65 (e.g. 0.6: 0.0148 at 320, 0.0180 at 640). Computes every remaining Fig. 15 shell at 640x384
# (i = 27.5) and the Kerr 640x384 templates 0.04-0.19 that the 320 grid has, so that the whole line curve comes from one
# screen. At most 9 compute processes; low spins first. Then refits 640 with LINE_DEPOSIT=tsc (fit before kept as
# *_73kerr_8sh). Rows: thermal_combined_pre26nov.pkl. Logs: tidal_ads/results/disk/logs/shell640all/. Monitor: watch_shell640_all.sh
cd "$(dirname "$0")/../.." || exit 1; source ~/.venvs/blackshell/bin/activate
export THERMAL_ROWS=$PWD/tidal_ads/nonpert/results/thermal_combined_pre26nov.pkl
D=tidal_ads/results/disk; KD=raytracing/results/disk; L=$D/logs/shell640all; mkdir -p $L
R=$PWD; n() { pgrep -f 'MacOS/Python .*run_disk' | wc -l | tr -d ' '; }
launch() { while [ $(n) -ge 9 ]; do sleep 10; done
  ( echo "START $(date +%s)" > $R/$L/$1.log; (eval "$2") >> $R/$L/$1.log 2>&1; echo "END $(date +%s) rc $?" >> $R/$L/$1.log ) & sleep 4; }
for a in 0.04 0.06 0.08 0.09 0.1 0.11 0.12 0.14 0.16 0.18 0.19; do
  [ -e $KD/kerr_a${a}000_i27.5_640x384.pkl ] || ls $KD | grep -q "kerr_a$(printf %.5f $a)_i27.5_640x384" || launch kerr_$a "cd raytracing && python3 run_disk.py kerr $a 27.5 640 384"; done
for c in 0.1 0.16 0.2 0.24 0.35 0.4 0.45 0.5 0.55 0.65 0.8 0.87 0.88 0.89 0.91 0.92 0.93 0.94 0.9653 0.9796 0.988 0.9942; do
  ls $D | grep -q "chi$(printf %.4f $c)_i27.5_640x384.pkl" || launch shell_$c "python3 tidal_ads/raytracing/run_disk_thermal.py $c 27.5 640 384"; done
wait; echo "images done $(date +%T)"
for f in $KD/kerr_*_i27.5_640x384.pkl; do [ -e $D/$(basename $f) ] || ln -s "$PWD/$f" $D/; done
for e in txt pkl; do cp $D/fit_640x384_i27.5.$e $D/fit_640x384_i27.5_73kerr_8sh.$e; done
(cd raytracing && DISK_DIR=../$D LINE_DEPOSIT=tsc python3 fit_disk.py 640 384 27.5 > ../$L/fit_640.log 2>&1) && echo "fit 640 ok" || echo "fit 640 FAILED"
echo "all done $(date +%T)"
