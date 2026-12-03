#!/bin/bash
# 2 Dec 2026 (user: "do additional runs at even lower spins"): shells 0.1, 0.16, 0.2, 0.24 at 320x192 and Kerr 0.04-0.19
# at 320x192 for their line fits; at most 9 compute processes in total (shell_fill_low.sh runs alongside). After both are
# done, refits 320x192 and 640x384 with LINE_DEPOSIT=tsc.
cd "$(dirname "$0")/../.." || exit 1; source ~/.venvs/blackshell/bin/activate
export THERMAL_ROWS=$PWD/tidal_ads/nonpert/results/thermal_combined_pre26nov.pkl
D=tidal_ads/results/disk; KD=raytracing/results/disk; L=$D/logs/shellfill; mkdir -p $L
n() { pgrep -f 'MacOS/Python .*run_disk' | wc -l | tr -d ' '; }
launch() { while [ $(n) -ge 9 ]; do sleep 10; done; ( echo "START $(date +%s)" > $L/$1.log; eval "$2" >> $L/$1.log 2>&1; echo "END $(date +%s) rc $?" >> $L/$1.log; echo "$1 done" ) & sleep 4; }
for c in 0.2 0.24 0.16 0.1; do launch shell_${c}_320 "python3 tidal_ads/raytracing/run_disk_thermal.py $c 27.5 320 192"; done
for a in 0.04 0.06 0.08 0.09 0.1 0.11 0.12 0.14 0.16 0.18 0.19; do launch kerr_${a}_320 "cd raytracing && python3 run_disk.py kerr $a 27.5 320 192"; done
wait
for f in $KD/kerr_*_i27.5_320x192.pkl; do [ -e $D/$(basename $f) ] || ln -s "$PWD/$f" $D/; done
while pgrep -f shell_fill_low.sh > /dev/null; do sleep 20; done
for r in "320 192" "640 384"; do set -- $r
  (cd raytracing && DISK_DIR=../$D LINE_DEPOSIT=tsc python3 fit_disk.py $1 $2 27.5 > ../$L/fitall_$1.log 2>&1) && echo "fit $1 ok" || echo "fit $1 FAILED"
done
echo "all done $(date +%T)"
