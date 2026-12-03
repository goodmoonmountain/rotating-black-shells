#!/bin/bash
# 3 Dec 2026: the 640x384 line fits at chi = 0.35, 0.4, 0.55, 0.65 fall in gaps of 0.05-0.07 in the Kerr line grid (0.35-0.42,
# 0.5-0.55, 0.6-0.65), where the spline and template interpolation disagree by up to 0.0023. Adds 17 Kerr spins there at
# 640x384 and 320x192 (i = 27.5), at most 9 compute processes in total. Refits are done afterwards (shell640_all.sh refits
# 640 at its end; 320 by hand). Logs: tidal_ads/results/disk/logs/kerr_mid/. Monitor: watch_kerr_mid.sh
cd "$(dirname "$0")/../.." || exit 1; source ~/.venvs/blackshell/bin/activate
D=tidal_ads/results/disk; KD=raytracing/results/disk; L=$D/logs/kerr_mid; mkdir -p $L; R=$PWD
n() { pgrep -f 'MacOS/Python .*run_disk' | wc -l | tr -d ' '; }
launch() { while [ $(n) -ge 9 ]; do sleep 10; done
  ( echo "START $(date +%s)" > $R/$L/$1.log; (eval "$2") >> $R/$L/$1.log 2>&1; echo "END $(date +%s) rc $?" >> $R/$L/$1.log ) & sleep 4; }
for r in "640 384" "320 192"; do set -- $r
  for a in 0.33 0.34 0.36 0.37 0.38 0.39 0.4 0.41 0.51 0.52 0.53 0.54 0.56 0.61 0.62 0.63 0.64; do
    launch kerr_${a}_$1 "cd raytracing && python3 run_disk.py kerr $a 27.5 $1 $2"; done; done
wait
for f in $KD/kerr_*_i27.5_320x192.pkl $KD/kerr_*_i27.5_640x384.pkl; do [ -e $D/$(basename $f) ] || ln -s "$PWD/$f" $D/; done
echo "all done $(date +%T)"
