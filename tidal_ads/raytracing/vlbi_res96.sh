#!/bin/bash
# launcher of vlbi_res96.py: 9 processes, chi 0.85/0.9/0.95 x i 60/70/80 (the region of the VLBI residual).
#   setopt NO_BG_NICE; nohup caffeinate -i bash tidal_ads/raytracing/vlbi_res96.sh > tidal_ads/results/images/vlbi_res96/run.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
source ~/.venvs/blackshell/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
L=tidal_ads/results/images/vlbi_res96
echo "$(date '+%d %H:%M') start"
for c in 0.85 0.9 0.95; do for i in 60 70 80; do
  ( python3 -u tidal_ads/raytracing/vlbi_res96.py $c $i > $L/log_c${c}_i$i.txt 2>&1; echo "$(date +%H:%M) c$c i$i exit $?" ) &
  sleep 2
done; done
wait; echo "$(date '+%d %H:%M') all done"
