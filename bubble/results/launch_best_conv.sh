#!/bin/zsh
# Bubble convergence sequences on the final boundary data (boundary_best_chi*.npz: 96x72x57 K18 rows to 0.95, 80x112x71 K34
# at 0.9942), static fillings (W = 0), for fig:bubbleconv (26 Nov 2026).
#   chi 0.3, 0.7, 0.9, 0.95: one chain each, grids (12,8) (16,12) (20,16) (24,20) (28,24) in turn
#   chi 0.9942: (24,16) (32,20) (40,24) (48,28) in parallel   [(56,32), ~2-3 h, deferred]
# 8 processes at most (nine-cores budget). Each job single-threaded. Status: bash bubble/monitor.sh 30
setopt NO_BG_NICE; cd "$(git rev-parse --show-toplevel)"/bubble; source ~/.venvs/blackshell/bin/activate
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run() { caffeinate -i python3 run_bubble.py $1 $2 $3 --best > results/log_$1_$2_$3_--best.log 2>&1 }
chain() { local c=$1; for g in "12 8" "16 12" "20 16" "24 20" "28 24"; do run $c ${=g}; done; echo "$(date '+%H:%M:%S') chain $c done" }
for c in 0.3 0.7 0.9 0.95; do chain $c & done
for g in "24 16" "32 20" "40 24" "48 28"; do run 0.9942 ${=g} & done
wait
echo "$(date '+%H:%M:%S') all done"
