#!/bin/zsh
# 25-26 Nov 2026 night (user's go): (1) ladder rung family (96,72,57) K18, chi 0.02-0.95, 3 threads, in parallel with
# (2) fine grids from chi = 0.95 (seed: 80x56x33 limit row at N_eq 0.1109) up to N_eq 0.0489 (chi 0.9912, where the existing
# fine rows start): A = 72x96x61 K30, then B = 80x112x71 K34 (never both: RAM), 6 threads. Output suffix _low (FINE_SUFFIX),
# so the existing limit_fine_*.pkl are not resumed or overwritten. Monitor: bash tidal_ads/nonpert/monitor_low_fine.sh [secs]
setopt NO_BG_NICE; cd "$(git rev-parse --show-toplevel)"/tidal_ads/nonpert; source ~/.venvs/blackshell/bin/activate
( export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=3" OMP_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
  K=18 caffeinate -i python3 -u run_family_thermal.py 96 72 57 > results/family_96_72_57_K18.log 2>&1 ) &
( export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=6" OMP_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6
  export FINE_SUFFIX=_low
  caffeinate -i python3 -u run_limit_fine.py 80 56 33 0.1109 72 96 61 30 0.0489 21600 > results/limit_fine_72_96_61_K30_low.log 2>&1
  caffeinate -i python3 -u run_limit_fine.py 80 56 33 0.1109 80 112 71 34 0.0489 25200 > results/limit_fine_80_112_71_K34_low.log 2>&1 ) &
wait
echo "$(date '+%H:%M:%S') all done"
