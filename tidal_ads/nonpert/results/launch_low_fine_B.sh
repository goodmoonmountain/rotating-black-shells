#!/bin/zsh
# Replaces the B step of launch_low_fine.sh (killed at 23:37): fine A used ~8 cores with 6 threads (total ~10 > 9-core cap).
# Waits for A (pid given as $1) to finish, then runs B = 80x112x71 K34 from chi 0.953 with 5 threads (~7 cores; family ~2).
setopt NO_BG_NICE; cd "$(git rev-parse --show-toplevel)"/tidal_ads/nonpert; source ~/.venvs/blackshell/bin/activate
while kill -0 $1 2>/dev/null; do sleep 30; done
echo "$(date '+%H:%M:%S') A finished, starting B"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=5" OMP_NUM_THREADS=5 VECLIB_MAXIMUM_THREADS=5
export FINE_SUFFIX=_low
caffeinate -i python3 -u run_limit_fine.py 80 56 33 0.1109 80 112 71 34 0.0489 25200 > results/limit_fine_80_112_71_K34_low.log 2>&1
echo "$(date '+%H:%M:%S') B done"
