#!/bin/zsh
# 26 Nov (user's go): third, coarser grid C = 64x80x51 K26 for the two-step convergence test of Fig. conv (c).
# Same seed as A, B (80x56x33 limit row near N_eq 0.1109 -> rows 0.10763, 0.10351), then lands exactly on B's N_eq values
# (results/neq_targets_fine.npy, from limit_fine_80_112_71_K34{_low,}.pkl) down to N_eq 0.0166 (chi ~0.999). 7 threads, alone.
setopt NO_BG_NICE; cd "$(git rev-parse --show-toplevel)"/tidal_ads/nonpert; source ~/.venvs/blackshell/bin/activate
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=6" OMP_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6
export NEQ_TARGETS=results/neq_targets_fine.npy
caffeinate -i python3 -u run_limit_fine.py 80 56 33 0.1109 64 80 51 26 0.0166 12600 > results/limit_fine_64_80_51_K26.log 2>&1
echo "$(date '+%H:%M:%S') C done"
