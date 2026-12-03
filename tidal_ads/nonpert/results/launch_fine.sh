#!/bin/bash
# fine-grid thermal limit runs, A then B (one process at a time: 9-core cap shared with the bubble run)
cd "$(dirname "$0")/.."
source ~/.venvs/blackshell/bin/activate
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -u run_limit_fine.py 80 56 33 0.049 72 96 61 30 0.014 28800 > results/limit_fine_72_96_61_K30.log 2>&1
python3 -u run_limit_fine.py 80 56 33 0.049 80 112 71 34 0.014 36000 > results/limit_fine_80_112_71_K34.log 2>&1
