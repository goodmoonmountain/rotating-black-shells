#!/bin/bash
# One zero-noise injection-recovery run of the black-shell amplitude A (gw/injection_timing.py, run to the end: dynesty
# with 500 live points, dlogz < 0.1). GW241011's maximum-likelihood sample is injected into zero noise with LVK's noise
# curves, once with the black shell's quadrupole (A = 1) and once as Kerr (A = 0), and recovered with A ~ U(-50, 50) free.
# Run from the repository root, in the environment of requirements_gw.txt, with the LVK data release in ~/gw241011:
#   NPOOL=24 bash gw/run_injection.sh                                   # A = 1, TIGER, full band  -> A1_full_np24
#   INJ_A=0 NPOOL=24 bash gw/run_injection.sh                           # Kerr injection           -> A0_full_np24
#   INJ_FCUT=458 [INJ_A=0] NPOOL=24 bash gw/run_injection.sh            # likelihood cut at 458 Hz -> A1_fcut458_np24
#   INJ_MODEL=phase23 INJ_FCUT=458 [INJ_A=0] NPOOL=24 bash gw/run_injection.sh   # analytic 2PN+3PN phase (shell_phase.py)
# The stored runs (gw/runs/inj_A50/) used 24 worker processes on half of a 48-core cluster node: 8-17 h each for TIGER,
# 27-37 h for phase23 (about 2x the time per likelihood call). If a run is stopped, rerun the same command with
# INJ_RESUME=1 in front: bilby restarts from its checkpoint ($INJ_OUT/inj_timing_resume.pickle, written every 10 min).
# Workers are replaced after POOL_MAXTASKS tasks (default 20), because LAL leaks memory on failed waveform calls.
set -euo pipefail
cd "$(dirname "$0")/.."
export NPOOL=${NPOOL:?set NPOOL}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TAG=${INJ_FCUT:+fcut$INJ_FCUT}; TAG=${TAG:-full}; [ -n "${INJ_MODEL:-}" ] && [ "$INJ_MODEL" != tiger ] && TAG=${TAG}_$INJ_MODEL
export INJ_OUT=$PWD/gw/runs/inj_A50/A${INJ_A:-1}_${TAG}_np$NPOOL
mkdir -p "$INJ_OUT"
echo "CPUs $(getconf _NPROCESSORS_ONLN), NPOOL $NPOOL, A ${INJ_A:-1}, f_cut ${INJ_FCUT:-none}, model ${INJ_MODEL:-tiger}, resume ${INJ_RESUME:-0}, start $(date)"
python gw/injection_timing.py >> "$INJ_OUT/run.log" 2>&1
echo "python exit $?, end $(date)"
