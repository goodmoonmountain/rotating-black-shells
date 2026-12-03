# Shared settings for the run scripts in xspec/runs/ (sourced by each of them, not run on its own).
# Edit the paths below, or override any of them in the environment, e.g.  DATA=/scratch/xray NJOBS=4 bash 02_fit_lmcx1.sh
# XSPEC cannot read a file whose path contains a space: keep the data folders free of spaces (the repository may have them).

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"     # the blackshells repository
FIT="$REPO/xspec/fit_real.py"

DATA=${DATA:-$HOME}                                  # parent of the data folders below
NICER_LMC=${NICER_LMC:-$DATA/nicer_lmcx1}            # NICER LMC X-1 (ObsID 5100070106)
NICER_CYG=${NICER_CYG:-$DATA/nicer_cygx1}            # NICER Cyg X-1 (6643010101, 6643010102, 6643010103)
NUSTAR_LMC=${NUSTAR_LMC:-$DATA/nustar_lmcx1}         # NuSTAR LMC X-1 (90801324002)
NUSTAR_CYG=${NUSTAR_CYG:-$DATA/nustar_cygx1}         # NuSTAR Cyg X-1 (80902318002, 80902318006)
NUSTAR_GRS=${NUSTAR_GRS:-$DATA/nustar_grs1915}       # NuSTAR GRS 1915+105 (five soft, steady observations)
RXTE_GRS=${RXTE_GRS:-$DATA/rxte_grs1915}             # RXTE GRS 1915+105 (three observations)
SWIFT_LMC=${SWIFT_LMC:-$DATA/swift_lmcx1}            # Swift LMC X-1: the UKSSDC "spec" folder, holding Obs_00037079002/ and Obs_00037079003/

OUT=${OUT:-$REPO/xspec/results}                      # fit summaries (.txt) and figures (.png) are copied here; the defaults
                                                     # overwrite the committed results, so `git diff xspec/results` compares them
NJOBS=${NJOBS:-6}                                    # fits run at the same time (each uses one core)

# HEASoft/PyXspec: activate the conda environment unless PyXspec is already importable, then the CALDB settings.
# (Tested from / : run inside the repository, `import xspec` would find the repository's own xspec/ folder instead.)
have_pyxspec() { ( cd / && python3 -c 'import xspec, sys; sys.exit(0 if hasattr(xspec, "Xset") else 1)' ) 2>/dev/null; }
if ! have_pyxspec; then
  CONDA_SH=${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}
  [ -f "$CONDA_SH" ] && source "$CONDA_SH" && conda activate "${HENV:-henv}"
  # a shell that inherited CONDA_SHLVL without conda's PATH entries (e.g. started from an editor) gets an activation that
  # leaves the environment's bin/ off PATH: put it first explicitly
  have_pyxspec || export PATH="$CONDA_PREFIX/bin:$PATH"
  have_pyxspec || { echo "PyXspec not found after activating ${HENV:-henv} (python3 = $(command -v python3))"; exit 1; }
fi
CALDB_ENV=${CALDB_ENV:-$HOME/caldb_cfg/nicer_env.sh}
[ -f "$CALDB_ENV" ] && source "$CALDB_ENV"
export HEADASNOQUERY=1 HEADASPROMPT=/dev/null        # HEASoft tools must not wait for a terminal

# fit DIR SUBDIR TAG ARGS...
#   runs fit_real.py inside DIR (so every spectrum can be named relative to it), log DIR/fit_TAG.log, then copies
#   fit_real_*_TAG.txt / .png / _profile.png to $OUT/SUBDIR (SUBDIR "-": nothing is copied, the outputs stay in DIR).
#   Prints one line: done or FAILED.
fit() {
  local d=$1 sub=$2 t=$3; shift 3
  [ "$sub" = - ] || mkdir -p "$OUT/$sub"
  ( cd "$d" && python3 -u "$FIT" "$@" --tag "$t" > "fit_$t.log" 2>&1 )
  local f; f=$(ls "$d"/fit_real_*_"$t".txt 2>/dev/null | head -1)
  if [ -n "$f" ] && grep -q "^bsdisk" "$f"; then
    if [ "$sub" = - ]; then echo "$(date +%H:%M) $t: done -> $f"; return; fi
    cp "$d"/fit_real_*_"$t".txt "$d"/fit_real_*_"$t".png "$OUT/$sub/" 2>/dev/null
    cp "$d"/fit_real_*_"$t"_profile.png "$OUT/$sub/" 2>/dev/null
    echo "$(date +%H:%M) $t: done -> $OUT/$sub/$(basename "$f")"
  else
    echo "$(date +%H:%M) $t: FAILED, see $d/fit_$t.log"; tail -5 "$d/fit_$t.log"
  fi
}

# throttle: wait until fewer than NJOBS background jobs run (works with macOS's bash 3.2, which has no `wait -n`)
throttle() { while [ "$(jobs -rp | wc -l)" -ge "$NJOBS" ]; do sleep 5; done; }

need() { for f in "$@"; do [ -e "$f" ] || { echo "missing: $f (run 01_get_data.sh first)"; return 1; }; done; }
