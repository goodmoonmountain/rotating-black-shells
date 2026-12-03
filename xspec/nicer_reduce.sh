#!/bin/bash
# Download and reduce NICER observations in parallel (one process per ObsID), ready for fit_real.py.
#   bash nicer_reduce.sh YYYY_MM OBSID [OBSID ...]        e.g.  bash nicer_reduce.sh 2022_10 5100070106 5100070107
# Run in the henv environment from the working folder (one sub-folder per ObsID is created there). Needs the one-time
# setup of README_XRAY.md (~/caldb_cfg/nicer_env.sh with CALDB and GEOMAG_PATH). Per ObsID it writes
# <obsid>/xti/event_cl/ni<obsid>mpu7_sr.pha, .rmf, .arf, _bg.pha (SCORPEON background, 1.5% systematics) and logs
# <obsid>/l2.log, <obsid>/spect.log. Jobs: NJOBS (default 6). Disk: the raw events of a bright source are large (Cyg X-1,
# 20 ks: ~8.5 GB); the archive's cleaned event files are not downloaded, and the intermediate unfiltered event files are
# deleted after the spectrum is made (KEEP=1 keeps them). Check free space first (df -h .).
set -e
for tool in nicerl2 nicerl3-spect nigeodown; do       # HEASoft must be active (conda activate henv) in this terminal
  command -v $tool > /dev/null || { echo "ERROR: $tool not found: run 'conda activate henv' first, then this script again"; exit 1; }
done
source ~/caldb_cfg/nicer_env.sh
MONTH=$1; shift
nigeodown chatter=1 > /dev/null 2>&1 || echo "warning: nigeodown failed (using the geomagnetic data already present)"
one() {
  o=$1
  # the archive's own cleaned/merged event files (xti/event_cl/*_cl.evt.gz, *_ufa.evt.gz) are not needed: nicerl2 remakes
  # them from the raw events -- skipping them halves the download (for bright sources they are many GB)
  wget -q -nH --no-check-certificate --cut-dirs=5 -r -l0 -c -N -np -R 'index*,*_ufa.evt.gz,*_cl.evt.gz' -erobots=off --retr-symlinks \
       "https://heasarc.gsfc.nasa.gov/FTP/nicer/data/obs/$MONTH//$o/"
  chmod -R u+w "$o"
  rm -f "$o"/xti/event_cl/ni${o}_0mpu?_ufa.evt "$o"/xti/event_cl/ni${o}mpu7_*        # leftovers of earlier runs
  nicerl2 indir="$o" clobber=yes > "$o/l2.log" 2>&1 || { echo "$o: nicerl2 FAILED (see $o/l2.log)"; return; }
  nicerl3-spect "$o" bkgmodeltype=scorpeon bkgformat=file clobber=yes > "$o/spect.log" 2>&1 \
      || { echo "$o: nicerl3-spect FAILED (see $o/spect.log)"; return; }
  if [ -z "$KEEP" ]; then   # large intermediate event files are not needed once the spectrum exists (KEEP=1 keeps them)
    rm -f "$o"/xti/event_cl/ni${o}_0mpu?_ufa.evt "$o"/xti/event_cl/ni${o}_0mpu7_ufa.evt
  fi
  echo "$o: ok, exposure $(grep -m1 EXPOSURE "$o/spect.log" | awk '{print $2}') s"
}
export -f one; export MONTH KEEP
printf "%s\n" "$@" | xargs -P "${NJOBS:-6}" -I{} bash -c 'one {}'
