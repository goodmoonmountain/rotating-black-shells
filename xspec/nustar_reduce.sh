#!/bin/bash
# Reduce NuSTAR observations to spectra for fit_real.py (FPMA and FPMB: source, background, RMF, ARF, grouped).
#   Run in the HEASoft environment (henv, CALDB set: source ~/caldb_cfg/nicer_env.sh), from the folder that holds the
#   downloaded ObsID folders:
#       bash /path/to/xspec/nustar_reduce.sh RA DEC OBSID [OBSID ...]       (RA, DEC of the source in degrees)
#   e.g. cd ~/nustar_cygx1 && bash .../nustar_reduce.sh 299.5903 35.2016 80902318002 80902318006
# Steps per ObsID (in parallel): nupipeline (bright-source status filter STATUS==b0000xxx00xxxx000, as recommended for
# sources above ~100 counts/s per module; harmless for faint ones), then a source circle of 120" on the source and a
# background circle of 80" placed automatically 3-4' from the source where the image has the fewest counts but still
# exposure (place_regions.py), nuproducts for A and B, and grouping to at least 25 counts per bin (ftgrouppha).
# Products: <obsid>/out/nu<obsid>{A,B}01_sr.pha, _bk.pha, _sr.rmf, _sr.arf, grouped _sr_grp.pha. Logs: <obsid>/{pipe,prod}.log.
set -u
command -v nupipeline >/dev/null || { echo "HEASoft not active (conda activate henv; source ~/caldb_cfg/nicer_env.sh)"; exit 1; }
RA=$1; DEC=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
export HEADASNOQUERY=1 HEADASPROMPT=/dev/null
one() {
  o=$1; [ -d "$o" ] || { echo "$o: folder missing"; return 1; }
  out=$o/out; mkdir -p $out
  # the depth-cut calibration files are 400 MB each: with a remote CALDB their download times out (360 s), so local
  # copies in ~/caldb_cfg/nustar/ are used when present (curl them from the CALDB's nustar/fpm/bcf/instrument/ folder)
  DC=$HOME/caldb_cfg/nustar; dc=()
  [ -f $DC/nuAdepthcut20100101v004.fits ] && [ -f $DC/nuBdepthcut20100101v004.fits ] && \
    dc=(fpma_depthcutfile=$DC/nuAdepthcut20100101v004.fits fpmb_depthcutfile=$DC/nuBdepthcut20100101v004.fits)
  nupipeline indir=$o steminputs=nu$o outdir=$out obsmode=SCIENCE createexpomap=no saamode=STRICT tentacle=yes \
    statusexpr="STATUS==b0000xxx00xxxx000" "${dc[@]}" clobber=yes < /dev/null > $o/pipe.log 2>&1 \
    || { echo "$o: nupipeline FAILED (tail $o/pipe.log)"; return 1; }
  python3 "$HERE/place_regions.py" $out/nu${o}A01_cl.evt $RA $DEC $out/src.reg $out/bkg.reg >> $o/prod.log 2>&1 \
    || { echo "$o: region placement FAILED"; return 1; }
  for m in A B; do
    # the RMF building blocks (nu{A,B}cutdet0-3_20100101v003.rmf, 67 MB each, and nu{A,B}cutgrprmf20100101v003.fits) are read
    # from local copies in ~/caldb_cfg/nustar/ when present: reading them from the remote CALDB failed once ("Failed to open RMF")
    rm_=(); [ -f $DC/nu${m}cutgrprmf20100101v003.fits ] && [ -f $DC/nu${m}cutdet3_20100101v003.rmf ] && \
      rm_=(rmfdir=$DC grprmffile=$DC/nu${m}cutgrprmf20100101v003.fits)
    nuproducts indir=$out instrument=FPM$m steminputs=nu$o outdir=$out srcregionfile=$out/src.reg bkgregionfile=$out/bkg.reg \
      bkgextract=yes runmkarf=yes runmkrmf=yes imagefile=NONE lcfile=NONE bkglcfile=NONE "${rm_[@]}" clobber=yes < /dev/null >> $o/prod.log 2>&1 \
      || { echo "$o: nuproducts FPM$m FAILED (tail $o/prod.log)"; return 1; }
    ftgrouppha infile=$out/nu${o}${m}01_sr.pha outfile=$out/nu${o}${m}01_sr_grp.pha grouptype=min groupscale=25 \
      respfile=$out/nu${o}${m}01_sr.rmf clobber=yes < /dev/null >> $o/prod.log 2>&1
  done
  echo "$o done: $(ls $out/*_sr_grp.pha | wc -l) grouped spectra; exposure A $(fkeyprint $out/nu${o}A01_sr.pha+1 EXPOSURE < /dev/null | awk -F= '/^EXPOSURE/{print $2+0}') s"
}
export -f one; export RA DEC HERE
printf '%s\n' "$@" | xargs -P 3 -I{} bash -c 'one {}'
