#!/bin/bash
# Step 1: download the public data and reduce them to spectra. Hours (downloads dominate) and tens of GB (NICER Cyg X-1).
#   bash xspec/runs/01_get_data.sh caldb       local NuSTAR calibration files (~1.4 GB; do this first)
#   bash xspec/runs/01_get_data.sh lmc         LMC X-1: NICER 5100070106, NuSTAR 90801324002 (Swift: by hand, see below)
#   bash xspec/runs/01_get_data.sh cyg         Cyg X-1: NICER 6643010101/02/03, NuSTAR 80902318002 (+ split in two), 80902318006
#   bash xspec/runs/01_get_data.sh grs         GRS 1915+105: RXTE 3 observations, NuSTAR 5 observations
#   bash xspec/runs/01_get_data.sh all         all of the above
# Long: run in the background, e.g.  nohup caffeinate -i bash xspec/runs/01_get_data.sh all > get_data.log 2>&1 &
# Already downloaded files are not fetched again; rerunning a step is safe.
source "$(dirname "$0")/config.sh"
X="$REPO/xspec"
CALDBFTP=https://heasarc.gsfc.nasa.gov/FTP/caldb/data/nustar/fpm

caldb() {   # NuSTAR calibration files that time out or fail when read from the remote CALDB (nustar_reduce.sh uses them if present)
  local D=$HOME/caldb_cfg/nustar; mkdir -p "$D"; cd "$D"
  for m in A B; do
    curl -s -C - -O $CALDBFTP/bcf/instrument/nu${m}depthcut20100101v004.fits        # 400 MB each, used by nupipeline
    curl -s -C - -O $CALDBFTP/cpf/rmf/nu${m}cutgrprmf20100101v003.fits               # RMF building blocks, used by nuproducts
    for k in 0 1 2 3; do curl -s -C - -O $CALDBFTP/cpf/rmf/nu${m}cutdet${k}_20100101v003.rmf; done
  done
  echo "caldb: $(ls "$D" | wc -l) files in $D ($(du -sh "$D" | cut -f1))"
}

nustar_get() {   # folder obsid...: download NuSTAR observations in full
  local d=$1; shift; mkdir -p "$d"; cd "$d"
  for o in "$@"; do
    ( wget -q -nH --cut-dirs=6 -r -l0 -c -N -np -R 'index*' -erobots=off --retr-symlinks \
        https://heasarc.gsfc.nasa.gov/FTP/nustar/data/obs/${o:1:2}/${o:0:1}/$o/ && echo "$o downloaded" || echo "$o download FAILED" ) &
  done; wait
}

nustar_reduce() {   # folder RA DEC obsid...: reduce; observations that fail are redone one at a time
  local d=$1 ra=$2 dec=$3; shift 3; cd "$d"
  bash "$X/nustar_reduce.sh" $ra $dec "$@"
  for o in "$@"; do        # parallel runs can collide on calibration downloads and temporary files: retry singly
    [ -f "$o/out/nu${o}B01_sr_grp.pha" ] || { echo "$o: retrying alone"; bash "$X/nustar_reduce.sh" $ra $dec $o; }
  done
}

lmc() {
  mkdir -p "$NICER_LMC" && ( cd "$NICER_LMC" && bash "$X/nicer_reduce.sh" 2022_10 5100070106 ) &
  ( nustar_get "$NUSTAR_LMC" 90801324002 && nustar_reduce "$NUSTAR_LMC" 84.9118 -69.7432 90801324002 ) &   # SIMBAD position
  wait
  echo "LMC X-1 Swift/XRT: not downloadable by script. At https://www.swift.ac.uk/user_objects/ (free registration) build products"
  echo "  for LMC X-1, ObsIDs 00037079002 and 00037079003: Spectrum only, 'Fit spectrum: No', 'Time for spectrum: per obsID'."
  echo "  Unpack so that \$SWIFT_LMC/Obs_00037079002/Obs_00037079002wt.pi (and .rmf, .arf, wtback.pi) exist; same for 003."
}

cyg() {
  mkdir -p "$NICER_CYG"
  ( cd "$NICER_CYG" && bash "$X/nicer_reduce.sh" 2023_05 6643010101 6643010102 ) &
  ( cd "$NICER_CYG" && bash "$X/nicer_reduce.sh" 2023_06 6643010103; cyg_103 ) &
  ( nustar_get "$NUSTAR_CYG" 80902318002 80902318006 && nustar_reduce "$NUSTAR_CYG" 299.5903 35.2016 80902318002 80902318006 \
    && cyg_split ) &
  wait
}

cyg_103() {   # 6643010103: nicerl2's screening removed every detector module for 88% of the time (telemetry overload), so
  # nicerl3-spect finds no effective area; a static detector list (nifpmsel) into event_cl_det/ recovers ~2 ks
  local o=6643010103 D=6643010103/xti/event_cl_det; cd "$NICER_CYG"
  [ -f $D/ni${o}mpu7_sr.pha ] && return
  mkdir -p $D
  nifpmsel infile=$o/xti/event_cl/ni${o}_0mpu7_cl.evt outfile=$D/ni${o}_0mpu7_cl.evt detlist=launch,-55,-63 \
    mkfile=NONE gti=GTI filter=YES cleanup=YES clobber=YES chatter=2 < /dev/null > $o/fpmsel_det.log 2>&1 || { echo "$o: nifpmsel FAILED"; return; }
  nicerl3-spect indir=$o cldir=$D mkfile=$o/auxil/ni$o.mkf bkgmodeltype=scorpeon bkgformat=file clobber=yes < /dev/null \
    > $o/spect_det.log 2>&1 && echo "$o: event_cl_det products made" || echo "$o: nicerl3-spect FAILED (see $o/spect_det.log)"
  rm -f $o/xti/event_cl/ni${o}_0mpu?_ufa.evt
}

cyg_3c50() {   # optional, only for the background check of 6643010102 (fits g, h): 3C50 background products in event_cl_3c50/
  local o=6643010102 C=6643010102/xti/event_cl_3c50; cd "$NICER_CYG"; mkdir -p $C
  nicerl2 indir=$o tasks=CALMERGE,SCREEN cldir=$C clobber=yes < /dev/null > $o/l2_3c50.log 2>&1 || { echo "3c50: nicerl2 FAILED"; return; }
  nicerl3-spect indir=$o cldir=$C mkfile=$o/auxil/ni$o.mkf bkgmodeltype=3c50 suffix=_3c50 clobber=yes < /dev/null > $o/spect_3c50.log 2>&1 \
    && echo "3c50 products made" || echo "3c50: nicerl3-spect FAILED"
  rm -f $C/*_ufa.evt
}

cyg_split() {   # NuSTAR 80902318002 overlaps both May NICER observations: cut at 2023-05-24 23:23 UTC (NuSTAR time 422666513.816 s)
  # into s1 (with 6643010101) and s2 (with 6643010102); spectra of each half in out_s1/, out_s2/ (for the one-spin fit)
  local o=80902318002; cd "$NUSTAR_CYG/$o"
  python3 - <<'P'
from astropy.io import fits; import numpy as np
for s, (a, b) in {'s1': (4.22649405e8, 4.22666513816e8), 's2': (4.22666513816e8, 4.226933160249943e8)}.items():
    h = fits.BinTableHDU.from_columns([fits.Column('START', 'D', 's', array=np.array([a])), fits.Column('STOP', 'D', 's', array=np.array([b]))], name='GTI')
    h.header.update(TIMESYS='TT', MJDREFI=55197, MJDREFF=0.00076601852, TIMEUNIT='s')
    h.writeto(f'out/gti_{s}.fits', overwrite=True)
P
  run() { local s=$1 m=$2; mkdir -p out_$s
    nuproducts indir=out instrument=FPM$m steminputs=nu$o outdir=out_$s srcregionfile=out/src.reg bkgregionfile=out/bkg.reg \
      usrgtifile=out/gti_$s.fits bkgextract=yes runmkarf=yes runmkrmf=yes imagefile=NONE lcfile=NONE bkglcfile=NONE clobber=yes \
      < /dev/null > out_$s/prod_$m.log 2>&1 || { echo "split $s $m: nuproducts FAILED"; return; }
    ftgrouppha infile=out_$s/nu$o${m}01_sr.pha outfile=out_$s/nu$o${m}01_sr_grp.pha grouptype=min groupscale=25 \
      respfile=out_$s/nu$o${m}01_sr.rmf clobber=yes < /dev/null >> out_$s/prod_$m.log 2>&1 && echo "split $s $m done"; }
  for s in s1 s2; do for m in A B; do run $s $m; done; done      # one at a time: parallel nuproducts collide on temporary files
}

grs() {
  # RXTE: the archive's standard products of the three observations of McClintock et al. (2006)
  mkdir -p "$RXTE_GRS"
  for x in 10408-01-20-00:AO1/P10408 10408-01-20-01:AO1/P10408 30703-01-13-00:AO3/P30703; do
    o=${x%%:*}; p=${x#*:}
    ( mkdir -p "$RXTE_GRS/$o" && cd "$RXTE_GRS/$o" && wget -q -nH --no-check-certificate --cut-dirs=8 -r -l1 -c -N -np -R 'index*' \
        -erobots=off -A 'xp*_s2.pha.gz,xp*_b2.pha.gz,xp*.rsp.gz' "https://heasarc.gsfc.nasa.gov/FTP/xte/data/archive/$p/$o/stdprod/" \
      && gunzip -f *.gz 2>/dev/null; echo "RXTE $o: $(ls | tr '\n' ' ')" ) &
  done; wait
  # a folder with all three, for the joint fits (the spectra name their response and background relatively)
  mkdir -p "$RXTE_GRS/joint"; for o in 10408-01-20-00 10408-01-20-01 30703-01-13-00; do ln -sf "$RXTE_GRS/$o"/xp* "$RXTE_GRS/joint/"; done
  # NuSTAR: the five soft, steady observations (results/grs1915/nustar_states.txt)
  G="30202033004 30302018002 30302020004 30202033002 10102003002"
  nustar_get "$NUSTAR_GRS" $G && nustar_reduce "$NUSTAR_GRS" 288.7981 10.9458 $G
}

case "${1:-}" in
  caldb) caldb ;; lmc) lmc ;; cyg) cyg ;; cyg_3c50) cyg_3c50 ;; grs) grs ;;
  all) caldb; lmc & cyg & grs & wait ;;
  *) sed -n '2,9p' "$0"; exit 1 ;;
esac
echo "01_get_data.sh $1: finished $(date)"
