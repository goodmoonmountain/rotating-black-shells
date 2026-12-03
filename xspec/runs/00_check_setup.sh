#!/bin/bash
# Step 0: check that everything the fits need is in place. Takes a minute; changes nothing.
#   bash xspec/runs/00_check_setup.sh
source "$(dirname "$0")/config.sh"
ok=0
say() { printf '%-58s %s\n' "$1" "$2"; [ "$2" = OK ] || ok=1; }

have_pyxspec && say "PyXspec importable" OK || say "PyXspec importable" "NO: activate HEASoft (README_XRAY.md, section 1)"
for t in nupipeline nuproducts nicerl2 nicerl3-spect ftgrouppha; do
  command -v $t >/dev/null && say "HEASoft tool $t" OK || say "HEASoft tool $t" "NO (needed only to reduce data)"
done
[ -n "${CALDB:-}" ] && say "CALDB set" OK || say "CALDB set" "NO: source ~/caldb_cfg/nicer_env.sh (README_XRAY.md)"
for f in templates_kerr.npz templates_shell.npz; do
  [ -f "$REPO/raytracing/results/disk/$f" ] && say "disk table $f" OK || say "disk table $f" "NO: in git; check the checkout"
done
( cd / && python3 - ) <<'P' && say "kerrbb model data installed" OK || say "kerrbb model data installed" "NO: ftgetmodeldata modelname=kerrbb modelversion=latest"
import xspec, sys
xspec.Xset.chatter = 0; xspec.AllData.dummyrsp(1., 10., 10)
m = xspec.Model("kerrbb"); xspec.AllModels.calcFlux("1. 10.")
sys.exit(0 if m.flux[0] > 0 else 1)
P
for f in nuAdepthcut20100101v004.fits nuBdepthcut20100101v004.fits nuAcutgrprmf20100101v003.fits nuBcutgrprmf20100101v003.fits \
         nuAcutdet3_20100101v003.rmf nuBcutdet3_20100101v003.rmf; do
  [ -f "$HOME/caldb_cfg/nustar/$f" ] && say "local NuSTAR calibration $f" OK || say "local NuSTAR calibration $f" "NO (01_get_data.sh caldb)"
done
# fit_real.py against a stand-in for PyXspec (any Python with numpy and matplotlib)
bash "$REPO/xspec/tests/run_mock.sh" > /tmp/run_mock_$$.log 2>&1 && say "fit_real.py mock tests" OK || { say "fit_real.py mock tests" "FAILED"; tail -20 /tmp/run_mock_$$.log; }
rm -f /tmp/run_mock_$$.log
[ $ok = 0 ] && echo "all checks passed" || echo "some checks failed (a NO next to a reduction tool or calibration file matters only for 01_get_data.sh)"
