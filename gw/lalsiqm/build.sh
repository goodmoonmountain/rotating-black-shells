#!/bin/bash
# Local build of LALSimulation 7.0.1 (the version in our lalsuite 8.0.2) with one patch: XPHM takes its per-body quadrupole
# factor quadparam_i = 1 + dQuadMon_i also without tides, when the environment variable LALSIM_SIQM_PREC=1 is set.
# In XPHM (non-tidal path) quadparam is used ONLY by the SpinTaylor precession equations that give the twisting-up angles
# of PrecVersion 310/320/330 (311/321 reset it to 1), so the patch switches on the precession-induced quadrupole effect and
# nothing else; with the variable unset the library behaves exactly like the released one.
# Separate conda env `lalsiqm` (never henv, never ~/.venvs/gw). Log: gw/lalsiqm/build.log
#   nohup bash gw/lalsiqm/build.sh > gw/lalsiqm/build.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"; HERE=$(pwd)
source ~/miniforge3/etc/profile.d/conda.sh
if ! conda env list | grep -q '^lalsiqm '; then
  echo "== $(date +%T) creating conda env lalsiqm"
  conda create -y -n lalsiqm -c conda-forge python=3.12 'liblal=8.0.1' 'python-lal=8.0.1' numpy swig gsl fftw hdf5 \
        pkg-config make compilers 'lalsimulation=7.0.1' bilby h5py scipy
fi
set +u; conda activate lalsiqm; set -u; export PATH="$CONDA_PREFIX/bin:$PATH" PKG_CONFIG_PATH="$CONDA_PREFIX/lib/pkgconfig"; hash -r
echo "== $(date +%T) env: $(python -c 'import lal, lalsimulation; print(lal.__version__, lalsimulation.__version__)')"
mkdir -p src && cd src
[ -f lalsimulation-7.0.1.tar.xz ] || curl -sSfLO https://software.igwn.org/sources/source/lalsuite/lalsimulation-7.0.1.tar.xz
rm -rf lalsimulation-7.0.1 && tar xf lalsimulation-7.0.1.tar.xz && cd lalsimulation-7.0.1
python3 "$HERE/patch.py" lib/LALSimIMRPhenomX_internals.c
echo "== $(date +%T) configure"
./configure --prefix="$HERE/install" --enable-swig-python --disable-doxygen --disable-swig-octave --disable-openmp \
            PYTHON="$(which python3)" > "$HERE/configure.log" 2>&1 || { tail -40 "$HERE/configure.log"; exit 1; }
echo "== $(date +%T) make (4 jobs)"
make -j4 > "$HERE/make.log" 2>&1 || { tail -60 "$HERE/make.log"; exit 1; }
make install > "$HERE/install.log" 2>&1 || { tail -40 "$HERE/install.log"; exit 1; }
echo "== $(date +%T) installed to $HERE/install"
echo "use: conda activate lalsiqm; source $HERE/env.sh"
cat > "$HERE/env.sh" <<EOF
# put the patched lalsimulation ahead of the conda one
export PYTHONPATH="$HERE/install/lib/python3.12/site-packages:\${PYTHONPATH:-}"
export DYLD_LIBRARY_PATH="$HERE/install/lib:\${DYLD_LIBRARY_PATH:-}"
export LAL_DATA_PATH="\${LAL_DATA_PATH:-}"
EOF
echo "== $(date +%T) done"
