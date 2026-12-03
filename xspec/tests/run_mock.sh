#!/bin/bash
# Exercise every code path of fit_real.py against a strict stand-in for PyXspec (tests/xspec.py), in seconds and
# without XSPEC: catches Python-level bugs (types, missing attributes, indexing) before a long real run.
#   bash xspec/tests/run_mock.sh          (any Python with numpy and matplotlib; uses fake templates in a temp folder)
set -e
X="$(cd "$(dirname "$0")/.." && pwd)"; T=$(mktemp -d); cd "$T"; touch spec.pha resp.rsp resp.arf bkg.pha
python3 - << 'P'
import numpy as np, os
eps=np.geomspace(1e-4,60,50)
for m,sp in (('kerr',[0.0,0.5,0.9,0.9999]),('shell',[0.3,0.8,0.88,0.938])):
    S=np.ones((len(sp),2,50))
    np.savez(f'templates_{m}.npz',eps=eps,spins=np.array(sp),incs=np.array([27.5,60.0]),S_iso=S,S_limb=S,eta=np.zeros(len(sp)),edge=np.array(['isco']*len(sp)))
sp=[0.3,0.8,0.95,0.9942]; S=np.ones((len(sp),1,50))       # thermal branch (thdisk): one inclination, r_in per row
np.savez('templates_thermal.npz',eps=eps,spins=np.array(sp),incs=np.array([36.4]),S_iso=S,S_limb=S,eta=np.zeros(len(sp)),edge=np.array(['isco']*len(sp)),r_in=np.array([5.0,3.0,2.0,1.41]))
P
export PYTHONPATH="$X/tests:$X"
run() { python3 -c "import bsdisk; bsdisk.TDIR='$T'; bsdisk.TDIR_THERMAL='$T'; import runpy, sys; sys.argv=['fit_real.py']+sys.argv[1:]; runpy.run_path('$X/fit_real.py', run_name='__main__')" "$@" > out.log 2>&1 \
        && echo "ok:     $*" || { echo "FAILED: $*"; tail -20 out.log; exit 1; }; }
run spec.pha --source LMCX-1 --emin 1 --emax 10 --rmf resp.rsp --arf resp.arf --bkg bkg.pha --errors
run spec.pha --source CygX-1 --emin 1 --emax 10 --comp thcomp --lines --refl --profile --rmf resp.rsp --bkg bkg.pha --rflag --tag R
run spec.pha --source LMCX-1 --gamma 2.5 --rmf resp.rsp --bkg bkg.pha --lflag 1 --errors
run spec.pha --source GRS1915+105 --emin 3 --emax 25 --sys 0.01 --comp thcomp --lines --wind --profile --rmf resp.rsp --bkg bkg.pha --tag T
run spec.pha --source GRS1915+105 --emin 3 --emax 25 --sys 0.01 --comp thcomp --lines --wind --rmf resp.rsp --bkg bkg.pha --incl 55 --dist 7.0 --fcol 1.8 --tag S
run spec.pha --source CygX-1 --emin 1 --emax 10 --comp thcomp --lines --edge-range 7.1,11 --profile --rmf resp.rsp --bkg bkg.pha --tag E
run spec.pha --source CygX-1 --emin 1 --emax 10 --comp thcomp --lines --refl --profile --kgrid fine --rmf resp.rsp --bkg bkg.pha --add spec.pha,resp.rsp,resp.arf,bkg.pha,3,79 --add spec.pha,resp.rsp,-,-,3,79 --tag J
run spec.pha --source CygX-1 --emin 1 --emax 10 --comp thcomp --lines --refl --profile --pgrid 0.6:0.8 --incl 47 --rmf resp.rsp --bkg bkg.pha --tag P
run spec.pha --source LMCX-1 --emin 1 --emax 10 --errors --rmf resp.rsp --bkg bkg.pha --add spec.pha,resp.rsp,resp.arf,bkg.pha,3,30 --tag K
run spec.pha --source GRS1915+105 --emin 3 --emax 25 --sys 0.01 --comp thcomp --lines --wind --profile --rmf resp.rsp --bkg bkg.pha --add spec.pha,resp.rsp,-,bkg.pha,3,25 --add spec.pha,resp.rsp,-,bkg.pha,3,25 --epochs --free-incl 55,65 --tag G
run spec.pha --source CygX-1 --emin 1 --emax 10 --comp thcomp --lines --refl --profile --rmf resp.rsp --bkg bkg.pha --add spec.pha,resp.rsp,resp.arf,bkg.pha,3,79,1 --add spec.pha,resp.rsp,resp.arf,bkg.pha,3,79,1 --add spec.pha,resp.rsp,-,bkg.pha,1,10,2 --add spec.pha,resp.rsp,resp.arf,bkg.pha,3,79,2 --add spec.pha,resp.rsp,resp.arf,bkg.pha,3,79,2 --tag M
run spec.pha --source LMCX-1 --emin 1 --emax 10 --comp thcomp --lines --profile --models thdisk --rmf resp.rsp --arf resp.arf --bkg bkg.pha --add spec.pha,resp.rsp,resp.arf,bkg.pha,3,30 --tag TH
run spec.pha --source LMCX-1 --emin 1 --emax 10 --comp thcomp --lines --profile --pgrid 0.8:0.9 --models krdisk,bsdisk,thdisk --rmf resp.rsp --bkg bkg.pha --tag TH2
echo "all paths ran (results are meaningless: mock statistics)"; rm -rf "$T"
