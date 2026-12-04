"""Patch for LALSimIMRPhenomX_internals.c (see build.sh): after the tidal block that sets quadparam_i from dQuadMon_i, add an
else-branch that does the same without tides when LALSIM_SIQM_PREC=1. Fails loudly if the source does not match."""
import sys, re
p = sys.argv[1]; s = open(p).read()
old = re.search(r'(\t  quadparam2_In = 1\. \+ XLALSimInspiralWaveformParamsLookupdQuadMon2\(LALParams\);\n\t\})', s)
if not old or s.count('LALSIM_SIQM_PREC'):
    sys.exit('patch: anchor not found or already patched')
new = old.group(1) + '''
	else if (getenv("LALSIM_SIQM_PREC") && getenv("LALSIM_SIQM_PREC")[0] == '1')
	{ /* local patch (blackshells, gw/lalsiqm): spin-induced quadrupole in the SpinTaylor precession equations, no tides */
	  quadparam1_In = 1. + XLALSimInspiralWaveformParamsLookupdQuadMon1(LALParams);
	  quadparam2_In = 1. + XLALSimInspiralWaveformParamsLookupdQuadMon2(LALParams);
	}'''
s = s.replace(old.group(1), new, 1)
if '#include <stdlib.h>' not in s:
    s = '#include <stdlib.h>\n' + s
open(p, 'w').write(s); print('patched', p)
