"""Edge-fit table and r_ISCO shared by mc2.py and corners.py."""
import os, csv, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); U = os.path.join(HERE, '..')
MAP = os.path.join(HERE, '..', '..', '..', '..', 'raytracing', 'results', 'disk', 'gap_mapping_data.csv')
def risco(a):
    z1 = 1 + (1 - a*a)**(1/3)*((1 + a)**(1/3) + (1 - a)**(1/3)); z2 = math.sqrt(3*a*a + z1*z1)
    return 3 + z2 - math.sqrt((3 - z1)*(3 + z1 + 2*z2))
INC = {'lmcx1': 36.38, 'cygx1': 27.5}
def load(src):
    out = []
    for r in csv.DictReader(open(f'{U}/{src}_edges_data.csv')):
        if not ('common' in r['data'] or src == 'lmcx1'): continue
        out.append(dict(run=r['run'], M=float(r['M_Msun']), D=float(r['D_kpc']), f=float(r['f_col']), i=float(r.get('incl_deg') or INC[src]),
                        a=float(r['krdisk_a']), chi=float(r['shell_chi']), cK=float(r['krdisk_chi2']), cS=float(r['shell_chi2'])))
    return out

# corner fits (11_fit_uniform_corners.sh): (label, tag, M, D, f_col, predicted Kerr a* from the edge fits alone)
COR = {'cygx1': [('CA', 'XM19.0D2.05', 19.0, 2.05, 1.7, 0.9526), ('CB', 'XD2.05f1.8', 21.2, 2.05, 1.8, 0.9511),
                 ('CC', 'XM19.0D2.40f1.6', 19.0, 2.40, 1.6, 0.9403)],
       'lmcx1': [('L1', 'XM12.32D45.88f1.6', 12.32, 45.88, 1.6, 0.9622), ('L2', 'XM12.32f1.6', 12.32, 48.1, 1.6, 0.9512),
                 ('L3a', 'XM12.32D45.88', 12.32, 45.88, 1.7, 0.9300), ('L3b', 'XD45.88f1.6', 10.91, 45.88, 1.6, 0.9299)]}
GLOB = {'cygx1': 'cygx1/fit_real_CygX-1_66430101??_U_{}.txt', 'lmcx1': 'lmcx1/fit_real_LMCX-1_U_{}.txt'}
def corner_points(src):
    """the corner fits as rows like load(): Kerr a* = krdisk (Cyg X-1: common spin of the three epochs)"""
    import sys, glob
    sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'runs')); import summarise_uniform as SU
    out = []
    for lab, tag, M, D, f, pred in COR[src]:
        c = SU.combine(sorted(glob.glob(os.path.join(U, GLOB[src].format(tag)))))
        out.append(dict(run=lab, tag=tag, M=M, D=D, f=f, i=INC[src], a=c['krdisk'][0], chi=c['bsdisk'][0], cK=c['krdisk'][1],
                        cS=c['bsdisk'][1], pred=pred))
    return out
