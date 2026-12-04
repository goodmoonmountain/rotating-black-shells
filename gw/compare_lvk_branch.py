"""Compare our likelihood (public XPHM + TIGER map, GWOSC strain) with LVK's stored per-detector log-likelihoods at the
samples of their GW241011 SIQM run (private branch), to find which XPHM settings the branch used and how its dkappa
scale relates to ours. Part 1: near-Kerr samples (|dQuadMonS| < 0.02) under several precession versions. Part 2: for
samples with dQuadMonS > 0.06, the factor s that best matches when our dkappa = s x theirs (PrecVersion 223).
Run: source ~/.venvs/gw/bin/activate && python gw/compare_lvk_branch.py | tee gw/runs/dks_tiger/compare_lvk_branch.txt
"""
import sys, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.argv=['x','none']; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import run_gw241011_dks as R, tiger_siqm as T, bilby.gw.utils as gu
ifos=R.interferometers(); ps=R.g['posterior_samples'][()]
keys=['chirp_mass','mass_ratio','a_1','a_2','tilt_1','tilt_2','phi_12','phi_jl','theta_jn','luminosity_distance','phase','ra','dec','psi','geocent_time','dQuadMonS']+[n for n in ps.dtype.names if n.startswith('recalib')]
def lnl(wg,q):
    pol=wg.frequency_domain_strain(q); t=0
    for ifo in ifos:
        h=ifo.get_detector_response(pol,q); m=ifo.frequency_mask
        dh=gu.noise_weighted_inner_product(ifo.frequency_domain_strain[m],h[m],ifo.power_spectral_density_array[m],32.)
        hh=gu.noise_weighted_inner_product(h[m],h[m],ifo.power_spectral_density_array[m],32.).real; t+=dh.real-hh/2
    return t
idx=np.where(np.abs(ps['dQuadMonS'])<0.02)[0][:4]
opts={'PV223':dict(PhenomXPrecVersion=223),'PV223 MBon':dict(PhenomXPrecVersion=223,PhenomXHMThresholdMband=1e-3,PhenomXPHMThresholdMband=1e-3),
 'PV223 FS0':dict(PhenomXPrecVersion=223,PhenomXPFinalSpinMod=0),'PV223 FS3':dict(PhenomXPrecVersion=223,PhenomXPFinalSpinMod=3),
 'PV223 FS4':dict(PhenomXPrecVersion=223,PhenomXPFinalSpinMod=4),'PV320':dict(PhenomXPrecVersion=320),'PV321':dict(PhenomXPrecVersion=321),'PV310':dict(PhenomXPrecVersion=310),'PV330':dict(PhenomXPrecVersion=330),'PV104':dict(PhenomXPrecVersion=104),'PV102':dict(PhenomXPrecVersion=102)}
for lab,o in opts.items():
    ex=dict(o); ex.setdefault('PhenomXHMThresholdMband',0); ex.setdefault('PhenomXPHMThresholdMband',0)
    try:
        wg=R.waveform_generator(T.tiger_full, ex)
        d=[lnl(wg,dict({k: float(ps[k][i]) for k in keys}, dQuadMonA=0.))-(ps['H1_log_likelihood'][i]+ps['V1_log_likelihood'][i]) for i in idx]
        print(f'{lab:12s} ours-LVK at near-Kerr samples: {np.round(d,1)}')
    except Exception as e: print(lab,'err',str(e)[:80])

from scipy.optimize import minimize_scalar
wg=R.waveform_generator(T.tiger_full, dict(R.OFF, PhenomXPrecVersion=223))
def lnl1(q):
    pol=wg.frequency_domain_strain(q); t=0
    for ifo in ifos:
        h=ifo.get_detector_response(pol,q); m=ifo.frequency_mask
        dh=gu.noise_weighted_inner_product(ifo.frequency_domain_strain[m],h[m],ifo.power_spectral_density_array[m],32.)
        hh=gu.noise_weighted_inner_product(h[m],h[m],ifo.power_spectral_density_array[m],32.).real; t+=dh.real-hh/2
    return t
rng=np.random.default_rng(11); idx=rng.choice(np.where(ps['dQuadMonS']>0.06)[0],10,replace=False)
out=[]
for i in idx:
    q0=dict({k: float(ps[k][i]) for k in keys}, dQuadMonA=0.); dq=q0['dQuadMonS']; L=ps['H1_log_likelihood'][i]+ps['V1_log_likelihood'][i]
    f=lambda s: -lnl1(dict(q0, dQuadMonS=s*dq))
    r=minimize_scalar(f, bounds=(0.5,4), method='bounded', options={'xatol':0.02})
    out.append((dq, r.x, -r.fun-L, -f(1.0)-L, q0['a_1'], np.cos(q0['tilt_1'])))
    print(f'dQ={dq:.3f}: best s={r.x:.2f}, ours(best)-LVK={-r.fun-L:+.1f}, ours(s=1)-LVK={-f(1.0)-L:+.1f}, a1={q0["a_1"]:.2f}, cos tilt1={np.cos(q0["tilt_1"]):.2f}')
o=np.array(out); print('median best s', np.median(o[:,1]).round(2), 'spread', o[:,1].min().round(2), o[:,1].max().round(2))
