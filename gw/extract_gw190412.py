"""Extract the GW190412 SIQM posterior columns (LVK release, arXiv:2311.05506 run; IMRPhenomXPHM, 20-1792 Hz,
dQuadMonS ~ U[-500,500], dQuadMonA = 0) to gw/data/siqm_gw190412.npz. Needs numpy and h5py."""
import h5py, numpy as np, os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
f = os.path.join(os.path.expanduser(os.environ.get('GW241011_DIR', '~/gw241011')), 'data/spin_induced_quadrupole/GW190412_2311.05506.h5')
g = h5py.File(f, 'r')['GW190412_ks_xphm_run01_data0_1239082262-17041_analysis_H1L1V1_merge']
ps = g['posterior_samples'][()]
cols = ['a_1', 'a_2', 'cos_tilt_1', 'cos_tilt_2', 'mass_ratio', 'chi_eff', 'dQuadMonS', 'network_optimal_snr']
np.savez(os.path.join(REPO, 'gw', 'data', 'siqm_gw190412.npz'), **{'s_' + c: np.asarray(ps[c], float) for c in cols})
print(len(ps), 'samples written')
