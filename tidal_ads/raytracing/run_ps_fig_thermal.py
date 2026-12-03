"""Thermal analog of raytracing/plunge_ps_fig.py (run unchanged, with the shell = thermal row): light curve of the plunging
hot spot, thermal black shell vs its Kerr twin (same prograde ISCO frequency; twin nudge, shift and amplitude fitted).
    python3 tidal_ads/raytracing/run_ps_fig_thermal.py --chi 0.6 --twin 0.5832
Needs tidal_ads/results/plunge/{thermal,kerr}_chi..._N400_fov16.npz and the ring screens (plunge_thermal.py); writes
tidal_ads/results/plunge/plunge_psfig_chi<chi>.{pdf,png,csv,md,txt}."""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plunge_thermal as pt
pt.install(alias=True)
runpy.run_path(os.path.join(pt.REPO, 'raytracing', 'plunge_ps_fig.py'), run_name='__main__')
