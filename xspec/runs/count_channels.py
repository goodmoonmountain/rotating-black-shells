"""Channels per spectrum in the uniform comparison, exactly as fitted: reloads the spectra named in each nominal fit log
(fit_real.py prints them), applies the same energy ranges and ignores bad channels, and counts the noticed channels.
No fitting. Run in the HEASoft environment (PyXspec):
    source ~/miniforge3/etc/profile.d/conda.sh && conda activate henv && python3 xspec/runs/count_channels.py
Writes xspec/results/uniform/channels.json: {source: {observation: {"spectra": [[file, lo, hi, channels], ...], "total": n}}}.
The number of free parameters of a fit is then total - dof (dof from the fit's .txt)."""
import os, re, json, glob
import xspec

H = os.path.expanduser('~')
LOGS = {'CygX-1': sorted(glob.glob(f'{H}/nustar_cygx1/*/out*/fit_66430101??_U.log')),
        'LMCX-1': [f'{H}/nustar_lmcx1/90801324002/out/fit_U.log'],
        'GRS1915+105': sorted(glob.glob(f'{H}/rxte_grs1915/*/fit_*_U_i60.log'))}
xspec.Xset.chatter = 0
out = {}
for src, logs in LOGS.items():
    out[src] = {}
    for log in logs:
        d = os.path.dirname(log); txt = open(log).read()
        obs = re.search(r'fit_(.*?)_?U(_i60)?\.log$', os.path.basename(log)).group(1) or 'NICER+NuSTAR'
        m1 = re.search(r'loaded: spectrum (\S+)\n\s+response (\S+)\s+arf (\S+)\s+background (\S+)', txt)
        lo1, hi1 = map(float, re.search(r'channels in ([\d.]+)-([\d.]+) keV', txt).groups())
        specs = [(m1.group(1), m1.group(2), m1.group(3), m1.group(4), lo1, hi1)]
        for m in re.finditer(r'loaded: spectrum \d+ (\S+) \(([\d.]+)-([\d.]+) keV\), response (\S+), arf (\S+), background (\S+)', txt):
            specs.append((m.group(1), m.group(4), m.group(5), m.group(6), float(m.group(2)), float(m.group(3))))
        os.chdir(d); xspec.AllData.clear()
        for n, (f, rmf, arf, bkg, lo, hi) in enumerate(specs, 1):
            xspec.AllData(f"{n}:{n} {f}"); s = xspec.AllData(n)
            s.response = rmf
            if arf not in ('-', 'None'):
                s.response.arf = arf
            if bkg not in ('-', 'None') and not bkg.startswith('-'):
                s.background = bkg
            s.ignore(f"**-{lo} {hi}-**")
        xspec.AllData.ignore("bad")
        rows = [[os.path.basename(f), lo, hi, len(xspec.AllData(n).noticed)] for n, (f, _, _, _, lo, hi) in enumerate(specs, 1)]
        out[src][obs.rstrip('_')] = dict(spectra=rows, total=sum(r[3] for r in rows))
        print(src, obs, rows, 'total', out[src][obs.rstrip('_')]['total'], flush=True)
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'uniform', 'channels.json')
json.dump(out, open(p, 'w'), indent=1); print('wrote', p)
