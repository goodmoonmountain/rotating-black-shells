"""Table of the observations used in the X-ray fits (paper App. xfits, Table tab:obs): start date and exposure from the header
of each spectrum, channels in the fit from xspec/results/uniform/channels.json, degrees of freedom from the stored fit
summaries. Reads FITS headers only (pure Python, no astropy, no XSPEC); the data folders as in config.sh ($DATA, default ~).
    python3 xspec/runs/obs_table.py     -> xspec/results/observations.{csv,md}
dof: joint NICER+NuSTAR fit for LMC X-1 (uniform/lmcx1/fit_real_LMCX-1_U.txt); per-epoch fit for Cyg X-1 (uniform/cygx1,
nominal); one-observation fits for GRS 1915+105 RXTE (uniform/grs1915, i = 60) and NuSTAR (grs1915/nustar, i = 60); the two
Swift spectra as quoted in the paper (lmcx1_swift/*002b, *003b_j: Gamma fixed at 2.5, 2% systematics; the Gamma-free fits
*002, *003 have one dof less). chi^2 is the goodness-of-fit statistic, chi the black-shell spin."""
import os, re, json, csv

X = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); R = os.path.join(X, 'results')
H = os.environ.get('DATA', os.path.expanduser('~'))
SW = os.environ.get('SWIFT_LMC', os.path.join(H, 'swift_lmcx1'))
if not os.path.isdir(SW):   # where the author keeps the UKSSDC products
    SW = os.path.join(os.path.expanduser('~'), 'swift_lmcx1/USERPROD_330973/spec')


def headers(path):
    """all HDU headers of a FITS file as dicts (keyword -> value string)"""
    out = []
    with open(path, 'rb') as f:
        while True:
            h, end = {}, False
            while not end:
                blk = f.read(2880)
                if len(blk) < 2880:
                    return out
                for i in range(0, 2880, 80):
                    c = blk[i:i + 80].decode('ascii', 'replace')
                    k = c[:8].strip()
                    if k == 'END':
                        end = True; break
                    if c[8:10] == '= ':
                        v = c[10:].strip()
                        h[k] = v[1:].split("'")[0].strip() if v.startswith("'") else v.split('/')[0].strip()
            out.append(h)
            n = abs(int(h.get('BITPIX', 8))) // 8
            for a in range(1, int(h.get('NAXIS', 0)) + 1):
                n *= int(h[f'NAXIS{a}'])
            if int(h.get('NAXIS', 0)) == 0:
                n = 0
            n = (n * int(h.get('GCOUNT', 1)) + int(h.get('PCOUNT', 0))) if n else int(h.get('PCOUNT', 0))
            f.seek((n + 2879) // 2880 * 2880, 1)


def date_exp(path):
    hs = headers(path); s = next((h for h in hs if h.get('EXTNAME') == 'SPECTRUM'), hs[-1]); p = hs[0]
    d = s.get('DATE-OBS') or p.get('DATE-OBS'); e = float(s.get('EXPOSURE') or p.get('EXPOSURE'))
    m = re.match(r'(\d\d)/(\d\d)/(\d\d)$', d)            # RXTE: dd/mm/yy
    d = f"19{m.group(3)}-{m.group(2)}-{m.group(1)}" if m else d[:10]
    return d, e / 1e3


def dof(f, model='krdisk'):
    for l in open(f):
        m = re.match(rf'{model}\s+\w+\s+=.*?\s[\d.]+/(\d+)', l)
        if m:
            return int(m.group(1))


CH = json.load(open(os.path.join(R, 'uniform', 'channels.json')))
U = os.path.join(R, 'uniform')
rows = []
# LMC X-1
nl = f"{H}/nicer_lmcx1/5100070106/xti/event_cl/ni5100070106mpu7_sr.pha"; ul = f"{H}/nustar_lmcx1/90801324002/out"
c = CH['LMCX-1']['NICER+NuSTAR']['spectra']; dl = dof(f"{U}/lmcx1/fit_real_LMCX-1_U.txt")
d, e = date_exp(nl); rows.append(('LMC X-1', 'NICER', '5100070106', d, f"{e:.2f}", '1.0-10', str(c[0][3]), f"{dl} (joint)"))
(d, ea), (_, eb) = date_exp(f"{ul}/nu90801324002A01_sr_grp.pha"), date_exp(f"{ul}/nu90801324002B01_sr_grp.pha")
rows.append(('LMC X-1', 'NuSTAR FPMA/B', '90801324002', d, f"{ea:.2f}/{eb:.2f}", '3-30', f"{c[1][3]}+{c[2][3]}", f"{dl} (joint)"))
for o, t in (('00037079002', 'swift002b'), ('00037079003', 'swift003b_j')):
    d, e = date_exp(f"{SW}/Obs_{o}/Obs_{o}wt.pi")
    rows.append(('LMC X-1', 'Swift XRT (WT)', o, d, f"{e:.2f}", '0.7-10', '-', str(dof(f"{R}/lmcx1_swift/fit_real_LMCX-1_{t}.txt"))))
# Cyg X-1
for n, sub, part in (('6643010101', '80902318002/out_s1', ' (part 1)'), ('6643010102', '80902318002/out_s2', ' (part 2)'),
                     ('6643010103', '80902318006/out', '')):
    ev = 'event_cl_det' if n == '6643010103' else 'event_cl'; o = sub.split('/')[0]
    c = CH['CygX-1'][n]['spectra']; de = dof(f"{U}/cygx1/fit_real_CygX-1_{n}_U.txt")
    d, e = date_exp(f"{H}/nicer_cygx1/{n}/xti/{ev}/ni{n}mpu7_sr.pha")
    rows.append(('Cyg X-1', 'NICER', n, d, f"{e:.2f}", '1.0-10', str(c[0][3]), f"{de} (epoch)"))
    (d, ea), (_, eb) = date_exp(f"{H}/nustar_cygx1/{sub}/nu{o}A01_sr_grp.pha"), date_exp(f"{H}/nustar_cygx1/{sub}/nu{o}B01_sr_grp.pha")
    rows.append(('Cyg X-1', 'NuSTAR FPMA/B' + part, o, d, f"{ea:.2f}/{eb:.2f}", '3-79', f"{c[1][3]}+{c[2][3]}", f"{de} (epoch)"))
# GRS 1915+105
for o in ('10408-01-20-00', '10408-01-20-01', '30703-01-13-00'):
    d, e = date_exp(f"{H}/rxte_grs1915/{o}/xp{o.replace('-', '')}_s2.pha")
    rows.append(('GRS 1915+105', 'RXTE PCA', o, d, f"{e:.2f}", '3-25', str(CH['GRS1915+105'][o]['total']),
                 str(dof(f"{U}/grs1915/fit_real_GRS1915+105_{o}_U_i60.txt"))))
for o in ('10102003002', '30202033002', '30202033004', '30302018002', '30302020004'):
    p = f"{H}/nustar_grs1915/{o}/out"; (d, ea), (_, eb) = date_exp(f"{p}/nu{o}A01_sr_grp.pha"), date_exp(f"{p}/nu{o}B01_sr_grp.pha")
    rows.append(('GRS 1915+105', 'NuSTAR FPMA/B', o, d, f"{ea:.2f}/{eb:.2f}", '3-79', '-',
                 str(dof(f"{R}/grs1915/nustar/fit_real_GRS1915+105_nustar_{o}_i60.txt"))))

HEAD = ['source', 'instrument', 'obsid', 'date_start_utc', 'exposure_ks', 'band_keV', 'channels_in_fit', 'dof']
with open(os.path.join(R, 'observations.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(HEAD); w.writerows(rows)
with open(os.path.join(R, 'observations.md'), 'w') as f:
    f.write("# Observations used in the X-ray fits (paper Table tab:obs)\n\nWritten by xspec/runs/obs_table.py from the spectrum "
            "headers (DATE-OBS, EXPOSURE), uniform/channels.json and the stored fit summaries. Exposure per spectrum (NuSTAR: "
            "FPMA/FPMB). dof: of the fit the spectrum enters (joint = NICER+NuSTAR of LMC X-1; epoch = one Cyg X-1 epoch). "
            "chi^2 is the goodness-of-fit statistic, chi the black-shell spin.\n\n")
    f.write('| ' + ' | '.join(HEAD) + ' |\n|' + '---|' * len(HEAD) + '\n')
    for r in rows:
        f.write('| ' + ' | '.join(r) + ' |\n')
for r in rows:
    print(' | '.join(r))
