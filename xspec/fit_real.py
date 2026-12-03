"""Fit a real X-ray spectrum with kerrbb, our Kerr disk (krdisk) and the black-shell disk (bsdisk), side by side.
    conda activate henv
    python3 fit_real.py SPECTRUM.pha [--source LMCX-1] [--emin 0.7] [--emax 10] [--lflag 0]
                        [--rmf FILE] [--arf FILE] [--bkg FILE] [--gamma G | --gmax 4] [--abund wilm] [--errors] [--sys 0.01] [--tag NAME]
                        [--comp simpl|thcomp|simplcut] [--lines] [--wind] [--profile]
                        [--incl DEG] [--mass MSUN] [--dist KPC] [--fcol F]
--incl/--mass/--dist override the source's values, --fcol the colour correction (default 1.7); our models interpolate
their templates in inclination between the computed grid (15, 27.5, 36.4, 47, 60, 70, 74.6, 80 deg).
--sys: systematic error added to every channel (e.g. 0.01 for RXTE/PCA, as in continuum-fitting work; NICER spectra
from nicerl3-spect already carry 1.5%). --tag: appended to the output names (several spectra of one source).
--comp thcomp (or simplcut, if your XSPEC has it): thermal Comptonisation with a cutoff (kT_e free) instead of simpl's
unbroken power law; needed at high energies, e.g. RXTE/PCA up to 25 keV. thcomp's cov_frac plays the role of simpl's
scattered fraction and Gamma_tau that of its photon index. --lines: add the iron features seen in many soft-state spectra, a smeared edge
(smedge, 7-10 keV) and a broad Gaussian line (6-7.2 keV), as in McClintock et al. (2006).
--kte-min 10, --fsc-max 0.25: physical bounds on the Comptonisation (electron temperature >= 10 keV, at most 25% of
the disk photons scattered: the thin-disk selection criterion of continuum fitting); without them thcomp at kT_e ~ 3 keV
turns into a second soft thermal component degenerate with the disk. Line 6.2-7.0 keV, edge 7.1-9.3 keV
(--edge-range LO,HI changes the edge range, e.g. 7.1,11 when the edge sticks at 9.3 keV).
Each model is also started from the absorption/Comptonisation/line parameters of the best model fitted before it.
--wind: an absorption line of highly ionised iron (gabs, 6.6-7.1 keV), as GRS 1915+105's soft states show (disk wind).
--profile: chi^2 against spin on a grid (Kerr 0.5-0.9999; black shell 0.45-0.938, dense across the jump at
chi_2 = 0.8822), all other parameters refitted -> table lines and <out>_profile.png. --kgrid fine: Kerr grid as fine as
the black shell's (step 0.01 over 0.85-0.98; 23 points), so that both minima are sampled equally. More robust than --errors where the
fit has several minima.
--errors: 90% confidence range of the spin (Delta chi^2 = 2.706, other free parameters refitted) for each model.
--add SPEC,RMF,ARF,BKG,EMIN,EMAX (repeatable): fit further spectra jointly with the first (e.g. NuSTAR FPMA and FPMB with a
NICER spectrum); '-' for no ARF or background. Each spectrum is its own data group with its own band; all physical
parameters are shared, and a constant factor (free, 0.5-2) per extra spectrum absorbs the calibration offsets between
instruments (the first spectrum's is fixed at 1). --sys applies to all spectra (NICER's own 1.5% is in its file: use 0).
--epochs: with --add, the spectra are different observations of one source (years apart): every free parameter is
fitted separately per spectrum (accretion rate, absorption, Comptonisation, lines) except the spin (and the inclination
with --free-incl), which is common; no cross-normalisation. Mixed case: --add SPEC,RMF,ARF,BKG,EMIN,EMAX,EPOCH puts a
spectrum into epoch EPOCH (spectrum 1 is epoch 1): spectra of one epoch share everything (cross-normalisation free for
all but the epoch's first spectrum), different epochs share only the spin (and inclination), e.g. two NICER windows
each with its simultaneous NuSTAR FPMA/FPMB slices: --add nuA_s1,...,1 --add nuB_s1,...,1 --add ni2,...,2 --add nuA_s2,...,2 ... --free-incl LO,HI: inclination free within [LO, HI] deg
(shared by all spectra; our models interpolate between their template inclinations).
--refl: Compton reflection of the Comptonised spectrum (ireflect, reflection fraction free, cos i fixed), needed above
~10 keV (the 20-40 keV hump). Neutral (xi = 0): the ionised branch of ireflect returns NaN in this XSPEC (HEASoft 6.37,
tested on several energy grids), so an ionised Fe edge is left to smedge (--lines), which stays in the model.
Response and background: taken from the spectrum's header (RESPFILE, ANCRFILE, BACKFILE) if it names them; otherwise
given with --rmf/--arf/--bkg, or found automatically next to the spectrum (same file stem: <stem>.rmf/.arf, and a
background spectrum *_bg.pha / *bk*.pi). What was loaded is printed; the fit stops if no response is found.

Model, as in continuum-fitting work:  tbabs * simpl * DISK   (absorption; Comptonised fraction of the disk photons)
  DISK = kerrbb (rflag = 0, i.e. no returning radiation, as our models), krdisk (our Kerr), bsdisk (black shell).
Fixed: inclination, mass, distance (per source, below), colour correction 1.7, lflag (0 isotropic / 1 limb-darkened),
zero torque. Free: N_H, simpl's photon index and scattered fraction, the spin (a or chi) and the accretion rate.
Spin fits start from several values, since chi^2 can have more than one minimum; the best is reported.
Prints the best spin, accretion rate and chi^2/dof per model, and writes fit_real_<source>.txt and .png.
Here chi^2 is the goodness-of-fit statistic, not the spin."""
import sys, os, numpy as np
import xspec, bsdisk

SOURCES = {   # inclination [deg], mass [Msun], distance [kpc], references
    'LMCX-1':  dict(i=36.38, M=10.91, D=48.1),     # Orosz et al. 2009
    'CygX-1':  dict(i=27.51, M=21.2, D=2.22),      # Miller-Jones et al. 2021
    'GRS1915+105': dict(i=60.0, M=12.4, D=8.6),    # Reid et al. 2014
    'M33X-7':  dict(i=74.6, M=15.65, D=840.0),     # Orosz et al. 2007
}


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


pha = sys.argv[1]; src = opt('--source', 'LMCX-1'); P = dict(SOURCES[src])
for key, flag in (('i', '--incl'), ('M', '--mass'), ('D', '--dist')):     # overrides, e.g. for systematics scans
    if opt(flag, None) is not None:
        P[key] = float(opt(flag, None))
FCOL = float(opt('--fcol', 1.7))
emin, emax, lflag = float(opt('--emin', 0.7)), float(opt('--emax', 10.0)), int(opt('--lflag', 0))
added = bsdisk.register(); print("our models:", added)
SHELLS = ('bsdisk', 'thdisk')                # spin parameter 'chi'; thdisk = the thermal branch (tidal_ads/), on request
xspec.Xset.chatter = 5; xspec.Fit.statMethod = "chi"; xspec.Fit.query = "yes"; xspec.Fit.nIterations = 200
ABUND = opt('--abund', 'wilm'); xspec.Xset.abund = ABUND   # tbabs is defined with the Wilms et al. (2000) abundances
do_err = '--errors' in sys.argv
SYS = float(opt('--sys', 0.0)); TAG = opt('--tag', '')
gamma_fix = opt('--gamma', None); gmax = float(opt('--gmax', 4.0))
import glob
xspec.AllData.clear(); s = xspec.Spectrum(pha)
d0 = os.path.dirname(os.path.abspath(pha)); stem = os.path.basename(pha).split('_sr')[0].split('source')[0].split('.')[0]


def find(opt_name, patterns):
    v = opt(opt_name, None)
    if v:
        return v
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(d0, pat)))
        if hits:
            return hits[0]
    return None


def _resp(s):
    try:
        return s.response                    # PyXspec raises if no response is assigned
    except Exception:
        return None


def _bkg(s):
    try:
        return s.background
    except Exception:
        return None


if _resp(s) is None or opt('--rmf', None):
    rmf = find('--rmf', [f"{stem}*.rmf", "*.rmf", f"{stem}*.rsp", "*.rsp"])
    if rmf is None:
        raise SystemExit("no response (RMF) found: give it with --rmf FILE")
    s.response = rmf
def _arf(s):
    try:
        return s.response.arf                # PyXspec raises if the response has no ARF
    except Exception:
        return None


if (_arf(s) is None or opt('--arf', None)) and not str(s.response.rmf).endswith('.rsp'):
    arf = find('--arf', [f"{stem}.arf", f"{stem}*.arf", "*.arf"])
    if arf:
        s.response.arf = arf
if _bkg(s) is None or opt('--bkg', None):
    bkg = find('--bkg', [f"{stem}*_bg.pha", "*_bg.pha", "*bkg*.pi", "*back*.pi", "*bk*.pha"])
    if bkg:
        s.background = bkg
print(f"loaded: spectrum {pha}\n        response {s.response.rmf}  arf {_arf(s) or '-'}  "
      f"background {_bkg(s).fileName if _bkg(s) is not None else '- (none)'}")
s.ignore(f"**-{emin} {emax}-**")
EXTRA = [sys.argv[k + 1].split(',') for k in range(1, len(sys.argv) - 1) if sys.argv[k] == '--add']
for n, ex in enumerate(EXTRA, 2):                                         # further spectra, each in its own data group
    if len(ex) not in (6, 7):
        raise SystemExit(f"--add needs SPEC,RMF,ARF,BKG,EMIN,EMAX[,EPOCH] (got {','.join(ex)})")
    f_, rmf_, arf_, bkg_, lo_, hi_ = ex[:6]
    xspec.AllData(f"{n}:{n} {f_}"); sn = xspec.AllData(n)
    sn.response = rmf_
    if arf_ != '-':
        sn.response.arf = arf_
    if bkg_ != '-':
        sn.background = bkg_
    sn.ignore(f"**-{float(lo_)} {float(hi_)}-**")
    print(f"loaded: spectrum {n} {f_} ({float(lo_)}-{float(hi_)} keV), response {rmf_}, arf {arf_}, background {bkg_}")
NSPEC = 1 + len(EXTRA)
if NSPEC > 1:          # joint fits (tens of free parameters): never let XSPEC continue a non-converging fit on its own
    xspec.Fit.query = "no"; xspec.Fit.nIterations = 1000
xspec.AllData.ignore("bad")
if SYS > 0:
    xspec.AllModels.systematic = SYS
print(f"channels in {emin}-{emax} keV: {len(s.noticed)}, net rate {s.rate[0]:.2f} counts/s")
REFL = '--refl' in sys.argv
RFLAG = 1 if '--rflag' in sys.argv else 0     # --rflag: kerrbb with returning radiation (default 0, as our disk models)
# epoch of each data group: spectrum 1 is epoch 1; an --add spectrum is in the epoch given as its 7th field, else in its
# own epoch with --epochs, else in epoch 1 (simultaneous with spectrum 1)
EPOCH = [1] + [int(ex[6]) if len(ex) == 7 else (n if '--epochs' in sys.argv else 1) for n, ex in enumerate(EXTRA, 2)]
EPOCHS = len(set(EPOCH)) > 1                                              # several observing times: spin common only
FIRST = {e: EPOCH.index(e) + 1 for e in set(EPOCH)}                       # first data group of each epoch
CONST = len(EPOCH) > len(set(EPOCH))                                      # some epoch has several spectra: cross-norm.
FREE_INCL = tuple(float(x) for x in opt('--free-incl', '').split(',')) if opt('--free-incl', None) else None
xspec.AllModels.setEnergies("0.05 500.0 3000 log" if (REFL or EXTRA) else "0.05 100.0 2000 log")   # grid for the convolutions

COMP = opt('--comp', 'simpl'); LINES = '--lines' in sys.argv; WIND = '--wind' in sys.argv
KTE_MIN = float(opt('--kte-min', 10.0)); FSC_MAX = float(opt('--fsc-max', 0.25))
EDGE_LO, EDGE_HI = (float(x) for x in opt('--edge-range', '7.1,9.3').split(','))   # smedge edge energy range [keV]


def expr(name):
    """model expression: absorption [x Fe edge] x (Comptonisation x disk [+ Fe line])"""
    core = f"{'ireflect*' if REFL else ''}{COMP}*{name}"
    absn = "tbabs*gabs" if WIND else "tbabs"
    body = f"{absn}*smedge*({core} + gaussian)" if LINES else f"{absn}*{core}"
    return ("constant*" if CONST else "") + body


def _par(comp, *names):
    """the first of names that the component has (parameter names differ between XSPEC models/versions)"""
    for n in names:
        if n in comp.parameterNames:
            return getattr(comp, n)
    raise KeyError(f"{comp.name}: none of {names} in {comp.parameterNames}")


def build(name, spin_par, s0):
    s0 = float(s0)                          # plain floats only: XSPEC parses repr(), and numpy 2 writes np.float64(0.5)
    try:
        m = xspec.Model(expr(name))
    except Exception:
        for comp in ('tbabs', 'smedge', 'gaussian', COMP):        # say which component XSPEC does not know
            try:
                xspec.Model(comp)
            except Exception:
                raise SystemExit(f"XSPEC does not know the model '{comp}' (try --comp thcomp or --comp simpl)")
        raise
    m.TBabs.nH = 0.5
    c = getattr(m, COMP)
    if COMP == 'simpl':
        c.FracSctr.values = [0.05, 0.01, 0.0, 0.0, FSC_MAX, FSC_MAX]; c.UpScOnly = 1
        G = c.Gamma
    elif COMP == 'thcomp':                  # thermal Comptonisation (Zdziarski et al. 2020): Gamma_tau, kT_e, cov_frac
        _par(c, 'cov_frac').values = [0.05, 0.01, 0.0, 0.0, FSC_MAX, FSC_MAX]
        _par(c, 'kT_e').values = [max(30.0, KTE_MIN), 0.1, KTE_MIN, KTE_MIN, 400.0, 400.0]
        G = _par(c, 'Gamma_tau', 'Gamma')
    else:                                   # simplcut: thermal cutoff, reflection fraction fixed at 1
        c.FracSctr.values = [0.05, 0.01, 0.0, 0.0, FSC_MAX, FSC_MAX]; c.ReflFrac = 1.0; c.ReflFrac.frozen = True
        _par(c, 'kT_e', 'kTe', 'kT').values = [max(30.0, KTE_MIN), 0.1, KTE_MIN, KTE_MIN, 500.0, 500.0]
        G = c.Gamma
    if gamma_fix:                           # fixed photon index, or free but capped (a pegged index means the
        G.values = float(gamma_fix); G.frozen = True                # Comptonisation is absorbing a misfit)
    else:
        G.values = [2.5, 0.01, 1.1, 1.1, gmax, gmax]
    if LINES:                               # Fe K: smeared edge 7-10 keV
        e0 = min(max(8.5, EDGE_LO), EDGE_HI)                                              # Fe K edges, neutral to H-like
        m.smedge.edgeE.values = [e0, 0.05, EDGE_LO, EDGE_LO, EDGE_HI, EDGE_HI]; m.smedge.MaxTau = 0.3
        m.smedge.index = -2.67; m.smedge.index.frozen = True
        m.smedge.width.values = [5.0, 0.1, 0.5, 0.5, 15.0, 15.0]
    if LINES:                               # Fe K line 6.2-7.0 keV
        m.gaussian.LineE.values = [6.5, 0.02, 6.2, 6.2, 7.0, 7.0]                         # Fe K-alpha, 6.4-6.97 keV
        m.gaussian.Sigma.values = [0.5, 0.02, 0.1, 0.1, 1.0, 1.0]; m.gaussian.norm = 1e-3
    if WIND:                                # absorption line of highly ionised iron in a disk wind (Fe XXV 6.70 /
        m.gabs.LineE.values = [6.85, 0.01, 6.6, 6.6, 7.1, 7.1]         # Fe XXVI 6.97 keV), as seen in soft states
        m.gabs.Sigma.values = [0.05, 0.005, 0.005, 0.005, 0.3, 0.3]    # of GRS 1915+105
        m.gabs.Strength.values = [0.05, 0.005, 0.0, 0.0, 2.0, 2.0]
    d = getattr(m, name)
    if name == 'kerrbb':
        d.eta = 0; d.rflag = RFLAG
    d.i = P['i']; d.Mbh = P['M']; d.Dbh = P['D']; d.hd = FCOL; d.lflag = lflag; d.norm = 1
    for p_ in ('i', 'Mbh', 'Dbh', 'hd', 'lflag', 'norm'):
        getattr(d, p_).frozen = True
    if FREE_INCL:                           # inclination free within a range, common to all spectra
        d.i.values = [min(max(P['i'], FREE_INCL[0]), FREE_INCL[1]), 0.1, FREE_INCL[0], FREE_INCL[0], FREE_INCL[1], FREE_INCL[1]]
        d.i.frozen = False
    if name == 'kerrbb':                    # prograde spins only (kerrbb allows -1 < a), as our models
        d.a.values = [s0, 0.01, 0.0, 0.0, 0.9999, 0.9999]
    else:
        getattr(d, spin_par).values = s0
    d.Mdd = 1.0
    if REFL:                                # reflection of the Comptonised spectrum off the disk
        r_ = m.ireflect
        r_.rel_refl.values = [0.3, 0.01, 0.0, 0.0, 2.0, 2.0]
        r_.cosIncl = float(np.cos(np.radians(P['i']))); r_.cosIncl.frozen = True
        r_.xi = 0.0; r_.xi.frozen = True    # neutral: ireflect's ionised branch gives NaN here
        r_.T_disk = 1.0e6; r_.T_disk.frozen = True
    if EPOCHS:                              # separate observing times: untie every free parameter except spin and
        keep = {getattr(d, spin_par).index, d.i.index}      # inclination; later spectra of an epoch follow its first one
        for n in range(2, NSPEC + 1):
            g = xspec.AllModels(n); f1 = FIRST[EPOCH[n - 1]]
            for k in range(1, m.nParameters + 1):
                p1 = m(k)
                if p1.frozen or p1.link or k in keep or f1 == 1:
                    continue
                pn = g(k)
                if f1 == n:
                    pn.untie(); pn.values = [float(x) for x in p1.values]; pn.frozen = False
                else:
                    pn.link = str((f1 - 1) * m.nParameters + k)     # global index: group f1, parameter k
    if CONST:                               # cross-normalisation: 1 for the first spectrum of each epoch, free (0.5-2)
        m.constant.factor = 1.0; m.constant.factor.frozen = True    # for the others (other instruments, same time)
        for n in range(2, NSPEC + 1):
            f_ = xspec.AllModels(n).constant.factor; f_.untie()
            if FIRST[EPOCH[n - 1]] == n:
                f_.values = 1.0; f_.frozen = True
            else:
                f_.values = [1.0, 0.01, 0.5, 0.5, 2.0, 2.0]; f_.frozen = False
    return m, c, d


def groups(m):
    """the model of every data group (group 1 is m itself)"""
    return [m] + [xspec.AllModels(n) for n in range(2, NSPEC + 1)]


def snapshot(m):
    """parameter values of all data groups, group by group"""
    return [g(k).values[0] for g in groups(m) for k in range(1, m.nParameters + 1)]


def cross(m):
    return [xspec.AllModels(n).constant.factor.values[0] for n in range(2, NSPEC + 1)]


def restore(m, vals):
    """set saved parameter values one by one (clipped to their hard limits; tiny denormal values -> 0), skipping any
    that XSPEC refuses, so that one bad value cannot block the rest"""
    gs = groups(m)
    for k, v in enumerate(vals):
        p_ = gs[k // m.nParameters](k % m.nParameters + 1)
        if p_.link or p_.frozen:            # frozen ones (and switches) are set by build()
            continue
        v = float(0.0 if abs(v) < 1e-30 else v)
        pv = p_.values
        if len(pv) >= 6:
            v = float(min(max(v, pv[2]), pv[5]))
        try:
            p_.values = v
        except Exception:
            pass


def nondisk(m, disk):
    return {(cn, pn): getattr(getattr(m, cn), pn).values[0] for cn in m.componentNames if cn != disk
            for pn in getattr(m, cn).parameterNames}


def seed(m, vals):
    for (cn, pn), v in vals.items():
        if cn in m.componentNames:
            p_ = getattr(getattr(m, cn), pn)
            if not p_.frozen and not p_.link:
                v = float(0.0 if abs(v) < 1e-30 else v)
                pv = p_.values
                if len(pv) >= 6:
                    v = float(min(max(v, pv[2]), pv[5]))
                try:
                    p_.values = v
                except Exception:
                    pass


def extras(r, m, c):
    """line/edge energies, electron temperature, reflection and cross-normalisations of a fit, into the result r"""
    if LINES:
        r['lineE'] = m.gaussian.LineE.values[0]; r['edgeE'] = m.smedge.edgeE.values[0]
    if COMP in ('simplcut', 'thcomp'):
        r['kTe'] = _par(c, 'kT_e', 'kTe', 'kT').values[0]
    if REFL:
        r['refl'] = (m.ireflect.rel_refl.values[0], 0.0)
    if CONST:
        r['cross'] = cross(m)
    if EPOCHS:
        dn = r['model']; gs = groups(m)
        r['epochs'] = [(getattr(gs[f - 1], dn).Mdd.values[0], _par(getattr(gs[f - 1], COMP), 'Gamma', 'Gamma_tau').values[0])
                       for f in sorted(FIRST.values())]
    if FREE_INCL:
        r['incl'] = getattr(m, r['model']).i.values[0]


results = []; SEED = None
MODELS = opt('--models', 'kerrbb,krdisk,bsdisk').split(',')     # thdisk (thermal branch, tidal_ads/) only on request
TEMPL = {'krdisk': 'kerr', 'bsdisk': 'shell', 'thdisk': 'thermal'}
for name, spin_par, starts in (('kerrbb', 'a', (0.0, 0.5, 0.9, 0.99)), ('krdisk', 'a', (0.0, 0.5, 0.9, 0.99)),
                               ('bsdisk', 'chi', (0.45, 0.8, 0.88, 0.92)), ('thdisk', 'chi', (0.7, 0.85, 0.92, 0.97))):
    if name not in MODELS:
        continue
    if name != 'kerrbb' and TEMPL[name] not in added:
        print(f"{name}: templates missing, skipped"); continue
    best = None
    trials = [(s0, None) for s0 in starts] + ([(s0, SEED) for s0 in starts] if SEED else [])
    for s0, sd in trials:
        m, c, d = build(name, spin_par, s0)
        if sd:
            seed(m, sd)                     # also start from the previous model's absorption, Comptonisation, lines
        try:
            xspec.Fit.perform()
        except Exception as ex:
            print(f"{name} from {spin_par} = {s0}: fit failed ({ex})"); continue
        r = dict(model=name, start=s0, spin=getattr(d, spin_par).values[0], Mdd=d.Mdd.values[0], nH=m.TBabs.nH.values[0],
                 Gamma=_par(c, 'Gamma', 'Gamma_tau').values[0], fsc=_par(c, 'FracSctr', 'cov_frac').values[0],
                 chi2=xspec.Fit.statistic, dof=xspec.Fit.dof,
                 pars=snapshot(m))
        extras(r, m, c)
        r['nondisk'] = nondisk(m, name)
        print(f"  {name} from {spin_par} = {s0}{' (seeded)' if sd else ''}: {spin_par} = {r['spin']:.4f}, "
              f"chi2/dof = {r['chi2']:.1f}/{r['dof']}")
        if best is None or r['chi2'] < best['chi2']:
            best = r
    if best:
        if SEED is None or best['chi2'] < min(x['chi2'] for x in results):
            SEED = best['nondisk']
        if do_err:
            m, c, d = build(name, spin_par, best['spin']); restore(m, best['pars']); xspec.Fit.perform()
            idx = getattr(d, spin_par).index
            try:
                xspec.Fit.error(f"2.706 {idx}"); lo, hi = getattr(d, spin_par).error[:2]
                best['err'] = (lo, hi)
                if xspec.Fit.statistic < best['chi2'] - 0.05:          # the error search found a better fit
                    best.update(spin=getattr(d, spin_par).values[0], chi2=xspec.Fit.statistic, pars=snapshot(m),
                                Mdd=d.Mdd.values[0], nH=m.TBabs.nH.values[0], note='improved during error search')
            except Exception as ex:
                print(f"  {name}: error search failed ({ex})")
        results.append(best)

# ---- polish: refit every model starting from the best non-disk parameters of all models (the first model, kerrbb, never
# had a seeded start; equal models should then reach equal chi^2)
if len(results) > 1:
    allbest = min(results, key=lambda r: r['chi2'])
    for r in results:
        name = r['model']; sp = 'chi' if name in SHELLS else 'a'
        for s0 in (r['spin'], allbest['spin'] if sp == ('chi' if allbest['model'] in SHELLS else 'a') else r['spin']):
            m, c, d = build(name, sp, s0); seed(m, allbest['nondisk'])
            try:
                xspec.Fit.perform()
            except Exception:
                continue
            if xspec.Fit.statistic < r['chi2'] - 0.05:
                print(f"  polish {name}: chi2 {r['chi2']:.1f} -> {xspec.Fit.statistic:.1f}")
                r.update(spin=getattr(d, sp).values[0], chi2=xspec.Fit.statistic, pars=snapshot(m), Mdd=d.Mdd.values[0],
                         nH=m.TBabs.nH.values[0], Gamma=_par(c, 'Gamma', 'Gamma_tau').values[0],
                         fsc=_par(c, 'FracSctr', 'cov_frac').values[0], nondisk=nondisk(m, name))
                extras(r, m, c)

# ---- optional chi^2 profile against spin: spin fixed on a grid, every other parameter refitted (from the best fit and
# from the neighbouring grid point); robust where the fit has several minima (the black shell's jump at chi_2)
PROFILE = '--profile' in sys.argv
prof = {}
if PROFILE:
    grids = {'kerrbb': np.r_[0.5, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.9995, 0.9999],
             'krdisk': np.r_[0.5, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.9995, 0.9999],
             'bsdisk': np.r_[0.45, 0.6, 0.7, 0.75, 0.8, 0.85, 0.86, 0.87, 0.875, 0.88, 0.882, 0.883, 0.884, 0.886, 0.888, 0.89, 0.9, 0.91, 0.92, 0.93, 0.938],
             'thdisk': np.r_[0.6, 0.7, 0.75, 0.8, 0.82, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89, 0.9, 0.91, 0.92, 0.93, 0.94, 0.95, 0.9653, 0.9796, 0.988, 0.9942]}
    if opt('--kgrid', '') == 'fine':        # Kerr as finely sampled as the black shell: step 0.01 over 0.85-0.98 (23 points)
        grids['kerrbb'] = grids['krdisk'] = np.r_[0.5, 0.7, 0.8, np.round(np.arange(0.85, 0.9801, 0.01), 2), 0.985, 0.99, 0.995, 0.998, 0.9995, 0.9999]
    if opt('--pgrid', ''):                  # --pgrid LO:HI: every model in steps of 0.01 over [LO, HI] (where the minima are
        lo, hi = map(float, opt('--pgrid', '').split(':'))   # far from the default fine region); the black shell keeps two
        g = np.round(np.arange(lo, hi + 1e-9, 0.01), 3)      # surface-branch points so that both branches are profiled
        grids = {'kerrbb': g, 'krdisk': g, 'bsdisk': np.r_[g[g <= 0.8822], 0.883, 0.938], 'thdisk': g}
    for r in results:
        name = r['model']; sp = 'chi' if name in SHELLS else 'a'; out = []; prev = None
        for s in (float(x) for x in grids[name]):
            bestp = None
            for start in ([r['pars']] + ([prev] if prev is not None else [])):
                m, c, d = build(name, sp, s); restore(m, start)
                getattr(d, sp).values = float(s); getattr(d, sp).frozen = True
                try:
                    xspec.Fit.perform()
                except Exception:
                    continue
                if bestp is None or xspec.Fit.statistic < bestp[0]:
                    bestp = (xspec.Fit.statistic, snapshot(m))
            if bestp:
                out.append((s, bestp[0])); prev = bestp[1]
                print(f"  profile {name}: {sp} = {s}: chi2 = {bestp[0]:.1f}")
        prof[name] = out

lines = [f"{src}: {pha}" + "".join(f" + {ex[0]} ({ex[4]}-{ex[5]} keV)" for ex in EXTRA) + f", {emin}-{emax} keV, systematics {SYS:g}, i = {P['i']}, M = {P['M']}, D = {P['D']} kpc, f_col = {FCOL}, lflag = {lflag}, "
         f"abund {ABUND}, Gamma {'fixed ' + gamma_fix if gamma_fix else f'free <= {gmax}'}, model {expr('DISK')}",
         "model    spin            Mdd [1e18 g/s]   N_H [1e22]   Gamma   f_sc     chi2/dof"]
for r in results:
    er = f" [{r['err'][0]:.3f}, {r['err'][1]:.3f}]" if 'err' in r else ""
    lines.append(f"{r['model']:8s} {('chi' if r['model'] in SHELLS else 'a'):3s} = {r['spin']:.4f}{er}   {r['Mdd']:10.4f}"
                 f"   {r['nH']:9.3f}   {r['Gamma']:5.2f}   {r['fsc']:.3f}   {r['chi2']:.1f}/{r['dof']}"
                 + (f"   line {r['lineE']:.2f} keV" if 'lineE' in r else "") + (f", edge {r['edgeE']:.2f} keV" if 'edgeE' in r else "")
                 + (f"   refl {r['refl'][0]:.2f}" if 'refl' in r else "")
                 + ("   cross-norm " + ", ".join(f"{x:.3f}" for x in r['cross']) if 'cross' in r else "")
                 + (f"   i = {r['incl']:.1f}" if 'incl' in r else "")
                 + ("   per epoch (Mdd, Gamma): " + "; ".join(f"{a:.3f}, {b:.2f}" for a, b in r['epochs']) if 'epochs' in r else "")
                 + (f"   kTe {r['kTe']:.0f} keV" if 'kTe' in r else "") + (f"   [{r['note']}]" if 'note' in r else ""))
for name, out in prof.items():
    lines.append(f"profile {name}: " + "  ".join(f"{s:g}:{c:.1f}" for s, c in out))
OUT = f"fit_real_{src}{'_' + TAG if TAG else ''}"
open(f"{OUT}.txt", 'w').write("\n".join(lines) + "\n"); print("\n".join(lines))
if prof:
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        f2, a2 = plt.subplots(figsize=(7, 4.5))
        for k, (name, out) in enumerate(prof.items()):
            s, c = np.array(out).T
            a2.plot(s, c, 'o-', c=f'C{k}', label=f"{name} ({'chi' if name in SHELLS else 'a'})")
        a2.axvline(0.8822, c='0.6', ls=':', lw=1); a2.axvline(0.938, c='C3', ls=':', lw=1)
        a2.set_xlabel('spin (a for Kerr, chi for the black shell)'); a2.set_ylabel('chi^2 (fit statistic)')
        a2.set_title(f"{src}{' ' + TAG if TAG else ''}: chi^2 against spin, other parameters refitted", fontsize=9)
        a2.legend(fontsize=8); a2.grid(alpha=0.3); f2.tight_layout(); f2.savefig(f"{OUT}_profile.png", dpi=130)
    except Exception as ex:
        print("profile figure skipped:", ex)

# figure: data and the three best models, with residuals
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(8, 7), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    xspec.Plot.xAxis = "keV"; xspec.Plot.setRebin(5, 20)
    for k, r in enumerate(results):
        m, c, d = build(r['model'], 'chi' if r['model'] in SHELLS else 'a', r['spin']); restore(m, r['pars'])
        xspec.Plot("data")
        for n in range(1, NSPEC + 1):
            x, y, ye, mod = (np.array(xspec.Plot.x(n)), np.array(xspec.Plot.y(n)), np.array(xspec.Plot.yErr(n)),
                             np.array(xspec.Plot.model(n)))
            if k == 0:
                ax[0].errorbar(x, y, ye, fmt='.', c=('k', '0.45', '0.7', '0.3')[(n - 1) % 4], ms=3,
                               label='data' + (f' {n}' if NSPEC > 1 else ''))
            ax[0].plot(x, mod, '-', c=f'C{k}', lw=1, label=(f"{r['model']}: {'chi' if r['model'] in SHELLS else 'a'} = {r['spin']:.3f}, "
                                                          f"chi2/dof = {r['chi2']:.0f}/{r['dof']}") if n == 1 else None)
            ax[1].plot(x, (y - mod) / ye, '.', c=f'C{k}', ms=2)
    ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_ylabel('counts s$^{-1}$ keV$^{-1}$'); ax[0].legend(fontsize=8)
    ax[1].axhline(0, c='k', lw=0.8); ax[1].set_ylabel('(data - model)/error'); ax[1].set_xlabel('energy [keV]')
    fig.suptitle(f"{src}: {expr('disk')}", fontsize=10); fig.tight_layout(); fig.savefig(f"{OUT}.png", dpi=130)
    print(f"wrote {OUT}.png")
except Exception as ex:
    print("figure skipped:", ex)

# the plotted arrays, for paper figures: per best model and spectrum the folded data and model (counts/s/keV, rebinned as in
# the figure), and the unfolded E F_E data and model (eeufspec, keV^2 photons/cm^2/s/keV) -> <out>_spectra.npz
try:
    xspec.Plot.xAxis = "keV"; xspec.Plot.setRebin(5, 20); arr = {}
    for k, r in enumerate(results):
        m, c, d = build(r['model'], 'chi' if r['model'] in SHELLS else 'a', r['spin']); restore(m, r['pars'])
        arr[f"{r['model']}_fit"] = np.array([r['spin'], r['chi2'], r['dof']])
        for kind in ("data", "eeufspec"):
            xspec.Plot(kind)
            for n in range(1, NSPEC + 1):
                for q in ('x', 'xErr', 'y', 'yErr', 'model'):
                    arr[f"{r['model']}_{kind}_{n}_{q}"] = np.array(getattr(xspec.Plot, q)(n))
    np.savez(f"{OUT}_spectra.npz", nspec=NSPEC, source=src, **arr)
    print(f"wrote {OUT}_spectra.npz")
except Exception as ex:
    print("spectra arrays skipped:", ex)
