"""Minimal stand-in for PyXspec, to exercise every code path of fit_real.py without XSPEC. It is strict where real
XSPEC was: values must be plain int/float (repr-parsed), switch parameters return a one-element value list, accessing a
missing response/arf/background raises."""
import numpy as np, math, re
COMPS = {'TBabs': ['nH'], 'gabs': ['LineE', 'Sigma', 'Strength'], 'smedge': ['edgeE', 'MaxTau', 'index', 'width'],
         'thcomp': ['Gamma_tau', 'kT_e', 'cov_frac', 'z'], 'simpl': ['Gamma', 'FracSctr', 'UpScOnly'],
         'gaussian': ['LineE', 'Sigma', 'norm'], 'constant': ['factor'],
         'ireflect': ['rel_refl', 'Redshift', 'abund', 'Fe_abund', 'cosIncl', 'T_disk', 'xi'],
         'kerrbb': ['eta', 'a', 'i', 'Mbh', 'Mdd', 'Dbh', 'hd', 'rflag', 'lflag', 'norm'],
         'krdisk': ['a', 'i', 'Mbh', 'Mdd', 'Dbh', 'hd', 'lflag', 'norm'],
         'bsdisk': ['chi', 'i', 'Mbh', 'Mdd', 'Dbh', 'hd', 'lflag', 'norm']}
SWITCH = {'rflag', 'lflag', 'UpScOnly'}
ALIAS = {'tbabs': 'TBabs'}
_CURRENT = [None]


def _plain(v):
    if type(v) not in (int, float):
        raise Exception(f"invalid parameter input: value: {v!r}")


class Parameter:
    def __init__(self, comp, name, idx):
        self.name, self.index, self._comp = name, idx, comp
        self._v = [1.0, 0.01, -1e30, -1e30, 1e30, 1e30]; self.frozen = name in SWITCH; self.link = ''
        self.error = (0.0, 0.0, 'FFFFFFFFF')

    def untie(self):
        self.link = ''

    @property
    def values(self):
        return [self._v[0]] if self.name in SWITCH else list(self._v)

    @values.setter
    def values(self, v):
        if isinstance(v, (list, tuple)):
            for x in v:
                _plain(x)
            self._v = list(v) + self._v[len(v):]
        else:
            _plain(v)
            if self.name not in SWITCH and not (self._v[2] <= v <= self._v[5]):
                raise Exception("Cannot apply new parameter settings (out of hard range)")
            self._v[0] = float(v)


class Component:
    def __init__(self, name, start):
        self.name = name; self.parameterNames = list(COMPS[name]); self._p = []
        for k, pn in enumerate(self.parameterNames):
            p = Parameter(self, pn, start + k); self._p.append(p); object.__setattr__(self, pn, p)

    def __setattr__(self, k, v):
        if 'parameterNames' in self.__dict__ and k in self.parameterNames:
            getattr(self, k).values = v
        else:
            object.__setattr__(self, k, v)


class Model:
    def __init__(self, expr):
        names = [ALIAS.get(n, n) for n in re.findall(r"[A-Za-z_]+", expr)]
        for n in names:
            if n not in COMPS:
                raise Exception("Model Command Error")
        self.componentNames = names; self._all = []
        for n in names:
            c = Component(n, len(self._all) + 1); object.__setattr__(self, n, c); self._all += c._p
        self.nParameters = len(self._all); _CURRENT[0] = self; self._groups = {}

    def __call__(self, k):
        return self._all[k - 1]

    def setPars(self, d):
        for k, v in d.items():
            self._all[k - 1].values = v


class _Fit:
    statMethod = 'chi'; query = 'yes'; nIterations = 10; statistic = 0.0; dof = 37

    def perform(self):
        m = _CURRENT[0]
        if all(p.frozen for p in m._all):
            raise Exception("Error executing command: fit")
        x = sum(abs(p._v[0]) for p in m._all if not p.frozen)
        self.statistic = 20 + (x * 7.3) % 50

    def error(self, s):
        if np.random.rand() < 0.5:
            raise Exception("Error executing command: error")
        _CURRENT[0]._all[int(s.split()[-1]) - 1].error = (0.8, 0.9, 'FFFFFFFFF')


Fit = _Fit()


class _Set:
    chatter = 0; logChatter = 0; abund = 'angr'; version = ('mock', '0')


Xset = _Set()


class Response:
    def __init__(self, rmf): self.rmf = rmf; self._arf = None

    @property
    def arf(self):
        if self._arf is None:
            raise Exception("Error: Response has no Arf.")
        return self._arf

    @arf.setter
    def arf(self, v): self._arf = v


class Spectrum:
    def __init__(self, f): self._r = None; self._b = None; self.noticed = list(range(50)); self.rate = (100.0,)

    @property
    def response(self):
        if self._r is None:
            raise Exception("Error: No response is assigned")
        return self._r

    @response.setter
    def response(self, v): self._r = Response(v)

    @property
    def background(self):
        if self._b is None:
            raise Exception("no background")
        return self._b

    @background.setter
    def background(self, v): self._b = type('B', (), {'fileName': v})()

    def ignore(self, s): pass


class _AllData:
    def __init__(self): self._spec = {}

    def clear(self): self._spec = {}

    def ignore(self, s): pass

    def __call__(self, arg):
        """'n:n file' loads spectrum n into data group n; an int returns spectrum n (strict: must be loaded)"""
        if isinstance(arg, str):
            for n, f in re.findall(r"(\d+):\d+\s+(\S+)", arg):
                self._spec[int(n)] = Spectrum(f)
            return None
        if arg not in self._spec:
            raise Exception(f"Error: spectrum {arg} not loaded")
        return self._spec[arg]


AllData = _AllData()


class _AllModels:
    systematic = 0.0

    def setEnergies(self, s): pass

    def addPyMod(self, f, pars, kind): COMPS.setdefault(f.__name__, [p.split()[0] for p in pars] + ['norm'])

    def __call__(self, n):
        """model of data group n (strict: the spectrum must be loaded): same components, every parameter linked to
        group 1 until untied, as in XSPEC"""
        m = _CURRENT[0]
        if n < 2 or n not in AllData._spec:
            raise Exception(f"Error: no data group {n}")
        if n not in m._groups:
            g = _GroupModel(m)
            m._groups[n] = g
        return m._groups[n]


class _GroupModel:
    def __init__(self, m):
        self.componentNames = list(m.componentNames); self._all = []
        for cn in self.componentNames:
            c = Component(cn, len(self._all) + 1); object.__setattr__(self, cn, c); self._all += c._p
        for k, p in enumerate(self._all):
            p.link = f"= p{k + 1}"; p.frozen = m._all[k].frozen
        self.nParameters = len(self._all)

    def __call__(self, k):
        return self._all[k - 1]


AllModels = _AllModels()


class _Plot:
    xAxis = 'keV'

    def setRebin(self, a, b): pass

    def __call__(self, s): pass

    def x(self, g=1): return list(np.geomspace(3, 25, 40))

    def y(self, g=1): return list(np.geomspace(1000, 1, 40))

    def yErr(self, g=1): return [1.0] * 40

    def xErr(self, g=1): return list(np.geomspace(3, 25, 40) * 0.02)

    def model(self, g=1): return list(np.geomspace(1000, 1, 40) * 1.01)


Plot = _Plot()
