"""Gas profiles on the shell (speed relative to the co-rotating frame, Unruh temperature, rest-frame pressures) for the paper
figure fig:gassphere; same computation as gas_profile() in stress/plot_gas_sphere.py (copied, since that script draws on
import). Cached in gas_profiles.npz.
    source ~/.venvs/blackshell/bin/activate && python3 docs/figures/shared/gas_profiles.py 0.3 0.9 0.938"""
import os, sys, pickle, warnings
import numpy as np
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plotstyle as S
sys.path.insert(0, os.path.join(S.REPO, 'stress'))
CACHE = os.path.join(HERE, 'gas_profiles.npz')


def gas_profile(chi):
    import jax, jax.numpy as jnp
    from shell_stress import ShellStress
    NP = os.path.join(S.REPO, 'nonperturbative', 'results')
    rows = pickle.load(open(os.path.join(NP, 'family_56_32.pkl'), 'rb')) + pickle.load(open(os.path.join(NP, 'high_56_32.pkl'), 'rb'))
    row = min(rows, key=lambda r: abs(r['chi'] - chi)); st = ShellStress(row, 56, 32); L = st.landau(); M = st.M; ge = st.ge
    def ln_norm(xy, Om):
        X = jnp.array([0.0, xy[0], xy[1], 0.0]); G = ge.metric(X); xi = jnp.array([1.0, 0, 0, Om])
        return 0.5 * jnp.log(-(xi @ G @ xi))
    grad = jax.jit(jax.grad(ln_norm)); gm = jax.jit(ge.metric)
    th, v, T, py, pf = [], [], [], [], []
    for j, yy in enumerate(np.asarray(st.y)):
        h = st.h_out[j]; Om = L['Omega_L'][j]
        u = np.array([1.0, 0, Om]); u /= np.sqrt(-(u @ h @ u))
        et = np.array([1.0, 0, -st.Om]); et /= np.sqrt(-(et @ h @ et)); gam = -(u @ h @ et)
        ep = np.array([0, 0, 1.0]) / np.sqrt(h[2, 2]); vs = np.sign(u @ h @ ep) * np.sqrt(max(1 - 1 / gam**2, 0))
        x0 = float(ge.shell_x(jnp.array(yy))); a = np.asarray(grad(jnp.array([x0, yy]), -Om))
        Gi = np.linalg.inv(np.asarray(gm(jnp.array([0.0, x0, yy, 0.0]))))
        T.append(np.sqrt(a[0]**2 * Gi[1, 1] + a[1]**2 * Gi[2, 2] + 2 * a[0] * a[1] * Gi[1, 2]) * M / (2 * np.pi))
        th.append(np.arccos(np.clip(yy, -1, 1))); v.append(vs); py.append(L['p_y'][j] / L['eps'][j]); pf.append(L['p_phi'][j] / L['eps'][j])
    o = np.argsort(th); th, v, T, py, pf = (np.array(q)[o] for q in (th, v, T, py, pf))
    v *= np.sign(np.median(v))
    return float(st.chi), th, v, T, py, pf


SHAPES = os.path.join(HERE, 'gas_shapes.npz')


def shell_shape(chi):
    """the shell on the collocation latitudes of the same row as gas_profile: its position X(y) in the solver's prolate
    chart (focal length 1) and the mass m in solver units, so that Weyl rho_W = sqrt((X^2-1)(1-y^2))/m, z_W = X y/m (in M).
    Returns chi, th (= arccos y, sorted), X, m."""
    import jax.numpy as jnp
    from shell_stress import ShellStress
    NP = os.path.join(S.REPO, 'nonperturbative', 'results')
    rows = pickle.load(open(os.path.join(NP, 'family_56_32.pkl'), 'rb')) + pickle.load(open(os.path.join(NP, 'high_56_32.pkl'), 'rb'))
    row = min(rows, key=lambda r: abs(r['chi'] - chi)); st = ShellStress(row, 56, 32)
    y = np.asarray(st.y); X = np.array([float(st.ge.shell_x(jnp.array(v))) for v in y]); th = np.arccos(np.clip(y, -1, 1))
    o = np.argsort(th)
    return float(st.chi), th[o], X[o], float(st.M)


def load_shapes(chis):
    d = np.load(SHAPES, allow_pickle=True)['P'].item() if os.path.exists(SHAPES) else {}
    for c in chis:
        if not any(abs(k - c) < 2e-3 for k in d):
            out = shell_shape(c); d[out[0]] = out
    np.savez(SHAPES, P=np.array(d, dtype=object))
    return [d[min(d, key=lambda k: abs(k - c))] for c in chis]


def load(chis):
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=True)['P'].item()
        if all(any(abs(k - c) < 2e-3 for k in d) for c in chis):
            return [d[min(d, key=lambda k: abs(k - c))] for c in chis]
    d = {}
    for c in chis:
        out = gas_profile(c); d[out[0]] = out; print(f'chi={out[0]:.4f} done', flush=True)
    np.savez(CACHE, P=np.array(d, dtype=object))
    return [d[min(d, key=lambda k: abs(k - c))] for c in chis]


if __name__ == '__main__':
    chis = [float(a) for a in sys.argv[1:]] or [0.3, 0.9, 0.938]
    for chi, th, v, T, py, pf in load(chis):
        ke = np.argmin(abs(th - np.pi / 2))
        print(f'chi={chi:.4f}: v eq {v[ke]:.4f} pole {v[0]:.4f} max {v.max():.4f} | T eq {T[ke]:.4f} pole {T[0]:.4f} '
              f'min {T.min():.4f} max {T.max():.4f} | py/eps eq {py[ke]:.3f} pf/eps eq {pf[ke]:+.3f}')
