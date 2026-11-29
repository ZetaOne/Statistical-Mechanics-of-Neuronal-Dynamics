"""Chapter 9 figures: chaos in random rate networks (Sompolinsky, Crisanti & Sommers 1988).
x_i' = -x_i + sum_j J_ij tanh(x_j),  J_ij ~ N(0, g^2/N).
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch09_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import sm_lib as S
import figkit as K

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(60)
GH_W = GH_W / GH_W.sum()                      # weights for E[f(z)], z ~ N(0, 1)


def coupling(N, g, seed=0):
    return np.random.default_rng(seed).normal(0, g / np.sqrt(N), (N, N))


def eigs():
    N = 1000
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.6))
    for ax, g in zip(axs, [0.7, 1.6]):
        ev = np.linalg.eigvals(coupling(N, g, 1))
        ax.plot(ev.real, ev.imag, ".", ms=2, color=K.BLUE)
        th = np.linspace(0, 2 * np.pi, 300)
        ax.plot(g * np.cos(th), g * np.sin(th), color=K.INK, lw=1.4, label=f"radius $g = {g}$")
        ax.axvline(1, color=K.ORANGE, ls="--", lw=1.4, label="Re $\\lambda = 1$: stability edge")
        ax.set_aspect("equal"); ax.set_xlim(-2, 2); ax.set_ylim(-2, 2)
        ax.set_xlabel("Re $\\lambda$"); ax.set_ylabel("Im $\\lambda$"); ax.legend(fontsize=8.5, loc="lower left")
        ax.set_title("quiet state stable" if g < 1 else "eigenvalues cross 1: quiet state unstable")
    fig.tight_layout()
    K.save(fig, "ch09_eigs", wide=True)


def xpp_traces():
    """Simulate N = 400 rate units in XPPAUT (mmult with the coupling matrix from a file table)."""
    N = 400
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.8), sharey=True)
    store = {}
    for ax, g in zip(axs, [0.8, 1.5, 3.0]):
        J = coupling(N, g, 2)
        import tempfile                                      # XPPAUT reads table paths up to the first space
        tab = Path(tempfile.mkdtemp()) / f"ch09_J_g{g}.tab"
        with open(tab, "w") as fh:
            fh.write(f"{N * N}\n0\n{N * N - 1}\n" + "\n".join(f"{v:.8g}" for v in J.ravel()) + "\n")
        rng = np.random.default_rng(3)
        x0 = rng.normal(0, 1, N)
        txt = f"""# random rate network x' = -x + J tanh(x)
table w {tab}
p[0..{N - 1}]=tanh(x[j])
special k=mmult({N},{N},w,p0)
x[0..{N - 1}]'=-x[j]+k([j])
""" + "\n".join(f"init x{j}={x0[j]:.5f}" for j in range(N)) + """
@ meth=rk4,dt=0.05,total=80,maxstor=5000,bound=1e6
done
"""
        m = S.load_text(txt)
        tr = m.run(total=80, dt=0.05)
        t = np.asarray(tr.t)
        X = np.array([np.asarray(tr[f"x{j}"]) for j in range(6)])
        store[f"g{g}"] = X
        for k, col in enumerate([K.ACC2, K.BLUE, K.ORANGE, K.INK, K.GREY, "#59c36a"]):
            ax.plot(t, X[k], color=col, lw=1.1)
        ax.set_xlabel("time"); ax.set_title(f"$g = {g}$" + (": activity dies out" if g < 1 else ": irregular, self-sustained"))
        tab.unlink()
    axs[0].set_ylabel("$x_i(t)$ (6 of 400 units)")
    K.savedata("ch09_traces", t=t, **store)
    fig.tight_layout()
    K.save(fig, "ch09_traces", wide=True)


def C_phi(D, D0, f):
    """E[f(x) f(y)] for zero-mean Gaussians with Var x = Var y = D0 and Cov = D  (D >= 0)."""
    a = np.sqrt(max(D0 - D, 0)); b = np.sqrt(max(D, 0))
    z = GH_X[:, None]; u = GH_X[None, :]
    inner = (f(a * u + b * z) * GH_W[None, :]).sum(1)      # E_x[f(a x + b z)] for each z
    return (inner ** 2 * GH_W).sum()


PHI = lambda x: np.log(np.cosh(x))


def potential(D, D0, g):
    return -D ** 2 / 2 + g ** 2 * C_phi(D, D0, PHI)


def dmft_D0(g):
    """Variance Delta0: the particle released at D0 must reach D = 0 with zero energy: V(D0) = V(0)."""
    if g <= 1:
        return 0.0
    f = lambda D0: potential(D0, D0, g) - potential(0.0, D0, g)
    return brentq(f, 1e-4, 50.0)


def dmft_autocorr(g, tmax=20, dt=0.002):
    D0 = dmft_D0(g)
    D, v = D0, 0.0
    ts, Ds = [0.0], [D0]
    h = 1e-5
    for k in range(int(tmax / dt)):
        acc = -(potential(D + h, D0, g) - potential(D - h, D0, g)) / (2 * h)
        v += dt * acc; D += dt * v
        if D < 0:
            break
        ts.append((k + 1) * dt); Ds.append(D)
    return D0, np.array(ts), np.array(Ds)


def simulate(N, g, T=300.0, dt=0.05, seed=4):
    J = coupling(N, g, seed); x = np.random.default_rng(seed).normal(0, 1, N)
    n = int(T / dt); X = np.empty((n, N))
    for k in range(n):
        f1 = -x + J @ np.tanh(x); xm = x + 0.5 * dt * f1
        x = x + dt * (-xm + J @ np.tanh(xm))
        X[k] = x
    return X


def dmft_vs_sim():
    g = 2.0
    D0, ts, Ds = dmft_autocorr(g)
    X = simulate(2000, g, T=700.0)[1000:]                 # discard the transient; theory has zero mean, so no subtraction
    lags = np.arange(0, 400)
    ac = np.array([np.mean(X[: len(X) - L] * X[L:]) for L in lags])
    tl = lags * 0.05
    K.savedata("ch09_dmft", ts=ts, Ds=Ds, tl=tl, ac=ac, D0=D0, g=g)
    Dg = np.linspace(0, D0 * 1.05, 200)
    V = np.array([potential(d, D0, g) for d in Dg])
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.3))
    ax = axs[0]
    ax.plot(Dg, V - V[0], color=K.INK, lw=2.2)
    ax.plot(D0, potential(D0, D0, g) - V[0], "o", ms=10, color=K.ACC2, mec="k", zorder=5)
    ax.annotate("release here\n(at $\\Delta_0$)", (D0, potential(D0, D0, g) - V[0]), (D0 * 0.62, (V.max() - V[0]) * 0.55), fontsize=9.5,
                arrowprops=dict(arrowstyle="->"))
    ax.plot(0, 0, "o", ms=10, color=K.BLUE, mec="k", zorder=5)
    ax.text(0.05 * D0, (V.max() - V[0]) * 0.25, "arrives at $\\Delta = 0$\nas $\\tau\\to\\infty$", fontsize=9.5, color=K.BLUE)
    ax.set_xlabel("autocorrelation $\\Delta$"); ax.set_ylabel("potential $V(\\Delta) - V(0)$")
    ax.set_title(f"a particle rolling in a potential ($g = {g}$)")
    ax = axs[1]
    ax.plot(tl, ac, color=K.ACC2, lw=2.6, alpha=0.7, label="simulation, $N = 2000$")
    ax.plot(ts, Ds, "k--", lw=1.8, label="dynamic mean field")
    ax.set_xlabel("time lag $\\tau$"); ax.set_ylabel("$\\Delta(\\tau) = \\langle x_i(t)x_i(t+\\tau)\\rangle$")
    ax.set_xlim(0, 15); ax.legend(fontsize=9); ax.set_title("autocorrelation: theory vs simulation")
    fig.tight_layout()
    K.save(fig, "ch09_dmft", wide=True)
    print("D0 theory", D0, "sim", ac[0])


def lyapunov():
    gs = np.r_[np.linspace(0.6, 1.0, 5), np.linspace(1.1, 3.0, 10)]
    N, dt, T = 600, 0.05, 200.0
    lam, d0s, d0th = [], [], []
    for g in gs:
        J = coupling(N, g, 7); rng = np.random.default_rng(7)
        x = rng.normal(0, 1, N); u = rng.normal(0, 1, N); u /= np.linalg.norm(u)
        n = int(T / dt); acc = 0.0; xs = []
        for k in range(n):
            phi = np.tanh(x)
            dx = -x + J @ phi
            du = -u + J @ ((1 - phi ** 2) * u)
            x = x + dt * dx; u = u + dt * du
            nu = np.linalg.norm(u); u /= nu
            if k > n // 4:
                acc += np.log(nu); xs.append(x.var())
        lam.append(acc / ((n - n // 4 - 1) * dt)); d0s.append(np.mean(xs)); d0th.append(dmft_D0(g))
    K.savedata("ch09_lyap", gs=gs, lam=np.array(lam), d0=np.array(d0s), d0th=np.array(d0th))
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2))
    axs[0].plot(gs, lam, "o-", color=K.ACC2, mec="k", ms=6)
    axs[0].axhline(0, color=K.GREY, lw=0.8); axs[0].axvline(1, color=K.ORANGE, ls="--", lw=1.2)
    axs[0].set_xlabel("coupling strength $g$"); axs[0].set_ylabel("largest Lyapunov exponent")
    axs[0].set_title("chaos for $g > 1$")
    axs[1].plot(gs, d0s, "o", color=K.BLUE, mec="k", ms=7, label="simulation, $N = 600$")
    gg = np.linspace(0.6, 3.0, 60)
    axs[1].plot(gg, [dmft_D0(g) for g in gg], "k-", lw=1.8, label="dynamic mean field")
    axs[1].axvline(1, color=K.ORANGE, ls="--", lw=1.2)
    axs[1].set_xlabel("$g$"); axs[1].set_ylabel("variance of activity $\\Delta_0$"); axs[1].legend(fontsize=9)
    axs[1].set_title("order parameter grows from $g = 1$")
    fig.tight_layout()
    K.save(fig, "ch09_lyap", wide=True)
    print("lambda", np.round(lam, 3))


if __name__ == "__main__":
    which = sys.argv[1:] or ["eigs", "xpp_traces", "dmft_vs_sim", "lyapunov"]
    for w in which:
        globals()[w]()
