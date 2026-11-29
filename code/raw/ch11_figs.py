"""Chapter 11 figures: finite size and correlations in networks of stochastic binary neurons (Glauber dynamics).
Linear-response (Ginzburg-Sompolinsky) covariances, 1/sqrt(N) scaling, and fluctuation-response with and
without detailed balance.
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch11_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
import sm_lib as S
import figkit as K

G = 1.2


def network(N, seed, sym=False, g=G):
    rng = np.random.default_rng(seed)
    J = rng.normal(0, g / np.sqrt(N), (N, N))
    if sym:
        J = (J + J.T) / np.sqrt(2)
    np.fill_diagonal(J, 0)
    h = rng.normal(-0.3, 0.3, N)
    return J, h


def covariances():
    N = 80
    J, h = network(N, 1)
    X = S.glauber01(J, h, 1.0, 60000.0, 1.0, 2)[2000:]
    m, C, A, _ = S.binary_linear_response(J, h)
    Cs = np.cov(X.T)
    off = ~np.eye(N, dtype=bool)
    K.savedata("ch11_cov", C=C, Cs=Cs, m=m, ms=X.mean(0))
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.3))
    ax = axs[0]
    ax.plot(m, X.mean(0), "o", ms=5, color=K.BLUE, mec="k")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("mean field $m_i$"); ax.set_ylabel("simulated $\\langle s_i\\rangle$"); ax.set_title("rates: mean field")
    ax.set_xlim(0, 0.9); ax.set_ylim(0, 0.9)
    ax = axs[1]
    ax.plot(C[off], Cs[off], ".", ms=3, color=K.ACC2, alpha=0.5)
    lim = np.abs(np.r_[C[off], Cs[off]]).max()
    ax.plot([-lim, lim], [-lim, lim], "k--", lw=1)
    r = np.corrcoef(C[off], Cs[off])[0, 1]
    ax.set_xlabel("linear-response theory $C_{ij}$"); ax.set_ylabel("simulated covariance")
    ax.set_title(f"all {N * (N - 1) // 2} pairs: correlation {r:.2f}")
    fig.tight_layout()
    K.save(fig, "ch11_cov", wide=True)
    print("r =", r, "slope", np.polyfit(C[off], Cs[off], 1)[0])


def scaling():
    Ns = np.array([25, 50, 100, 200, 400])
    rms, mean = [], []
    rms_th, mean_th = [], []
    for N in Ns:
        J, h = network(int(N), 3)
        m, C, _, _ = S.binary_linear_response(J, h)
        sd = np.sqrt(np.diag(C)); R = C / np.outer(sd, sd)
        off = ~np.eye(int(N), dtype=bool)
        rms_th.append(np.sqrt(np.mean(R[off] ** 2))); mean_th.append(np.mean(R[off]))
        X = S.glauber01(J, h, 1.0, 30000.0, 1.0, 4)[1000:]
        Rs = np.corrcoef(X.T)
        rms.append(np.sqrt(np.nanmean(Rs[off] ** 2))); mean.append(np.nanmean(Rs[off]))
    K.savedata("ch11_scaling", Ns=Ns, rms=np.array(rms), rms_th=np.array(rms_th), mean=np.array(mean), mean_th=np.array(mean_th))
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.loglog(Ns, rms, "o", color=K.ACC2, mec="k", ms=8, label="simulation: typical size (rms)")
    ax.loglog(Ns, rms_th, "-", color=K.ACC2, lw=1.6, label="linear response")
    ax.loglog(Ns, rms[0] * np.sqrt(Ns[0] / Ns), "k--", lw=1.2, label="$\\propto 1/\\sqrt{N}$")
    ax.set_xlabel("number of neurons $N$"); ax.set_ylabel("pairwise correlation coefficient")
    ax.set_title("correlations shrink as $1/\\sqrt{N}$ (random couplings $\\sim 1/\\sqrt{N}$)"); ax.legend(fontsize=9)
    K.save(fig, "ch11_scaling")
    print("rms", np.round(rms, 4), "theory", np.round(rms_th, 4))


def fdt():
    """Response chi_ij = d<s_i>/dh_j against beta * Cov(s_i, s_j): equal when couplings are symmetric
    (detailed balance, Boltzmann distribution), not when they are asymmetric."""
    N = 60
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.3))
    out = {}
    for ax, sym in zip(axs, [True, False]):
        J, h = network(N, 5, sym=sym, g=0.8)
        X = S.glauber01(J, h, 1.0, 80000.0, 1.0, 6)[2000:]
        Cs = np.cov(X.T)
        # response by finite differences in the simulation would be noisy; use mean-field linear response
        m, C, A, dphi = S.binary_linear_response(J, h)
        chi = np.linalg.solve(np.eye(N) - dphi[:, None] * J, np.diag(dphi))
        off = ~np.eye(N, dtype=bool)
        ax.plot(Cs[off], chi[off], ".", ms=3, color=K.BLUE if sym else K.ORANGE, alpha=0.6)
        lim = np.abs(np.r_[Cs[off], chi[off]]).max()
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=1)
        r = np.corrcoef(Cs[off], chi[off])[0, 1]
        ax.set_xlabel("covariance $\\mathrm{Cov}(s_i, s_j)$ (simulation)"); ax.set_ylabel("response $\\partial\\langle s_i\\rangle/\\partial h_j$")
        ax.set_title(("symmetric couplings: response = fluctuations" if sym else "asymmetric couplings: not equal") + f"  (r = {r:.2f})", fontsize=10.5)
        out["sym" if sym else "asym"] = np.c_[Cs[off], chi[off]]
    K.savedata("ch11_fdt", **out)
    fig.tight_layout()
    K.save(fig, "ch11_fdt", wide=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["covariances", "scaling", "fdt"]
    for w in which:
        globals()[w]()
