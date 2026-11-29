"""Chapter 5 figures: storage capacity, crosstalk noise, spurious states, Cover/Gardner capacity.
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch05_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf, gammaln
from scipy.stats import norm
import sm_lib as S
import figkit as K

N = 1000


def crosstalk():
    """xi_i^1 h_i = 1 + noise, noise ~ N(0, P/N): the fraction on the wrong side is the error rate."""
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2))
    ax = axs[0]
    out = {}
    for a, col in [(0.05, K.BLUE), (0.14, K.ACC2), (0.4, K.ORANGE)]:
        P = int(a * N)
        xi = np.where(rng.random((P, N)) < 0.5, 1, -1).astype(float)
        J = S.hebb(xi)
        stab = xi[0] * (J @ xi[0])
        out[f"a{a}"] = stab
        ax.hist(stab, bins=50, density=True, color=col, alpha=0.4)
        x = np.linspace(-1.5, 3.5, 300)
        ax.plot(x, norm.pdf(x, 1, np.sqrt(a)), color=col, lw=2, label=f"$P/N = {a}$")
    ax.axvline(0, color=K.INK, lw=1.2)
    ax.text(-0.1, ax.get_ylim()[1] * 0.9, "wrong\nside", ha="right", fontsize=10)
    ax.set_xlabel("$\\xi^1_i h_i$ = signal (1) + crosstalk"); ax.set_ylabel("density"); ax.legend(fontsize=9)
    ax.set_title("crosstalk from other memories is Gaussian noise")
    ax = axs[1]
    al = np.linspace(0.005, 0.6, 300)
    ax.semilogy(al, norm.cdf(-1 / np.sqrt(al)), color=K.INK, lw=2.2)
    ax.axvline(0.138, color=K.ACC2, ls="--", lw=1.2); ax.text(0.15, 1e-6, "$\\alpha_c = 0.138$", color=K.ACC2)
    ax.set_xlabel("load $\\alpha = P/N$"); ax.set_ylabel("fraction of unstable bits (first step)")
    ax.set_title("errors grow as $\\Phi(-1/\\sqrt{\\alpha})$"); ax.set_ylim(1e-8, 1)
    K.savedata("ch05_crosstalk", **out)
    fig.tight_layout()
    K.save(fig, "ch05_crosstalk", wide=True)


def ags_m(alpha, iters=4000):
    """Amit-Gutfreund-Sompolinsky zero-temperature retrieval solution: m = erf(m/sqrt(2 alpha r)),
    C = sqrt(2/(pi alpha r)) exp(-m^2/(2 alpha r)), r = 1/(1 - C)^2. Returns m (0 if no retrieval)."""
    m, C = 1.0, 0.0
    for _ in range(iters):
        r = 1 / (1 - C) ** 2
        q = np.sqrt(2 * alpha * r)
        m_new = erf(m / q)
        C_new = np.sqrt(2 / (np.pi * alpha * r)) * np.exp(-m ** 2 / (2 * alpha * r))
        if C_new >= 1:
            return 0.0
        m, C = 0.5 * m + 0.5 * m_new, 0.5 * C + 0.5 * C_new
    return m if m > 0.5 else 0.0


def capacity():
    alphas = np.r_[np.linspace(0.02, 0.12, 6), np.linspace(0.125, 0.2, 7), 0.25]
    sim, sd = [], []
    for a in alphas:
        vals = []
        for rep in range(4):
            rng = np.random.default_rng(100 * rep + int(a * 1000))
            P = max(1, int(round(a * N)))
            xi = np.where(rng.random((P, N)) < 0.5, 1, -1).astype(np.int64)
            J = S.hebb(xi.astype(float))
            s = xi[0].copy()
            ov, _ = S.glauber(J, s, 1e9, 25, rep + 1, xi[:1])
            vals.append(ov[-1, 0])
        sim.append(np.mean(vals)); sd.append(np.std(vals))
    at = np.linspace(0.005, 0.25, 400)
    th = np.array([ags_m(a) for a in at])
    K.savedata("ch05_capacity", alphas=alphas, sim=np.array(sim), sd=np.array(sd), at=at, th=th)
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.plot(at, th, color=K.INK, lw=2.2, label="replica theory (AGS 1985), $T = 0$")
    ax.errorbar(alphas, sim, yerr=sd, fmt="o", color=K.ACC2, mec="k", ms=7, capsize=3, label=f"simulation, $N = {N}$")
    ax.axvline(0.138, color=K.GREY, ls="--", lw=1)
    ax.set_xlabel("load $\\alpha = P/N$"); ax.set_ylabel("final overlap, starting at the pattern")
    ax.set_title("recall collapses at $\\alpha_c \\approx 0.138$"); ax.legend(fontsize=9, loc="lower left")
    K.save(fig, "ch05_capacity")
    i = np.where(th > 0)[0][-1]
    print("AGS alpha_c ~", at[i], "m at alpha_c", th[i])


def spurious():
    """Final states reached from random starts: retrieval (max overlap 1) and 3-pattern mixtures (0.5)."""
    P = 10
    rng = np.random.default_rng(5)
    xi = np.where(rng.random((P, N)) < 0.5, 1, -1).astype(np.int64)
    J = S.hebb(xi.astype(float))
    finals = []
    for r in range(300):
        s = np.where(rng.random(N) < 0.5, 1, -1).astype(np.int64)
        ov, _ = S.glauber(J, s, 1e9, 30, r + 7, xi)
        finals.append(np.sort(np.abs(ov[-1]))[::-1])
    finals = np.array(finals)
    K.savedata("ch05_spurious", finals=finals)
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2))
    ax = axs[0]
    ax.hist(finals[:, 0], bins=40, range=(0, 1.02), color=K.ACC2, alpha=0.7)
    ax.axvline(0.5, color=K.INK, ls="--", lw=1); ax.text(0.51, ax.get_ylim()[1] * 0.85, "3-mixture: 0.5", fontsize=9)
    ax.set_xlabel("largest overlap of the final state"); ax.set_ylabel("runs (of 300)")
    ax.set_title(f"from random starts ({P} patterns, $N = {N}$)")
    ax = axs[1]
    mix = finals[(finals[:, 0] > 0.4) & (finals[:, 0] < 0.6)]
    if len(mix):
        ax.bar(range(1, 6), mix[:, :5].mean(0), color=K.BLUE, alpha=0.7)
    ax.set_xticks(range(1, 6)); ax.set_xlabel("overlaps, sorted"); ax.set_ylabel("mean |overlap|")
    ax.set_title("spurious states: equal parts of three memories")
    fig.tight_layout()
    K.save(fig, "ch05_spurious", wide=True)
    print("fraction retrieval", np.mean(finals[:, 0] > 0.9), "fraction near 0.5", np.mean((finals[:, 0] > 0.4) & (finals[:, 0] < 0.6)))


def cover():
    """Cover (1965): the number of dichotomies of P points in general position realisable by a perceptron with
    N inputs is C(P,N) = 2 sum_{k<N} binom(P-1, k). The fraction C/2^P drops from 1 to 0 at P = 2N."""
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for Nn, col in [(10, K.ORANGE), (50, K.BLUE), (500, K.ACC2)]:
        Ps = np.arange(1, 4 * Nn + 1)
        frac = []
        for P in Ps:
            k = np.arange(0, min(Nn, P))
            logs = gammaln(P) - gammaln(k + 1) - gammaln(P - k) + np.log(2) - P * np.log(2)
            frac.append(np.exp(logs).sum())
        ax.plot(Ps / Nn, frac, color=col, lw=2.2, label=f"$N = {Nn}$")
    ax.axvline(2, color=K.GREY, ls="--", lw=1)
    ax.set_xlabel("patterns per input $\\alpha = P/N$"); ax.set_ylabel("fraction of storable labellings")
    ax.set_title("one neuron can store $2N$ random patterns (Cover, Gardner)"); ax.legend(fontsize=9)
    K.save(fig, "ch05_cover")


if __name__ == "__main__":
    which = sys.argv[1:] or ["crosstalk", "capacity", "spurious", "cover"]
    for w in which:
        globals()[w]()
