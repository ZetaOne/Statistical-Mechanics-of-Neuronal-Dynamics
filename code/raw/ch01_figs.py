"""Chapter 1 figures: why statistical mechanics for brains (law of large numbers, microstates vs macrostates,
population and ensemble averages).
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch01_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln
import sm_lib as S
import figkit as K


def lln():
    """N independent binary neurons: the fraction active fluctuates less as N grows (std ~ 1/sqrt N)."""
    a, b = 0.1, 0.2                      # per-step switching probabilities; mean fraction a/(a+b) = 1/3
    Ns = [10, 100, 1000, 10000]
    traces = {N: S.binary_population(N, a, b, 300, N) for N in Ns}
    NN = np.array([10, 30, 100, 300, 1000, 3000, 10000])
    sd = np.array([S.binary_population(int(N), a, b, 3000, 7 + int(N))[200:].std() for N in NN])
    K.savedata("ch01_lln", Ns=np.array(Ns), traces=np.array([traces[N] for N in Ns]), NN=NN, sd=sd)
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    for N, col in zip(Ns, [K.ORANGE, K.BLUE, K.ACC2, K.INK]):
        ax.plot(traces[N], color=col, lw=1.2 if N < 10000 else 2, label=f"$N = {N}$")
    ax.axhline(a / (a + b), color=K.GREY, ls="--", lw=1)
    ax.set_xlabel("time step"); ax.set_ylabel("fraction of neurons active"); ax.legend(fontsize=9, ncol=2)
    ax.set_title("each neuron is random; the fraction is not"); ax.set_ylim(0, 0.8)
    ax = axs[1]
    p = a / (a + b)
    ax.loglog(NN, sd, "o", color=K.ACC2, ms=8, mec="k", label="simulation")
    ax.loglog(NN, np.sqrt(p * (1 - p) / NN), color=K.INK, lw=1.6, label="$\\sqrt{p(1-p)/N}$")
    ax.set_xlabel("number of neurons $N$"); ax.set_ylabel("size of fluctuations"); ax.legend(fontsize=9)
    ax.set_title("fluctuations shrink like $1/\\sqrt{N}$")
    fig.tight_layout()
    K.save(fig, "ch01_lln", wide=True)


def microstates():
    """Number of microstates with k of N neurons active: ln C(N,k)/N approaches the entropy H(p);
    the distribution over k sharpens around N/2."""
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.2))
    ax = axs[0]
    for N, col in zip([10, 100, 1000], [K.ORANGE, K.BLUE, K.ACC2]):
        k = np.arange(N + 1)
        lnW = gammaln(N + 1) - gammaln(k + 1) - gammaln(N - k + 1)
        ax.plot(k / N, lnW / N, "o-" if N == 10 else "-", ms=4, color=col, lw=1.8, label=f"$N = {N}$")
    p = np.linspace(1e-4, 1 - 1e-4, 400)
    ax.plot(p, -(p * np.log(p) + (1 - p) * np.log(1 - p)), "k--", lw=1.2, label="$H(p) = -p\\ln p-(1-p)\\ln(1-p)$")
    ax.set_xlabel("fraction active $k/N$"); ax.set_ylabel("$\\frac{1}{N}\\ln(\\mathrm{number\\ of\\ microstates})$")
    ax.legend(fontsize=8.5); ax.set_title("entropy per neuron")
    ax = axs[1]
    for N, col in zip([10, 100, 1000, 10000], [K.ORANGE, K.BLUE, K.ACC2, K.INK]):
        k = np.arange(N + 1)
        lnP = gammaln(N + 1) - gammaln(k + 1) - gammaln(N - k + 1) - N * np.log(2)
        ax.plot(k / N, np.exp(lnP) * N, color=col, lw=1.8, label=f"$N = {N}$")
    ax.set_xlabel("fraction active $k/N$"); ax.set_ylabel("probability density (all states equally likely)")
    ax.set_xlim(0.2, 0.8); ax.legend(fontsize=9); ax.set_title("almost every microstate looks the same")
    fig.tight_layout()
    K.save(fig, "ch01_micro", wide=True)


def ensemble():
    """A spiking network (theta neurons, XPPAUT) run from 20 random initial conditions: single runs vs the ensemble mean."""
    import wc_lib as W
    N, runs = 100, 20
    rates = []
    for seed in range(runs):
        txt, _ = W.theta_network(N=N, J=0.3, tau=2.0, eta0=-0.2, delta=0.1, seed=seed, stim="0.4*heav(t-30)*heav(70-t)")
        m = W.load_text(txt)
        tr = m.run(total=100, dt=0.05)
        t = np.asarray(tr.t)
        th = np.column_stack([np.asarray(tr[f"th{k}"]) for k in range(1, N + 1)])
        k = np.floor((th + np.pi) / (2 * np.pi))
        idx = np.argwhere(np.diff(k, axis=0) > 0)
        h, e = np.histogram(t[idx[:, 0] + 1], np.arange(0, 101, 1.0))
        rates.append(h / N)
    rates = np.array(rates); tc = np.arange(0.5, 100, 1.0)
    K.savedata("ch01_ensemble", tc=tc, rates=rates)
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    for r in rates[:8]:
        ax.plot(tc, r, color=K.GREY, lw=0.8, alpha=0.7)
    ax.plot(tc, rates.mean(0), color=K.ACC2, lw=2.6, label=f"average over {runs} runs")
    ax.axvspan(30, 70, color=K.ORANGE, alpha=0.1)
    ax.set_xlabel("time"); ax.set_ylabel("population rate (spikes per neuron per unit time)")
    ax.set_title(f"one network of {N} θ-neurons, run 20 times from random starts (grey: 8 single runs)"); ax.legend(fontsize=9)
    K.save(fig, "ch01_ensemble", wide=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["lln", "microstates", "ensemble"]
    for w in which:
        globals()[w]()
